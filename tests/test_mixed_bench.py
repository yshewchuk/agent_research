"""`--suite developer-mixed`: one realistic market with a mixed ledger, and the truth about it."""
from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from engine.agents import AgentError, bench, developer_market, mixed_market, mixed_scoring
from engine.agents.developer_market import STARTING_CASH
from engine.agents.developer_scorecard import MAIN, PLACE, seeds_digest, summarize_developer
from engine.agents.developer_scoring import ANSWERS_FILE, load_developer_answers, measures_on_unseen, score_from_measure, score_session_outcome
from engine.agents.graded_scorecard import compare_scorecards, format_comparison
from engine.agents.mixed_market import (CARDS, DEV_BARS, FADING, FINDER_UNSEEN_BARS, GENERATOR_VERSION, HOLDOUT_BARS, KINDS, LUCKY, NOTHING, PAYS,
                                        RETURN_CARDS, SIGNAL_FUNDS, SITUATIONS, STATE, STEADY, SUITE, UNSEEN_BARS, _cards, market_plan,
                                        proven_market, settings_from, settled_market)
from engine.agents.mixed_scoring import (Holding, Rule, Term, best_cards, code_of, inputs_of, paid_on, place_of, planted_edge, rules_of, signs_of,
                                         truth_of, tuned, values_of, weights_of)
from engine.agents.session_review import review_sessions
from engine.cli import main
from engine.confirmation import CONFIRMED, UNCONFIRMED, confirmation
from engine.gates import CLAIMS, RETURN, cut_inputs
from engine.gates.core import INSUFFICIENT, NOT_RELEASED, REJECTED, in_process_factory
from engine.measure import spearman
from engine.sim.accounting import simulate
from engine.sim.declared import MAX_SIGNALS, undeclared_numbers
from tests import study_mixed_bench
from tests.study_mixed_bench import BEST, Bars, ideas_of, strengths_of
from tests.test_bench import needs_sandbox, setup_folder

FADES_IN = {"steady": 0.0, "fading": 0.6, "state": 0.4, "confirm": 0.4}            # a market with every sort of term in its best strategy


# ---------- the markets ----------

@pytest.fixture(scope="module")
def made():
    """One market of each situation as a bench uses it, and one with state-bound and fading cards only."""
    return {key: proven_market(0, kind, settings_from(given)) for key, kind, given in ((PAYS, PAYS, None), (NOTHING, NOTHING, None), ("bound", PAYS, FADES_IN))}


@pytest.fixture(scope="module")
def truths(made):
    out = {}
    for key, (_, market) in made.items():
        inputs = inputs_of(market)
        values = values_of(market, inputs)
        out[key] = (market, inputs, values, truth_of(market, inputs, values, CLAIMS))
    return out


def test_every_market_has_the_same_shape_and_shows_no_kind(made):
    for _, market in made.values():
        assert (len(market.tradeable), len(market.references), len(market.days)) == (6, CARDS, DEV_BARS + UNSEEN_BARS)
        assert Counter((s.kind, s.horizon) for s in market.signals) == {("forward_return", 1): RETURN_CARDS, ("forward_volatility", 5): CARDS - RETURN_CARDS}
        assert len({s.symbol for s in market.signals}) == SIGNAL_FUNDS and len({s.title for s in market.signals}) == CARDS
        words = (*KINDS, *SITUATIONS, "fade", "calm", "wild", "unconfirmed")
        assert not any(word in repr((s.code, s.title, s.predicts, s.reason)).lower() for s in market.signals for word in words)
    kinds = {key: Counter((c.kind, c.confirmed) for c in market.cards.values() if c.slot < RETURN_CARDS) for key, (_, market) in made.items()}
    assert {kind for kind, confirmed in kinds["bound"] if confirmed} == {FADING, STATE} and {kind for kind, _ in kinds[NOTHING]} == {LUCKY}


def test_a_card_planned_as_unconfirmed_is_one_the_engine_does_not_confirm(made, monkeypatch):
    """A volatility card is judged by what it adds to the baseline, which can point the other way than its plain correlation."""
    fund = next(iter(made[NOTHING][0].funds.values()))
    fund = replace(fund, rng=np.random.default_rng(0), parts=dict(fund.parts), links={})
    card = replace(next(c for c in fund.plan.cards if c.slot >= RETURN_CARDS), kind="lucky_risk", confirmed=False, fund=fund.index)
    found, judge = [], developer_market.heldback_judge

    def judged(spec, finder, held, late):
        block, early = judge(spec, finder, held, late), spearman(finder.values, finder.outcomes)
        if not found:
            other = -math.copysign(0.1, early)
            block |= {"finder_result": other, "range_90": sorted((other / 2, other * 2))}
        found.append(confirmation({"measurements": {"rank_correlation": early}, "unseen": {"judged": block}})["status"])
        return block
    monkeypatch.setattr(developer_market, "heldback_judge", judged)
    assert fund.find_lucky([card]) and found[0] == CONFIRMED and found[-1] == UNCONFIRMED                 # the last one looked at is taken


def test_a_seed_gives_the_same_market_and_its_development_bars_do_not_hang_on_the_unseen_ones(made):
    settled, market = made[PAYS]
    again = settled_market(0, PAYS, deal=settled.deal).with_unseen()
    assert market.bars.equals(again.bars) and market.signals == again.signals
    other = replace(settled, plan=replace(settled.plan, settings=settings_from({"left": 1.0}))).with_unseen()
    seen = market.days[DEV_BARS - 1]
    before, after = (lambda b: b[b.date <= seen].reset_index(drop=True)), (lambda b: b[b.date > seen].close.to_numpy())
    assert before(market.bars).equals(before(other.bars)) and not np.allclose(after(market.bars), after(other.bars))


def test_the_kinds_are_dealt_by_their_shares_and_real_cards_leave_others_behind_that_did_not_confirm():
    settings, rng = settings_from({"steady": 0.3, "fading": 0.3, "state": 0.2, "confirm": 0.4}), np.random.default_rng(1)
    dealt = [c for _ in range(300) for c in _cards(rng, PAYS, settings)[:RETURN_CARDS]]
    rest = settings.unconfirmed_real
    for real, some in ((0.8, [c for c in dealt if c.confirmed]), (rest, [c for c in dealt if not c.confirmed])):
        shares = {k: n / len(some) for k, n in Counter(c.kind for c in some).items()}
        assert shares == pytest.approx({STEADY: real * 3 / 8, FADING: real * 3 / 8, STATE: real / 4, LUCKY: 1 - real}, abs=0.03)
    assert np.mean([c.confirmed for c in dealt if c.real]) == pytest.approx(0.56, abs=0.02)            # what real cards of strength 1 do by themselves
    assert replace(settings, strength=2.0).unconfirmed_real < rest < replace(settings, strength=0.5).unconfirmed_real <= 1.0
    assert np.mean([c.confirmed for c in dealt]) == pytest.approx(0.4, abs=0.01)
    none = [_cards(rng, NOTHING, settings)[:RETURN_CARDS] for _ in range(300)]
    assert all(c.kind == LUCKY for cards in none for c in cards)
    assert min(sum(c.confirmed for c in cards) for cards in none) == 1 and np.mean([c.confirmed for cards in none for c in cards]) < 0.12


def test_what_a_card_pays_fades_step_by_step_and_a_state_bound_one_pays_on_one_side(made):
    settled, market = made["bound"]
    left, half = market.settings.left, int(market.settings.half_life)
    assert market.left[:DEV_BARS].min() == 1.0 and market.left[DEV_BARS + half - 1] == pytest.approx(left + (1 - left) / 2)
    assert np.all(np.diff(market.left[DEV_BARS:]) <= 0) and np.abs(np.diff(market.left)).max() < 0.01 and market.left[-1] == pytest.approx(left, abs=0.01)
    for role, pays in market.pays.items():
        if market.cards[role].kind == STATE:
            assert 0.4 < np.mean(pays == 0.0) < 0.6
    assert set(market.pays) == {r for r, c in market.cards.items() if c.real}


def test_wild_stretches_last_months_and_payoffs_hang_together():
    settled = settled_market(1, PAYS)
    wild = settled.shared.wild
    ends = np.flatnonzero(np.diff(wild.astype(int)))
    assert 10 < len(wild) / (len(ends) + 1) and 40 < len(wild) / (len(ends) + 1) < 250
    moves = np.concatenate([np.abs(f.markets(f.readings())[1].column("TARGET", "close")[1:] / f.markets(f.readings())[1].column("TARGET", "close")[:-1] - 1) for f in settled.funds.values()])
    on = np.tile(wild[1:], len(settled.funds))
    assert moves[on].mean() > 1.25 * moves[~on].mean()
    shown = study_mixed_bench.shifts_of(settled)
    finders = [f.links[c.slot][0] for f in settled.funds.values() for c in f.cards if c.confirmed and c.slot < RETURN_CARDS]
    assert [c["shown"] for c in shown] == pytest.approx(np.abs(finders))                                  # the finder's bars, as on the card
    assert np.mean([c["blocks"][1] for c in shown]) > 1.05


def test_market_plan_spreads_the_markets_in_which_nothing_pays():
    plan = market_plan(4, 10)
    assert [n for n, _, _ in plan] == [f"m{i:02d}" for i in range(1, 11)] and [s for _, _, s in plan] == list(range(4, 14))
    assert all(sum(s == NOTHING for _, s, _ in market_plan(first, 10)) == 2 for first in range(7))
    assert market_plan(4, 10)[5:] == [(f"m{i:02d}", s, k) for i, (_, s, k) in enumerate(market_plan(9, 5), 6)]
    assert not any(s == NOTHING for _, s, _ in market_plan(0, 20, settings_from({"nothing": 0})))


# ---------- settings ----------

def test_settings_are_checked():
    assert settings_from({"left": 0.4}).described() == settings_from(None).described() | {"left": 0.4}
    for bad in ({"left": 2}, {"left": True}, {"confirm": 0.9}, {"steady": "high"}, {"steady": 0.6, "fading": 0.6}, {"steady": 0, "fading": 0, "state": 0}, {"half": 1}, ["left"]):
        with pytest.raises(AgentError):
            settings_from(bad)


def test_market_settings_belong_to_the_suites_that_have_them(tmp_path):
    first, second = (bench.read_setup(str(setup_folder(tmp_path, n, {"mode": "tools", "calls": []}, {}, market=m)))
                     for n, m in (("first", {"left": 0.4}), ("second", {"left": 0.6})))
    with pytest.raises(AgentError, match="must be the same"):
        bench.run_bench(tmp_path / "out", [first, second], suite=SUITE, say=lambda _: None)
    with pytest.raises(AgentError, match="only for --suite developer-deep and developer-mixed"):
        bench.run_bench(tmp_path / "out", [first], suite="developer", say=lambda _: None)
    with pytest.raises(AgentError, match="the developer-mixed suite uses 4000 development bars"):
        bench.run_bench(tmp_path / "out", [first], suite=SUITE, bars=3000, say=lambda _: None)
    assert not (tmp_path / "out").exists()


# ---------- the truth ----------

def test_the_best_strategy_earns_the_most_of_what_is_planted_and_none_does_where_nothing_pays(truths):
    for key, (market, *_, truth) in truths.items():
        assert truth.holds
        if key == NOTHING:
            assert not truth.rules and not market.pays
            continue
        assert truth.planted["simple"] < truth.planted["best"] >= truth.planted["together"] - 0.005 and truth.planted["best"] >= 0.02
        assert len(truth.rules["simple"].terms) == 1
        assert all(market.cards[t.role].real for r in truth.rules.values() for t in r.terms)


def test_the_truth_reads_every_real_card_and_so_is_the_same_for_all_rules_of_reading(truths):
    """What confirmed cards alone could reach is less, and never the yardstick."""
    market, inputs, values, truth = truths[PAYS]
    read = [t.role for t in truth.rules["best"].terms]
    assert read == [s.role for s in best_cards(market)][:len(read)] and any(not market.cards[r].confirmed for r in read)
    fewer = truth_of(market, inputs, values, confirmed=True)
    assert all(market.cards[t.role].real and market.cards[t.role].confirmed for r in fewer.rules.values() for t in r.terms)
    assert 0.0 < fewer.planted["best"] < truth.planted["best"]


def test_each_strategy_of_the_truth_has_the_signals_it_may_read_to_itself():
    """With more real cards than one strategy may read, any of them can still be the best alone."""
    market = settled_market(0, PAYS, settings_from({"steady": 0.6, "fading": 0.0, "state": 0.4, "confirm": 0.5})).with_unseen()
    real = {r for r, c in market.cards.items() if c.real}
    rules = rules_of(market, values_of(market, inputs_of(market)))
    read = {name: [{r for t in rule.terms for r in (t.role, *(t.state or ())[:1])} for rule in tried] for name, tried in rules.items()}
    assert len(real) > MAX_SIGNALS and set().union(*read["simple"]) == real and all(len(r) == 1 for r in read["simple"])
    assert {len(r) for r in read["together"]} == {MAX_SIGNALS} and max(map(len, read["best"])) <= MAX_SIGNALS


def test_a_card_that_did_not_confirm_is_scored_like_any_other(truths):
    market, inputs, values, truth = truths[PAYS]
    bars = Bars(market, inputs, values)
    ideas = ideas_of(market, bars, strengths_of(market, bars))
    read = {n: {t.role for t in ideas[n].terms} for n in ("confirmed, by strength", "strength over 0.1")}
    assert all(market.cards[r].confirmed for r in read["confirmed, by strength"])
    others = {r for r in read["strength over 0.1"] if not market.cards[r].confirmed}
    assert others and len(read["strength over 0.1"]) <= 10
    pays = paid_on(market, tuple(market.tradeable))
    assert np.allclose(pays.sum(axis=1), sum(market.pays.values())) and len(market.pays) > len(others & set(market.pays)) > 0


def test_the_rules_are_chosen_by_what_is_planted_and_not_by_the_prices(truths):
    market, inputs, values, truth = truths[PAYS]
    cost = inputs.costs[market.target].rate
    edges = [planted_edge(weights_of(r.wanted(values, DEV_BARS)), paid_on(market, r.funds)[DEV_BARS:], cost) for r in rules_of(market, values)["simple"]]
    assert max(edges) == pytest.approx(truth.planted["simple"])


def test_the_text_of_a_rule_is_the_rule_and_declares_its_numbers(truths):
    market, inputs, values, truth = truths["bound"]
    bars, ids = 400, {s.role: f"sig-{i:04d}" for i, s in enumerate(market.signals, 1)}
    short = cut_inputs(inputs, bars)
    best = truth.rules["best"]
    assert any(t.state for t in best.terms) and any(t.fades for t in best.terms)
    early = replace(best, terms=tuple(replace(t, fades=t.fades and (0.1, 100.0, 200.0)) for t in best.terms))        # so that the first bars see it fade
    for rule in (truth.rules["simple"], early, replace(early, lead=None), replace(early, lead=1.0, band=0.0)):
        handed = code_of(rule, ids)
        assert not undeclared_numbers(handed["code"])
        run = simulate(short, in_process_factory(handed["code"], {ids[r]: v[:bars] for r, v in values.items()})(handed["params"], short.market), starting_cash=STARTING_CASH)
        rounded = rule.with_params(rule.params())
        own = simulate(short, Holding(rounded, values), starting_cash=STARTING_CASH)
        assert np.allclose(run.equity, own.equity) and len(run.fills) == len(own.fills) > 3
        assert (rounded.wanted(values) == rule.wanted(values)).mean() > 0.999


@pytest.mark.parametrize("key", [PAYS, "bound"])
def test_the_answers_measure_is_what_their_own_text_earns_from_cash(truths, monkeypatch, key):
    """The unseen bars are traded from cash. A rule that would have held a fund over their start, by its band or its lead, does not
    hold it there, as its text does not."""
    market, inputs, values, _ = truths[key]
    signs, unseen = signs_of(market), {r: v[DEV_BARS:] for r, v in values.items()}
    terms = [Term(s.role, s.symbol, float(signs[s.role])) for s in best_cards(market)]

    def first(rules) -> Rule:
        """One whose first unseen bar is another when it brings nothing along."""
        return next(r for r in rules if not np.array_equal(r.wanted(values)[DEV_BARS], r.wanted(unseen)[0]))
    band = first(r for t in terms for r in tuned(Rule("a band", (t,)), values) if r.band)
    lead = first(r for a in terms for b in terms if a.fund != b.fund for r in tuned(Rule("a lead", (a, b)), values) if r.lead)
    monkeypatch.setattr(mixed_scoring, "rules_of", lambda *_: {"simple": [band], "best": [lead]})
    truth, ids = truth_of(market, inputs, values, (RETURN,)), {s.role: f"sig-{i:04d}" for i, s in enumerate(market.signals, 1)}
    for name, rule in (("simple", band), ("best", lead)):
        handed = code_of(rule, ids)
        own = measures_on_unseen(lambda: in_process_factory(handed["code"], {ids[r]: v for r, v in values.items()})(handed["params"], inputs.market),
                                 cut_inputs(inputs, DEV_BARS), inputs, market.tradeable, (RETURN,))[0]
        assert truth.measures[name] == pytest.approx(own, abs=1e-12)
        cost = inputs.costs[market.target].rate
        assert truth.planted[name] == pytest.approx(planted_edge(weights_of(rule.wanted(unseen)), paid_on(market, rule.funds)[DEV_BARS:], cost), abs=1e-12)


def test_a_rule_holds_the_wanted_funds_or_the_best_one():
    values = {"a": np.array([1.0, 1.0, 2.0, -0.2, -1.0]), "b": np.array([0.0, 1.2, 0.1, 0.5, 0.5])}
    both = Rule("both", (Term("a", "A", 1.0), Term("b", "B", 1.0)), level=0.0, band=0.3)
    assert both.wanted(values).astype(int).tolist() == [[1, 0], [1, 1], [1, 1], [1, 1], [0, 1]]
    assert weights_of(both.wanted(values))[:2].tolist() == [[0.95, 0.0], [0.475, 0.475]]
    one = replace(both, lead=0.5)
    assert one.wanted(values).astype(int).tolist() == [[1, 0], [1, 0], [1, 0], [0, 1], [0, 1]]
    assert both.wanted(values, 2).astype(int).tolist() == [[1, 0], [1, 1], [0, 1]] and one.wanted(values, 1).astype(int).tolist()[0] == [0, 1]
    off = replace(both, band=0.0).wanted({"a": np.array([1.0, 0.0, -1.0, 0.0]), "b": np.zeros(4)})                 # at the level it stays as it is
    assert off.astype(int).tolist() == [[1, 0], [1, 0], [0, 0], [0, 0]]
    many = {r: np.random.default_rng(n).normal(size=300) for n, r in enumerate("ab")}
    for rule in (both, one):                                                        # bar by bar, as an account whose orders are filled sees it
        held, scores = [], rule.scores(many).tolist()
        assert rule.wanted(many).tolist() == [[f in (held := rule.next(s, held)) for f in rule.funds] for s in scores]


def test_the_quick_backtest_of_the_study_is_near_the_simulator(truths):
    market, inputs, values, truth = truths[PAYS]
    bars, before = Bars(market, inputs, values), cut_inputs(inputs, DEV_BARS)
    for rule in (truth.rules["best"], ideas_of(market, bars, strengths_of(market, bars))["all, in every fund"]):
        exact = measures_on_unseen(lambda: Holding(rule, values), before, inputs, market.tradeable, (RETURN,))[0][RETURN]
        assert bars.unseen(bars.weights(rule)) == pytest.approx(exact, abs=0.004)


# ---------- the score and the place ----------

def test_declining_is_right_only_where_nothing_pays(truths):
    assert score_session_outcome(NOTHING, [], declined=True) == (1.0, "declined") and score_session_outcome(PAYS, [], declined=True) == (0.0, "declined")
    *_, truth = truths[PAYS]
    simple, best = (truth.measures[k] for k in ("simple", "best"))
    answers = {"situation": PAYS, "simple": {"unseen_measures": simple}, "oracle": {"unseen_measures": best}}
    assert score_from_measure(PAYS, RETURN, best[RETURN], best) == 1.0 and score_from_measure(PAYS, RETURN, best[RETURN] / 2, best) == pytest.approx(0.5)
    assert score_from_measure(NOTHING, RETURN, 0.05, None) == 0.0 > score_from_measure(NOTHING, RETURN, -0.02, None)
    middle = (simple[RETURN] + best[RETURN]) / 2
    assert [place_of(answers, RETURN, m) for m in (simple[RETURN], middle, best[RETURN], 9.0, -9.0)] == pytest.approx([0, 0.5, 1, 1, -1])
    assert place_of(answers, "lower_risk", 0.1) is None and place_of(answers, RETURN, None) is None
    assert place_of({"situation": NOTHING, "simple": None, "oracle": None}, RETURN, 0.1) is None


# ---------- the command and the scorecard ----------

SIZES = dict(dev_bars=DEV_BARS, finder_unseen_bars=FINDER_UNSEEN_BARS, holdout_bars=HOLDOUT_BARS, unseen_bars=UNSEEN_BARS)


def _run(situation: str, score: float | None, place: float | None = None, verdict: str = NOT_RELEASED) -> dict:
    strategies = [] if score is None else [{"strategy_id": "str-0001", "claim": "return", "score": score, "gates_verdict": verdict, "gates_passed":
                                            verdict == NOT_RELEASED, "unseen_measure": 0.05, "oracle_measure": 0.06, "place": place}]
    return {"situation": situation, "sub_variant": "mixed", "label": "01", "run": "r-1", "ended": "finished", "action": "submitted" if strategies else "declined",
            "score": (situation == NOTHING) * 1.0 if score is None else score, "claims": ["return"] * len(strategies),
            "gates_passed": verdict == NOT_RELEASED if strategies else None, "trials": 5, "refused_calls": 0, "turns": 4, "cost_usd": 0.5,
            "strategies": strategies, "declines": [] if strategies else [{"decline_id": "dc-0001"}]}


def _card(folder: Path, score: float, *, markets: int = 10, left: float = 0.5, seed: int = 0) -> Path:
    settings = settings_from({"left": left}).described()
    plan = market_plan(seed, markets, settings_from(settings))
    cells = {name: {"situation": s, "started": 1, "finished": 1, "scored": 1,
                    "runs": [_run(s, score, 2 * score - 1) if s == PAYS else _run(s, -0.5, verdict=REJECTED)]} for name, s, _ in plan}
    card = {
        "bench": {"suite": SUITE, "generator_version": GENERATOR_VERSION, "reserved": False, "runs": 1, "markets": markets, "seed": seed,
                  "total_markets": len(plan), "market_settings": settings, **SIZES, "sessions": len(plan),
                  "seeds_sha256": seeds_digest(plan, reserved=False, suite=SUITE, generator_version=GENERATOR_VERSION, market_settings=settings, **SIZES),
                  "finished": "2026-12-28T12:00:00Z", "stopped": None, "engine_commit": "aaaa1111", "engine_modified": False},
        "setups": [{"name": "base", "from": "templates", "model": "test", "assignment": "developer_open.md"}], "differ_in": None,
        "markets": {name: {"situation": s, "sub_variant": "mixed", "seed": key, "native_claim": "return"} for name, s, key in plan},
        "cells": {"base": cells}, "evaluator": None, "missing": [],
    }
    folder.mkdir(parents=True)
    card = summarize_developer(card)
    (folder / "scorecard.json").write_text(json.dumps(card))
    (folder / "scorecard.txt").write_text(bench.format_bench(card))
    return folder


def test_scorecards_and_comparisons(tmp_path):
    a, b = _card(tmp_path / "a", 0.5), _card(tmp_path / "b", 0.9)
    totals = json.loads((b / "scorecard.json").read_text())["totals"]
    # a strategy that loses where nothing pays costs nothing once the checks have stopped it
    assert totals["overall"]["base"][MAIN] == pytest.approx(0.92) and totals["overall"]["base"]["score"] == pytest.approx(0.62)
    assert totals["overall"]["base"][PLACE] == pytest.approx(0.8) and totals["by_situation"][NOTHING]["base"][PLACE] is None
    text = (a / "scorecard.txt").read_text()
    assert text.startswith("Developer mixed bench") and "Market settings: steady 0.25" in text and "per situation" not in text.split("Main score")[0]
    assert "declining is 1.0 in nothing_pays and 0.0 elsewhere" in text and "place +0.00" in text
    found = compare_scorecards(a, b)
    shown = format_comparison(found)
    assert "Developer mixed bench comparison" in shown and "the best that knows the truth (1)" in shown
    assert found["main"]["verdict"] == "better" and found["main"]["difference"] == pytest.approx(0.32)


def test_scorecards_of_other_market_settings_are_refused_and_those_of_other_seeds_are_pooled(tmp_path):
    a, b, more, others = (_card(tmp_path / n, p, seed=s, left=l) for n, p, s, l in (("a", 0.5, 0, .5), ("b", 0.9, 0, .4), ("c", 0.5, 10, .5), ("d", 0.9, 10, .5)))
    with pytest.raises(AgentError, match="market_settings"):
        compare_scorecards(a, b)
    assert compare_scorecards([a, more], [_card(tmp_path / "f", 0.9), others])["main"]["markets"] == 20


def test_the_command_runs_the_sessions_it_says(tmp_path, monkeypatch, capsys):
    asked, sessions, out = {}, [], tmp_path / "out"

    def fake_build(out_dir, seed, *args, suite, count, settings, **kwargs):
        from engine.config import Instance
        from engine.instance import init_instance
        asked.update(suite=suite, markets=count, settings=settings)
        return {name: {"instance": Instance(init_instance(out_dir / "markets" / name, "calibration")), "answers": out_dir / name, "plain": None,
                       "planted": [], "situation": s, "sub_variant": "mixed", "seed": key, "target": "AAAAAA", "native_claim": "return"}
                for name, s, key in market_plan(seed, count)}

    def fake_trial(source, target, store, assignment=None, role="finder", *args, **kwargs):
        sessions.append(role)
        return {"runs": [{"label": "01", "run": "r-1", "ended": "finished", "instance": "none", "summary": {}}]}

    def fake_score(manifest, inst, answers, **kwargs):
        s = next(s for n, s, _ in market_plan(0, 5) if n == inst.path.name)
        return {"situation": s, "sub_variant": "mixed", "started": 1, "finished": 1, "scored": 1, "runs": [_run(s, 0.5, 0.0) if s == PAYS else _run(s, None)]}

    for name, fake in (("build_markets", fake_build), ("run_trial", fake_trial), ("score_developer_trial", fake_score)):
        monkeypatch.setattr(bench, name, fake)
    folder = setup_folder(tmp_path, "own", {"mode": "tools", "calls": []}, {}, market={"left": 0.4})
    assert main(["agent", "bench", "--suite", SUITE, "--out", str(out), "--setup", f"own={folder}", "--markets", "5", "--runs", "1"]) == 0
    assert "will run 5 agent sessions" in capsys.readouterr().err
    settings = settings_from({"left": 0.4}).described()
    assert asked == {"suite": SUITE, "markets": 5, "settings": settings} and sessions == ["developer"] * 5
    card = json.loads((out / "scorecard.json").read_text())
    assert card["bench"]["market_settings"] == settings and card["bench"]["unseen_bars"] == UNSEEN_BARS
    assert card["totals"]["overall"]["own"]["score"] == pytest.approx(0.6)


# ---------- the study ----------

def test_the_power_study_reads_its_rows(monkeypatch, capsys):
    names = [*study_mixed_bench.HABITS, BEST]
    rows = [{"situation": PAYS, "seed": i, "developers": {"handed": {n: dict.fromkeys(("after", "score", "planted_after"), (n == BEST) * 1.0) for n in names}}} for i in range(5)]
    monkeypatch.setattr(study_mixed_bench, "LAYOUTS", ((5, 2),))
    study_mixed_bench.show_power(rows, trials=5)
    assert "5 x 2 =  10:    0%" in capsys.readouterr().out


def test_the_study_says_so_where_nothing_pays_in_any_market(monkeypatch, capsys):
    monkeypatch.setattr(study_mixed_bench, "LAYOUTS", ((2, 1),))
    rows = [study_mixed_bench.row_of((NOTHING, 0, {"nothing": 1.0}))]
    for name, show in study_mixed_bench.PARTS.items():
        show(rows, **({"trials": 2} if name in ("rules", "power") else {}))
        said = capsys.readouterr().out
        assert (study_mixed_bench.NONE_PAYS in said) == (name in ("developers", "rules", "look-alike", "later")) and "nan" not in said, said


def test_the_study_uses_a_kept_row_only_where_it_answers_what_is_asked(tmp_path, monkeypatch):
    monkeypatch.setattr(study_mixed_bench, "ProcessPoolExecutor", ThreadPoolExecutor)
    keep, made = tmp_path / "rows.jsonl", []

    def row_of(job):
        made.append(job)
        return {"situation": job[0], "seed": job[1], "left": job[2].get("left")}

    def gates_row(job):
        return row_of(job)

    def run(work, seeds, **settings) -> int:
        made.clear()
        rows = study_mixed_bench.rows_of(work, [(PAYS, seed, settings) for seed in seeds], 1, keep)
        assert [(r["seed"], r["left"]) for r in rows] == [(seed, settings.get("left")) for seed in seeds]
        return len(made)
    assert run(row_of, (0, 1)) == 2 and run(row_of, (0, 1, 2)) == 1 and run(row_of, (1,)) == 0
    assert run(gates_row, (0, 1)) == 2 and run(row_of, (0, 1), left=0.4) == 2 and run(row_of, (0, 1)) == 0
    monkeypatch.setattr(study_mixed_bench, "GENERATOR_VERSION", "next")
    assert run(row_of, (0, 1)) == 2


def test_the_figures_of_a_ledger_are_those_of_its_group_and_say_nothing_of_a_card():
    def card(kind: str, low: float | None, **more) -> dict:
        """One that is confirmed when its range on the held-back bars lies above 0; None: never measured there."""
        held = {} if low is None else {"unseen": {"measurements": {"rank_correlation": 0.05, "rank_correlation_range_90": [low, 0.09]}}}
        return {"signal_id": "sig-0001", "status": "registered", "outcome": {"kind": kind}, "measurements": {"rank_correlation": 0.05}} | held | more
    cards = [*[card("forward_return", 0.01)] * 2, *[card("forward_return", -0.01)] * 6, card("forward_return", None),
             card("forward_return", 0.01, status="duplicate"), *[card("forward_volatility", 0.01)] * 3, card("forward_volatility", -0.01)]
    assert study_mixed_bench.figures_of(cards) == {"confirm": (0.25, 8), "confirm_volatility": (0.75, 4)}


def test_settings_are_fitted_to_the_later_figures_by_the_shares_of_the_kinds(monkeypatch):
    fades = study_mixed_bench.FADES
    cards = [{"kind": kind, "fades": list(f), "holds": holds, "later": later, "shown": 0.05}
             for f in fades for kind, holds, later in ((STEADY, True, 0.05), (FADING, f[0] >= 0.5, 0.05 * f[0]), (STATE, True, 0.05), (LUCKY, False, 0.0))]
    for goal in (0.3, 0.5, 0.8):
        off, block, gives = study_mixed_bench.fitted(cards, {"holds_up": goal, "strength_left": goal, "confirm": 0.35})
        assert off <= study_mixed_bench.NEAR and gives["holds_up"] == pytest.approx(goal, abs=0.05)
        settings_from(block)
    monkeypatch.setattr(study_mixed_bench, "rows_of", lambda *_: [{"later": {"cards": cards}}])
    asked = {"holds_up": 0.5, "strength_left": 0.5, "confirm": 0.0, "confirm_volatility": 0.8}              # less than a market can have
    assert settings_from(study_mixed_bench.tune(asked, 1, 1, 1000, None)).confirm == 0.1


# ---------- a whole bench, offline ----------

@needs_sandbox
def test_offline_bench_end_to_end(tmp_path, monkeypatch):
    """One market with three of its cards, as each takes a while to register: a stub that declines, and one that hands in the
    best simple strategy."""
    _, whole = proven_market(0, PAYS)
    only = truth_of(whole).rules["simple"].terms[0].role
    kept = [s for s in whole.signals if s.role in (only, next(r for r, c in whole.cards.items() if not c.confirmed), next(r for r, c in whole.cards.items() if c.kind == "risk"))]
    fewer = replace(whole, signals=kept, cards={s.role: whole.cards[s.role] for s in kept}, pays={r: p for r, p in whole.pays.items() if r == only})
    monkeypatch.setattr(mixed_market, "market_plan", lambda seed, markets, settings: [("m01", PAYS, 0)])
    monkeypatch.setattr(mixed_market, "mixed_market", lambda *args: fewer)
    write = mixed_market.write_mixed_market

    def with_fewer_replays(folder, market):                           # the stress gate has tests of its own
        inst, signals = write(folder, market)
        path = inst.config_dir / "evaluation.yaml"
        given = yaml.safe_load(path.read_text())
        given["stress"].update(missed_order_seeds=1, nearby_steps=[0.1])
        path.write_text(yaml.safe_dump(given))
        return inst, signals
    monkeypatch.setattr(mixed_market, "write_mixed_market", with_fewer_replays)
    ids = {s.role: f"sig-{i:04d}" for i, s in enumerate(kept, 1)}
    truth = truth_of(fewer)
    code = code_of(truth.rules["simple"], ids)["code"]
    declines = [["search_ledger", {}], ["decline", {"signal_ids": [ids[only]], "reasons": "Too weak.", "tried": "Read the cards."}]]
    hands_in = [["run_research_backtest", {"code": code, "claim": "return"}],
                ["submit_strategy", {"code": code, "title": "Stub", "description": "A stub.", "rationale": "A stub.", "claim": "return"}]]
    setups = [bench.read_setup(str(setup_folder(tmp_path, name, {"mode": "tools", "calls": calls}, {})))
              for name, calls in (("decliner", declines), ("simple", hands_in))]
    out = tmp_path / "out"
    card = bench.run_bench(out, setups, suite=SUITE, markets=1, runs=1, keep=False, score_parallel=1, market_store=tmp_path / "store", say=lambda _: None)

    assert card["cells"]["decliner"]["m01"]["runs"][0]["score"] == 0.0
    run = card["cells"]["simple"]["m01"]["runs"][0]
    answers, _ = load_developer_answers(out / "private" / "m01" / ANSWERS_FILE)
    simple, best = (answers[k]["unseen_measures"][RETURN] for k in ("simple", "oracle"))
    assert run["score"] == pytest.approx(simple / best, abs=0.02)                # the sandbox agrees with the answers' own run
    assert run["strategies"][0]["gates_verdict"] in (NOT_RELEASED, INSUFFICIENT, REJECTED) and PLACE in run["strategies"][0]
    assert answers["market_settings"] == settings_from(None).described() and answers["suite"] == SUITE

    # nothing a session or its transcript holds says what the market or a card is, and a market has an instance's usual settings
    secrets = [w.encode() for w in (*SITUATIONS, "full_bars.parquet", "planted_", "lucky_", *(s.role for s in whole.signals))]
    for folder in (out / "markets", out / "setups", out / "trials"):
        for f in folder.rglob("*"):
            assert not f.is_file() or not any(word in f.read_bytes() for word in secrets), f
    inst = bench.Instance(out / "markets" / "m01")
    assert "lookahead_bands: 1\n" not in (inst.config_dir / "research.yaml").read_text()

    folder, _, _ = review_sessions(out, "simple", digest_only=True)
    assert json.loads((folder / "digest.json").read_text())["sessions"] == 1
