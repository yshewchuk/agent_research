"""`--suite developer-deep`: markets in which a more complex strategy can pay, each with a twin in which it cannot."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from engine.agents import AgentError, bench, deeper_market, deeper_scoring
from engine.agents.deeper_market import (ALWAYS, CARDS, DEV_BARS, EXITS, FINDER_UNSEEN_BARS, GENERATOR_VERSION, HOLDOUT_BARS,
                                         MANY, NO_EXITS, ONE, SITUATIONS, STATE, SUITE, TWIN, UNSEEN_BARS, _ar1, _payoff, _Plan,
                                         _Stretch, market_plan, proven_market, settings_from, settled_market)
from engine.agents.deeper_scoring import (CLEAR, Holding, Rule, code_of, held, inputs_of, place_of, planted_edge, rules_of, stopped, truth_of,
                                          values_of)
from engine.agents.developer_market import STARTING_CASH
from engine.agents.developer_scorecard import MAIN, PLACE, seeds_digest, summarize_developer
from engine.agents.developer_scoring import (ANSWERS_FILE, load_developer_answers, measures_on_unseen, score_from_measure,
                                             score_session_outcome)
from engine.agents.graded_scorecard import compare_scorecards, format_comparison
from engine.agents.session_review import review_sessions
from engine.cli import main
from engine.gates import RETURN, cut_inputs
from engine.gates.core import INSUFFICIENT, NOT_RELEASED, in_process_factory
from engine.sim.accounting import simulate
from engine.sim.declared import undeclared_numbers
from tests import study_deeper_bench
from tests.study_deeper_bench import BEST, ideas_of
from tests.test_bench import needs_sandbox, setup_folder


# ---------- the markets ----------

@pytest.fixture(scope="module")
def markets():
    """One market of each kind, as a bench uses it."""
    return {kind: proven_market(0, kind) for kind in SITUATIONS}


@pytest.fixture(scope="module")
def truths(markets):
    out = {}
    for kind, market in markets.items():
        inputs = inputs_of(market)
        out[kind] = (market, inputs, values_of(market, inputs), inputs.market.column(market.target, "close"), truth_of(market, inputs))
    return out


def test_every_kind_of_market_has_the_same_shape(markets):
    def shape(m):
        cards = sorted((s.kind, s.horizon, s.role.startswith("unconfirmed"), s.symbol == m.target, len(s.code.splitlines())) for s in m.signals)
        return len(m.tradeable), len(m.references), len(m.days), len(m.bars), cards
    assert len({repr(shape(m)) for m in markets.values()}) == 1
    assert all(len(m.signals) == CARDS and len({s.title for s in m.signals}) == CARDS for m in markets.values())
    for market in markets.values():
        assert not any(word in repr((s.code, s.title, s.predicts, s.reason)) for s in market.signals for word in SITUATIONS)


def test_a_seed_gives_the_same_market_and_its_development_bars_do_not_hang_on_the_unseen_ones():
    settled = settled_market(3, STATE)
    first, second, again = settled.with_unseen(0), settled.with_unseen(1), settled_market(3, STATE).with_unseen(0)
    assert first.bars.equals(again.bars) and first.signals == again.signals and first.signals == second.signals
    seen = first.days[DEV_BARS - 1]
    before, after = (lambda b: b[b.date <= seen].reset_index(drop=True)), (lambda b: b[b.date > seen].close.to_numpy())
    assert before(first.bars).equals(before(second.bars)) and not np.allclose(after(first.bars), after(second.bars))


def test_a_twin_deals_out_the_same_payoffs_day_by_day():
    """The signal pays the same on average on each side of its middle, so its card is the same. In the situation the good days hang
    together, over a spell or within the state, and in the twin they do not."""
    rng, n = np.random.default_rng(5), 60_000
    bars, x = _Stretch.drawn(rng, n), _ar1(rng, n, deeper_market.SLOW)
    plan = _Plan(situation=EXITS, settings=settings_from({"left": 1.0}), real=(deeper_market.MAIN,), side=1, target=0, betas=np.ones(6), own_vol=np.ones(6),
                 drifts=np.zeros(6), starts=np.ones(6))
    for situation, twin in ((EXITS, NO_EXITS), (STATE, ALWAYS)):
        a, b = (_payoff(replace(plan, situation=kind), {deeper_market.MAIN: x}, bars) for kind in (situation, twin))
        high = x > 0.5
        assert a[high].mean() == pytest.approx(deeper_market.PAY, rel=0.25) and b[high].mean() == pytest.approx(deeper_market.PAY, rel=0.1)
        assert np.quantile(np.abs(a[high]), (0.1, 0.9)) == pytest.approx(np.quantile(np.abs(b[high]), (0.1, 0.9)), rel=0.05)
        on = high[1:] & high[:-1]
        assert np.corrcoef(a[1:][on], a[:-1][on])[0, 1] > 0.8 > 0.2 > np.corrcoef(b[1:][on], b[:-1][on])[0, 1]


def test_the_structure_pays_in_a_situation_and_costs_in_its_twin(truths):
    for kind, (market, *_, truth) in truths.items():
        simple, deep = truth.simple_measures[RETURN], truth.deep_measures[RETURN]
        assert truth.holds and truth.twin == market.twin == (kind in TWIN.values())
        assert deep >= simple + CLEAR if kind in TWIN else deep <= simple
        assert truth.simple.simple and len(truth.simple.weights) == 1 and not truth.simple.stop and not truth.simple.state
        assert truth.best[1][RETURN] == max(simple, deep) >= 0.02


def test_the_best_rules_are_chosen_by_what_is_planted_and_not_by_the_prices(truths):
    market, inputs, values, close, truth = truths[MANY]
    edges = {r: planted_edge(rule.wanted(values, close, DEV_BARS), market.pays[DEV_BARS:], 0.001)
             for r, rule in enumerate(rules_of(market, values)) if rule.simple}
    assert rules_of(market, values)[max(edges, key=edges.get)] == truth.simple


@pytest.mark.parametrize("kind", [EXITS, STATE, MANY])
def test_the_text_of_a_rule_is_the_rule_and_declares_its_numbers(truths, kind):
    market, inputs, values, close, truth = truths[kind]
    bars, ids = 400, {s.role: f"sig-{i:04d}" for i, s in enumerate(market.signals, 1)}
    short = cut_inputs(inputs, bars)
    turning = [r for r in rules_of(market, values) if r.state]                       # inside the state only, and turned round outside it
    for rule in (truth.simple, truth.deep, *turning[:2]):
        handed = code_of(rule, market.target, ids)
        assert not undeclared_numbers(handed["code"])
        run = simulate(short, in_process_factory(handed["code"], {ids[r]: v[:bars] for r, v in values.items()})(handed["params"], short.market),
                       starting_cash=STARTING_CASH)
        own = simulate(short, Holding(rule, values, close, market.target), starting_cash=STARTING_CASH)
        assert np.allclose(run.equity, own.equity) and len(run.fills) == len(own.fills) > 5
        assert np.array_equal(rule.with_params(rule.params()).wanted(values, close), rule.wanted(values, close))


@pytest.mark.parametrize("kind", [MANY, EXITS, STATE])
def test_the_answers_measure_is_what_their_own_text_earns_from_cash(truths, monkeypatch, kind):
    """The unseen bars are traded from cash. A rule whose band would have held the fund over their start is out of it there, as its text is."""
    market, inputs, values, close, _ = truths[kind]
    role = market.real[-1]
    start = values[role][DEV_BARS]
    sign = next(w for w in (1, -1) if held(w * values[role], w * start, 0.25)[DEV_BARS])                     # bought before, and between the ends of the band now
    rule = Rule("over the start", True, {role: sign}, sign * start, 0.25)
    monkeypatch.setattr(deeper_scoring, "rules_of", lambda *_: [rule, replace(rule, simple=False)])
    handed = code_of(rule, market.target, {role: "sig-0001"})
    own = measures_on_unseen(lambda: in_process_factory(handed["code"], {"sig-0001": values[role]})(handed["params"], inputs.market),
                             cut_inputs(inputs, DEV_BARS), inputs, market.tradeable, (RETURN,))[0]
    assert truth_of(market, inputs).simple_measures == pytest.approx(own, abs=1e-12)


def test_a_stop_ends_a_spell_and_a_band_holds_on():
    on = np.array([0, 1, 1, 1, 1, 0, 1, 1], dtype=bool)
    close = np.array([10, 10, 9.9, 9.6, 10.5, 9, 8, 8.1])
    assert stopped(on, close, 0.03).astype(int).tolist() == [0, 1, 1, 0, 0, 0, 1, 1]
    score = np.array([0.1, 0.3, 0.1, -0.2, -0.3, 0.2])
    assert held(score, 0.0, 0.25).astype(int).tolist() == [0, 1, 1, 1, 0, 0]
    rule = Rule("a band", True, {"card": 1}, 0.0, 0.25)
    assert [rule.wanted({"card": score}, close, start).astype(int).tolist() for start in (0, 1, 2)] == [[0, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0], [0, 0, 0, 0]]
    stop = Rule("a stop", False, {"card": 1}, 0.5, stop=0.03)                               # it knows the closes before the start
    assert stop.wanted({"card": on.astype(float)}, close, 3).astype(int).tolist() == [0, 0, 0, 1, 1]


def test_market_plan_is_balanced_and_its_names_say_nothing():
    plan = market_plan(4, 3)
    assert sorted((s, k) for _, s, k in plan) == sorted((s, k) for s in SITUATIONS for k in (4, 5, 6))
    assert [n for n, _, _ in plan] == [f"m{i:02d}" for i in range(1, 19)] and [s for _, s, _ in plan] != sorted(s for _, s, _ in plan)
    assert plan == market_plan(4, 3) != market_plan(5, 3)


# ---------- settings ----------

def test_settings_are_checked_and_change_the_markets():
    assert settings_from(None).described() == {"strength": 1.0, "left": 0.5, "overlap": 0.6}
    for bad in ({"left": 2}, {"left": True}, {"strength": "high"}, {"half": 1}, ["left"]):
        with pytest.raises(AgentError):
            settings_from(bad)
    usual, more = (settled_market(1, ONE, settings_from(s)).with_unseen(0) for s in (None, {"left": 1.0}))
    assert np.abs(more.pays[DEV_BARS:]).mean() > 1.5 * np.abs(usual.pays[DEV_BARS:]).mean()
    assert usual.bars[usual.bars.date <= usual.days[DEV_BARS - 1]].equals(more.bars[more.bars.date <= more.days[DEV_BARS - 1]])


def test_market_settings_of_set_ups_must_agree_and_belong_to_this_suite(tmp_path):
    first, second = (bench.read_setup(str(setup_folder(tmp_path, n, {"mode": "tools", "calls": []}, {}, market=m)))
                     for n, m in (("first", {"left": 0.4}), ("second", {"left": 0.6})))
    with pytest.raises(AgentError, match="must be the same"):
        bench.run_bench(tmp_path / "out", [first, second], suite=SUITE, say=lambda _: None)
    with pytest.raises(AgentError, match="only for --suite developer-deep"):
        bench.run_bench(tmp_path / "out", [first], suite="developer", say=lambda _: None)
    with pytest.raises(AgentError, match="uses 4000 development bars"):
        bench.run_bench(tmp_path / "out", [first], suite=SUITE, bars=3000, say=lambda _: None)
    assert not (tmp_path / "out").exists()


# ---------- the score and the place ----------

def test_the_score_is_a_share_of_the_best_and_the_place_lies_between_the_two(truths):
    for kind, (*_, truth) in truths.items():
        answers = {"situation": kind, "simple": {"unseen_measures": truth.simple_measures}, "with_structure": {"unseen_measures": truth.deep_measures}}
        simple, deep = truth.simple_measures[RETURN], truth.deep_measures[RETURN]
        best = truth.best[1]
        assert score_from_measure(kind, RETURN, best[RETURN], best) == 1.0
        assert score_session_outcome(kind, [], declined=True) == (0.0, "declined")
        if kind in TWIN:
            assert 0 < score_from_measure(kind, RETURN, simple, best) <= 0.75
            assert [place_of(answers, RETURN, m) for m in (simple, deep, (simple + deep) / 2, 9.0, -9.0)] == pytest.approx([0, 1, 0.5, 1, -1])
        else:
            assert place_of(answers, RETURN, simple) is None
        assert place_of(answers, "lower_risk", 0.1) is None and place_of(answers, RETURN, None) is None


def test_simulated_developers_are_told_nothing_of_the_kind(truths):
    """They hand in the same sorts of strategies in a market and its twin; only what the data says differs."""
    for situation, twin in TWIN.items():
        a, b = ({n: (len(r.weights), r.stop, bool(r.state)) for n, r in ideas_of(m, i, v, c).items()}
                for m, i, v, c, _ in (truths[situation], truths[twin]))
        for name in ("always simple", "always combines", "always a stop", "always a state", "always all three"):
            assert a[name] == b[name]


# ---------- the command and the scorecard ----------

SIZES = dict(dev_bars=DEV_BARS, finder_unseen_bars=FINDER_UNSEEN_BARS, holdout_bars=HOLDOUT_BARS, unseen_bars=UNSEEN_BARS)


def _run(situation: str, score: float | None, place: float | None = None, verdict: str = NOT_RELEASED) -> dict:
    strategies = [] if score is None else [{"strategy_id": "str-0001", "claim": "return", "score": score, "gates_verdict": verdict, "gates_passed":
                                            verdict == NOT_RELEASED, "unseen_measure": 0.05, "oracle_measure": 0.06, "place": place}]
    return {"situation": situation, "sub_variant": "twin" if situation in TWIN.values() else "structure", "label": "01", "run": "r-1",
            "ended": "finished", "action": "submitted" if strategies else "declined", "score": score or 0.0, "claims": ["return"] * len(strategies),
            "gates_passed": verdict == NOT_RELEASED if strategies else None, "trials": 5, "refused_calls": 0, "turns": 4, "cost_usd": 0.5,
            "strategies": strategies, "declines": [] if strategies else [{"decline_id": "dc-0001"}]}


def _card(folder: Path, place: float, *, markets: int = 4, left: float = 0.5, seed: int = 0) -> Path:
    plan, settings = market_plan(seed, markets), settings_from({"left": left}).described()
    cells = {name: {"situation": s, "started": 1, "finished": 1, "scored": 1,
                    "runs": [_run(s, 0.5 + place / 2 if s in TWIN else 1.0, place if s in TWIN else None)]} for name, s, _ in plan}
    card = {
        "bench": {"suite": SUITE, "generator_version": GENERATOR_VERSION, "reserved": False, "runs": 1, "markets": markets, "seed": seed,
                  "total_markets": len(plan), "market_settings": settings, **SIZES, "sessions": len(plan),
                  "seeds_sha256": seeds_digest(plan, reserved=False, suite=SUITE, generator_version=GENERATOR_VERSION, market_settings=settings, **SIZES),
                  "finished": "2026-12-28T12:00:00Z", "stopped": None, "engine_commit": "aaaa1111", "engine_modified": False},
        "setups": [{"name": "base", "from": "templates", "model": "test", "assignment": "developer_open.md"}], "differ_in": None,
        "markets": {name: {"situation": s, "sub_variant": "none", "seed": key, "native_claim": "return"} for name, s, key in plan},
        "cells": {"base": cells}, "evaluator": None, "missing": [],
    }
    folder.mkdir(parents=True)
    card = summarize_developer(card)
    (folder / "scorecard.json").write_text(json.dumps(card))
    (folder / "scorecard.txt").write_text(bench.format_bench(card))
    return folder


def test_scorecards_and_comparisons_show_the_place_by_situation_and_twin(tmp_path):
    a, b = _card(tmp_path / "a", 0.0), _card(tmp_path / "b", 1.0)
    totals = json.loads((b / "scorecard.json").read_text())["totals"]
    assert totals["overall"]["base"][PLACE] == 1.0 and totals["overall"]["base"][MAIN] == 1.0
    assert totals["by_situation"][EXITS]["base"][PLACE] == 1.0 and totals["by_situation"][NO_EXITS]["base"][PLACE] is None
    text = (a / "scorecard.txt").read_text()
    assert text.startswith("Developer deep bench") and "Market settings: strength 1, left 0.5, overlap 0.6." in text
    assert "place +0.00" in text and "declining is 0.0;" in text and f"the twin of {STATE} is {ALWAYS}" in text
    found = compare_scorecards(a, b)
    shown = format_comparison(found)
    assert "Developer deep bench comparison" in shown and "place between the best simple strategy (0)" in shown
    assert found["main"]["verdict"] == "better" and found["main"]["difference"] == pytest.approx(0.25)


def test_scorecards_of_other_market_settings_are_refused_and_those_of_other_seeds_are_pooled(tmp_path):
    a, b, more, others = (_card(tmp_path / n, p, seed=s, left=l) for n, p, s, l in (("a", 0, 0, .5), ("b", 1, 0, .4), ("c", 0, 4, .5), ("d", 1, 4, .5)))
    with pytest.raises(AgentError, match="market_settings"):
        compare_scorecards(a, b)
    with pytest.raises(AgentError, match="different market_settings"):
        compare_scorecards([a, _card(tmp_path / "e", 0, seed=4, left=.4)], [a, more])
    assert compare_scorecards([a, more], [_card(tmp_path / "f", 1), others])["main"]["markets"] == 48


def test_the_command_runs_the_sessions_it_says(tmp_path, monkeypatch, capsys):
    asked, sessions, out = {}, [], tmp_path / "out"

    def fake_build(out_dir, seed, *args, suite, count, settings, **kwargs):
        from engine.config import Instance
        from engine.instance import init_instance
        asked.update(suite=suite, markets=count, settings=settings)
        return {name: {"instance": Instance(init_instance(out_dir / "markets" / name, "calibration")), "answers": out_dir / name, "plain": None,
                       "planted": [], "situation": s, "sub_variant": "none", "seed": key, "target": "AAAAAA", "native_claim": "return"}
                for name, s, key in market_plan(seed, count)}

    def fake_trial(source, target, store, assignment=None, role="finder", *args, **kwargs):
        sessions.append(role)
        return {"runs": [{"label": "01", "run": "r-1", "ended": "finished", "instance": "none", "summary": {}}]}

    def fake_score(manifest, inst, answers, **kwargs):
        s = next(s for n, s, _ in market_plan(0, 1) if n == inst.path.name)
        return {"situation": s, "sub_variant": "none", "started": 1, "finished": 1, "scored": 1, "runs": [_run(s, 0.5, 0.0 if s in TWIN else None)]}

    for name, fake in (("build_markets", fake_build), ("run_trial", fake_trial), ("score_developer_trial", fake_score)):
        monkeypatch.setattr(bench, name, fake)
    folder = setup_folder(tmp_path, "own", {"mode": "tools", "calls": []}, {}, market={"left": 0.4})
    assert main(["agent", "bench", "--suite", SUITE, "--out", str(out), "--setup", f"own={folder}", "--markets", "1"]) == 0
    assert "will run 6 agent sessions" in capsys.readouterr().err
    settings = {"strength": 1.0, "left": 0.4, "overlap": 0.6}
    assert asked == {"suite": SUITE, "markets": 1, "settings": settings} and sessions == ["developer"] * 6
    card = json.loads((out / "scorecard.json").read_text())
    assert card["bench"]["market_settings"] == settings and card["bench"]["unseen_bars"] == UNSEEN_BARS
    assert card["totals"]["overall"]["own"]["score"] == pytest.approx(0.5)


def test_the_power_study_reads_its_rows(monkeypatch, capsys):
    names = [*study_deeper_bench.HABITS, BEST]
    rows = [{"situation": s, "seed": i, "developers": {n: {"after": (n == BEST) * 1.0, "score": 0.0 if n != BEST else 1.0} for n in names}}
            for s in SITUATIONS for i in range(3)]
    monkeypatch.setattr(study_deeper_bench, "LAYOUTS", ((3, 1),))
    study_deeper_bench.show_power(rows, trials=5)
    assert "3 x 1 =  18:    0%" in capsys.readouterr().out
    study_deeper_bench.show_power([r for r in rows if r["situation"] in (MANY, ONE)], trials=5)
    assert "3 x 1 =   6:    0%" in capsys.readouterr().out


def test_the_study_uses_a_kept_row_only_where_it_answers_what_is_asked(tmp_path, monkeypatch):
    made, shown, keep = [], [], tmp_path / "rows.jsonl"

    def work(part):
        def one(job):
            made.append((part, *job[:2]))
            return {"situation": job[0], "seed": job[1], "deep_verdict": "x", "left": job[2].get("left"), **({"developers": {}} if part == "developers" else {})}
        return one

    monkeypatch.setattr(study_deeper_bench, "ProcessPoolExecutor", ThreadPoolExecutor)
    for part in ("proof", "developers"):
        monkeypatch.setitem(study_deeper_bench.PARTS, part, (work(part), shown.append, *study_deeper_bench.PARTS[part][2:]))

    def run(*more: str) -> list[tuple]:
        made.clear()
        study_deeper_bench.main(["--keep", str(keep), "--seeds", "1", "--kinds", f"{EXITS},{STATE}", *more])
        assert [r["situation"] for r in shown[-1]] == [EXITS, STATE]
        return sorted(made)
    proof, developers = ([(part, kind, 0) for kind in (EXITS, STATE)] for part in ("proof", "developers"))
    assert run("--part", "proof") == proof and run("--part", "proof") == []
    assert run("--part", "developers") == developers and run("--part", "proof") == []          # a proof has no developers in it; they hold the proof
    assert run("--part", "proof", "--gates") == proof
    assert run("--part", "proof", "--left", "0.4") == proof and [r["left"] for r in shown[-1]] == [0.4, 0.4]
    assert run("--part", "proof") == [] and [r["left"] for r in shown[-1]] == [None, None]


@needs_sandbox
def test_offline_bench_end_to_end(tmp_path, monkeypatch):
    """One market with three of its cards, as each takes a while to register: a stub that declines, and one that hands in the
    best simple strategy."""
    whole = proven_market(0, EXITS)
    kept = [s for s in whole.signals if s.role in (*whole.real, "real_risk", "unconfirmed_lucky_10")]
    monkeypatch.setattr(deeper_market, "market_plan", lambda seed, markets: [("m01", EXITS, 0)])
    monkeypatch.setattr(deeper_market, "proven_market", lambda *args: replace(whole, signals=kept))
    write = deeper_market.write_deeper_market

    def with_fewer_replays(folder, market):                           # the stress gate has tests of its own
        inst, signals = write(folder, market)
        path = inst.config_dir / "evaluation.yaml"
        given = yaml.safe_load(path.read_text())
        given["stress"].update(missed_order_seeds=1, nearby_steps=[0.1])
        path.write_text(yaml.safe_dump(given))
        return inst, signals
    monkeypatch.setattr(deeper_market, "write_deeper_market", with_fewer_replays)
    ids = {s.role: f"sig-{i:04d}" for i, s in enumerate(kept, 1)}
    truth = truth_of(whole)
    code = code_of(truth.simple, whole.target, ids)["code"]
    declines = [["list_universe", {}], ["search_ledger", {}],
                ["decline", {"signal_ids": [ids[whole.real[0]]], "reasons": "Too weak.", "tried": "Read the cards."}]]
    hands_in = [["run_research_backtest", {"code": code, "claim": "return"}],
                ["submit_strategy", {"code": code, "title": "Stub", "description": "A stub.", "rationale": "A stub.", "claim": "return"}]]
    setups = [bench.read_setup(str(setup_folder(tmp_path, name, {"mode": "tools", "calls": calls}, {})))
              for name, calls in (("decliner", declines), ("simple", hands_in))]
    out = tmp_path / "out"
    card = bench.run_bench(out, setups, suite=SUITE, markets=1, keep=False, score_parallel=1, market_store=tmp_path / "store", say=lambda _: None)

    assert card["cells"]["decliner"]["m01"]["runs"][0]["score"] == 0.0
    run = card["cells"]["simple"]["m01"]["runs"][0]
    assert run["score"] == pytest.approx(truth.simple_measures[RETURN] / truth.deep_measures[RETURN], abs=0.02)       # the sandbox agrees with the answers' own run
    assert run["strategies"][0][PLACE] == pytest.approx(0.0, abs=0.05) and run["strategies"][0]["gates_verdict"] in (NOT_RELEASED, INSUFFICIENT)
    assert card["totals"]["overall"]["simple"][PLACE] == run["strategies"][0][PLACE]
    answers, _ = load_developer_answers(out / "private" / "m01" / ANSWERS_FILE)
    assert answers["simple"]["unseen_measures"][RETURN] < answers["with_structure"]["unseen_measures"][RETURN] == answers["oracle"]["native_measure"]

    # nothing a session or its transcript holds says which market it was, and a market has an instance's usual settings
    secrets = [w.encode() for w in (*SITUATIONS, "full_bars.parquet", "with_structure", "planted_sign", "unconfirmed_lucky")]
    for folder in (out / "markets", out / "setups", out / "trials"):
        for f in folder.rglob("*"):
            assert not f.is_file() or not any(word in f.read_bytes() for word in secrets), f
    inst = bench.Instance(out / "markets" / "m01")
    assert "lookahead_bands: 1\n" not in (inst.config_dir / "research.yaml").read_text()

    folder, _, _ = review_sessions(out, "simple", digest_only=True)
    assert json.loads((folder / "digest.json").read_text())["sessions"] == 1
