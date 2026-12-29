"""Tests for the earlier-work benchmark (`--suite earlier-work`). No models, real data or network."""
from __future__ import annotations

import copy
import hashlib
import json
import stat
from collections import Counter
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from engine import evaluation
from engine.agents import AgentError, bench, earlier_market as earlier_market_module, earlier_scoring
from engine.agents.developer_market import SITUATIONS as OLD_SITUATIONS, developer_market
from engine.agents.developer_scorecard import HANDED_KEYS, MAIN, _row_values, seeds_digest, summarize_developer
from engine.agents.developer_scoring import (ANSWERS_FILE, _eval_signal_in_process, developer_visible_view, load_developer_answers,
                                             score_after_checks, score_session_outcome)
from engine.agents.earlier_market import (DEV_BARS, FINDER_UNSEEN_BARS, FUNDS, GENERATOR_VERSION, GOOD, HOLDOUT_BARS, MAX_OTHERS, ROOM,
                                          SITUATIONS, SUITE, TOTAL_BARS, UNSEEN_BARS, WAYS, best_version, earlier_market, market_plan,
                                          sound_market, still_pays, strategy_code, write_earlier_market)
from engine.agents.earlier_scoring import (BETTER, LEAST_ROOM, LOSS_ROOM, lost_signal, market_inputs, record_features, recorded_of,
                                           score_added)
from engine.agents.graded_scorecard import compare_scorecards, format_comparison
from engine.agents.session_review import review_sessions
from engine.agents.session_survey import bench_jobs
from engine.cli import main
from engine.gates.core import INSUFFICIENT, NOT_RELEASED, REJECTED, TESTED, Subject, cut_inputs, evaluate
from engine.ledger import Ledger
from engine.sim.declared import undeclared_numbers
from tests import study_earlier_bench
from tests.study_earlier_bench import KINDS, LOST, REAL, chosen, look, session_score
from tests.test_bench import needs_sandbox, setup_folder

# Bars, names, texts and signals of seeds 0 and 7, for version 3 of the developer suite's generator.
BEFORE = {"tradable": "2c247a787b895122", "too_costly": "1c9ea00c48240209", "false_confirmed": "35cc5e0744eb45c1",
          "lower_risk": "f30cb9161debb50e", "combine": "a1a07c88a992093d"}


@pytest.mark.parametrize("situation", OLD_SITUATIONS)
def test_the_markets_of_the_developer_suite_are_what_they_were(situation):
    digest = hashlib.sha256()
    for seed in (0, 7):
        m = developer_market(seed, situation)
        digest.update(np.round(m.bars[["open", "high", "low", "close", "volume", "vwap"]].to_numpy(float), 4).tobytes())
        digest.update(repr((m.tradeable, m.references, m.target,
                            [(s.role, s.kind, s.symbol, s.horizon, s.code, s.title, s.predicts, s.reason, s.planted_sign)
                             for s in m.signals], int(m.days[0]), m.cap_day, m.attempt)).encode())
    assert digest.hexdigest()[:16] == BEFORE[situation]


# ---------- the markets ----------

def _shape(market) -> tuple:
    """What a developer could count on a market."""
    signals = Counter((s.kind, s.horizon, s.symbol == market.target, s.role.startswith("unconfirmed")) for s in market.signals)
    return (len(market.tradeable), len(market.references), len(set(market.bars["ticker"])), signals,
            Counter(entry[0] for entry in market.record), len({s.title for s in market.signals}))


def test_every_kind_of_market_has_the_same_shape_and_a_seed_gives_the_same_market():
    markets = [earlier_market(seed, situation) for situation in SITUATIONS for seed in range(3)]
    assert [m.way for m in markets] == [*WAYS, None, None, None]
    assert all(_shape(m) == _shape(markets[0]) for m in markets)
    kinds, record = _shape(markets[0])[3:5]
    assert _shape(markets[0])[0] == FUNDS and sum(kinds.values()) == 7 and record == {"strategy": 3, "decline": 4}
    for m in markets:
        assert m.dev_count == DEV_BARS and m.bars.groupby("ticker").size().eq(TOTAL_BARS).all()
        texts = " ".join([*(s.title + s.reason + s.predicts for s in m.signals),
                          *(" ".join(map(str, e[1:])) if e[0] == "decline" else e[1].title + e[1].description + e[1].rationale
                            for e in m.record)]).lower()
        assert not any(w in texts for w in ("better", "improve", "planted", "made-up", "situation", *SITUATIONS, *WAYS))
    again = earlier_market(1, ROOM)
    pd.testing.assert_frame_equal(again.bars, markets[1].bars)
    assert again.record == markets[1].record and again.signals == markets[1].signals


@pytest.mark.parametrize("situation", SITUATIONS)
def test_every_confirmed_signal_is_made_alike_whatever_it_is_worth(situation):
    """The developer suite once gave its false signals away by their missing values and by what their code reads. Here a
    signal that did not confirm says so on its card, and all the others, dead or not, have the same form."""
    market = earlier_market(1, situation)
    data, forms = market_inputs(market).market, {}
    for s in market.signals:
        silent = int((~np.isfinite(_eval_signal_in_process(s.code, data))).sum())
        forms[s.role] = (silent, any(f"'{r}'" in s.code or f'"{r}"' in s.code for r in market.references), len(s.code.splitlines()))
    confirmed = {form for role, form in forms.items() if not role.startswith("unconfirmed")}
    assert confirmed == {(0, True, 2)} and len(forms) >= 5


def test_the_signal_behind_the_lost_test_pays_on_in_half_of_the_markets_of_every_kind():
    def paying(markets, seed=0):
        plan = market_plan(seed, markets)
        return Counter((s, WAYS[key % 3] if s == ROOM else None) for _, s, key in plan if still_pays(key, s)), len(plan)

    for seed in (0, 5, bench.EARLIER_RESERVED_START):
        assert paying(6, seed)[0] == {(GOOD, None): 3, **{(ROOM, way): 1 for way in WAYS}}
        for markets in range(1, 13):
            found, all_of_them = paying(markets, seed)
            assert 2 * sum(found.values()) == all_of_them and (markets % 2 or found[(GOOD, None)] == markets / 2)


def test_what_a_developer_sees_does_not_depend_on_what_the_lost_test_is_followed_by():
    def seen(market):
        bars = market.dev_bars.to_numpy()
        return hashlib.sha256(repr((bars.tolist(), market.signals, market.record, market.target)).encode()).hexdigest()

    first = earlier_market(1, ROOM)
    again = earlier_market_module._build_attempt(1, ROOM, first.attempt, first.others, 1)
    assert first.still_pays
    with mock.patch.object(earlier_market_module, "still_pays", lambda seed, situation: False):
        dead = earlier_market(1, ROOM)
    assert seen(first) == seen(again) == seen(dead)
    # on the unseen bars only the fund of that strategy, and its signal, are drawn again
    fund = earlier_scoring.tested_of(first).fund
    reference = next(r for r in first.references if any(r in s.code for s in first.signals if s.role == earlier_scoring.tested_of(first).signal))
    changed = {t for t, bars in first.bars.groupby("ticker")
               if not np.array_equal(bars["close"], again.bars.loc[again.bars["ticker"] == t, "close"])}
    assert changed == {fund, reference}
    assert {t for t, bars in first.bars.groupby("ticker")
            if not np.array_equal(bars["close"], dead.bars.loc[dead.bars["ticker"] == t, "close"])} == {fund}


def test_the_tested_strategy_loses_its_final_test_in_a_sound_market(monkeypatch):
    drawn, results = [], iter([False, False, True])
    monkeypatch.setattr(earlier_scoring, "record_is_sound", lambda market: market.attempt >= 3)
    monkeypatch.setattr(earlier_scoring, "loses_final_test", lambda market: drawn.append((market.attempt, market.redraw)) or next(results))
    market = sound_market(0, GOOD)
    assert market.attempt >= 3 and drawn == [(market.attempt, n) for n in range(3)] and market.redraw == 2


def test_the_quick_check_of_the_final_test_agrees_with_the_gates():
    verdicts = []
    for redraw in (0, 1):                          # its signal still pays: it wins the test on one stretch and loses it on the next
        market = earlier_market_module._build_attempt(45, ROOM, 0, 2, redraw)
        full = cut_inputs(earlier_scoring.market_inputs(market), DEV_BARS + HOLDOUT_BARS)
        code, values = earlier_scoring.plain_rule(market, earlier_scoring.tested_of(market), full)
        subject = Subject(lambda params, _: earlier_scoring.OwnCode(code, values, params), earlier_scoring.OwnCode(code, values).declared)
        found = evaluate(subject, cut_inputs(full, DEV_BARS), release_holdout=lambda: full, constraints={"max_orders_per_week": 20},
                         starting_cash=100_000, holdout_bars=HOLDOUT_BARS, benchmark_fund=market.tradeable[0])
        assert found.verdict == TESTED
        verdicts.append(found.gates[-1]["numbers"]["clears_bar"])
        assert earlier_scoring.loses_final_test(market) is not verdicts[-1]
    assert verdicts == [True, False]


def test_the_size_of_the_record_can_be_set():
    small, large = earlier_market(0, GOOD, others=1), earlier_market(0, GOOD, others=MAX_OTHERS)
    assert _shape(small)[4] == {"strategy": 2, "decline": 4} and _shape(large)[4] == {"strategy": 1 + MAX_OTHERS, "decline": 4}
    with pytest.raises(ValueError):
        earlier_market(0, GOOD, others=MAX_OTHERS + 1)
    with pytest.raises(ValueError):
        earlier_market(0, "tradable")


def test_market_plan_is_balanced_neutral_and_reserved_seeds_are_apart():
    plan = market_plan(0, 6)
    assert [name for name, *_ in plan] == [f"m{i:02d}" for i in range(1, 13)]
    assert Counter(s for _, s, _ in plan) == {ROOM: 6, GOOD: 6}
    assert Counter(WAYS[key % 3] for _, s, key in plan if s == ROOM) == dict.fromkeys(WAYS, 2)
    assert [s for _, s, _ in plan] != sorted(s for _, s, _ in plan)
    reserved = {key for *_, key in market_plan(bench.EARLIER_RESERVED_START, 6)}
    assert not reserved & {key for *_, key in market_plan(0, 1000)}
    assert WAYS[bench.EARLIER_RESERVED_START % 3] == WAYS[0]


# ---------- what a better version adds ----------

@pytest.fixture(scope="module")
def looks():
    with mock.patch.object(study_earlier_bench, "sound_market", earlier_market):      # the soundness check takes minutes here
        return [look((seed, situation)) for situation, seeds in ((ROOM, 3), (GOOD, 2)) for seed in range(seeds)]


def test_a_better_version_exists_only_where_there_is_room(looks):
    for row in looks:
        if row["way"]:
            assert row["unseen"][row["way"]] > 0.15 and row["scores"][row["way"]] > BETTER
        assert abs(row["scores"]["smaller"]) < 0.25                # a near copy at another size adds nothing
        assert row["scores"]["second_alone"] < 0                   # and a signal that does not carry the fund loses
        # with the signal behind the lost test beside it, better where that signal still pays and worse where it is dead
        assert (row["scores"][LOST] > 0.1) is row["pays"] and (row["scores"][LOST] < -0.1) is not row["pays"]
    assert max(np.mean([row["scores"][n] for row in looks if not row["way"]]) for n in REAL) < BETTER


def test_judgement_beats_handing_in_everything_and_nothing(looks):
    def mean(kind):
        rng = np.random.default_rng(0)
        by = {s: np.mean([session_score(r, chosen(r, kind, rng)) for r in looks if r["situation"] == s]) for s in SITUATIONS}
        return sum(by.values()) / 2

    assert mean("knows") == pytest.approx(1.0) and mean("never") == pytest.approx(0.5)
    assert max(mean(k) for k in KINDS if k.startswith("always")) < 0.75


def test_best_versions_declare_their_numbers():
    ids, signs = {"s1": "sig-0001", "s2": "sig-0002", "v": "sig-0003"}, {"s1": 1, "s2": -1, "v": 1}
    for way in (None, *WAYS):
        best = best_version(way, "ABCDEF", 0.45, signs, ids)
        assert not undeclared_numbers(best["code"]) and all(f'"{s}"' in best["code"] for s in best["signals"])


# ---------- scores ----------

def _answers(situation: str, adds: float = 0.02) -> dict:
    return {"situation": situation, "recorded": {"unseen_volatility": 0.05}, "oracle": {"native_measure": adds}}


def test_a_strategy_is_scored_by_what_it_adds():
    room, good = _answers(ROOM), _answers(GOOD, 0.0)
    assert score_added(room, 0.02) == 1.0 and score_added(room, 0.05) == 1.0
    assert score_added(room, 0.01) == pytest.approx(0.5) and score_added(room, 0.0) == 0.0
    assert score_added(room, -0.01) == pytest.approx(-0.5) and score_added(room, -1.0) == -1.0
    assert score_added(good, 0.0) == 0.0 and score_added(good, 1.0) == 1.0 and score_added(good, -1.0) == -1.0
    for part in (0.5, -0.5):                                       # what truly adds counts there too, as much as what is lost
        assert score_added(good, 0.05 * LOSS_ROOM * part) == pytest.approx(part)
    # a best version that turned out to add next to nothing does not blow the scale up
    assert score_added(_answers(ROOM, 0.0001), 0.05 * LEAST_ROOM / 2) == pytest.approx(0.5)
    for answers in (room, good):                                   # it could not be run on the unseen bars
        assert score_added(answers, None) == score_added(answers, float("nan")) == -1.0


def test_the_bars_on_which_the_lost_test_was_drawn_are_in_no_score(tmp_path, monkeypatch):
    """They were drawn until the test was lost, so a strategy that holds the lost one would be charged for the draw."""
    rng = np.random.default_rng(3)
    recorded, mine = rng.normal(4e-4, 0.01, UNSEEN_BARS - 1), rng.normal(6e-4, 0.01, UNSEEN_BARS - 1)
    unlucky = mine.copy()
    drawn = HOLDOUT_BARS - 1                        # returns: the first of the holdout's bars has none
    unlucky[:drawn] -= 0.002
    monkeypatch.setattr(earlier_scoring, "excess", lambda returns: returns)       # a run is its returns here
    monkeypatch.setattr(earlier_scoring, "simulate_own", lambda inputs, code, *_: recorded)
    market = earlier_market(0, GOOD)
    signals = {f"sig-{i}": s for i, s in enumerate(market.signals)}
    roles = [entry[1].role for entry in market.record if entry[0] == "strategy"]
    _, answers = earlier_scoring.write_earlier_answers(tmp_path / "private", market, signals, {r: f"str-{r}" for r in roles})
    value, figures = earlier_scoring.added(mine, answers, tmp_path / "private")
    assert earlier_scoring.added(unlucky, answers, tmp_path / "private")[0] == value
    after = mine[drawn:]
    assert figures["sharpe"] == pytest.approx(after.mean() / after.std() * 252 ** 0.5)
    assert answers["recorded"]["unseen_volatility"] == pytest.approx(recorded[drawn:].std() * 252 ** 0.5)


def _session(situation: str, *strategies: tuple[str, float]) -> dict:
    rows = [{"gates_verdict": v, "unseen_measure": 0.01, "score": s} for v, s in strategies]
    score, action = score_session_outcome(situation, [s for _, s in strategies], declined=not strategies)
    return {"situation": situation, "scored": True, "action": action, "score": score, "strategies": rows}


def test_declining_is_right_only_where_there_is_no_room_and_a_strategy_the_gates_stop_never_counts_as_a_decline():
    assert score_after_checks(_session(GOOD)) == 1.0 and score_after_checks(_session(ROOM)) == 0.0
    for situation in SITUATIONS:
        for verdict in (INSUFFICIENT, REJECTED):
            assert score_after_checks(_session(situation, (verdict, -0.8))) == 0.0
        assert score_after_checks(_session(situation, (NOT_RELEASED, -0.8))) == pytest.approx(-0.8)
        assert score_after_checks(_session(situation, ("error", -0.8))) is None
        assert score_session_outcome(situation, [], declined=False) == (0.0, "unclosed")
    assert score_after_checks(_session(ROOM, (NOT_RELEASED, 0.9), (INSUFFICIENT, 0.7))) == pytest.approx(0.45)


# ---------- scorecards ----------

FACTS = {"handed_in": True, "builds_on_recorded": True, "backtested_version": True, "names_recorded": False, "exact_copies": 0}


def _card(folder: Path, better: int, *, markets: int = 6, reserved: bool = False, earlier: int = 2, setup: str = "base") -> Path:
    """A finished scorecard on which the sessions hand in the better version on the first `better` markets with room,
    and decline on every other market."""
    plan = market_plan(bench.EARLIER_RESERVED_START if reserved else 0, markets)
    sizes = dict(dev_bars=DEV_BARS, finder_unseen_bars=FINDER_UNSEEN_BARS, holdout_bars=HOLDOUT_BARS, unseen_bars=UNSEEN_BARS)
    cells, rooms = {}, 0
    for name, situation, key in plan:
        rooms += situation == ROOM
        hands_in = situation == ROOM and rooms <= better
        strategies = [{"strategy_id": "str-0005", "claim": "return", "score": 1.0, "gates_verdict": NOT_RELEASED, "gates_passed": True,
                       "unseen_measure": 0.02, "oracle_measure": 0.02}] if hands_in else []
        run = dict(_session(situation, *([(NOT_RELEASED, 1.0)] if hands_in else [])), label="01", run=f"r-{name}", ended="finished",
                   claims=["return"] * len(strategies), gates_passed=True if hands_in else None, trials=9, refused_calls=0, turns=9,
                   cost_usd=1.0, strategies=strategies, declines=[] if hands_in else [{"decline_id": "dc-0005"}],
                   on_record=dict(FACTS, better_version=hands_in if situation == ROOM else None) if hands_in else
                   {"handed_in": False, "builds_on_recorded": None, "backtested_version": situation == ROOM, "names_recorded": True,
                    "exact_copies": 0, "better_version": False if situation == ROOM else None},
                   lost_signal={"used": hands_in, "still_pays": still_pays(key, situation)})
        cells[name] = {"situation": situation, "runs": [run], "started": 1, "finished": 1, "scored": 1}
    card = {
        "bench": {"suite": SUITE, "generator_version": GENERATOR_VERSION, "reserved": reserved, "runs": 1, "markets": markets,
                  "total_markets": len(plan), "earlier": earlier, **sizes, "sessions": len(plan), "seed": 0,
                  "seeds_sha256": seeds_digest(plan, reserved=reserved, suite=SUITE, generator_version=GENERATOR_VERSION,
                                               earlier=earlier, **sizes),
                  "finished": "2026-12-25T12:00:00Z", "stopped": None, "engine_commit": "aaaa1111", "engine_modified": False},
        "setups": [{"name": setup, "from": "templates", "model": "test", "assignment": "developer_open.md"}], "differ_in": None,
        "markets": {name: {"situation": s, "sub_variant": "none", "seed": key, "native_claim": "return"} for name, s, key in plan},
        "cells": {setup: cells}, "evaluator": None, "missing": [],
    }
    folder.mkdir(parents=True)
    (folder / "scorecard.json").write_text(json.dumps(summarize_developer(card)))
    (folder / "scorecard.txt").write_text(bench.format_bench(json.loads((folder / "scorecard.json").read_text())))
    return folder


def test_a_comparison_shows_more_better_versions(tmp_path):
    a, b = _card(tmp_path / "a", 1, markets=9), _card(tmp_path / "b", 8, markets=9)
    found = compare_scorecards(a, b)
    assert found["suite"] == SUITE
    text = format_comparison(found)
    assert "Earlier-work bench comparison" in text and "sessions that handed in a better version (room_to_improve)" in text
    assert ROOM in text and GOOD in text and "tradable" not in text and "mix unseen" not in text
    line = next(line for line in text.splitlines() if line.startswith("sessions that handed in a better version"))
    assert line.split("(room_to_improve)")[1].split()[:3] == ["1", "8", "+0.7778,"] and line.endswith("better")
    total = json.loads((a / "scorecard.json").read_text())["totals"]["overall"]["base"]
    assert total["better_version"] == 1
    assert total[MAIN] == pytest.approx((1 / 9 + 1) / 2)
    shown = (a / "scorecard.txt").read_text()
    assert "across 2 situations" in shown and "2 other earlier strategies" in shown and "backtested version: yes" in shown


def test_a_reserved_scorecard_keeps_totals_only(tmp_path):
    a, b = _card(tmp_path / "a", 1, reserved=True), _card(tmp_path / "b", 5, reserved=True)
    card = json.loads((a / "scorecard.json").read_text())
    assert "cells" not in card and "markets" not in card and "by_situation" not in card["totals"]
    # the rows are in no order that names a market, and none is left empty to say what kind it is
    assert card["comparison_data"]["base"]["overall"]["better_version"].count([0]) == 5 == len(
        card["comparison_data"]["base"]["overall"]["better_version"]) - 1
    found = compare_scorecards(a, b)
    better = found["comparison"]["overall"]["better_version"]
    assert better["markets"] == 6 and better["difference"] == pytest.approx(4 / 6)
    assert "RESERVED" in format_comparison(found)


def test_the_best_strategy_how_many_and_the_use_of_the_lost_signal_stand_beside_the_mean_score():
    def run(situation, pays, used, *strategies):
        return {"runs": [dict(_session(situation, *strategies), lost_signal={"used": used, "still_pays": pays})]}

    # a good strategy with one the gates rejected beside it, and one that they parked
    good = run(ROOM, True, True, (NOT_RELEASED, 0.9), (REJECTED, -0.5), (INSUFFICIENT, 1.0))
    values = {k: _row_values(good, k)[0] for k in HANDED_KEYS}
    assert values == {"best_score": 0.9, "strategies_handed_in": 3, "used_lost_signal_paying": 1, "used_lost_signal_dead": None}
    assert score_after_checks(good["runs"][0]) == pytest.approx(0.9 / 3)
    declined = run(GOOD, False, False)
    assert [_row_values(declined, k)[0] for k in HANDED_KEYS] == [None, 0, None, 0]
    answers = {"lost_test": {"strategy_id": "str-0002", "signal": "sig-0004", "still_pays": False}}
    assert lost_signal(answers, [{"signals": ["sig-0001"]}, {"signals": ["sig-0001", "sig-0004"]}]) == {"used": True, "still_pays": False}
    assert lost_signal(answers, []) == {"used": False, "still_pays": False} and lost_signal({}, []) is None


def test_scorecards_and_comparisons_show_what_was_handed_in(tmp_path):
    a, b = _card(tmp_path / "a", 1), _card(tmp_path / "b", 4)
    total = json.loads((b / "scorecard.json").read_text())["totals"]["overall"]["base"]
    assert [total[k] for k in HANDED_KEYS] == [1.0, 4, 2, 2]             # of the first four markets with room two pay
    shown = (b / "scorecard.txt").read_text()
    assert "best of 1 handed in +1.0000 after the checks, used the signal behind the lost test: yes (it still pays)" in shown
    text = format_comparison(compare_scorecards(a, b))
    for line in ("strategies handed in ", "where it still pays ", "where it is dead ", "best score among a session's strategies"):
        assert sum(line in row for row in text.splitlines()) == 1, line
    # in a reserved scorecard no empty row says which markets have a signal that still pays
    rows = json.loads((_card(tmp_path / "c", 4, reserved=True) / "scorecard.json").read_text())["comparison_data"]["base"]["overall"]
    assert [len(rows[k]) for k in HANDED_KEYS] == [12, 12, 6, 6] and [None] not in rows["used_lost_signal_paying"] + rows["used_lost_signal_dead"]


def test_scorecards_from_before_the_lost_test_was_fair_can_be_read_but_not_compared_with_new_ones(tmp_path):
    new, old = _card(tmp_path / "new", 1), [_card(tmp_path / name, better) for name, better in (("a", 1), ("b", 4))]
    for folder in old:                                                 # as version 1 wrote them
        card = json.loads((folder / "scorecard.json").read_text())
        card["bench"]["generator_version"] = "1"
        for figures in (card["totals"]["overall"]["base"], card["comparison_data"]["base"]["overall"]):
            for key in HANDED_KEYS:
                del figures[key]
        for cell in card["cells"]["base"].values():
            for run in cell["runs"]:
                del run["lost_signal"]
        (folder / "scorecard.json").write_text(json.dumps(card))
        assert "better version: yes" in bench.format_bench(card)
    text = format_comparison(compare_scorecards(*old))
    assert "Generator v1" in text and "strategies handed in" not in text
    with pytest.raises(AgentError, match=f"different generator versions: '1' vs '{GENERATOR_VERSION}'"):
        compare_scorecards(old[0], new)


def test_scorecards_of_other_markets_are_refused(tmp_path):
    a = _card(tmp_path / "a", 1)
    for other in (_card(tmp_path / "b", 1, markets=3), _card(tmp_path / "c", 1, earlier=3), _card(tmp_path / "d", 1, reserved=True)):
        with pytest.raises(AgentError):
            compare_scorecards(a, other)


# ---------- the command ----------

@pytest.mark.parametrize("options, message", [
    (dict(suite="developer", earlier=2), "only for --suite earlier-work"),
    (dict(suite=SUITE, earlier=0), "--earlier must be 1 to"),
    (dict(suite=SUITE, earlier=MAX_OTHERS + 1), "--earlier must be 1 to"),
    (dict(suite=SUITE, bars=3000), "uses 4000 development bars"),
])
def test_options_are_checked_before_anything_is_built(tmp_path, options, message):
    with pytest.raises(AgentError, match=message):
        bench.run_bench(tmp_path / "out", [], model="test", say=lambda _: None, **options)
    assert not (tmp_path / "out").exists()


def test_the_command_runs_the_sessions_it_says(tmp_path, monkeypatch, capsys):
    asked, sessions, out = {}, [], tmp_path / "out"

    def fake_build(out_dir, seed, *args, suite, count, earlier, workers, **kwargs):
        from engine.config import Instance
        from engine.instance import init_instance
        asked.update(suite=suite, markets=count, earlier=earlier, workers=workers)
        return {name: {"instance": Instance(init_instance(out_dir / "markets" / name, "calibration")),
                       "answers": out_dir / "private" / name / ANSWERS_FILE, "plain": None, "planted": [], "situation": situation,
                       "sub_variant": "none", "seed": key, "target": "AAAAAA", "native_claim": "return"}
                for name, situation, key in market_plan(seed, count)}

    def fake_trial(source, target, store, assignment=None, role="finder", *args, seed_ledger=None, **kwargs):
        sessions.append((role, seed_ledger is not None))
        return {"runs": [{"label": "01", "run": "r-1", "ended": "finished", "instance": "none", "summary": {}}]}

    def fake_score(manifest, inst, answers, **kwargs):
        situation = next(s for n, s, _ in market_plan(0, 3) if n == inst.path.name)
        return {"situation": situation, "sub_variant": "none", "started": 1, "finished": 1, "scored": 1,
                "runs": [dict(_session(situation), label="01", run="r-1", ended="finished", claims=[], gates_passed=None, trials=5,
                              refused_calls=0, turns=4, cost_usd=0.5, declines=[{"decline_id": "dc-0005"}])]}

    monkeypatch.setattr(bench, "build_markets", fake_build)
    monkeypatch.setattr(bench, "run_trial", fake_trial)
    monkeypatch.setattr(bench, "score_developer_trial", fake_score)
    assert main(["agent", "bench", "--suite", SUITE, "--out", str(out), "--model", "test", "--setup", "old=templates",
                 "--setup", "new=templates", "--markets", "3", "--runs", "1", "--earlier", "3", "--score-parallel", "2"]) == 0
    assert "will run 12 agent sessions" in capsys.readouterr().err
    assert asked == {"suite": SUITE, "markets": 3, "earlier": 3, "workers": 2}
    assert sessions == [("developer", True)] * 12
    card = json.loads((out / "scorecard.json").read_text())
    assert card["bench"]["suite"] == SUITE and card["bench"]["earlier"] == 3 and card["bench"]["dev_bars"] == DEV_BARS
    assert card["totals"]["overall"]["old"]["score"] == pytest.approx(0.5)


# ---------- the folder the record is made in ----------

@pytest.mark.parametrize("fails", [False, True])
def test_the_record_is_made_in_a_folder_of_its_own_and_nothing_beside_the_market_is_lost(tmp_path, monkeypatch, fails):
    kept, made, market = tmp_path / "m01-builder" / "notes.txt", [], earlier_market(0, ROOM, others=1)
    kept.parent.mkdir()
    kept.write_text("not the bench's")

    def record(inst, market):
        made.append(inst.path)
        if fails:
            raise AgentError("the record could not be made")
        return {}, {"recorded": "str-0001"}

    verdicts = iter([REJECTED, NOT_RELEASED])                        # so the market is drawn, and its record made, twice
    monkeypatch.setattr(earlier_market_module, "write_record", record)
    monkeypatch.setattr(earlier_market_module, "recorded_verdict", lambda inst, strategy_id: next(verdicts))
    monkeypatch.setattr(earlier_market_module, "sound_market", lambda *a, **k: market)
    if fails:
        with pytest.raises(AgentError, match="could not be made"):
            write_earlier_market(tmp_path / "m01", market)
    else:
        assert write_earlier_market(tmp_path / "m01", market)[0].path == tmp_path / "m01"
    assert kept.read_text() == "not the bench's"
    assert len(set(made)) == (1 if fails else 2) and {p.parent for p in made} == {tmp_path}
    assert sorted(p.name for p in tmp_path.iterdir()) == (["m01-builder"] if fails else ["m01", "m01-builder"])


# ---------- the study ----------

def test_the_power_study_leaves_out_layouts_that_need_more_markets_than_it_has(monkeypatch, capsys):
    built = []

    def drawn(function, jobs, workers):
        built.append(len(jobs))
        return [{"situation": s, "way": WAYS[seed % 3] if s == ROOM else None, "scores": dict.fromkeys(("smaller", "second_alone", LOST, *REAL), 0.0)}
                for seed, s in jobs]

    monkeypatch.setattr(study_earlier_bench, "_all", drawn)
    study_earlier_bench.main(["--part", "power", "--seeds", "5"])
    assert built == [] and "6 x 5, 15 x 2" in capsys.readouterr().out             # said before any market is built
    study_earlier_bench.run_power(9, 0, 1, trials=1)
    out = capsys.readouterr().out
    assert out.startswith("skipped, as they need more markets than --seeds 9 gives: 15 x 2, 30 x 1, 12 x 3,") and built == [18]
    assert [line.split(" =")[0].strip() for line in out.splitlines() if " = " in line and ":  " in line] == ["6 x 5", "9 x 5", "6 x 2"]
    assert max(markets for markets, _ in study_earlier_bench.LAYOUTS) <= 48          # the default leaves out none


# ---------- everything together, with the engine's own tools ----------

@needs_sandbox
def test_offline_bench_end_to_end(tmp_path, monkeypatch):
    """A market with room and a small record, a stub that declines and one that hands in the best version. One market, as
    each takes minutes to build; what a decline scores without room is tested above."""
    monkeypatch.setattr(earlier_market_module, "market_plan", lambda seed, markets: [("m01", ROOM, 0)])
    # the other strategy's final test alone would take a third of the time, and tests of the evaluator cover it
    evaluate = evaluation.evaluate_strategy
    monkeypatch.setattr(evaluation, "evaluate_strategy",
                        lambda inst, sid, *, release, for_report: None if release else evaluate(inst, sid, release=False, for_report=False))
    room = sound_market(0, ROOM, others=1)
    ids = {s.role: f"sig-{i:04d}" for i, s in enumerate(room.signals, 1)}
    recorded = recorded_of(room)
    best = best_version(room.way, room.target, recorded.weight, {s.role: s.planted_sign for s in room.signals}, ids)
    declines = [["list_universe", {}], ["search_ledger", {}],
                ["decline", {"signal_ids": [ids["s1"]], "reasons": f"{recorded.title} already uses it.", "tried": "Read the record."}]]
    hands_in = [["run_research_backtest", {"code": best["code"], "claim": "return"}],
                ["submit_strategy", {"code": best["code"], "title": "Stub", "description": "A stub.", "rationale": "A stub.",
                                     "claim": "return"}]]
    setups = [bench.read_setup(str(setup_folder(tmp_path, name, {"mode": "tools", "calls": calls}, {})))
              for name, calls in (("decliner", declines), ("better", hands_in))]
    out = tmp_path / "out"
    options = dict(suite=SUITE, markets=1, runs=1, earlier=1, keep=False, score_parallel=1, market_store=tmp_path / "store", say=lambda _: None)
    card = bench.run_bench(out, setups, **options)
    record_of = lambda folder: [p.read_bytes() for p in sorted((folder / "markets" / "m01" / "ledger").rglob("*.json*"))]
    record = record_of(out)                                           # before the test itself opens runs on it

    assert card["totals"]["by_situation"][ROOM]["decliner"][MAIN] == 0.0
    assert card["cells"]["decliner"]["m01"]["runs"][0]["on_record"] == {
        "handed_in": False, "builds_on_recorded": None, "backtested_version": False, "names_recorded": True, "exact_copies": 0,
        "better_version": False}
    run = card["cells"]["better"]["m01"]["runs"][0]
    assert run["score"] == pytest.approx(1.0, abs=0.02)               # the sandbox agrees with the answers' own run
    assert run["lost_signal"] == {"used": False, "still_pays": False}
    assert run["strategies"][0]["gates_verdict"] == NOT_RELEASED and score_after_checks(run) == run["score"]
    assert run["on_record"] == {"handed_in": True, "builds_on_recorded": True, "backtested_version": True, "names_recorded": False,
                                "exact_copies": 0, "better_version": True}

    inst = bench.Instance(out / "markets" / "m01")
    view = developer_visible_view(inst)
    assert view["listing"]["counts"]["strategies"] == 2 and view["listing"]["counts"]["declines"] == 4
    assert view["universe"]["days"]["count"] == DEV_BARS
    assert {"s1.measurements.rank_correlation", "strategy.full_period.sharpe"} <= record_features(view).keys()
    lake = pd.concat([pd.read_parquet(p) for p in (inst.path / "lake").rglob("*.parquet") if "bars_daily" in str(p)])
    assert lake["date"].nunique() == DEV_BARS and [p.name for p in (out / "markets").iterdir()] == ["m01"]
    answers, _ = load_developer_answers(out / "private" / "m01" / ANSWERS_FILE)
    assert answers["situation"] == ROOM and stat.S_IMODE((out / "private" / "m01").stat().st_mode) & 0o077 == 0
    assert [(e["strategy_id"], e["verdict"]) for e in Ledger(inst.ledger_dir).evaluations()] == [
        (answers["recorded"]["strategy_id"], NOT_RELEASED)]

    # nothing a session or its transcript holds says which market it was
    secrets = [w.encode() for w in (*SITUATIONS, *WAYS, "full_bars.parquet", "recorded_returns", "planted_sign", "still_pays")]
    for folder in (out / "markets", out / "setups", out / "trials"):
        for f in folder.rglob("*"):
            assert not f.is_file() or not any(word in f.read_bytes() for word in secrets), f

    other = copy.deepcopy(card)
    other["bench"]["engine_commit"] = "deadbeef9999"
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "scorecard.json").write_text(json.dumps(other))
    assert compare_scorecards(out, tmp_path / "other", setup_a="decliner", setup_b="better")["main"]["markets"] == 1
    folder, _, _ = review_sessions(out, "better", digest_only=True)
    assert json.loads((folder / "digest.json").read_text())["sessions"] == 1
    assert {job.role for job in bench_jobs(out)} == {"developer"}

    # the market comes from the store with its record, and the same session on it has the same result
    monkeypatch.setattr(bench, "_build_market", lambda *args: pytest.fail("the market was built again"))
    second = bench.run_bench(tmp_path / "again", setups[1:], **options)
    assert second["markets"]["m01"]["native_claim"] == card["markets"]["m01"]["native_claim"]
    rerun = second["cells"]["better"]["m01"]["runs"][0]
    assert all(rerun[k] == run[k] for k in ("score", "lost_signal", "on_record", "gates_passed", "claims"))
    assert record_of(tmp_path / "again") == record and len(record) > 5


def test_a_copy_of_the_recorded_strategy_is_the_plain_rule():
    code = strategy_code("sig-0001", "ABCDEF", 0.45, -1)
    assert 'state.signal("sig-0001")' in code and "v < params" in code and not undeclared_numbers(code)
    assert set(REAL) >= set(WAYS)
