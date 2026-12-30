"""The study behind the five-minute thresholds (tests/study_intraday_checks.py) measures what it says it does."""
import dataclasses
import json
from datetime import date

import numpy as np
import pytest

from engine.gates import cut_inputs, resolve_settings
from engine.gates.edge import block_length, session_returns, t_statistic
from engine.gates.settings import for_sessions
from engine.sim.accounting import simulate
from engine.sim.time_of_day import time_of_day
from tests import study_intraday_checks as study
from tests.study_intraday_checks import (CASH, CHEAP, COSTS, KINDS, STRENGTHS, Plant, a_try, judged, made, on_plant, passes, quick,
                                         subject, targets, worthless)

SETTINGS = resolve_settings()
SHORT = dict(first=date(2019, 1, 1), test=date(2020, 7, 1), last=date(2020, 12, 31))


@pytest.fixture(scope="module")
def market():
    return made(3, **SHORT)


@pytest.mark.parametrize("kind", KINDS)
def test_the_quick_sum_agrees_with_the_simulator(market, kind):
    """Thousands of tries are picked by the quick sum, so it has to rank them as the simulator would."""
    rule, p = a_try(np.random.default_rng(5), kind)
    edge, block = quick(market, rule, targets(market, rule, p), for_sessions(SETTINGS))
    found = subject(market, rule, p)
    run = simulate(market.inputs, found.make_source(dict(p), market.inputs.market), starting_cash=CASH,
                   schedule=found.timing.schedule, placement_bars=1)
    exact = session_returns(run) - time_of_day(market.inputs, run).returns
    assert len(edge) == len(exact) and np.abs(edge).max() > 0
    assert np.corrcoef(edge, exact)[0, 1] > 0.98
    assert t_statistic(edge, block) == pytest.approx(t_statistic(exact, block), abs=0.2)
    assert block >= block_length(1, for_sessions(SETTINGS)["edge"]["min_block_bars"])


@pytest.mark.parametrize("kind", KINDS)
def test_the_final_test_has_no_part_in_the_choice_of_a_variant(market, kind):
    """Two histories with the same development and different later years give the same tries, scores and choice."""
    other, n = made(4, **SHORT), market.test_from
    later = {name: np.concatenate([getattr(market, name)[:n], getattr(other, name)[n:]]) for name in ("opens", "closes", "known")}
    changed = dataclasses.replace(market, **later)
    assert 0 < n < len(market.length) and not np.array_equal(changed.ends[n:], market.ends[n:])
    (one, scores), (two, again) = (worthless(m, [1, 2], for_sessions(SETTINGS), kind, most=60) for m in (market, changed))
    assert scores["trials"] > 1 and (one.declared, scores) == (two.declared, again)


def test_an_effect_is_there_only_where_it_was_planted(market):
    """The honest strategy earns in the market with the effect and has nothing to find in the one without."""
    full = made(3, Plant("times", max(STRENGTHS)), **SHORT)
    found = {}
    for name, m in (("planted", full), ("plain", market)):
        found[name] = judged(on_plant(m, "times"), cut_inputs(m.inputs, m.cap), m.inputs, SETTINGS, always=True)
    assert found["planted"]["annual_edge"] > 0 and found["planted"]["test_ratio"] > found["plain"]["test_ratio"]
    assert found["planted"]["t"] > found["plain"]["t"] + 1
    assert found["plain"]["failed"] and found["plain"]["stopped"] == "stress"            # a weakness counts, not only a fault


def test_a_strategy_passes_only_with_every_threshold_met():
    row = {"stressed": True, "failed": [], "t": 2.1, "share": {"0.25": 0.3}, "changes": 40}
    assert passes(row, 2.0, 0.2)
    for change in ({"stressed": False}, {"failed": ["cost_multiple"]}, {"t": 1.9}, {"share": {"0.25": 0.1}}, {"changes": 29}):
        assert not passes({**row, **change}, 2.0, 0.2)


def test_every_part_uses_the_costs_it_was_asked_for(monkeypatch):
    """`--cheap` holds for the daily markets too, the planted ones included."""
    monkeypatch.setattr(study, "EACH", 1)
    monkeypatch.setattr(study, "random_strategy", lambda *a, **k: (None, {"family": "x", "trials": 1, "variant_t": []}))
    monkeypatch.setattr(study, "judged", lambda found, cut, full, *a, **k: {"rates": {c.rate for c in full.costs.values()}})
    for part in ("daily", "daily-planted"):
        dear, cheap = (next(study.lines(part, range(1), set(), costs))["rates"] for costs in (COSTS, CHEAP))
        assert len(dear) == len(cheap) == 1 and max(cheap) < min(dear)


def test_the_report_counts_each_kind_at_the_thresholds_of_its_own_track(tmp_path):
    row = {"trials": 1, "tries": {"n": 1, "above": 1, "sum": 2.5, "squares": 7.0}, "stressed": True, "failed": [], "t": 2.5,
           "share": {"0.25": 0.22}, "changes": 40, "test_t": 0.0}                       # between the two tracks' shares
    rows = [{**row, "part": part, "kind": kind} for part, kind in (("daily", "trend"), ("worthless", "pair"))]
    (tmp_path / "rows.jsonl").write_text("\n".join(map(json.dumps, rows)))
    lines = {line.split(":")[0].strip(): line for line in study.report(tmp_path).splitlines() if "own thresholds" in line}
    assert "share 0.20, 1 of 1" in lines["trend"] and "share 0.25, 0 of 1" in lines["pair"]


def test_a_run_that_was_broken_off_goes_on_where_it_stopped(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(study, "EACH", 3)
    monkeypatch.setattr(study, "made", lambda seed, plant=None, **k: made(seed, plant, **{**SHORT, **k}))
    monkeypatch.setattr(study, "worthless", lambda m, seed, s, kind, most=300: (on_plant(m, kind), {"trials": 1}))
    monkeypatch.setattr(study, "judged", lambda *a, **k: {"t": 0.0})
    monkeypatch.setattr("sys.argv", ["study", "worthless", "--out", str(tmp_path), "--markets", "0", "1"])
    file = tmp_path / "worthless-0-1.jsonl"
    file.write_text(json.dumps({"key": "worthless-0-1"}) + "\n")
    study.main()
    assert [json.loads(line)["key"] for line in file.read_text().splitlines()] == ["worthless-0-1", "worthless-0-0", "worthless-0-2"]
    study.main()
    assert len(file.read_text().splitlines()) == 3
