"""Maximum risk (engine/gates/risk.py): what is lost if every holding has a terrible day at once, how it is
reported, and what a strategy that declares the most it will risk is held to."""
import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from engine.gates import RISK_CHECK, cut_inputs, in_process_factory, resolve_settings
from engine.gates.risk import checked, lines, maximum_risk, worst_so_far
from engine.sim.accounting import build_inputs, simulate
from tests.study_strategy_jobs import evaluated, simulated
from tests.test_strategy_jobs import FAST

KINDS = {"maximum_risk": {"kind_of_fund": {"AAA": "us_stocks", "BBB": "long_treasuries"}, "otherwise": 0.35}}
SETTINGS = resolve_settings(KINDS)


def market(**closes):
    n = len(next(iter(closes.values())))
    days = pd.bdate_range("2001-01-01", periods=n)
    bars = pd.concat([pd.DataFrame({"ticker": name, "date": days.date, "known_date": days.date, "open": c, "high": c, "low": c,
                                    "close": c, "volume": 1e6, "vwap": c}) for name, c in closes.items()], ignore_index=True)
    return build_inputs(bars, cash_returns=np.zeros(n))


def run(inputs, weights: str, start=0):
    code = f"PARAMS = {{}}\ndef decide(data, state, params):\n    return {weights}\n"
    return simulate(inputs, in_process_factory(code)({}, inputs.market), starting_cash=1e7, start=start)


def test_the_worst_day_so_far_never_looks_ahead():
    close = np.array([100.0, 110, 99, np.nan, 89.1, 95, 47.5, 60])
    assert worst_so_far(close) == pytest.approx([0, 0, 0.1, 0.1, 0.1, 0.1, 0.5, 0.5])
    assert worst_so_far(np.array([np.nan, np.nan, 50.0, 40])) == pytest.approx([0, 0, 0, 0.2])
    for stop in range(1, 8):
        assert np.array_equal(worst_so_far(close)[:stop], worst_so_far(close[:stop]))


def test_every_holding_has_its_terrible_day_at_once():
    n = 12
    flat, fell = np.full(n, 50.0), np.r_[np.full(6, 50.0), np.full(6, 30.0)]             # 40% in a day, past its floor
    inputs = market(AAA=flat, BBB=flat, CCC=flat)
    found = maximum_risk(run(inputs, '{"AAA": 0.5, "BBB": 0.3}'), inputs, SETTINGS)
    assert found["highest"] == pytest.approx(0.5 * 0.20 + 0.3 * 0.08, abs=1e-4)          # added up: no credit for two funds
    assert found["usual"] == pytest.approx(found["highest"], abs=1e-4) and found["average"] < found["highest"]    # the first day is cash
    assert not any(f["no_entry"] for f in found["funds"].values()) and found["return_per_highest"] == pytest.approx(0, abs=1e-6)
    # a fund without an entry gets the cautious figure, and is named
    unknown = maximum_risk(run(inputs, '{"CCC": 0.5}'), inputs, SETTINGS)
    assert unknown["highest"] == pytest.approx(0.5 * 0.35, abs=1e-4)
    assert "CCC" in lines(unknown)[-1] and "cautious" in lines(unknown)[-1] and len(lines(found)) == 2
    # its own worst day counts from the day it happened, also when that was before the measurement starts
    inputs = market(AAA=fell, BBB=flat)
    later = maximum_risk(run(inputs, '{"AAA": 0.5}', start=8), inputs, SETTINGS)
    assert later["highest"] == pytest.approx(0.5 * 0.40, abs=1e-4) and later["funds"]["AAA"]["worst_in_data"] == pytest.approx(0.4)
    before = maximum_risk(run(cut_inputs(inputs, 6), '{"AAA": 0.5}'), cut_inputs(inputs, 6), SETTINGS)
    assert before["highest"] == pytest.approx(0.5 * 0.20, abs=1e-4)
    broken = dataclasses.replace(inputs, cash_returns=np.full(n, -1.0))                  # a wrong cash rate gives no ratio
    assert maximum_risk(run(broken, '{"AAA": 0.5}'), broken, SETTINGS)["return_per_highest"] is None
    idle = maximum_risk(run(inputs, "None"), inputs, SETTINGS)
    assert idle["highest"] == 0 and idle["return_per_highest"] is None and idle["funds"] == {}


@pytest.mark.parametrize("bad", [0, -0.1, 1.5, "0.2", True, float("nan")])
def test_a_declared_risk_must_be_a_share_of_the_account(bad):
    with pytest.raises(ValueError, match="max_risk"):
        checked(bad)
    assert checked(None) is None and checked(1) == 1.0


@pytest.fixture(scope="module")
def leaning():
    return simulated("leans", 2)


def verdict(leaning, declared, **more):
    subject, inputs, cap = leaning
    return evaluated(dataclasses.replace(subject, max_risk=declared), inputs, cap, {**FAST, **more})


def risk_checks(done) -> dict:
    return {g["name"]: c["passed"] for g in done.gates for c in g["checks"] if c["name"] == RISK_CHECK}


def test_a_strategy_that_declares_nothing_is_reported_and_judged_as_before(leaning):
    plain = verdict(leaning, None)
    assert plain.verdict == "tested" and risk_checks(plain) == {}
    assert set(plain.maximum_risk) == {"development", "holdout"}
    # neither fund has an entry, so both count at the cautious 35% whatever they are
    assert 0.27 < plain.maximum_risk["development"]["usual"] < plain.maximum_risk["development"]["highest"] < 0.35
    assert "maximum_risk" not in json.dumps(plain.as_dict())
    # a limit it keeps to adds a check to three gates and changes nothing else
    kept = verdict(leaning, 0.35)
    assert kept.verdict == "tested" and risk_checks(kept) == {"audit": True, "stress": True, "holdout": True}
    for gate, same in zip(kept.gates, plain.gates):
        assert [c for c in gate["checks"] if c["name"] != RISK_CHECK] == same["checks"] and gate["numbers"] == same["numbers"]


def test_going_past_the_declared_risk_fails_in_development_and_in_the_test(leaning):
    low = verdict(leaning, 0.20)
    assert low.verdict == "rejected" and low.failure == {"gate": "audit", "checks": [RISK_CHECK]} and not low.holdout_released
    # a crash in the test makes the fund's terrible day, and so the risk, larger than it was in development
    subject, inputs, cap = leaning
    m = inputs.market
    arrays = {k: v.copy() for k, v in m.arrays.items()}
    for name in ("open", "high", "low", "close", "raw_open", "raw_high", "raw_low", "raw_close"):
        if name in arrays:
            arrays[name][cap + 900:, 0] *= 0.5
    crashed = dataclasses.replace(inputs, market=type(m)(m.keys, m.calendar, m.symbols, arrays, m.store_kind))
    done = evaluated(dataclasses.replace(subject, max_risk=0.35), crashed, cap, FAST)
    assert done.verdict == "rejected" and done.failure == {"gate": "holdout", "checks": [RISK_CHECK]} and done.holdout_released
    assert risk_checks(done) == {"audit": True, "stress": True, "holdout": False}


def test_stress_runs_are_held_to_the_declared_risk(leaning):
    # just above what development reached: orders that are missed leave the holdings to drift further
    highest = verdict(leaning, None).maximum_risk["development"]["highest"]
    done = verdict(leaning, highest + 1e-6)
    assert risk_checks(done)["audit"] and done.failure["gate"] == "stress" and RISK_CHECK in done.failure["checks"]
