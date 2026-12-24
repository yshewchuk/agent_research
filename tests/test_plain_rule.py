"""The owner's comparison with the plain volatility rule, on made-up daily bars."""
import json

import numpy as np
import pytest

from engine.evaluation import report_text
from engine.gates import cut_inputs, evaluate, resolve_settings
from engine.gates.plain_rule import compare_plain, plain_lines
from engine.sim.accounting import build_inputs, simulate
from engine.sim.benchmarks import fixed_mix, volatility_target
from engine.sim.decisions import InProcessSource
from engine.sim.stats import stats
from tests.study_lower_risk import evaluated, simulated
from tests.synth import bars_frame, random_walk

FAST = {"stress": {"resampling_samples": 150, "missed_order_seeds": 5}, "evidence": {"samples": 500}}
SETTINGS = resolve_settings(FAST)


def compare(inputs, decide):
    run = simulate(inputs, InProcessSource(inputs.market, decide), starting_cash=100_000, start=23)
    return compare_plain(run, inputs, 63, SETTINGS, 20)


def test_the_plain_rule_in_disguise_has_no_difference_even_in_the_resamples():
    inputs = build_inputs(bars_frame({"B": random_walk(630, 1), "A": random_walk(630, 2)}),
                          costs={"commission_per_order": 2, "spread_bps": 5})
    found = compare(inputs, volatility_target("A", 23))
    assert found["fund"] == "A" and found["target"] == 0.1
    assert found["average_holding"] == found["rule_average_holding"]
    assert set(found["metrics"]) == {"yearly_return", "downside_swings", "worst_fall", "worst_months",
                                      "orders", "turnover"}
    for metric in found["metrics"].values():
        assert metric == {"difference": 0, "range_90": [0, 0]}
    assert "cannot be told apart" in found["conclusion"]
    assert "not applicable" in " ".join(plain_lines({"development": compare(inputs, fixed_mix({"A": .4, "B": .4}))}))


@pytest.mark.parametrize("good, word", [(True, "better"), (False, "worse")])
def test_good_and_bad_timing(good, word):
    # The fund alternates gains and losses. Buy for the next up day, or for the next down day.
    prices = np.tile([50, 50.20], 450)
    inputs = build_inputs(bars_frame({"A": prices}))

    def decide(data, state, params):
        return {"A": 0.8 if (len(data.days) % 2 == 1) == good else 0}

    found = compare(inputs, decide)
    assert word in found["conclusion"]
    assert found["average_holding"] == pytest.approx(found["rule_average_holding"], abs=0.0005)
    rule = simulate(inputs, InProcessSource(inputs.market, volatility_target("A", 23, found["target"])),
                    starting_cash=100_000, start=23)
    own = simulate(inputs, InProcessSource(inputs.market, decide), starting_cash=100_000, start=23)
    for metric in ("orders", "turnover"):
        assert found["metrics"][metric]["difference"] == pytest.approx(stats(own)[metric] - stats(rule)[metric])


def test_target_is_frozen_before_release_and_old_reports_still_render():
    subject, inputs, cap = simulated("sized", 1)
    before = evaluate(subject, cut_inputs(inputs, cap), release_holdout=None, starting_cash=100_000,
                      holdout_bars=len(inputs.market) - cap, constraints={"max_orders_per_week": 20}, settings=FAST)
    after = evaluated(subject, inputs, cap, FAST)
    assert before.verdict == "holdout_not_released" and after.verdict == "passed"
    assert before.plain_rule == {"development": after.plain_rule["development"]}
    assert after.plain_rule["holdout"]["target"] == before.plain_rule["development"]["target"]
    json.dumps(after.plain_rule, allow_nan=False)
    old = dict(strategy_id="str-0001", checksum="old", store="disguised", seen_through=100,
               signals=[], params={}, claim=subject.claim, holdout={"bars": 30, "last_day": 130},
               holdout_requested=False, subject={"trials": {"total": 1, "run": 1, "signals": {}},
                                                "prior_holdout_runs": 0},
               simulator_same_as_submission=True, measured_with={}, started="then", report=before.as_dict())
    assert "plain volatility rule" not in report_text(old)
    assert "plain volatility rule" in report_text(dict(old, plain_rule=before.plain_rule))
