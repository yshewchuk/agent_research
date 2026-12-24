"""The owner's comparison with the plain volatility rule, on made-up daily bars."""
import json

import numpy as np
import pytest

from engine.evaluation import report_text
from engine.gates import cut_inputs, evaluate, resolve_settings
from engine.gates.plain_rule import _conclusion, compare_plain, plain_lines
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
                                      "orders", "yearly_turnover"}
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
    assert found["conclusion"].startswith(f"{word.capitalize()} on yearly return (")
    assert found["average_holding"] == pytest.approx(found["rule_average_holding"], abs=0.0005)
    rule = simulate(inputs, InProcessSource(inputs.market, volatility_target("A", 23, found["target"])),
                    starting_cash=100_000, start=23)
    own = simulate(inputs, InProcessSource(inputs.market, decide), starting_cash=100_000, start=23)
    years = (len(own.equity) - 1) / SETTINGS["bars_per_year"]
    for metric, total, over in (("orders", "orders", 1), ("yearly_turnover", "turnover", years)):
        assert found["metrics"][metric]["difference"] == pytest.approx((stats(own)[total] - stats(rule)[total]) / over)


@pytest.mark.parametrize("points, text", [
    ((None, -0.3, None, None),
     "Better on downside swings (0.3 points smaller). "
     "Yearly return, worst fall and worst months cannot be told apart."),
    ((1.2, -0.04, -2, 0.4),
     "Better on yearly return (1.2 points higher), downside swings (less than 0.1 points smaller), "
     "worst fall (2.0 points smaller) and worst months (average return 0.4 points higher)."),
    ((-1.2, None, 2, -0.4),
     "Worse on yearly return (1.2 points lower), worst fall (2.0 points larger) and worst months "
     "(average return 0.4 points lower). Downside swings cannot be told apart."),
    ((None, None, None, None),
     "The strategy and the plain rule cannot be told apart on yearly return, "
     "downside swings, worst fall or worst months."),
    ((1.2, 0.3, None, None),
     "Mixed, so the strategy and the plain rule cannot be told apart overall: better on yearly return (1.2 points "
     "higher); worse on downside swings (0.3 points larger). Worst fall and worst months cannot be told apart."),
    ((None, None, -2, None),
     "Better only on worst fall (2.0 points smaller), not enough to call the strategy better. "
     "Yearly return, downside swings and worst months cannot be told apart."),
    ((None, None, None, -0.4),
     "Worse only on worst months (average return 0.4 points lower), not enough to call the strategy worse. "
     "Yearly return, downside swings and worst fall cannot be told apart.")])
def test_the_conclusion_names_the_measures_it_rests_on(points, text):
    # A clear difference has a range on its own side of zero. None is a range across zero.
    found = {key: {"difference": 0.001, "range_90": [-0.01, 0.01]} if p is None else
             {"difference": p / 100, "range_90": sorted([p / 200, p / 50])}
             for key, p in zip(("yearly_return", "downside_swings", "worst_fall", "worst_months"), points)}
    assert _conclusion(found) == text


def test_the_conclusion_says_when_the_draws_contradict_the_period():
    unclear = {"difference": 0, "range_90": [-0.01, 0.01]}
    found = {"yearly_return": {"difference": 0.01, "range_90": [0.005, 0.02]}, "downside_swings": unclear,
             "worst_fall": {"difference": 0.002, "range_90": [-0.02, -0.001]}, "worst_months": unclear}
    assert ("worst fall (0.2 points larger over the period itself, but smaller in nearly all draws)"
            in _conclusion(found))


def test_the_report_warns_about_development_only_and_shows_yearly_turnover():
    metric = {"difference": 1.25, "range_90": [0.9, 1.6]}
    found = {"fund": "A", "target": 0.1, "average_holding": 0.5, "rule_average_holding": 0.5, "samples": 150,
             "block_bars": 63, "conclusion": "Made up.",
             "metrics": dict.fromkeys(("yearly_return", "downside_swings", "worst_fall", "worst_months", "orders",
                                       "yearly_turnover"), metric)}
    warning = "The strategy was designed on these years, so any advantage here is probably flattering."
    development, test = (plain_lines({period: found}) for period in ("development", "holdout"))
    assert development[-3:] == ["Made up.", warning, ""] and warning not in test
    assert "  yearly turnover as a multiple of the account +1.25 (+0.90 to +1.60)" in test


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
