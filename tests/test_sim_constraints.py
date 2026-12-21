from pathlib import Path

import pytest
import yaml

from engine.sim.accounting import RuleBreach, build_inputs, simulate
from engine.sim.constraints import check_constraints
from engine.sim.decisions import InProcessSource
from tests.synth import bars_frame


def account(limit):
    path = Path(__file__).resolve().parents[1] / "templates" / "config" / "constraints.yaml"
    settings = yaml.safe_load(path.read_text())
    settings["max_orders_per_week"] = limit
    return settings


def check(targets, limit=2):
    market = build_inputs(bars_frame({s: [10] * 8 for s in "ABC"}), tradeable=["A", "B"])
    source = InProcessSource(market.market, lambda data, state, params: targets.get(len(data.days) - 1))
    return check_constraints(market, source, account(limit), starting_cash=100)


@pytest.mark.parametrize("target,rule", [
    ({"A": -0.1}, "long_only"), ({"A": 0.6, "B": 0.6}, "no_margin"), ({"C": 1}, "tradeable"),
])
def test_refuse_first_invalid_decision(target, rule):
    result = check({1: target, 2: {"unknown": 1}})
    assert not result.permitted
    assert (result.bar, result.rule) == (1, rule)


def test_five_bars_roll_with_the_fills_and_expire_on_the_sixth():
    # Fills on bars 2, 4 and 6 span a fixed week boundary but fit in five bars.
    breach = check({1: {"A": 1}, 3: {}, 5: {"A": 1}, 6: {"A": -1}})
    assert not breach.permitted
    assert (breach.bar, breach.rule) == (6, "max_orders_per_week")
    assert check({1: {"A": 1}, 3: {}, 6: {"A": 1}}).permitted


def test_two_funds_count_twice_but_unfilled_orders_do_not_count():
    result = check({0: {"A": 0.5, "B": 0.5}}, limit=1)
    assert not result.permitted and result.bar == 1
    bars = bars_frame({"A": [10, 10, 10]}, opens={"A": [10, 110, 10]})
    inputs = build_inputs(bars)
    source = InProcessSource(inputs.market, lambda *_: {"A": 1})
    with pytest.raises(RuleBreach, match="bar 2: max_orders_per_week"):
        simulate(inputs, source, starting_cash=100, max_orders_per_week=0)


@pytest.mark.parametrize("key,value", [
    ("allow_shorting", True), ("long_only", False), ("allow_margin", True), ("max_orders_per_week", -1),
])
def test_invalid_settings_are_distinct_from_strategy_breaches(key, value):
    inputs = build_inputs(bars_frame({"A": [10]}))
    source = InProcessSource(inputs.market, lambda *_: None)
    with pytest.raises(ValueError, match=key):
        check_constraints(inputs, source, {**account(5), key: value}, starting_cash=100)
