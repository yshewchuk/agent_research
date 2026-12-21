import numpy as np
import pytest

from engine.sim.accounting import RuleBreach, build_inputs
from engine.sim.decisions import trusted_factory
from engine.sim.walkforward import nearby_parameters, walk_forward
from tests.synth import bars_frame


CHOICE = """PARAMS = {"choice": 1}
first = True
def decide(data, state, params):
    global first
    if first:
        first = False
        assert state.cash == 100 and sum(state.shares.values()) == 0
        return {"A" if params["choice"] == 0 else "B": 1}
"""


def market():
    # A leads through bar 3. The reversal on bar 4 is inside the first gap.
    return build_inputs(bars_frame({"A": [10, 11, 10, 12, 1, 2, 2, 3, 4, 4, 4, 4],
                                    "B": [10, 9, 10, 8, 15, 15, 15, 15, 10, 12, 11, 12]}, calendar=False))


def test_pick_by_expanding_history_excluding_the_gap_then_chain_fresh_accounts():
    inputs = market()
    result = walk_forward(inputs, *trusted_factory(inputs.market, CHOICE), starting_cash=100, train_bars=5, test_bars=3, gap=1,
                          grid={"choice": [1, 0, 1]})
    assert [(b.train_stop, b.start, b.stop) for b in result.blocks] == [(4, 5, 8), (7, 8, 11), (10, 11, 12)]
    first, second, last = result.blocks
    assert first.params == {"choice": 0} and second.params == {"choice": 1}
    assert first.run.equity.tolist() == [100, 100, 150]
    assert second.run.equity.tolist() == [100, 120, 110]
    assert last.run.equity.tolist() == [100]
    assert result.equity.index.equals(inputs.market.days[5:])
    np.testing.assert_allclose(result.equity, [100, 100, 150, 150, 180, 165, 165])
    assert result.stats["total_return"] == pytest.approx(0.65)
    assert result.stats["orders"] == 2
    assert result.stats["turnover"] == pytest.approx(250 / result.equity.mean())
    assert result.grid_points == 2 and result.grid_points_tried == 6 and result.simulations == 9
    without_gap = walk_forward(inputs, *trusted_factory(inputs.market, CHOICE), starting_cash=100, train_bars=5, test_bars=3,
                               grid=[{"choice": 1}, {"choice": 0}])
    assert without_gap.blocks[0].params == {"choice": 1}


def test_no_grid_skips_training_and_preserves_history_for_data_and_signals():
    inputs = market()
    strategy = """PARAMS = {"allocation": 0.5}
def decide(data, state, params):
    assert len(data.days) >= 5
    assert state.signal("past").iloc[-1] == len(data.days) - 1
    if state.shares["A"] == 0 and np.isfinite(data.price("A", back=4)):
        return {"A": params["allocation"]}
"""
    result = walk_forward(inputs, *trusted_factory(inputs.market, strategy, {"past": np.arange(12)}),
                          starting_cash=100, train_bars=4, test_bars=4, gap=2)
    assert result.simulations == 2 and result.grid_points == result.grid_points_tried == 0
    assert [b.params for b in result.blocks] == [{"allocation": 0.5}] * 2
    assert [b.run.fills[0].shares for b in result.blocks] == [50, 12]
    assert all(b.train_sharpe is None for b in result.blocks)


def test_ties_and_undefined_ratios_keep_first_point_and_trial_count_includes_tests():
    inputs = build_inputs(bars_frame({"A": [10] * 6, "B": [10] * 6}))
    result = walk_forward(inputs, *trusted_factory(inputs.market, CHOICE), starting_cash=100, train_bars=2, test_bars=4, grid={"choice": [0, 1]})
    assert result.blocks[0].params == {"choice": 0}
    assert result.blocks[0].train_sharpe is None and result.simulations == 3


def test_nearby_changes_one_value_and_skips_repeats_and_unchanged_values():
    strategy = """PARAMS = {"length": 4, "weight": 0.5, "fixed": 1, "zero": 0.0}
def decide(data, state, params):
    if len(data.days) == params["length"]:
        return {"A": params["weight"]}
"""
    inputs = build_inputs(bars_frame({"A": [10] * 5 + [11] * 3}))
    result = nearby_parameters(inputs, *trusted_factory(inputs.market, strategy), starting_cash=100)
    assert result.simulations == 6 and result.grid_points_tried == 0
    assert [(r["parameter"], r["value"]) for r in result.rows] == [
        ("length", 3), ("length", 5), ("weight", 0.4), ("weight", 0.45), ("weight", 0.55), ("weight", 0.6)]
    for row in result.rows:
        base = {"length": 4, "weight": 0.5, "fixed": 1, "zero": 0.0}
        assert row["params"] == {**base, row["parameter"]: row["value"]}
        assert row["stats"]["orders"] == 1
        assert row["stats"]["total_return"] == pytest.approx(int(row["params"]["weight"] * 10) / 100)


def test_invalid_windows_and_grids_are_refused_and_limits_apply_in_tests():
    with pytest.raises(ValueError, match="gap"):
        walk_forward(market(), *trusted_factory(market().market, CHOICE), starting_cash=100, train_bars=5, test_bars=3, gap=5)
    with pytest.raises(ValueError, match="undeclared"):
        walk_forward(market(), *trusted_factory(market().market, CHOICE), starting_cash=100, train_bars=5, test_bars=3, grid={"other": [2]})
    with pytest.raises(RuleBreach, match="bar 6: max_orders_per_week"):
        walk_forward(market(), *trusted_factory(market().market, CHOICE), starting_cash=100, train_bars=5, test_bars=3, max_orders_per_week=0)
