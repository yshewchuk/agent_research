import numpy as np
import pytest

from engine.sim.accounting import RuleBreach, build_inputs, simulate
from engine.sim.benchmarks import (benchmark_report, buy_and_hold, compare_with_benchmarks, fixed_mix,
                                   moving_average, volatility_target)
from engine.sim.decisions import InProcessSource
from tests.synth import bars_frame, day_labels, dividends_frame, splits_frame


def run(inputs, strategy):
    return simulate(inputs, InProcessSource(inputs.market, strategy), starting_cash=10_000)


@pytest.mark.parametrize("calendar", [True, False])
def test_report_uses_the_same_costs_and_strategy_average_including_cash_days(calendar):
    bars = bars_frame({"A": [10] * 4, "B": [20] * 4, "REF": [1] * 4}, calendar)
    inputs = build_inputs(bars, tradeable=["B", "A"], costs={"commission_per_order": 1,
                                                           "spread_bps_by_fund": {"B": 10}})
    strategy = InProcessSource(inputs.market, buy_and_hold("B"))
    report = benchmark_report(inputs, strategy, benchmark_fund="B", starting_cash=10_000)
    assert set(report) == {"strategy", "buy_and_hold", "fixed_mix", "moving_average", "volatility_target"}
    assert report["strategy"] == report["buy_and_hold"]
    # 499 shares after costs. The fixed mix uses 3/4 of their closing weight.
    assert report["strategy"]["total_return"] == pytest.approx(-(499 * 0.02 + 1) / 10_000)
    assert report["fixed_mix"]["total_return"] == pytest.approx(-(374 * 0.02 + 1) / 10_000)
    assert report["moving_average"]["orders"] == report["volatility_target"]["orders"] == 0
    with pytest.raises(ValueError, match="tradeable"):
        benchmark_report(inputs, strategy, benchmark_fund="REF", starting_cash=10_000)


def test_comparison_breach_keeps_strategy_and_other_benchmarks():
    inputs = build_inputs(bars_frame({"A": [10] * 8, "B": [10] * 8}))
    # The strategy buys five bars apart. Its average mix buys both funds on bar 1.
    targets = {0: {"A": 0.5}, 5: {"A": 0.5, "B": 0.5}}
    source = InProcessSource(inputs.market, lambda data, *_: targets.get(len(data.days) - 1))
    report = benchmark_report(inputs, source, benchmark_fund="A", starting_cash=10_000, max_orders_per_week=1)
    assert report["strategy"]["orders"] == 2
    assert report["buy_and_hold"]["orders"] == 1
    breach = report["fixed_mix"]["breach"]
    assert (breach["bar"], breach["rule"]) == (1, "max_orders_per_week")
    assert breach["detail"]
    assert report["moving_average"]["orders"] == report["volatility_target"]["orders"] == 0


def test_strategy_breach_still_stops_the_report():
    inputs = build_inputs(bars_frame({"A": [10, 10]}))
    source = InProcessSource(inputs.market, buy_and_hold("A"))
    with pytest.raises(RuleBreach, match="bar 1: max_orders_per_week"):
        benchmark_report(inputs, source, benchmark_fund="A", starting_cash=100, max_orders_per_week=0)


def test_buy_and_hold_reinvests_dividends_in_whole_shares_after_costs():
    bars = bars_frame({"A": [10] * 26 + [12]})
    dividend = dividends_frame([("A", day_labels(27, True)[10], 1.0)])
    inputs = build_inputs(bars, dividends=dividend, costs={"commission_per_order": 1})
    result = simulate(inputs, InProcessSource(inputs.market, buy_and_hold("A", 3)), starting_cash=101, start=3)
    # Ten shares leave no cash. Their $10 dividend cannot cover a share plus commission.
    assert len(result.fills) == 1 and result.cash.iloc[-1] == 10
    result = simulate(inputs, InProcessSource(inputs.market, buy_and_hold("A", 3)), starting_cash=112, start=3)
    # $1 remains at entry. The $11 dividend buys one more share, leaving $1 after commission.
    assert [(f.bar, f.shares, f.cost) for f in result.fills] == [(4, 11, 1), (25, 1, 1)]
    assert result.cash.iloc[-1] == 1 and result.equity.iloc[-1] == 145
    old = compare_with_benchmarks(inputs, result, benchmark_fund="A", starting_cash=112, reinvest=False)
    assert old["buy_and_hold"]["orders"] == 1
    assert old["buy_and_hold"]["total_return"] == pytest.approx(144 / 112 - 1)


def test_fixed_mix_rebalances_every_21_closes():
    inputs = build_inputs(bars_frame({"A": [10] * 2 + [20] * 22}))
    result = run(inputs, fixed_mix({"A": 0.5}))
    assert [(f.bar, f.shares) for f in result.fills] == [(1, 500), (22, -125)]


def test_moving_average_uses_200_adjusted_closes_and_trades_next_open():
    # After a split, an adjusted close of 12 beats the average but a raw 6 would not.
    bars = bars_frame({"A": [10] * 199 + [6, 5, 5]})
    inputs = build_inputs(bars, splits_frame([("A", day_labels(202, True)[199], 1, 2)]))
    result = run(inputs, moving_average("A"))
    assert [(f.bar, f.shares) for f in result.fills] == [(200, 1666), (201, -1666)]


def test_volatility_target_uses_twenty_adjusted_log_returns_and_resets_every_five():
    closes = np.array([10] * 21 + [11] * 6)
    bars = bars_frame({"A": closes})
    result = run(build_inputs(bars), volatility_target("A"))
    assert [f.bar for f in result.fills] == [21, 26]
    assert result.shares.A.iloc[21] == 1000          # zero volatility, capped at 100%
    vol = np.std(np.diff(np.log(closes[5:26])), ddof=1) * np.sqrt(252)
    assert result.shares.A.iloc[26] == int(1000 * 0.10 / vol)
