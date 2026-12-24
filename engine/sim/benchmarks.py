"""Four comparisons that send ordinary decisions to the same account as the strategy.

Each starts from cash on the strategy's own first bar (its first measured bar,
engine/sim/measured.py), so that no comparison is credited or charged with bars the strategy
is not measured on."""
from __future__ import annotations

import math
from collections.abc import Mapping

from engine.sandbox import ta
from .accounting import Inputs, RuleBreach, Simulation, simulate
from .decisions import DecisionSource, InProcessSource, Strategy
from .stats import stats

VOLATILITY_INTERVAL = 5


def buy_and_hold(fund: str, start: int = 0, *, reinvest: bool = True) -> Strategy:
    """Buy as soon as possible. Every 21 closes invest the cash that has accumulated,
    including dividends. As at entry, the account buys only whole shares it can afford."""
    def decide(data, state, params):
        if not state.shares[fund] or (reinvest and (len(data.days) - 1 - start) % 21 == 0):
            return {fund: 1.0}
        return None

    return decide


def fixed_mix(weights: Mapping[str, float], start: int = 0) -> Strategy:
    """The strategy's average closing weights, including days it was out of the market. Bars
    are counted from `start`, the run's first bar, so that the mix is bought on that bar."""
    def decide(data, state, params):
        if (len(data.days) - 1 - start) % 21 == 0:
            return weights
        return None

    return decide


def moving_average(fund: str) -> Strategy:
    def decide(data, state, params):
        closes = data.series(fund, bars=200)
        if len(closes) < 200 or closes.isna().any():
            return None
        above = closes.iloc[-1] > closes.mean()
        if above != bool(state.shares[fund]):
            return {fund: float(above)}
        return None

    return decide


def volatility_at(data, fund: str) -> float:
    return ta.realized_vol(data.series(fund, bars=21), 20).iloc[-1]


def volatility_weight(vol: float, target: float) -> float:
    return 1.0 if vol <= target else target / vol


def volatility_target(fund: str, start: int = 0, target: float = 0.10) -> Strategy:
    """Bars are counted from `start`, the run's first bar, so that it decides on that bar."""
    def decide(data, state, params):
        if (len(data.days) - 1 - start) % VOLATILITY_INTERVAL:
            return None
        vol = volatility_at(data, fund)
        if not math.isfinite(vol):
            return None
        return {fund: volatility_weight(vol, target)}

    return decide


def benchmark_report(inputs: Inputs, source: DecisionSource, *, benchmark_fund: str,
                     starting_cash: float, max_orders_per_week: int | None = None, start: int = 0) -> dict:
    """A strategy breach stops the report. A benchmark breach replaces only its own statistics.
    The strategy and every comparison run from cash at `start`."""
    if benchmark_fund not in inputs.tradeable:
        raise ValueError("the benchmark fund must be tradeable")
    strategy = simulate(inputs, source, starting_cash=starting_cash, start=start,
                        max_orders_per_week=max_orders_per_week)
    return compare_with_benchmarks(inputs, strategy, benchmark_fund=benchmark_fund, starting_cash=starting_cash,
                                   max_orders_per_week=max_orders_per_week)


def compare_with_benchmarks(inputs: Inputs, strategy: Simulation, *, benchmark_fund: str, starting_cash: float,
                            max_orders_per_week: int | None = None, reinvest: bool = True) -> dict:
    """benchmark_report for a strategy that has already run on `inputs`, with the same starting
    cash and weekly limit. Every comparison starts from cash on the strategy's own first bar."""
    if benchmark_fund not in inputs.tradeable:
        raise ValueError("the benchmark fund must be tradeable")
    start = strategy.start

    def run(decisions):
        return simulate(inputs, decisions, starting_cash=starting_cash, start=start,
                        max_orders_per_week=max_orders_per_week)

    comparisons = {
        "buy_and_hold": buy_and_hold(benchmark_fund, start, reinvest=reinvest),
        "fixed_mix": fixed_mix(strategy.weights.mean().to_dict(), start),
        "moving_average": moving_average(benchmark_fund),
        "volatility_target": volatility_target(benchmark_fund, start),
    }
    report = {"strategy": stats(strategy)}
    for name, function in comparisons.items():
        try:
            comparison = run(InProcessSource(inputs.market, function))
        except RuleBreach as exc:
            report[name] = {"breach": {"bar": exc.bar, "rule": exc.rule, "detail": exc.detail}}
        else:
            report[name] = stats(comparison)
    return report
