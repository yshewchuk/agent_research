"""The edge over the fair benchmark, its block-based t-statistic, and block resampling.

The edge is the strategy's daily return minus the fair benchmark's: a fixed mix at the
strategy's average closing weights, on the same inputs and costs. On five-minute bars a day is a
session, and the benchmark is the cost-free mix at the strategy's average weights by time of day
(engine/sim/time_of_day.py). Every count of bars below is then a count of sessions.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from engine.sim.accounting import Inputs, Simulation, simulate
from engine.sim.stats import performance_frame
from engine.sim.time_of_day import Comparison as TimeOfDayMix
from engine.sim.time_of_day import session_returns


class FixedMixSource:
    """engine.sim.benchmarks.fixed_mix with a settable interval, counted from the run's first bar.
    At 21 bars the two give identical decisions; a test checks it."""

    def __init__(self, weights: Mapping[str, float], start: int = 0, every: int = 21):
        self.weights = {fund: float(w) for fund, w in weights.items()}
        self.start = start
        self.every = every

    def decide(self, bar, holdings):
        if (bar - self.start) % self.every == 0:
            return dict(self.weights)
        return None


def average_weights(run: Simulation) -> dict[str, float]:
    """Average closing weights, including days out of the market."""
    return {fund: float(w) for fund, w in run.weights.mean().items()}


def fair_benchmark(inputs: Inputs, weights: Mapping[str, float], *, starting_cash: float, start: int = 0,
                   stop: int | None = None, every: int = 21) -> Simulation:
    return simulate(inputs, FixedMixSource(weights, start, every), starting_cash=starting_cash,
                    start=start, stop=stop)


def daily_returns(run: Simulation | TimeOfDayMix) -> np.ndarray:
    """One return a day. On five-minute bars one a session, the first from the starting cash."""
    if isinstance(run, TimeOfDayMix):
        return run.returns
    if run.interval == "5m":
        return session_returns(run)
    equity = run.equity.to_numpy(float)
    previous = equity[:-1]
    return np.divide(np.diff(equity), previous, out=np.zeros_like(previous), where=previous > 0)


def days_in(run: Simulation) -> int:
    """The days a run covers: its bars, or its sessions on five-minute bars."""
    return len(run.session_equity if run.interval == "5m" else run.equity)


def days_with_fills(run: Simulation) -> int:
    if run.interval == "5m":
        return int((performance_frame(run).orders > 0).sum())
    return len({f.bar for f in run.fills})


def holding_period(run: Simulation, bounds) -> float:
    """Twice the average invested value over the average value traded per bar.

    A position of value V held for H bars and then sold trades 2V in H bars, so this is
    the average holding time of the money in the market. A run that stays in cash gets the
    lower bound.
    """
    frame = performance_frame(run)
    invested = float((frame.equity - frame.cash).mean())
    traded = float(frame.traded.mean())
    low, high = bounds
    if traded <= 0 or invested <= 0:
        return float(high) if invested > 0 else float(low)
    return float(min(max(2 * invested / traded, low), high))


def block_length(holding: float, min_block: int) -> int:
    return max(int(min_block), math.ceil(holding))


def standard_errors(x: np.ndarray, block: int) -> np.ndarray:
    """The standard error of each row's mean, from overlapping block means.

    For a row of n values and blocks of b, the long-run variance is
        n b / ((n - b + 1)(n - b)) * sum over j of (mean of x[j:j+b] - mean of x)^2,
    the variance a moving-block bootstrap of the mean would give, with a correction for the
    estimated mean (Meketon and Schmeiser's overlapping batch means). With b = 1 it is the
    ordinary sample variance. A row shorter than two blocks, or with a long-run standard
    deviation below 1e-12 a bar, gives NaN.
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    n = x.shape[1]
    out = np.full(x.shape[0], np.nan)
    if n < 2 * block:
        return out
    sums = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x - x.mean(axis=1)[:, None], axis=1)], axis=1)
    windows = (sums[:, block:] - sums[:, :-block]) / block
    variance = n * block / ((n - block + 1) * (n - block)) * np.sum(windows ** 2, axis=1)
    # Two accounts that differ only by rounding have no measurable edge, not a huge t.
    ok = np.sqrt(np.maximum(variance, 0)) > 1e-12
    out[ok] = np.sqrt(variance[ok] / n)
    return out


def t_statistics(x: np.ndarray, block: int) -> np.ndarray:
    """Mean over standard error for each row."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    return x.mean(axis=1) / standard_errors(x, block)


def t_statistic(x: np.ndarray, block: int) -> float | None:
    value = float(t_statistics(x, block)[0])
    return None if math.isnan(value) else value


def resample_rows(rng: np.random.Generator, n: int, length: int, block: int, samples: int) -> np.ndarray:
    """Indices of a circular block bootstrap: blocks of consecutive bars from random starts,
    wrapping at the end so every bar is equally likely, joined and cut to length."""
    block = min(block, n)
    count = math.ceil(length / block)
    starts = rng.integers(0, n, size=(samples, count))
    rows = (starts[:, :, None] + np.arange(block)).reshape(samples, -1) % n
    return rows[:, :length]


@dataclass(frozen=True)
class Edge:
    returns: np.ndarray          # daily edge, one per close-to-close return
    block: int
    bars_per_year: int

    @property
    def mean(self) -> float:
        return float(self.returns.mean()) if len(self.returns) else 0.0

    @property
    def annual_mean(self) -> float:
        return self.mean * self.bars_per_year

    @property
    def annual_volatility(self) -> float | None:
        if len(self.returns) < 2:
            return None
        return float(self.returns.std(ddof=1) * math.sqrt(self.bars_per_year))

    @property
    def t(self) -> float | None:
        return t_statistic(self.returns, self.block)

    def numbers(self) -> dict:
        vol = self.annual_volatility
        return {"annual_edge": self.annual_mean, "annual_edge_volatility": vol,
                "edge_ratio": self.annual_mean / vol if vol else None, "t": self.t,
                "returns": len(self.returns), "block_bars": self.block}


def edge_of(run: Simulation, benchmark: Simulation | TimeOfDayMix, block: int, bars_per_year: int) -> Edge:
    return Edge(daily_returns(run) - daily_returns(benchmark), block, bars_per_year)


def max_drawdowns(returns: np.ndarray) -> np.ndarray:
    """Largest fractional drop from a running peak for each row of daily returns."""
    paths = np.cumprod(1 + np.atleast_2d(returns), axis=1)
    paths = np.concatenate([np.ones((paths.shape[0], 1)), paths], axis=1)
    peaks = np.maximum.accumulate(paths, axis=1)
    return np.max((peaks - paths) / peaks, axis=1)


def resampled_outcomes(strategy: np.ndarray, edge: Edge, *, samples: int, seed: int) -> dict:
    """5%, 50% and 95% points of the annual edge and the strategy's maximum drawdown,
    resampling the strategy's returns and its edge together in blocks."""
    n = len(edge.returns)
    if n < 2:
        return {"samples": 0}
    rows = resample_rows(np.random.default_rng(seed), n, n, edge.block, samples)
    annual = edge.returns[rows].mean(axis=1) * edge.bars_per_year
    drawdown = max_drawdowns(strategy[rows])
    points = (5, 50, 95)
    return {"samples": samples, "block_bars": edge.block,
            "annual_edge": dict(zip(("p5", "p50", "p95"), map(float, np.percentile(annual, points)))),
            "max_drawdown": dict(zip(("p5", "p50", "p95"), map(float, np.percentile(drawdown, points))))}


def evidence_share(edge: Edge, length: int, bar: float, *, share: float, samples: int, seed: int,
                   chunk: int = 250) -> float:
    """Share of resampled holdouts of `length` returns, with the mean edge cut to `share` of
    itself, whose t-statistic reaches `bar`."""
    x = edge.returns - (1 - share) * edge.mean
    n = len(x)
    if n < 2 or length < 2 * edge.block:
        return 0.0
    rng = np.random.default_rng(seed)
    hits = 0
    for done in range(0, samples, chunk):
        rows = resample_rows(rng, n, length, edge.block, min(chunk, samples - done))
        t = t_statistics(x[rows], edge.block)
        hits += int(np.sum(t >= bar))
    return hits / samples


def bar_by_length(bar: float, discount: float, holdout_bars: int) -> Callable[[int], float]:
    """The bar for holdouts of other lengths. `discount` is the part of `bar` that a web source takes off a result of
    `holdout_bars` bars. A longer holdout holds the same seen bars, and by the formula in engine/sources.py the discount
    then falls with the root of the length. Without one the bar is the same for all."""
    return lambda bars: bar - discount * (1 - math.sqrt(holdout_bars / bars))


def length_needed(edge: Edge, bar: float | Callable[[int], float], *, share: float, threshold: float, samples: int, seed: int,
                  start: int, limit: int, precision: int = 100) -> int | None:
    """The shortest holdout, in bars, whose evidence share reaches the threshold, or None
    beyond `limit`. `bar`: one for every length, or the bar by length. Each length uses the same random stream, so the search is repeatable. The
    search stops once the answer is known to within 1/precision of itself (or one bar)."""
    def enough(bars):
        return evidence_share(edge, bars - 1, bar(bars) if callable(bar) else bar, share=share, samples=samples, seed=seed) >= threshold

    return shortest_length(enough, start=start, limit=limit, precision=precision) if edge.mean > 0 else None


def shortest_length(enough, *, start: int, limit: int, precision: int = 100) -> int | None:
    """The shortest length from `start` for which `enough(length)` holds, to within 1/precision of
    itself (or one bar), or None when it does not hold at `limit`."""
    if not enough(limit):
        return None
    low, high = max(start, 2), limit          # not enough at low (the caller checked), enough at high
    if enough(low):
        return low
    while high - low > max(1, low // precision):
        middle = (low + high) // 2
        if enough(middle):
            high = middle
        else:
            low = middle
    return high
