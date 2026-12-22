"""Expanding training windows, consecutive tests from cash, and one-at-a-time parameter changes."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from itertools import product
from numbers import Integral

import pandas as pd

from .accounting import Inputs, RuleBreach, Simulation, simulate
from .decisions import Params, SourceFactory, close_source
from .stats import performance_frame, stats, summarize


@dataclass
class Block:
    start: int
    stop: int
    train_stop: int
    params: Params
    train_sharpe: float | None
    run: Simulation


@dataclass
class WalkForward:
    blocks: list[Block]
    equity: pd.Series
    stats: dict
    simulations: int
    grid_points: int             # distinct points in the grid
    grid_points_tried: int       # including each new fit of the same point


@dataclass
class Nearby:
    rows: list[dict]
    simulations: int
    grid_points_tried: int = 0


def _points(declared, grid):
    """Accept either a grid of axes or a list of individual parameter mappings."""
    if grid is None:
        return []
    if isinstance(grid, Mapping):
        if not grid:
            return []
        keys = list(grid)
        combinations = product(*(grid[k] for k in keys))
        grid = (dict(zip(keys, values)) for values in combinations)
    points = []
    seen = set()
    for overrides in grid:
        if unknown := overrides.keys() - declared.keys():
            raise ValueError(f"undeclared parameters: {sorted(unknown)}")
        point = {**declared, **overrides}
        key = tuple(point.values())
        if key not in seen:
            points.append(point)
            seen.add(key)
    return points


class _Pool:
    """Simulations side by side, at most `parallel` at once. Results are read in the order the
    work was given, so the first failure in that order is the one raised; once anything has
    failed, work not yet started is cancelled."""

    def __init__(self, parallel: int):
        if isinstance(parallel, bool) or not isinstance(parallel, int) or parallel < 1:
            raise ValueError("parallel must be a whole number of at least 1")
        self._executor = ThreadPoolExecutor(max_workers=parallel)

    def submit(self, fn: Callable, *args) -> Future:
        return self._executor.submit(fn, *args)

    def __enter__(self):
        return self

    def __exit__(self, kind, value, tb):
        self._executor.shutdown(wait=True, cancel_futures=value is not None)


def _runner(inputs: Inputs, make_source: SourceFactory, starting_cash: float, max_orders_per_week):
    def run(params: Params, start: int = 0, stop: int | None = None) -> Simulation:
        source = make_source(dict(params))
        try:
            return simulate(inputs, source, starting_cash=starting_cash, start=start, stop=stop,
                            max_orders_per_week=max_orders_per_week)
        finally:
            close_source(source)
    return run


def walk_forward(inputs: Inputs, make_source: SourceFactory, declared: Params, *, starting_cash: float,
                 train_bars: int, test_bars: int, gap: int = 0,
                 grid: Mapping[str, Iterable] | Iterable[Params] | None = None,
                 max_orders_per_week: int | None = None, parallel: int = 1, start: int = 0) -> WalkForward:
    """The first test starts at start + train_bars. Fit on [start, test start - gap).

    `start` is the strategy's first measured bar (engine/sim/measured.py): the windows are
    counted from it, and no training or test run covers an earlier bar.

    Every simulation gets a fresh source from `make_source`, so a test can use the history
    before it for indicators but inherits no positions, orders or strategy state. The
    training runs of all blocks go side by side first, then the tests (`parallel` at once).
    """
    n = len(inputs.market)
    if (any(type(x) is not int for x in (train_bars, test_bars, gap, start)) or start < 0
            or not 0 <= gap < train_bars < n - start or test_bars < 1):
        raise ValueError("need 0 <= gap < train_bars < bars from the start and positive test_bars")
    points = _points(declared, grid)
    run = _runner(inputs, make_source, starting_cash, max_orders_per_week)
    first = start

    def sharpe(point, train_stop):
        return stats(run(point, first, train_stop))["sharpe"]

    windows = [(start, min(start + test_bars, n), start - gap) for start in range(first + train_bars, n, test_bars)]
    tried = 0
    with _Pool(parallel) as pool:
        training = [[pool.submit(sharpe, point, train_stop) for point in points] for _, _, train_stop in windows]
        choices = []
        for scores in training:
            chosen = points[0] if points else declared
            best = None
            for point, future in zip(points, scores):
                score = future.result()
                tried += 1
                # Ties keep the first point. Prefer any defined ratio to an undefined one.
                if score is not None and (best is None or score > best):
                    chosen, best = point, score
            choices.append((chosen, best))
        tests = [pool.submit(run, chosen, start, stop) for (start, stop, _), (chosen, _) in zip(windows, choices)]
        runs = [future.result() for future in tests]

    blocks, frames = [], []
    capital = starting_cash
    for (start, stop, train_stop), (chosen, best), test in zip(windows, choices, runs):
        blocks.append(Block(start, stop, train_stop, chosen.copy(), best, test))
        frame = performance_frame(test)
        # The block traded whole shares from starting_cash. Rescale money only
        # for the chained report, leaving the actual fills in the block intact.
        frame[["equity", "cash", "traded"]] *= capital / starting_cash
        capital = frame.equity.iloc[-1]
        frames.append(frame)

    curve = pd.concat(frames)
    return WalkForward(blocks, curve.equity, summarize(curve), tried + len(blocks), len(points), tried)


def nearby_parameters(inputs: Inputs, make_source: SourceFactory, declared: Params, *, starting_cash: float,
                      max_orders_per_week: int | None = None, parallel: int = 1, start: int = 0) -> Nearby:
    """Full-period results from `start`, the strategy's first measured bar. Skip repeats and
    changes that round back to the declared value.
    A value that breaks an account rule gets `breach` (bar, rule, detail) and no statistics."""
    rows = []
    for name, original in declared.items():
        seen = {original}
        for factor in (0.8, 0.9, 1.1, 1.2):
            value = original * factor
            if isinstance(original, Integral):
                value = round(value)
            if value in seen:
                continue
            seen.add(value)
            rows.append({"parameter": name, "value": value, "params": {**declared, name: value}})
    run = _runner(inputs, make_source, starting_cash, max_orders_per_week)
    with _Pool(parallel) as pool:
        futures = [pool.submit(run, row["params"], start) for row in rows]
        for row, future in zip(rows, futures):
            try:
                row["stats"] = stats(future.result())
            except RuleBreach as exc:
                # a nearby value that breaks an account rule is a result about the neighbourhood
                row["stats"] = None
                row["breach"] = {"bar": exc.bar, "rule": exc.rule, "detail": exc.detail}
    return Nearby(rows, len(rows))
