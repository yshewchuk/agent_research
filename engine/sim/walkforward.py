"""Expanding training windows, consecutive tests from cash, and one-at-a-time parameter changes."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import product
from numbers import Integral

import numpy as np
import pandas as pd

from .accounting import Inputs, Simulation, simulate
from .decisions import InProcessSource, Params, load_strategy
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


def walk_forward(inputs: Inputs, strategy: str, *, starting_cash: float, train_bars: int, test_bars: int,
                 gap: int = 0, grid: Mapping[str, Iterable] | Iterable[Params] | None = None,
                 signals: Mapping[str, np.ndarray] | None = None,
                 max_orders_per_week: int | None = None) -> WalkForward:
    """The first test starts at train_bars. Fit on [0, test start - gap).

    Each simulation loads the trusted strategy afresh. A test can use the history
    before it for indicators, but inherits no positions, orders or strategy globals.
    """
    n = len(inputs.market)
    if (any(type(x) is not int for x in (train_bars, test_bars, gap))
            or not 0 <= gap < train_bars < n or test_bars < 1):
        raise ValueError("need 0 <= gap < train_bars < market length and positive test_bars")
    _, declared = load_strategy(strategy)
    points = _points(declared, grid)

    def run(params, start, stop):
        source = InProcessSource(inputs.market, strategy, signals, params)
        return simulate(inputs, source, starting_cash=starting_cash, start=start, stop=stop,
                        max_orders_per_week=max_orders_per_week)

    blocks, frames = [], []
    capital = starting_cash
    tried = 0
    for start in range(train_bars, n, test_bars):
        stop = min(start + test_bars, n)
        train_stop = start - gap
        chosen = points[0] if points else declared
        best = None
        for point in points:
            score = stats(run(point, 0, train_stop))["sharpe"]
            tried += 1
            # Ties keep the first point. Prefer any defined ratio to an undefined one.
            if score is not None and (best is None or score > best):
                chosen, best = point, score
        test = run(chosen, start, stop)
        blocks.append(Block(start, stop, train_stop, chosen.copy(), best, test))
        frame = performance_frame(test)
        # The block traded whole shares from starting_cash. Rescale money only
        # for the chained report, leaving the actual fills in the block intact.
        frame[["equity", "cash", "traded"]] *= capital / starting_cash
        capital = frame.equity.iloc[-1]
        frames.append(frame)

    curve = pd.concat(frames)
    return WalkForward(blocks, curve.equity, summarize(curve), tried + len(blocks), len(points), tried)


def nearby_parameters(inputs: Inputs, strategy: str, *, starting_cash: float,
                      signals: Mapping[str, np.ndarray] | None = None,
                      max_orders_per_week: int | None = None) -> Nearby:
    """Full-period results. Skip repeats and changes that round back to the declared value."""
    _, declared = load_strategy(strategy)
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
            params = {**declared, name: value}
            source = InProcessSource(inputs.market, strategy, signals, params)
            result = simulate(inputs, source, starting_cash=starting_cash, max_orders_per_week=max_orders_per_week)
            rows.append({"parameter": name, "value": value, "params": params, "stats": stats(result)})
    return Nearby(rows, len(rows))
