"""Expanding training windows, consecutive tests from cash, and one-at-a-time parameter changes."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import product
from numbers import Integral

import numpy as np
import pandas as pd

from engine.runner import StrategyError
from .accounting import Inputs, RuleBreach, Simulation, simulate
from .decisions import Params, SourceFactory, close_source
from .funds import FundGuard, FundRecord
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
    # daily bars: {repr of a point's parameters: its run from the first measured bar to the last, or what it failed with
    # where that is after the last training day}. Empty where the training runs had to be made one by one
    whole: dict[str, Simulation | RuleBreach | StrategyError] = field(default_factory=dict)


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


class Pool:
    """Tasks side by side, at most `parallel` at once. Results are read in the order the
    work was given, so the first failure in that order is the one raised; once anything has
    failed, work not yet started is cancelled.

    A task is called as task(inputs, make_source, *args): by `apart`, in a process of its own (engine/sim/processes.py),
    or without one by a thread here. Then the simulations take turns at the engine's side of their work."""

    def __init__(self, inputs: Inputs, make_source: SourceFactory, parallel: int, apart: Callable | None = None):
        if isinstance(parallel, bool) or not isinstance(parallel, int) or parallel < 1:
            raise ValueError("parallel must be a whole number of at least 1")
        self._executor = ThreadPoolExecutor(max_workers=parallel)
        self._run = apart or (lambda task, *args: task(inputs, make_source, *args))

    def submit(self, task: Callable, *args) -> Future:
        return self._executor.submit(self._run, task, *args)

    def __enter__(self):
        return self

    def __exit__(self, kind, value, tb):
        self._executor.shutdown(wait=True, cancel_futures=value is not None)


# The tasks. `options` are simulate's own.

def _run(inputs: Inputs, make_source: SourceFactory, options: dict, params: Params, start: int,
         stop: int | None = None) -> Simulation:
    source = make_source(dict(params))
    try:
        return simulate(inputs, source, start=start, stop=stop, enforce_flat=True, **options)
    finally:
        close_source(source)


def _stats(*task) -> dict:
    """Only the statistics are kept of a run, never all the bar matrices."""
    return stats(_run(*task))


def _stats_and(measure: Callable, inputs: Inputs, make_source: SourceFactory, *task) -> tuple[dict, object]:
    run = _run(inputs, make_source, *task)
    return stats(run), measure(run, inputs)


def _sharpe(*task) -> float | None:
    return _stats(*task)["sharpe"]


def _expanding_scores(inputs, make_source, options, point, start, stops) -> list[float | None]:
    return _scores_at(_run(inputs, make_source, options, point, start, stops[-1]), start, stops)


def _scores_at(run: Simulation, start: int, stops: list[int]) -> list[float | None]:
    # All fits start from the same cash, state and history. A child receives only
    # the prefix at each decision. Later fills cannot change an earlier close.
    frame = performance_frame(run)
    ends = (frame.bar_count.cumsum().to_numpy() if run.interval == "5m" else np.arange(1, len(frame) + 1)) + start
    return [summarize(frame.iloc[:ends.searchsorted(stop, side="right")])["sharpe"] for stop in stops]


def _whole(inputs: Inputs, make_source: SourceFactory, options: dict, point: Params, start: int,
           stops: list[int]) -> tuple[list[float | None], Simulation | RuleBreach | StrategyError]:
    """A point's score on each training window, from one run over the whole period, and that run. Where it fails only after
    the last training day, no training run would have: it has its scores, and the failure in place of the run."""
    def counted(params: Params):
        source = make_source(params)
        if isinstance(source, FundGuard):
            source.until = stops[-1]             # nor would one have asked for a fund after that day
        return source

    try:
        run = _run(inputs, counted, options, point, start)
    except (RuleBreach, StrategyError) as exc:
        return _expanding_scores(inputs, make_source, options, point, start, stops), exc
    return _scores_at(run, start, stops), run


def walk_forward(inputs: Inputs, make_source: SourceFactory, declared: Params, *, starting_cash: float,
                 train_bars: int, test_bars: int, gap: int = 0,
                 grid: Mapping[str, Iterable] | Iterable[Params] | None = None,
                 max_orders_per_week: int | None = None, parallel: int = 1, start: int = 0,
                 apart: Callable | None = None, full: Simulation | None = None, funds: FundRecord | None = None) -> WalkForward:
    """The first test starts at start + train_bars. Fit on [start, test start - gap).

    `start` is the strategy's first measured bar (engine/sim/measured.py): the windows are
    counted from it, and no training or test run covers an earlier bar.

    Every simulation gets a fresh source from `make_source`, so a test can use the history
    before it for indicators but inherits no positions, orders or strategy state. The
    training runs go side by side first, then the tests (`parallel` at once,
    and with `apart` in processes of their own: see `Pool`).

    The training runs of one point all start alike, so one run of it gives its score on every window, and goes on to
    the last bar for whoever needs the whole period (`WalkForward.whole`). `full` is that run of the declared values where
    it is there already, and `funds` the record that `make_source` keeps of the funds asked for. When a point fails in
    training, each window's run is made by itself, in order: what the walk then says, and what `funds` holds, are those
    of the first that fails.
    """
    n = len(inputs.market)
    if (any(type(x) is not int for x in (train_bars, test_bars, gap, start)) or start < 0
            or not 0 <= gap < train_bars < n - start or test_bars < 1):
        raise ValueError("need 0 <= gap < train_bars < bars from the start and positive test_bars")
    windows = [(test, min(test + test_bars, n), test - gap) for test in range(start + train_bars, n, test_bars)]
    return _walk(inputs, make_source, declared, starting_cash, max_orders_per_week, start, windows, grid, parallel, apart,
                 full=full, funds=funds)


def session_windows(market, start, train_sessions, test_sessions, gap_sessions):
    """Half-open bar ranges (test start, test stop, training stop). Count the measured
    session once, even if the first signal arrived partway through. Every cut is at an open."""
    days = market.clock["session"][start:]
    edges = np.r_[start, start + 1 + np.flatnonzero(np.diff(days)), len(market)]
    n = len(edges) - 1
    if not 0 <= gap_sessions < train_sessions < n or test_sessions < 1:
        raise ValueError(f"need 0 <= gap < train < {n} measured sessions and a positive test length")
    return [(int(edges[i]), int(edges[min(i + test_sessions, n)]), int(edges[i - gap_sessions]))
            for i in range(train_sessions, n, test_sessions)]


def walk_forward_sessions(inputs, make_source, declared, *, windows, start, starting_cash, max_orders_per_week,
                          schedule, placement_bars, grid=None, parallel=1, full=None, apart=None):
    """Use session_windows for the cuts and start each test with fresh cash and strategy state."""
    return _walk(inputs, make_source, declared, starting_cash, max_orders_per_week, start, windows, grid, parallel,
                 apart, schedule, placement_bars, full)


def _walk(inputs, make_source, declared, starting_cash, limit, start, windows, grid, parallel, apart,
          schedule=None, placement_bars=None, full=None, funds=None):
    points = _points(declared, grid)
    options = dict(starting_cash=starting_cash, max_orders_per_week=limit, schedule=schedule, placement_bars=placement_bars)
    stops = [stop for _, _, stop in windows]
    # Reuse the declared run when present in the grid. Match the exact
    # numeric types too, since strategy code can distinguish 1 from 1.0.
    given = [full is not None and repr(point) == repr(declared) for point in points]
    whole = {}

    def once_each(task) -> list:
        """What `task` gives for each point, None for the declared run."""
        with Pool(inputs, make_source, parallel, apart) as pool:
            waiting = [None if have else pool.submit(task, options, point, start, stops) for point, have in zip(points, given)]
            return [f and f.result() for f in waiting]

    if not points:
        scores, fits = [[] for _ in windows], 0
    elif schedule is not None:
        scores = list(zip(*(found or _scores_at(full, start, stops) for found in once_each(_expanding_scores))))
        fits = given.count(False)
    else:
        fits, held = len(points) * len(windows), funds and funds.copy()
        try:
            found = [one or (_scores_at(full, start, stops), full) for one in once_each(_whole)]
            scores = list(zip(*(row for row, _ in found)))
            whole = {repr(point): run for point, (_, run) in zip(points, found)}
        except (RuleBreach, StrategyError):
            if funds is not None:
                funds.back_to(held)
            with Pool(inputs, make_source, parallel, apart) as pool:
                training = [[pool.submit(_sharpe, options, point, start, stop) for point in points] for stop in stops]
                scores = [[f.result() for f in row] for row in training]
    choices = []
    for row in scores:
        chosen = points[0] if points else declared
        best = None
        for point, score in zip(points, row):
            # Ties keep the first point. Prefer any defined ratio to an undefined one.
            if score is not None and (best is None or score > best):
                chosen, best = point, score
        choices.append((chosen, best))
    with Pool(inputs, make_source, parallel, apart) as pool:
        tests = [pool.submit(_run, options, chosen, first, stop) for (first, stop, _), (chosen, _) in zip(windows, choices)]
        results = [future.result() for future in tests]

    blocks = [Block(first, stop, train_stop, chosen.copy(), best, test)
              for (first, stop, train_stop), (chosen, best), test in zip(windows, choices, results)]
    curve = chain_frames([performance_frame(test) for test in results], starting_cash)
    return WalkForward(blocks, curve.equity, summarize(curve), fits + len(blocks), len(points),
                       len(points) * len(blocks), whole)


def _scales(equities: Iterable[pd.Series], starting_cash: float) -> list[float]:
    """What each block's money is multiplied by, so that it starts with what the block before ended with."""
    scales, capital = [], starting_cash
    for equity in equities:
        scales.append(capital / starting_cash)
        capital = equity.iloc[-1] * scales[-1]
    return scales


def chain_frames(frames: list[pd.DataFrame], starting_cash: float) -> pd.DataFrame:
    """The performance frames of blocks that each began with `starting_cash`, as one. A block traded
    whole shares from that sum. Only money is rescaled, and only here: its fills stay as they were."""
    chained = []
    for frame, scale in zip(frames, _scales((f.equity for f in frames), starting_cash)):
        frame = frame.copy()
        frame[[name for name in ("equity", "cash", "traded", "cost") if name in frame]] *= scale
        chained.append(frame)
    return pd.concat(chained)


def one_account(runs: list[Simulation], starting_cash: float) -> Simulation:
    """Daily test accounts on consecutive bars as one account, for the measures that take a whole run
    (engine/gates). Shares and money are rescaled as in `chain_frames`, prices and weights are not."""
    scales = _scales((r.equity for r in runs), starting_cash)
    if any(b.start != a.start + len(a.equity) for a, b in zip(runs, runs[1:])) or any(r.interval != "1d" for r in runs):
        raise ValueError("expected daily runs on consecutive bars")

    def joined(name, scaled=True):
        return pd.concat([getattr(r, name) * scale if scaled else getattr(r, name) for r, scale in zip(runs, scales)])

    return Simulation(
        runs[0].start, joined("shares"), joined("weights", False), joined("cash"), joined("equity"),
        [replace(f, shares=f.shares * scale, cost=f.cost * scale) for r, scale in zip(runs, scales) for f in r.fills],
        [replace(u, shares=u.shares * scale) for r, scale in zip(runs, scales) for u in r.unfilled],
        joined("dividends"), joined("interest"), joined("cash_returns", False))


def neighbours(declared: Params) -> list[dict]:
    """Distinct one-at-a-time changes, also used to budget a five-minute backtest."""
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
    return rows


def nearby_parameters(inputs: Inputs, make_source: SourceFactory, declared: Params, *, starting_cash: float,
                      max_orders_per_week: int | None = None, parallel: int = 1, start: int = 0,
                      schedule=None, placement_bars=None, apart: Callable | None = None, measure: Callable | None = None) -> Nearby:
    """Full-period results from `start`, the strategy's first measured bar. Skip repeats and
    changes that round back to the declared value.
    A value that breaks an account rule gets `breach` (bar, rule, detail) and no statistics.
    `measure(run, inputs)`: what else is kept of each run that breaks none, as `measured`. It must not raise."""
    rows = neighbours(declared)
    options = dict(starting_cash=starting_cash, max_orders_per_week=max_orders_per_week, schedule=schedule,
                   placement_bars=placement_bars)
    with Pool(inputs, make_source, parallel, apart) as pool:
        task = _stats if measure is None else partial(_stats_and, measure)
        futures = [pool.submit(task, options, row["params"], start) for row in rows]
        for row, future in zip(rows, futures):
            try:
                row["stats"] = future.result()
                if measure is not None:
                    row["stats"], row["measured"] = row["stats"]
            except RuleBreach as exc:
                # a nearby value that breaks an account rule is a result about the neighbourhood
                row["stats"] = None
                row["breach"] = {"bar": exc.bar, "rule": exc.rule, "detail": exc.detail}
    return Nearby(rows, len(rows))
