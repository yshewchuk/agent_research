"""A grid's settings taken together, in run_research_backtest's reply (`sweep`), before the single best one.

The best of a grid is picked for being best, so it flatters. What the whole sweep did is steadier: how many settings
beat holding their own average weights, what the middle one did, and what the account would have done with an equal part
of it following each setting.

Every setting is run once over the full period (the declared one was already). The parts start equal and are then left
alone, so no money moves between them. The walk-forward view reads the same runs over the test days: all settings are held
and nothing is chosen, beside the setting chosen on each training window. The latter starts each block from cash and pays
to get in again; the parts do not.

It counts no trial, since the grid's settings are counted already. A setting that breaks an account rule or fails
is left out and counted, and nothing here can make a backtest fail. Daily bars only.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd

from ..gates.edge import average_weights, fair_benchmark
from ..runner import StrategyError
from ..sim.accounting import Inputs, RuleBreach, Simulation
from ..sim.stats import BARS_PER_YEAR, summarize
from ..sim.walkforward import Pool, WalkForward, _points, _run
from .beside_mix import Measures, short

COLUMNS = ("held", "yearly_return", "sharpe", "worst_fall", "yearly_edge")
ALL = "all settings, an equal part of the account each"
NOTE = ("Look at the sweep before its best setting, which was picked on these same days and flatters. yearly_edge is the mean "
        "daily return over the setting's own fixed mix (its average weights), per year; beat_fixed_mix counts settings with "
        "one above 0; settings of one sweep move together, so most of them can be ahead by luck. In equal parts, each part starts equal and keeps to its setting; each was run on the whole starting "
        "cash, so whole shares and fixed commissions weigh a little more on a real part. In walk_forward the equal parts "
        "choose nothing.")


def _kept(inputs: Inputs, run: Simulation, cash: float, every: int) -> dict:
    """What is needed of a setting's run: its account and that of its own fixed mix, day by day."""
    mix = fair_benchmark(inputs, average_weights(run), starting_cash=cash, start=run.start, every=every)
    return {"equity": run.equity, "cash_returns": run.cash_returns, "mix": mix.equity}


def _setting(inputs: Inputs, make_source, options: dict, params: Mapping, start: int, every: int) -> dict:
    return _kept(inputs, _run(inputs, make_source, options, params, start), options["starting_cash"], every)


def _together(kept: list[dict], first: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    """(the account with an equal part for each, that of their mixes, the cash returns), from day `first` on."""
    def parts(name):
        return sum(k[name].iloc[first:] / k[name].iloc[first] for k in kept) / len(kept)

    return parts("equity"), parts("mix"), kept[0]["cash_returns"].iloc[first:]


def _figures(equity: pd.Series, mix: pd.Series, cash_returns: pd.Series) -> dict:
    nothing = np.zeros(len(equity))
    found = summarize(pd.DataFrame({"equity": equity, "cash": nothing, "cash_return": cash_returns, "traded": nothing,
                                    "orders": nothing.astype(int)}))
    over = np.diff(equity) / equity.to_numpy()[:-1] - np.diff(mix) / mix.to_numpy()[:-1]
    return {"yearly_return": found["annualised_return"], "sharpe": found["sharpe"], "worst_fall": found["max_drawdown"],
            "yearly_edge": float(over.mean() * BARS_PER_YEAR)}


def _row(held: str, figures: Mapping) -> list:
    return [held, *(short(figures[name], name) for name in COLUMNS[1:])]


def whole_sweep(*args, **options) -> tuple[dict, int]:
    try:
        return _whole_sweep(*args, **options)
    except Exception as exc:  # noqa: BLE001 - the view must never make a backtest fail
        return {"unavailable": f"the sweep could not be worked out ({type(exc).__name__})"}, 0


def _whole_sweep(inputs: Inputs, make_source, declared: Mapping, grid: Mapping, full: Simulation, walk: WalkForward,
                 beside: Mapping, measures: Measures | None, *, options: Mapping, parallel: int,
                 apart: Callable | None) -> tuple[dict, int]:
    """(the view, simulations of the strategy it took). `full` is the declared setting's run, `beside` the
    `beside_fixed_mix` view of the walk-forward test."""
    if measures is None:
        return {"unavailable": "it is measured as the outlook is, and the outlook is unavailable"}, 0
    every, cash = measures.settings["edge"]["fixed_mix_every_bars"], options["starting_cash"]
    points, ran, kept, failed = _points(declared, grid), 0, [], 0
    with Pool(inputs, make_source, parallel, apart) as pool:
        waiting = []
        for point in points:
            again = repr(point) != repr(dict(declared))
            ran += again
            waiting.append(pool.submit(_setting, dict(options), point, full.start, every) if again else None)
        for point, one in zip(points, waiting):
            try:
                kept.append((point, _kept(inputs, full, cash, every) if one is None else one.result()))
            except (RuleBreach, StrategyError):
                failed += 1
    if not kept:
        return {"unavailable": "no setting of the grid runs through the full period"}, ran
    each = [(point, _figures(k["equity"], k["mix"], k["cash_returns"])) for point, k in kept]
    order = sorted(each, key=lambda one: one[1]["yearly_edge"])                  # ties stay in the grid's order
    middle, best = order[(len(order) - 1) // 2], max(each, key=lambda one: one[1]["yearly_edge"])
    ahead, accounts = sum(f["yearly_edge"] > 0 for _, f in each), [k for _, k in kept]
    before_test = walk.blocks[0].start - full.start - 1                          # the close the first test day starts from
    chosen = walk.stats
    return {
        "note": NOTE, "settings": len(points), "left_out": failed,
        "beat_fixed_mix": ahead, "share_beating_fixed_mix": short(ahead / len(each)),
        "columns": list(COLUMNS),
        "full_period": [_row(ALL, _figures(*_together(accounts, 0))),
                        _row("the middle setting by yearly_edge", middle[1]),
                        _row("the best setting, picked on these same days", best[1])],
        "walk_forward": [_row(ALL, _figures(*_together(accounts, before_test))),
                         _row("the setting chosen on each training window", {
                             "yearly_return": chosen["annualised_return"], "sharpe": chosen["sharpe"],
                             "worst_fall": chosen["max_drawdown"],
                             "yearly_edge": beside["rows"][-1][-1] if beside.get("rows") else None})],
        "middle_params": middle[0], "best_params": best[0],
    }, ran
