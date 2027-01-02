"""A grid's settings taken together, in run_research_backtest's reply (`sweep`), before the single best one.

The best of a grid is picked for being best, so it flatters. The reply first says what the whole sweep did: how many
settings beat holding their own average weights, what the account would have done with an equal part of it following each
setting, and the middle one. Then one short row for every setting, in the order of the parameters' values and not of the
results, and the best one last. For a claim other than a higher return each row also has the claim's own figures.

Every setting is run once over the full period, by the walk-forward test, whose training windows lie in it, and measured as the
outlook measures the declared one. The parts start equal and are then left alone, so no money moves between them. The walk-forward view reads
the same runs over the test days: all settings are held and nothing is chosen, beside the setting chosen on each training
window. The latter starts each block from cash and pays to get in again; the parts do not.

It counts no trial, since the grid's settings are counted already. A setting that breaks an account rule or fails
is counted and has an empty row. The settings together are then those that ran, and the reply says so. Nothing here can
make a backtest fail. Daily bars only.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future

import numpy as np
import pandas as pd

from ..gates.claims import RETURN
from ..gates.edge import t_statistic
from ..gates.outlook import development_edge
from ..runner import StrategyError
from ..sim.accounting import Inputs, RuleBreach, Simulation
from ..sim.stats import summarize
from ..sim.walkforward import Pool, WalkForward, _points, _run
from .beside_mix import Measures, claim_figures, short

MOST_ROWS = 20                   # today's largest grid; of a larger one every second (third, ...) setting has a row
COLUMNS = ("held", "yearly_return", "sharpe", "worst_fall", "yearly_edge", "edge_t")
FIGURES = ("yearly_edge", "edge_t", "worst_fall")        # of each setting, after its parameters
ALL = "all settings, an equal part of the account each"
THOSE_THAT_RAN = "settings that ran ({ran} of {settings}; {failed} failed), an equal part of the account each"
NOTE = ("Look at the whole sweep before its best setting, which was picked on these same days and flatters. yearly_edge is the "
        "mean daily return over the setting's own fixed mix (its average weights), per year, and edge_t its t-statistic, both "
        "as in the outlook. beat_fixed_mix counts settings with a yearly_edge above 0; settings of one sweep move together, so "
        "most can be ahead by luck. In equal parts, each part starts equal and keeps to its setting; each was run on the whole "
        "starting cash, so whole shares and fixed commissions weigh a little more on a real part. In walk_forward the equal "
        "parts choose nothing. each_setting is in the order of the parameters' values; a setting that failed has empty figures. "
        "middle_setting and best_setting have the same columns.")
# of the note, what a summary of the reply says too (summaries.py)
CAUTIONS = ("Look at the whole sweep before its best setting, which was picked on these same days and flatters.",
            "settings of one sweep move together, so most can be ahead by luck.")
NOTE_CLAIM = " The columns after worst_fall are the claim's own figures, as in the outlook."
LEFT_OUT = (" Settings that failed ({failed} of {settings}) are left out of share_beating_fixed_mix, of the equal parts and of the "
            "choice of the middle setting, so these can flatter the sweep.")


def _kept(inputs: Inputs, run: Simulation, cash: float, settings: Mapping, strategy=None) -> dict:
    """What is needed of a setting's run: its account and that of its own fixed mix, day by day, its t, and for a claim other than
    a higher return the claim's figures. `strategy`: of engine/gates/part_of_stress.py."""
    dev = development_edge(run, inputs, starting_cash=cash, settings=settings)
    return {"equity": run.equity, "cash_returns": run.cash_returns, "mix": dev.mix.equity, "block": dev.block,
            "bars_per_year": settings["bars_per_year"],
            "claim": claim_figures(strategy, run, inputs) if strategy and strategy.subject.claim != RETURN else None}


def _setting(inputs: Inputs, make_source, options: dict, params: Mapping, start: int, settings: Mapping, strategy=None,
             run: Simulation | Exception | None = None) -> dict:
    """A task (engine/sim/walkforward.py). `run`: the walk-forward test's run of this setting, or what it failed with."""
    if isinstance(run, Exception):
        raise run
    return _kept(inputs, run or _run(inputs, make_source, options, params, start), options["starting_cash"], settings, strategy)


def _together(kept: list[dict], first: int) -> dict:
    """The account with an equal part for each, beside that of their mixes, from day `first` on. Its t uses the
    longest of their blocks."""
    def parts(name):
        return sum(k[name].iloc[first:] / k[name].iloc[first] for k in kept) / len(kept)

    return {"equity": parts("equity"), "mix": parts("mix"), "cash_returns": kept[0]["cash_returns"].iloc[first:],
            "block": max(k["block"] for k in kept), "bars_per_year": kept[0]["bars_per_year"]}


def _figures(account: Mapping) -> dict:
    equity, mix = account["equity"], account["mix"]
    nothing = np.zeros(len(equity))
    found = summarize(pd.DataFrame({"equity": equity, "cash": nothing, "cash_return": account["cash_returns"],
                                    "traded": nothing, "orders": nothing.astype(int)}))
    over = np.diff(equity) / equity.to_numpy()[:-1] - np.diff(mix) / mix.to_numpy()[:-1]
    return {"yearly_return": found["annualised_return"], "sharpe": found["sharpe"], "worst_fall": found["max_drawdown"],
            "yearly_edge": float(over.mean() * account["bars_per_year"]), "edge_t": t_statistic(over, account["block"])}


def _row(held: str, figures: Mapping) -> list:
    return [held, *(short(figures[name], name) for name in COLUMNS[1:])]


def _line(names: list[str], point: Mapping, figures: Mapping | None, of_claim: Sequence[str] = ()) -> list:
    return [*(point[name] for name in names), *(None if figures is None else short(figures[name], name) for name in FIGURES),
            *(None if figures is None else (figures["claim"] or {}).get(name) for name in of_claim)]


def _each(names: list[str], found: list[tuple[dict, dict | None]], of_claim: Sequence[str] = ()) -> dict:
    """One row a setting, by the parameters' values: the first parameter of the grid moves slowest."""
    found = sorted(found, key=lambda one: tuple(one[0][name] for name in names))
    step = -(-len(found) // MOST_ROWS)
    rows = [_line(names, *one, of_claim) for one in found[::step]]
    return {"columns": [*names, *FIGURES, *of_claim], "rows": rows, "settings_without_a_row": len(found) - len(rows)}


def whole_sweep(*args, **options) -> tuple[dict, int]:
    """(the view, the settings' runs it rests on, without the declared one's)."""
    runs: list[Future] = []
    try:
        view = _whole_sweep(runs, *args, **options)
    except Exception as exc:  # noqa: BLE001 - the view must never make a backtest fail
        view = {"unavailable": f"the sweep could not be worked out ({type(exc).__name__})"}
    return view, sum(not run.cancelled() for run in runs)         # after a failure the pool cancels those not started yet


def _whole_sweep(runs: list[Future], inputs: Inputs, make_source, declared: Mapping, grid: Mapping, full: Simulation,
                 walk: WalkForward, beside: Mapping, measures: Measures | None, *, options: Mapping, parallel: int,
                 apart: Callable | None, strategy=None) -> dict:
    """The view. `runs` takes in each run that is asked of the pool, `full` is the declared setting's run, `beside` the
    `beside_fixed_mix` view of the walk-forward test."""
    if measures is None:
        return {"unavailable": "it is measured as the outlook is, and the outlook is unavailable"}
    points, names, found, accounts = _points(declared, grid), list(grid), [], []
    with Pool(inputs, make_source, parallel, apart) as pool:
        waiting = []
        for point in points:
            if repr(point) == repr(dict(declared)):
                waiting.append(None)
                continue
            runs.append(pool.submit(_setting, dict(options), point, full.start, measures.settings, strategy, walk.whole.get(repr(point))))
            waiting.append(runs[-1])
        for point, one in zip(points, waiting):
            try:
                kept = _kept(inputs, full, options["starting_cash"], measures.settings, strategy) if one is None else one.result()
            except (RuleBreach, StrategyError):
                found.append((point, None))
                continue
            accounts.append(kept)
            found.append((point, {**_figures(kept), "claim": kept["claim"]}))
    if not accounts:
        return {"unavailable": "no setting of the grid runs through the full period"}
    order = sorted((one for one in found if one[1] is not None), key=lambda one: one[1]["yearly_edge"])
    middle, best = order[(len(order) - 1) // 2], order[-1]
    ahead = sum(f["yearly_edge"] > 0 for _, f in order)
    before_test = walk.blocks[0].start - full.start - 1                          # the close the first test day starts from
    chosen, failed = walk.stats, len(points) - len(order)
    counts = {"settings": len(points), "ran": len(order), "failed": failed}
    of_claim = list(dict.fromkeys(name for _, f in order for name in f["claim"] or () if name not in FIGURES))
    note = NOTE + (NOTE_CLAIM if of_claim else "") + (LEFT_OUT.format(**counts) if failed else "")
    together = THOSE_THAT_RAN.format(**counts) if failed else ALL
    return {
        "note": note, "settings": len(points), "failed": failed,
        "beat_fixed_mix": ahead, "share_beating_fixed_mix": short(ahead / len(order)),
        "columns": list(COLUMNS),
        "full_period": [_row(together, _figures(_together(accounts, 0))),
                        _row("the middle setting by yearly_edge", middle[1])],
        "walk_forward": [_row(together, _figures(_together(accounts, before_test))),
                         _row("the setting chosen on each training window", {
                             "yearly_return": chosen["annualised_return"], "sharpe": chosen["sharpe"],
                             "worst_fall": chosen["max_drawdown"],
                             "yearly_edge": beside["rows"][-1][-1] if beside.get("rows") else None,
                             # the claims other than a higher return have a t of their own there, not the edge's
                             "edge_t": beside.get("claim_figures", {}).get("t")})],
        "each_setting": _each(names, found, of_claim),
        "middle_setting": _line(names, *middle, of_claim), "best_setting": _line(names, *best, of_claim),
    }
