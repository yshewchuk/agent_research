"""How closely a new strategy's daily results follow those of the recorded strategies: `overlap` in
run_research_backtest's reply, on daily bars.

Two strategies that hold different funds can still earn and lose on the same days, so what they hold does not say
whether they are near copies. This compares results: the daily returns, and the daily edge, which is each strategy's
return less that of the fixed mix at its own average weights (engine/gates/edge.py). The second is the telling one,
because two strategies that are both mostly invested share the market's own days. Beside them stands how much of what
they hold is the same (`holdings_overlap` in engine/similar.py), and what is left of the new strategy's yearly edge once
the edges of the closest are taken out (`_left`).

Each recorded strategy is run once, as it was recorded, on this run's own capped data and account from its own first
measured day (`replay` in engine/similar.py). Nothing else is read of it: not its recorded results, and nothing of an
evaluation, a holdout or a paper account. The runs count no trial and write nothing to the ledger. Their daily returns,
edges and holdings are kept in the instance's cache, in a folder named by everything they rest on: the data the run was given,
its cap, the account's settings, the way the edge is measured and the engine's version. That a strategy cannot be run
on this data is kept for a day, so that it is not tried again at every backtest.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import time
import uuid
import zipfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .. import __version__
from ..gates.edge import daily_returns, t_statistic
from ..gates.outlook import development_edge
from ..runner import RunnerError
from ..runs import RunContext
from ..sim.accounting import Inputs, Simulation
from ..storage import Unreachable
from .beside_mix import Measures
from .common import NOT_LOADED_PART, no_later

FOLDER = "strategy_days"
KEPT = 4                     # folders of earlier data or settings left in the cache, the newest
CLOSEST = 5                  # rows in the reply
LEAST_DAYS = 250             # daily returns two strategies need in common: about a year
FILL_SECONDS = 60.0          # no recorded strategy is started for the first time later than this in one backtest
RETRY_SECONDS = 86_400       # how long a strategy that could not be run is left alone: it may have met a busy machine
FLAT = 1e-9                  # a daily spread below this is an account, or an edge, that does not move
MOST_DAYS = 0.5              # the share of the new strategy's days a listed one must cover for its edge to be taken out
COLUMNS = ["strategy_id", "title", "signals", "edge_correlation", "return_correlation", "holdings_overlap", "shared_days"]
NOTE = ("How alike this strategy's daily results are to those of the recorded strategies, on the days of this run's data "
        "both were measured on. edge_correlation is that of the daily edge, each strategy's return less that of the fixed "
        "mix at its own average weights; return_correlation is that of the daily returns, which any two strategies that "
        "are mostly invested share. The closest by edge are listed, of the number under compared. Near 1 the two "
        "are nearly one strategy in their results, whatever they hold. holdings_overlap is the weight the two hold in "
        "common over the larger weight, 1 for the same holdings every day. left is this strategy's yearly edge on "
        "shared_days days, before and after the daily edges of those in taken_out are taken out by least squares. Every "
        "strategy was run again here for this, and it counts no trial.")


@dataclass(frozen=True)
class Days:
    """One strategy's daily results, up to the last day of the run's data. All empty when it could not be run here."""
    returns: np.ndarray
    edge: np.ndarray
    held: pd.DataFrame           # the closing weights: a row a day, a column for each fund it ever held


NOTHING = Days(np.empty(0), np.empty(0), pd.DataFrame())


def overlap(ctx: RunContext, run: Simulation, inputs: Inputs, local: Mapping, measures: Measures | None) -> tuple[dict, int]:
    """(the section for a backtest whose full period is `run`, how many recorded strategies had to be run for it).
    Never raises: the backtest stands whatever happens here."""
    if measures is None:
        return {"unavailable": "the edge is measured as the outlook does, and the outlook is unavailable"}, 0
    ran: list[str] = []                                                # also holds what was run before something failed
    try:
        section = _overlap(ctx, run, inputs, local, measures, ran)
    except Exception as exc:  # noqa: BLE001 - the comparison must never make a backtest fail
        section = {"unavailable": NOT_LOADED_PART if isinstance(exc, Unreachable) else
                   f"the comparison could not be worked out ({type(exc).__name__})"}
    return section, len(ran)


def _overlap(ctx, run, inputs, local, measures, ran: list[str]) -> dict:
    from ..similar import held
    edge = measures.dev.edge
    mine = Days(daily_returns(run), edge.returns, held(ctx, run))
    specs = [s for s in ctx.ledger.strategies()
             if s.get("store") == ctx.store and no_later(s.get("seen_through"), ctx.cap)]
    days = _days_of(ctx, specs, inputs, local, measures.settings, ran)
    rows, short = [], 0
    for spec in specs:
        theirs = days.get(spec["strategy_id"])
        if theirs is None or not len(theirs.returns):
            continue
        shared = min(len(mine.returns), len(theirs.returns))            # both end on the run's last day
        if shared < LEAST_DAYS:
            short += 1
            continue
        edges, returns = (_correlation(a[-shared:], b[-shared:]) for a, b in ((mine.edge, theirs.edge), (mine.returns, theirs.returns)))
        rows.append((spec, edges, returns, shared, theirs))
    rows.sort(key=lambda row: tuple(-2.0 if value is None else value for value in row[1:3]), reverse=True)
    closest = [[spec["strategy_id"], spec.get("title"), spec.get("signals"),
                *(value if value is None else round(value, 2) + 0.0 for value in (edges, returns, _held_alike(mine, theirs, shared))),
                shared] for spec, edges, returns, shared, theirs in rows[:CLOSEST]]
    beside = {spec["strategy_id"]: theirs.edge for spec, edges, _, shared, theirs in rows[:CLOSEST]
              if edges is not None and shared >= MOST_DAYS * len(mine.edge)}
    left_out = {"could not be run on this data": sum(d is not None and not len(d.returns) for d in days.values()),
                f"share fewer than {LEAST_DAYS} days": short,
                "not run yet, and added by a later backtest": sum(d is None for d in days.values())}
    left_out = {why: n for why, n in left_out.items() if n}
    return {"compared": len(rows), "columns": COLUMNS, "rows": closest,
            **({"left": _left(mine.edge, beside, edge.block, edge.bars_per_year)} if beside else {}),
            **({"left_out": left_out} if left_out else {}), "note": NOTE}


def _correlation(a: np.ndarray, b: np.ndarray) -> float | None:
    if min(a.std(), b.std()) < FLAT:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _held_alike(mine: Days, theirs: Days, shared: int) -> float | None:
    """How much of what the two hold is the same over their shared days: 0 when they never hold the same fund on the
    same day, None when neither holds anything."""
    from ..similar import holdings_overlap
    return holdings_overlap(*(d.held.iloc[-shared:].reset_index(drop=True) for d in (mine, theirs)))


def _left(edge: np.ndarray, beside: Mapping[str, np.ndarray], block: int, bars_per_year: int) -> dict:
    """The yearly edge and its t before and after the daily edges of these strategies are taken out by least squares,
    on the days that all of them were measured. The t is the evaluation's, with the block of the strategy's own holding
    period; None when nothing is left that moves."""
    shared = min(len(edge), *map(len, beside.values()))
    mine, theirs = edge[-shared:], np.column_stack([e[-shared:] for e in beside.values()])
    follows = np.linalg.lstsq(theirs - theirs.mean(axis=0), mine - mine.mean(), rcond=None)[0]
    figures = [(float(x.mean()) * bars_per_year, t_statistic(x, block)) for x in (mine, mine - theirs @ follows)]
    (before, t), (left, left_t) = ((round(a, 4) + 0.0, b if b is None else round(b, 2) + 0.0) for a, b in figures)
    return {"taken_out": list(beside), "shared_days": shared, "annual_edge": before, "t": t, "annual_edge_left": left, "t_left": left_t}


# ---------- the recorded strategies' days ----------

def _days_of(ctx, specs, inputs, local, settings, ran: list[str]) -> dict[str, Days | None]:
    """Each strategy's days: empty for one that cannot be run here, and None for one left for a later backtest. `ran`
    gets the ids of those run now."""
    folder = _folder(ctx, settings)
    found = {s["strategy_id"]: _read(folder / f"{s['checksum']}.npz") for s in specs}
    until = time.monotonic() + FILL_SECONDS
    for spec in reversed(specs):                                       # the newest first
        sid, file = spec["strategy_id"], folder / f"{spec['checksum']}.npz"
        if found[sid] is not None:
            continue
        with _alone(folder, until) as ours:                            # another session may be running the same ones
            if not ours:
                break
            found[sid] = _read(file)
            if found[sid] is None:
                found[sid] = _run(ctx, sid, inputs, local, settings)
                ran.append(sid)
                _write(file, found[sid])
    return found


def _run(ctx, sid: str, inputs, local, settings) -> Days:
    from ..similar import held, replay       # here: engine.similar imports the tools
    try:
        run = replay(ctx, sid)
        edge = development_edge(run, inputs, starting_cash=local["starting_cash"], settings=settings).edge
        return Days(daily_returns(run), edge.returns, held(ctx, run))
    except (RunnerError, Unreachable):  # the sandbox did not start or the data did not come, which says nothing about the strategy
        raise
    except Exception:  # noqa: BLE001 - one odd record must not cost the comparison with the others
        return NOTHING


def _folder(ctx: RunContext, settings: Mapping) -> Path:
    """The folder of this run's data, cap, account and engine, made when it is not there."""
    data, digest = ctx.whole_data, hashlib.sha256()
    for table in (data.bars, data.splits, data.dividends, data.series):
        for name in sorted(table):
            digest.update(name.encode() + np.ascontiguousarray(table[name]).tobytes())
    measured = ctx.record["measured_with"]
    rests_on = {
        "data": digest.hexdigest(), "symbols": data.symbols, "series": data.series_names,
        "store": ctx.store, "cap": ctx.cap, "account": ctx.simulator, "edge": settings["edge"],
        "funds_from_signals": ctx.settings["strategy_funds_from_signals"],
        "engine": [__version__, measured.get("engine_commit"), measured.get("engine_modified")], "versions": measured.get("versions"),
        # a signal may read a group of stocks, which is worked out from the store and not from the run's data
        "stocks": measured.get("store_index_sha256") if any(c.get("stock_groups") for c in ctx.ledger.signals()) else None}
    name = hashlib.sha256(json.dumps(rests_on, sort_keys=True, default=str).encode()).hexdigest()[:32]
    folder = ctx.inst.cache_dir / FOLDER / name
    if not folder.is_dir():
        folder.mkdir(parents=True, exist_ok=True)
        others = sorted((f for f in folder.parent.iterdir() if f != folder), key=lambda f: f.stat().st_mtime, reverse=True)
        for old in others[KEPT:]:
            shutil.rmtree(old, ignore_errors=True)
    return folder


def _read(file: Path) -> Days | None:
    try:
        with np.load(file, allow_pickle=False) as kept:
            days = Days(kept["returns"], kept["edge"], pd.DataFrame(kept["held"], columns=kept["funds"].tolist()))
        return days if len(days.returns) or time.time() - file.stat().st_mtime < RETRY_SECONDS else None
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None


def _write(file: Path, days: Days) -> None:
    part = file.with_name(f"{uuid.uuid4().hex}.part")
    with open(part, "wb") as fh:
        np.savez(fh, returns=days.returns, edge=days.edge, held=days.held.to_numpy(np.float64),
                 funds=np.array(list(days.held.columns), dtype=str))
    os.replace(part, file)


@contextlib.contextmanager
def _alone(folder: Path, until: float) -> Iterator[bool]:
    """Hold the folder's lock, so that sessions that start together do not all run the same strategies. False when
    `until` came first."""
    with open(folder / "lock", "a") as lock:
        while time.monotonic() < until:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(0.1)
                continue
            yield True
            return
        yield False
