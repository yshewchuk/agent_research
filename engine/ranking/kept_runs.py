"""What `research strategies rank` needs of a strategy's run on development data, kept in the instance's cache: what it held at
each close, and its worst day.

The list runs every strategy without a fault again, one decision a day in the sandbox, and between two lists only the
few new strategies differ. A kept run is used only where a new one is bound to give the same. Its name is a checksum of
everything that the run is given and worked out with (`_name`), so when any of it changes nothing is found under it.
The data are those of the working copy that was made for this list through the strategy's own cap, so nothing of a later
day is read for a name or kept. Each file begins with a checksum of its name and its content, as in tools/kept_values.py.

The record is checked before a kept run is looked for, so one that no longer holds is refused as without a cache. A run
that fails is not kept, nor is one of a strategy whose code, or a signal's, reads the clock or draws random numbers.
Evaluations, paper accounts and an agent's tools never use what is here. `research purge-data` removes it.
"""
from __future__ import annotations

import contextlib
import inspect
import io
import os
import threading
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .. import groups
from ..evaluation import checked_spec, signal_codes
from ..gates import edge
from ..own_work import copied_unseen
from ..outcomes import group_of
from ..runner import _contents
from ..similar import held, replay
from ..tools import strategies
from ..tools.kept_values import SEAL, KeptValues, _held, _repeats, _same_sandbox, _seal, _write_sealed
from ..tools.signals import values_of
from ..tools.universe import store_names
from ..util import canonical_json, sha256_hex

FOLDER = "strategy_holdings"
LIMIT = 100 * 1024 * 1024        # bytes in all: a run on 20 years of days takes 40,000 for each fund it held
SHARE = 0.1                      # and no more than this share of `cache_limit_mb`, where that is less


_SIGNALS = threading.Lock()      # strategies may run side by side, and each signal is a job of its own


def _run(ctx, sid: str) -> tuple[pd.DataFrame, float]:
    with _SIGNALS:               # so one strategy's signals at a time, which leaves those worked out for the others that read them
        values_of(ctx, ctx.ledger.read_strategy(sid)["signals"])
    run = replay(ctx, sid)
    return held(ctx, run), float(edge.daily_returns(run).min(initial=0.0))


# The engine's code between what the name holds and what is kept, by content: a strategy that is run after a change of it
# is run anew. Whole files where most of the file is used, and else the functions. The sandbox's side is in the name of the
# signals' values, which the name takes over. Read once, like the rest of the code
FILES = tuple(sorted((Path(__file__).parent.parent / "sim").glob("*.py")))
FUNCTIONS = (_run, replay, held, edge.daily_returns, edge.session_returns, groups.by_fund, groups.columns, groups.first_day, groups.table,
             copied_unseen, strategies.account, strategies.build_account, strategies.cash_returns, strategies.measured_bar)
ENGINE = [_contents(*FILES), [sha256_hex(inspect.getsource(f).encode()) for f in FUNCTIONS], np.__version__, pd.__version__]


def holdings_and_worst_day(ctx, sid: str) -> tuple[pd.DataFrame, float]:
    """The closing weights of the funds that a recorded strategy held, one row a day, and its worst day, on this run's data:
    kept, or worked out now."""
    spec, code = checked_spec(ctx.ledger, sid)
    signals = signal_codes(ctx.ledger, spec)
    values = KeptValues(ctx)
    name = _name(ctx, values, spec, code, signals)
    if name is None:
        return _run(ctx, sid)
    file = ctx.inst.cache_dir / FOLDER / name
    found = _read(file)
    if found is None:
        found = _run(ctx, sid)
        if _same_sandbox(ctx, values._sandbox):
            with contextlib.suppress(OSError):           # nothing is lost but the next list's time
                _write(file, *found, limit=int(min(LIMIT, ctx.inst.cache_limit_bytes * SHARE)))
    return found


def _name(ctx, values: KeptValues, spec: dict, code: str, codes: dict[str, str]) -> str | None:
    """The file of this strategy's run, or None when it may not be kept. `spec` has been checked: its checksum is that of
    the code, with the parameters, the signals and the stand-ins that the code declares."""
    if values._folder is None or not _repeats(code):
        return None
    signals = []
    for sid in spec["signals"]:
        card = ctx.ledger.read_signal(sid)
        own = values._own(card, group_of(card.get("outcome")), codes[sid])
        if own is None:
            return None
        signals.append([sid, own])
    funds = strategies.fund_record(ctx, spec["signals"])
    return sha256_hex(canonical_json({
        # the store, the cap, the data by content, the sandbox with its code and limits, and the machine
        "data": values._folder.name,
        # the costs, the funds, the cash rate and the owner's rules, as the strategy's own run had them
        "account": ctx.simulator, "names": store_names(ctx), "funds": None if funds is None else sorted(funds.allowed),
        "strategy": spec["checksum"], "signals": signals, "engine": ENGINE}))


def _read(file: Path) -> tuple[pd.DataFrame, float] | None:
    try:
        raw = file.read_bytes()
        if raw[:SEAL] != _seal(file, raw[SEAL:]):
            return None
        with np.load(io.BytesIO(raw[SEAL:]), allow_pickle=False) as kept:
            days = pd.Index(kept["days"], name=str(kept["label"]))
            found = pd.DataFrame(kept["weights"], index=days, columns=pd.Index(kept["funds"].tolist(), dtype="str")), float(kept["worst"])
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None
    with contextlib.suppress(OSError):
        os.utime(file)                    # last used now: see `_write`
    return found


def _write(file: Path, weights: pd.DataFrame, worst: float, limit: int) -> None:
    """Whole, or not at all. The files unused for longest make room."""
    out = io.BytesIO()
    np.savez(out, weights=weights.to_numpy(np.float64), days=weights.index.to_numpy(), label=str(weights.index.name),
             funds=np.array(weights.columns, dtype=str), worst=worst)
    content = _seal(file, out.getvalue()) + out.getvalue()
    if len(content) > limit:
        return
    folder = file.parent
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with _held(folder):                   # one at a time, so that all of them together never pass the limit
        with os.scandir(folder) as there:
            files = sorted(((s := f.stat(follow_symlinks=False)).st_mtime_ns, f.name, s.st_size) for f in there)
        room = limit - len(content) - sum(size for *_, size in files)
        for _, name, size in files:
            if room >= 0:
                break
            (folder / name).unlink()
            room += size
        _write_sealed(file, content)
