"""Whether the series EODHD sends under a US code belongs to another exchange.

Some codes on EODHD's US list carry the prices and volumes of the stock with the same code on
another exchange. Sharing a code proves nothing: unrelated companies do, and a US company can be
listed abroad. Only the bars count. EODHD's lists of the other exchanges show where a US code exists
as well, and its history there is compared with the US one, day by day:

  - A day agrees when close times volume is the same on both sides. The close itself may differ by a
    factor, since the two sides can be on different split bases.
  - A series is the other exchange's when `SAME_DAYS` days within `SPAN` common ones agree at one
    factor. The two can agree in some years and not in others, so the whole history is searched. A
    company's own shares abroad have another volume, so days agree by chance alone, far fewer.
  - The verdict holds for the run it was found in: up to a long gap in trading or a lasting change of
    price scale that no split explains, where the code may have passed to another series.
  - The copy can go the other way, with the US series under the other exchange's code. That exchange
    then seems to trade on New York's days alone, and the US code is not to blame.

Trading on days when New York was closed is noted as well. It only looks foreign, and proves nothing.
Every year of a history can hold the evidence, because it is about whose series this is and not
about how a stock did.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..sessions import sessions_between

NOT_STOCK_EXCHANGES = {"US", "CC", "FOREX", "MONEY", "GBOND", "EUFUND", "INDX"}
OLD_CODE = re.compile(r"_old\d*$", re.IGNORECASE)

SAME_DAYS = 12               # agreeing days that cannot be chance
SPAN = 250                   # common days they must lie within
VALUE_TOL = 0.001            # on close times volume, besides the rounding of the four numbers
MAX_ROUNDING = 0.01          # a day with coarser numbers (penny prices, a few shares) shows nothing
FACTOR_TOL = 0.02            # how far the factor between the closes may move over the agreeing days
GAP_DAYS = 30                # without trading: the end of a run
LEVEL_BARS = 5               # bars on each side that show a lasting change of price scale
LEVEL_CHANGE = 10.0
CLOSED_SHARE = 0.1           # of New York's closed weekdays: a series trading on more is not from there
MIN_CLOSED = 5               # closed weekdays needed to say so

Bars = tuple[np.ndarray, np.ndarray, np.ndarray]       # days, closes, volumes


@dataclass
class Run:
    """An unbroken stretch of one US code's history, and what comparing it showed."""
    first: np.datetime64
    last: np.datetime64
    foreign: str | None = None                         # the series that it is, as CODE.EXCHANGE
    looks_foreign: bool = False                        # trades on days New York was closed
    compared: bool = True                              # with enough days of every series of that code
    failed: list[str] = field(default_factory=list)    # series that could not be downloaded


def stock_exchanges(found: list[dict]) -> list[str]:
    """The codes of the stock exchanges outside the US in EODHD's list of exchanges."""
    return sorted({e["Code"] for e in found if re.fullmatch(r"[A-Za-z0-9]+", e["Code"])
                   and e["Code"] not in NOT_STOCK_EXCHANGES and e.get("Country") != "USA"})


def namesakes(code: str, listed: dict[str, set[str]]) -> list[str]:
    """The series elsewhere that a US code's could be, given {exchange: its codes}. The code of an
    earlier company (`XYZ_old`) is looked for without the ending as well."""
    names = {code, OLD_CODE.sub("", code)}
    return sorted(f"{name}.{exchange}" for exchange, codes in listed.items() for name in names & codes)


def _new_york_days(days: np.ndarray) -> tuple[int, int, float]:
    """(New York's closed weekdays that were traded, all of them, the share of its sessions traded)
    between the first and the last of `days`."""
    first, last = days[0].astype(date), days[-1].astype(date)
    sessions = np.array(sessions_between(first, last), dtype="datetime64[D]")
    span = np.arange(days[0], days[-1] + np.timedelta64(1, "D"))
    closed = np.setdiff1d(span[np.is_busday(span)], sessions)
    return int(np.isin(closed, days).sum()), len(closed), float(np.isin(sessions, days).mean()) if len(sessions) else 0.0


def _is_copy_of_us(days: np.ndarray) -> bool:
    traded, closed, sessions = _new_york_days(days)
    return closed >= MIN_CLOSED and traded <= CLOSED_SHARE * closed and sessions >= 0.9


def _looks_foreign(days: np.ndarray) -> bool:
    traded, closed, _ = _new_york_days(days)
    return closed >= MIN_CLOSED and traded > CLOSED_SHARE * closed


def split_runs(bars: Bars, splits: list[tuple[str, float]]) -> list[slice]:
    """The unbroken stretches of a history. A change of scale must show both as traded and with
    splits undone, for EODHD can list a split on the wrong day or send its prices adjusted."""
    days, close, _ = bars
    breaks = np.diff(days).astype(int) > GAP_DAYS
    if len(days) >= 2 * LEVEL_BARS:
        undone = np.log(close)
        raw = undone.copy()
        for day, ratio in splits:
            undone[days >= np.datetime64(day)] += math.log(ratio)
        shifts = []
        for level in (raw, undone):
            medians = np.median(sliding_window_view(level, LEVEL_BARS), axis=1)
            shifts.append(np.abs(medians[LEVEL_BARS:] - medians[:-LEVEL_BARS]))
        breaks[LEVEL_BARS - 1: len(days) - LEVEL_BARS] |= np.minimum(*shifts) >= math.log(LEVEL_CHANGE)
    edges = [0, *(np.flatnonzero(breaks) + 1).tolist(), len(days)]
    return [slice(a, b) for a, b in zip(edges, edges[1:])]


def agrees(us: Bars, other: Bars) -> bool | None:
    """Whether two series are one; None when they have too few usable days in common to tell."""
    _, i, j = np.intersect1d(us[0], other[0], assume_unique=True, return_indices=True)
    (c1, v1), (c2, v2) = (us[1][i], us[2][i]), (other[1][j], other[2][j])
    rounding = 0.00005 / c1 + 0.00005 / c2 + 0.5 / v1 + 0.5 / v2      # prices have four decimals
    lots = np.where((v1 % 100 == 0) & (v2 % 100 == 0), 100, 1)        # few lots are often equal by chance
    usable = (rounding <= MAX_ROUNDING) & (0.5 * lots * (1 / v1 + 1 / v2) <= MAX_ROUNDING)
    if usable.sum() < SAME_DAYS:
        return None
    factor = np.log(c1 / c2)[usable]
    value = factor + np.log(v1 / v2)[usable]
    same = np.flatnonzero(np.abs(value) <= VALUE_TOL + rounding[usable])
    if len(same) < SAME_DAYS:
        return False
    near = same[SAME_DAYS - 1:] - same[:-SAME_DAYS + 1] < SPAN
    steady = np.ptp(sliding_window_view(factor[same], SAME_DAYS), axis=1) <= FACTOR_TOL
    return bool((near & steady).any())


def compare(us: Bars, splits: list[tuple[str, float]], others: dict[str, Bars | None],
            failed: list[str]) -> list[Run]:
    """Each run of a US code's history, compared with the series of that code elsewhere: None for one
    that EODHD has no prices of, and `failed` for those it did not send."""
    runs = []
    for part in split_runs(us, splits):
        bars = (us[0][part], us[1][part], us[2][part])
        run = Run(bars[0][0], bars[0][-1], looks_foreign=_looks_foreign(bars[0]), failed=failed)
        for name, other in others.items():
            if other is None:
                continue
            same = agrees(bars, other)
            if same is None:
                run.compared = False
            elif same and not _is_copy_of_us(other[0]):
                run.foreign = name
                break
        runs.append(run)
    return runs


def in_month(runs: list[Run], year: int, month: int) -> list[Run]:
    first = np.datetime64(f"{year}-{month:02d}")
    return [r for r in runs if r.first.astype("datetime64[M]") <= first <= r.last.astype("datetime64[M]")]
