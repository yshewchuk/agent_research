"""Whether the series EODHD sends under a US code belongs to another exchange.

Some codes on EODHD's US list carry the prices and volumes of the stock with the same code on
another exchange. Sharing a code proves nothing: unrelated companies do, and a US company can be
listed abroad. Only the bars count. EODHD's lists of the other exchanges show where a US code exists
as well, with its ending (`XYZ-CL`) or without, and its history there is compared with the US one, day
by day. Either of two things shows that a series is the other exchange's:

  - Close times volume is the same on `SAME_DAYS` days within `SPAN` common ones, at one factor between
    the closes, since the two sides can be on different split bases. The two can agree in some years
    and not in others, so the whole history is searched. A company's own shares abroad have another
    volume, so days agree by chance alone, far fewer.
  - The closes keep one ratio, whatever the volumes, through `STEADY_DAYS` days on which the price
    moved. A company's own shares or receipts have a ratio that moves with the currency, and under a
    peg with the hours between the two closes: made-up ones kept it for 4 such days in ten years at
    most. Only shares in one currency at the same hours can keep it for longer, and those are safe
    because a series that keeps New York's calendar is not taken for foreign by this rule.

Two things limit both:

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
STEADY_DAYS = 20             # days in a row, not counting those without a move, with one ratio of the closes
RATIO_TOL = 0.0001           # on that ratio from day to day, besides the rounding of the four closes
MOVE = 10                    # times what rounding and tolerance allow: a move of the price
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
    compared: bool = False                             # with a series of that code, and enough days of each
    failed: list[str] = field(default_factory=list)    # series that could not be downloaded


def stock_exchanges(found: list[dict]) -> list[str]:
    """The codes of the stock exchanges outside the US in EODHD's list of exchanges."""
    return sorted({e["Code"] for e in found if re.fullmatch(r"[A-Za-z0-9]+", e["Code"])
                   and e["Code"] not in NOT_STOCK_EXCHANGES and e.get("Country") != "USA"})


def namesakes(code: str, listed: dict[str, set[str]]) -> list[str]:
    """The series elsewhere that a US code's could be, given {exchange: its codes}. A code with an
    ending (`XYZ_old` of an earlier company, `XYZ-CL`) is looked for without it as well."""
    plain = OLD_CODE.sub("", code)
    names = {code, plain, plain.split("-")[0]}
    return sorted(f"{name}.{exchange}" for exchange, codes in listed.items() for name in names & codes)


def _new_york_days(days: np.ndarray) -> tuple[int, int, float]:
    """(New York's closed weekdays that were traded, all of them, the share of its sessions traded)
    between the first and the last of `days`."""
    first, last = days[0].astype(date), days[-1].astype(date)
    sessions = np.array(sessions_between(first, last), dtype="datetime64[D]")
    span = np.arange(days[0], days[-1] + np.timedelta64(1, "D"))
    closed = np.setdiff1d(span[np.is_busday(span)], sessions)
    return int(np.isin(closed, days).sum()), len(closed), float(np.isin(sessions, days).mean()) if len(sessions) else 0.0


def _keeps_new_york_days(days: np.ndarray) -> bool:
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


def _same_trades(factor: np.ndarray, volumes: np.ndarray, rounding: np.ndarray, usable: np.ndarray) -> bool:
    """Whether close times volume is the same on `SAME_DAYS` days within `SPAN`, at one factor."""
    same = np.flatnonzero(usable & (np.abs(factor + volumes) <= VALUE_TOL + rounding))
    more = SAME_DAYS - 1
    for i, first in enumerate(same[:-more]):
        near = np.sort(factor[same[i:np.searchsorted(same, first + SPAN)]])
        if (near[more:] - near[:-more] <= FACTOR_TOL).any():
            return True
    return False


def _steady_ratio(close: np.ndarray, factor: np.ndarray, rounding: np.ndarray) -> bool:
    """Whether the ratio of the closes stands still through `STEADY_DAYS` days on which the price moves."""
    allowed = RATIO_TOL + rounding[1:] + rounding[:-1]
    still = np.abs(np.diff(factor)) <= allowed
    moved = np.abs(np.diff(np.log(close))) >= MOVE * allowed
    stretch = np.cumsum(~still)
    return bool((np.bincount(stretch, weights=still & moved) >= STEADY_DAYS).any())


def agrees(us: Bars, other: Bars) -> bool | None:
    """Whether two series are one; None when they have too few usable days in common to tell."""
    _, i, j = np.intersect1d(us[0], other[0], assume_unique=True, return_indices=True)
    (c1, v1), (c2, v2) = (us[1][i], us[2][i]), (other[1][j], other[2][j])
    factor = np.log(c1 / c2)
    closes = 0.00005 / c1 + 0.00005 / c2                              # prices have four decimals
    rounding = closes + 0.5 / v1 + 0.5 / v2
    lots = np.where((v1 % 100 == 0) & (v2 % 100 == 0), 100, 1)        # few lots are often equal by chance
    usable = (rounding <= MAX_ROUNDING) & (0.5 * lots * (1 / v1 + 1 / v2) <= MAX_ROUNDING)
    if (_same_trades(factor, np.log(v1 / v2), rounding, usable)
            or _steady_ratio(c1, factor, closes) and not _keeps_new_york_days(us[0])):
        return True
    return False if usable.sum() >= SAME_DAYS else None


def compare(us: Bars, splits: list[tuple[str, float]], others: dict[str, Bars | None],
            failed: list[str]) -> list[Run]:
    """Each run of a US code's history, compared with the series of that code elsewhere: None for one
    that EODHD has no prices of, and `failed` for those it did not send."""
    runs = []
    for part in split_runs(us, splits):
        bars = (us[0][part], us[1][part], us[2][part])
        run = Run(bars[0][0], bars[0][-1], looks_foreign=_looks_foreign(bars[0]), failed=failed)
        enough = []
        for name, other in others.items():
            if other is None:
                continue
            same = agrees(bars, other)
            enough.append(same is not None)
            if same and not _keeps_new_york_days(other[0]):
                run.foreign = name
                break
        run.compared = bool(enough) and all(enough)
        runs.append(run)
    return runs


def in_month(runs: list[Run], year: int, month: int) -> list[Run]:
    first = np.datetime64(f"{year}-{month:02d}")
    return [r for r in runs if r.first.astype("datetime64[M]") <= first <= r.last.astype("datetime64[M]")]
