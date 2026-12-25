"""Shared rule for deciding whether EODHD's reported volume, and close, were adjusted for each later split.

Used by both the yearly sample chooser (`eodhd_sample.py`) and the daily stock table reader
(`eodhd_stocks.py`) so both interpret EODHD's split bookkeeping the same way.

For a split with ratio `r = new / old`, as-traded close moves by `1 / r` and as-traded share
volume moves by `r`, leaving traded value (`close * volume`) roughly level:
  - If EODHD adjusted pre-split volume (multiplied it by `r`), reported volume is roughly level
    across the split and reported `close * volume` jumps by `1 / r`.
  - If EODHD left pre-split volume as traded, reported volume jumps by `r` and reported
    `close * volume` is roughly level.

Splits with factor smaller than `MIN_DECIDABLE_RATIO` (3x) cannot be told apart reliably from
normal month-to-month volume variation; they are not inferred from history and always take the
safe side. Larger splits are checked using up to `WINDOW` (30) traded bars on each side, stopping
at any neighbouring split (splits with no traded bars between them are grouped into one event).
Every later split scales both sides of an earlier split by the same constant and cancels out, so
each split in a mixed history is decided on its own.

The safe side is whichever basis gives the smaller pre-split volume:
  - forward split (`r > 1`): `adjusted` (divide by `r`)
  - reverse split (`r < 1`): `unadjusted` (leave as reported)
Choosing the risky (larger-volume) side requires both share volume and traded value to agree
strongly, and to be level on that basis within a factor of `LEVEL`: trading that merely grew after a
reverse split looks a little like adjusted volume. Disagreement (for instance a phantom or cash-out
split) or missing bars on either side leaves the split `undecided`. Ranking always uses the safe side
for `undecided` splits so a wrong basis never moves a stock up; the stock table marks `traded_value`
missing before any undecided large split.

A verdict is read from the bars beside the split, and a history can change its basis years before
it, on a day without any split. Seen on the risky basis, volume then falls for good by about the
split's ratio. The risky side is therefore used only back to the last such fall (`since`), and bars
before it are undecided.

EODHD's close is documented as traded, but some series (mostly tiny companies with extreme reverse
splits) come with it adjusted already, which makes it far too high. Across a large split an as-traded
close jumps by `1 / r` and an adjusted one stays level, so the price basis is read from the median of
the `PRICE_WINDOW` nearest bars on each side: few bars, because what a stock does in the weeks after
a split must not count. Where the close is not as traded, or this cannot be decided, the volume
verdict has no footing either: the sample leaves the stock out and the table has no traded value.

A few closes also change between as traded and adjusted for a large later split on a day without any
split, and change back a year or so later. `price_switches` finds those days for the stock table.

Later days are read solely to repair EODHD's volume and price bookkeeping, never to judge the stock.
Only each split's bookkeeping verdict reaches earlier bars or the sample choice.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, replace
from datetime import date
from typing import Iterable

import numpy as np

WINDOW = 30                  # traded bars on each side of a split
SHORT_WINDOW = 5             # stricter threshold when either side has fewer bars than this
MIN_DECIDABLE_RATIO = 3.0    # smaller splits cannot be separated reliably from volume noise
LEVEL = 3.0                  # how far volume may be from level across a split on the risky basis
LONG_WINDOW = 120            # traded bars on each side of a day on which the basis may have changed
LONG_STEP = 20               # traded bars between two such days, and the fewest on a side
PRICE_WINDOW = 5             # traded bars on each side that show whether the close jumps at a split
PRICE_BAND = 0.1             # around half of the split's size, where the price basis is left undecided
SWITCH_NEAR = 1.1            # how near a later split's ratio the close must move against the adjusted close
SWITCH_CALM = 1.5            # the most the adjusted close itself may move on that day
SWITCH_ALONE = 1.25          # how near the close's own move must be, where there is no adjusted close
DAY = np.timedelta64(1, "D")
PLACEHOLDER = 999999.9999    # EODHD's sentinel close when it has no price


@dataclass(frozen=True)
class SplitDecision:
    """Bookkeeping verdict for one split, or for several with no bars between them."""
    splits: tuple[tuple[np.datetime64, float], ...]
    verdict: str                          # "adjusted", "unadjusted", "undecided", "small", "bad"
    price: str = "as_traded"              # whether the close before it is "as_traded", "adjusted" or "undecided"
    since: np.datetime64 | None = None    # the verdict does not hold for bars before this day

    @property
    def iso_days(self) -> tuple[str, ...]:
        return tuple(str(d) for d, _ in self.splits)

    def holds(self, day: np.datetime64) -> bool:
        """Whether the volume basis of a bar on `day` is known."""
        return self.verdict != "undecided" and (self.since is None or day >= self.since)

    def divisor(self, day: np.datetime64) -> float:
        """What to divide the volume reported for `day` by, for those of the splits after it."""
        if self.verdict == "bad":
            return math.nan
        ratio = math.prod(r for d, r in self.splits if day < d)
        if self.holds(day) and self.verdict != "small":
            return ratio if self.verdict == "adjusted" else 1.0
        return safe_divisor(ratio)


def is_decidable(ratio: float) -> bool:
    """Whether `ratio` is large enough to tell adjusted and unadjusted volume apart from noise."""
    return math.isfinite(ratio) and ratio > 0 and max(ratio, 1.0 / ratio) >= MIN_DECIDABLE_RATIO


def safe_divisor(ratio: float) -> float:
    """Divisor giving the smaller pre-split volume (`adjusted` for forward, `unadjusted` for reverse)."""
    return ratio if ratio > 1.0 else 1.0


def upper_divisor(ratio: float) -> float:
    """Divisor giving the larger pre-split volume (`unadjusted` for forward, `adjusted` for reverse)."""
    return 1.0 if ratio > 1.0 else ratio


def _combine_by_day(splits: Iterable[tuple[date | str | np.datetime64, float]]) -> list[tuple[np.datetime64, float]]:
    combined: dict[np.datetime64, float] = {}
    for raw_day, raw_ratio in splits:
        day = np.datetime64(raw_day, "D")
        ratio = float(raw_ratio)
        if not (math.isfinite(ratio) and ratio > 0):
            combined[day] = math.nan
        elif day in combined:
            combined[day] = combined[day] * ratio if math.isfinite(combined[day]) else math.nan
        else:
            combined[day] = ratio
    return [(d, r) for d, r in sorted(combined.items()) if r != 1.0]


def _decide_ratio(ratio: float, x: float, y: float, n_min: int) -> str:
    """Decide one decidable split from log-median volume jump `x` and traded-value jump `y`."""
    delta = math.log(ratio)
    mag = abs(delta)
    if ratio > 1.0:
        safe_v, risky_v = "adjusted", "unadjusted"
        s_v, s_d = x, y + delta
    else:
        safe_v, risky_v = "unadjusted", "adjusted"
        s_v, s_d = x - delta, y
    t_risky = max(0.80 * mag, 0.5 * mag + 0.50) if n_min < SHORT_WINDOW else _clear_shift(mag)
    t_safe = 0.35 * mag
    if min(s_v, s_d) >= t_risky and max(abs(s_v - mag), abs(s_d - mag)) <= math.log(LEVEL):
        return risky_v
    if s_v <= t_safe and s_d <= t_safe:
        return safe_v
    return "undecided"


def _clear_shift(mag: float) -> float:
    """The change in log volume that stands for a split of log size `mag`, and not for noise."""
    return max(0.65 * mag, 0.5 * mag + 0.45)


def _last_fall(level: np.ndarray, least: float) -> int | None:
    """The last bar at which log volume falls for good by `least`: from the median of up to
    `LONG_WINDOW` bars before it to that of as many from it on."""
    for i in range(len(level) - LONG_STEP, LONG_STEP - 1, -LONG_STEP):
        if np.median(level[max(0, i - LONG_WINDOW):i]) - np.median(level[i:i + LONG_WINDOW]) >= least:
            return i
    return None


def _price_basis(ratio: float, before: np.ndarray, after: np.ndarray) -> str:
    """Whether the log closes jump by the split's ratio, as prices as traded do."""
    if not len(before) or not len(after):
        return "undecided"
    jump = float(np.median(after[:PRICE_WINDOW]) - np.median(before[-PRICE_WINDOW:]))
    share = -jump / math.log(ratio)         # 1 as traded, 0 when adjusted
    if abs(share - 0.5) <= PRICE_BAND:
        return "undecided"
    return "as_traded" if share > 0.5 else "adjusted"


def _traded(days: np.ndarray, close: np.ndarray, volume: np.ndarray) -> np.ndarray:
    """Positions of the usable traded bars in order of day, the first one of each day."""
    valid = np.flatnonzero(
        ~np.isnat(days)
        & np.isfinite(close) & (close > 0) & (np.abs(close - PLACEHOLDER) > 0.001)
        & np.isfinite(volume) & (volume > 0)
    )
    return valid[np.unique(days[valid], return_index=True)[1]]


def decide_splits(
    days: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    splits: Iterable[tuple[date | str | np.datetime64, float]],
) -> list[SplitDecision]:
    """Decide each split's volume and price basis from one snapshot's history (`days`, `close`, `volume`)."""
    events = _combine_by_day(splits)
    if not events:
        return []
    d_arr = np.asarray(days, dtype="datetime64[D]")
    c_arr = np.asarray(close, dtype=np.float64)
    v_arr = np.asarray(volume, dtype=np.float64)
    at = _traded(d_arr, c_arr, v_arr)
    v_days, v_close, v_vol = d_arr[at], c_arr[at], v_arr[at]

    # Group splits with no usable traded bars between them into a single combined event.
    groups: list[tuple[list[tuple[np.datetime64, float]], int]] = []
    for day, ratio in events:
        pos = int(v_days.searchsorted(day))
        if groups and groups[-1][1] == pos:
            groups[-1][0].append((day, ratio))
        else:
            groups.append(([(day, ratio)], pos))

    log_v, log_c = np.log(v_vol), np.log(v_close)
    log_d = log_c + log_v
    decisions: list[SplitDecision] = []
    for idx, (members, pos) in enumerate(groups):
        split = tuple(members)
        ratio = math.prod(r for _, r in split)
        if not (math.isfinite(ratio) and ratio > 0):
            decisions.append(SplitDecision(split, "bad"))
            continue
        if not is_decidable(ratio):
            decisions.append(SplitDecision(split, "small"))
            continue
        lo = max(groups[idx - 1][1] if idx > 0 else 0, pos - WINDOW)
        hi = min(groups[idx + 1][1] if idx + 1 < len(groups) else len(v_days), pos + WINDOW)
        n_before, n_after = pos - lo, hi - pos
        if n_before == 0 or n_after == 0:
            decisions.append(SplitDecision(split, "undecided", "undecided"))
            continue
        x = float(np.median(log_v[pos:hi]) - np.median(log_v[lo:pos]))
        y = float(np.median(log_d[pos:hi]) - np.median(log_d[lo:pos]))
        decisions.append(SplitDecision(split, _decide_ratio(ratio, x, y, min(n_before, n_after)),
                                       _price_basis(ratio, log_c[lo:pos], log_c[pos:hi])))
    return _reach(decisions, [pos for _, pos in groups], v_days, log_v)


def _reach(decisions: list[SplitDecision], positions: list[int], days: np.ndarray,
           log_v: np.ndarray) -> list[SplitDecision]:
    """The decisions, with the day from which each risky one holds."""
    ratios = [math.prod(r for _, r in dec.splits) for dec in decisions]
    divisors = [dec.divisor(dec.splits[0][0] - DAY) for dec in decisions]
    risky = [dec.verdict == ("adjusted" if ratio < 1 else "unadjusted") for dec, ratio in zip(decisions, ratios)]
    level = log_v.copy()                # in shares of today, as the verdicts have it
    for ratio, divisor, pos in zip(ratios, divisors, positions):
        if math.isfinite(ratio):
            level[:pos] += math.log(ratio / divisor)
    out = []
    for dec, ratio, pos, check in zip(decisions, ratios, positions, risky):
        fall = _last_fall(level[:pos], _clear_shift(abs(math.log(ratio)))) if check else None
        out.append(dec if fall is None else replace(dec, since=days[fall]))
    return out


def adjust_volume(
    days: np.ndarray,
    close: np.ndarray,
    reported: np.ndarray,
    splits: Iterable[tuple[date | str | np.datetime64, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Recover as-traded share volume from one snapshot, and flag the rows before a large split for
    which its volume or price basis is not known: the stock table marks their `traded_value` missing."""
    d_arr = np.asarray(days, dtype="datetime64[D]")
    volume = np.asarray(reported, dtype=np.float64).copy()
    uncertain = np.zeros(len(volume), dtype=bool)
    for dec in decide_splits(d_arr, close, volume, splits):
        start = np.datetime64("0001-01-01")
        for end in sorted({d for d, _ in dec.splits} | ({dec.since} if dec.since is not None else set())):
            part = (d_arr >= start) & (d_arr < end)        # bars with the same of these splits after them
            volume[part] /= dec.divisor(end - DAY)
            if not dec.holds(end - DAY) or dec.price != "as_traded":
                uncertain[part & (volume != 0)] = True
            start = end
    volume = np.where(np.isfinite(volume) & (volume >= 0), volume, np.nan)
    return volume, uncertain


def price_switches(
    days: np.ndarray,
    opening: np.ndarray,
    close: np.ndarray,
    adjusted_close: np.ndarray,
    volume: np.ndarray,
    splits: Iterable[tuple[date | str | np.datetime64, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Find where one snapshot's prices change between as traded and adjusted for large splits to come.

    Returns the rows on another basis than the traded bar before them, and the rows whose prices are
    adjusted already. A close adjusted for a split of ratio `r` is the traded one divided by `r`, so
    it moves by `1 / r` on the way in and by `r` on the way out, for one later split or for several
    in a row. The adjusted close decides where there is one: it stays calm while the close moves
    against it by that ratio. Otherwise the open and close must both move by it, on ordinary volume.
    """
    d_arr = np.asarray(days, dtype="datetime64[D]")
    switched, adjusted = np.zeros(len(d_arr), dtype=bool), np.zeros(len(d_arr), dtype=bool)
    events = _combine_by_day(splits)
    large = [(day, math.log(ratio)) for day, ratio in events if is_decidable(ratio)]
    if not large:
        return switched, adjusted
    at = _traded(d_arr, close, volume)
    v_days, v_vol = d_arr[at], volume[at]
    # Moves are in log prices, with the splits listed between two bars taken out.
    shares = np.r_[0.0, np.nancumsum([math.log(ratio) for _, ratio in events])]
    shares = shares[np.array([day for day, _ in events]).searchsorted(v_days, side="right")]
    log_o, log_c, log_a = (np.log(np.where(x > 0, x, np.nan)) for x in (opening[at], close[at], adjusted_close[at]))
    move, calm = np.diff(log_c + shares), np.diff(log_a)
    gap = (log_o + shares)[1:] - (log_c + shares)[:-1]
    known = np.isfinite(calm)
    step = np.where(known, move - calm, move)
    near = np.log(np.where(known, SWITCH_NEAR, SWITCH_ALONE))
    possible = (np.abs(step) >= math.log(MIN_DECIDABLE_RATIO) - near) & ~(np.abs(calm) > math.log(SWITCH_CALM))

    large_days = np.array([day for day, _ in large])
    total = np.r_[0.0, np.cumsum([size for _, size in large])]
    found: dict[int, list[tuple[int, bool]]] = {}       # for each split, the bars that start a new basis
    for i in np.flatnonzero(possible):
        if not known[i]:
            traded = abs(math.log(v_vol[i + 1] / np.median(v_vol[max(0, i + 1 - WINDOW):i + 1])))
            if traded > min(math.log(LEVEL), abs(step[i]) / 2) or abs(gap[i] - step[i]) > near[i]:
                continue
        first = int(large_days.searchsorted(v_days[i + 1], side="right"))
        for a in range(first, len(large)):
            for b in range(a + 1, len(large) + 1):
                for into, size in ((True, total[a] - total[b]), (False, total[b] - total[a])):
                    if abs(step[i] - size) <= near[i]:
                        switched[at[i + 1]] = True
                        for split in range(a, b):
                            found.setdefault(split, []).append((i + 1, into))
    # Where several splits fit, all of them count: a traded value may be missing but never wrong.
    for split, starts in found.items():
        for bar, into in starts:
            if into:
                since, until = v_days[bar], min((v_days[k] for k, _ in starts if k > bar), default=large_days[split])
            else:
                since, until = max((v_days[k] for k, _ in starts if k < bar), default=v_days[0]), v_days[bar]
            adjusted |= (d_arr >= since) & (d_arr < until)
    return switched, adjusted


def read_bars(csv_text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(days, closes, volumes) of the usable traded bars in one EODHD daily-history CSV, by day."""
    lines = csv.reader(csv_text.splitlines())
    header = [name.strip().lower() for name in next(lines, [])]
    bars = {}
    if {"date", "close", "volume"} <= set(header):
        i_day, i_close, i_vol = header.index("date"), header.index("close"), header.index("volume")
        for line in lines:
            if len(line) != len(header):
                continue
            try:
                c, v = float(line[i_close]), float(line[i_vol])
            except ValueError:
                continue
            if 0 < c < math.inf and abs(c - PLACEHOLDER) > 0.001 and 0 < v < math.inf:
                bars.setdefault(line[i_day], (c, v))
    days = sorted(bars)
    values = np.array([bars[d] for d in days], dtype=np.float64).reshape(-1, 2)
    return np.array(days, dtype="datetime64[D]"), values[:, 0], values[:, 1]
