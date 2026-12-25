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

A few series also change between as traded and adjusted for a large later split on a day without any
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
SWITCH_NEAR = 1.25           # how near a later split's ratio the open and close must move for a change of basis
SWITCH_CALM = 1.7            # a larger daily move within `WINDOW` traded bars shows a stock that jumps by itself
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


def _no_rush(volume: np.ndarray, bar: int, rise: bool, factor: float, undone: bool) -> bool:
    """Whether the volume of `bar` lacks the rush that comes with a real move by `factor`."""
    before, after = volume[max(0, bar - WINDOW):bar], volume[bar + 1:bar + 1 + LONG_WINDOW]
    if len(before) < SHORT_WINDOW:
        return False
    usual = np.median(before)
    if volume[bar] <= LEVEL * usual:
        return True
    # The volume can change basis on the same day and grow by the factor too. It then stays there,
    # where a rush ebbs away. A crash comes with a rush, so a fall must also take back an earlier rise.
    if volume[bar] > LEVEL * factor * usual:
        return False
    then = np.median(after) if len(after) >= SHORT_WINDOW else 0
    stays = factor / 2 <= then / usual <= factor * 2 and volume[bar] <= LEVEL * then
    return undone or stays if rise else undone and stays


def price_switches(
    days: np.ndarray,
    opening: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    splits: Iterable[tuple[date | str | np.datetime64, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Find where one snapshot's prices change between as traded and adjusted for large splits to come.

    Returns the log size of the change on each row since the traded bar before it, zero where there is
    none, and the rows whose traded value is not known for that reason. A close adjusted for a split of
    ratio `r` is the traded one divided by `r`, so it moves by `1 / r` on the way in and by `r` on the way
    out, for one later split or several in a row. The adjusted close is no help: EODHD multiplies the
    close by the later splits either way.

    Open and close must both move by the ratio, without the rush of volume of a real move, in a stock that
    does not jump like that by itself. Prices that are still adjusted when the split comes change basis
    on that day. The listed split then is evidence enough.
    """
    d_arr = np.asarray(days, dtype="datetime64[D]")
    change, unknown = np.zeros(len(d_arr)), np.zeros(len(d_arr), dtype=bool)
    events = _combine_by_day(splits)
    large = [(day, math.log(ratio)) for day, ratio in events if is_decidable(ratio)]
    if not large:
        return change, unknown
    at = _traded(d_arr, close, volume)
    v_days, v_vol = d_arr[at], volume[at]
    log_o, log_c = (np.log(np.where(x > 0, x, np.nan)) for x in (opening[at], close[at]))
    # Moves from close to close and from close to open, with the splits listed between two bars taken out.
    shares = np.r_[0.0, np.nancumsum([math.log(ratio) for _, ratio in events])]
    shares = shares[np.array([day for day, _ in events]).searchsorted(v_days, side="right")]
    shown = np.diff(log_c)
    move = shown + np.diff(shares)
    gap = move + (log_o - log_c)[1:]
    # Bars without another large move nearby. A listed split is none, whether the price shows it or not.
    jumps = np.r_[0, np.cumsum(np.minimum(np.abs(shown), np.abs(move)) > math.log(SWITCH_CALM))]
    bars = np.arange(len(move))
    alone = jumps[np.minimum(bars + WINDOW + 1, len(move))] - jumps[np.maximum(bars - WINDOW, 0)] <= 1

    large_days = np.array([day for day, _ in large])
    total = np.r_[0.0, np.cumsum([size for _, size in large])]
    later = large_days.searchsorted(v_days, side="right")       # the first split after each bar
    near = math.log(SWITCH_NEAR)
    size = np.minimum(np.abs(move), np.abs(gap))
    until: dict[int, np.datetime64] = {}        # for each split, the day from which prices and volume are sound
    last: set[tuple[int, int, bool]] = set()    # the splits that fitted the last change, and whether it was a rise
    for i in np.flatnonzero((size >= math.log(MIN_DECIDABLE_RATIO) - near) & (alone | (later[1:] > later[:-1]))):
        fits = []
        for a in range(later[i], len(large)):
            listed = a < later[i + 1]           # a split of this very bar can only end an adjusted stretch
            for b in range(a + 1, len(large) + 1):
                for into in (False,) if listed else (False, True):
                    due = total[a] - total[b] if into else total[b] - total[a]
                    if max(abs(move[i] - due), abs(gap[i] - due)) <= near and (listed or alone[i] and _no_rush(
                            v_vol, i + 1, due > 0, math.exp(abs(due)), (a, b, due < 0) in last)):
                        fits.append((a, b, into))
                        change[at[i + 1]] = due             # readings that fit differ too little to matter
        if not fits:
            continue
        # Too few bars between the change and the next split would not tell the volume's basis there.
        soon = large_days[later[i + 1]:][:1]
        known = soon[0] if len(soon) and v_days.searchsorted(soon[0]) - (i + 1) < WINDOW else v_days[i + 1]
        last = {(a, b, bool(move[i] > 0)) for a, b, _ in fits}
        for split in {split for a, b, _ in fits for split in range(a, b)}:
            until[split] = max(large_days[split] if into else known for a, b, into in fits if a <= split < b)
    # The volume may change basis on the same days, so no traded value is known before the last change.
    return change, d_arr < max(until.values()) if until else unknown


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
