"""Which of ORATS's readings are errors, judged only by what was known on the day.

A vendor's history holds a few impossible days: a fund's volatility forty times its usual level
for one day while nothing happened. Left in, one of them spoils every average that covers it. A
real panic looks much the same in the fund's own numbers, so three things are asked of a reading
of 30-day implied volatility:

1. Is it far from the median of the fund's last WINDOW readings?
2. Do the other funds not share the move? (the median of theirs on that day)
3. Does the fund's own price not explain it? The more it moved that day, measured against its
   usual day, the more its volatility may move.

It is left out when the answer to all three is yes, and the fund's other two series with it.
Nothing is put in its place: the day has no value, as on any day on which nothing new became
known, and the prices of that day are untouched. A made-up number would look like a reading.

Later readings are never used. Leaving a value out because it was gone the next day would tell a
signal what the next day brought. A lasting change of level is accepted once it makes up half the window.

One more rule, for the start of a history: a handful of readings before a long gap (a fund that
changed its ticker) are no history, and carrying the last one forward would give years of one
number. They are left out, and the series begins after the gap.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

VERSION = 1                 # part of the curated build's fingerprint: raise it when a rule changes
WINDOW = 10                 # readings of the fund that say what its level has been
MIN_WINDOW = 3
MIN_OTHERS = 3              # other funds with a reading that day; with fewer, nothing is judged
FAR = math.log(1.6)         # a move of this size, up or down, on a day the price did nothing unusual
PRICE_SCALE = 4.0           # a price move of this many usual days doubles the move allowed
USUAL_DAYS, MIN_USUAL_DAYS = 60, 20
GAP_DAYS = 60               # calendar days without a reading
STRAY_READINGS = 60         # fewer readings than this before such a gap are no history


def level_change(readings: pd.Series, on_time: pd.Series) -> pd.Series:
    """The log of each reading over the median of the fund's last WINDOW readings before its day,
    counting those that were known on their own day (`on_time`) and none from before a gap of
    more than GAP_DAYS."""
    days = pd.Series(pd.to_datetime(readings.index), index=readings.index)[readings.notna()]
    since_gap = (days.diff().dt.days > GAP_DAYS).cumsum().reindex(readings.index).ffill()
    logs = np.log(on_time.where(on_time > 0))
    before = logs.groupby(since_gap).transform(
        lambda x: x.dropna().rolling(WINDOW, min_periods=MIN_WINDOW).median().reindex(x.index).ffill().shift(1))
    return np.log(readings.where(readings > 0)) - before


def price_moves(closes: pd.DataFrame) -> pd.DataFrame:
    """Each day's price change, up or down, over the median of the USUAL_DAYS before it."""
    size = closes.pct_change(fill_method=None).abs()
    usual = size.rolling(USUAL_DAYS, min_periods=MIN_USUAL_DAYS).median().shift(1)
    return size / usual.where(usual > 0)


def errors(levels: pd.DataFrame, closes: pd.DataFrame | None = None, on_time: pd.DataFrame | None = None) -> pd.DataFrame:
    """True where a reading is an error. levels: 30-day implied volatility, a row per day and a
    column per fund, NaN without a reading. closes: adjusted closes by the same labels; a fund or
    a day without one counts as a day on which the price did nothing unusual. on_time: True where
    a reading was known on its own day. A later one is judged too, but no other reading is compared
    with it."""
    known = levels if on_time is None else levels.where(on_time)
    change = pd.DataFrame({fund: level_change(levels[fund], known[fund]) for fund in levels}, index=levels.index)
    moved = (price_moves(closes).reindex(index=levels.index, columns=levels.columns) if closes is not None
             else pd.DataFrame(np.nan, index=levels.index, columns=levels.columns)).fillna(0.0)
    out = pd.DataFrame(False, index=levels.index, columns=levels.columns)
    for fund in levels:
        rest = change.where(known.notna()).drop(columns=fund)
        others = rest.median(axis=1).where(rest.notna().sum(axis=1) >= MIN_OTHERS)
        own, allowed = change[fund], FAR * (1 + moved[fund] / PRICE_SCALE)
        shared = (np.sign(own) == np.sign(others)) & (others.abs() >= own.abs())
        out[fund] = (own.abs() > allowed) & ((own - others).abs() > allowed) & ~shared
    return out


def strays(days: list) -> list:
    """The first days of a history that are followed by a long gap before there is any to speak of."""
    days, start = sorted(days), 0
    for i in range(1, len(days)):
        if i - start >= STRAY_READINGS:
            break
        if (days[i] - days[i - 1]).days > GAP_DAYS:
            start = i
    return days[:start]
