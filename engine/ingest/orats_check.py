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

A reading with no level to compare it with is left out too: the first MIN_WINDOW of a history, and
of what follows a gap of more than GAP_DAYS. So the few readings some funds have from years before
their history begins (a fund that changed its ticker) are not carried forward as if they were news.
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
GAP_DAYS = 60               # calendar days without a reading, after which the level is not known


def level_before(on_time: pd.Series) -> pd.Series:
    """For each day, the log of the median of the fund's last WINDOW readings before it, of those
    known on their own day (`on_time`) and with no gap of more than GAP_DAYS among them or after
    them. NaN with fewer than MIN_WINDOW."""
    logs = np.log(on_time.where(on_time > 0)).dropna()
    known, days = pd.DatetimeIndex(pd.to_datetime(logs.index)), pd.DatetimeIndex(pd.to_datetime(on_time.index))
    if not len(known):
        return pd.Series(np.nan, index=on_time.index)
    since_gap = np.cumsum(np.r_[False, np.diff(known) > np.timedelta64(GAP_DAYS, "D")])
    level = logs.groupby(since_gap).transform(lambda x: x.rolling(WINDOW, min_periods=MIN_WINDOW).median()).to_numpy()
    last = known.searchsorted(days) - 1                       # the last one before the day
    recent = (last >= 0) & (days - known[np.maximum(last, 0)] <= pd.Timedelta(days=GAP_DAYS))
    return pd.Series(np.where(recent, level[np.maximum(last, 0)], np.nan), index=on_time.index)


def price_moves(closes: pd.DataFrame) -> pd.DataFrame:
    """Each day's price change, up or down, over the median of the USUAL_DAYS before it."""
    size = closes.pct_change(fill_method=None).abs()
    usual = size.rolling(USUAL_DAYS, min_periods=MIN_USUAL_DAYS).median().shift(1)
    return size / usual.where(usual > 0)


def left_out(levels: pd.DataFrame, closes: pd.DataFrame | None = None, on_time: pd.DataFrame | None = None) -> pd.DataFrame:
    """True where a reading is an error or has no level to compare it with. levels: 30-day implied
    volatility, a row per day and a column per fund, NaN without a reading. closes: adjusted closes
    by the same labels; a fund or a day without one counts as a day on which the price did nothing
    unusual. on_time: True where a reading was known on its own day. A later one is judged too, but
    no other reading is compared with it."""
    known = levels if on_time is None else levels.where(on_time)
    change = np.log(levels.where(levels > 0)) - pd.DataFrame({f: level_before(known[f]) for f in levels}, index=levels.index)
    moved = (price_moves(closes).reindex(index=levels.index, columns=levels.columns) if closes is not None
             else pd.DataFrame(np.nan, index=levels.index, columns=levels.columns)).fillna(0.0)
    out = levels.notna() & change.isna()
    for fund in levels:
        rest = change.where(known.notna()).drop(columns=fund)
        others = rest.median(axis=1).where(rest.notna().sum(axis=1) >= MIN_OTHERS)
        own, allowed = change[fund], FAR * (1 + moved[fund] / PRICE_SCALE)
        shared = (np.sign(own) == np.sign(others)) & (others.abs() >= own.abs())
        out[fund] |= (own.abs() > allowed) & ((own - others).abs() > allowed) & ~shared
    return out
