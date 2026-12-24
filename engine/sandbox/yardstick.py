"""The yardstick for forecasts of volatility and volume, and the simple trailing baselines.

One implementation inside the sandbox package so `explore`, `chart`, `test_signal` and
registration (`engine/outcomes.py`, `engine/groups.py`) compute the exact same numbers.

Calm follows calm and busy follows busy, so any average of recent bars forecasts the next ones. A
signal should be credited only with what it adds to that. One trailing average is too easy to beat:
an average over another length already does. So the yardstick is the best mixture of several
averages, long and short, with weights worked out at every bar from earlier bars alone.

    daily bars     exponentially weighted averages of the size of the daily move (once as the mean
                   size, once as the root of the mean square) over VOLATILITY_SPANS bars, or of
                   volume (once as the mean, once as the mean of logs) over VOLUME_SPANS bars
    five-minute    the outcome's usual size at this time of day, times how the latest bars ran
                   against what is usual for their own times of day, over FIVE_MINUTE_SPANS bars and
                   over today so far; and the mean outcome at this time in the last 20 sessions

`blend` finds the weights. They are at least 0 and add up to 1; with little history they are close
to equal; and at bar t they rest only on windows that had ended by bar t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

VOLATILITY_SPANS = (5, 20, 60)
VOLUME_SPANS = (3, 10, 40)
FIVE_MINUTE_SPANS = (3, 10, 30, 78, 390)
MINIMUM_BARS = 20            # daily bars before there is a yardstick, as with the trailing average it replaced
MINIMUM_SESSIONS = 10        # sessions with this time of day before a bar's usual size is known
SHRINK = 10.0                # the pull towards equal weights, in windows that do not overlap
PERIODS_PER_YEAR = 252
BASELINE_VOLATILITY_BARS = 20
BASELINE_VOLUME_BARS = 20
GROUP_VOLATILITY_BARS = 120
SAME_SLOT_SESSIONS = 20
SAME_SLOT_MINIMUM = 10


def blend(outcome: np.ndarray, averages: np.ndarray, usual: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """The weighted mean of `averages` (bars, averages) that has forecast `outcome` best so far.

    Weighted least squares, each window counting relative to the forecast with equal weights, so
    that calm years weigh as much as wild ones. `ends`: the bar at which each outcome is known; a
    window enters the sums there and not before. `usual`, the level over all history, takes part in
    the fit so that a pull back to normal is not mistaken for a preference for long averages, and is
    left out of the forecast."""
    n, p = averages.shape
    equal = np.full(p, 1.0 / p)
    prior = np.append(equal, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        middle = averages @ equal
        x = np.column_stack((averages, usual)) / middle[:, None]
        y = outcome / middle
    rows = np.flatnonzero(np.isfinite(y) & np.isfinite(x).all(axis=1) & (ends < n))
    at, xr, yr = ends[rows], x[rows], y[rows]

    def so_far(values):
        return np.cumsum(np.bincount(at, values, n))

    q = p + 1
    squares, products = np.empty((n, q, q)), np.empty((n, q, 1))
    for i in range(q):
        products[:, i, 0] = so_far(xr[:, i] * yr)
        for j in range(i, q):
            squares[:, i, j] = squares[:, j, i] = so_far(xr[:, i] * xr[:, j])
    # overlapping windows repeat one another: a miss counts once per bar of its window
    pull = SHRINK * so_far((at - rows) * (yr - 1.0) ** 2) / np.maximum(so_far(np.ones(len(rows))), 1.0) + 1e-6
    squares[:, range(q), range(q)] += pull[:, None]
    products[:, :, 0] += pull[:, None] * prior
    weights = np.maximum(np.linalg.solve(squares, products)[:, :p, 0], 0.0)
    total = weights.sum(axis=1)
    weights = np.where(total[:, None] > 1e-9, weights / np.maximum(total, 1e-9)[:, None], equal)
    return (averages * weights).sum(axis=1)


# ---------- daily bars ----------

def _recent(x: np.ndarray, span: int) -> np.ndarray:
    return pd.Series(x).ewm(span=span, min_periods=MINIMUM_BARS).mean().to_numpy()


def _ever(x: np.ndarray) -> np.ndarray:
    return pd.Series(x).expanding(MINIMUM_BARS).mean().to_numpy()


def daily_volatility(returns: np.ndarray, outcome: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """`returns`: the log return of each bar. Yearly, like the outcome."""
    size, square = np.abs(returns), returns * returns
    a_year, from_size = np.sqrt(PERIODS_PER_YEAR), np.sqrt(np.pi / 2)      # a normal move's sd over its mean size
    averages = [a_year * from_size * _recent(size, s) for s in VOLATILITY_SPANS]
    averages += [a_year * np.sqrt(_recent(square, s)) for s in VOLATILITY_SPANS]
    return blend(outcome, np.column_stack(averages), a_year * from_size * _ever(size), ends)


def daily_volume(volume: np.ndarray, outcome: np.ndarray, ends: np.ndarray) -> np.ndarray:
    logs = np.log(np.where(volume > 0, volume, np.nan))
    averages = [_recent(volume, s) for s in VOLUME_SPANS]
    # a fund with many days of no volume has its means before it has as many logs
    averages += [np.where(np.isfinite(g), g, a) for a, g in zip(averages, (np.exp(_recent(logs, s)) for s in VOLUME_SPANS))]
    return blend(outcome, np.column_stack(averages), _ever(volume), ends)


# ---------- five-minute bars ----------

def _usual(values: np.ndarray, ends: np.ndarray, since_open: np.ndarray) -> np.ndarray:
    """At bar t: the mean of `values` at t's time of day over all earlier sessions whose value was
    known by bar t (`ends`), NaN with fewer than MINIMUM_SESSIONS of them."""
    out = np.full(len(values), np.nan)
    for slot in np.unique(since_open):
        idx = np.flatnonzero(since_open == slot)
        there = np.isfinite(values[idx])
        total = np.concatenate(([0.0], np.cumsum(np.where(there, values[idx], 0.0))))
        count = np.concatenate(([0], np.cumsum(there)))
        known = np.minimum(np.searchsorted(np.maximum.accumulate(ends[idx]), idx, side="right"), np.arange(len(idx)))
        enough = count[known] >= MINIMUM_SESSIONS
        out[idx[enough]] = total[known[enough]] / count[known[enough]]
    return out


def five_minute(size: np.ndarray, outcome: np.ndarray, level: np.ndarray, ends: np.ndarray, since_open: np.ndarray,
                last_sessions: np.ndarray) -> np.ndarray:
    """`size`: each bar's own amount (the size of its log return, or its volume). `level`: the values
    the averages are made of, which are the outcome's own (for downside volatility: volatility over
    the same window). `last_sessions`: their mean at the same time of day in the last sessions."""
    t = np.arange(len(size))
    expected = _usual(size, t, since_open)
    there = np.isfinite(size) & np.isfinite(expected)
    ran, should = (np.concatenate(([0.0], np.cumsum(np.where(there, x, 0.0)))) for x in (size, expected))
    usual = _usual(level, ends, since_open)
    averages = [last_sessions]
    for first in (*(np.maximum(t + 1 - s, 0) for s in FIVE_MINUTE_SPANS), np.maximum(t + 1 - since_open, 0)):
        with np.errstate(divide="ignore", invalid="ignore"):
            averages.append(usual * (ran[t + 1] - ran[first]) / (should[t + 1] - should[first]))
    # an average with nothing in it (the fund has not traded in those bars) has nothing to add
    averages = [np.where(np.isfinite(a), a, usual) for a in averages]
    return blend(outcome, np.column_stack(averages), usual, ends)


# ---------- simple trailing baselines (returns, groups, same-slot, definition 1) ----------

def _windows(x: np.ndarray, size: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(x, size)


def _log_returns(close: np.ndarray) -> np.ndarray:
    r = np.full(len(close), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        r[1:] = np.log(close[1:] / close[:-1])
    return r


def trailing_return(close: np.ndarray, h: int) -> np.ndarray:
    out = np.full(len(close), np.nan)
    if len(close) > h:
        with np.errstate(divide="ignore", invalid="ignore"):
            out[h:] = close[h:] / close[:-h] - 1.0
    return out


def trailing_volatility(close: np.ndarray, bars: int = BASELINE_VOLATILITY_BARS) -> np.ndarray:
    r = _log_returns(close)
    out = np.full(len(close), np.nan)
    if len(close) > bars:
        out[bars:] = _windows(r[1:], bars).std(axis=1, ddof=1)   # row i holds r[i+1] .. r[i+bars], so t = i + bars
    return out * np.sqrt(PERIODS_PER_YEAR)


def trailing_volume(volume: np.ndarray, bars: int = BASELINE_VOLUME_BARS) -> np.ndarray:
    """mean(v[t-bars+1] .. v[t]) at t."""
    out = np.full(len(volume), np.nan)
    if len(volume) >= bars:
        out[bars - 1:] = _windows(volume, bars).mean(axis=1)
    return out


def same_slot_baseline(values: np.ndarray, ends: np.ndarray, since_open: np.ndarray,
                       sessions: int = SAME_SLOT_SESSIONS, minimum: int = SAME_SLOT_MINIMUM) -> np.ndarray:
    """At bar t: the mean of the outcome at the same slot (bars since the open) of the previous
    `sessions` sessions that have that slot, using only those whose window had ended by bar t
    (a long window from yesterday may still be open), and only when at least `minimum` of them
    have an outcome. Nothing of bar t's own window is in it."""
    out = np.full(len(values), np.nan)
    for slot in np.unique(since_open):
        idx = np.flatnonzero(since_open == slot)
        if len(idx) < 2:
            continue
        pad = np.full(sessions, np.nan)
        y = _windows(np.concatenate((pad, values[idx])), sessions)[:len(idx)]       # row j: entries j-20 .. j-1
        e = _windows(np.concatenate((np.full(sessions, np.iinfo(np.int64).max), ends[idx])), sessions)[:len(idx)]
        ok = np.isfinite(y) & (e <= idx[:, None])
        count = ok.sum(axis=1)
        total = np.where(ok, y, 0.0).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[idx] = np.where(count >= minimum, total / count, np.nan)
    return out
