"""The first 17 functions of `ta` exactly as they were before the library was widened, copied from
engine/sandbox/ta.py. Registered signals are recomputed with them, so tests/test_ta.py compares today's
functions with these to the last digit. Do not change this file."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _series(s, name: str = "s") -> pd.Series:
    if not isinstance(s, pd.Series):
        raise TypeError(f"{name} must be a pandas Series, such as data.series(symbol, field)")
    return s.astype("float64")


def _length(n, minimum: int = 1) -> int:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < minimum:
        raise ValueError(f"a length must be a whole number of {minimum} or more")
    return int(n)


def _wilder(s: pd.Series, n: int) -> pd.Series:
    """Wilder's smoothing, as he defined it: the first value is the plain mean of the first n
    inputs, and from then on each value moves 1/n of the way to the new input. NaN until n
    inputs have been seen."""
    have = np.flatnonzero(s.notna().to_numpy())
    if len(have) < n:
        return pd.Series(np.nan, index=s.index, name=s.name, dtype="float64")
    start = int(have[n - 1])
    seeded = s.copy()
    seeded.iloc[:start] = np.nan
    seeded.iloc[start] = s.iloc[have[:n]].mean()
    return seeded.ewm(alpha=1.0 / n, adjust=False).mean()


def sma(s, n):
    n = _length(n)
    return _series(s).rolling(n, min_periods=n).mean()


def ema(s, n):
    n = _length(n)
    return _series(s).ewm(span=n, adjust=False, min_periods=n).mean()


def wma(s, n):
    n = _length(n)
    s = _series(s)
    out = np.full(len(s), np.nan)
    if len(s) >= n:
        weights = np.arange(1, n + 1, dtype=np.float64)
        windows = np.lib.stride_tricks.sliding_window_view(s.to_numpy(), n)
        out[n - 1:] = windows @ weights / weights.sum()
    return pd.Series(out, index=s.index, name=s.name)


def stdev(s, n, ddof=0):
    if ddof not in (0, 1):
        raise ValueError("ddof must be 0 (population) or 1 (sample)")
    n = _length(n, 1 + ddof)
    return _series(s).rolling(n, min_periods=n).std(ddof=ddof)


def zscore(s, n):
    n = _length(n, 2)
    s = _series(s)
    sd = stdev(s, n)
    return (s - sma(s, n)) / sd.where(sd > 0)


def change(s, n=1):
    s = _series(s)
    return s - s.shift(_length(n))


def roc(s, n=1):
    s = _series(s)
    return s / s.shift(_length(n)) - 1.0


def log_return(s, n=1):
    s = _series(s)
    return np.log(s / s.shift(_length(n)))


def rsi(s, n=14):
    n = _length(n)
    delta = _series(s).diff()
    gain = _wilder(delta.clip(lower=0.0), n)
    loss = _wilder((-delta).clip(lower=0.0), n)
    total = gain + loss
    return (100.0 * gain / total.where(total > 0)).where(total.notna(), np.nan)


def highest(s, n):
    n = _length(n)
    return _series(s).rolling(n, min_periods=n).max()


def lowest(s, n):
    n = _length(n)
    return _series(s).rolling(n, min_periods=n).min()


def true_range(high, low, close):
    high, low, close = _series(high, "high"), _series(low, "low"), _series(close, "close")
    previous = close.shift(1)
    parts = pd.concat([high - low, (high - previous).abs(), (low - previous).abs()], axis=1)
    return parts.max(axis=1, skipna=True).where((high - low).notna())


def atr(high, low, close, n=14):
    n = _length(n)
    return _wilder(true_range(high, low, close), n)


def correlation(a, b, n):
    n = _length(n, 2)
    return _series(a, "a").rolling(n, min_periods=n).corr(_series(b, "b"))


def beta(a, b, n):
    n = _length(n, 2)
    a, b = _series(a, "a"), _series(b, "b")
    var = b.rolling(n, min_periods=n).var(ddof=1)
    return a.rolling(n, min_periods=n).cov(b, ddof=1) / var.where(var > 0)


def percent_rank(s, n):
    n = _length(n)
    s = _series(s)
    out = np.full(len(s), np.nan)
    if len(s) > n:
        windows = np.lib.stride_tricks.sliding_window_view(s.to_numpy(), n + 1)
        share = (windows[:, :-1] <= windows[:, -1:]).mean(axis=1)
        share[np.isnan(windows).any(axis=1)] = np.nan
        out[n:] = share
    return pd.Series(out, index=s.index, name=s.name)


def realized_vol(s, n, periods_per_year=252):
    n = _length(n, 2)
    if not periods_per_year > 0:
        raise ValueError("periods_per_year must be positive")
    return log_return(s, 1).rolling(n, min_periods=n).std(ddof=1) * float(np.sqrt(periods_per_year))
