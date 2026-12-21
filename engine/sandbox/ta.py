"""`ta`: backward-looking indicators on pandas Series, modelled on Pine Script's `ta` library.

Every function looks only at the current bar and bars before it. No window is centred and none
reaches forward, and every length must be a whole number of 1 or more, so a negative length
cannot be used to read ahead. A result is NaN until its window is full.

    sma(s, n)            mean of the last n values
    ema(s, n)            exponential average, alpha = 2 / (n + 1), started at the first value
    wma(s, n)            linearly weighted mean of the last n values, the newest weighted n
    stdev(s, n, ddof=0)  standard deviation of the last n values (population by default, as in Pine)
    zscore(s, n)         (s - sma(s, n)) / stdev(s, n)
    change(s, n=1)       s - s[n bars ago]
    roc(s, n=1)          s / s[n bars ago] - 1, as a fraction
    log_return(s, n=1)   ln(s / s[n bars ago])
    rsi(s, n=14)         Wilder's relative strength index, 0 to 100
    highest(s, n)        highest of the last n values
    lowest(s, n)         lowest of the last n values
    true_range(high, low, close)   max(high - low, |high - previous close|, |low - previous close|)
    atr(high, low, close, n=14)    Wilder's average of the true range
    correlation(a, b, n) Pearson correlation of the last n pairs
    beta(a, b, n)        slope of a on b over the last n pairs: cov(a, b) / var(b)
    percent_rank(s, n)   share of the previous n values that are at or below the current one, 0 to 1
    realized_vol(s, n, periods_per_year=252)
                         annualised sample standard deviation of the last n one-bar log returns of s
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "sma", "ema", "wma", "stdev", "zscore", "change", "roc", "log_return", "rsi", "highest", "lowest",
    "true_range", "atr", "correlation", "beta", "percent_rank", "realized_vol",
]


def _series(s, name: str = "s") -> pd.Series:
    if not isinstance(s, pd.Series):
        raise TypeError(f"{name} must be a pandas Series, such as data.series(symbol, field)")
    return s.astype("float64")


def _length(n, minimum: int = 1) -> int:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < minimum:
        raise ValueError(f"a length must be a whole number of {minimum} or more")
    return int(n)


def _wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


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
