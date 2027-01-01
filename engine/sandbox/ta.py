"""`ta`: values known at each bar, computed from pandas Series.

Every function looks only at the current bar and bars before it. No window is centred and none
reaches forward, and every length must be a whole number of 1 or more, so a negative length
cannot be used to read ahead. A result is NaN until its window is full.

What each function computes is written once, beside it, in the line given to `_offer`; CATALOGUE
collects those lines by family and `list_universe` shows them to an agent.

Rules every function keeps:

- A missing bar (NaN), a constant series or zero volume gives NaN where the result is then not
  defined, never an error and never infinity. A rolling window with a missing bar in it is not
  full. An average that moves from bar to bar (macd, adx, kama ...) carries on after a gap, and is
  NaN on the missing bar itself.
- A length or a level is always an argument. The first 17 functions kept the defaults they had.
- One argument may be a DataFrame with one column per fund wherever a Series is taken: the
  function is applied to each column, and the result has the same columns. Where several arguments
  are frames, the columns are matched by name; a Series beside a frame is used with every column.
- A function with several results returns a DataFrame with a column for each. Given a frame of
  funds it returns two levels of columns, so that `out["position"]` is a frame of funds again.
- A condition (a state or an event) is True or False on every bar, and False where it is not known,
  as a comparison with NaN is in pandas. It is not NaN, because `~`, `&` and `if` need True or
  False, and NaN counts as true in an `if`.
"""
from __future__ import annotations

import difflib as _difflib
import functools as _functools
import inspect as _inspect
import math as _math

import numpy as np
import pandas as pd

ALL = "all"                      # a window that reaches back to the first bar, where one is allowed
CATALOGUE: dict[str, dict[str, str]] = {}      # {family: {call: what it computes}}
INTRADAY_FAMILY = "sessions of five-minute bars (clock = data.clock())"
__all__: list[str] = []
_FLOAT = np.dtype("float64")      # the type itself: pandas looks a name up anew on every call
_NOT_FUNDS = ("clock", "frame", "level", "values")       # arguments whose DataFrame is not one column per fund to map over


class _BadCall(Exception):
    def __init__(self, reason: str, name: str, call: str):
        super().__init__(f"{name}: {reason.rstrip('.')}. A correct call: {call}")
        self.reason = reason


# plain names, since the name of the exception is what an agent is shown
_BadType = type("TypeError", (_BadCall, TypeError), {})
_BadValue = type("ValueError", (_BadCall, ValueError), {})


def _call_of(fn) -> str:
    """The call as an agent writes it. Some of the first functions have a default length; it is not
    shown, because a length is the caller's to choose."""
    signature = _inspect.signature(fn)
    given = [p.replace(default=p.empty) if p.name == "n" else p for p in signature.parameters.values()]
    return f"{fn.__name__}{signature.replace(parameters=given)}".replace("'", '"')


def _offer(family: str, line: str, same_bars: bool = True):
    """Make a function part of the library: list it under `family`, let it take a DataFrame with a
    column per fund in place of a Series, and have every mistake in a call answered with what was
    wrong and a correct call. same_bars: refuse inputs that do not cover the same bars (the first
    functions let pandas align them, and still do)."""
    def wrap(fn):
        signature, name, call = _inspect.signature(fn), fn.__name__, _call_of(fn)
        CATALOGUE.setdefault(family, {})[call] = line
        __all__.append(name)

        @_functools.wraps(fn)
        def public(*args, **kwargs):
            try:
                given = signature.bind(*args, **kwargs).arguments
                frames = [k for k, v in given.items() if isinstance(v, pd.DataFrame) and k not in _NOT_FUNDS]
                if same_bars:
                    _check_same_bars(given)
                if not frames:
                    return fn(*args, **kwargs)
                return _per_fund(fn, given, frames)
            except (TypeError, ValueError) as e:
                # one function may call another: say what was wrong once, and show the call that was made
                reason = e.reason if isinstance(e, _BadCall) else str(e)[:170]
                raise (_BadType if isinstance(e, TypeError) else _BadValue)(reason, f"ta.{name}", f"ta.{call}") from None
        return public
    return wrap


def _check_same_bars(given: dict) -> None:
    index = None
    for value in given.values():
        if isinstance(value, (pd.Series, pd.DataFrame)):
            if index is None:
                index = value.index
            elif value.index is not index and not value.index.equals(index):
                raise ValueError("the inputs do not cover the same bars; read them all with the same `bars`")


def _per_fund(fn, given: dict, frames: list[str]):
    columns = given[frames[0]].columns
    for k in frames[1:]:
        if set(given[k].columns) != set(columns):
            raise ValueError(f"{frames[0]} and {k} must have the same columns, one per fund")
    if len(columns) == 0:
        raise ValueError(f"{frames[0]} has no columns")
    if not columns.is_unique:
        raise ValueError(f"{frames[0]} names a column twice")
    parts = {c: fn(**{k: v[c] if k in frames else v for k, v in given.items()}) for c in columns}
    if isinstance(parts[columns[0]], pd.DataFrame):
        out = pd.concat(parts, axis=1).swaplevel(axis=1)
        return out[[(part, c) for part in parts[columns[0]].columns for c in columns]]
    return pd.DataFrame(parts, columns=columns)


# names an agent may look for that are not here, with what gives the same number
_ELSEWHERE = {
    "williams_r": 'stochastic(high, low, close, n, 1)["k"] - 100',
    "aroon": "100 * (1 - bars_since_high(high, n + 1) / n), and bars_since_low for the other side",
    "crossover": "crossed_above(a, b)", "crossunder": "crossed_below(a, b)",
    "spread": "a - b", "vol_ratio": "ratio(realized_vol(s, short), realized_vol(s, long))",
    "obv_change": "change(obv(close, volume), n)", "vwma": "vwap(close, volume, n)",
    "volume_ratio": "vs_usual(volume, n)", "kurt": "kurtosis(s, n)", "autocorr": "autocorrelation(s, n, lag)",
}


def __getattr__(name: str):
    if name.startswith("__"):
        raise AttributeError(name)
    if name in _ELSEWHERE:
        raise AttributeError(f"ta has no {name}; the same comes from {_ELSEWHERE[name]}")
    near = _difflib.get_close_matches(name, __all__, n=3, cutoff=0.5)
    raise AttributeError(f"ta has no {name[:40]}" + (f"; the nearest names are {', '.join(near)}" if near else "")
                         + ". list_universe lists every function")


# ---------- the first functions: their results are unchanged, since registered signals use them ----------

def _series(s, name: str = "s") -> pd.Series:
    if not isinstance(s, pd.Series):
        raise TypeError(f"{name} must be a pandas Series, such as data.series(symbol, field), or a frame with a column "
                        "per fund, such as data.frame(field)")
    return s.astype(_FLOAT)


def _length(n, minimum: int = 1) -> int:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < minimum:
        raise ValueError(f"a length must be a whole number of {minimum} or more, not {repr(n)[:20]}")
    return int(n)


def _wilder(s: pd.Series, n: int) -> pd.Series:
    """Wilder's smoothing, as he defined it: the first value is the plain mean of the first n
    inputs, and from then on each value moves 1/n of the way to the new input. NaN until n
    inputs have been seen."""
    x = s.to_numpy()
    have = np.flatnonzero(~np.isnan(x))
    if len(have) < n:
        return pd.Series(np.nan, index=s.index, name=s.name, dtype=_FLOAT)
    start = int(have[n - 1])
    began = x.copy()
    began[:start] = np.nan
    with np.errstate(invalid="ignore"):
        began[start] = x[have[:n]].mean()
    return pd.Series(began, index=s.index, name=s.name).ewm(alpha=1.0 / n, adjust=False).mean()


@_offer("averages and lines", "mean of the last n values", same_bars=False)
def sma(s, n):
    n = _length(n)
    return _series(s).rolling(n, min_periods=n).mean()


@_offer("averages and lines", "exponential average, alpha = 2 / (n + 1), started at the first value", same_bars=False)
def ema(s, n):
    n = _length(n)
    return _series(s).ewm(span=n, adjust=False, min_periods=n).mean()


@_offer("averages and lines", "linearly weighted mean of the last n values, the newest weighted n", same_bars=False)
def wma(s, n):
    n = _length(n)
    s = _series(s)
    out = np.full(len(s), np.nan)
    if len(s) >= n:
        weights = np.arange(1, n + 1, dtype=np.float64)
        windows = np.lib.stride_tricks.sliding_window_view(s.to_numpy(), n)
        out[n - 1:] = windows @ weights / weights.sum()
    return pd.Series(out, index=s.index, name=s.name)


@_offer("volatility", "standard deviation of the last n values", same_bars=False)
def stdev(s, n, ddof=0):
    if ddof not in (0, 1):
        raise ValueError("ddof must be 0 (population) or 1 (sample)")
    n = _length(n, 1 + ddof)
    return _series(s).rolling(n, min_periods=n).std(ddof=ddof)


@_offer("distribution over time", "(s - sma(s, n)) / stdev(s, n)", same_bars=False)
def zscore(s, n):
    n = _length(n, 2)
    s = _series(s)
    sd = stdev(s, n)
    return (s - sma(s, n)) / sd.where(sd > 0)


@_offer("changes", "s - s[n bars ago]", same_bars=False)
def change(s, n=1):
    s = _series(s)
    return s - s.shift(_length(n))


@_offer("changes", "s / s[n bars ago] - 1", same_bars=False)
def roc(s, n=1):
    s = _series(s)
    return s / s.shift(_length(n)) - 1.0


@_offer("changes", "ln(s / s[n bars ago])", same_bars=False)
def log_return(s, n=1):
    s = _series(s)
    return np.log(s / s.shift(_length(n)))


@_offer("bands, channels and oscillators", "Wilder's index: 100 * average gain / (average gain + average loss)", same_bars=False)
def rsi(s, n=14):
    n = _length(n)
    delta = _series(s).diff()
    gain = _wilder(delta.clip(lower=0.0), n)
    loss = _wilder((-delta).clip(lower=0.0), n)
    total = gain + loss
    return 100.0 * gain / total.where(total > 0)


@_offer("bands, channels and oscillators", "highest of the last n values", same_bars=False)
def highest(s, n):
    n = _length(n)
    return _series(s).rolling(n, min_periods=n).max()


@_offer("bands, channels and oscillators", "lowest of the last n values", same_bars=False)
def lowest(s, n):
    n = _length(n)
    return _series(s).rolling(n, min_periods=n).min()


@_offer("volatility", "max(high - low, |high - previous close|, |low - previous close|)", same_bars=False)
def true_range(high, low, close):
    high, low, close = _series(high, "high"), _series(low, "low"), _series(close, "close")
    previous = close.shift(1)
    parts = [high - low, (high - previous).abs(), (low - previous).abs()]
    bars = parts[0].index
    if all(p.index.identical(bars) and not p.attrs and p.flags.allows_duplicate_labels for p in parts):
        largest = pd.Series(np.fmax.reduce([p.to_numpy() for p in parts]), index=bars)
    else:                        # not the same bars, or marked by the caller: pandas lines them up
        largest = pd.concat(parts, axis=1).max(axis=1, skipna=True)
    return largest.where(parts[0].notna())


@_offer("volatility", "Wilder's average of true_range", same_bars=False)
def atr(high, low, close, n=14):
    n = _length(n)
    return _wilder(true_range(high, low, close), n)


@_offer("between funds", "Pearson correlation of the last n pairs", same_bars=False)
def correlation(a, b, n):
    n = _length(n, 2)
    return _series(a, "a").rolling(n, min_periods=n).corr(_series(b, "b"))


@_offer("between funds", "slope of a on b over the last n pairs", same_bars=False)
def beta(a, b, n):
    n = _length(n, 2)
    a, b = _series(a, "a"), _series(b, "b")
    var = b.rolling(n, min_periods=n).var(ddof=1)
    return a.rolling(n, min_periods=n).cov(b, ddof=1) / var.where(var > 0)


@_offer("distribution over time", "share of the previous n values at or below the current one, 0 to 1", same_bars=False)
def percent_rank(s, n):
    n = _length(n)
    s = _series(s)
    x, out = s.to_numpy(), np.full(len(s), np.nan)
    rows = len(x) - n
    if rows > 0:
        if rows > 4 * n:         # a long history: n passes over it, rather than a window for each of its bars
            below = np.zeros(rows, dtype=np.int64)
            for k in range(n):
                below += x[k:k + rows] <= x[n:]
        else:
            windows = np.lib.stride_tricks.sliding_window_view(x, n + 1)
            below = np.count_nonzero(windows[:, :-1] <= windows[:, -1:], axis=1)
        missing = np.concatenate(([0], np.cumsum(np.isnan(x))))          # before each bar, so that a window's are a difference
        out[n:] = np.where(missing[n + 1:] > missing[:rows], np.nan, below / n)
    return pd.Series(out, index=s.index, name=s.name)


@_offer("volatility", "sample standard deviation of the last n one-bar log returns, times sqrt(periods_per_year)", same_bars=False)
def realized_vol(s, n, periods_per_year=252):
    n = _length(n, 2)
    if not periods_per_year > 0:
        raise ValueError("periods_per_year must be positive")
    return log_return(s, 1).rolling(n, min_periods=n).std(ddof=1) * float(np.sqrt(periods_per_year))


# ---------- shared pieces of the functions below ----------

_CHUNK = 1_000_000               # values a window function holds at once, so a long history stays in memory


def _num(s, name: str = "s") -> pd.Series:
    """The input as numbers, with an infinite value treated as missing."""
    s = _series(s, name)
    return s.where(np.isfinite(s)) if np.isinf(s.to_numpy()).any() else s


def _like(values, s: pd.Series) -> pd.Series:
    return pd.Series(np.asarray(values, dtype=np.float64), index=s.index, name=s.name)


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b != 0, a / b, np.nan)


def _over(a, b):
    """a / b on the same bars, NaN where b is 0 or either is missing."""
    if isinstance(b, pd.DataFrame):
        return a / b.where(b != 0)
    like = a if isinstance(a, pd.Series) else b
    return pd.Series(_ratio(np.asarray(a, np.float64), np.asarray(b, np.float64)), index=like.index, name=like.name)


def _spread(values, n: int, ddof: int = 0):
    """Rolling standard deviation, exactly 0 for a window of equal values. The running sums behind
    pandas' own leave a trace of what came before the window there, and dividing by it gives noise."""
    x = values.to_numpy()
    bar = np.arange(len(x)).reshape((-1,) + (1,) * (x.ndim - 1))
    new = np.ones(x.shape, dtype=bool)
    new[1:] = x[1:] != x[:-1]
    began = np.maximum.accumulate(np.where(new, bar, 0), axis=0) if len(x) else bar      # of the run of equal values
    return values.rolling(n, min_periods=n).std(ddof=ddof).mask(bar - began >= n - 1, 0.0)


def _positive(value, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) \
            or not _math.isfinite(value) or value <= 0:
        raise ValueError(f"{what} must be a number above 0, not {repr(value)[:20]}")
    return float(value)


def _all_or_length(n, s: pd.Series):
    """(window, all?) of a length that may also be "all": every bar from the first."""
    return (max(len(s), 1), True) if isinstance(n, str) and n == ALL else (_length(n), False)


def _windowed(s: pd.Series, n: int, fn) -> pd.Series:
    """fn(the windows as rows) for every full window without a missing value, NaN elsewhere."""
    x, out = s.to_numpy(), np.full(len(s), np.nan)
    if len(x) >= n:
        rows = np.lib.stride_tricks.sliding_window_view(x, n)
        step = max(1, _CHUNK // n)
        with np.errstate(all="ignore"):
            for i in range(0, len(rows), step):
                out[n - 1 + i:n - 1 + i + step][:] = fn(rows[i:i + step])
        full = s.notna().rolling(n, min_periods=n).sum().to_numpy() == n
        out[~(full & np.isfinite(out))] = np.nan
    return _like(out, s)


def _state(x, name: str = "state") -> np.ndarray:
    """A condition as True or False per bar: False where it is not known."""
    if not isinstance(x, pd.Series):
        raise TypeError(f"{name} must be a condition for every bar, such as s > 0")
    if x.dtype == bool:
        return x.to_numpy()
    v = pd.to_numeric(x, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    if not (np.isnan(v) | (v == 0) | (v == 1)).all():
        raise ValueError(f"{name} must be a condition, True or False (or 1 or 0) on every bar, such as s > 0")
    return v == 1


def _level(x, like: pd.Series, name: str = "b"):
    """The other side of a comparison: a number or a Series."""
    if isinstance(x, pd.Series):
        return _num(x, name)
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a Series or a number")
    return pd.Series(float(x), index=like.index)


def _funds(frame, name: str = "frame") -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.shape[1] < 2:
        raise TypeError(f'{name} must be a DataFrame with one column for each of two or more funds, such as '
                        'data.frame("close")')
    frame = frame.astype(_FLOAT)
    return frame.where(np.isfinite(frame))


def _band(s: pd.Series, middle: pd.Series, lower: pd.Series, upper: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({"lower": lower, "middle": middle, "upper": upper, "position": _over(s - lower, upper - lower)})


def _last_true(state: np.ndarray) -> np.ndarray:
    """Position of the latest True at or before each bar, -1 before the first."""
    return np.maximum.accumulate(np.where(state, np.arange(len(state)), -1)) if len(state) else np.empty(0, int)


# ---------- averages and lines ----------

@_offer("averages and lines", "columns macd = ema(s, fast) - ema(s, slow), signal = ema(macd, signal), "
        "histogram = macd - signal")
def macd(s, fast, slow, signal):
    s = _num(s)
    if _length(fast) >= _length(slow):
        raise ValueError("fast must be a shorter length than slow")
    line = (ema(s, fast) - ema(s, slow)).where(s.notna())
    average = ema(line, signal).where(s.notna())
    return pd.DataFrame({"macd": line, "signal": average, "histogram": line - average})


@_offer("averages and lines", "columns value, slope (per bar) and r2 of the least-squares line through the last n "
        "values; value is the line at the current bar")
def linreg(s, n):
    s, n = _num(s), _length(n, 2)
    x = np.arange(n) - (n - 1) / 2.0
    total = float(x @ x)
    slope = np.full(len(s), np.nan)
    if len(s) >= n:
        slope[n - 1:] = np.convolve(s.to_numpy(), x[::-1], mode="valid") / total
    slope = _like(slope, s)
    spread = _spread(s, n)
    return pd.DataFrame({"value": sma(s, n) + slope * (n - 1) / 2.0, "slope": slope,
                         "r2": (slope ** 2 * total / (n * spread.where(spread > 0) ** 2)).clip(upper=1.0)})


@_offer("averages and lines", "Kaufman's adaptive average: moves each bar by c * (s - itself), with sqrt(c) between "
        "2 / (slow + 1) and 2 / (fast + 1) in proportion to efficiency(s, n)")
def kama(s, n, fast, slow):
    s = _num(s)
    if _length(fast) >= _length(slow):
        raise ValueError("fast must be a shorter length than slow")
    low, high = 2.0 / (slow + 1), 2.0 / (fast + 1)
    path = s.diff().abs().rolling(_length(n), min_periods=n).sum()
    share = _over((s - s.shift(n)).abs(), path).where(path != 0, 0.0)       # no movement counts as 0
    rate = (share * (high - low) + low) ** 2
    out, value = [], None
    for x, c in zip(s.tolist(), rate.tolist()):
        if c != c or x != x:
            out.append(_math.nan)
            continue
        value = x if value is None else value + c * (x - value)
        out.append(value)
    return _like(out, s)


@_offer("averages and lines", "double exponential average: 2 * ema(s, n) - ema(ema(s, n), n)")
def dema(s, n):
    s = _num(s)
    once = ema(s, n).where(s.notna())
    return (2.0 * once - ema(once, n)).where(s.notna())


@_offer("averages and lines", "(s - line) / standard deviation of the last n one-bar changes of s")
def distance(s, line, n):
    s = _num(s)
    return _over(s - _level(line, s, "line"), _spread(s.diff(), _length(n, 2)))


# ---------- bands, channels and oscillators ----------

@_offer("bands, channels and oscillators", "columns lower, middle, upper, position: middle = sma(s, n), the bands "
        "width * stdev(s, n) away; position 0 at the lower band, 1 at the upper")
def bollinger(s, n, width):
    s = _num(s)
    middle, reach = sma(s, n), _positive(width, "width") * _spread(s, _length(n, 2))
    return _band(s, middle, middle - reach, middle + reach)


@_offer("bands, channels and oscillators", "the same columns: middle = ema(close, n), the bands "
        "width * atr(high, low, close, n) away")
def keltner(high, low, close, n, width):
    close = _num(close, "close")
    middle = ema(close, n).where(close.notna())
    reach = _positive(width, "width") * atr(_num(high, "high"), _num(low, "low"), close, n)
    return _band(close, middle, middle - reach, middle + reach)


@_offer("bands, channels and oscillators", "the same columns: upper = highest high and lower = lowest low of the last "
        "n bars, middle halfway; position is that of the close")
def donchian(high, low, close, n):
    close, upper, lower = _num(close, "close"), highest(_num(high, "high"), n), lowest(_num(low, "low"), n)
    return _band(close, (upper + lower) / 2.0, lower, upper)


@_offer("bands, channels and oscillators", "columns k = 100 * donchian position, d = sma(k, smooth)")
def stochastic(high, low, close, n, smooth):
    k = 100.0 * donchian(high, low, close, n)["position"]
    return pd.DataFrame({"k": k, "d": sma(k, smooth)})


@_offer("bands, channels and oscillators", "(p - sma(p, n)) / (0.015 * mean absolute distance of the last n p from "
        "their mean), p = (high + low + close) / 3")
def cci(high, low, close, n):
    p, n = (_num(high, "high") + _num(low, "low") + _num(close, "close")) / 3.0, _length(n, 2)
    away = _windowed(p, n, lambda w: np.abs(w - w.mean(axis=1, keepdims=True)).mean(axis=1))
    return _over(p - sma(p, n), 0.015 * away.where(highest(p, n) > lowest(p, n)))


@_offer("bands, channels and oscillators", "Wilder's directional index: columns plus and minus (the smoothed up and "
        "down moves as a percentage of the true range) and adx (Wilder's average of 100 * |plus - minus| / (plus + minus))")
def adx(high, low, close, n):
    high, low, close, n = _num(high, "high"), _num(low, "low"), _num(close, "close"), _length(n)
    h, l, c = high.to_numpy(), low.to_numpy(), close.to_numpy()
    up, down, spans = (np.full(len(h), np.nan) for _ in range(3))
    up[1:], down[1:] = h[1:] - h[:-1], l[:-1] - l[1:]
    spans[1:] = np.maximum(h[1:], c[:-1]) - np.minimum(l[1:], c[:-1])       # the true range
    known = np.isfinite(up) & np.isfinite(down) & np.isfinite(spans)

    def smooth(x):
        return _wilder(pd.Series(np.where(known, x, np.nan)), n).to_numpy()

    span = smooth(spans)
    plus = 100.0 * _ratio(smooth(np.where((up > down) & (up > 0), up, 0.0)), span)
    minus = 100.0 * _ratio(smooth(np.where((down > up) & (down > 0), down, 0.0)), span)
    index = smooth(100.0 * _ratio(np.abs(plus - minus), plus + minus))
    return pd.DataFrame({k: np.where(known, v, np.nan) for k, v in (("adx", index), ("plus", plus), ("minus", minus))},
                        index=high.index)


@_offer("bands, channels and oscillators", "|s - s[n bars ago]| / sum of the last n absolute one-bar changes, 0 to 1")
def efficiency(s, n):
    s, n = _num(s), _length(n)
    path = s.diff().abs().rolling(n, min_periods=n).sum()
    return _over((s - s.shift(n)).abs(), path.where(highest(s, n + 1) > lowest(s, n + 1))).clip(upper=1.0)


# ---------- volatility ----------

RANGE_METHODS = ("parkinson", "garman_klass", "yang_zhang")


@_offer("volatility", 'volatility per bar from the last n bars\' prices; method "parkinson" (high, low), '
        '"garman_klass" (all four) or "yang_zhang" (all four and the previous close)')
def range_vol(open, high, low, close, n, method):
    if method not in RANGE_METHODS:
        raise ValueError(f"method must be one of {', '.join(RANGE_METHODS)}")
    prices = [_num(v, k) for v, k in ((open, "open"), (high, "high"), (low, "low"), (close, "close"))]
    o, h, l, c = (np.log(p.where(p > 0)) for p in prices)
    n = _length(n, 2 if method == "yang_zhang" else 1)

    def mean(x):
        return x.rolling(n, min_periods=n).mean()

    if method == "parkinson":
        variance = mean((h - l) ** 2) / (4.0 * _math.log(2.0))
    elif method == "garman_klass":
        variance = mean(0.5 * (h - l) ** 2 - (2.0 * _math.log(2.0) - 1.0) * (c - o) ** 2)
    else:
        k = 0.34 / (1.34 + (n + 1) / (n - 1))
        overnight, within = _spread(o - c.shift(1), n, 1) ** 2, _spread(c - o, n, 1) ** 2
        variance = overnight + k * within + (1.0 - k) * mean((h - c) * (h - o) + (l - c) * (l - o))
    return np.sqrt(variance.where(variance > 0))


@_offer("volatility", "square root of the exponential average (alpha = 2 / (n + 1)) of squared one-bar log returns; "
        "per bar")
def ewm_vol(s, n):
    s = _num(s)
    r = np.log(_over(s, s.shift(1)).where(lambda x: x > 0))
    v = ema(r ** 2, n).where(r.notna())
    return np.sqrt(v.where(v > 0))


@_offer("volatility", "columns down and up: root mean square of the last n one-bar log returns with rises (for down) "
        "or falls (for up) counted as 0; per bar")
def semivol(s, n):
    s, n = _num(s), _length(n)
    r = np.log(_over(s, s.shift(1)).where(lambda x: x > 0))
    moved = highest(r.abs(), n) > 0
    return pd.DataFrame({k: np.sqrt(sma(part ** 2, n)).where(moved)
                         for k, part in (("down", r.clip(upper=0.0)), ("up", r.clip(lower=0.0)))})


# ---------- the shape of a bar, and a value against its usual level ----------

@_offer("shape of a bar", "columns body = (close - open) / range, upper_wick and lower_wick (share of the range beyond "
        "the body), close_place (0 at the low, 1 at the high), gap = open / previous close - 1, inside and outside "
        "(1 or 0: within, or beyond on both sides, the previous bar's high and low); range = high - low")
def bar_shape(open, high, low, close):
    o, h, l, c = _num(open, "open"), _num(high, "high"), _num(low, "low"), _num(close, "close")
    span, before_h, before_l = h - l, h.shift(1), l.shift(1)
    known = h.notna() & l.notna() & before_h.notna() & before_l.notna()
    top, bottom = o.where(o >= c, c).where(o.notna()), o.where(o <= c, c).where(o.notna())
    return pd.DataFrame({
        "body": _over(c - o, span), "upper_wick": _over(h - top, span), "lower_wick": _over(bottom - l, span),
        "close_place": _over(c - l, span), "gap": _over(o, c.shift(1)) - 1.0,
        "inside": ((h <= before_h) & (l >= before_l)).astype("float64").where(known),
        "outside": ((h > before_h) & (l < before_l)).astype("float64").where(known)})


@_offer("shape of a bar", "s / mean of the previous n values, for any s, such as high - low or volume")
def vs_usual(s, n):
    s = _num(s)
    return _over(s, sma(s, n).shift(1))


# ---------- volume ----------

@_offer("volume", "running total since the first bar of volume, added on a bar that closes above the last known close "
        "and taken away on one that closes below")
def obv(close, volume):
    close, volume = _num(close, "close"), _num(volume, "volume")
    step = np.sign(close.ffill().diff()).fillna(0.0) * volume
    return step.fillna(0.0).cumsum().where(close.notna() & volume.notna())


@_offer("volume", "sum over n bars of volume * (2 * close - high - low) / (high - low), over the sum of volume: -1 to "
        "1; a bar whose high is its low adds 0")
def money_flow(high, low, close, volume, n):
    h, l, c, v = _num(high, "high"), _num(low, "low"), _num(close, "close"), _num(volume, "volume")
    span = (h - l).to_numpy()
    place = np.where(span == 0, 0.0, _ratio((2.0 * c - h - l).to_numpy(), span))
    total = sma(v, n).where((highest(v, n) > 0) & (highest(_like(span, v), n) > 0))
    return _over(sma(v * np.where(c.notna(), place, np.nan), n), total)


@_offer("volume", "sum of price * volume over the last n bars / sum of volume")
def vwap(price, volume, n):
    price, volume = _num(price, "price"), _num(volume, "volume")
    return _over(sma(price * volume, n), sma(volume.where(price.notna()), n).where(highest(volume, n) > 0))


@_offer("volume", "mean over the last n bars of |one-bar return| per million units of volume")
def price_impact(close, volume, n):
    close, volume = _num(close, "close"), _num(volume, "volume")
    return sma(_over((_over(close, close.shift(1)) - 1.0).abs() * 1e6, volume), n)


# ---------- between funds ----------

@_offer("between funds", "a / b, NaN where b is 0")
def ratio(a, b):
    a = _num(a, "a")
    return _over(a, _level(b, a))


@_offer("between funds", "a minus its least-squares fit on b (with a constant) over the last n pairs, at the current bar")
def residual(a, b, n):
    a, b, n = _num(a, "a"), _num(b, "b"), _length(n, 3)
    both = a.notna() & b.notna()
    a, b = a.where(both), b.where(both)
    return (a - sma(a, n)) - beta(a, b, n).where(_spread(b, n) > 0) * (b - sma(b, n))


@_offer("between funds", "each fund's place among the funds with a value on that bar: 0 the lowest, 1 the highest")
def rank_across(frame):
    frame = _funds(frame)
    count = frame.notna().sum(axis=1)
    return (frame.rank(axis=1) - 1.0).div((count - 1).where(count > 1), axis=0)


@_offer("between funds", "share of the funds with a value whose value is above level (a number, a Series, or a frame "
        "with a level per fund)")
def share_above(frame, level):
    frame = _funds(frame)
    if isinstance(level, pd.DataFrame):
        if set(level.columns) != set(frame.columns):
            raise ValueError("level must have the same columns as frame")
        level = level[frame.columns].astype("float64")
        known, above = frame.notna() & level.notna(), frame > level
    else:
        level = _level(level, frame.iloc[:, 0], "level")
        known, above = frame.notna().mul(level.notna(), axis=0), frame.gt(level, axis=0)
    count = known.sum(axis=1)
    return (above & known).sum(axis=1) / count.where(count > 0)


@_offer("between funds", "mean Pearson correlation of the last n pairs, over every two funds with a full window")
def average_correlation(frame, n):
    frame, n = _funds(frame), _length(n, 2)
    x = frame.to_numpy()
    first = [c[np.isfinite(c)][:1] for c in x.T]                     # takes the level out before squaring
    x = x - np.array([f[0] if len(f) else 0.0 for f in first])

    def rolling(v):
        return pd.DataFrame(v).rolling(n, min_periods=n)

    first_of, second_of = np.triu_indices(x.shape[1], 1)
    total, count = np.zeros(len(x)), np.zeros(len(x))
    step = max(1, _CHUNK // max(len(x), 1))                          # pairs worked on at once
    for k in range(0, len(first_of), step):
        a, b = x[:, first_of[k:k + step]], x[:, second_of[k:k + step]]
        both = np.isfinite(a) & np.isfinite(b)
        a, b = np.where(both, a, np.nan), np.where(both, b, np.nan)
        with np.errstate(all="ignore"):
            scale = _spread(pd.DataFrame(a), n).to_numpy() * _spread(pd.DataFrame(b), n).to_numpy()
            shared = rolling(a * b).mean().to_numpy() - rolling(a).mean().to_numpy() * rolling(b).mean().to_numpy()
            r = np.clip(np.where(scale > 0, shared / scale, np.nan), -1.0, 1.0)
        total += np.nansum(r, axis=1)
        count += np.isfinite(r).sum(axis=1)
    return pd.Series(np.where(count > 0, total / np.maximum(count, 1), np.nan), index=frame.index)


@_offer("between funds", "standard deviation across the funds with a value on that bar")
def dispersion(frame):
    frame = _funds(frame)
    return frame.std(axis=1, ddof=0).where(frame.notna().sum(axis=1) > 1)


# ---------- the shape of a distribution over time ----------

def _standard_moment(w: np.ndarray, power: int) -> np.ndarray:
    away = w - w.mean(axis=1, keepdims=True)
    flat = w.max(axis=1) == w.min(axis=1)
    return np.where(flat, np.nan, (away ** power).mean(axis=1) / (away ** 2).mean(axis=1) ** (power / 2.0))


@_offer("distribution over time", "skewness of the last n values: mean cubed distance from the mean / stdev cubed")
def skew(s, n):
    return _windowed(_num(s), _length(n, 3), lambda w: _standard_moment(w, 3))


@_offer("distribution over time", "excess kurtosis of the last n values: mean fourth power of the distance from the "
        "mean / stdev to the fourth, minus 3")
def kurtosis(s, n):
    return _windowed(_num(s), _length(n, 4), lambda w: _standard_moment(w, 4) - 3.0)


@_offer("distribution over time", "correlation of the last n values with those lag bars before them")
def autocorrelation(s, n, lag):
    s, n, lag = _num(s), _length(n, 2), _length(lag)
    moves = _spread(s, n) > 0
    return correlation(s, s.shift(lag), n).clip(-1.0, 1.0).where(moves & moves.shift(lag, fill_value=False))


@_offer("distribution over time", 's / highest of the last n values - 1; n may be "all": since the first bar')
def drawdown(s, n):
    s = _num(s)
    n, whole = _all_or_length(n, s)
    return _over(s, s.cummax() if whole else highest(s, n)) - 1.0


def _since_extreme(s: pd.Series, n, high: bool) -> pd.Series:
    n, whole = _all_or_length(n, s)
    if whole:
        at = _last_true((s == (s.cummax() if high else s.cummin())).to_numpy())
        return _like(np.where(at >= 0, np.arange(len(s)) - at, np.nan), s).where(s.notna())
    return _windowed(s, n, lambda w: (w[:, ::-1].argmax(axis=1) if high else w[:, ::-1].argmin(axis=1)))


@_offer("distribution over time", 'bars since the highest of the last n values (0: this bar; the latest of equals); n '
        'may be "all"')
def bars_since_high(s, n):
    return _since_extreme(_num(s), n, True)


@_offer("distribution over time", "the same for the lowest")
def bars_since_low(s, n):
    return _since_extreme(_num(s), n, False)


# ---------- events and states ----------

def _flags(values, like: pd.Series) -> pd.Series:
    return pd.Series(np.asarray(values, dtype=bool), index=like.index)


@_offer("events and states", "True on the bar where a goes from at or below b to above it; b may be a number")
def crossed_above(a, b):
    a = _num(a, "a")
    b = _level(b, a)
    return _flags((a > b) & (a.shift(1) <= b.shift(1)), a)


@_offer("events and states", "the same from at or above b to below it")
def crossed_below(a, b):
    a = _num(a, "a")
    b = _level(b, a)
    return _flags((a < b) & (a.shift(1) >= b.shift(1)), a)


@_offer("events and states", "True on the first bar of each stretch on which state is True")
def became_true(state):
    now = _state(state)
    before = np.concatenate(([True], now[:-1])) if len(now) else now
    return _flags(now & ~before, state)


@_offer("events and states", "bars since state was last True (0: this bar)")
def bars_since(state):
    at = _last_true(_state(state))
    return _like(np.where(at >= 0, np.arange(len(at)) - at, np.nan), state)


@_offer("events and states", "bars state has been True without a break, counting this one; 0 when it is not")
def bars_true(state):
    now = _state(state)
    return _like(np.arange(len(now)) - _last_true(~now), state)


@_offer("events and states", "the value s had on the last bar on which state was True")
def value_when(s, state):
    s, at = _num(s), _last_true(_state(state))
    return _like(np.where(at >= 0, s.to_numpy()[np.maximum(at, 0)], np.nan), s)


@_offer("events and states", "how many of the last n bars state was True")
def count_true(state, n):
    return sma(_like(_state(state), state), n).mul(n).round()


@_offer("events and states", "a state that becomes True when on is True and stays so until off is True; off wins when "
        "both are")
def latch(on, off):
    last_on, last_off = _last_true(_state(on, "on")), _last_true(_state(off, "off"))
    return _flags(last_on > last_off, on)


# ---------- putting pieces together ----------

@_offer("putting pieces together", "s where state is True, NaN elsewhere")
def only_while(s, state):
    s = _num(s)
    return s.where(_state(state))


@_offer("putting pieces together", "a where state is True, b elsewhere; either may be a number")
def choose(state, a, b):
    return _like(np.where(_state(state), _level(a, state, "a"), _level(b, state, "b")), state)


@_offer("putting pieces together", "the last known value, for at most n bars after it")
def hold(s, n):
    return _num(s).ffill(limit=_length(n))


SCALES = {"zscore": lambda v, n: _over(v - sma(v, n), _spread(v, _length(n, 2))), "rank": percent_rank}


@_offer("putting pieces together", 'mean of several values (a list of Series, or of frames of funds) after each is put '
        'on one scale: "zscore" = zscore(value, n), "rank" = percent_rank(value, n)')
def combine(values, n, scale):
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {', '.join(SCALES)}")
    if isinstance(values, dict):
        values = list(values.values())
    if not isinstance(values, (list, tuple)) or len(values) < 2:
        raise TypeError("values must be a list of two or more Series, or of frames of funds")
    _check_same_bars(dict(enumerate(values)))
    if isinstance(values[0], pd.DataFrame) and not all(
            isinstance(v, pd.DataFrame) and set(v.columns) == set(values[0].columns) for v in values):
        raise ValueError("frames in values must have the same columns, one per fund")
    clean = [v.where(np.isfinite(v)) if isinstance(v, pd.DataFrame) else _num(v, "each of values") for v in values]
    return sum(SCALES[scale](v, n) for v in clean) / len(clean)


# ---------- five-minute bars ----------
#
# The bars are laid out as a table with a row per session and a column per place in the session, from
# `session` and `bars_since_open` of data.clock(). Early closes leave the end of a row empty, a
# holiday is no row at all, and a bar without a trade is NaN in its place. A session whose first
# bar is not in the data (a history cut inside a session) has no known open, so nothing since the
# open is given for it.

class _Sessions:
    def __init__(self, clock, index: pd.Index):
        if not isinstance(clock, pd.DataFrame) or not {"session", "bars_since_open"} <= set(clock.columns):
            raise TypeError("clock must be data.clock(), which five-minute bars have")
        if not clock.index.equals(index):
            raise ValueError("clock must cover the same bars as the values; read both with the same `bars`")
        session = clock["session"].to_numpy()
        self.place = clock["bars_since_open"].to_numpy(dtype=np.int64) - 1
        self.row = np.cumsum(np.concatenate(([False], session[1:] != session[:-1]))) if len(session) else self.place
        self.shape = (int(self.row[-1]) + 1, int(self.place.max()) + 1) if len(session) else (0, 0)
        self.whole = np.ones(self.shape[0], dtype=bool)                  # is the session's first bar here?
        if len(session):
            self.whole[0] = self.place[0] == 0

    def table(self, s: pd.Series) -> np.ndarray:
        out = np.full(self.shape, np.nan)
        out[self.row, self.place] = s.to_numpy()
        return out

    def series(self, table: np.ndarray, like: pd.Series) -> pd.Series:
        return _like(table[self.row, self.place], like)


SO_FAR = {
    "first": lambda t: _carried(t, first=True), "last": lambda t: _carried(t, first=False),
    "highest": lambda t: np.fmax.accumulate(t, axis=1), "lowest": lambda t: np.fmin.accumulate(t, axis=1),
    "sum": lambda t: np.where(_seen(t) > 0, np.nancumsum(t, axis=1), np.nan),
    "mean": lambda t: np.where(_seen(t) > 0, np.nancumsum(t, axis=1) / np.maximum(_seen(t), 1), np.nan),
    "count": lambda t: _seen(t).astype(np.float64),
}


def _seen(t: np.ndarray) -> np.ndarray:
    return np.isfinite(t).cumsum(axis=1)


def _carried(t: np.ndarray, first: bool) -> np.ndarray:
    """Along each session: its first value once there is one, or its latest so far."""
    known = np.isfinite(t)
    if first:
        at = np.where(known.any(axis=1), known.argmax(axis=1), 0)
        return np.where(_seen(t) > 0, t[np.arange(len(t)), at][:, None], np.nan)
    at = np.maximum.accumulate(np.where(known, np.arange(t.shape[1]), 0), axis=1)
    return np.where(_seen(t) > 0, np.take_along_axis(t, at, axis=1), np.nan)


@_offer(INTRADAY_FAMILY, 'how is "first", "last", "highest", "lowest", "sum", "mean" or "count", over the bars of one '
        "session that have a value: with back = 0 this session so far, with back = 1 the whole session before, and so on")
def session(s, clock, how, back):
    s = _num(s)
    if how not in SO_FAR:
        raise ValueError(f"how must be one of {', '.join(SO_FAR)}")
    back = _length(back, 0) if not isinstance(back, bool) else _length(back)
    at = _Sessions(clock, s.index)
    if not at.shape[0]:
        return s
    table = SO_FAR[how](at.table(s))
    table[~at.whole] = np.nan
    if back:
        done = np.full(at.shape[0], np.nan)
        done[back:] = table[:-back, -1]
        table = np.repeat(done[:, None], at.shape[1], axis=1)
    return at.series(table, s)


@_offer(INTRADAY_FAMILY, "how as for session, over bars first to last of this session, counted from 1 at the open; NaN "
        "until bar last has ended")
def session_part(s, clock, how, first, last):
    s, first, last = _num(s), _length(first), _length(last)
    if how not in SO_FAR:
        raise ValueError(f"how must be one of {', '.join(SO_FAR)}")
    if first > last:
        raise ValueError(f"first must not come after last; {first} and {last} were given")
    at = _Sessions(clock, s.index)
    out = np.full(at.shape, np.nan)
    if last <= at.shape[1]:
        out[:, last - 1:] = SO_FAR[how](at.table(s)[:, first - 1:last])[:, -1:]
        if at.place[0] >= first:                       # the history begins after the stretch does
            out[0] = np.nan
    return at.series(out, s)


@_offer(INTRADAY_FAMILY, "sum of price * volume since the open / sum of volume since the open")
def session_vwap(price, volume, clock):
    price, volume = _num(price, "price"), _num(volume, "volume")
    traded = session(price * volume, clock, "sum", 0)
    return _over(traded, session(volume.where(price.notna()), clock, "sum", 0))


@_offer(INTRADAY_FAMILY, "columns usual = mean of s at this time of day over the previous n sessions (at least half of "
        "them must have a value), ratio = s / usual, zscore = (s - usual) / their standard deviation")
def same_time(s, clock, n):
    s, n = _num(s), _length(n, 2)
    at = _Sessions(clock, s.index)
    if not at.shape[0]:
        return pd.DataFrame({"usual": s, "ratio": s, "zscore": s})
    table, sessions = at.table(s), at.shape[0]
    count, total, away = np.zeros(at.shape), np.zeros(at.shape), np.zeros(at.shape)
    for k in range(1, min(n, sessions - 1) + 1):                     # the session k before each
        there = np.isfinite(table[:-k])
        count[k:] += there
        total[k:] += np.where(there, table[:-k], 0.0)
    count[np.arange(sessions) < n] = 0                               # n earlier sessions must exist
    usual = _ratio(total, np.where(count >= max(2, (n + 1) // 2), count, 0.0))
    for k in range(1, min(n, sessions - 1) + 1):
        away[k:] += np.where(np.isfinite(table[:-k]), (table[:-k] - usual[k:]) ** 2, 0.0)
    # the mean of equal values may miss them by a rounding error; that is no spread
    spread = np.sqrt(_ratio(away, count))
    spread = np.where(spread > 1e-12 * np.abs(usual), spread, 0.0)
    ratio, score = _ratio(table, usual), _ratio(table - usual, spread)
    return pd.DataFrame({k: at.series(v, s) for k, v in (("usual", usual), ("ratio", ratio), ("zscore", score))})


# the families in the order an agent reads them
_ORDER = ("changes", "averages and lines", "bands, channels and oscillators", "volatility", "shape of a bar", "volume",
          "between funds", "distribution over time", "events and states", "putting pieces together", INTRADAY_FAMILY)
CATALOGUE = {family: CATALOGUE[family] for family in _ORDER}
