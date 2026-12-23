"""What the rank correlation does not show: the outcome where the signal is high against the
outcome where it is low, and the test of a claim about that difference.

Added beside the standard set (engine/measure.py) for every signal; nothing there changes. The
definitions in words, and how often chance confirms a payoff claim, are in docs/measurements.md.

high and low           the bars in the highest and in the lowest fifth of signal values that hold
                       any bar, by the same fifths as `quintiles` (ties share a fifth). For a
                       signal with two values these are always the two values. Fixed by the
                       signal's ranks on the bars measured; nothing in it can be chosen
high_low               mean, median, spread and tails of the outcome on each side, and the mean
                       without the best 5% of days. `mean_difference`, high minus low, is the
                       statistic of a payoff claim
  90% range            studentised moving-block bootstrap, symmetric: mean difference -+ q * se.
                       The stretch from the first to the last usable bar is cut into units (bars,
                       or sessions on five-minute bars), a unit without a usable bar adding
                       nothing. Blocks of L = max(10, 2 * longest outcome window) units are drawn
                       as in `bootstrap_range`. se is the block standard error of a difference of
                       two means, and q the 90th percentile over resamples of
                       |difference* - difference| / se*. A resample in which a side has no bar
                       counts as infinitely far, so a side that rests on a single spell gets no
                       range (null) and its claim cannot be confirmed
delay                  the same outcome entered 0, 1, 2 and 5 bars later, on the bars that have all
path                   the worst drop and the best gain from the entry price within the window,
                       and what trailing volatility known at the bar implies for each. That is one
                       trailing average under every definition of the outcomes: a plain gauge of
                       how far prices swing, and no yardstick a signal has to beat
smallest_effect        an effect that a test of this many separate windows would confirm about four times in
                       five, or more often where neighbouring values of the signal are unrelated
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .measure import independent_windows, quintile, spearman
from .outcomes import (FIRST_DEFINITION, RETURN_KINDS, OutcomeSpec, _at, baseline_values, outcome_values, return_window,
                       time_units, trailing_volatility)

ADDED = ("claim", "high_low", "delay", "path", "smallest_effect")      # what this module adds to the measurements
SHORTENED = (*ADDED, "size_and_cost")      # shown to four significant figures (the last from engine/sizes.py)
TAIL = 0.05                      # the share of bars in each tail, and of days left out as the best
DELAYS = (0, 1, 2, 5)            # bars
MIN_BLOCK = 10
DETECTABLE = 1.6449 + 0.8416     # standard errors: one-sided 5% (the 90% range), seen four times in five


def high_and_low(signal: np.ndarray, usable: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Which bars are high and which are low, or None when the signal has one value only."""
    fifth = np.full(len(signal), -1, dtype=np.int64)
    fifth[usable] = quintile(signal[usable])
    if not usable.any() or fifth[usable].min() == fifth[usable].max():
        return None
    return fifth == fifth[usable].max(), fifth == fifth[usable].min()


def _difference(high_sum, high_n, low_sum, low_n):
    """The difference of the two means and its standard error, from sums per block (last axis)."""
    nh, nl = high_n.sum(-1, keepdims=True), low_n.sum(-1, keepdims=True)
    mh, ml = high_sum.sum(-1, keepdims=True) / nh, low_sum.sum(-1, keepdims=True) / nl
    parts = (high_sum - mh * high_n) / nh - (low_sum - ml * low_n) / nl
    k = parts.shape[-1]
    return (mh - ml)[..., 0], np.sqrt((parts * parts).sum(-1) * k / (k - 1))


def difference_range(y: np.ndarray, high: np.ndarray, low: np.ndarray, units: np.ndarray, block: int, seed: int,
                     samples: int) -> list[float] | None:
    """The 90% range of mean(y[high]) - mean(y[low]) (see the module text). `units` gives each
    bar's unit, in time order. None with fewer than two blocks, or when one resample in ten or
    more misses a side."""
    either = np.flatnonzero(high | low)
    if not high.any() or not low.any() or samples < 1:
        return None
    first = int(units[either[0]])
    at, count = units[either] - first, int(units[either[-1]]) - first + 1
    if count < 2 * block:
        return None
    y, h, w = y[either], high[either].astype(np.float64), low[either].astype(np.float64)
    sums = np.stack([np.bincount(at, weights=v, minlength=count) for v in (y * h, h, y * w, w)])
    total = np.concatenate((np.zeros((4, 1)), np.cumsum(sums, axis=1)), axis=1)
    blocks = total[:, block:] - total[:, :-block]
    k = math.ceil(count / block)
    nh, nl = h.sum(), w.sum()
    mh, ml = float((y * h).sum() / nh), float((y * w).sum() / nl)
    parts = (blocks[0] - mh * blocks[1]) / nh - (blocks[2] - ml * blocks[3]) / nl
    se = math.sqrt(k * float((parts * parts).mean()))
    if not se > 0.0:
        return None
    starts = np.random.default_rng(seed).integers(0, count - block + 1, size=(samples, k))
    with np.errstate(divide="ignore", invalid="ignore"):
        drawn, drawn_se = _difference(*blocks[:, starts])
        far = np.abs(drawn - (mh - ml)) / drawn_se
    q = float(np.quantile(np.where(np.isfinite(far), far, np.inf), 0.90, method="higher"))
    return [mh - ml - q * se, mh - ml + q * se] if math.isfinite(q) else None


def _side(y: np.ndarray, units: np.ndarray, ends: np.ndarray) -> dict:
    """The shape of the outcome on one side."""
    n, ordered = len(y), np.sort(y)
    k = max(1, round(TAIL * n))
    days, day = np.unique(units, return_inverse=True)
    best = np.argsort(-np.bincount(day, weights=y), kind="stable")[:max(1, round(TAIL * len(days)))]
    rest = y[~np.isin(day, best)]
    return {"bars": n, "separate_windows": independent_windows(units, ends), "mean": float(y.mean()),
            "median": float(np.median(y)), "spread": float(y.std(ddof=1)) if n > 1 else None,
            "lowest_5_percent_mean": float(ordered[:k].mean()), "highest_5_percent_mean": float(ordered[-k:].mean()),
            "mean_without_best_5_percent_of_days": float(rest.mean()) if len(rest) else None}


def _delay(market, spec, outcome, signal, sides, usable, start) -> dict | None:
    """The outcome entered later: the window moved on whole, or for `to_close` a later entry with
    the same exit. An overnight return has one entry, so it has no delay."""
    if spec.window == "overnight":
        return None
    n = len(outcome)
    t = np.arange(start, n)
    later = {}
    for d in DELAYS:
        moved = np.full(len(t), np.nan)
        ok = t + d < n if spec.window != "to_close" else market.clock["to_close"][start:] >= d
        moved[ok] = outcome[t[ok] + d]
        later[d] = moved
    common = usable & np.all([np.isfinite(v) for v in later.values()], axis=0)
    high, low = sides[0] & common, sides[1] & common
    rows = [{"bars_later": d, "rank_correlation": spearman(signal[common], v[common]),
             "mean_difference": float(v[high].mean() - v[low].mean()) if high.any() and low.any() else None}
            for d, v in later.items()]
    return {"bars": int(common.sum()), "entered": rows}


def extremes(market, spec: OutcomeSpec) -> tuple[np.ndarray, np.ndarray]:
    """Per bar: the worst drop (0 or below) and the best gain (0 or above) from the entry price
    within the outcome's window, its exit included. One fund: from the lows and highs of the bars
    held. A pair: from the difference of the two returns at each bar's close, since the lows of
    two funds do not fall at the same moment. A bar without a price adds nothing; a bar without
    an outcome has neither."""
    n = len(market)
    t = np.arange(n)
    outcome = outcome_values(market, spec)
    first = t + 1                                    # the bar entered at its open, and the last one held
    if market.clock is not None and spec.definition != FIRST_DEFINITION:
        first, leave = return_window(market, spec)
        last = leave - 1                            # left at the open of the next one, which the outcome holds
    elif market.clock is not None and spec.window == "overnight":
        last = t                                    # nothing trades between the entry and the exit
    elif market.clock is not None and spec.window == "to_close":
        last = t + market.clock["to_close"]
    else:
        last = t + spec.horizon
    drop, gain = np.minimum(outcome, 0.0), np.maximum(outcome, 0.0)
    pair = spec.kind == "forward_relative_return"

    def ahead(symbol, field, j):
        return _at(market.column(symbol, field), first + j)

    entry = [ahead(s, "open", 0) for s in ([spec.symbol, spec.symbol_b] if pair else [spec.symbol])]
    with np.errstate(divide="ignore", invalid="ignore"):
        for j in range(min(int((last - first).max()), n - 1) + 1):
            held = first + j <= last
            if pair:
                low = high = ahead(spec.symbol, "close", j) / entry[0] - ahead(spec.symbol_b, "close", j) / entry[1]
            else:
                low, high = (ahead(spec.symbol, f, j) / entry[0] - 1.0 for f in ("low", "high"))
            drop = np.where(held & np.isfinite(outcome), np.fmin(drop, low), drop)
            gain = np.where(held & np.isfinite(outcome), np.fmax(gain, high), gain)
    return drop, gain


def _known_volatility(market, symbol: str, spec: OutcomeSpec) -> np.ndarray:
    """What one trailing average of volatility says at each bar (the baseline of forward_volatility
    under the first definition), except that a missing close is carried forward here, so that a fund
    with gaps still has a value: this is a gauge for the path and not an outcome."""
    close = pd.Series(market.column(symbol, "close")).ffill().to_numpy()
    if market.clock is None:
        return trailing_volatility(close)
    volatility = OutcomeSpec("forward_volatility", symbol, spec.horizon, None, spec.window, definition=FIRST_DEFINITION)
    return baseline_values(market, volatility, close)


def _path(market, spec, sides, usable, start, rng) -> dict:
    """The worst drop and best gain on each side beside what volatility implies: the least-squares
    line of each on the trailing volatility known at the bar (of both funds for a pair), fitted over the usable bars measured."""
    known = [_known_volatility(market, s, spec)[start:] for s in (spec.symbol, spec.symbol_b) if s]
    use = usable & np.all([np.isfinite(v) for v in known], axis=0)
    high, low = sides[0] & use, sides[1] & use
    out: dict = {"bars": int(use.sum()), "high": {}, "low": {}, "beyond_volatility": {}}
    design = np.column_stack([np.ones(len(use))] + known)[use]
    enough = high.any() and low.any() and len(design) > design.shape[1]
    for name, values in zip(("worst_drop", "best_gain"), extremes(market, spec)):
        values, implied = values[start:], np.full(len(use), np.nan)
        if enough:
            implied[use] = design @ np.linalg.lstsq(design, values[use], rcond=None)[0]
        for side, mask in (("high", high), ("low", low)):
            out[side][name] = float(values[mask].mean()) if enough else None
            out[side][f"{name}_implied"] = float(implied[mask].mean()) if enough else None
        left = values - implied
        out["beyond_volatility"][name] = float(left[high].mean() - left[low].mean()) if enough else None
        out["beyond_volatility"][f"{name}_range_90"] = rng(left, high, low) if enough else None
    return out


def smallest_effect(windows: float, high: float, low: float, spread: float | None) -> dict:
    """The rank correlation and the difference of means that this many separate windows (in all,
    on the high side and on the low side) would confirm about four times in five or more."""
    enough = min(high, low) >= 2 and windows > 2 and spread is not None
    return {"windows": round(windows, 1),
            "rank_correlation": min(1.0, DETECTABLE / math.sqrt(windows - 1.0)) if enough else None,
            "mean_difference": DETECTABLE * spread * math.sqrt(1.0 / high + 1.0 / low) if enough else None}


def fuller_reply(market, signal: np.ndarray, spec: OutcomeSpec, start: int, windows: float, seed: int, samples: int,
                 held_back: int | None = None) -> dict:
    """The fields in ADDED for `signal` on `market`, over bars `start` onwards. `windows` is the
    standard set's independent_observations. `held_back`: how many bars (sessions on five-minute
    bars) are held back from the finder, whose number alone is used, or None."""
    units, spans = time_units(market, spec, start)
    signal, outcome = np.asarray(signal, dtype=np.float64), outcome_values(market, spec)
    measured, y = signal[start:], outcome[start:]
    usable = np.isfinite(measured) & np.isfinite(y)
    sides = high_and_low(measured, usable)
    out = {"claim": spec.claim, "high_low": None, "delay": None, "path": None, "smallest_effect": None}
    if sides is None:
        return out
    block = max(MIN_BLOCK, 2 * int(spans[usable].max()))

    def rng(values, high, low):
        return difference_range(values, high, low, units, block, seed, samples)

    high, low = (_side(y[m], units[m], (units + spans - 1)[m]) for m in sides)
    out["high_low"] = {"high": high, "low": low, "mean_difference": high["mean"] - low["mean"],
                       "mean_difference_range_90": rng(y, *sides), "block_length": block}
    if spec.kind in RETURN_KINDS:
        out["delay"] = _delay(market, spec, outcome, measured, sides, usable, start)
        out["path"] = _path(market, spec, sides, usable, start, rng)
    spread = float(y[usable].std(ddof=1))
    counts = [float(windows), high["separate_windows"], low["separate_windows"]]
    out["smallest_effect"] = {"your_bars": smallest_effect(*counts, spread)}
    if held_back:
        used = np.flatnonzero(usable)
        share = held_back / float(units[-1] - units[used[0]] + 1)       # as often as since the signal's first bar
        out["smallest_effect"]["held_back_bars"] = smallest_effect(*(c * share for c in counts), spread)
    return out


# ---------- as shown ----------

def _short(value):
    if isinstance(value, dict):
        return {k: _short(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_short(v) for v in value]
    if isinstance(value, float) and math.isfinite(value):
        return float(f"{value:.4g}")
    return value


def displayed(measurements):
    """The measurements as an agent reads them: the fields in SHORTENED to four significant
    figures. The record keeps full precision, and the standard set is shown as it is."""
    if not isinstance(measurements, dict):
        return measurements
    return {k: _short(v) if k in SHORTENED else v for k, v in measurements.items()}
