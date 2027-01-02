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
delay                  the same outcome entered later and left at the same moment: at the next open after
                       the signal's bar and 1, 2 and 5 opens after that, and at the open an order
                       placed by hand gets. The entries are the engine's and the same for everyone, so
                       they are no trials. An entry that fewer than half of the usable bars can still
                       make before the exit has no result; the others are measured on the bars that
                       have them all. `needs_fast_action`: see `_fast_only`. Under definitions 1 and 2
                       the whole window moved, exit included (`_moved_whole`)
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

from .groups import daily_terms
from .measure import independent_windows, quintile, session_bootstrap_range, spearman
from .outcomes import (FIRST_DEFINITION, FIXED_EXIT, RETURN_KINDS, OutcomeSpec, _at, baseline_values, outcome_values, return_window,
                       time_units, trailing_volatility)
from .sandbox import fills

ADDED = ("claim", "high_low", "delay", "path", "smallest_effect")      # what this module adds to the measurements
# shown to four significant figures (the last three from engine/sizes.py; size_and_cost on earlier cards)
SHORTENED = (*ADDED, "beyond", "move_size", "trading_cost", "size_and_cost")
TAIL = 0.05                      # the share of bars in each tail, and of days left out as the best
DELAYS = (0, 1, 2, 5)            # bars, counted from the next open after the signal's bar
MOST = 0.5                       # an entry fewer than this share of the bars can make has no result
GONE = 0.5                       # what is left by hand is less than this share of what the next open gave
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


def _entered(market, spec: OutcomeSpec, waited: int) -> np.ndarray:
    """The outcome per bar when it is entered `waited` opens after the next one and left at its own exit.
    The entry of an order placed by hand waits at a session's end for the next session's first open,
    as the simulator fills it; the others count opens, across the end of a session too."""
    n = len(market)
    t = np.arange(n)
    if market.clock is None:
        enter, leave = t + 1 + waited, t + 1 + spec.horizon
    else:
        enter, leave = fills.entry(spec.window, market.clock["to_close"], waited), return_window(market, spec)[1]
        if spec.window == "bars" and waited != spec.placement_bars:
            enter = t + 1 + waited
    enter = np.where((enter >= 0) & (enter < leave), enter, -1)

    def one(symbol):
        opens = market.column(symbol, "open")
        with np.errstate(divide="ignore", invalid="ignore"):
            return _at(opens, leave) / _at(opens, enter) - 1.0

    return one(spec.symbol) - (one(spec.symbol_b) if spec.symbol_b else 0.0)


def _delay(market, spec, signal, sides, usable, start, units, block, seed, samples) -> dict:
    """The outcome at each entry (see the module text)."""
    intraday = market.clock is not None
    waits = sorted({*DELAYS, spec.placement_bars}) if intraday else DELAYS
    later = {w: _entered(market, spec, w)[start:] for w in waits}
    can = {w: usable & np.isfinite(v) for w, v in later.items()}
    kept = [w for w in waits if can[w].sum() >= max(1.0, MOST * usable.sum())]
    common = usable & np.all([can[w] for w in kept], axis=0) if kept else np.zeros(len(usable), dtype=bool)
    high, low = sides[0] & common, sides[1] & common

    def statistic(w):
        return None if w not in kept else spearman(signal[common], later[w][common])

    def difference(w):
        return float(later[w][high].mean() - later[w][low].mean()) if w in kept and high.any() and low.any() else None

    rows = [{"opens_waited": w, **({"by_hand": w == spec.placement_bars} if intraday else {}),
             "bars_that_can_enter": int(can[w].sum()), "rank_correlation": statistic(w), "mean_difference": difference(w)}
            for w in waits]
    out = {"bars": int(common.sum()), "exit": "the same for every entry", "entered": rows}
    if intraday:
        def judged(w):
            if spec.claim == "payoff":
                return difference(w), lambda: difference_range(later[w], high, low, units, block, seed, samples)
            return statistic(w), lambda: session_bootstrap_range(
                signal[common], later[w][common], units[common], block, seed, samples)
        out["needs_fast_action"] = _fast_only(judged(0), judged(spec.placement_bars), spec.placement_bars in kept)
    return out


def _fast_only(fast, by_hand, reachable: bool) -> bool:
    """Whether the effect claimed is there at the next open and gone at the open an order placed by
    hand gets. There: its 90% range lies on one side of zero. Gone: most bars can no longer enter by
    hand before the exit; or the effect is on the other side, or under half as large with a range that
    includes zero. A description for whoever builds on the signal. Nothing is decided by it."""
    (found, found_range), (left, left_range) = fast, by_hand

    def clear(span) -> bool:
        return span is not None and (span[0] > 0 or span[1] < 0)

    if not found or (reachable and left is not None and left / found >= GONE):
        return False
    if not clear(found_range()):
        return False
    return not reachable or left is None or left / found < 0 or not clear(left_range())


def group_delay(market, spec, signal: np.ndarray, start: int = 0) -> dict:
    """The same for a signal that ranks a group: the mean daily rank correlation at each entry."""
    signal = np.asarray(signal, dtype=np.float64)[start:]
    later = {w: np.column_stack([_entered(market, OutcomeSpec("forward_return", s, spec.horizon), w)[start:]
                                 for s in spec.symbols]) for w in DELAYS if w < spec.horizon}
    terms = {w: daily_terms(signal, y) for w, y in later.items()}
    usable = terms[0][1]                              # entered at the next open: the outcome itself
    kept = [w for w, (_, counts) in terms.items() if (usable & counts).sum() >= max(1.0, MOST * usable.sum())]
    common = usable & np.all([terms[w][1] for w in kept], axis=0) if kept else np.zeros(len(usable), dtype=bool)
    return {"days": int(common.sum()), "exit": "the same for every entry", "entered": [
        {"opens_waited": w, "rank_correlation": float(terms[w][0][common].sum(axis=1).mean())
         if w in kept and common.any() else None} for w in DELAYS]}


def _moved_whole(market, spec, outcome, signal, sides, usable, start) -> dict | None:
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
        out["delay"] = (_moved_whole(market, spec, outcome, measured, sides, usable, start) if spec.definition < FIXED_EXIT
                        else _delay(market, spec, measured, sides, usable, start, units, block, seed, samples))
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


NEAREST = 3                      # registered signals named in the short reply


def in_short(measurements: dict) -> dict:
    """The short reply: the statistic the signal claims, what it adds beyond the baseline, periods of the same sign, high
    against low, later entries and the closest signals, under the names of the full reply and to four significant
    figures. What warns stays: signals that could not be compared, an effect that is gone by hand, values that are not
    finite, a group that rests on one fund, and a range that could not be given (null)."""
    m, claimed = measurements, "mean_difference" if measurements.get("claim") == "payoff" else "rank_correlation"

    def some(part, *names) -> dict | None:
        return None if part is None else {k: part[k] for k in names if k in part}

    ranged = ("rank_correlation", "rank_correlation_range_90")
    partial = ("partial_rank_correlation", "partial_rank_correlation_range_90")
    out = some(m, "claim", "bars", "usable_bars", "usable_sessions", "independent_observations",
               *(ranged if claimed == "rank_correlation" else ()), "without_largest_contributor")
    out["baseline"] = some(m["baseline"], *partial)
    out["stability"] = some(m["stability"], "periods_measured", "periods_same_sign", "partial_periods_measured",
                            "partial_periods_same_sign")
    if sides := m.get("high_low"):
        out["high_low"] = {**{side: some(sides[side], "bars", "separate_windows", "mean") for side in ("high", "low")},
                           **some(sides, "mean_difference", "mean_difference_range_90")}
    elif "high_low" in m:
        out["high_low"] = None               # a signal with one value has no sides
    if later := m.get("delay"):
        out["delay"] = {"entered": [some(row, "opens_waited", "by_hand", claimed) for row in later["entered"]],
                        **some(later, "needs_fast_action")}
    if "beyond" in m:
        out["beyond"] = {k: v for k, v in m["beyond"].items() if k != "periods"}
    if known := m.get("registered"):         # not among those on the bars that were held back
        out["registered"] = {**some(known, "compared", "closest_same_outcome", "partial_rank_correlation", "partial_usable_bars",
                                    "could_not_recompute"),
                             "rank_correlations": known["rank_correlations"][:NEAREST]}
    if broken := m["coverage"]["signal_non_finite"]:
        out["coverage"] = {"signal_non_finite": broken}
    return _short(out)
