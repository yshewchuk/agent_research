"""The test that decides whether a signal is confirmed on the bars its finder never saw.

Rule 1 read the 90% range of the ordinary measurement on those bars. Rule 2 decides for returns, rule 3 for
volatility and volume. In words, with the figures behind each choice, in docs/measurements.md, "Confirmation".

Returns (rule 2). An ordinary correlation sets each value against the average of the stretch it lies in,
and that average holds later bars. A signal made from past prices is then low where prices rise
afterwards, with nothing behind it: the result leans below zero, on the finder's bars and on the
held-back bars alike. Here a held-back value is placed among the finder's bars instead, which
were all known before it. Each bar gives one product:

    order     (share of the finder's signal values below this one, less 1/2)
              x (the same share for its outcome)
    payoff    (1 / the finder's share of high bars where the value is at or above the finder's
              high side, minus 1 / the share of low bars where it is at or below the low side)
              x (outcome less the finder's mean outcome)

The mean product is zero when the signal says nothing about what follows. It is put on the scale
of the statistic claimed: divided by the root of the two mean squares (order), or by half the mean
size of the weight (payoff). That is `result_less_lean`; `lean` is the ordinary result less it.

Range. result -+ 1.645 standard errors. The variance of the sum comes from all runs of L units in
a row (bars, or sessions on five-minute bars), L = max(2 x window, 10): the mean square of their
sums, taken about zero, times N / L. About zero, few blocks widen the range as Student's t would.
Overlapping windows are cut at a block's ends, which `overlap_kept` makes up for. For returns the
finder's mean outcome is itself an estimate, and its variance times the squared mean of the
signal's part is added. Nothing is drawn at random.

Volatility and volume (rule 3). They mostly go on as they were, so a signal is judged on what it says beyond the
baseline: `baseline.partial_rank_correlation`, on the side of the finder's own. That figure cannot be read as it
stands. The baseline is one mixture of a few averages, and any average it does not hold still adds a little to it, on
the finder's bars and on the held-back bars alike. So `result_less_lean` is the same figure with the whole recent past
taken out, and `lean` is what that leaves of `result`:

    outcome   divided by the baseline, which takes its level out, and placed among the finder's (on
              five-minute bars among those at the same time of day)
    signal    placed among the finder's values
    past      averages of the outcome's own past over many lengths (`recent_past`), as logs of their
              ratio to the baseline, and the baseline's own place with its square and cube

Both parts are regressed on the past over the finder's bars, and the correlation is that of what these two fits leave
on the held-back bars. Nothing is centred on the held-back bars, so what comes later cannot lean on a value. The range
is made as above, with blocks of at least an eighth of the stretch, and the variance of the fit on the finder's bars is
added.

Signals that rank a group of funds are compared within a day and do not lean. They keep the range
of their own measurement (engine/groups.py) and have no `judged` block.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .confirmation import ADDED
from .measure import partial_spearman
from .outcomes import DEFINITION, RETURN_KINDS, OutcomeSpec, baseline_values, outcome_ends, outcome_values, time_units
from .payoff import MIN_BLOCK, high_and_low
from .sandbox.later import overlap_kept
from .yardstick import MINIMUM_BARS, _usual

RULE, ADDED_RULE = 2, 3
STANDARD_ERRORS = 1.6449         # to each end of a 90% range
LEVEL_BLOCKS = 8                 # blocks in the stretch for volatility and volume, at most
PAST_SPANS = (2, 5, 10, 20, 40, 100)                 # bars: the averages of the past on daily bars, beside that of all of it
PAST_BARS = (3, 10, 30, 78, 390, 1560)               # and on five-minute bars, to 20 sessions, beside today's
PAST_SQUARES = (78, 390)                             # there also root mean squares, for volatility


def rule_of(kind: str) -> int:
    """The rule in force for signals of one fund or one pair that predict this kind of outcome."""
    return RULE if kind in RETURN_KINDS else ADDED_RULE


@dataclass(frozen=True)
class Stretch:
    """The bars of one stretch that have a signal value and an outcome (for volatility and volume a
    baseline too), in time order."""
    values: np.ndarray
    outcomes: np.ndarray
    units: np.ndarray                      # each bar's unit, 0 for the first
    window: int                            # the longest outcome window, in units
    baseline: np.ndarray | None = None     # volatility and volume: today's baseline (engine/yardstick.py),
    past: np.ndarray | None = None         # the averages of `recent_past`, a column each,
    slots: np.ndarray | None = None        # and on five-minute bars the time of day

    def only(self, use: np.ndarray) -> Stretch:
        """The same stretch with these of its bars."""
        return replace(self, **{k: v[use] for k in ("values", "outcomes", "units", "baseline", "past", "slots")
                                if (v := getattr(self, k)) is not None})


def recent_past(market, spec: OutcomeSpec) -> np.ndarray:
    """What the outcome's own past says at each bar: its averages from a few bars to all of them, a column each. In the
    outcome's units but for a constant factor. On five-minute bars, how the bars so far ran against what is usual at
    their times of day, times what is usual for the outcome at this one."""
    volume = spec.kind == "forward_volume"
    x = market.column(spec.symbol, "volume" if volume else "close")
    if not volume:
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.abs(np.diff(np.log(x), prepend=np.nan))
    if market.clock is None:
        s = pd.Series(x)
        return np.column_stack([s.ewm(span=k, min_periods=MINIMUM_BARS).mean() for k in PAST_SPANS]
                               + [s.expanding(MINIMUM_BARS).mean()])
    whole = replace(spec, kind="forward_volume" if volume else "forward_volatility")
    t, slot = np.arange(len(x)), market.clock["since_open"]
    expected, usual = _usual(x, t, slot), _usual(outcome_values(market, whole), outcome_ends(market, whole), slot)
    out = [usual]

    def add(x, expected, starts, power=1.0) -> None:
        there = np.isfinite(x) & np.isfinite(expected)
        ran, should = (np.concatenate(([0.0], np.cumsum(np.where(there, v, 0.0)))) for v in (x, expected))
        for first in starts:
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = (ran[t + 1] - ran[first]) / (should[t + 1] - should[first])
            out.append(usual * np.where(np.isfinite(ratio) & (ratio > 0), ratio, 1.0) ** power)

    add(x, expected, (*(np.maximum(t + 1 - k, 0) for k in PAST_BARS), np.maximum(t + 1 - slot, 0)))
    if not volume:             # squares too: the night's move is so much larger than a bar's that a mean and a root differ
        add(x * x, _usual(x * x, t, slot), [np.maximum(t + 1 - k, 0) for k in PAST_SQUARES], 0.5)
    return np.column_stack(out)


def stretch(market, values: np.ndarray, spec: OutcomeSpec, start: int = 0) -> Stretch:
    units, windows = time_units(market, spec, start)
    x, y = np.asarray(values, dtype=np.float64)[start:], outcome_values(market, spec)[start:]
    use, more = np.isfinite(x) & np.isfinite(y), {}
    if spec.kind not in RETURN_KINDS:
        # today's baseline, whichever a card was measured with: the first one was easy to add to
        more = {"baseline": baseline_values(market, replace(spec, definition=DEFINITION))[start:],
                "past": recent_past(market, spec)[start:]}
        if market.clock is not None:
            more["slots"] = market.clock["since_open"][start:]
        use &= np.isfinite(more["baseline"])
    units = units[use]
    return Stretch(x[use], y[use], units - units[0] if len(units) else units, int(windows[use].max(initial=1)),
                   **{k: v[use] for k, v in more.items()})


def _places(among: np.ndarray, values: np.ndarray) -> np.ndarray:
    """The share of `among` below each value (ties count half), less a half."""
    ordered = np.sort(among)
    return (np.searchsorted(ordered, values, "left") + np.searchsorted(ordered, values, "right")) / (2 * len(among)) - 0.5


def _weights(among: np.ndarray, values: np.ndarray) -> np.ndarray | None:
    sides = high_and_low(among, np.ones(len(among), dtype=bool))
    if sides is None:
        return None
    high, low = sides
    return ((values >= among[high].min()) / high.mean()) - ((values <= among[low].max()) / low.mean())


def _variance(each: np.ndarray, units: np.ndarray, count: int, block: int, window: int) -> float:
    """The variance of the sum of `each` (one entry per bar) over `count` units."""
    total = np.concatenate(([0.0], np.cumsum(np.bincount(units, weights=each, minlength=count))))
    sums = total[block:] - total[:-block]
    return float((sums * sums).mean()) * count / block / overlap_kept(window, block)


def _span(result: float, variance: float, scale: float, most: float = math.inf) -> list[float]:
    margin = STANDARD_ERRORS * math.sqrt(variance) / scale
    return [max(-most, result - margin), min(most, result + margin)]


def _past_of(s: Stretch, finder: Stretch) -> np.ndarray:
    """The regressors that stand for the recent past at each bar of `s`, on the scale of the finder's bars. The logs are kept
    within the range they have there, but for its outer hundredths."""
    place = _places(finder.baseline, s.baseline)
    logs, known = (np.log(v.past / v.baseline[:, None]) for v in (s, finder))
    return np.column_stack([np.ones(len(place)), place, place ** 2, place ** 3,
                            np.clip(logs, *np.quantile(known, (0.01, 0.99), axis=0))])


def _against_baseline(s: Stretch, finder: Stretch) -> np.ndarray:
    """How each outcome ran against its baseline, placed among the finder's at the same time of day."""
    ratio, known = s.outcomes / s.baseline, finder.outcomes / finder.baseline
    if s.slots is None:
        return _places(known, ratio)
    out = np.zeros(len(ratio))
    for slot in np.unique(s.slots):
        among = known[finder.slots == slot]
        if len(among):
            out[s.slots == slot] = _places(among, ratio[s.slots == slot])
    return out


def _judge_added(finder: Stretch, held: Stretch) -> dict:
    """Rule 3: what a signal says about volatility or volume beyond their own recent past."""
    out = {"rule": ADDED_RULE, "statistic": ADDED}
    found, result = (partial_spearman(s.values, s.outcomes, [s.baseline]) if len(s.values) else None for s in (finder, held))
    if found is None or result is None:
        return {**out, "unavailable": "nothing of the signal is left once the baseline is taken out"}
    # a fund that has stood still has no ratio to set anything against
    finder, held = (s.only((s.baseline > 0) & np.isfinite(s.past).all(axis=1) & (s.past > 0).all(axis=1)) for s in (finder, held))
    count, before = (int(s.units[-1] - s.units[0]) + 1 if len(s.units) else 0 for s in (held, finder))
    block = max(MIN_BLOCK, 2 * held.window, count // LEVEL_BLOCKS)
    if min(count, before) < 2 * block:
        return {**out, "unavailable": f"fewer than two blocks of {block}"}
    known, later = _past_of(finder, finder), _past_of(held, finder)
    inverse = np.linalg.pinv(known, rcond=1e-8)
    y, own = _against_baseline(held, finder), _against_baseline(finder, finder)
    fit = inverse @ own
    x = _places(finder.values, held.values) - later @ (inverse @ _places(finder.values, finder.values))
    y, own = y - later @ fit, own - known @ fit
    scale = math.sqrt(float((x * x).sum()) * float((y * y).sum()))
    # each finder's bar moves the fit, and through it the sum of the products, by its weight here
    weights = (later.T @ x) @ inverse
    variance = (_variance(x * y, held.units - held.units[0], count, block, held.window)
                + _variance(weights * own, finder.units - finder.units[0], before, block, finder.window))
    if not scale > 1e-9 * len(x) or not variance > 0.0:
        return {**out, "unavailable": "nothing of the signal is left once the recent past is taken out"}
    left = float((x * y).sum()) / scale
    return {**out, "finder_result": found, "result": result, "lean": result - left, "result_less_lean": left,
            "range_90": _span(left, variance, scale, 1.0), "block_length": block}


def judge(spec: OutcomeSpec, finder: Stretch, held: Stretch, result: float | None) -> dict:
    """The card's `judged` block. `result` is the ordinary statistic on the held-back bars, for returns;
    for volatility and volume the block works out its own."""
    if spec.kind not in RETURN_KINDS:
        return _judge_added(finder, held)
    payoff = spec.claim == "payoff"
    out = {"rule": RULE, "statistic": "high_low.mean_difference" if payoff else "rank_correlation"}
    if result is None or not len(finder.values) or not len(held.values):
        return {**out, "unavailable": "the statistic is not defined on these bars"}
    count, before = int(held.units[-1]) + 1, int(finder.units[-1]) + 1
    block = max(MIN_BLOCK, 2 * held.window)
    if min(count, before) < 2 * block:
        return {**out, "unavailable": f"fewer than two blocks of {block}"}
    if payoff:
        x, middle = _weights(finder.values, held.values), finder.outcomes.mean()
        if x is None:
            return {**out, "unavailable": "the signal has one value on the finder's bars"}
        y, own = held.outcomes - middle, finder.outcomes - middle
        scale = float(np.abs(x).mean()) / 2.0
    else:
        x, y = _places(finder.values, held.values), _places(finder.outcomes, held.outcomes)
        own = _places(finder.outcomes, finder.outcomes)
        scale = math.sqrt(float((x * x).mean()) * float((y * y).mean()))
    n = len(x)
    variance = (_variance(x * y, held.units, count, block, held.window) / n ** 2
                + float(x.mean()) ** 2 * _variance(own, finder.units, before, block, finder.window) / len(own) ** 2)
    if not scale > 0.0 or not variance > 0.0:
        return {**out, "unavailable": "the held-back bars do not vary"}
    left = float((x * y).mean()) / scale
    return {**out, "result": float(result), "lean": float(result) - left, "result_less_lean": left,
            "range_90": _span(left, variance, scale, math.inf if payoff else 1.0), "block_length": block}
