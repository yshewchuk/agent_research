"""The test that decides whether a signal is confirmed on the bars its finder never saw.

This is rule 2. Rule 1 read the 90% range of the ordinary measurement on those bars. In words,
with the figures behind each choice, in docs/measurements.md, "Confirmation".

Returns. An ordinary correlation sets each value against the average of the stretch it lies in,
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

Other outcomes. Volatility and volume have a level of their own that differs from one stretch to
the next, so there the ordinary statistic is kept (`lean` 0) and the blocks are made long enough
to cover that drift: an eighth of the stretch.

Range. result -+ 1.645 standard errors. The variance of the sum comes from all runs of L units in
a row (bars, or sessions on five-minute bars), L = max(2 x window, 10): the mean square of their
sums, taken about zero, times N / L. About zero, few blocks widen the range as Student's t would.
Overlapping windows are cut at a block's ends, which `overlap_kept` makes up for. For returns the
finder's mean outcome is itself an estimate, and its variance times the squared mean of the
signal's part is added. Nothing is drawn at random.

Signals that rank a group of funds are compared within a day and do not lean. They keep the range
of their own measurement (engine/groups.py) and have no `judged` block.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .outcomes import RETURN_KINDS, OutcomeSpec, outcome_values, time_units
from .payoff import MIN_BLOCK, high_and_low
from .sandbox.later import overlap_kept

RULE = 2
STANDARD_ERRORS = 1.6449         # to each end of a 90% range
LEVEL_BLOCKS = 8                 # blocks in the stretch for an outcome that has a level of its own


@dataclass(frozen=True)
class Stretch:
    """The bars of one stretch that have a signal value and an outcome, in time order."""
    values: np.ndarray
    outcomes: np.ndarray
    units: np.ndarray            # each bar's unit, 0 for the first
    window: int                  # the longest outcome window, in units


def stretch(market, values: np.ndarray, spec: OutcomeSpec, start: int = 0) -> Stretch:
    units, windows = time_units(market, spec, start)
    x, y = np.asarray(values, dtype=np.float64)[start:], outcome_values(market, spec)[start:]
    use = np.isfinite(x) & np.isfinite(y)
    units = units[use]
    return Stretch(x[use], y[use], units - units[0] if len(units) else units, int(windows[use].max(initial=1)))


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


def judge(spec: OutcomeSpec, finder: Stretch, held: Stretch, result: float | None) -> dict:
    """The card's `judged` block. `result` is the ordinary statistic on the held-back bars."""
    payoff = spec.claim == "payoff"
    out = {"rule": RULE, "statistic": "high_low.mean_difference" if payoff else "rank_correlation"}
    if result is None or not len(finder.values) or not len(held.values):
        return {**out, "unavailable": "the statistic is not defined on these bars"}
    count, before = int(held.units[-1]) + 1, int(finder.units[-1]) + 1
    returns = spec.kind in RETURN_KINDS
    block = max(MIN_BLOCK, 2 * held.window, 0 if returns else count // LEVEL_BLOCKS)
    if min(count, before) < 2 * block:
        return {**out, "unavailable": f"fewer than two blocks of {block}"}
    among = finder if returns else held
    if payoff:
        x, middle = _weights(among.values, held.values), finder.outcomes.mean()
        if x is None:
            return {**out, "unavailable": "the signal has one value on the finder's bars"}
        y, own = held.outcomes - middle, finder.outcomes - middle
        scale = float(np.abs(x).mean()) / 2.0
    else:
        x, y = _places(among.values, held.values), _places(among.outcomes, held.outcomes)
        own = _places(finder.outcomes, finder.outcomes)
        scale = math.sqrt(float((x * x).mean()) * float((y * y).mean()))
    n = len(x)
    variance = _variance(x * y, held.units, count, block, held.window) / n ** 2
    if returns:
        variance += float(x.mean()) ** 2 * _variance(own, finder.units, before, block, finder.window) / len(own) ** 2
    if not scale > 0.0 or not variance > 0.0:
        return {**out, "unavailable": "the held-back bars do not vary"}
    left, margin = float((x * y).mean()) / scale, STANDARD_ERRORS * math.sqrt(variance) / scale
    span = [left - margin, left + margin]
    if not payoff:
        span = [max(-1.0, span[0]), min(1.0, span[1])]
    return {**out, "result": float(result), "lean": float(result) - left if returns else 0.0,
            "result_less_lean": left, "range_90": span, "block_length": block}
