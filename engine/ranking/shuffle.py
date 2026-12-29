"""Where a signal's own result lies among those it has when its values are moved in time: the shuffle.

On the finder's own days the values are moved round against the outcomes, by every number of days from LEAST_MOVE (and at
least the horizon) on. That breaks any tie between the two and keeps the memory of both, so the moved results show how far
luck alone carries a signal this slow, against outcomes that overlap, come in calm and wild times and hang together.

    strength = (own result - mean of the moved ones) / their standard deviation, above 0 on the claimed side

It reads the statistic the ranking reads for that kind of outcome (evidence.py) and has the scale of the finder's t, whose
standard error comes from resampled blocks of days instead. It is not a share of the moves, which would stop at all of
them. Nothing of the unseen years is read.
"""
from __future__ import annotations

import math

import numpy as np

from .. import groups
from ..measure import rank
from ..payoff import high_and_low
from ..sandbox import later

LEAST_MOVE = 20
LEAST_MOVES = 60                 # moves, for a standard deviation
GROUP_MOVES = 200                # a group's days are ranked again for each move, so not every move is tried


def at_every_shift(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The mean product of x and y along the last axis with x moved round by 0, 1, 2 ... days."""
    n = y.shape[-1]
    return np.fft.irfft(np.fft.rfft(x, axis=-1).conj() * np.fft.rfft(y), n, axis=-1) / n


def _unit(x: np.ndarray) -> np.ndarray:
    x = x - x.mean()
    return x / x.std()


def _moved(x: np.ndarray, y: np.ndarray, base: np.ndarray | None, payoff: bool) -> np.ndarray | None:
    """The statistic with x moved round by 0, 1, 2 ... days; None where it is not defined."""
    if payoff:
        sides = high_and_low(x, np.ones(len(x), dtype=bool))
        if sides is None:
            return None
        high, low = sides
        return at_every_shift((high / high.mean() - low / low.mean()), y)
    if min(np.ptp(v) for v in (x, y, *([] if base is None else [base]))) == 0:
        return None
    x, y = _unit(rank(x)), _unit(rank(y))
    together = at_every_shift(x, y)
    if base is None:
        return together
    base = _unit(rank(base))
    with_base, taken = at_every_shift(x, base), float((y * base).mean())
    left = (1 - with_base ** 2) * (1 - taken ** 2)
    return (together - with_base * taken) / np.sqrt(left) if left.min() > 1e-9 else None


def _group_moved(x: np.ndarray, y: np.ndarray, gap: int) -> tuple[float, np.ndarray]:
    days = groups.usable_days(x, y)
    x, y = x[days], y[days]
    moves = np.unique(np.linspace(gap, len(x) - gap, GROUP_MOVES).astype(int)) if len(x) >= 2 * gap + LEAST_MOVES else []
    found = [groups.daily_correlations(np.roll(x, int(k), axis=0), y) for k in moves]
    own = groups.daily_correlations(x, y)
    return float(own.mean()) if len(own) else math.nan, np.array([f.mean() for f in found if len(f)])


def strength(x: np.ndarray, y: np.ndarray, base: np.ndarray | None, horizon: int, payoff: bool) -> tuple[float, float] | None:
    """(the own result, how many standard deviations of the moved ones it lies above their mean), or None with too few
    days. The arrays hold the finder's days, the outcomes only those that ended on them."""
    gap = max(LEAST_MOVE, horizon)
    if x.ndim == 2:
        own, moved = _group_moved(x, y, gap)
    else:
        use = np.isfinite(x) & np.isfinite(y) & (True if base is None else np.isfinite(base))
        n = int(use.sum())
        if n < max(2 * gap + LEAST_MOVES, later.MIN_PAIRS):
            return None
        every = _moved(x[use], y[use], None if base is None else base[use], payoff)
        if every is None:
            return None
        own, moved = float(every[0]), every[gap:n - gap + 1]
    if len(moved) < LEAST_MOVES or not moved.std() > 0:
        return None
    return own, float((own - moved.mean()) / moved.std())
