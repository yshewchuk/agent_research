"""From a finder's result and an unseen one to the chance that the effect is real, as claimed.

Each registered signal is taken to be either lucky or real. Two things are asked of the instance's own pairs of
results:

    How often is a signal of this kind real, given the finder's t?
        log-odds = start + slope x (finder's t - 3)
    What does the unseen t look like?
        lucky   normal around 0
        real    normal around size x sqrt(unseen years), the sizes lying around a typical one that is to be found

The finder's figure is never taken at its word: it was picked for being high. It enters only through `slope`, which
the pairs decide and which may be 0: then it is worth nothing. (It may also be below 0, so that chance leaning
either way averages out to nothing.) The unseen figure was not picked and enters as it is,
by how much likelier it is for a real signal than for a lucky one. A signal without an unseen result keeps the
first number.

`start`, `slope` and the scale of the sizes are learned for each kind of outcome. The kinds share one more number,
the level their starts lie around, so a kind with few pairs leans on the others. No single best value is taken:
every combination on a coarse grid is weighed by how well it explains the pairs, and a chance is the average over
them. With few pairs that average is mostly the starting assumption below.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

ACTIVITY = ("forward_volatility", "forward_downside_volatility", "forward_volume")
RETURN = "return"
MIDDLE_T = 3.0
HELD_UP = 1.6449                                 # an unseen t from here on has a 90% range clear of 0 on the claimed side
LEVELS = np.arange(-3.0, 3.01, 0.5)              # of the kinds' starts
STARTS = np.arange(-5.0, 5.01, 0.5)
SLOPES = np.array([-0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 1.5])       # log-odds for each point of the finder's t
SIZES = 0.12 * 1.45 ** np.arange(12)             # scales of the real effects: their t after one unseen year, 0.12 to 7
# the starting assumption, before any pair is seen
LEVEL, LEVEL_SPREAD, KIND_SPREAD = -1.0, 1.0, 1.0            # with the slopes: about one registered signal in three is real
SLOPE_WEIGHTS = np.array([0.05, 0.1, 0.25, 0.2, 0.15, 0.15, 0.1])
SIZE_MIDDLE = {RETURN: 0.35, "activity": 0.84}   # low enough that small real effects are not taken for lucky ones
SIZE_SPREAD = {RETURN: 0.6, "activity": 0.9}     # of its logarithm
# how widely a lucky signal's unseen t spreads. The range beyond the baseline is a little too narrow for slow signals:
# with 756 unseen days of made-up volatility, 1,600 unrelated signals, new every day to very slow, at 5 and 20 days,
# spread by 1.29 and held up by chance one time in ten
LUCKY_SPREAD = {RETURN: 1.0, "activity": 1.3}
# how real effects spread around the typical one: ten of equal weight (the middles of the tenths of a lognormal, 0.5).
# None is close to 0: "real" is to mean an effect there is something to see of, not one that is merely not exactly 0
PARTS = np.array([0.4394, 0.5956, 0.7137, 0.8247, 0.9391, 1.0649, 1.2126, 1.4012, 1.6790, 2.2760])

_shape = (len(STARTS), len(SLOPES), len(SIZES))


@dataclass(frozen=True)
class Pair:
    """What the model reads of a signal (or of near-copies counted as one). `later_t`, on the unseen years, is above
    0 where the signal did what it claimed, and None where there is no such result."""
    kind: str
    session: str
    finder_t: float
    later_t: float | None = None
    later_years: float = 0.0


def family(kind: str) -> str:
    return "activity" if kind in ACTIVITY else RETURN


_normal_share = np.vectorize(lambda x: 0.5 * math.erfc(-x / math.sqrt(2)), otypes=[float])


def _log_normal(x, spread):
    return -0.5 * (x / spread) ** 2 - np.log(spread) - 0.5 * math.log(2 * math.pi)


def _share(log_odds: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-log_odds))


def _log_sum(x: np.ndarray, axis: int) -> np.ndarray:
    top = x.max(axis=axis, keepdims=True)
    return np.squeeze(top, axis=axis) + np.log(np.exp(x - top).sum(axis=axis))


def _times_likelier(pairs: Sequence[Pair]) -> np.ndarray:
    """How many times likelier each unseen t is for a real signal than for a lucky one: pairs x sizes."""
    spread = np.array([LUCKY_SPREAD[family(p.kind)] for p in pairs])[:, None]
    t = np.array([0.0 if p.later_t is None else p.later_t for p in pairs])[:, None]
    years = np.array([0.0 if p.later_t is None else p.later_years for p in pairs])[:, None]
    middles = np.sqrt(years)[..., None] * SIZES[:, None] * PARTS
    return np.exp(np.minimum((t[..., None] * middles - middles ** 2 / 2) / spread[..., None] ** 2, 500)).mean(-1)


def _real_before(pairs: Sequence[Pair]) -> np.ndarray:
    """The chance of being real from the finder's t alone: pairs x starts x slopes."""
    t = np.array([p.finder_t for p in pairs]) - MIDDLE_T
    return _share(STARTS[None, :, None] + SLOPES[None, None, :] * t[:, None, None])


def _assumed(kind: str) -> np.ndarray:
    """log of the starting weight of each point of the grid, a row for each level of the kinds."""
    size = _log_normal(np.log(SIZES / SIZE_MIDDLE[family(kind)]), SIZE_SPREAD[family(kind)])
    start = _log_normal(STARTS[None, :] - LEVELS[:, None], KIND_SPREAD)
    size, start = size - _log_sum(size, 0), start - _log_sum(start, 1)[:, None]
    return (start[:, :, None, None] + np.log(SLOPE_WEIGHTS)[:, None] + size).reshape(len(LEVELS), -1)


class Fit:
    """The model weighed by a store's pairs. Any whole session can be left out of the weighing."""

    def __init__(self, pairs: Sequence[Pair]):
        self.pairs = list(pairs)
        self.kinds = sorted({p.kind for p in pairs})
        self._assumed = {k: _assumed(k) for k in self.kinds}
        self._before, self._times = _real_before(self.pairs), _times_likelier(self.pairs)
        # how well each point of the grid explains each pair; nothing to explain where there is no unseen result
        likely = 1 + self._before[..., None] * (self._times - 1)[:, None, None, :]
        self._log_likely = np.log(likely).reshape(len(self.pairs), math.prod(_shape))
        self._kind = np.array([p.kind for p in pairs], dtype=object)
        self._session = np.array([p.session for p in pairs], dtype=object)
        self._sum = {k: self._log_likely[self._kind == k].sum(0) for k in self.kinds}
        self._level = {k: _log_sum(self._assumed[k] + self._sum[k], 1) for k in self.kinds}
        self._known: dict = {}

    def weights(self, kind: str, without: str | None = None) -> np.ndarray:
        """How much each point of the grid (starts x slopes x sizes) counts for this kind of outcome."""
        if (kind, without) not in self._known:
            fitted, by_level = dict(self._sum), dict(self._level)
            for k in set(self._kind[self._session == without]):
                fitted[k] = self._sum[k] - self._log_likely[(self._session == without) & (self._kind == k)].sum(0)
                by_level[k] = _log_sum(self._assumed[k] + fitted[k], 1)
            level = _log_normal(LEVELS - LEVEL, LEVEL_SPREAD) + sum(by_level.values())
            whole = (level - level.max() - by_level[kind])[:, None] + self._assumed[kind] + fitted[kind]
            weights = np.exp(_log_sum(whole, 0))
            self._known[kind, without] = (weights / weights.sum()).reshape(_shape)
        return self._known[kind, without]

    def chance(self, i: int, left_out: bool = False, later: bool = True) -> float:
        """That the effect of pair `i` is real. left_out: fitted without its whole session. later False: from the
        finder's side alone."""
        pair, before = self.pairs[i], self._before[i][..., None]
        weights = self.weights(pair.kind, pair.session if left_out else None)
        if not later:
            return float((weights * before).sum())
        likely = 1 + before * (self._times[i] - 1)
        real = weights * before * self._times[i]
        # a pair in the fit has weighed the grid already; one left out does so now
        return float(real.sum() / (weights * likely).sum() if left_out else (real / likely).sum())

    def held_up(self, i: int, left_out: bool = True) -> float:
        """The chance that pair `i`'s unseen t reaches HELD_UP, from the finder's side alone."""
        pair, before = self.pairs[i], self._before[i][..., None]
        spread = LUCKY_SPREAD[family(pair.kind)]
        real = _normal_share((np.outer(SIZES, PARTS) * math.sqrt(pair.later_years) - HELD_UP) / spread).mean(1)
        lucky = float(_normal_share(-HELD_UP / spread))
        weights = self.weights(pair.kind, pair.session if left_out else None)
        return float((weights * (before * real + (1 - before) * lucky)).sum())

    def start(self, kind: str) -> float:
        """The chance of a signal of this kind with a finder's t of 3, before its unseen result."""
        return float((self.weights(kind) * _share(STARTS)[:, None, None]).sum())

    def slope(self, kind: str) -> tuple[float, float]:
        """(what a point of the finder's t adds to the log-odds, the weight on its adding nothing or less)."""
        by_slope = self.weights(kind).sum((0, 2))
        return float(by_slope @ SLOPES), float(by_slope[SLOPES <= 0].sum())
