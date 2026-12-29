"""From a finder's result and an unseen one to the chance that the effect is real, as claimed.

Each registered signal is taken to be either lucky or real. Two things are asked of the instance's own pairs of
results:

    How often is a signal of this kind real, given the finder's t?
        log-odds = start + slope x (finder's t - 3) + adds x (steps of the shuffle)
    What does the unseen t look like?
        lucky   normal around 0
        real    normal around size x sqrt(unseen years), the sizes lying around a typical one that is to be found

The finder's figure is never taken at its word: it was picked for being high. It enters only through `slope`, which
the pairs decide and which may be 0: then it is worth nothing. (It may also be below 0, so that chance leaning
either way averages out to nothing.) The unseen figure was not picked and enters as it is,
by how much likelier it is for a real signal than for a lucky one. A signal without an unseen result keeps the
first number.

The shuffle (shuffle.py) looks at the same days as the finder's t and mostly says the same, so only what it says beyond
that counts (`steps`): how far a signal's strength lies from the one its finder's t foretells, on a line through the
store's own signals of its family, in units of how widely they lie around that line. `adds` is what one such step adds
to the log-odds. Where the shuffle says nothing new it is 0, and it may be below 0. The starting belief about it is a
setting of the instance (`Belief`).

`start`, `slope` and the scale of the sizes are learned for each kind of outcome. The kinds share two more numbers: the
level their starts lie around, so a kind with few pairs leans on the others, and `adds`. No single best value is taken:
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
BELIEVED = np.arange(-2.0, 2.01, 1.0)            # values of `adds`, in spreads of the belief from its middle
LEAST_FOR_LINE = 10                              # signals of a family with a shuffle, before it counts there
MOST_STEPS = 3.0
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
    shuffle: float | None = None                 # the strength of the shuffle on the finder's days, or None without one
    finder_years: float = 9.0
    others: tuple[str, ...] = ()                 # more sessions whose near-copies are in these averages
    teaches: bool = True                         # whether its unseen result may move what is learned from the store

    @property
    def sessions(self) -> frozenset[str]:
        return frozenset((self.session, *self.others))


@dataclass(frozen=True)
class Belief:
    """What one step of the shuffle is believed to add to the log-odds before the pairs are seen: a normal belief around
    `adds`. Both 0: the shuffle does not count."""
    adds: float = 0.0
    spread: float = 0.5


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


def foretold(pairs: Sequence[Pair]) -> dict[str, tuple[float, float, float]]:
    """{family: (start, slope, spread)} of the line that gives the shuffle a finder's t foretells, and how widely the
    signals lie around it. Only families with enough of them, and where the shuffle says anything of its own. It reads
    the finder's days only, so no unseen result has a part in it."""
    out = {}
    for name in {family(p.kind) for p in pairs}:
        some = [(p.finder_t, p.shuffle) for p in pairs if family(p.kind) == name and p.shuffle is not None]
        if len(some) >= LEAST_FOR_LINE:
            t, strength = np.array(some).T
            line = np.column_stack((np.ones(len(t)), t))
            start, slope = np.linalg.lstsq(line, strength, rcond=None)[0]
            spread = (strength - start - slope * t).std()
            if spread > 1e-9:
                out[name] = float(start), float(slope), float(spread)
    return out


def steps(pairs: Sequence[Pair]) -> np.ndarray:
    """What each pair's shuffle says beyond its finder's t (see the module text), 0 without one."""
    lines, out = foretold(pairs), np.zeros(len(pairs))
    for i, p in enumerate(pairs):
        if p.shuffle is not None and family(p.kind) in lines:
            start, slope, spread = lines[family(p.kind)]
            out[i] = np.clip((p.shuffle - start - slope * p.finder_t) / spread, -MOST_STEPS, MOST_STEPS)
    return out


def held_out(sessions: Sequence[frozenset[str]], without: frozenset[str]) -> np.ndarray:
    """Which pairs, by their sessions, hold a result of any of those left out."""
    return np.array([not own.isdisjoint(without) for own in sessions], dtype=bool)


def _before(pairs: Sequence[Pair], beyond: np.ndarray, adds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The chance of being real and that of being lucky, from the finder's side alone: pairs x adds x starts x slopes.
    Each is worked out by itself, since 1 less a chance very close to 1 comes out as 0."""
    t = np.array([p.finder_t for p in pairs]) - MIDDLE_T
    odds = adds[:, None, None] * beyond[:, None, None, None] + STARTS[:, None] + SLOPES * t[:, None, None, None]
    return _share(odds), _share(-odds)


def _assumed(kind: str) -> np.ndarray:
    """The starting weight of each point of the grid, a row for each level of the kinds."""
    size = _log_normal(np.log(SIZES / SIZE_MIDDLE[family(kind)]), SIZE_SPREAD[family(kind)])
    start = _log_normal(STARTS[None, :] - LEVELS[:, None], KIND_SPREAD)
    size, start = size - _log_sum(size, 0), start - _log_sum(start, 1)[:, None]
    return np.exp(start[:, :, None, None] + np.log(SLOPE_WEIGHTS)[:, None] + size).reshape(len(LEVELS), -1)


class Fit:
    """The model weighed by a store's pairs. Any whole sessions can be left out of the weighing, and with them every pair
    whose averages hold a result of theirs."""

    def __init__(self, pairs: Sequence[Pair], belief: Belief = Belief()):
        self.pairs = list(pairs)
        self.steps = steps(self.pairs)
        # one value is enough where no shuffle counts, or where nothing about it is open
        self.shuffled = bool(self.steps.any()) and (belief.adds != 0 or belief.spread > 0)
        open_to = BELIEVED if self.shuffled and belief.spread > 0 else np.zeros(1)
        self._adds = (belief.adds if self.shuffled else 0.0) + belief.spread * open_to
        self._believed = _log_normal(open_to, 1.0)
        self.kinds = sorted({p.kind for p in pairs})
        self._assumed = {k: _assumed(k) for k in self.kinds}
        self._before, self._lucky = _before(self.pairs, self.steps, self._adds)
        self._times = _times_likelier(self.pairs)
        # how well each point of the grid explains each pair; nothing to explain where there is no unseen result
        likely = self._lucky[..., None] + self._before[..., None] * self._times[:, None, None, None, :]
        self._log_likely = np.log(likely).reshape(len(self.pairs), len(self._adds), math.prod(_shape))
        self._log_likely[[not p.teaches for p in self.pairs]] = 0.0
        self._kind = np.array([p.kind for p in pairs], dtype=object)
        self._sessions = [p.sessions for p in pairs]
        self._sum = {k: self._log_likely[self._kind == k].sum(0) for k in self.kinds}
        self._level = {k: self._by_level(k, self._sum[k]) for k in self.kinds}
        self._known: dict = {}

    def _by_level(self, kind: str, fitted: np.ndarray) -> np.ndarray:
        """How well each value of `adds` and each level of the starts explains the pairs of a kind: adds x levels."""
        top = fitted.max(1, keepdims=True)
        return np.log(np.exp(fitted - top) @ self._assumed[kind].T) + top

    def weights(self, kind: str, without: frozenset[str] = frozenset()) -> np.ndarray:
        """How much each point of the grid (adds x starts x slopes x sizes) counts for this kind of outcome."""
        if (kind, without) not in self._known:
            fitted, by_level = dict(self._sum), dict(self._level)
            out = held_out(self._sessions, without)
            for k in set(self._kind[out]):
                fitted[k] = self._sum[k] - self._log_likely[out & (self._kind == k)].sum(0)
                by_level[k] = self._by_level(k, fitted[k])
            shared = self._believed[:, None] + _log_normal(LEVELS - LEVEL, LEVEL_SPREAD) + sum(by_level.values())
            top = fitted[kind].max(1, keepdims=True)
            others = shared - by_level[kind] + top                          # what the other kinds say of each level
            weights = np.exp(fitted[kind] - top) * (np.exp(others - others.max()) @ self._assumed[kind])
            self._known[kind, without] = (weights / weights.sum()).reshape(len(self._adds), *_shape)
        return self._known[kind, without]

    def chance(self, i: int, left_out: bool = False, later: bool = True, shuffle: bool = True) -> float:
        """That the effect of pair `i` is real. left_out: fitted without its whole sessions. later False: from the
        finder's side alone. shuffle False: as if its shuffle said nothing beyond its finder's t."""
        pair = self.pairs[i]
        sides = (self._before[i], self._lucky[i]) if shuffle else (side[0] for side in _before([pair], np.zeros(1), self._adds))
        before, lucky = (side[..., None] for side in sides)
        weights = self.weights(pair.kind, pair.sessions if left_out else frozenset())
        if not later:
            return float((weights * before).sum())
        likely = lucky + before * self._times[i]
        real = weights * before * self._times[i]
        # a pair in the fit has weighed the grid already; one left out, or that does not teach, does so now
        return float(real.sum() / (weights * likely).sum() if left_out or not pair.teaches else (real / likely).sum())

    def held_up(self, i: int, left_out: bool = True) -> float:
        """The chance that pair `i`'s unseen t reaches HELD_UP, from the finder's side alone."""
        pair, before = self.pairs[i], self._before[i][..., None]
        spread = LUCKY_SPREAD[family(pair.kind)]
        real = _normal_share((np.outer(SIZES, PARTS) * math.sqrt(pair.later_years) - HELD_UP) / spread).mean(1)
        lucky = float(_normal_share(-HELD_UP / spread))
        weights = self.weights(pair.kind, pair.sessions if left_out else frozenset())
        return float((weights * (before * real + (1 - before) * lucky)).sum())

    def start(self, kind: str) -> float:
        """The chance of a signal of this kind with a finder's t of 3, before its unseen result."""
        return float((self.weights(kind) * _share(STARTS)[:, None, None]).sum())

    def adds(self) -> tuple[float, float, float]:
        """(what a step of the shuffle adds to the log-odds, and the ends of its 90% range)."""
        by_value = self.weights(self.kinds[0]).sum((1, 2, 3))           # the same for every kind
        middle = float(by_value @ self._adds)
        half = HELD_UP * math.sqrt(max(0.0, float(by_value @ (self._adds - middle) ** 2)))
        return middle, middle - half, middle + half

    def slope(self, kind: str) -> tuple[float, float]:
        """(what a point of the finder's t adds to the log-odds, the weight on its adding nothing or less)."""
        by_slope = self.weights(kind).sum((0, 1, 3))
        return float(by_slope @ SLOPES), float(by_slope[SLOPES <= 0].sum())
