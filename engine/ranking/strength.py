"""How strong a signal is expected to be from here on, in t a year.

A t over n years is t / sqrt(n) a year, and t x sqrt(n) is what those years add up to. With both in hand:

                 searched year x searched sum - picked + unseen sum
    expected = ------------------------------------------------------
               searched year x searched years + unseen years + caution

    searched sum     from the finder's own days: the weighted sum of the pieces of evidence there are (PIECES)
    searched year    how much a year the finder searched counts beside a year it never saw: at most as much
    picked           what is taken off because the signal was chosen out of many, for each kind of outcome
    unseen sum       all years the finder never saw, each at full weight: those held back at registration, and the
                     new days since (new_days.py), as one running total
    caution          years without any strength that every signal starts with, so a young one counts as weak

This is what is to be expected of a strength that was drawn around -picked / caution with an uncertainty of 1 / caution,
once those years are seen. So the same model says how far the unseen years should lie from their forecast, and the
instance's own signals say how good each setting is.

Each kind of outcome has settings of its own but for the searched year, since kinds can differ several-fold in true strength:
one caution for all then reads the weak kinds too high and the strong ones too low. The kinds' cautions lie around a common
level that is found with them, so a kind with few signals stays near it. Searched year, caution and that level are tried
on a grid. At each point the rest is a linear forecast, and is solved exactly from a normal belief about each weight. The
figure is the average over the grid, each point weighed by how well it explains the unseen years. The grid reaches further
where its last value still counts, and says so (`Found.edge`) if that is still so at the furthest.

`picked` is set and not learned unless its belief is given an uncertainty. It and caution both make a strength smaller, and
the signals of one kind hardly tell the first: 100 of them left 82% of its uncertainty, and 49% of that about caution.

Age earns nothing, and neither does a good recent stretch: only the sums count. A signal that fades loses its strength as
its new years come in, and no rule drops it.

To add a piece of evidence: a number in t's of the finder's days on `Pair`, a line in PIECES, and a belief about its weight.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from .model import HELD_UP, LUCKY_SPREAD, Pair, family, held_out

# what the finder's own days say, each in t's. Where a signal lacks one, its finder's t stands in
PIECES: dict[str, Callable[[Pair], float | None]] = {"finder_t": lambda p: p.finder_t, "shuffle": lambda p: p.shuffle}
NODES = np.arange(-3.0, 3.01, 0.5)               # values tried of `searched year` and `caution`, in spreads of the belief
FURTHER, FURTHEST = 3, 9                         # nodes added on a side where the last one still counts, and at most
COUNTS = 0.01                                    # the share of the weight from which on it does
KINDS_DIFFER = 1.5                               # how widely the kinds' cautions lie around their common level (of the logarithm); chosen on made-up records
SURE = 1e-6                                      # the least spread of a belief: "it is this"


@dataclass(frozen=True)
class Start:
    """Where a setting starts, and how unsure that is before the instance's signals are read: a standard deviation. For
    `searched year` and `caution`, which cannot be below 0, it is one of the logarithm: 0.7 is a factor of two."""
    value: float
    unsure: float


@dataclass(frozen=True)
class Settings:
    """The starting beliefs. These are, rounded, the ones under which 65 made-up records (proof.py) of 60 to 300 signals
    are most probable. On 480 fresh records, in half of which the kinds lie several-fold apart, the strengths leaned by about 0.01
    a year at most, and the 90% range held the truth 90% to 92% of the time."""
    searched_year: Start = Start(0.7, 0.4)
    caution: Start = Start(12.0, 1.0)
    picked: Start = Start(1.0, 0.0)
    picked_by_kind: Mapping[str, Start] = field(default_factory=dict)          # where a kind has its own
    weights: Mapping[str, Start] = field(default_factory=lambda: {name: Start(0.5, 0.15) for name in PIECES})
    caution_by_kind: Mapping[str, Start] = field(default_factory=dict)         # such a kind does not lean on the others


@dataclass(frozen=True)
class Strength:
    """In t a year, above 0 the way the signal claims; the ends are those of a 90% range."""
    expected: float
    low: float
    high: float


@dataclass(frozen=True)
class Found:
    """A setting as the store's signals have moved it, with its 90% range. edge: -1 or 1 where the lowest or highest value
    that was tried still counts, so that the truth may lie beyond it."""
    expected: float
    low: float
    high: float
    edge: int = 0


class _Grid:
    """Values of a setting that cannot be below 0, evenly spaced in the logarithm, and how far they reach."""

    def __init__(self, start: float, spread: float, most: float = math.inf):
        self.start, self.spread, self.most = start, spread, most
        self.nodes = NODES if spread > 0 else np.zeros(1)
        self.step = float(NODES[1] - NODES[0]) * spread
        self._capped = self.nodes[start * np.exp(spread * self.nodes) >= most]             # one value stands for them all
        self.nodes = self.nodes[:len(self.nodes) - max(0, len(self._capped) - 1)]

    @property
    def values(self) -> np.ndarray:
        return np.minimum(self.start * np.exp(self.spread * self.nodes), self.most)

    @property
    def belief(self) -> np.ndarray:
        out = _log_normal(self.nodes, 1.0)
        if len(self._capped):
            out[-1] = _log_sum(_log_normal(self._capped, 1.0), 0)
        return out

    def edge(self, weights: np.ndarray) -> int:
        """-1 or 1 where the lowest or the highest value tried still counts, else 0. `most` is no edge but the end."""
        if self.spread <= 0:
            return 0
        return -1 if weights[0] > COUNTS else 1 if self.values[-1] < self.most and weights[-1] > COUNTS else 0

    def widen(self, weights: np.ndarray) -> bool:
        """Try more values beyond an edge that still counts, unless they reach too far already."""
        side, more = self.edge(weights), np.zeros(0)
        step = NODES[1] - NODES[0]
        if side < 0 and self.nodes[0] > NODES[0] - FURTHEST * step:
            more = self.nodes[0] - step * np.arange(1, FURTHER + 1)
        if side > 0 and self.nodes[-1] < NODES[-1] + FURTHEST * step:
            more = self.nodes[-1] + step * np.arange(1, FURTHER + 1)
        self.nodes = np.sort(np.concatenate([self.nodes, more]))
        return len(more) > 0


def _log_normal(x: np.ndarray, spread: float) -> np.ndarray:
    return -0.5 * (x / spread) ** 2


def _log_sum(x: np.ndarray, axis: int) -> np.ndarray:
    top = x.max(axis=axis, keepdims=True)
    return np.squeeze(top, axis=axis) + np.log(np.exp(x - top).sum(axis=axis))


class _Kind:
    """The signals on one kind of outcome. At every point of a grid (searched year x caution) the weights of the pieces
    and `picked` are the coefficients of a linear forecast, solved exactly from a normal belief about each."""

    def __init__(self, pairs: Sequence[Pair], starts: Sequence[Start], searched_year: np.ndarray, caution: np.ndarray):
        self.start, self.sure = np.array([s.value for s in starts]), 1 / np.maximum([s.unsure for s in starts], SURE) ** 2
        self.noise = np.array([LUCKY_SPREAD[family(p.kind)] ** 2 for p in pairs])                 # of one year's t
        self.later = np.array([p.later_t is not None and p.later_years > 0 for p in pairs])
        self.years = np.array([p.later_years if there else 0.0 for p, there in zip(pairs, self.later)])
        self.sum = np.array([p.later_t * math.sqrt(p.later_years) if there else 0.0 for p, there in zip(pairs, self.later)])
        self.sessions = [p.sessions for p in pairs]
        self.shape = len(searched_year), len(caution)
        years, caution = (v.ravel() for v in np.meshgrid(searched_year, caution, indexing="ij"))
        # rows: what each coefficient (the weights, then `picked`) is multiplied by in the upper half of the formula
        evidence = np.array([[p.finder_t if (e := read(p)) is None else e for read in PIECES.values()] for p in pairs])
        finder_years = np.array([p.finder_years for p in pairs])
        above = years[:, None, None] * (evidence * np.sqrt(finder_years)[:, None])
        self.above = np.concatenate([above, -np.ones((*above.shape[:2], 1))], axis=2)             # grid x pairs x coefficients
        self.below = years[:, None] * finder_years + caution[:, None]                             # grid x pairs, without the unseen years
        # each unseen year's result against its forecast: grid x pairs, 0 where there is none
        unseen = np.where(self.later, self.years, 1.0)
        spread = self.noise * (1 / self.below + 1 / unseen)
        teaches = self.later & np.array([p.teaches for p in pairs])
        weight, rows, came = teaches / spread, self.above / self.below[..., None], self.sum / unseen
        self.squares = rows[..., :, None] * rows[..., None, :] * weight[..., None, None]
        self.products = rows * (weight * came)[..., None]
        self.apart = -0.5 * teaches * (np.log(spread) + came ** 2 / spread)
        self.totals = tuple(part.sum(1) for part in (self.squares, self.products, self.apart))

    def solved(self, out: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Without the pairs `out`: (how well each point of the grid explains the others, its coefficients, their covariance)."""
        squares, products, apart = (total - part[:, out].sum(1) for total, part in zip(self.totals, (self.squares, self.products, self.apart)))
        squares = squares + np.diag(self.sure)
        products = products + self.sure * self.start
        found = np.linalg.solve(squares, products[..., None])[..., 0]
        fits = apart + 0.5 * (products * found).sum(1) - 0.5 * np.linalg.slogdet(squares)[1]
        return fits.reshape(self.shape), found, np.linalg.inv(squares)


class Forecast:
    """The formula with its settings weighed by a store's pairs. Any whole sessions can be left out of the weighing, and
    with them every pair whose averages hold a result of theirs."""

    def __init__(self, pairs: Sequence[Pair], settings: Settings = Settings()):
        self.pairs, self.settings = list(pairs), settings
        self.kinds = sorted({p.kind for p in pairs})
        self._place = {k: [i for i, p in enumerate(pairs) if p.kind == k] for k in self.kinds}
        self._searched_year = _Grid(settings.searched_year.value, settings.searched_year.unsure, 1.0)
        shared = settings.caution
        self._own = {k: settings.caution_by_kind.get(k) for k in self.kinds}
        self._caution = {k: _Grid(own.value, own.unsure) if (own := self._own[k]) else
                         _Grid(shared.value, math.hypot(shared.unsure, KINDS_DIFFER) if shared.unsure > 0 else 0.0) for k in self.kinds}
        while True:
            self._fit()
            if not any([grid.widen(by) for grid, by in self._grids()]):
                break

    def _fit(self) -> None:
        s = self.settings
        self._fits = {k: _Kind([self.pairs[i] for i in self._place[k]], [*(s.weights[name] for name in PIECES), s.picked_by_kind.get(k, s.picked)],
                               self._searched_year.values, self._caution[k].values) for k in self.kinds}
        # the belief about each kind's caution, a row for each value of the level the kinds lean on
        levels, self._belief = NODES if s.caution.unsure > 0 else np.zeros(1), {}
        for k in self.kinds:
            nodes = np.log(self._caution[k].values)
            if self._own[k] or len(nodes) == 1:
                belief = np.tile(self._caution[k].belief, (len(levels), 1))
            else:
                belief = _log_normal(nodes - (math.log(s.caution.value) + s.caution.unsure * levels)[:, None], KINDS_DIFFER)
            self._belief[k] = belief - _log_sum(belief, 1)[:, None]
        self._shared = self._searched_year.belief[:, None] + _log_normal(levels, 1.0)
        self._known: dict = {}
        self._others: dict = {}           # what the other kinds say of each searched year and caution of a kind

    def _solved(self, kind: str, without: frozenset[str] = frozenset(), own: int | None = None) -> tuple:
        """(how well each searched year and level explains the pairs of a kind, and the kind's own solution)."""
        fit = self._fits[kind]
        out = held_out(fit.sessions, without)
        if own is not None:
            out[self._place[kind].index(own)] = False
        key = kind, without if out.any() or own is not None else frozenset(), own
        if key not in self._known:
            solved = fit.solved(out)
            self._known[key] = _log_sum(solved[0][:, None, :] + self._belief[kind], 2), solved
        return self._known[key]

    def _weights(self, kind: str, without: frozenset[str] = frozenset(), own: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(how much each searched year x caution counts for this kind, its coefficients, their covariance). without: fitted
        without these sessions, but for pair `own`."""
        fits, found, spread = self._solved(kind, without, own)[1]
        if (kind, without) not in self._others:
            others = self._shared + sum((self._solved(k, without)[0] for k in self.kinds if k != kind), np.zeros_like(self._shared))
            self._others[kind, without] = _log_sum(others[:, :, None] + self._belief[kind], 1)
        weights = fits + self._others[kind, without]
        weights = np.exp(weights - weights.max())
        return weights / weights.sum(), found, spread

    def _grids(self):
        by = {k: self._weights(k)[0] for k in self.kinds}
        if self.kinds:
            yield self._searched_year, by[self.kinds[0]].sum(1)                        # the same for every kind
        yield from ((self._caution[k], by[k].sum(0)) for k in self.kinds)

    def strength(self, i: int, left_out: bool = False, later: bool = True) -> Strength:
        """What is expected of pair `i`. left_out: with the settings found without its whole sessions. later False: from
        the finder's side alone."""
        pair = self.pairs[i]
        fit, at = self._fits[pair.kind], self._place[pair.kind].index(i)
        later = later and bool(fit.later[at])
        weights, found, spread = self._weights(pair.kind, pair.sessions if left_out else frozenset(), i if left_out and later else None)
        weights, above, below = weights.ravel(), fit.above[:, at], fit.below[:, at] + later * fit.years[at]
        middle = ((above * found).sum(1) + later * fit.sum[at]) / below
        unsure = fit.noise[at] / below + np.einsum("gi,gij,gj->g", above, spread, above) / below ** 2
        expected = float(weights @ middle)
        half = HELD_UP * math.sqrt(float(weights @ (unsure + (middle - expected) ** 2)))
        return Strength(expected, expected - half, expected + half)

    def settings_found(self) -> dict[str, Found]:
        """Each setting as the store's signals have moved it: "searched year", and for each kind "caution, KIND", "picked, KIND"
        and the weight of each piece, "PIECE, KIND"."""
        def on_grid(grid, by):
            logs = np.log(grid.values)
            middle = float(by @ logs)
            half = HELD_UP * math.sqrt(float(by @ (logs - middle) ** 2) + grid.step ** 2 / 12)       # no finer than the grid can tell
            return Found(math.exp(middle), math.exp(middle - half), min(math.exp(middle + half), grid.most), grid.edge(by))

        names = ["searched year", *(f"caution, {k}" for k in self.kinds)]
        out = {name: on_grid(*one) for name, one in zip(names, self._grids())}
        for k in self.kinds:
            weights, found, spread = self._weights(k)
            for j, name in enumerate([*PIECES, "picked"]):
                middle = float(weights.ravel() @ found[:, j])
                half = HELD_UP * math.sqrt(float(weights.ravel() @ (spread[:, j, j] + (found[:, j] - middle) ** 2)))
                out[f"{name}, {k}"] = Found(middle, middle - half, middle + half)
        return out
