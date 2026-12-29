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
instance's own signals say how good each setting is. Searched year and caution are tried on a grid. For each pair of
them the rest is a linear forecast, and is solved exactly from a normal belief about each weight. The figure is the
average over the grid, each point weighed by how well it explains the unseen years.

Age earns nothing, and neither does a good recent stretch: only the sums count. A signal that fades loses its strength as
its new years come in, and no rule drops it.

To add a piece of evidence: a number in t's of the finder's days on `Pair`, a line in PIECES, and a belief about its weight.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from .model import HELD_UP, LUCKY_SPREAD, Pair, family

# what the finder's own days say, each in t's. Where a signal lacks one, its finder's t stands in
PIECES: dict[str, Callable[[Pair], float | None]] = {"finder_t": lambda p: p.finder_t, "shuffle": lambda p: p.shuffle}
NODES = np.arange(-3.0, 3.01, 1.0)               # values tried of `searched year` and `caution`, in spreads of the belief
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
    are most probable. On 100 fresh records the forecast did not lean, and its 90% range held the truth 91% of the time."""
    searched_year: Start = Start(0.7, 0.4)
    caution: Start = Start(12.0, 1.0)
    picked: Start = Start(1.0, 2.0)
    picked_by_kind: Mapping[str, Start] = field(default_factory=dict)          # where a kind has its own
    weights: Mapping[str, Start] = field(default_factory=lambda: {name: Start(0.5, 0.15) for name in PIECES})


@dataclass(frozen=True)
class Strength:
    """In t a year, above 0 the way the signal claims; the ends are those of a 90% range."""
    expected: float
    low: float
    high: float


def _values(start: Start) -> np.ndarray:
    return start.value * np.exp(start.unsure * NODES) if start.unsure > 0 else np.array([start.value])


class Forecast:
    """The formula with its settings weighed by a store's pairs. Any whole session can be left out of the weighing."""

    def __init__(self, pairs: Sequence[Pair], settings: Settings = Settings()):
        self.pairs, self.settings = list(pairs), settings
        self.kinds = sorted({p.kind for p in pairs})
        years, caution = np.meshgrid(np.minimum(_values(settings.searched_year), 1.0), _values(settings.caution), indexing="ij")
        self._searched_year, self._caution = years.ravel(), caution.ravel()                       # one for each point of the grid
        log_belief = -0.5 * sum(np.meshgrid(*(NODES ** 2 if s.unsure > 0 else np.zeros(1)
                                              for s in (settings.searched_year, settings.caution)), indexing="ij")).ravel()
        starts = [settings.weights[name] for name in PIECES] + [settings.picked_by_kind.get(k, settings.picked) for k in self.kinds]
        self._start = np.array([s.value for s in starts])
        self._sure = 1 / np.maximum([s.unsure for s in starts], SURE) ** 2
        self._noise = np.array([LUCKY_SPREAD[family(p.kind)] ** 2 for p in pairs])                # of one year's t
        self._later = np.array([p.later_t is not None and p.later_years > 0 for p in pairs], dtype=bool)
        self._years = np.array([p.later_years if p.later_t is not None else 0.0 for p in pairs])
        self._sum = np.array([0.0 if p.later_t is None else p.later_t * math.sqrt(p.later_years) for p in pairs])
        self._session = np.array([p.session for p in pairs], dtype=object)
        # rows: what each coefficient (the weights, then `picked` of each kind) is multiplied by in the upper half of the formula
        evidence = np.array([[p.finder_t if (e := read(p)) is None else e for read in PIECES.values()] for p in pairs]).reshape(len(pairs), len(PIECES))
        finder_years = np.array([p.finder_years for p in pairs])
        above = self._searched_year[:, None, None] * (evidence * np.sqrt(finder_years)[:, None])
        kind = -np.array([[float(p.kind == k) for k in self.kinds] for p in pairs]).reshape(len(pairs), len(self.kinds))
        self._above = np.concatenate([above, np.broadcast_to(kind, (len(above), *kind.shape))], axis=2)         # grid x pairs x coefficients
        self._below = self._searched_year[:, None] * finder_years + self._caution[:, None]                      # grid x pairs, without the unseen years
        # each unseen year's result against its forecast: grid x pairs, 0 where there is none
        years = np.where(self._later, self._years, 1.0)
        spread = self._noise * (1 / self._below + 1 / years)
        weight, rows, came = self._later / spread, self._above / self._below[..., None], self._sum / years
        self._squares = rows[..., :, None] * rows[..., None, :] * weight[..., None, None]
        self._products = rows * (weight * came)[..., None]
        self._apart = -0.5 * self._later * (np.log(spread) + came ** 2 / spread)
        self._totals = tuple(part.sum(1) for part in (self._squares, self._products, self._apart))
        self._belief = log_belief
        self._known: dict = {}

    def _solved(self, without: str | None, own: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(how much each point of the grid counts, its coefficients, their covariance). without: fitted without this
        session, but for pair `own`."""
        if (without, own) not in self._known:
            parts = (self._squares, self._products, self._apart)
            out = np.zeros(len(self.pairs), dtype=bool) if without is None else self._session == without
            if own is not None:
                out[own] = False
            squares, products, apart = (total - part[:, out].sum(1) for total, part in zip(self._totals, parts))
            squares = squares + np.diag(self._sure)
            products = products + self._sure * self._start
            found = np.linalg.solve(squares, products[..., None])[..., 0]
            fits = apart + 0.5 * (products * found).sum(1) - 0.5 * np.linalg.slogdet(squares)[1] + self._belief
            weights = np.exp(fits - fits.max())
            self._known[without, own] = weights / weights.sum(), found, np.linalg.inv(squares)
        return self._known[without, own]

    def strength(self, i: int, left_out: bool = False, later: bool = True) -> Strength:
        """What is expected of pair `i`. left_out: with the settings found without its whole session. later False: from
        the finder's side alone."""
        later = later and bool(self._later[i])
        weights, found, spread = self._solved(self.pairs[i].session if left_out else None, i if left_out and later else None)
        above, below = self._above[:, i], self._below[:, i] + later * self._years[i]
        middle = ((above * found).sum(1) + later * self._sum[i]) / below
        unsure = self._noise[i] / below + np.einsum("gi,gij,gj->g", above, spread, above) / below ** 2
        expected = float(weights @ middle)
        half = HELD_UP * math.sqrt(float(weights @ (unsure + (middle - expected) ** 2)))
        return Strength(expected, expected - half, expected + half)

    def settings_found(self) -> dict[str, Strength]:
        """Each setting as the store's signals have moved it, with its 90% range."""
        weights, found, spread = self._solved(None, None)
        rows = {"searched year": (self._searched_year, 0.0), "caution": (self._caution, 0.0)}
        for j, name in enumerate([*PIECES, *(f"picked, {k}" for k in self.kinds)]):
            rows[name] = found[:, j], spread[:, j, j]
        out = {}
        for name, (values, unsure) in rows.items():
            middle = float(weights @ values)
            half = HELD_UP * math.sqrt(float(weights @ (unsure + (values - middle) ** 2)))
            low, high = middle - half, middle + half
            if name in ("searched year", "caution"):                    # no further than what was tried
                low, high = max(low, float(values.min())), min(high, float(values.max()))
            out[name] = Strength(middle, low, high)
        return out
