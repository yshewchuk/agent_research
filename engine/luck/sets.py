"""Several modest signals on one fund, real ones among lucky ones: which of them to combine?

One fund has a dozen weak effects in it. The finder tries those and many ideas with nothing behind them, and
registers what passes its bar; the unseen years then judge each. A combination is the plain average of its signals,
each turned the way it was claimed: in the fund when the average is above its middle, out when below. It is
measured on the later years against its own average holding. No costs are taken off: the question is which signals
hold something, not whether the combination pays for its trades.
"""
from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from ..ranking.model import Fit, Pair
from ..ranking.proof import bands_text
from .markets import (DAYS, DRIFT, FINDER, HORIZONS, LATER, MEMORY, SEEN, UNSEEN, YEAR, Bars, finder_t, judged, prices,
                      size_of, wander)
from .sweeps import profits, t_of

PLANTED, TRIED = 12, 150             # weak effects in the fund, and ideas with nothing behind them
STRENGTH = 0.3
MOST_DRAWS = 2000                    # funds in a row without a set to choose from, some five minutes, before it is given up
RECORD = 20                          # funds that make one owner's record, about 140 signals


@dataclass(frozen=True)
class Found:
    """What one finder registered on one fund: an entry for each signal."""
    values: np.ndarray               # a row for each signal, on every day, turned the way it was claimed
    returns: np.ndarray
    finder_t: np.ndarray
    unseen_t: np.ndarray
    confirmed: np.ndarray
    real: np.ndarray                 # the truth: planted, and claimed the right way round

    def earned(self, weights: np.ndarray) -> float:
        """The yearly Sharpe ratio on the later years of these signals combined; 0 when there are none."""
        if not weights.any():
            return 0.0
        held = (weights @ self.values > 0).astype(float)[SEEN:]
        return float(t_of(profits(held, self.returns[SEEN:], cost=0.0))) / math.sqrt(LATER / YEAR)


def draw_set(rng, strength: float = STRENGTH, bars: Bars = Bars(), left: float = 1.0) -> Found:
    count = PLANTED + TRIED
    memory, horizons = rng.choice(MEMORY, count), rng.choice(HORIZONS, count)
    values = wander(rng, memory, DAYS)
    effect = np.zeros(DAYS)
    effect[1:] = size_of(strength) * values[:PLANTED, :-1].sum(0)
    effect[FINDER + 1:] *= left
    returns = prices(rng, 1, DAYS)[0][0] + effect + DRIFT
    t = np.empty(count)
    for h in HORIZONS:
        use = horizons == h
        t[use] = finder_t(values[use, :FINDER], returns[:FINDER], h)
    keep = np.flatnonzero(np.abs(t) >= bars.finder_t)
    turned = np.sign(t[keep])
    values = values[keep] * turned[:, None]
    after = [judged(v, returns, int(h)) for v, h in zip(values, horizons[keep])]
    return Found(values, returns, np.abs(t[keep]), np.array([a[0] for a in after]), np.array([a[1] for a in after], bool),
                 (keep < PLANTED) & (turned > 0))


def some_sets(seed: tuple, count: int, bars: Bars) -> list[Found]:
    """Sets with at least one real and one lucky signal: in the others there is nothing to choose."""
    rng, found = np.random.default_rng(seed), []
    while len(found) < count:
        some = (draw_set(rng, bars=bars) for _ in range(MOST_DRAWS))
        one = next((s for s in some if s.real.any() and not s.real.all()), None)
        if one is None:
            raise ValueError(f"hardly any fund has both a real and a lucky signal at a finder's bar of {bars.finder_t:g}: lower it")
        found.append(one)
    return found


def by_chance(sets: list[Found]) -> list[np.ndarray]:
    """The ranking's chance for each signal (engine/ranking/model.py). Every RECORD funds are one owner's record, on
    which the ranking is fitted with the fund in question left out, so no signal helps to judge itself."""
    out = []
    for first in range(0, len(sets), RECORD):
        some = sets[first:first + RECORD]
        fit = Fit([Pair("forward_return", str(n), float(t), float(u), UNSEEN / YEAR)
                   for n, s in enumerate(some) for t, u in zip(s.finder_t, s.unseen_t)])
        chances = iter([fit.chance(i, left_out=True) for i in range(len(fit.pairs))])
        out += [np.array([next(chances) for _ in s.finder_t]) for s in some]
    return out


def top_half(score: np.ndarray) -> np.ndarray:
    chosen = np.zeros(len(score))
    chosen[np.argsort(-score, kind="stable")[:math.ceil(len(score) / 2)]] = 1
    return chosen


def choices(sets: list[Found], chances: list[np.ndarray]) -> dict[str, list[np.ndarray]]:
    """The weight each choice gives each signal, set by set."""
    return {"the confirmed ones": [s.confirmed.astype(float) for s in sets],
            "the half with the highest chances": [top_half(c) for c in chances],
            "all of them": [np.ones(len(s.real)) for s in sets],
            "all of them, each by its chance": chances,
            "the real ones (the ceiling)": [s.real.astype(float) for s in sets]}


def report(sets: list[Found]) -> Iterator[str]:
    chances = by_chance(sets)
    picked = choices(sets, chances)
    real, size = sum(s.real.sum() for s in sets), sum(len(s.real) for s in sets)
    sure = [s.confirmed for s in sets]
    yield f"SETS. Which of several weak signals on one fund to combine? {len(sets)} funds."
    yield (f"A fund has {PLANTED} effects of {STRENGTH:g} a year; {PLANTED + TRIED} ideas were tried on it and "
           f"{size / len(sets):.1f} registered, {real / len(sets):.1f} of them real. The unseen years confirmed "
           f"{sum((c & s.real).sum() for c, s in zip(sure, sets)) / real:.0%} of the real ones and "
           f"{sum((c & ~s.real).sum() for c, s in zip(sure, sets)) / (size - real):.0%} of the lucky ones.")
    yield "What the combination earned on the later years, as a yearly Sharpe ratio (0 where it holds no signal)"
    base = None
    for name, weights in picked.items():
        earned = np.array([s.earned(w) for s, w in zip(sets, weights)])
        used, none = np.mean([(w > 0).sum() for w in weights]), np.mean([not w.any() for w in weights])
        base = earned if base is None else base
        ahead, error = earned - base, 1.645 * (earned - base).std() / math.sqrt(len(sets))
        yield (f"  {name:<44} {earned.mean():.2f}"
               + (f"  ({ahead.mean():+.2f} ±{error:.2f})" if earned is not base else " " * 16)
               + f"  {used:.1f} signals" + (f", none in {none:.0%} of funds" if none else ""))
    yield "In brackets: against the confirmed ones, fund by fund, with its 90% range."
    yield (f"The ranking's chances on these signals, whose truth is known ({RECORD} funds to a record, the fund itself left "
           "out of the fit)")
    said, came = np.concatenate(chances), np.concatenate([s.real for s in sets]).astype(float)
    yield from bands_text(said, came, np.repeat(np.arange(len(sets)), [len(s.real) for s in sets]))
