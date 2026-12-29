"""The checks on trial. Each is one function that gives a number, higher for more likely real or good.

A check says what it judges. SIGNAL: is the effect real? STRATEGY: do the trading rules work? The two are scored
apart, on different truths (trial.py). A check that can serve both is given either one and reads what they share:

    daily     one number a day whose average is the claim: the signal's place times the later return's place, or
              the chosen setting's profit beyond its own average holding, after costs
    window    over how many days neighbouring entries of `daily` overlap
    related   `daily` again on each related fund

To add one, write the function here. `bar` is where one would let a case through; it does not touch the score.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations

import numpy as np

from ..ranking.shuffle import at_every_shift
from .markets import FINDER, HORIZONS, MEMORY, SEEN, UNSEEN, Case, later_returns, ranks, wander
from .sweeps import COST, Strategy, profits, t_of

SIGNAL, STRATEGY = "signal", "strategy"
MOVED = 60                   # days a signal is moved in time at the least, to break its tie with the returns
SEARCHES = (5, 30, 200)      # ideas a finder's session may have tried, the signal among them


@dataclass(frozen=True)
class Check:
    name: str
    judges: tuple[str, ...]
    says: str
    bar: float
    score: Callable


CHECKS: dict[str, Check] = {}


def check(*judges: str, says: str, bar: float):
    def add(score: Callable) -> Callable:
        CHECKS[score.__name__] = Check(score.__name__, judges, says, bar, score)
        return score
    return add


def places(x: np.ndarray) -> np.ndarray:
    r = ranks(x)
    return (r - r.mean(-1, keepdims=True)) / r.std(-1, keepdims=True)


class Signal:
    """What a check may read of a signal: the finder's and the unseen years together."""

    def __init__(self, case: Case):
        self.case = case
        self.values, self.returns, self.window = case.signal[:SEEN], case.returns[:SEEN], case.horizon
        self.finder_t, self.unseen_t = case.finder_t, case.unseen_t

    def _daily(self, returns: np.ndarray) -> np.ndarray:
        after = later_returns(returns, self.window)
        return places(self.values[:after.shape[-1]]) * places(after)

    @cached_property
    def daily(self) -> np.ndarray:
        return self._daily(self.returns)

    @cached_property
    def related(self) -> np.ndarray:
        return self._daily(self.case.related[:, :SEEN])

    @cached_property
    def moved(self) -> dict[int, np.ndarray]:
        """The best t after each move in time, on the finder's years, either way round: of this signal by itself (1), and
        of it with the first 4, 29 and 199 other ideas of its session. Those have nothing behind them, and memories
        and horizons drawn as this one's were. The numbers of ideas share their moves, so they can be compared."""
        rng, most = np.random.default_rng(self.case.session), max(SEARCHES)
        ideas = np.vstack([self.values[:FINDER], wander(rng, rng.choice(MEMORY, most - 1), FINDER)])
        horizons = np.concatenate([[self.window], rng.choice(HORIZONS, most - 1)])
        moves = slice(MOVED, FINDER - max(HORIZONS) - MOVED)
        each = np.empty((most, moves.stop - moves.start))
        for h in HORIZONS:
            use = horizons == h
            if use.any():
                after = places(later_returns(self.returns[:FINDER], h))
                each[use] = np.abs(at_every_shift(places(ideas[use, :len(after)]), after)[:, moves]) * np.sqrt(len(after) / h)
        best = np.maximum.accumulate(each, axis=0)
        return {n: best[n - 1] for n in (1, *SEARCHES)}


# ---------- signals ----------

@check(SIGNAL, says="t on the finder's years", bar=3.0)
def finder_t(x: Signal) -> float:
    return x.finder_t


@check(SIGNAL, says="t on the unseen years", bar=2.0)
def unseen_t(x: Signal) -> float:
    return x.unseen_t


@check(SIGNAL, says="both of them, each by its years", bar=3.0)
def both_t(x: Signal) -> float:
    return (np.sqrt(FINDER) * x.finder_t + np.sqrt(UNSEEN) * x.unseen_t) / np.sqrt(SEEN)


# Shuffling, in both forms. A signal's values are moved round in time against the returns, by every number of days
# from MOVED on, which breaks any tie between them and keeps the memory of both. The weak form asks how often the
# signal itself, moved, reaches the t it has. The strong one moves every idea of the finder's session at once, also
# those only explored, and asks how often the BEST of them reaches it: that is what a finder's search does with luck.
# Both read the finder's years, in which it searched.

@check(SIGNAL, says="share of moves in time after which this signal by itself has a lower t (weak form)", bar=0.95)
def signal_luck(x: Signal) -> float:
    return float((x.moved[1] < x.finder_t).mean())


def _search(ideas: int):
    def score(x: Signal) -> float:
        return float((x.moved[ideas] < x.finder_t).mean())

    score.__name__ = f"search_luck_{ideas}"
    return check(SIGNAL, says=f"share of moves after which the best of all {ideas} ideas of its session has a lower t",
                 bar=0.95)(score)


for _ideas in SEARCHES:
    _search(_ideas)


# ---------- either ----------

@check(SIGNAL, STRATEGY, says="t of the same thing on the related funds together", bar=0.5)
def related_t(x) -> float:
    return float(t_of(x.related.mean(0), x.window))


@check(SIGNAL, STRATEGY, says="the same, less what the related funds owe to this fund's own moves", bar=0.5)
def related_beyond(x) -> float:
    each, own = x.related.mean(0), x.daily
    slope = ((each - each.mean()) * (own - own.mean())).mean() / own.var()
    return float(t_of(each - slope * own, x.window))


# Half against half. For a signal, or for one setting: `weaker_half` and, finer, `steady`. For the choice among settings:
# `best_stays`, below.

@check(SIGNAL, STRATEGY, says="t of the weaker of its two halves", bar=1.0)
def weaker_half(x) -> float:
    return float(min(t_of(part, x.window) for part in np.array_split(x.daily, 2)))


@check(SIGNAL, STRATEGY, says="quarters of the days in which it held", bar=4)
def steady(x) -> float:
    return float(sum(part.mean() > 0 for part in np.array_split(x.daily, 4)))


@check(SIGNAL, STRATEGY, says="t without its best 1 in 100 days", bar=0.0)
def few_days(x) -> float:
    ordered = np.sort(x.daily)
    return float(t_of(ordered[:-max(1, len(ordered) // 100)], x.window))


# ---------- strategies ----------

@check(STRATEGY, says="t of the best setting", bar=2.0)
def best_t(x: Strategy) -> float:
    return float(x.t[x.best])


@check(STRATEGY, says="t of the average of all settings", bar=1.0)
def average_t(x: Strategy) -> float:
    return float(t_of(x.seen.mean(0)))


@check(STRATEGY, says="t of the middle setting", bar=1.0)
def middle_t(x: Strategy) -> float:
    return float(np.median(x.t))


@check(STRATEGY, says="share of settings ahead of their own mix", bar=0.8)
def share_ahead(x: Strategy) -> float:
    return float((x.t > 0).mean())


def best_after_moves(x: Strategy) -> np.ndarray:
    """The t of the sweep's best setting, after costs as in `profits`, for each number of days the returns are moved."""
    held, returns = x.held[:, :-1], x.returns[1:]
    w, cost = held - held.mean(1, keepdims=True), COST * np.abs(np.diff(held, axis=1, prepend=0))
    mean = at_every_shift(w, returns) - cost.mean(1, keepdims=True)
    square = at_every_shift(w ** 2, returns ** 2) - 2 * at_every_shift(w * cost, returns) + (cost ** 2).mean(1, keepdims=True)
    return (mean / np.sqrt(np.maximum(square - mean ** 2, 1e-24)) * np.sqrt(len(returns))).max(0)


@check(STRATEGY, says="share of moves in time after which the whole sweep's best does less", bar=0.95)
def sweep_luck(x: Strategy) -> float:
    return float((best_after_moves(x)[MOVED:-MOVED] < x.t[x.best]).mean())


@check(STRATEGY, says="how often the best setting of one half of the days beats the middle one in the other", bar=0.5)
def best_stays(x: Strategy, parts: int = 10) -> float:
    blocks = np.array_split(x.seen, parts, axis=1)
    mean, square = (np.array([f(b).mean(1) for b in blocks]) for f in (lambda b: b, np.square))
    halves = np.array([[i in half for i in range(parts)] for half in combinations(range(parts), parts // 2)], dtype=float)

    def ratio(use):
        return use @ mean / np.sqrt(use @ square + 1e-18)

    chosen, after = ratio(halves).argmax(1), ratio(1 - halves)
    return float(((after < after[np.arange(len(after)), chosen][:, None]).mean(1) >= 0.5).mean())


@check(STRATEGY, says="t of the best setting at twice the costs", bar=1.645)
def double_costs(x: Strategy) -> float:
    return float(t_of(profits(x.held[x.best], x.returns, cost=2 * COST)))


@check(STRATEGY, says="t of the best setting filled a day late", bar=1.645)
def late_fills(x: Strategy) -> float:
    return float(t_of(profits(x.held[x.best], x.returns, late=1)))


@check(STRATEGY, says="t when each eighth of the days, from the third on, uses the best setting of those before it", bar=1.0)
def walk_forward(x: Strategy) -> float:
    edges = np.linspace(0, x.seen.shape[1], 9).astype(int)
    return float(t_of(np.concatenate([x.seen[int(np.argmax(t_of(x.seen[:, :a]))), a:b]
                                      for a, b in zip(edges[2:-1], edges[3:])])))
