"""The strategies a developer could make of one signal: a sweep of settings, each in the fund or out of it.

A setting smooths the signal, goes in when it is above a level and out when it has fallen `gap` below that
level. The narrow sweep has 3 settings and the wide one up to 96 (those nearly always in or out are no strategy
and are left out). Where only a part of the settings shares the effect, the other smoothings read the version of
the signal without it (`Case.other`).

A setting is measured against its own average holding, after costs, so that being in a rising fund counts for
nothing. The strategy is the setting with the best t on the days before SEEN. It is **good** when what was planted
gives it a profit on the later years after its costs, whatever it happened to earn there.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd

from .markets import LATER, SEEN, YEAR, Case

COST = 0.0003                                    # of the amount traded
SMOOTHINGS = (3, 1, 5, 10)                       # the first ones share the effect
LEVELS, GAPS = (-1, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1), (0, 0.5, 1)
NARROW, WIDE = "narrow", "wide"


def holdings(signal: np.ndarray, levels, gaps) -> np.ndarray:
    """In (1) or out (0) on each day, a row for each level and gap: in above the level, out below it less the gap."""
    rows = []
    days = np.arange(len(signal))
    for level in levels:
        for gap in gaps:
            enter = signal > level
            last = np.maximum.accumulate(np.where(enter | (signal < level - gap), days, 0))
            rows.append(enter[last])
    return np.array(rows, dtype=float)


def smooth(signal: np.ndarray, days: int) -> np.ndarray:
    x = pd.Series(signal).ewm(span=days).mean().to_numpy()
    return x / x[:SEEN].std()


def t_of(daily: np.ndarray, window: int = 1) -> np.ndarray:
    """t of the mean along the last axis, for results that overlap over `window` days."""
    return daily.mean(-1) / np.maximum(daily.std(-1), 1e-12) * np.sqrt(daily.shape[-1] / window)


def profits(held: np.ndarray, returns: np.ndarray, cost: float = COST, late: int = 0) -> np.ndarray:
    """What each setting made each day beyond its own average holding, after costs. `held` is decided at a day's
    close and earns the next day's return, or that of `late` days after it."""
    use = held[..., :held.shape[-1] - 1 - late]
    trades = np.abs(np.diff(use, axis=-1, prepend=0))
    return (use - use.mean(-1, keepdims=True)) * returns[..., 1 + late:] - cost * trades


@dataclass(frozen=True)
class Strategy:
    """The best setting of a sweep on the days before SEEN, with the whole sweep behind it. A check reads `held`,
    `seen`, `t`, `best` and what is made of them; `later` and `good` are the truth."""
    case: Case
    sweep: str
    all_held: np.ndarray         # a row for each setting, on every day

    @cached_property
    def held(self) -> np.ndarray:
        return self.all_held[:, :SEEN]

    @cached_property
    def returns(self) -> np.ndarray:
        return self.case.returns[:SEEN]

    @cached_property
    def seen(self) -> np.ndarray:
        """Each setting's daily profit beyond its own average holding."""
        return profits(self.held, self.returns)

    @cached_property
    def t(self) -> np.ndarray:
        return t_of(self.seen)

    @cached_property
    def best(self) -> int:
        return int(np.argmax(self.t))

    @cached_property
    def daily(self) -> np.ndarray:
        return self.seen[self.best]

    window = 1

    @cached_property
    def related(self) -> np.ndarray:
        """The best setting on each related fund."""
        return np.array([profits(self.held[self.best], r[:SEEN]) for r in self.case.related])

    @cached_property
    def later(self) -> dict:
        """What the best setting and the average of all settings made a year on the later years."""
        made = profits(self.all_held[:, SEEN:], self.case.returns[SEEN:])
        average = made.mean(0)
        return {"best": made[self.best].mean() * YEAR, "best_t": float(t_of(made[self.best])),
                "average": average.mean() * YEAR, "average_t": float(t_of(average)),
                "best_before": self.daily.mean() * YEAR}

    @cached_property
    def good(self) -> bool:
        """Whether the effect that was planted pays for the setting's trades on the later years."""
        return bool(profits(self.all_held[self.best, SEEN:], self.case.planted[SEEN:]).mean() > 0)


def strategy(case: Case, sweep: str = WIDE) -> Strategy | None:
    """None when fewer than two settings ever trade."""
    if sweep == NARROW:
        held = holdings(smooth(case.signal, SMOOTHINGS[0]), (-0.5, 0, 0.5), (0.5,))
    else:
        sharing = round(len(SMOOTHINGS) * case.world.share)
        held = np.concatenate([holdings(smooth(case.signal if i < sharing else case.other, days), LEVELS, GAPS)
                               for i, days in enumerate(SMOOTHINGS)])
    inside = held[:, :SEEN].mean(1)
    held = held[(inside > 0.05) & (inside < 0.95)]
    return Strategy(case, sweep, held) if len(held) > 1 else None
