"""Made-up signals of known truth that have already passed what a real one has to pass.

A case is one fund and one signal, drawn together and thrown away unless the signal passes:

    the finder's bar      t of its rank correlation with the next h days' return, on the finder's years
    the unseen years      confirmed there by the rule in force (engine/heldback.py); this can be switched off

A lucky signal is the same draw with a planted effect of nothing. It goes through the same function and the
same bars as a real one, so what is left differs from a real signal by the truth alone. The finder claims the
direction it finds: a signal that leans the other way is turned round. A real effect found the wrong way round
is neither real as claimed nor lucky, and is dropped.

Prices.  Daily returns with fat tails and volatility in spells, and a small upward drift.
Signal.  Two slow parts of equal weight. The effect rides on the first one only. A setting that does not
         share the effect reads a version with another first part: it looks half like the signal and says nothing.
Effect.  The next day's return moves with the signal. `strength` is about the yearly Sharpe ratio of holding the
         fund when the signal is above its middle, against holding half of it all the time.
Related  funds share part of the moves, and `share` of the effect.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..heldback import Stretch, judge
from ..outcomes import OutcomeSpec

FINDER, UNSEEN, LATER = 1650, 750, 1750          # days: the finder's, those it never sees, those after all testing
DAYS = FINDER + UNSEEN + LATER
SEEN = FINDER + UNSEEN                           # what a check may look at
YEAR = 252
WARM_UP = 100
MEMORY = (0.85, 0.93, 0.97)                      # how much of a signal's value is left a day later
HORIZONS = (1, 5, 10, 20)
DAILY_MOVE, DRIFT = 0.01, 0.0003
RELATED, ALIKE = 3, 0.37                         # related funds, and how alike a rule's profits are on any two of them
BATCH, SMALL_BATCH = 1000, 200                   # signals drawn at a time: few lucky ones pass, and many real ones


@dataclass(frozen=True)
class World:
    """What is true of a signal. strength 0 is a lucky one."""
    strength: float
    share: float = 1.0           # the part of a sweep's settings that share the effect, and of the effect in related funds
    left: float = 1.0            # what is left of the effect after the finder's years

    @property
    def name(self) -> str:
        if not self.strength:
            return "lucky"
        return (f"{self.strength:g} a year" + ("" if self.share == 1 else f", {self.share:g} of settings")
                + ("" if self.left == 1 else f", {self.left:g} left later"))


@dataclass(frozen=True)
class Bars:
    finder_t: float = 2.0
    unseen: bool = True          # keep only what the unseen years confirm


@dataclass(frozen=True)
class Case:
    """A signal that passed, with everything drawn for it. A check may read bars before SEEN only: use `seen`."""
    world: World
    signal: np.ndarray           # one value a day
    other: np.ndarray            # the version read by settings that do not share the effect
    returns: np.ndarray          # the fund's
    related: np.ndarray          # a row for each related fund
    planted: np.ndarray          # the part of the fund's returns that is the effect: the truth, never for a check
    horizon: int
    finder_t: float
    unseen_t: float
    session: int = 0             # a random number that stands for the rest of its finder's session (checks.py)


def size_of(strength: float) -> float:
    """The move in the next day's return for a signal value one standard deviation high."""
    return strength / math.sqrt(YEAR) * DAILY_MOVE / 0.8


def prices(rng, paths: int, days: int, before: tuple | None = None) -> tuple[np.ndarray, tuple]:
    """Daily moves, a row for each path, with volatility in spells; and the state to go on from."""
    warm = 0 if before else WARM_UP
    shocks = rng.standard_t(5, size=(days + warm, paths)) / math.sqrt(5 / 3)
    level, last = before or (np.ones(paths), np.zeros(paths))
    for row in shocks:
        level = 0.03 + 0.09 * last ** 2 + 0.88 * level
        row *= np.sqrt(level)
        last = row
    return DAILY_MOVE * shocks[warm:].T, (level, last.copy())


def wander(rng, memory: np.ndarray, days: int, before: np.ndarray | None = None) -> np.ndarray:
    """Slow series of mean 0 and variance 1, a row for each entry of `memory`."""
    steps = rng.standard_normal((days, len(memory)))
    steps *= np.sqrt(1 - memory ** 2)
    now = rng.standard_normal(len(memory)) if before is None else before
    for row in steps:
        row += memory * now
        now = row
    return steps.T


def ranks(x: np.ndarray) -> np.ndarray:
    out = np.empty(x.shape)
    np.put_along_axis(out, np.argsort(x, axis=-1), np.arange(x.shape[-1], dtype=float), axis=-1)
    return out


def later_returns(returns: np.ndarray, horizon: int) -> np.ndarray:
    """The sum of the next `horizon` days' returns, for each day that has them all."""
    total = np.cumsum(returns, axis=-1)
    return total[..., horizon:] - total[..., :-horizon]


def finder_t(signal: np.ndarray, returns: np.ndarray, horizon: int) -> np.ndarray:
    """The rank correlation with later returns times the root of the independent windows, as on a card."""
    after = later_returns(returns, horizon)
    x, y = ranks(signal[..., :after.shape[-1]]), ranks(after)
    x -= x.mean(-1, keepdims=True)
    y -= y.mean(-1, keepdims=True)
    found = (x * y).sum(-1) / np.sqrt((x * x).sum(-1) * (y * y).sum(-1))
    return found * math.sqrt(after.shape[-1] / horizon)


def judged(signal: np.ndarray, returns: np.ndarray, horizon: int) -> tuple[float, bool]:
    """(t, confirmed) on the unseen years, by the rule in force and for a claim of higher returns."""
    def stretch(start, stop):
        after = later_returns(returns[start:stop], horizon)
        return Stretch(signal[start:start + len(after)], after, np.arange(len(after)), horizon)

    held = stretch(FINDER, SEEN)
    result = float(np.corrcoef(ranks(held.values), ranks(held.outcomes))[0, 1])
    block = judge(OutcomeSpec("forward_return", "FUND", horizon), stretch(0, FINDER), held, result)
    low, high = block["range_90"]
    return block["result_less_lean"] / ((high - low) / (2 * 1.6449)), low > 0


def draw(rng, world: World, bars: Bars) -> list[Case]:
    """Of a batch of signals drawn, those that passed."""
    count = SMALL_BATCH if world.strength else BATCH
    memory, horizons = rng.choice(MEMORY, count), rng.choice(HORIZONS, count)
    size = math.sqrt(2) * size_of(world.strength)              # on the first part, which is half of the signal's variance
    first, second = wander(rng, memory, FINDER), wander(rng, memory, FINDER)
    noise, state = prices(rng, count, FINDER)
    signal, planted = (first + second) / math.sqrt(2), np.zeros_like(noise)
    planted[:, 1:] = size * first[:, :-1]
    t = np.empty(count)
    for h in HORIZONS:
        use = horizons == h
        t[use] = finder_t(signal[use], (noise + planted)[use], h)
    keep = np.flatnonzero(np.abs(t) >= bars.finder_t if not world.strength else t >= bars.finder_t)
    if not len(keep):
        return []
    memory, rest = memory[keep], UNSEEN + LATER
    more, _ = prices(rng, len(keep), rest, tuple(s[keep] for s in state))
    noise = np.hstack([noise[keep], more])
    first = np.hstack([first[keep], wander(rng, memory, rest, first[keep, -1])])
    second = np.hstack([second[keep], wander(rng, memory, rest, second[keep, -1])])
    signal, planted = (first + second) / math.sqrt(2), np.zeros_like(noise)
    planted[:, 1:] = size * first[:, :-1]
    planted[:, FINDER + 1:] *= world.left
    turned = np.sign(t[keep])                                  # all 1 where there is an effect
    signal, second = signal * turned[:, None], second * turned[:, None]
    cases = []
    for i, k in enumerate(keep):
        returns = noise[i] + planted[i] + DRIFT
        unseen_t, confirmed = judged(signal[i], returns, int(horizons[k]))
        if bars.unseen and not confirmed:
            continue
        # two related funds are as alike as either is to this one
        beyond = (ALIKE - ALIKE ** 2) / (1 - ALIKE ** 2)
        own = rng.standard_t(5, size=(RELATED + 1, DAYS)) / math.sqrt(5 / 3) * DAILY_MOVE
        related = (ALIKE * noise[i] + math.sqrt(1 - ALIKE ** 2) * (math.sqrt(beyond) * own[0] + math.sqrt(1 - beyond) * own[1:])
                   + world.share * planted[i] + DRIFT)
        other = (wander(rng, memory[i:i + 1], DAYS)[0] + second[i]) / math.sqrt(2)
        cases.append(Case(world, signal[i], other, returns, related, planted[i], int(horizons[k]),
                          abs(float(t[k])), unseen_t, int(rng.integers(2 ** 62))))
    return cases
