"""What a strategy is expected to earn from here, in percent a year beyond the comparison of its job.

    expected = (w x development sum - picked + unseen sum + support) / (w x development years + unseen years + caution)

This is the formula of the signals' expected strength (strength.py). A sum is a yearly result times its years.

    development sum   the weakest of what the checks on development data showed: as built, at the dearer costs, filled one
                      bar late, and the median of its nearby settings
    w                 how much a year on development counts beside an unseen one
    picked            the best of many lucky tries looks good by luck: a share of that, by the tries on record
    unseen sum        the final test, once its release is recorded, and the paper account, each year at full weight
    support           before its own results count, a strategy is expected to reach a share of what its signals could
                      earn together. That start weighs as much as `caution` years
    caution           years that count towards the start above, so a short record stays close to it

It is worked out twice, for the return and for the risk (what smaller swings than the mix's are worth in yearly return),
and the two are added up. Swings come back year after year and profits much less so, so the risk needs less caution.

A strategy's `noise` is how far one year's result lies from the next, in the same percent: picked, support and the range
are measured in it, so a wild strategy and a calm one are treated alike.
"""
from __future__ import annotations

import math
import statistics
from collections.abc import Iterable
from dataclasses import dataclass

RANGE = 1.6449                   # standard errors to each end of a 90% range


@dataclass(frozen=True)
class Settings:
    """`strategy_ranking` in config/data.yaml. Where the defaults come from: docs/ranking-strategies.md."""
    development_year: float = 0.5
    caution: float = 10.0
    risk_caution: float = 1.0
    picked: float = 0.5
    support: float = 0.3
    return_weight: float = 2.0
    # the owner's limits: a strategy beyond one is listed apart. None: no limit
    worst_day: float | None = None
    worst_fall: float | None = None
    orders_a_year: float | None = None


PARTS = ("development", "picked", "support", "test", "paper")


@dataclass(frozen=True)
class Expected:
    """In yearly return. `parts` add up to `expected`."""
    expected: float
    error: float
    parts: dict[str, float]

    @property
    def low(self) -> float:
        return self.expected - RANGE * self.error

    @property
    def high(self) -> float:
        return self.expected + RANGE * self.error


def lucky_best(tries: float) -> float:
    """How far the best of so many tries with nothing behind them lies above their middle, in margins of error (Blom)."""
    n = max(1.0, tries)
    return statistics.NormalDist().inv_cdf((n - 0.375) / (n + 0.25))


def worth(change: float, mix_return: float, weight: float) -> float:
    """The yearly return that swings smaller than the mix's by `change` (-0.2: a fifth smaller) are worth, by the evaluator's
    own rule (engine/gates/claims.py, may_be_given_up); below 0 for larger ones."""
    return max(mix_return, 0.0) * (1 - max(1 + change, 0.0) ** (1 / weight))


def together(strengths: Iterable[float]) -> float:
    """What independent signals could earn together: the root of the sum of their squares. One expected to earn nothing
    adds nothing."""
    return math.sqrt(sum(max(s, 0.0) ** 2 for s in strengths))


def expected(development: tuple[float, float], test: tuple[float, float], paper: tuple[float, float], noise: float,
             tries: float, strength: float, settings: Settings, caution: float) -> Expected:
    """Each stretch as (years, yearly result). `strength` is what the signals could earn together, in units of the noise."""
    w, (years, result) = settings.development_year, development
    below = w * years + test[0] + paper[0] + caution
    above = {"development": w * years * result,
             "picked": -w * settings.picked * lucky_best(tries) * math.sqrt(years) * noise,
             "support": caution * settings.support * strength * noise,
             "test": test[0] * test[1], "paper": paper[0] * paper[1]}
    if below <= 0:
        return Expected(0.0, math.inf, dict.fromkeys(PARTS, 0.0))
    parts = {name: value / below for name, value in above.items()}
    return Expected(sum(parts.values()), noise / math.sqrt(below), parts)
