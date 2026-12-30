"""One interface to the claims other than `return`, for the gates and the developer's outlook.

`Judge` measures an account by its claim. What `measure` returns goes back into `reading` (the
stress checks), `rules` (the screen and the strategy test) and `evidence`. Its own arithmetic is
only the choice of data: the plain mix's run and the benchmark fund's declines, each worked out once
for the bars it is needed on. `figures` gives every claim's figures for one account.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping

import numpy as np

from engine.sim.accounting import Inputs, Simulation
from engine.sim.measured import fund_starts
from . import claims, declines, steady
from .claims import FALLING, LOWER_RISK, RETURN, STEADY, Comparison
from .edge import daily_returns, fair_benchmark

# What the stress checks ask of a run, in words, and the names of the median rule's numbers.
ASKED = {RETURN: ("edge positive", "edge", "annual_edge"),
         LOWER_RISK: ("downside swings smaller than the fixed mix's and no more yearly return given up than that is worth, "
                      "within part of the margin of error",
                      "reduction in downside swings", "downside_reduction"),
         STEADY: ("yearly growth above cash over its variation higher than the fixed mix's and the plain mix's",
                  "gain in that figure", "steadiness_gain"),
         FALLING: ("growth above cash and above the fixed mix during the declines, and no more of it given back outside "
                   "them than is allowed", "growth beyond the fixed mix during the declines", "decline_edge")}
READ = {STEADY: ("steadiness", "over_mix", "over_plain", "share_beating_cash", "worst_stretch"),
        FALLING: ("declines", "declines_beating_cash", "above_cash", "beyond_mix", "outside")}


class CannotJudge(ValueError):
    """The settings and the data do not allow this claim to be judged at all."""


class Judge:
    """The measures of every claim for accounts on the same funds, settings and starting cash. `hold` gives
    the run of a mix held at some weights; left out, it is held in one go from the account's first bar."""

    def __init__(self, claim: str, settings: Mapping, benchmark_fund: str, starting_cash: float,
                 hold: Callable[[Mapping[str, float]], Simulation] | None = None):
        self.claim, self.settings, self.benchmark_fund = claim, settings, benchmark_fund
        self.starting_cash, self._hold = starting_cash, hold
        self._kept: dict = {}                    # {(what, id(inputs), start): (inputs, result)}

    def _once(self, what: str, inputs: Inputs, start: int, make):
        key = (what, id(inputs), start)
        if key not in self._kept:                # the inputs are kept too, so their id stays theirs
            self._kept[key] = (inputs, make())
        return self._kept[key][1]

    def _plain(self, run: Simulation, inputs: Inputs) -> np.ndarray:
        """The plain mix's daily returns on the run's bars, at the same costs."""
        weights = {fund: w for fund, w in self.settings["steady_growth"]["plain_mix"].items() if w > 0}
        if not weights or not set(weights) <= set(inputs.tradeable):
            raise CannotJudge("the plain mix of stocks and bonds (steady_growth.plain_mix) needs funds that are not "
                              "tradeable in this store")
        first = fund_starts(inputs.market, list(weights))
        if len(first) < len(weights) or max(first.values()) > run.start:
            raise CannotJudge("a fund of the plain mix (steady_growth.plain_mix) has no price yet where the measurement starts")
        hold = self._hold or (lambda weights: fair_benchmark(
            inputs, weights, starting_cash=self.starting_cash, start=run.start,
            every=self.settings["edge"]["fixed_mix_every_bars"]))
        return self._once("plain", inputs, run.start, lambda: daily_returns(hold(weights)))

    def _market(self, run: Simulation, inputs: Inputs) -> tuple[np.ndarray, np.ndarray]:
        """The benchmark fund's daily returns on the run's bars, and the decline each day belongs to."""
        def make():
            close = inputs.market.column(self.benchmark_fund, "close")[:run.start + len(run.equity)]
            have = np.isfinite(close) & (close > 0)
            last = np.maximum.accumulate(np.where(have, np.arange(len(close)), -1))
            price = np.where(last >= 0, close[np.maximum(last, 0)], np.nan)
            returns = np.nan_to_num(price[1:] / price[:-1] - 1)
            limits = self.settings["falling_markets"]
            return returns[run.start:], declines.declines_from(returns[None], run.start, limits["min_fall"],
                                                               limits["rise_to_end"])[0]
        return self._once("market", inputs, run.start, make)

    def measure(self, run: Simulation, mix: Simulation, inputs: Inputs, block: int, claim: str | None = None):
        claim = claim or self.claim
        if claim == LOWER_RISK:
            return claims.compare(run, mix, block, self.settings)
        strategy, other, cash = daily_returns(run), daily_returns(mix), run.cash_returns.to_numpy(float)[1:]
        if claim == STEADY:
            return steady.compare(strategy, other, self._plain(run, inputs), cash, block, self.settings)
        returns, days = self._market(run, inputs)
        return declines.compare(strategy, other, cash, returns, block, self.settings, days)

    def reading(self, found) -> tuple[bool, float, dict]:
        """(whether the claim stands, its size, its numbers) for the stress checks."""
        if isinstance(found, Comparison):
            change = found.numbers["downside_change"]
            return (claims.stands(found, self.settings), -math.inf if change is None else -change,
                    {k: found.numbers[k] for k in ("downside_change", "downside_t", "return_difference",
                                                   "return_may_be_given_up", "return_slack", "worst_fall", "mix_worst_fall")})
        return found.stands(), found.size, {k: found.numbers[k] for k in READ[self.claim]}

    def min_t(self) -> float:
        return self.settings[self.claim]["min_t"]

    def rules(self, found, bar: float, holdout: bool = False) -> dict[str, dict]:
        if isinstance(found, Comparison):
            return claims.rules(found, bar, self.settings)
        return found.rules(bar, holdout) if self.claim == FALLING else found.rules(bar)

    def test_costs(self, found, bar: float) -> dict:
        """The strategy test's rule at a multiple of the costs, {"passed", "rule", and numbers}."""
        if isinstance(found, Comparison):
            return claims.rules(found, bar, self.settings)["yearly_return"]
        holds, _size, numbers = self.reading(found)
        return {"passed": holds, "rule": ASKED[self.claim][0], **numbers}

    def too_few_declines(self, found, holdout: bool = False) -> bool:
        return self.claim == FALLING and not found.enough(holdout)

    def evidence(self, found, holdout_bars: int, bar: float, discount: float) -> dict:
        """The claim's part of gate 5. `discount`: the part of `bar` that a web source takes off."""
        if isinstance(found, Comparison):
            return claims.lower_risk_evidence(found, holdout_bars, bar, self.settings, discount)
        return found.evidence(holdout_bars, bar, discount)

    def kept(self) -> tuple[float, str]:
        """The part of the development result assumed to carry into the test, and what it is a part of."""
        if self.claim == LOWER_RISK:
            return self.settings["lower_risk"]["reduction_share"], "the reduction in downside swings"
        return self.settings[self.claim]["carried_share"], ("the growth over the fixed mix" if self.claim == STEADY else
                                                            "the growth beyond the fixed mix during the declines")

    def figures(self, comparison: Comparison, run: Simulation, mix: Simulation, inputs: Inputs, block: int) -> dict:
        """Every claim's figures for one account, as plain data. Those of steady growth are None when the plain mix
        cannot be formed. Neither they nor those of falling markets are measured on five-minute bars."""
        found = claims.figures(comparison, block)
        if run.interval == "5m":
            return {**found, "steady": None, "declines": None}
        try:
            found["steady"] = self.measure(run, mix, inputs, block, STEADY).numbers
        except CannotJudge:
            found["steady"] = None
        found["declines"] = self.measure(run, mix, inputs, block, FALLING).numbers
        return found
