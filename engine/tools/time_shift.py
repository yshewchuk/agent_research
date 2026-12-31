"""Does a strategy's money come from when its signals speak, or only from how it holds? The strategy run again with its
signals' values moved in time.

The code, its settings, the market and the costs stay. All its signals together speak some days late, so they keep their
pace and their relation to each other, and only their tie to what happened next is broken. What such versions earn
beyond their own fixed mix, they earn by the way the rule holds: by the prices that it reads itself, for the most part.

    strength = (own result - mean of the moved ones) / their standard deviation

It is the shuffle of a single signal (engine/ranking/shuffle.py), one step later: for the finished rule, on its whole account.

NOTHING LATER GETS IN. The shuffle moves values round, so the first days get values of much later ones. A rule that acts on
such a value would trade on prices that were still to come: an average over a year holds the days after the one it is
used on. Here a value is only ever used later than it was known, never earlier (`Late`). The first days then have none, so
all versions, the strategy's own among them, are measured from the same later day: a quarter of the measured days on. The
moves reach over that quarter. From there each version finds its signals as the strategy finds them on its first
day, with no earlier value to look back on.

WHAT IT CANNOT SEE. The signals and the rule were chosen on these same years, and a lucky fit beats its own moved versions as a
real one does. What the code takes from prices, from the calendar or from other series by itself does not move. And the strength
says how surely the signals' timing adds something, not how much: that is the own result beside the mean of the moved ones.

Daily bars, and the claims `return` and `lower_risk`. The figure is the one each is judged by (engine/gates): the yearly
edge over the fixed mix, and by how much the falling days are smaller than the mix's. The other two claims rest on a few long
stretches and declines, too few for a spread among moved versions to mean anything.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from ..gates.claims import LOWER_RISK, RETURN, compare
from ..gates.outlook import development_edge
from ..runner import StrategyError
from ..sim.accounting import Inputs, RuleBreach, simulate
from ..sim.decisions import close_source
from ..sim.stats import stats
from ..sim.walkforward import Pool
from .beside_mix import short

SETTING = "backtest_time_shift"      # in config/research.yaml: a developer may ask for it
MOVES = 40
LEAST_MOVE = 20                  # days, as for the shuffle of a single signal; the ranking is not for tools to read, so it is written out here
LEAST_RUN = 30                   # versions that must have run through, for a standard deviation
SHARE = 4                        # the moves reach over the first of so many equal parts of the measured days
LEAST_DAYS = 756                 # measured days a strategy needs: three years, of which the versions are measured on the last two and a bit
SEED = 20261230
FLAT = 1e-9                      # results that differ by less are the same
MEASURED = {RETURN: "annual_edge", LOWER_RISK: "downside_reduction"}
SAYS = {RETURN: "yearly return beyond its own fixed mix", LOWER_RISK: "how much smaller its falling days are than its own fixed mix's"}
NOTE = ("Does the money come from when the signals speak? The strategy was run again with all its signals' values some days late, "
        "a different number each time, and nothing else changed. `own` and the moved versions are measured on the same days, "
        "from measured_from on, each against its own fixed mix. strength = (own - moved_mean) / moved_spread, on the scale "
        "of a t-statistic. A moved_mean near own means that the money comes from how the rule holds, or from prices it reads "
        "itself, and not from what the signals knew. A high strength does not prove the edge: the signals and the rule were chosen on "
        "these same years, and a lucky fit beats its moved versions too: on made-up markets four in five strategies on lucky signals "
        "reached 2. It adds no trial: nothing is chosen among the moves.")
# the option of run_research_backtest, offered only where `backtest_time_shift` is on
OFFERED = ("\n\n`time_shift`: true asks whether the money comes from when the signals speak. The strategy is run 41 more times with its "
           "declared values, 40 of them with all its signals' values 20 days to a quarter of the years late, and the reply's `time_shift` "
           "sets its own result against theirs. It takes about as long as the rest of the backtest or longer, and adds no trial, so ask for it once "
           "you have a version that you would hand in.")
FIELD = {"type": "boolean", "description": "Optional: true to run it again with its signals moved in time."}


class NotMeasured(ValueError):
    """Why there is no strength for a strategy."""


@dataclass(frozen=True)
class Late:
    """Every signal's values `days` bars late, and none before bar `first`. With 0 days they are the strategy's own."""
    first: int
    days: int

    def __call__(self, signals: Mapping) -> dict:
        if not 0 <= self.days <= self.first:
            raise ValueError("a signal can only speak later than it did, by no more days than are left out")
        return {name: self._moved(values) for name, values in signals.items()}

    def _moved(self, values: np.ndarray | Mapping[str, np.ndarray]):
        if isinstance(values, Mapping):                          # one that ranks a group: a column for each fund
            return self(values)
        out = np.full(len(values), np.nan)
        out[self.first:] = values[self.first - self.days:len(values) - self.days]
        return out


def moves(measured: int, horizon: int = 0, count: int = MOVES, seed: int = SEED) -> tuple[int, list[int]]:
    """(how many of the measured days are left out at the start, the moves in days). One move is drawn from each of `count`
    equal stretches, so they are spread out and no two are the same."""
    left_out, least = measured // SHARE, max(LEAST_MOVE, horizon)
    if measured < LEAST_DAYS or left_out - least < count:
        raise NotMeasured(f"it has {measured} measured days, too few to move its signals over a quarter of them; "
                          f"{max(LEAST_DAYS, SHARE * (least + count))} are needed")
    ends = np.linspace(least, left_out + 1, count + 1).astype(int)
    return left_out, np.random.default_rng(seed).integers(ends[:-1], ends[1:]).tolist()


def _version(inputs: Inputs, make_source, options: Mapping, params: Mapping, late: Late, claim: str, settings: Mapping) -> dict:
    """A task (engine/sim/walkforward.py): the strategy from bar `late.first` on, with its signals that late."""
    source = make_source(dict(params), late)
    try:
        run = simulate(inputs, source, start=late.first, **options)
    finally:
        close_source(source)
    dev = development_edge(run, inputs, starting_cash=options["starting_cash"], settings=settings)
    edge, result = dev.edge.annual_mean, None
    if claim == LOWER_RISK:
        change = compare(run, dev.mix, dev.block, settings).numbers["downside_change"]
        result = None if change is None else -change
    whole = stats(run)
    return {"result": edge if claim == RETURN else result, "annual_edge": edge, "invested": whole["average_invested"],
            "orders": whole["orders"] / len(dev.edge.returns) * settings["bars_per_year"]}


def strength(own: float, moved: np.ndarray) -> tuple[float, float, float, float]:
    """(the strength, the mean of the moved ones, their standard deviation, the share of them that do better)."""
    spread = float(moved.std(ddof=1))
    if not spread > FLAT:
        raise NotMeasured("the moved versions all came out the same, so its signals do not change what it earns")
    return float(own - moved.mean()) / spread, float(moved.mean()), spread, float((moved > own).mean())


def longest_horizon(cards: Iterable[Mapping]) -> int:
    """The longest horizon among the signals of a strategy. No move is shorter."""
    found = [(card.get("outcome") or {}).get("horizon") or 0 for card in cards]
    if not found:
        raise NotMeasured("it reads no signal, so there is nothing to move")
    return max(found)


def time_shift(inputs: Inputs, make_source: Callable, params: Mapping, *, claim: str, start: int, horizon: int, settings: Mapping,
               options: Mapping, parallel: int = 1, apart: Callable | None = None, count: int = MOVES, seed: int = SEED) -> dict:
    """The strength and what it rests on; `versions` holds every moved one. `start` is the strategy's first measured bar,
    `horizon` the longest of its signals', and `make_source(params, change)` gives the strategy with its signals changed.
    Raises NotMeasured where there is none, and what the strategy's code raises in its own run."""
    if claim not in MEASURED:
        raise NotMeasured(f"the claim {claim} rests on a few long stretches of the years, too few to compare moved versions by")
    left_out, days = moves(len(inputs.market) - start, horizon, count, seed)
    first = start + left_out
    with Pool(inputs, make_source, parallel, apart) as pool:
        waiting = [pool.submit(_version, dict(options), dict(params), Late(first, k), claim, settings) for k in (0, *days)]
        try:
            own, versions, failed = waiting[0].result(), [], 0
        except RuleBreach as exc:
            raise NotMeasured(f"started on that later day, the strategy itself breaks a rule of the account: {exc.rule}") from None
        for k, one in zip(days, waiting[1:]):
            try:
                found = one.result()
            except (RuleBreach, StrategyError):              # a result about this version, not about the strategy
                found = None
            if found is None or found["result"] is None:
                failed += 1
            else:
                versions.append({"days": k, **found})
    if own["result"] is None:
        raise NotMeasured("its fixed mix has no falling day to compare with")
    if len(versions) < min(LEAST_RUN, count):
        raise NotMeasured(f"{failed} of the {count} moved versions broke a rule of the account or failed")

    def middle(name: str) -> float:
        return float(np.mean([v[name] for v in versions]))

    value, mean, spread, better = strength(own["result"], np.array([v["result"] for v in versions]))
    label = inputs.market.label
    return {"claim": claim, "measure": MEASURED[claim], "strength": value, "own": own["result"], "moved_mean": mean,
            "moved_spread": spread, "share_better": better, "moved": len(versions), "failed": failed,
            "shortest_move": min(days), "longest_move": max(days), "seed": seed,
            "measured_from": label(first), "measured_to": label(len(inputs.market) - 1), "bars": len(inputs.market) - first,
            **({} if claim == RETURN else {"annual_edge": own["annual_edge"], "moved_annual_edge": middle("annual_edge")}),
            "average_invested": own["invested"], "moved_average_invested": middle("invested"),
            "orders_a_year": own["orders"], "moved_orders_a_year": middle("orders"),
            "versions": versions}


def section(found: Mapping) -> dict:
    """`time_shift`'s result as the backtest's reply gives it: without a row for every move."""
    return {"note": NOTE, **{k: round(v, 2) if k == "strength" or k.endswith("orders_a_year") else short(v)
                             for k, v in found.items() if k not in ("versions", "seed")}}
