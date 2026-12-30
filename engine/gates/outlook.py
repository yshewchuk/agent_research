"""Gates 4 and 5, and the holdout's bar, as numbers worked out from a development run alone.

The screen (gate 4) and the evidence check (gate 5) see nothing but the development run, its
fair benchmark, the earlier holdout runs in its signal families and
the holdout's length. No trial count enters either. The gates take their numbers from the
functions here, and so does the developer's backtest (`engine.tools.outlook`), so what the
developer is shown and what the evaluator judges by cannot drift apart.

`outlook` gives all of it at once as plain data. `development_edge`, `screen`, `holdout_bar`,
`family_tests` and `evidence` are its parts, which the gates call one at a time.
"""
from __future__ import annotations

import math
import statistics
from collections.abc import Mapping
from dataclasses import dataclass

from engine.sim.accounting import Inputs, Simulation
from engine.sim.time_of_day import Comparison as TimeOfDayMix
from engine.sim.time_of_day import time_of_day
from .edge import (Edge, average_weights, bar_by_length, block_length, days_in, days_with_fills, edge_of, evidence_share,
                   fair_benchmark, holding_period, length_needed)

# The developer's backtest searches for the holdout length that would be enough more coarsely
# than the evaluator: with at most this many resamples, to within 1/precision. The search at
# the evaluator's settings can take several seconds on its own; the share at the holdout's
# actual length, which decides gate 5, is never coarsened.
QUICK_SEARCH = {"samples": 500, "precision": 20}

# what the evaluator would do with a strategy, judged by gates 4 and 5 and its family's tests alone
REJECTED_AT_SCREEN = "rejected_at_screen"
INSUFFICIENT_EVIDENCE = "insufficient_evidence"
NO_TESTS_LEFT = "no_tests_left"
TO_HOLDOUT = "holdout"


def z_upper(tail: float) -> float:
    """z(1 - tail), the standard normal quantile, computed from the tail so that a very small
    tail does not round to z(1)."""
    return -statistics.NormalDist().inv_cdf(tail)


@dataclass(frozen=True)
class DevelopmentEdge:
    """The development run's edge over its fair benchmark, as the audit gate measures it."""
    weights: dict[str, float]        # the run's average closing weights: the fair benchmark's mix
    holding_period: float            # bars, within edge.holding_period_bars
    block: int                       # the block length every t-statistic of the evaluation uses
    edge: Edge
    mix: Simulation | TimeOfDayMix   # the fair benchmark's own run


def development_edge(run: Simulation, inputs: Inputs, *, starting_cash: float, settings: Mapping,
                     mix: Simulation | TimeOfDayMix | None = None) -> DevelopmentEdge:
    """The edge of `run` (a simulation of `inputs` from the strategy's first measured bar,
    engine/sim/measured.py) over the fixed mix at its own average weights, on the same inputs
    and costs and from the same bar, with the block from its holding period. `mix` is that mix's
    run where it was not held in one go: the walk-forward test starts again from cash at every block.
    On five-minute bars the benchmark is the cost-free mix at the run's average weights by time of day, and
    the holding period counts sessions."""
    e = settings["edge"]
    weights = average_weights(run)
    holding = holding_period(run, e["holding_period_bars"])
    block = block_length(holding, e["min_block_bars"])
    if mix is None and run.interval == "5m":
        mix = time_of_day(inputs, run)
    elif mix is None:
        mix = fair_benchmark(inputs, weights, starting_cash=starting_cash, start=run.start,
                             every=e["fixed_mix_every_bars"])
    return DevelopmentEdge(weights, holding, block, edge_of(run, mix, block, settings["bars_per_year"]), mix)


def screen(edge: Edge, settings: Mapping) -> dict:
    """Gate 4: {"passed", "t", "level"}. The development edge's t-statistic must reach the
    fixed level `screen.min_t`; a missing t-statistic does not pass. No trial count enters."""
    level = float(settings["screen"]["min_t"])
    t = edge.t
    return {"passed": t is not None and t >= level, "t": t, "level": level}


def holdout_bar(prior_holdout_runs: int, settings: Mapping, discount: float = 0.0) -> tuple[float, int]:
    """(the holdout bar z(1 - alpha_holdout / k), k): k counts this run and the earlier
    holdout runs in any of the strategy's signal families. `discount`: the standard errors taken off
    the result because a web source had seen part of the holdout (engine/sources.py). Every
    statistic is compared with the bar alone, so they are added to it, which is the same thing."""
    k = max(0, int(prior_holdout_runs)) + 1
    return z_upper(settings["evidence"]["alpha_holdout"] / k) + discount, k


def family_tests(prior_holdout_runs: int, settings: Mapping) -> dict:
    """{"used", "limit", "left"}: the holdout runs already made in the strategy's signal
    families, the most a family gets (`holdout.max_tests_per_family`),
    and how many are left. With none left, the holdout is not run."""
    used = max(0, int(prior_holdout_runs))
    limit = int(settings["holdout"]["max_tests_per_family"])
    return {"used": used, "limit": limit, "left": max(0, limit - used)}


def evidence(edge: Edge, run: Simulation, holdout_bars: int, prior_holdout_runs: int, settings: Mapping, *,
             quick_search: bool = False, discount: float = 0.0) -> dict:
    """Gate 5's two checks, each as {"passed", and the numbers the gate reports}:
    {"edge_shows": ..., "position_changes": ...}. With quick_search (the developer's backtest,
    never the gate) the length that would be enough is searched as QUICK_SEARCH says, so it is
    approximate; every other number is the gate's."""
    ev = settings["evidence"]
    bar, k = holdout_bar(prior_holdout_runs, settings, discount)
    options = dict(share=ev["edge_share"], samples=ev["samples"], seed=ev["seed"])
    share = evidence_share(edge, holdout_bars - 1, bar, **options)
    needed, by_length = None, bar_by_length(bar, discount, holdout_bars)
    if share < ev["threshold"] and not quick_search:
        needed = length_needed(edge, by_length, threshold=ev["threshold"], start=holdout_bars,
                               limit=ev["max_holdout_bars"], **options)
    elif share < ev["threshold"]:
        # the full search found the holdout's own length short, so the quick one starts after it
        options["samples"] = min(ev["samples"], QUICK_SEARCH["samples"])
        needed = length_needed(edge, by_length, threshold=ev["threshold"],
                               start=min(holdout_bars + 1, ev["max_holdout_bars"]), limit=ev["max_holdout_bars"],
                               precision=QUICK_SEARCH["precision"], **options)
    return {
        "edge_shows": {"passed": share >= ev["threshold"], "share": share, "holdout_bars": holdout_bars, "bar": bar,
                       "holdout_runs_including_this": k, "holdout_bars_needed": needed,
                       "searched_up_to_bars": ev["max_holdout_bars"], "samples": ev["samples"],
                       "block_bars": edge.block},
        "position_changes": position_changes(run, holdout_bars, settings),
    }


def position_changes(run: Simulation, holdout_bars: int, settings: Mapping) -> dict:
    """Whether the holdout would hold enough bars (sessions on five-minute bars) with a fill, at the
    development rate."""
    rate = days_with_fills(run) / days_in(run)
    expected = rate * holdout_bars
    floor = settings["evidence"]["min_position_changes"]
    return {"passed": expected >= floor, "expected": expected, "development_rate": rate, "holdout_bars": holdout_bars,
            "holdout_bars_needed": math.ceil(floor / rate) if rate > 0 else None}


def expected_result(gate4: dict, checks: dict | None, tests: dict | None = None) -> str | None:
    """What the evaluator would do, judged by gates 4 and 5 and the family's tests alone:
    rejected at the screen, parked as insufficient evidence (also when the family has no tests
    left), or on to the holdout. None when gate 4 passes and gate 5's numbers are not known."""
    if not gate4["passed"]:
        return REJECTED_AT_SCREEN
    if checks is None:
        return None
    if not all(c["passed"] for c in checks.values()):
        return INSUFFICIENT_EVIDENCE
    if tests is not None and tests["left"] < 1:
        return NO_TESTS_LEFT
    return TO_HOLDOUT


def outlook(run: Simulation, inputs: Inputs, *, starting_cash: float, prior_holdout_runs: int,
            holdout_bars: int | None, settings: Mapping) -> dict:
    """Gates 4 and 5 for a development run, as plain data: {"edge", "screen", "evidence" (None
    without a holdout length), "family_tests", "expected"}. `settings` are resolved evaluation
    settings (`resolve_settings`); `holdout_bars` is the holdout's length as the evaluator
    counts it, at least 2."""
    dev = development_edge(run, inputs, starting_cash=starting_cash, settings=settings)
    gate4 = screen(dev.edge, settings)
    gate5 = None
    if holdout_bars is not None:
        if type(holdout_bars) is not int or holdout_bars < 2:
            raise ValueError("holdout_bars must be a whole number of at least 2")
        gate5 = evidence(dev.edge, run, holdout_bars, prior_holdout_runs, settings)
    tests = family_tests(prior_holdout_runs, settings)
    return {"edge": {**dev.edge.numbers(), "holding_period_bars": dev.holding_period,
                     "fair_benchmark_weights": dev.weights},
            "screen": gate4, "evidence": gate5, "family_tests": tests,
            "expected": expected_result(gate4, gate5, tests)}
