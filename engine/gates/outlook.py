"""Gates 4 and 5 as numbers, worked out from a development run alone.

The trial adjustment (gate 4) and the evidence check (gate 5) see nothing but the development
run, its fair benchmark, the trial count, the earlier holdout runs on the same signals and the
holdout's length. The gates take their numbers from the functions here, and so does the
developer's backtest (`engine.tools.outlook`), so what the developer is shown and what the
evaluator judges by cannot drift apart.

`outlook` gives all of it at once as plain data. `development_edge`, `trial_adjustment`,
`holdout_bar` and `evidence` are its parts, which the gates call one at a time.
"""
from __future__ import annotations

import math
import statistics
from collections.abc import Mapping
from dataclasses import dataclass

from engine.sim.accounting import Inputs, Simulation
from .edge import (Edge, average_weights, block_length, edge_of, evidence_share, fair_benchmark, holding_period,
                   length_needed)

# The developer's backtest searches for the holdout length that would be enough more coarsely
# than the evaluator: with at most this many resamples, to within 1/precision. The search at
# the evaluator's settings can take several seconds on its own; the share at the holdout's
# actual length, which decides gate 5, is never coarsened.
QUICK_SEARCH = {"samples": 500, "precision": 20}

# what the evaluator would do with a strategy, judged by gates 4 and 5 alone
REJECTED_AT_TRIALS = "rejected_at_trial_adjustment"
INSUFFICIENT_EVIDENCE = "insufficient_evidence"
TO_HOLDOUT = "holdout"


def z_upper(tail: float) -> float:
    """z(1 - tail), the standard normal quantile, computed from the tail so that a tail as
    small as alpha over a very large trial count does not round to z(1)."""
    return -statistics.NormalDist().inv_cdf(tail)


@dataclass(frozen=True)
class DevelopmentEdge:
    """The development run's edge over its fair benchmark, as the audit gate measures it."""
    weights: dict[str, float]        # the run's average closing weights: the fair benchmark's mix
    holding_period: float            # bars, within edge.holding_period_bars
    block: int                       # the block length every t-statistic of the evaluation uses
    edge: Edge


def development_edge(run: Simulation, inputs: Inputs, *, starting_cash: float, settings: Mapping) -> DevelopmentEdge:
    """The edge of `run` (a simulation from bar 0 of `inputs`) over the fixed mix at its own
    average weights, on the same inputs and costs, with the block from its holding period."""
    e = settings["edge"]
    weights = average_weights(run)
    holding = holding_period(run, e["holding_period_bars"])
    block = block_length(holding, e["min_block_bars"])
    mix = fair_benchmark(inputs, weights, starting_cash=starting_cash, every=e["fixed_mix_every_bars"])
    return DevelopmentEdge(weights, holding, block, edge_of(run, mix, block, settings["bars_per_year"]))


def trial_adjustment(edge: Edge, trials: int, settings: Mapping) -> dict:
    """Gate 4: {"passed", "t", "trials", "alpha", "bar"}. The bar is z(1 - alpha / trials),
    with at least one trial; a missing t-statistic does not pass."""
    alpha = settings["trials"]["alpha"]
    trials = max(1, int(trials))
    bar = z_upper(alpha / trials)
    t = edge.t
    return {"passed": t is not None and t >= bar, "t": t, "trials": trials, "alpha": alpha, "bar": bar}


def holdout_bar(prior_holdout_runs: int, settings: Mapping) -> tuple[float, int]:
    """(the holdout bar z(1 - alpha_holdout / k), k): k counts this run and the earlier
    holdout runs on strategies from the same signals."""
    k = max(0, int(prior_holdout_runs)) + 1
    return z_upper(settings["evidence"]["alpha_holdout"] / k), k


def evidence(edge: Edge, run: Simulation, holdout_bars: int, prior_holdout_runs: int, settings: Mapping, *,
             quick_search: bool = False) -> dict:
    """Gate 5's two checks, each as {"passed", and the numbers the gate reports}:
    {"edge_shows": ..., "position_changes": ...}. With quick_search (the developer's backtest,
    never the gate) the length that would be enough is searched as QUICK_SEARCH says, so it is
    approximate; every other number is the gate's."""
    ev = settings["evidence"]
    bar, k = holdout_bar(prior_holdout_runs, settings)
    options = dict(share=ev["edge_share"], samples=ev["samples"], seed=ev["seed"])
    share = evidence_share(edge, holdout_bars - 1, bar, **options)
    needed = None
    if share < ev["threshold"] and not quick_search:
        needed = length_needed(edge, bar, threshold=ev["threshold"], start=holdout_bars,
                               limit=ev["max_holdout_bars"], **options)
    elif share < ev["threshold"]:
        # the full search found the holdout's own length short, so the quick one starts after it
        options["samples"] = min(ev["samples"], QUICK_SEARCH["samples"])
        needed = length_needed(edge, bar, threshold=ev["threshold"],
                               start=min(holdout_bars + 1, ev["max_holdout_bars"]), limit=ev["max_holdout_bars"],
                               precision=QUICK_SEARCH["precision"], **options)
    fill_bars = len({f.bar for f in run.fills})
    rate = fill_bars / len(run.equity)
    expected = rate * holdout_bars
    floor = ev["min_position_changes"]
    return {
        "edge_shows": {"passed": share >= ev["threshold"], "share": share, "holdout_bars": holdout_bars, "bar": bar,
                       "holdout_runs_including_this": k, "holdout_bars_needed": needed,
                       "searched_up_to_bars": ev["max_holdout_bars"], "samples": ev["samples"],
                       "block_bars": edge.block},
        "position_changes": {"passed": expected >= floor, "expected": expected, "development_rate": rate,
                             "holdout_bars": holdout_bars,
                             "holdout_bars_needed": math.ceil(floor / rate) if rate > 0 else None},
    }


def expected_result(trials: dict, checks: dict | None) -> str | None:
    """What the evaluator would do, judged by gates 4 and 5 alone: rejected at the trial
    adjustment, parked as insufficient evidence, or on to the holdout. None when gate 4
    passes and gate 5's numbers are not known."""
    if not trials["passed"]:
        return REJECTED_AT_TRIALS
    if checks is None:
        return None
    if not all(c["passed"] for c in checks.values()):
        return INSUFFICIENT_EVIDENCE
    return TO_HOLDOUT


def outlook(run: Simulation, inputs: Inputs, *, starting_cash: float, trials: int, prior_holdout_runs: int,
            holdout_bars: int | None, settings: Mapping) -> dict:
    """Gates 4 and 5 for a development run, as plain data: {"edge", "trial_adjustment",
    "evidence" (None without a holdout length), "expected"}. `settings` are resolved
    evaluation settings (`resolve_settings`); `holdout_bars` is the holdout's length as the
    evaluator counts it, at least 2."""
    dev = development_edge(run, inputs, starting_cash=starting_cash, settings=settings)
    gate4 = trial_adjustment(dev.edge, trials, settings)
    gate5 = None
    if holdout_bars is not None:
        if type(holdout_bars) is not int or holdout_bars < 2:
            raise ValueError("holdout_bars must be a whole number of at least 2")
        gate5 = evidence(dev.edge, run, holdout_bars, prior_holdout_runs, settings)
    return {"edge": {**dev.edge.numbers(), "holding_period_bars": dev.holding_period,
                     "fair_benchmark_weights": dev.weights},
            "trial_adjustment": gate4, "evidence": gate5, "expected": expected_result(gate4, gate5)}
