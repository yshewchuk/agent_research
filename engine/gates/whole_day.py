"""A second comparison for strategies on five-minute bars. It is for the owner alone and decides nothing.

The comparison of the checks holds the same funds at the same times of day (engine/sim/time_of_day.py). A strategy that buys
the same amount at the same time every day has no edge there, even where that time of day pays. Here its average holding is
spread evenly instead: over the session, and for a strategy that carries something over night also over day and night. What it
earns beyond that, less its edge in the checks, is what its choice of the time of day brought.

The figures stand in the evaluation's record, beside its report. No gate, verdict or figure of the ranking reads them, and nothing
that an agent is shown holds them.
"""
from __future__ import annotations

from collections.abc import Mapping

from engine.sim.accounting import Inputs, Simulation
from engine.sim.time_of_day import Comparison, time_of_day

from .claims import Z90
from .edge import Edge, edge_of

SPREADS = {"session": "spread over the session", "day_and_night": "spread over day and night"}
PERIODS = {"development": "On development", "holdout": "In the final test, with the average sizes of development"}


def _figures(edge: Edge) -> dict:
    t = edge.t
    either = Z90 * abs(edge.annual_mean / t) if t else None
    return {"annual_edge": edge.annual_mean, "t": t,
            "range_90": None if either is None else [edge.annual_mean - either, edge.annual_mean + either]}


def measure(run: Simulation, inputs: Inputs, mix: Comparison, block: int, bars_per_year: int) -> dict:
    """{"present": the edge of the checks, "session": the edge over the holding spread over the session, "day_and_night": over
    day and night, where something is carried over night}. Each is {"annual_edge", "range_90", "t"}, by the same blocks of sessions,
    and the two spreads say what the time of day brought a year. `mix` is the comparison of the checks, with its sizes."""
    present = edge_of(run, mix, block, bars_per_year)
    found = {"present": _figures(present)}
    for name in SPREADS:
        if name == "day_and_night" and not mix.sizes.over_night:
            continue
        edge = edge_of(run, time_of_day(inputs, run, mix.sizes.spread(name == "day_and_night")), block, bars_per_year)
        found[name] = {**_figures(edge), "time_of_day_brought": edge.annual_mean - present.annual_mean}
    return found


def _row(what: str, figures: Mapping) -> str:
    reach = figures["range_90"]
    known = "no t-statistic" if reach is None else f"90% range {reach[0]:+.2%} to {reach[1]:+.2%}, t {figures['t']:.2f}"
    return f"  beyond the same funds {what}: {figures['annual_edge']:+.2%} a year ({known})"


def lines(evaluation: Mapping) -> list[str]:
    """For the owner's report and hand-off page. Nothing for a daily strategy."""
    if evaluation.get("interval") != "5m":
        return []
    if not evaluation.get("whole_day"):
        return ["Its average holding spread over the whole day: this record has no such comparison."]
    out = []
    for period, found in evaluation["whole_day"].items():
        spreads = [name for name in SPREADS if name in found]
        brought = " and ".join(f"{found[name]['time_of_day_brought']:+.2%} a year against the holding {SPREADS[name]}" for name in spreads)
        out += [f"{PERIODS[period]}, beside its average holding spread over the whole day (this decides nothing):",
                _row("at the same times of day, the edge of the checks", found["present"]),
                *(_row(SPREADS[name], found[name]) for name in spreads),
                f"  So its choice of the time of day brought {brought}, before costs."]
    return out
