"""Run the account rules on the actual fills, stopping at the first breach."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from .accounting import Inputs, RuleBreach, Simulation, simulate
from .decisions import DecisionSource


@dataclass(frozen=True)
class ConstraintResult:
    permitted: bool
    bar: int | None = None
    rule: str | None = None
    detail: str | None = None
    run: Simulation | None = field(default=None, repr=False, compare=False)      # the whole run, when permitted


def check_constraints(inputs: Inputs, source: DecisionSource, settings: Mapping, *,
                      starting_cash: float, start: int = 0, schedule=None, placement_bars=None) -> ConstraintResult:
    """Use the mapping from constraints.yaml and the tradeable list in inputs. The strategy runs
    from cash at `start` (its first measured bar, engine/sim/measured.py).

    Only a long-only cash account is supported. A different account would need a
    different fill model. Configuration and strategy errors propagate to the caller.
    """
    for key, required in (("long_only", True), ("allow_shorting", False), ("allow_margin", False)):
        if settings.get(key, required) is not required:
            raise ValueError(f"the simulator requires {key}={required}")
    limit = settings["max_orders_per_week"]
    if limit is None:
        raise ValueError("max_orders_per_week is required")
    try:
        run = simulate(inputs, source, starting_cash=starting_cash, start=start, max_orders_per_week=limit,
                       schedule=schedule, placement_bars=placement_bars, enforce_flat=True)
    except RuleBreach as exc:
        return ConstraintResult(False, exc.bar, exc.rule, exc.detail)
    return ConstraintResult(True, run=run)
