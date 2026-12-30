"""How much spread and slippage the development edge can bear. For information only."""
from __future__ import annotations

import math
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import replace

from engine.sim.accounting import Inputs, simulate
from engine.sim.decisions import close_source
from .claims import RETURN
from .outlook import development_edge


def scale_costs(inputs: Inputs, multiple: float) -> Inputs:
    """Spread and slippage times the multiple, the dearer spread after the open on five-minute bars
    included. Commissions are unchanged."""
    costs = {fund: replace(c, rate=c.rate * multiple, open_rate=None if c.open_rate is None else c.open_rate * multiple)
             for fund, c in inputs.costs.items()}
    return replace(inputs, costs=costs)


def _edge_at(inputs: Inputs, make_source, params, multiple: float, start: int, starting_cash: float, settings: dict,
             timing: Mapping | None = None) -> float:
    """A task (engine/sim/walkforward.py): the yearly edge at a multiple of the costs."""
    scaled = scale_costs(inputs, multiple)
    source = make_source(params)
    try:
        run = simulate(scaled, source, start=start, starting_cash=starting_cash, **(timing or {}))
    finally:
        close_source(source)
    return development_edge(run, scaled, starting_cash=starting_cash, settings=settings).edge.annual_mean


def break_even_cost(inputs: Inputs, make_source, params=None, *, claim: str, start: int, starting_cash: float,
                    settings: dict | None, base_edge: float | None, runs=(), submit=None,
                    timing: Mapping | None = None) -> dict:
    """Re-use the base and any cost checks. Each new point gets a fresh strategy, `make_source(params)`, and a
    fixed mix at that run's own weights, from the first measured bar as in the stress gate.
    A failed simulation tells us nothing about the sign of the edge. With `submit`, a `Pool`'s, the
    points that are always needed run side by side. `timing`: simulate's schedule and placement_bars on
    five-minute bars."""
    if claim != RETURN:
        return {"breaks_even_at_cost_multiple": None,
                "break_even_note": f"Does not apply to {claim}. Its screen has its own rules."}
    if settings is None or base_edge is None:
        return {"breaks_even_at_cost_multiple": None, "break_even_note": "The development edge is unavailable."}

    known = {row["multiple"]: row.get("annual_edge") for row in runs}
    known[1] = base_edge
    zero_rates = all(cost.rate == 0 for cost in inputs.costs.values())

    def begun(multiple):
        """What gives the edge at this multiple when it is called."""
        if zero_rates:
            return lambda: base_edge
        args = params, multiple, start, starting_cash, settings, timing
        return submit(_edge_at, *args).result if submit else lambda: _edge_at(inputs, make_source, *args)

    def measure(*multiples):
        # a breach or a strategy error here, or a point that cannot be started, cannot fail a backtest or a gate
        under_way = {}
        for multiple in multiples:
            if multiple not in known:
                known[multiple] = None
                with suppress(Exception):
                    under_way[multiple] = begun(multiple)
        for multiple, edge in under_way.items():
            with suppress(Exception):
                known[multiple] = edge()
        edge = known[multiples[-1]]
        return edge if edge is not None and math.isfinite(edge) else None

    measure(0, 1, 2)
    edges = {str(m): measure(m) for m in (0, 1, 2)}

    def result(multiple, note):
        return {"breaks_even_at_cost_multiple": multiple, "annual_edge_at_cost_multiple": edges,
                "break_even_note": note}

    def unavailable(multiple):
        return result(None, f"Edge unavailable at {multiple:g} times spread and slippage.")

    if edges["0"] is None:
        return unavailable(0)
    if edges["0"] <= 0:
        return result(0, "No edge even with zero spread and slippage.")
    low = 0
    highest = max(2, max(settings["stress"]["cost_multiples"]))
    for high in sorted({1, 2, highest}):
        edge = measure(high)
        if edge is None:
            return unavailable(high)
        if edge <= 0:
            break
        low = high
    else:
        return result(None, f"Still an edge at {highest:g} times spread and slippage, the highest multiple tried.")

    # Four bisections suffice for tenths between consecutive integers. Always report
    # the tested upper end, even if the orders jump or the interval was wider.
    for _ in range(4):
        mid = round((low + high) / 2, 1)
        if not low < mid < high:
            break
        edge = measure(mid)
        if edge is None:
            return unavailable(mid)
        if edge > 0:
            low = mid
        else:
            high = mid
    return result(high, f"Edge positive at {low:g} times spread and slippage and gone at {high:g} times.")
