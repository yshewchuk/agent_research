"""How much spread and slippage the development edge can bear. For information only."""
from __future__ import annotations

import math
from dataclasses import replace

from engine.sim.accounting import Cost, Inputs, simulate
from engine.sim.decisions import close_source
from .claims import RETURN
from .outlook import development_edge


def scale_costs(inputs: Inputs, multiple: float) -> Inputs:
    """Spread and slippage times the multiple. Commissions are unchanged."""
    costs = {fund: Cost(c.rate * multiple, c.per_order, c.per_share) for fund, c in inputs.costs.items()}
    return replace(inputs, costs=costs)


def break_even_cost(inputs: Inputs, make_source, *, claim: str, start: int, starting_cash: float,
                    settings: dict | None, base_edge: float | None, runs=()) -> dict:
    """Re-use the base and any cost checks. Each new point gets a fresh strategy and a
    fixed mix at that run's own weights, from the first measured bar as in the stress gate.
    A failed simulation tells us nothing about the sign of the edge."""
    if claim != RETURN:
        return {"breaks_even_at_cost_multiple": None,
                "break_even_note": f"Does not apply to {claim}. Its screen has its own rules."}
    if settings is None or base_edge is None:
        return {"breaks_even_at_cost_multiple": None, "break_even_note": "The development edge is unavailable."}

    known = {row["multiple"]: row.get("annual_edge") for row in runs}
    known[1] = base_edge
    zero_rates = all(cost.rate == 0 for cost in inputs.costs.values())

    def edge_at(multiple):
        scaled = scale_costs(inputs, multiple)
        source = make_source()
        try:
            run = simulate(scaled, source, start=start, starting_cash=starting_cash)
        finally:
            close_source(source)
        dev = development_edge(run, scaled, starting_cash=starting_cash, settings=settings)
        return dev.edge.annual_mean

    def measure(multiple):
        if multiple not in known:
            try:
                known[multiple] = base_edge if zero_rates else edge_at(multiple)
            except Exception:  # a breach or a strategy error here cannot fail a backtest or a gate
                known[multiple] = None
        edge = known[multiple]
        return edge if edge is not None and math.isfinite(edge) else None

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
