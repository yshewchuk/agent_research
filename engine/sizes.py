"""The size of a signal's move, and what a round trip costs, for return outcomes.

A rank correlation says that an order is there, not how much money is in it. `move_size` gives that
in basis points of the price paid, and draws no conclusion:

average_outcome      the mean outcome over the bars measured
high_less_average    how far the mean outcome lies from that where the signal is high ...
low_less_average     ... and where it is low: the sides of `high_low` (engine/payoff.py). For a group,
                     the funds in the highest and lowest fifth of each day's ranking against that
                     day's mean, averaged over the days

`trading_cost` stands beside it on the card, for the developer. A finder is never shown it: what a
trade costs depends on how the signal is traded, which is not decided yet (`without_costs`).

round_trip_cost      per fund, spread and slippage of one buy and one sale under the instance's
                     config/costs.yaml, as the simulator charges them. On five-minute bars the mean
                     over the windows measured, since a fill in a session's first bars costs more
commissions          cash per order and per share, where there are any; they have no size in basis
                     points without the size of the order
"""
from __future__ import annotations

import numpy as np

from .groups import group_outcomes, usable_days
from .outcomes import GroupSpec, outcome_values, return_window
from .payoff import high_and_low

BASIS_POINTS = 10_000.0
UNIT = "basis points"


def _sides(outcomes: np.ndarray, signal: np.ndarray) -> tuple[float, float | None, float | None] | None:
    """(mean, high less mean, low less mean) of one set of pairs. A signal with one value only has no
    sides; None without a pair."""
    usable = np.isfinite(signal) & np.isfinite(outcomes)
    if not usable.any():
        return None
    middle, sides = float(outcomes[usable].mean()), high_and_low(signal, usable)
    if sides is None:
        return middle, None, None
    return middle, float(outcomes[sides[0]].mean()) - middle, float(outcomes[sides[1]].mean()) - middle


def _round_trip(market, spec, cost, usable: np.ndarray | None) -> float | None:
    """In basis points. `usable`: the bars whose windows are measured, by position."""
    if cost is None:
        return None
    if market.clock is None:
        return 2 * cost.rate * BASIS_POINTS
    if usable is None or not len(usable):
        return None
    since_open = market.clock["since_open"]
    rates = [np.where(since_open[at[usable]] <= cost.open_bars, cost.open_rate, cost.rate) for at in return_window(market, spec)]
    return float((rates[0] + rates[1]).mean()) * BASIS_POINTS


def move_and_cost(market, signal: np.ndarray, spec, start: int = 0, costs: dict | None = None) -> dict:
    """{"move_size", "trading_cost"} for `signal` over bars `start` onwards. `costs`: {fund: Cost} as
    engine.sim.accounting.load_costs gives them, or None, and then `trading_cost` is None."""
    usable = None
    if isinstance(spec, GroupSpec):
        outcomes = group_outcomes(market, spec)[start:]
        values = np.asarray(signal, dtype=np.float64)[start:]
        found = [s for s in (_sides(outcomes[d], values[d]) for d in usable_days(values, outcomes)) if s]
        sizes = tuple(np.mean(found, axis=0)) if found else None
        funds = spec.symbols
    else:
        outcomes = outcome_values(market, spec)[start:]
        values = np.asarray(signal, dtype=np.float64)[start:]
        sizes = _sides(outcomes, values)
        usable = start + np.flatnonzero(np.isfinite(values) & np.isfinite(outcomes))
        funds = [s for s in (spec.symbol, spec.symbol_b) if s]
    names = ("average_outcome", "high_less_average", "low_less_average")
    size = {"unit": UNIT, **{k: None if v is None else float(v) * BASIS_POINTS
                             for k, v in zip(names, sizes or (None,) * 3)}}
    if not costs:
        return {"move_size": size, "trading_cost": None}
    cost = {"unit": UNIT, "round_trip_cost": {f: _round_trip(market, spec, costs.get(f), usable) for f in funds}}
    some = next(iter(costs.values()))
    if some.per_order or some.per_share:
        cost["commissions"] = {"per_order": some.per_order, "per_share": some.per_share}
    return {"move_size": size, "trading_cost": cost}


def without_costs(measurements):
    """Measurements as a finder reads them. `size_and_cost` is what cards from before `move_size` hold."""
    if not isinstance(measurements, dict):
        return measurements
    out = {k: v for k, v in measurements.items() if k not in ("trading_cost", "size_and_cost")}
    before = measurements.get("size_and_cost")
    if isinstance(before, dict):
        out["move_size"] = {k: v for k, v in before.items() if k not in ("round_trip_cost", "commissions")}
    return out
