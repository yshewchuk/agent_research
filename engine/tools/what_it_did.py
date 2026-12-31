"""What a strategy did, in the replies of run_research_backtest (`what_it_did`) and check_constraints (`did`).

Developers learned only after a long backtest that a rule never sold, or worked out by hand which fund earned the
result. Everything here is read from the full-period simulation and the outlook's fixed mix, which are there already: no
simulation, no strategy code and no trial. A view that cannot be worked out is {"unavailable": reason}; it
never makes a backtest fail.

A developer sees it only with `backtest_details: true` in config/research.yaml. It is then in the trial's record too.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from numbers import Real

import numpy as np

from ..gates.outlook import DevelopmentEdge
from ..sim.accounting import Inputs, Simulation
from ..sim.parts import parts_beyond
from ..sim.stats import BARS_PER_YEAR

SETTING = "backtest_details"
MOST_ROWS = 6                # funds with a row of their own; of more, the last row sums up the rest
LONG = 126                   # days, about half a year: a pause this long may be a fault of execution
MOST_NAMED = 3               # funds named in the line about faults
COLUMNS = ("fund", "orders", "days_held", "weight", "spells", "spell_bars", "first_day", "last_day", "yearly_costs", "yearly_edge")
NOTE = ("One row for each fund ever held, the largest first. days_held: share of all days. weight: the average while held. spell_bars: "
        "how long it was held at a time, in bars: lower quarter point, median, upper quarter point. yearly_costs and yearly_edge "
        "are shares of the account a year; the funds' yearly_edge and edge_from_cash_interest add up to the outlook's annual_edge.")
SESSIONS = (" A day is a session, and a fund is held on it if held at any time; a bar is five minutes. Funds held at once are the most at "
            "the same bar of that session: one fund after another counts as 1.")
CUT = " In orders_missed, `cash` counts buys cut to the cash there was."
FALLS = " Each decline runs to its low; over_cash and over_mix are log growth and add up to the outlook's above_cash and beyond_mix."
DECLINE_COLUMNS = ("first_day", "last_day", "benchmark_fund", "over_cash", "over_mix")


def _short(value: float | None) -> float | None:
    return None if value is None else round(float(value), 4) + 0.0


def _bars(value: float) -> float | int:
    return int(value) if value == int(value) else round(float(value), 1)


class Decisions:
    """A decision source that counts what the strategy asked for on the way."""

    def __init__(self, source):
        self.source, self.made, self.with_a_target = source, 0, 0

    def decide(self, bar, holdings):
        decision = self.source.decide(bar, holdings)
        self.made += 1
        self.with_a_target += isinstance(decision, Mapping) and any(isinstance(w, Real) and w > 0 for w in decision.values())
        return decision


def did(run: Simulation, inputs: Inputs, decisions: Decisions) -> dict:
    """For check_constraints: whether a permitted strategy does anything at all."""
    first, missed = run.fills[0] if run.fills else None, Counter(order.reason for order in run.unfilled)
    found = {"orders": len(run.fills), "first_fill": None if first is None else inputs.market.label(first.bar),
             "decisions": decisions.made, "decisions_with_a_target": decisions.with_a_target}
    if first is None:
        why = ("no decision gave any fund a weight above 0" if not decisions.with_a_target else
               f"{decisions.with_a_target} of {decisions.made} decisions gave a fund a weight above 0, but no order was filled "
               + (f"(orders missed: {_counted(missed)})" if missed else "(a weight can be too small for one whole share)"))
        found["warning"] = f"The strategy is permitted, but it does nothing: {why}. A backtest would show cash alone."
    return found


def _counted(missed: Mapping[str, int]) -> str:
    return ", ".join(f"{reason} {count}" for reason, count in sorted(missed.items()))


def what_it_did(run: Simulation, inputs: Inputs, dev: DevelopmentEdge | None, judge=None) -> dict:
    """`dev`: the edge as the outlook measured it, or None when the outlook is unavailable. `judge`: given for the claim
    `falling_markets`, whose declines then have a row each."""
    try:
        return _what_it_did(run, inputs, dev, judge)
    except Exception as exc:  # noqa: BLE001 - the view must never make a backtest fail
        return {"unavailable": f"what the strategy did could not be worked out ({type(exc).__name__})"}


def _what_it_did(run, inputs, dev, judge) -> dict:
    market, count, sessions = inputs.market, len(run.equity), run.interval == "5m"
    number = market.clock["session"][run.start:run.start + count] if sessions else np.arange(count)
    day = np.r_[0, np.cumsum(number[1:] != number[:-1])]                     # of each bar, counted from the start
    first_bar = np.flatnonzero(np.r_[True, day[1:] != day[:-1]])
    days = len(first_bar)

    def label(i):
        return (market.session_label if sessions else market.label)(run.start + int(first_bar[i]))

    held = {fund: run.shares[fund].to_numpy() > 0 for fund in run.shares if run.shares[fund].to_numpy().any()}
    held = dict(sorted(held.items(), key=lambda item: -run.weights[item[0]].mean()))
    together = np.maximum.reduceat(np.sum([np.zeros(count, dtype=int), *held.values()], axis=0), first_bar)
    order_days = np.array([day[fill.bar - run.start] for fill in run.fills], dtype=int)

    equity = (run.session_equity if sessions else run.equity).to_numpy(float)
    before = np.r_[run.starting_cash if sessions else equity[0], equity[:-1]]
    a_year = (BARS_PER_YEAR if dev is None else dev.edge.bars_per_year) / (days if sessions else days - 1)
    edges, from_cash = ({}, None) if dev is None else parts_beyond(inputs, run, dev.mix)

    rows, kept = [], {}
    for fund, on in held.items():
        fills = [(at, fill) for at, fill in zip(order_days, run.fills) if fill.fund == fund]
        on_days = np.flatnonzero(np.logical_or.reduceat(on, first_bar))
        turns = np.flatnonzero(np.diff(np.r_[False, on, False]))
        rows.append([fund, len(fills), len(on_days) / days, run.weights[fund].to_numpy()[on].mean(), len(turns) // 2,
                     [_bars(v) for v in np.percentile(turns[1::2] - turns[::2], (25, 50, 75))],
                     label(on_days[0]), label(on_days[-1]), sum(fill.cost / before[at] for at, fill in fills) * a_year,
                     None if dev is None else edges[fund].sum() * a_year])
        kept[fund] = (int(on_days[0]), on[-1] and all(fill.shares > 0 for _at, fill in fills))
    if len(rows) > MOST_ROWS:
        rest = rows[MOST_ROWS - 1:]
        rows = [*rows[:MOST_ROWS - 1], [f"{len(rest)} others", sum(r[1] for r in rest), *[None] * 6, sum(r[8] for r in rest),
                                        None if dev is None else sum(r[9] for r in rest)]]
    for row in rows:
        row[2:4], row[8:10] = map(_short, row[2:4]), map(_short, row[8:10])

    missed = Counter(order.reason for order in run.unfilled)
    out = {"note": NOTE + SESSIONS * sessions + CUT * ("cash" in missed), "columns": list(COLUMNS), "rows": rows,
           "edge_from_cash_interest": None if dev is None else _short(from_cash.sum() * a_year)}
    if held:
        start = int(np.flatnonzero(np.any(list(held.values()), axis=0))[0])
        out["first_position"] = {"day": market.label(run.start + start), "bars_after_start": start}
    else:
        out["first_position"] = None
    out["longest_in_cash"] = _longest(together == 0, label)
    out["share_of_days_by_funds_held_at_once"] = {**{str(k): _short(np.mean(together == k)) for k in range(3)},
                                          "3_or_more": _short(np.mean(together > 2))}
    out["most_orders_in_five_days"] = int(np.convolve(np.bincount(order_days, minlength=days), np.ones(5, dtype=int)).max())
    out["orders_missed"] = dict(sorted(missed.items()))
    if sessions:
        out["sessions_held_overnight"] = len(run.sessions_with_holdings)
    if fault := _fault(kept, order_days, together, days, label):
        out["looks_like_a_fault"] = fault
    if judge is not None and dev is not None:
        declines = judge.measure(run, dev.mix, inputs, dev.block).each()
        out["declines"] = {"columns": list(DECLINE_COLUMNS), "rows": [
            [label(a + 1), label(b + 1), *map(_short, figures)] for a, b, *figures in declines]}      # a return ends on the next day
        out["note"] += FALLS
    return out


def _longest(idle: np.ndarray, label) -> dict | None:
    """The longest stretch of days wholly in cash."""
    turns = np.flatnonzero(np.diff(np.r_[False, idle, False]))
    if not len(turns):
        return None
    at = int(np.argmax(turns[1::2] - turns[::2]))
    a, b = int(turns[2 * at]), int(turns[2 * at + 1]) - 1
    return {"days": b - a + 1, "first_day": label(a), "last_day": label(b)}


def _fault(kept: Mapping, order_days: np.ndarray, together: np.ndarray, days: int, label) -> str | None:
    """One line on what looks like a fault of execution, or None. `kept`: for each fund the first day it was held, and
    whether it never was sold."""
    if not kept:
        return "It never held a fund."
    found, first = [], int(np.flatnonzero(together)[0])
    if first > LONG:
        found.append(f"the first position came {first} days after the start")
    stuck = [(fund, since) for fund, (since, never_sold) in kept.items() if never_sold and days - since > LONG]
    if stuck:
        named = ", ".join(f"{fund} (since {label(since)})" for fund, since in stuck[:MOST_NAMED])
        more = f" and {len(stuck) - MOST_NAMED} more" if len(stuck) > MOST_NAMED else ""
        found.append(f"bought and never sold: {named}{more}")
    last, pauses = int(order_days[-1]), np.diff(np.r_[0, order_days])
    if days - 1 - last > max(LONG, int(pauses.max())):
        found.append(f"no order after {label(last)}, {days - 1 - last} days before the end")
    return f"This may be a fault of execution and not what you meant: {'; '.join(found)}." if found else None
