"""How much of a strategy's edge is left without the timing of its signals? The strategy run again with their values late.

The code, its settings, the market and the costs stay. In one view all its signals speak some days late together, so they keep their
pace and their relation to each other. In the others one signal is late by itself while the rest stay on time. Only the tie of the
late ones to what happened next is broken. What is measured is how much of the edge is left without it:

    left = mean result of the delayed versions / own result

All views use the same delays, so they can be compared. What is left with all signals late comes from the way the rule holds: from the
prices that it reads itself, for the most part.

NOTHING LATER GETS IN. The shuffle of a single signal moves values round, so the first days get values of much later
ones. A rule that acts on such a value would trade on prices that were still to come: an average over a year holds the days after the one
it is used on. Here a value is only ever used later than it was known, never earlier (`Late`). The first days then have none, so
all versions, the strategy's own among them, are measured from the same later day: a quarter of the measured days on. The
delays reach over that quarter. From there each version finds its signals as the strategy finds them on its first
day, with no earlier value to look back on.

WHAT IT DOES NOT SAY (`CAVEATS`). It cannot tell a lucky signal from a real one: both were chosen on these same years, and both lose their money
when they are late. docs/ranking-strategies.md, "The time shift", has the figures. It gives statistics and no verdict on a signal. A late signal still
steers its part of the rule, only badly: it is not the strategy built without that signal. So of two that say much the same each can look needed although one
would do; or, where either is enough for the rule, the other steps in. What the code takes from prices, from the calendar or from other series by
itself does not move.

ON FIVE-MINUTE BARS the signals speak whole sessions late: the value of 10:00 is one of 10:00 of an earlier session (`sessions_before`). Moved by
bars instead, the check would mix what the signal says with the time of day at which it says it. Where that session closed before this time of day, the value
comes from the last one before it that reached it: never from another time, and never from later. A value that the signal itself did not give, as where a bar is
missing, is none when it is late too. Measured days, delays and the days left out are whole sessions, and the mix is the one by time of day
(engine/sim/time_of_day.py).

The claims `return` and `lower_risk`; five-minute strategies have the first alone. The figure is the one each is judged by (engine/gates): the yearly
edge over the fixed mix, and by how much the falling days are smaller than the mix's. The other two claims rest on a few long
stretches and declines, too few to compare delayed versions by.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial

import numpy as np

from ..gates.claims import LOWER_RISK, RETURN, compare
from ..gates.outlook import development_edge
from ..outcomes import INTRADAY_MAX_HORIZON
from ..runner import StrategyError
from ..sim.accounting import Inputs, RuleBreach
from ..sim.stats import stats
from ..sim.walkforward import Pool, _run
from .beside_mix import short

SETTING = "backtest_time_shift"  # in config/research.yaml: a developer may ask for it
MOVES = 20                       # delays, the same ones in every view
LEAST_RUN = 15                   # versions of a view that must have run through
MAX_ALONE = 4                    # signals: with more of them, only all together are late. So at most 101 simulations
LEAST_MOVE = 20                  # days, as for the shuffle of a single signal; the ranking is not for tools to read, so it is written out here
SHARE = 4                        # the delays reach over the first of so many equal parts of the measured days
LEAST_DAYS = 756                 # measured days a strategy needs: three years, of which the versions are measured on the last two and a bit
LEAST_T = 1.0                    # t of the own result below which it is too near zero to take a share of
SEED = 20261230
FLAT = 1e-9                      # results that differ by less are the same
ALL = "all signals"
MEASURED = {RETURN: "annual_edge", LOWER_RISK: "downside_reduction"}
SAYS = {RETURN: "yearly return beyond its own fixed mix", LOWER_RISK: "how much smaller its falling days are than its own fixed mix's"}
WHAT = {RETURN: "the edge", LOWER_RISK: "what it takes off the falling days"}
CAVEATS = ("This cannot tell a lucky signal from a real one: one that was lucky in the tested years looks just as useful here, and two lucky ones look like "
           "two real ones. It says nothing about whether the edge will last. The 90% range shows how much the result varies between the delays, not how "
           "sure the answer is. Of two signals that say much the same, each can look as if the strategy could do without it, because the other steps in, "
           "or as if the strategy rested on it, although one would do. To learn whether a signal can go, run the strategy without it and compare.")
NOTE = ("The declared values were run again {count} times for each row with the signals named in `late` {low} to {high} days late and nothing else changed. "
        "All rows and `own` are measured on the same days, each version against its own fixed mix. `left` is `result` as a share of `own`; "
        "`range_90` holds 90% of the versions. It adds no trial: nothing is chosen among them.")
# the option of run_research_backtest, offered only where the setting is on
OFFERED = ("\n\n`time_shift`: true measures how much of the edge is left when all signals are read late, by 20 days to a quarter of the years, and, "
           f"with 2 to {MAX_ALONE} signals, when each one alone is. It takes {MOVES} simulations for each of these views, often longer than the rest of the backtest, "
           "and adds no trial. " + CAVEATS)
# the same two on five-minute bars, where a delay is so many whole sessions
SESSIONS_NOTE = ("The declared values were run again {count} times for each row with the signals named in `late` {low} to {high} sessions late, each value from "
                 "the same time of day, and nothing else changed. All rows and `own` are measured on the same sessions, each version against its own mix by "
                 "time of day. Late versions still pay their costs, so `left`, `result` as a share of `own`, can be well below zero; `range_90` holds 90% of the versions. It adds no trial: nothing is chosen among them.")
SESSIONS_OFFERED = ("\n\n`time_shift`: true measures how much of the edge is left when all signals are read late, by 20 sessions to a quarter of the years, always at "
                    f"the same time of day, and, with 2 to {MAX_ALONE} signals, when each one alone is. It takes {MOVES} simulations for each of these views, about 2 "
                    "minutes with one signal and 9 with four, and adds no trial. " + CAVEATS)
FIELD = {"type": "boolean", "description": "Optional: true to run it again with its signals late, together and one by one."}


class NotMeasured(ValueError):
    """Why there is no answer for a strategy."""


def sessions_before(clock: Mapping[str, np.ndarray], days: int) -> np.ndarray:
    """For each bar of a five-minute market the one whose value it reads when the signals are `days` sessions late: that of the same time of day in
    the session so many before its own, or in the last one before that which was still open then. -1 where there is none."""
    session, place = np.unique(clock["session"], return_inverse=True)[1], clock["since_open"]
    last = np.full((session[-1] + 1, place.max() + 1), -1)
    last[session, place] = np.arange(len(session))
    last = np.maximum.accumulate(last)                           # the last bar at each time of day up to the end of each session
    return np.where(session >= days, last[session - days, place], -1)


@dataclass(frozen=True)
class Late:
    """The signals' values `days` days late, and none before bar `first`. With 0 days they are the strategy's own. `only`: the one signal
    that is late, while the others speak on time; None for all of them. A five-minute market gives its `clock`, and the days are its sessions."""
    first: int
    days: int
    only: str | None = None

    def __call__(self, signals: Mapping, clock: Mapping[str, np.ndarray] | None = None) -> dict:
        before = self.first if clock is None else len(np.unique(clock["session"][:self.first]))
        if not 0 <= self.days <= before:
            raise ValueError("a signal can only speak later than it did, by no more days than are left out")
        if self.only is not None and self.only not in signals:
            raise ValueError(f"no signal {self.only}")
        source = None if clock is None else sessions_before(clock, self.days)[self.first:]
        return {name: self._moved(values, self.days if self.only in (None, name) else 0, source) for name, values in signals.items()}

    def _moved(self, values: np.ndarray | Mapping[str, np.ndarray], days: int, source: np.ndarray | None):
        if isinstance(values, Mapping):                          # one that ranks a group: a column for each fund
            return {fund: self._moved(column, days, source) for fund, column in values.items()}
        out = np.full(len(values), np.nan)
        if source is None or not days:
            out[self.first:] = values[self.first - days:len(values) - days]
        else:
            out[self.first:] = np.where(source < 0, np.nan, values[source])
        return out


def moves(measured: int, horizon: int = 0, count: int = MOVES, seed: int = SEED, unit: str = "days") -> tuple[int, list[int]]:
    """(how many of the measured days are left out at the start, the delays in days). One delay is drawn from each of `count`
    equal stretches, so they are spread out and no two are the same."""
    left_out, least = measured // SHARE, max(LEAST_MOVE, horizon)
    if measured < LEAST_DAYS or left_out - least < count:
        raise NotMeasured(f"it has {measured} measured {unit}, too few to move its signals over a quarter of them; "
                          f"{max(LEAST_DAYS, SHARE * (least + count))} are needed")
    ends = np.linspace(least, left_out + 1, count + 1).astype(int)
    return left_out, np.random.default_rng(seed).integers(ends[:-1], ends[1:]).tolist()


def _version(inputs: Inputs, make_source, options: Mapping, params: Mapping, late: Late, claim: str, settings: Mapping) -> dict:
    """A task (engine/sim/walkforward.py): the strategy from bar `late.first` on, with its signals that late. It is run as the
    backtest runs the strategy itself, so the same rules hold for it, the promise to end each session flat among them."""
    clock = inputs.market.clock
    change = late if clock is None else partial(late, clock=clock)
    run = _run(inputs, lambda declared: make_source(declared, change), options, params, late.first)
    dev = development_edge(run, inputs, starting_cash=options["starting_cash"], settings=settings)
    result, t = dev.edge.annual_mean, dev.edge.t
    if claim == LOWER_RISK:
        found = compare(run, dev.mix, dev.block, settings).numbers
        result, t = None if found["downside_change"] is None else -found["downside_change"], found["downside_t"]     # t is that of the smaller swings
    whole = stats(run)
    return {"result": result, "t": t, "annual_edge": dev.edge.annual_mean, "invested": whole["average_invested"],
            "orders": whole["orders"] / len(dev.edge.returns) * settings["bars_per_year"]}


def above_zero(own: float, t: float | None) -> bool:
    """Whether a share of the own result means anything."""
    return own > 0 and t is not None and t >= LEAST_T


def beside(own: float, t: float | None, delayed: np.ndarray) -> dict:
    """What the delayed versions of a view say. `left` and its range are shares of the own result, None where that is too near zero.
    `strength`: how many standard deviations the own result lies above their mean, None where they all came out the same."""
    low, high = np.quantile(delayed, (0.05, 0.95))
    mean, spread, shares = float(delayed.mean()), float(delayed.std(ddof=1)), above_zero(own, t)
    return {"result": mean, "range_90": [float(low), float(high)], "left": mean / own if shares else None,
            "left_range_90": [float(low) / own, float(high) / own] if shares else None,
            "spread": spread, "strength": (own - mean) / spread if spread > FLAT else None, "share_better": float((delayed > own + FLAT).mean())}


def longest_horizon(cards: Iterable[Mapping], interval: str = "1d") -> int:
    """The longest horizon among the signals of a strategy, in days. No move is shorter. A card counts it in bars."""
    a_day = INTRADAY_MAX_HORIZON if interval == "5m" else 1
    found = [math.ceil(((card.get("outcome") or {}).get("horizon") or 0) / a_day) for card in cards]
    if not found:
        raise NotMeasured("it reads no signal, so there is nothing to move")
    return max(found)


def alone(signals: Sequence[str]) -> list[str]:
    """The signals that are late by themselves too."""
    return list(signals) if 2 <= len(signals) <= MAX_ALONE else []


def time_shift(inputs: Inputs, make_source: Callable, params: Mapping, *, signals: Sequence[str], claim: str, start: int, horizon: int,
               settings: Mapping, options: Mapping, parallel: int = 1, apart: Callable | None = None, count: int = MOVES, seed: int = SEED) -> dict:
    """The strategy's own result and a view for all signals late and for each one late by itself, with every version. `start` is the strategy's
    first measured bar, `horizon` the longest of its signals' in days, and `make_source(params, change)` gives the strategy with its signals changed.
    Raises NotMeasured where there is no answer, and what the strategy's code raises in its own run."""
    if claim not in MEASURED:
        raise NotMeasured(f"the claim {claim} rests on a few long stretches of the years, too few to compare delayed versions by")
    market, five = inputs.market, inputs.market.clock is not None
    begins = np.arange(start, len(market))                       # the first bar of each measured day: on five-minute bars, of each whole session
    if five:
        begins = begins[market.clock["since_open"][start:] == 1]
    left_out, days = moves(len(begins), horizon, count, seed, "sessions" if five else "days")
    first = int(begins[left_out])
    with Pool(inputs, make_source, parallel, apart) as pool:
        def run(late: Late):
            return pool.submit(_version, dict(options), dict(params), late, claim, settings)

        ours, waiting = run(Late(first, 0)), {name: [run(Late(first, k, name)) for k in days] for name in (None, *alone(signals))}
        try:
            own = ours.result()
        except RuleBreach as exc:
            raise NotMeasured(f"started on that later day, the strategy itself breaks a rule of the account: {exc.rule}") from None
        if own["result"] is None:
            raise NotMeasured("its fixed mix has no falling day to compare with")
        views = [_view(name, own, zip(days, waiting[name]), min(LEAST_RUN, count)) for name in waiting]
    label = market.session_label if five else market.label
    return {"claim": claim, "measure": MEASURED[claim], "own": own["result"], "own_t": own["t"], "annual_edge": own["annual_edge"],
            "average_invested": own["invested"], "orders_a_year": own["orders"], "measured_from": label(first), "measured_to": label(len(market) - 1),
            **({"interval": "5m", "sessions": len(begins) - left_out} if five else {"bars": len(market) - first}),
            "delays": days, "seed": seed, "signals": list(signals), "views": views}


def _view(name: str | None, own: Mapping, waiting: Iterable, least: int) -> dict:
    versions, failed = [], 0
    for k, one in waiting:
        try:
            found = one.result()
        except (RuleBreach, StrategyError):                      # a result about this version, not about the strategy
            found = None
        if found is None or found["result"] is None:
            failed += 1
        else:
            versions.append({"days": k, **found})
    out = {"late": name or ALL, "versions": len(versions), "failed": failed}
    if len(versions) < least:
        return {**out, "unavailable": f"{failed} of the {failed + len(versions)} delayed versions broke a rule of the account or failed", "each": versions}
    return {**out, **beside(own["result"], own["t"], np.array([v["result"] for v in versions])),
            **{name: float(np.mean([v[k] for v in versions])) for name, k in (("annual_edge", "annual_edge"), ("average_invested", "invested"),
                                                                             ("orders_a_year", "orders"))}, "each": versions}


def answers(found: Mapping) -> list[str]:
    """The result in words: one sentence for all signals and one for each."""
    what, out = WHAT[found["claim"]], []
    unit = "points a year" if found["claim"] == RETURN else "percent"
    if not above_zero(found["own"], found["own_t"]):
        return [f"From {found['measured_from']} on {what} is itself {100 * found['own']:+.1f} {unit}, too near zero or below it, so how much of it is left "
                "without a signal's timing means nothing."]
    for v in found["views"]:
        whose = f"the timing of {v['late']}"
        if "unavailable" in v:
            out.append(f"Without {whose}: not measured, {v['unavailable']}.")
        elif v["spread"] <= FLAT and abs(v["left"] - 1) < 1e-6:
            out.append(f"Without {whose} nothing changes: all of {what} is left in every delayed version.")
        else:
            low, high = (f"{x:.0%}" for x in v["left_range_90"])
            left = f"{v['left']:.0%} of {what} is left" if v["left"] >= 0.005 else f"nothing of {what} is left"
            if v["left"] >= 1:
                left = f"{what} is no smaller: {v['left']:.0%} of it is left"
            out.append(f"Without {whose}, {left} (90% of the delayed versions lie between {low} and {high}).")
    if len(found["signals"]) > MAX_ALONE:
        out.append(f"It reads {len(found['signals'])} signals; each one by itself is only looked at up to {MAX_ALONE}.")
    return out


def section(found: Mapping) -> dict:
    """The result as a backtest's reply gives it: the answer first, what it does not say, then a row for each view."""
    def row(v: Mapping) -> dict:
        kept = {k: v[k] for k in ("late", "versions", "failed", "unavailable", "left", "left_range_90", "result", "range_90", "average_invested", "orders_a_year") if k in v}
        return {k: [short(x) for x in y] if isinstance(y, list) else y if isinstance(y, (str, int)) or y is None else
                round(y, 2) if k == "orders_a_year" else short(y) for k, y in kept.items()}

    note, counted = (SESSIONS_NOTE, "sessions") if found.get("interval") == "5m" else (NOTE, "bars")
    return {"answer": answers(found), "what_it_does_not_say": CAVEATS, "note": note.format(count=len(found["delays"]), low=min(found["delays"]), high=max(found["delays"])),
            "measure": found["measure"], "own": short(found["own"]), "average_invested": short(found["average_invested"]),
            "orders_a_year": round(found["orders_a_year"], 2), "measured_from": found["measured_from"], "measured_to": found["measured_to"],
            counted: found[counted], "delayed": [row(v) for v in found["views"]]}
