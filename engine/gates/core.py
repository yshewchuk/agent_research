"""The evaluator's gates as fixed code.

Gates 1 to 5 see only the development inputs, and all of them are worked out whatever comes out. What they find is a
fault, which rejects the strategy, or a weakness, which is recorded with its figures and rejects nothing
(engine/gates/findings.py). The holdout is released, once, only for a strategy without a fault, and only while its
signal families have tests left. Gate 6, the final test, is evidence and no verdict on the strategy: read to its end
without a fault it gives `tested`, whatever its figures (engine/gates/tested.py). A run that the machine stopped is
neither: gates 1 to 5 try it once more, and give no verdict if it is stopped again (engine/stops.py).

Every simulation of gates 1 to 5, the strategy's and each benchmark's, starts from cash on the
strategy's first measured bar (engine/sim/measured.py): the first bar by which every signal it
reads, or the signal's stand-in, has had a value and every fund it may hold has had a price. It is
worked out once, before gate 1, and kept as `Evaluation.measured_from`. The holdout run starts
on the holdout's first bar, or later by the same rule when a fund it may hold is first priced
inside the holdout; the holdout gate reports it as `first_bar`.

A strategy on five-minute bars (`Subject.timing`) goes through the same gates. One session is then the
unit of every count, return and t-statistic, its benchmark is the cost-free mix at its average weights
by time of day, and the thresholds are those of the `intraday` section (docs/intraday-design.md,
"Decided in slice 4"). It makes the `return` claim only.
"""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from numbers import Integral

import numpy as np

from engine.sandbox.market import MarketData
from engine.sim.accounting import Inputs, RuleBreach, Simulation, simulate
from engine.sim.benchmarks import compare_with_benchmarks
from engine.sim.constraints import check_constraints
from engine.sim.decisions import DecisionSource, InProcessSource, Params, close_source
from engine.sim.declared import undeclared_numbers
from engine.sim.funds import FUND_RULE, FundRecord
from engine.sim.measured import funds_from, may_hold
from engine.sim.schedule import MAX_OPEN_OFFSET, Schedule
from engine.sim.stats import stats
from engine.sim.time_of_day import Comparison as TimeOfDayMix
from engine.sim.time_of_day import buy_hold, time_of_day
from engine.stops import NotFinished, Stopped, stopped, twice, unless_stopped
from .claims import CLAIMS, FALLING, LOWER_RISK, RETURN, Z90, Comparison, compare
from .claims import figures as claim_figures
from .costs import break_even_cost, scale_costs
from .edge import (Edge, average_weights, daily_returns, days_in, days_with_fills, edge_of, fair_benchmark,
                   resampled_outcomes)
from .findings import (GATES, INSUFFICIENT, NO_TESTS_LEFT, NOT_FINISHED, NOT_RELEASED, REJECTED, TESTED,  # noqa: F401 - re-exported
                       TOO_FEW_DECLINES, read)
from .jobs import ASKED, Judge
from .outlook import development_edge, evidence, family_tests, holdout_bar, position_changes, screen
from .outlook import z_upper  # noqa: F401 - re-exported
from .plain_rule import compare_plain
from .risk import checked, maximum_risk, within
from .settings import SESSIONS, for_sessions, resolve_settings
from .whole_day import measure as whole_day

# A fresh decision source, with fresh strategy state, for these parameter values on this market.
SourceFactory = Callable[[Params, MarketData], DecisionSource]
# How a list of replays that do not depend on each other is run: `map` that returns a list, in order.
SideBySide = Callable[[Callable, list], list]


def _one_after_another(function: Callable, items: list) -> list:
    return [function(item) for item in items]


PASSED = "passed"                          # in records from before 29 December 2026 only; read as TESTED (tested.py)
# the check added to the gate in which a simulation held a fund outside Subject.allowed_funds
FUNDS_CHECK = "funds_named_by_signals"
FIVE_MINUTE_CLAIM = ("on five-minute bars only the claim `return` is checked so far, and no maximum risk can be declared; "
                     "the other claims need measures of their own there")
# the check on the maximum risk a strategy declared, added wherever a simulation could pass it
RISK_CHECK = "maximum_risk"


@dataclass(frozen=True)
class Timing:
    """When a five-minute strategy is asked to decide, and how many bars its orders then take to place."""
    schedule: Schedule
    placement_bars: int


@dataclass(frozen=True)
class Subject:
    make_source: SourceFactory
    declared: Params                 # the frozen parameter values
    code: str | None = None          # the strategy text, for the undeclared-number check
    reported: dict | None = None     # final_equity, total_return and orders the developer reported
    trials: int = 1                  # trials behind the strategy: reported at the screen, deciding nothing
    prior_holdout_runs: int = 0      # earlier holdout runs in any of the strategy's signal families
    # the only funds the strategy may hold (its signals' funds and their inverse funds), or None
    # for no such rule. Every simulation the gates run is guarded (engine/sim/funds.py).
    allowed_funds: frozenset[str] | None = None
    # the first development bar by which every signal the strategy reads, or its stand-in, has
    # had a value (engine.sim.measured.signals_from); bar 0 for a strategy whose signals all
    # have one from the start. The gates add the funds' part of the rule themselves.
    signals_from: int = 0
    # what the strategy claims (engine/gates/claims.py): the claim every gate from the stress
    # checks on judges, and no other
    claim: str = RETURN
    # the most the strategy says it will risk (engine/gates/risk.py), as a share of the account, or
    # None. A strategy that declares nothing is measured and never failed for it.
    max_risk: float | None = None
    # for an idea from the web (engine/sources.py): the standard errors taken off the holdout's result, by raising
    # the bar it is compared with, and how many of the holdout's first bars the source can have seen
    discount: float = 0.0
    seen_bars: int = 0
    # five-minute bars only, and what makes a strategy one of that track
    timing: Timing | None = None
    # checks of the audit gate that only the wiring can make (engine/evaluation.py), each with the fields of any
    # other check; called when the gate is reached
    audit_checks: Callable[[], list[dict]] | None = None


@dataclass(frozen=True)
class Evaluation:
    verdict: str                     # rejected, holdout_not_released, tested, or not_finished
    failure: dict | None             # {"gate": name, "checks": [names]} of the first gate that found a fault, and only its faults
    gates: list[dict]                # every gate reached, with its checks and numbers
    settings: dict                   # the thresholds in force
    holdout_released: bool
    # the first measured bar of the development inputs: every simulation of gates 1 to 5 started
    # there. Kept beside the report, not in it, so a report reads the same as before for a
    # strategy measured from bar 0.
    measured_from: int = 0
    # the claim judged, and every claim's figures side by side for each period reached
    # ({"development": ..., "holdout": ...}, engine.gates.jobs.Judge.figures). Kept beside the report too.
    claim: str = RETURN
    figures: dict = field(default_factory=dict)
    # maximum risk for each period reached (engine.gates.risk.maximum_risk), whatever was declared
    maximum_risk: dict = field(default_factory=dict)
    plain_rule: dict = field(default_factory=dict)  # owner only, for the lower-risk claim
    # five-minute bars: the strategy's average weights by time of day in development, which its final test and
    # its paper account are compared with (engine.sim.time_of_day.Sizes.as_dict)
    sizes: dict = field(default_factory=dict)
    # what the checks before the final test held against it, without being a fault (engine/gates/findings.py)
    weaknesses: list[dict] = field(default_factory=list)
    # what stopped the final test, for `not_finished` (engine/stops.py). Any error among the checks is the strategy's own.
    stopped: str | None = None
    # five-minute bars: the edge over the same holding spread over the whole day, for each period reached
    # (engine/gates/whole_day.py). For the owner only, so beside the report and never in it
    whole_day: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return _plain({"verdict": self.verdict, "failure": self.failure, "gates": self.gates,
                       "settings": self.settings, "holdout_released": self.holdout_released, "stopped": self.stopped})


class HoldoutAlreadyReleased(RuntimeError):
    pass


class HoldoutRejected(Exception):
    """Raised by a release function once the holdout counts as released, when what it released
    shows the strategy cannot be run on it as it was developed (a signal whose values on the
    development bars changed with later data). `evaluate` rejects at the holdout gate with
    `check` (made with the same fields as any other check) as its failed check."""

    def __init__(self, check: dict):
        super().__init__(check.get("rule"))
        self.check = check


def release_once(load: Callable[[], Inputs]) -> Callable[[], Inputs]:
    """Wrap a holdout loader so a second call fails. The wiring layer also marks the ledger."""
    used = False

    def release():
        nonlocal used
        if used:
            raise HoldoutAlreadyReleased("this holdout has already been released")
        used = True
        return load()

    return release


def in_process_factory(text: str, signals: Mapping[str, np.ndarray] | None = None) -> SourceFactory:
    """Trusted strategy text. Signals are given over the full market and cut to the market given."""
    def make(params, market):
        cut = {name: np.asarray(values, dtype=float)[:len(market)] for name, values in (signals or {}).items()}
        return InProcessSource(market, text, cut, params)

    return make


def cut_inputs(inputs: Inputs, stop: int) -> Inputs:
    """The inputs for bars [0, stop), copied, so nothing after the cap is reachable through them."""
    m = inputs.market
    if type(stop) is not int or not 0 < stop <= len(m):
        raise ValueError("the cut must leave at least one bar")
    market = MarketData(m.keys[:stop].copy(), m.calendar, m.symbols,
                        {k: v[:stop].copy() for k, v in m.arrays.items()}, m.store_kind,
                        clock=None if m.clock is None else {k: v[:stop].copy() for k, v in m.clock.items()},
                        placement_bars=m.placement_bars)
    splits = {bar: dict(events) for bar, events in inputs.splits.items() if bar < stop}
    return Inputs(market, inputs.tradeable, splits, dict(inputs.costs), inputs.cash_returns[:stop].copy())


def _extends(full: Inputs, development: Inputs) -> bool:
    n = len(development.market)
    a, b = full.market, development.market
    if (len(a) <= n or a.symbols != b.symbols or a.calendar != b.calendar or full.tradeable != development.tradeable
            or full.costs != development.costs or not np.array_equal(a.keys[:n], b.keys)
            or not np.array_equal(full.cash_returns[:n], development.cash_returns)
            or {k: v for k, v in full.splits.items() if k < n} != development.splits):
        return False
    if a.interval != b.interval or any(not np.array_equal(a.clock[k][:n], b.clock[k]) for k in b.clock or ()):
        return False
    return all(np.array_equal(a.arrays[k][:n], b.arrays[k], equal_nan=True) for k in b.arrays)


def days_of(market: MarketData, start: int = 0) -> int:
    """The days of a market from bar `start` on: its bars, or its sessions on five-minute bars."""
    if market.clock is None:
        return len(market) - start
    return len(np.unique(market.clock["session"][start:]))


def _constraint_limit(constraints: Mapping) -> int:
    for key, required in (("long_only", True), ("allow_shorting", False), ("allow_margin", False)):
        if constraints.get(key, required) is not required:
            raise ValueError(f"the simulator requires {key}={required}")
    limit = constraints.get("max_orders_per_week")
    if limit is None:
        raise ValueError("max_orders_per_week is required")
    return limit


def _check(name: str, passed: bool | None, rule: str, **numbers) -> dict:
    return {"name": name, "passed": passed, "rule": rule, "numbers": numbers}


def _gate(name: str, checks: list[dict], **numbers) -> dict:
    passed = all(c["passed"] is not False for c in checks)
    return {"gate": GATES.index(name) + 1, "name": name, "passed": passed, "checks": checks, "numbers": numbers}


def _error(exc: Exception) -> dict:
    """What a check records of a run that broke off. A run that the machine stopped is not the strategy's, and goes on up."""
    if stopped(exc) is not None:
        raise exc
    if isinstance(exc, RuleBreach):
        return {"breach": {"bar": exc.bar, "rule": exc.rule, "detail": exc.detail}}
    return {"error": f"{type(exc).__name__}: {exc}"}


def _plain(value):
    """Plain Python values: dicts, lists, str, int, float (NaN as None), bool and None."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (Integral, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if math.isnan(value) else float(value)
    if isinstance(value, complex):
        return str(value)
    return value


def _neighbours(declared: Params, steps) -> list[tuple[str, int | float, list[float]]]:
    """Each parameter moved by each step, down and up, one at a time, with the steps that
    lead to each distinct value. Integers are rounded; a value equal to the declared one is
    skipped, and steps that round to the same value share one run. If none moves an
    integer, try its two adjacent integers with an empty list of percentage steps."""
    rows = []
    signed = sorted({-s for s in steps} | set(steps))
    for name, original in declared.items():
        found: dict = {}
        for step in signed:
            value = original * (1 + step)
            if isinstance(original, Integral):
                value = round(value)
            if value != original:
                found.setdefault(value, []).append(step)
        if not found and isinstance(original, Integral):
            found = {original - 1: [], original + 1: []}
        rows.extend((name, value, found[value]) for value in found)
    return rows


@dataclass(frozen=True)
class _Reading:
    """One simulation measured by the strategy's claim, for the stress checks."""
    holds: bool                      # return: edge positive. The others: engine.gates.jobs.Judge.reading
    size: float                      # the annual edge, or the claim's own measure
    numbers: dict


@dataclass
class _Run:
    """What the gates share: the development inputs and the frozen strategy's base results."""
    subject: Subject
    development: Inputs
    settings: dict
    constraints: Mapping
    starting_cash: float
    benchmark_fund: str
    limit: int
    side_by_side: SideBySide = _one_after_another
    for_report: bool = True          # False leaves out what is only reported and decides nothing
    first: Simulation | None = None  # the account check's run, which the audit repeats
    base: Simulation | None = None
    weights: dict = field(default_factory=dict)
    block: int = 0
    edge: Edge | None = None
    funds: FundRecord | None = None
    start: int = 0                   # the first measured bar of the development inputs
    comparison: Comparison | None = None     # the base run beside its fair benchmark
    mix: Simulation | TimeOfDayMix | None = None     # that benchmark
    figures: dict = field(default_factory=dict)
    risks: dict = field(default_factory=dict)        # maximum risk for each period reached
    plain_rule: dict = field(default_factory=dict)
    whole_day: dict = field(default_factory=dict)    # five-minute bars: beside the holding spread over the whole day
    found: object = None             # the base run measured by a claim other than return
    funds_told: bool = False         # whether a gate has reported a fund outside the allowed ones
    judge: Judge = field(init=False)

    def __post_init__(self):
        self.judge = Judge(self.subject.claim, self.settings, self.benchmark_fund, self.starting_cash)

    @property
    def intraday(self) -> bool:
        return self.subject.timing is not None

    @property
    def unit(self) -> str:
        """What the gates count, in words."""
        return "sessions" if self.intraday else "bars"

    def timing(self, late: int = 0) -> dict:
        """simulate's options for when orders are decided and filled, every fill `late` bars later."""
        if self.intraday:
            timing = self.subject.timing
            return {"schedule": timing.schedule, "placement_bars": timing.placement_bars + late}
        return {"fill_delay": late} if late else {}

    @property
    def other_claim(self) -> bool:
        """Whether the claim is one of those engine/gates/jobs.py measures, and not `return`."""
        return self.subject.claim != RETURN

    def source(self, params: Params | None = None, market: MarketData | None = None) -> DecisionSource:
        chosen = dict(self.subject.declared if params is None else params)
        made = self.subject.make_source(chosen, self.development.market if market is None else market)
        return made if self.funds is None else self.funds.guard(made)

    def run(self, params=None, inputs: Inputs | None = None, late: int = 0, **options) -> Simulation:
        """A simulation from the first measured bar, unless `start` says otherwise."""
        inputs = self.development if inputs is None else inputs
        options.setdefault("start", self.start)
        source = self.source(params, inputs.market)
        try:
            return simulate(inputs, source, starting_cash=self.starting_cash, **self.timing(late), **options)
        finally:
            close_source(source)

    def edge_of(self, run: Simulation, inputs: Inputs | None = None) -> Edge:
        """The edge over the fixed mix at this run's own average weights, on the same inputs and
        costs and from the run's own first bar."""
        return edge_of(run, self.mix_of(run, inputs), self.block, self.settings["bars_per_year"])

    def mix_of(self, run: Simulation, inputs: Inputs | None = None) -> Simulation | TimeOfDayMix:
        """The fixed mix at this run's own average weights, on its inputs and from its first bar."""
        if self.intraday:
            return time_of_day(self.development if inputs is None else inputs, run)
        return fair_benchmark(self.development if inputs is None else inputs, average_weights(run),
                              starting_cash=self.starting_cash, start=run.start,
                              every=self.settings["edge"]["fixed_mix_every_bars"])

    def reading_of(self, run: Simulation, inputs: Inputs | None = None) -> _Reading:
        """This run measured by the strategy's claim, for the stress checks."""
        if self.other_claim:
            return self.claim_reading(self.measured(run, self.mix_of(run, inputs), inputs))
        return self.edge_reading(self.edge_of(run, inputs))

    def measured(self, run: Simulation, mix: Simulation, inputs: Inputs | None = None):
        """This run measured by a claim other than return."""
        return self.judge.measure(run, mix, self.development if inputs is None else inputs, self.block)

    def edge_reading(self, edge: Edge) -> _Reading:
        return _Reading(edge.mean > 0, edge.annual_mean, edge.numbers())

    def claim_reading(self, found) -> _Reading:
        return _Reading(*self.judge.reading(found))

    def try_reading(self, params=None, inputs=None, **options) -> tuple[_Reading | None, dict]:
        try:
            run = self.run(params, inputs, **options)
            if self.subject.max_risk is not None:
                highest = maximum_risk(run, self.development if inputs is None else inputs, self.settings)["highest"]
                self.risks["stress"] = max(highest, self.risks.get("stress", 0.0))
            reading = self.reading_of(run, inputs)
        except Exception as exc:  # a strategy error or breach under stress fails the check
            return None, _error(exc)
        return reading, reading.numbers


# Breaches of what the strategy may hold. A neighbour that stops on one of these is a value that is not
# allowed; the other breaches (a malformed decision, an unknown fund, a weight that is not a finite number) are
# failures of the strategy and count against it.
NOT_ALLOWED = ("tradeable", "long_only", "no_margin", "max_orders_per_week", FUND_RULE)


def _nearby(r: _Run, params: Params) -> tuple[_Reading | None, dict, bool]:
    """(reading, numbers, permitted) for one neighbour. Only the strategy's own run can be not
    permitted; a failure of the benchmark or of the reading counts like any other failure."""
    try:
        run = r.run(params)
    except RuleBreach as exc:
        return None, _error(exc), exc.rule not in NOT_ALLOWED
    except Exception as exc:
        return None, _error(exc), True
    try:
        reading = r.reading_of(run)
    except Exception as exc:
        return None, _error(exc), True
    return reading, reading.numbers, True


def _funds_from(r: _Run, inputs: Inputs) -> int:
    """The first bar of `inputs` by which every fund the strategy may hold has had a price."""
    bar = funds_from(inputs.market, may_hold(inputs.tradeable, r.subject.allowed_funds))
    if bar is None:
        raise ValueError("none of the funds the strategy may hold has a price on these inputs")
    return bar


def _measured_from(r: _Run) -> int:
    """The first measured bar of the development inputs: the bar the subject's signals allow,
    or a later one when a fund it may hold is first priced after that."""
    signals = int(r.subject.signals_from)
    if not 0 <= signals < len(r.development.market):
        raise ValueError("the subject's signals_from must be a bar of the development inputs")
    return max(signals, _funds_from(r, r.development))


def _account_fit(r: _Run) -> dict:
    def checked_run():
        source = r.source()
        try:
            return check_constraints(r.development, source, r.constraints, starting_cash=r.starting_cash,
                                     start=r.start, **r.timing())
        finally:
            close_source(source)

    try:
        result = twice(checked_run)
        r.first = result.run
    except NotFinished:
        raise
    except Exception as exc:
        return _gate("account_fit", [_check("account_rules", False, "the strategy runs and every order is "
                                            "permitted by the account rules", **_error(exc))])
    return _gate("account_fit", [_check("account_rules", result.permitted, "every order is permitted by the "
                                        "account rules", bar=result.bar, breach=result.rule, detail=result.detail)])


def _audit(r: _Run) -> dict:
    s = r.settings
    tolerance = s["audit"]["tolerance"]
    try:
        first = r.first                 # a fresh run of the same parameters on the same bars and limits
        second = twice(lambda: r.run(max_orders_per_week=r.limit, enforce_flat=True))
    except NotFinished:
        raise
    except Exception as exc:
        return _gate("audit", [_check("repeatable", False, "two fresh runs of the frozen parameters complete "
                                      "and agree exactly", **_error(exc))])
    same = first.fills == second.fills and np.array_equal(first.equity.to_numpy(), second.equity.to_numpy())
    summary = stats(first)
    rerun = {"final_equity": float(first.equity.iloc[-1]), "total_return": summary["total_return"],
             "orders": summary["orders"]}
    checks = [_check("repeatable", same, "two fresh runs of the frozen parameters agree exactly")]

    reported = r.subject.reported
    if reported is None:
        checks.append(_check("reproduces_report", None, "no developer statistics were given", rerun=rerun))
    else:
        missing = [k for k in rerun if k not in reported]
        ok = not missing and reported["orders"] == rerun["orders"] and all(
            isinstance(reported[k], (int, float)) and math.isclose(reported[k], rerun[k], rel_tol=tolerance,
                                                                    abs_tol=tolerance)
            for k in ("final_equity", "total_return"))
        checks.append(_check("reproduces_report", ok, f"final equity and total return within {tolerance:g}, "
                             "the same order count", rerun=rerun,
                             reported={k: reported.get(k) for k in rerun}, missing=missing))

    if r.subject.code is None:
        checks.append(_check("declared_numbers", None, "no strategy text was given"))
    else:
        try:
            found = [{"line": f.line, "value": f.value} for f in undeclared_numbers(r.subject.code)]
        except SyntaxError as exc:
            checks.append(_check("declared_numbers", False, "the strategy text parses", error=str(exc)))
        else:
            checks.append(_check("declared_numbers", not found, "no numbers outside the parameter declaration "
                                 "other than 0, 1 and -1", undeclared=found))

    if r.subject.audit_checks is not None:
        checks.extend(_check(c["name"], c["passed"], c["rule"], **c.get("numbers", {})) for c in r.subject.audit_checks())

    r.base = first
    dev = development_edge(first, r.development, starting_cash=r.starting_cash, settings=s)
    r.weights, holding, r.block, r.edge, r.mix = dev.weights, dev.holding_period, dev.block, dev.edge, dev.mix
    r.comparison = compare(first, dev.mix, r.block, s)
    r.figures["development"] = r.judge.figures(r.comparison, first, dev.mix, r.development, r.block)
    if not r.intraday:                  # a terrible day is not measured on five-minute bars yet
        r.risks["development"] = maximum_risk(first, r.development, s)
        checks.extend(_risk_check(r, r.risks["development"]["highest"], "in development"))
    if r.subject.claim == LOWER_RISK and r.for_report:
        r.plain_rule["development"] = compare_plain(first, r.development, r.comparison.block, s, r.limit)
    more = {}
    if r.intraday:
        more = {"counted_in": r.unit, "five_minute_bars": len(first.equity),
                "longest_holding_sessions": dev.mix.holding_sessions}
    if r.other_claim:
        r.found = r.measured(first, dev.mix)
        more = {r.subject.claim: r.found.numbers}
    return _gate("audit", checks, final_equity=rerun["final_equity"], total_return=rerun["total_return"],
                 orders=rerun["orders"], bars=days_in(first), bars_with_fills=days_with_fills(first),
                 average_weights=r.weights, holding_period_bars=holding, block_bars=r.block,
                 edge=r.edge.numbers(), **more)


def _risk_check(r: _Run, highest: float, where: str) -> list[dict]:
    """The check on the maximum risk the strategy declared; none when it declared nothing."""
    declared = r.subject.max_risk
    if declared is None:
        return []
    return [_check(RISK_CHECK, within({"highest": highest}, declared), f"maximum risk at most the {declared:.1%} declared, "
                   f"{where}", highest=highest, declared=declared)]


def _slow_strategy_checks(r: _Run) -> list[dict]:
    """The place for the slow-strategy rules: at most four tunable parameters, and the same
    rule run unchanged on markets it was not developed on. Out of scope for now."""
    return []


def with_missed_orders(stress: Mapping, i: int) -> dict:
    """simulate's options for the `i`-th replay with missed orders, here and before a hand-in (missed_orders.py)."""
    return {"missed_orders": stress["missed_order_probability"], "missed_seed": [stress["seed"], i]}


def _replay(r: _Run, kind: str, value) -> tuple:
    """One replay of the stress checks: (reading, numbers), and for a neighbour whether it is permitted."""
    st = r.settings["stress"]
    if kind == "costs":
        return r.try_reading(inputs=scale_costs(r.development, value))
    if kind == "late":
        return r.try_reading(late=value)
    if kind == "missed":
        return r.try_reading(**with_missed_orders(st, value))
    return _nearby(r, {**r.subject.declared, value[0]: value[1]})


class Replays:
    """The planned replays as one function of a plan's item, which `side_by_side` calls. It cannot be sent to another
    process, but `sent()` can, and `apart(inputs, make_source, sent, item)` there does the same."""

    def __init__(self, r: _Run):
        self.run = r

    def __call__(self, item: tuple) -> tuple:
        r = self.run
        mine = dataclasses.replace(r, risks={}, funds=None if r.funds is None else FundRecord(r.funds.allowed))
        mine.judge = r.judge                       # with what it has worked out so far
        found = unless_stopped(_replay, mine, *item)
        # a neighbour that holds a fund outside the allowed ones is a value that is not allowed, and no fault of the strategy
        breach = None if mine.funds is None or item[0] == "nearby" else mine.funds.breach
        return found, mine.risks.get("stress"), breach

    def sent(self) -> _Run:
        """The run without the market and the strategy's source, which the other process has, and without its results."""
        subject = dataclasses.replace(self.run.subject, make_source=None, audit_checks=None)
        return dataclasses.replace(self.run, subject=subject, development=None, side_by_side=_one_after_another,
                                   **dict.fromkeys(("first", "base", "comparison", "mix", "found")), figures={}, risks={}, plain_rule={})


def apart(inputs: Inputs, make_source: Callable[[Params], DecisionSource], sent: _Run, item: tuple) -> tuple:
    """A task of engine/sim/processes.py: one replay in a process of its own."""
    subject = dataclasses.replace(sent.subject, make_source=lambda params, _market: make_source(params))
    return Replays(dataclasses.replace(sent, subject=subject, development=inputs))(item)


def _replays(r: _Run, plan: list[tuple]) -> list[tuple]:
    """The results of the planned replays, in order. Each starts from cash with a fresh strategy, so they
    may run side by side, in other processes too. What a replay notes down (the maximum risk and a fund
    outside the allowed ones) comes back with its result and is put together in the order of the plan.
    One that the machine stopped is tried again once the others are done, alone."""
    results = []
    for item, found in zip(plan, r.side_by_side(Replays(r), plan)):
        if isinstance(found[0], Stopped):
            found = Replays(r)(item)
            if isinstance(found[0], Stopped):
                raise NotFinished(found[0].why)
        result, highest, breach = found
        results.append(result)
        if highest is not None:
            r.risks["stress"] = max(highest, r.risks.get("stress", 0.0))
        if breach is not None and r.funds.breach is None:
            r.funds.breach = breach
    return results


def _stress(r: _Run) -> dict:
    st = r.settings["stress"]
    base = r.claim_reading(r.found) if r.other_claim else r.edge_reading(r.edge)
    asked, sized, key = ASKED[r.subject.claim]
    checks = []

    multiples = [m for m in st["cost_multiples"] if m != 1]
    seeds = st["missed_order_seeds"]
    neighbours = _neighbours(r.subject.declared, st["nearby_steps"])
    late = st["fill_delay_bars"] if r.intraday else [st["fill_delay_bars"]]
    plan = [*(("costs", m) for m in multiples), *(("late", bars) for bars in late), *(("missed", i) for i in range(seeds)),
            *(("nearby", (name, value)) for name, value, _steps in neighbours)]
    replays = iter(_replays(r, plan))              # taken below in the order of the plan

    rows = []
    for multiple in st["cost_multiples"]:
        found, numbers = (base, base.numbers) if multiple == 1 else next(replays)
        rows.append({"multiple": multiple, **numbers})
        if multiple == st["cost_pass_multiple"]:
            at_pass = found
    checks.append(_check("costs", at_pass is not None and at_pass.holds,
                         f"{asked} at {st['cost_pass_multiple']:g} times spread and slippage", runs=rows))

    if r.intraday:
        rows = [{"bars_late": bars, "positive": found is not None and found.holds, **numbers}
                for bars, (found, numbers) in zip(late, replays)]
        checks.append(_check("late_fills", all(row["positive"] for row in rows), f"{asked} with every order filled "
                             f"{' and '.join(map(str, late))} five-minute bar(s) later", delays=rows))
    else:
        found, numbers = next(replays)
        checks.append(_check("late_fills", found is not None and found.holds,
                             f"{asked} with every order filled {st['fill_delay_bars']} bar(s) late", **numbers))

    rows, held = [], 0
    for _ in range(seeds):
        found, numbers = next(replays)
        held += found is not None and found.holds
        rows.append(numbers)
    share = held / seeds
    if r.other_claim:
        shown = {"share": share, "runs_missed": rows}
    else:
        shown = {"positive_share": share, "annual_edges": [n.get("annual_edge") for n in rows],
                 "errors": [n for n in rows if "annual_edge" not in n]}
    checks.append(_check("missed_orders", share >= st["missed_order_pass_share"],
                         f"{asked} in at least {st['missed_order_pass_share']:.0%} of {seeds} seeds with "
                         f"each order missed with probability {st['missed_order_probability']:g}", **shown))

    if r.for_report:
        resampled = resampled_outcomes(daily_returns(r.base), r.edge, samples=st["resampling_samples"], seed=st["seed"])
        checks.append(_check("resampling", None, "reported only", **resampled))

    rows, readings = [], []
    for name, value, steps in neighbours:
        found, numbers, permitted = next(replays)
        readings.append(found)
        # A value reached by a step that requires a positive edge requires it, whatever else reaches it.
        rows.append({"parameter": name, "value": value, "steps": steps,
                     **({"whole_number_step": True} if not steps else {}),
                     "positive_required": any(abs(step) in st["nearby_positive_steps"] for step in steps),
                     "permitted": permitted, **numbers})
    # A value that is not allowed is not a neighbour: it is left out of both rules. A parameter whose every
    # neighbour is left out is listed, and says nothing against the strategy.
    kept = [row for row in rows if row["permitted"]]
    sizes = [-math.inf if found is None else found.size for row, found in zip(rows, readings) if row["permitted"]]
    required = [found is not None and found.holds for row, found in zip(rows, readings)
                if row["permitted"] and row["positive_required"]]
    median = float(np.median(sizes)) if sizes else None
    tried = {row["parameter"] for row in rows}
    unchecked = sorted(set(r.subject.declared) - tried)
    refused = sorted(tried - {row["parameter"] for row in kept})
    ok = not kept or (all(required) and median >= st["nearby_median_share"] * base.size)
    none = {} if kept else {"note": "no parameter can be varied, so nothing was checked"}
    checks.append(_check("nearby_parameters", ok, f"{asked} at every permitted neighbour "
                         f"{'/'.join(f'±{s:.0%}' for s in st['nearby_positive_steps'])}, median permitted neighbour "
                         f"{sized} at least {st['nearby_median_share']:g} of the base {sized}", neighbours=rows,
                         tried=len(rows), not_permitted=len(rows) - len(kept),
                         parameters_without_permitted_neighbour=refused, **none,
                         **({"parameters_not_checked": unchecked} if unchecked else {}),
                         **{f"median_{key}": median if median is None or math.isfinite(median) else None,
                            f"base_{key}": base.size}))

    report = None
    if r.for_report:
        # the base run is the strategy's side: the audit has just found that a fresh run agrees with it exactly
        try:
            report = _beside(r) if r.intraday else compare_with_benchmarks(
                r.development, r.base, benchmark_fund=r.benchmark_fund, starting_cash=r.starting_cash,
                max_orders_per_week=r.limit)
            report = {name: {k: v for k, v in result.items() if k != "by_year"} for name, result in report.items()}
        except Exception as exc:
            report = _error(exc)
    rule = f"{asked} at one times costs" if r.other_claim else "edge over the fair benchmark positive at one times costs"
    checks.append(_check("benchmarks", base.holds, rule, fair_benchmark_weights=r.weights,
                         **{f"base_{key}": base.size}, report=report))

    if r.intraday:
        checks.append(_short_days(r))
    if r.subject.max_risk is not None:
        checks.extend(_risk_check(r, r.risks.pop("stress", 0.0), "with dearer, late and missed orders"))
    checks.extend(_slow_strategy_checks(r))
    return _gate("stress", checks)


def _beside(r: _Run) -> dict:
    """The accounts a five-minute strategy is shown beside: its benchmark fund bought and held, and its own mix."""
    held = buy_hold(r.development, r.benchmark_fund, r.start, starting_cash=r.starting_cash,
                    placement_bars=r.subject.timing.placement_bars, max_orders_per_week=r.limit)
    return {"strategy": stats(r.base), "buy_and_hold": stats(held), "time_of_day": r.mix.stats}


def _short_days(r: _Run) -> dict:
    """The edge with the short sessions left out. There are only a few a year, so what they paid is shown and
    not judged; whether the strategy copes with them is judged in the first gate, which runs them all."""
    clock, start = r.development.market.clock, r.base.start
    _, first = np.unique(clock["session"][start:], return_index=True)
    short = (clock["since_open"] + clock["to_close"])[start + first] < MAX_OPEN_OFFSET
    per_year = r.settings["bars_per_year"]
    without, on_them = (dataclasses.replace(r.edge, returns=r.edge.returns[which]) for which in (~short, short))
    return _check("short_days", without.mean > 0, "edge positive with the short sessions left out",
                  short_sessions=int(short.sum()), annual_edge=without.annual_mean,
                  short_sessions_add_a_year=float(on_them.returns.sum() / len(short) * per_year))


def _numbers(result: dict) -> dict:
    return {k: v for k, v in result.items() if k != "passed"}


def _rule_checks(found: dict[str, dict]) -> list[dict]:
    """The rules of a claim other than return as checks of a gate."""
    return [_check(name, part["passed"], part["rule"], **{k: v for k, v in part.items() if k not in ("passed", "rule")})
            for name, part in found.items()]


def _screen(r: _Run) -> dict:
    if r.other_claim:
        return _gate("screen", _rule_checks(r.judge.rules(r.found, r.judge.min_t())),
                     trials=int(r.subject.trials))
    # the numbers come from engine.gates.outlook, which the developer's backtest uses too
    found = screen(r.edge, r.settings)
    rule = f"development edge t-statistic at least {found['level']:g}"
    # the trial count is reported for information; it decides nothing
    return _gate("screen", [_check("edge_t", found["passed"], rule, **_numbers(found))],
                 trials=int(r.subject.trials))


def _with_funds_check(r: _Run, gate: dict) -> dict:
    """The gate, failed, when any simulation so far held a fund outside the allowed ones. Later gates do not repeat it."""
    if r.funds is None or r.funds.breach is None or r.funds_told:
        return gate
    r.funds_told = True
    check = _check(FUNDS_CHECK, False, "every simulation holds only the funds the strategy's signals name, their "
                   "inverse funds and cash", **r.funds.breach, allowed=sorted(r.funds.allowed))
    return {**gate, "passed": False, "checks": [*gate["checks"], check]}


def _holdout_bar(r: _Run) -> tuple[float, int]:
    return holdout_bar(r.subject.prior_holdout_runs, r.settings, r.subject.discount)


def _discounted(r: _Run) -> str:
    """What the rules say of the discount in the bar; nothing without one."""
    return f" + {r.subject.discount:.4g} for the bars its web source can have seen" if r.subject.discount else ""


def _parts_figures(r: _Run, full: Inputs, run: Simulation, comparison: Comparison) -> None:
    """The holdout's figures before and after the date of an idea from the web, apart; they decide nothing."""
    # a return needs two closes, except on five-minute bars, and the holdout run can start after the holdout's first bar
    skipped = days_of(full.market, len(r.development.market)) - days_in(run)
    cut = r.subject.seen_bars - skipped - (0 if r.intraday else 1)
    if r.subject.seen_bars:
        for name, part in (("holdout_seen", slice(None, max(0, cut))), ("holdout_after", slice(max(0, cut), None))):
            c = dataclasses.replace(comparison, strategy=comparison.strategy[part], mix=comparison.mix[part], cash=comparison.cash[part],
                                    fullest=None, mix_fullest=None)
            if len(c.strategy) > 1:
                r.figures[name] = claim_figures(c, r.block)

def _evidence(r: _Run, holdout_bars: int) -> dict:
    ev = r.settings["evidence"]
    if r.other_claim:
        bar, k = _holdout_bar(r)
        shows = r.judge.evidence(r.found, holdout_bars, bar, r.subject.discount)
        part, of = r.judge.kept()
        changes = position_changes(r.base, holdout_bars, r.settings)
        return _gate("evidence", [
            _check("claim_shows", shows["passed"],
                   f"share of resampled holdouts, with {part:g} of {of}, that pass every rule of the claim at a bar of z(1 - {ev['alpha_holdout']:g} / {k}){_discounted(r)} "
                   f"is at least {ev['threshold']:g}", holdout_runs_including_this=k, **_numbers(shows)),
            _check("position_changes", changes["passed"], "expected bars with a fill in the holdout at least "
                   f"{ev['min_position_changes']}", **_numbers(changes))])
    found = evidence(r.edge, r.base, holdout_bars, r.subject.prior_holdout_runs, r.settings, discount=r.subject.discount)
    shows, changes = found["edge_shows"], found["position_changes"]
    return _gate("evidence", [
        _check("edge_shows", shows["passed"],
               f"share of resampled holdouts, with {ev['edge_share']:g} of the edge, whose t-statistic reaches "
               f"z(1 - {ev['alpha_holdout']:g} / {shows['holdout_runs_including_this']}){_discounted(r)} is at least "
               f"{ev['threshold']:g}", **_numbers(shows)),
        _check("position_changes", changes["passed"],
               f"expected {r.unit} with a fill in the holdout at least {ev['min_position_changes']}", **_numbers(changes)),
    ])


def _as_strength(checks: list[dict]) -> list[dict]:
    """The checks that say how strong the result of the final test was: each keeps its figures and whether it clears its
    bar, and decides nothing."""
    return [_check(c["name"], None, c["rule"], clears_bar=c["passed"], **c["numbers"]) for c in checks]


def _outcome(r: _Run, checks: list[dict], run: Simulation, k: int) -> dict:
    """The final test for its reader: what it came to a year beyond the fixed mix with a 90% range, over how many years,
    the how-manieth test of its family it is, and whether it clears every bar of its job.

    The yearly result is the mean daily edge over a year; for lower risk the difference of the compounded yearly returns, and
    for falling markets the growth beyond the mix during the declines, spread over all years."""
    found, years = r.figures["holdout"], days_in(run) / r.settings["bars_per_year"]
    d, declines = found["difference"], found["declines"]
    if r.subject.claim == LOWER_RISK:
        result, reach = d["yearly_return"], d["yearly_return_range_90"]
    else:
        result, t = d["annual_edge"], d["edge_t"]
        if r.subject.claim == FALLING:
            result, t = declines["beyond_mix"], declines["beyond_mix_t"]
            result = None if result is None else result / years
        either = Z90 * abs(result / t) if result is not None and t else None
        reach = None if either is None else [result - either, result + either]
    return {"yearly_result": result, "yearly_result_range_90": reach, "years": years, "holdout_runs_including_this": k,
            "clears_bar": all(c["numbers"].get("clears_bar", c["passed"]) for c in checks)}


def _holdout(r: _Run, full: Inputs) -> dict:
    cap = len(r.development.market)
    bar, k = _holdout_bar(r)
    # From the holdout's first bar: every signal had a value by then, or gates 1 to 5 had no bar to
    # measure from. From a later bar when a fund it may hold is first priced inside the holdout.
    start = max(cap, _funds_from(r, full))
    try:
        run = r.run(inputs=full, start=start, max_orders_per_week=r.limit, enforce_flat=True)
    except Exception as exc:
        return _gate("holdout", [_check("account_rules", False, "the holdout run completes within the account "
                                        "rules", **_error(exc))])
    if r.intraday:
        mix = time_of_day(full, run, r.mix.sizes)      # the average weights of development, fixed before the test
        beyond = r.mix.sizes.weight_beyond(full, run)
        if r.for_report:
            r.whole_day["holdout"] = whole_day(run, full, mix, r.block, r.settings["bars_per_year"])
    else:
        mix = fair_benchmark(full, r.weights, starting_cash=r.starting_cash, start=start,
                             every=r.settings["edge"]["fixed_mix_every_bars"])
        beyond = sum(weight for fund, weight in average_weights(run).items() if not r.weights.get(fund))
    edge = edge_of(run, mix, r.block, r.settings["bars_per_year"])
    t = edge.t
    summary = stats(run)
    if not r.intraday:
        r.risks["holdout"] = maximum_risk(run, full, r.settings)
    if r.subject.claim == LOWER_RISK:
        r.plain_rule["holdout"] = compare_plain(run, full, r.comparison.block, r.settings, r.limit,
                                                r.plain_rule["development"])
    if r.other_claim:
        return _claim_holdout(r, full, run, bar, k, summary)
    comparison = compare(run, mix, r.block, r.settings)
    r.figures["holdout"] = r.judge.figures(comparison, run, mix, full, r.block)
    _parts_figures(r, full, run, comparison)
    checks = _as_strength([_check("edge_t", t is not None and t >= bar,
                                  f"holdout edge t-statistic at least z(1 - "
                                  f"{r.settings['evidence']['alpha_holdout']:g} / {k}){_discounted(r)}",
                                  bar=bar, fair_benchmark_weights=r.weights, **edge.numbers())])
    outcome = _outcome(r, checks, run, k)
    if not r.intraday:
        checks.extend(_risk_check(r, r.risks["holdout"]["highest"], "in the test"))
    return _gate("holdout", checks, first_bar=start, bars=days_in(run), orders=summary["orders"],
                 total_return=summary["total_return"], max_drawdown=summary["max_drawdown"], **outcome, **_beyond_the_mix(beyond, r))


def _beyond_the_mix(weight: float, r: _Run) -> dict:
    """How much of the account the test held on average where the mix, which has the average weights of development, holds
    only cash; and what that means, where it is not nothing."""
    where = "funds or in sessions of a length" if r.intraday else "funds"
    note = (f"on average {weight:.2%} of the account was in {where} that the strategy never held in development; the mix holds "
            "cash there, so what those holdings earned beyond cash counts as edge")
    return {"held_beyond_the_mix": weight, **({"note": note} if weight else {})}


def _claim_holdout(r: _Run, full: Inputs, run: Simulation, bar: float, k: int, summary: dict) -> dict:
    """The strategy test of a claim other than return: the same rules on the test's bars, and once more at a
    multiple of the costs: the yearly return for lower risk, whether the claim stands for the others. The mix holds the run's own average weights in the test, not
    the development ones: against those, a strategy that merely held less in the test would seem calmer
    (docs/evaluation.md)."""
    mix = r.mix_of(run, full)
    comparison = compare(run, mix, r.block, r.settings)
    r.figures["holdout"] = r.judge.figures(comparison, run, mix, full, r.block)
    _parts_figures(r, full, run, comparison)
    checks = _as_strength(_rule_checks(r.judge.rules(r.measured(run, mix, full), bar, holdout=True)))
    multiple = r.settings["stress"]["cost_pass_multiple"]
    dear = scale_costs(full, multiple)
    try:
        again = r.run(inputs=dear, start=run.start, max_orders_per_week=r.limit)
        found = r.judge.test_costs(r.measured(again, r.mix_of(again, dear), dear), bar)
        dear_check = _as_strength(_rule_checks({"costs": found}))[0]
    except Exception as exc:
        dear_check = _check("costs", False, "the run completes", **_error(exc))
    dear_check["rule"] += f", at {multiple:g} times spread and slippage"
    checks.append(dear_check)
    return _gate("holdout", [*checks, *_risk_check(r, r.risks["holdout"]["highest"], "in the test")],
                 first_bar=run.start, bars=len(run.equity), orders=summary["orders"],
                 total_return=summary["total_return"], max_drawdown=summary["max_drawdown"],
                 fair_benchmark_weights=average_weights(run), **_outcome(r, checks, run, k))


def evaluate(subject: Subject, development: Inputs, *, release_holdout: Callable[[], Inputs] | None,
             settings: Mapping | None = None, constraints: Mapping, starting_cash: float, holdout_bars: int,
             benchmark_fund: str | None = None, side_by_side: SideBySide | None = None,
             for_report: bool = True, despite_weaknesses: bool = False,
             before_release: Callable[[list[dict]], None] | None = None) -> Evaluation:
    """Work out gates 1 to 5 to the end, and run the final test if it may be opened.

    `development` must end at the development cap; use cut_inputs. `holdout_bars` is the
    length of the holdout that release_holdout would add, in sessions on five-minute bars; the evidence
    check needs it before the holdout is touched. release_holdout returns the full inputs, development bars first.
    It is called at most once, and only for a strategy without a fault whose family has a test left (fewer than
    holdout.max_tests_per_family earlier holdout runs; otherwise the holdout gate has the failed check NO_TESTS_LEFT, a
    weakness). One with a weakness is opened only with `despite_weaknesses`, which is the owner's to say. `before_release`
    is called with gates 1 to 5 just before. If the release raises HoldoutRejected, the strategy is rejected at the
    holdout gate with that check, and the holdout counts as released.

    A check that fails is a fault or a weakness (engine/gates/findings.py). With a fault the verdict is REJECTED, and
    `failure` names the first gate that found one. Otherwise it is NOT_RELEASED until the final test is run, with the
    weaknesses in `weaknesses`. Gates 1 to 5 stop early only where the strategy's own first run or its repeat breaks off:
    then there is nothing to measure.

    A run that the machine stopped (engine/stops.py) is tried once more, alone. Raises NotFinished, before anything is
    released, when it is stopped again. In the final test nothing is tried again and the verdict is NOT_FINISHED, with no
    figure of the test.

    A final test without a fault gives TESTED. Its gate has passed in the sense that it was read to its end; `clears_bar`
    in its numbers, and in each check of its strength, says whether the result reached what luck alone seldom does, and
    decides nothing. What rejects there is a fault: broken account rules, a fund outside the allowed ones, a broken
    maximum risk, or a signal that used later data.

    With `subject.allowed_funds`, every simulation, the holdout run included, is guarded: the
    first gate in which any of them, at the strategy's own settings, gives another fund a weight fails with the
    added check FUNDS_CHECK, and the strategy is rejected.

    Every simulation of gates 1 to 5 starts from cash on the strategy's first measured bar
    (engine/sim/measured.py), worked out here once from `subject.signals_from` and the funds
    the strategy may hold, and returned as `Evaluation.measured_from`.

    The gates from the stress checks on judge `subject.claim` and no other.
    Maximum risk is measured for every strategy and fails only one that declared `subject.max_risk`.

    Funds in `settings` (the plain mix, the kinds of fund) are named as `development` names them
    (engine.gates.settings.in_store). Raises CannotJudge, before anything is released, when the
    claim is steady growth and the plain mix cannot be formed.

    `side_by_side(function, items)` runs the replays of the stress checks and returns their results in
    order; by default one after another. With for_report=False everything that decides nothing is left
    out (the benchmarks beside the strategy, the resampled outcomes, the plain rule and the break-even
    cost): the verdict and the failed checks are the same, and the report is not complete. That is only
    for an evaluation without a holdout release.
    """
    if not for_report and release_holdout is not None:
        raise ValueError("an evaluation that may release the holdout keeps its whole report")
    s = resolve_settings(settings)
    if subject.claim not in CLAIMS:
        raise ValueError(f"the claim must be one of {', '.join(CLAIMS)}, not {subject.claim!r}")
    if (subject.timing is None) != (development.market.clock is None):
        raise ValueError("a strategy has a timing exactly when it runs on five-minute bars")
    if subject.timing is not None:
        if subject.claim != RETURN or subject.max_risk is not None:
            raise ValueError(FIVE_MINUTE_CLAIM)
        s = for_sessions(s)
    # the thresholds in force are those that decide something for this claim on this track
    shown = {k: v for k, v in s.items() if k not in (*CLAIMS, "maximum_risk", SESSIONS) or k == subject.claim}
    if "plain_mix" in shown.get(subject.claim, {}):
        # which funds these are is for the owner: on a disguised store it would tell a fund's kind
        shown[subject.claim] = {k: v for k, v in shown[subject.claim].items() if k != "plain_mix"}
    subject = dataclasses.replace(subject, max_risk=checked(subject.max_risk))
    if type(holdout_bars) is not int or holdout_bars < 2:
        raise ValueError("holdout_bars must be a whole number of at least 2")
    fund = development.tradeable[0] if benchmark_fund is None else benchmark_fund
    if fund not in development.tradeable:
        raise ValueError(f"the benchmark fund {fund!r} must be tradeable")
    r = _Run(subject, development, s, constraints, starting_cash, fund, _constraint_limit(constraints),
             side_by_side or _one_after_another, for_report)
    if subject.allowed_funds is not None:
        r.funds = FundRecord(frozenset(subject.allowed_funds))
    r.start = _measured_from(r)
    gates = []

    def found():
        return read({"claim": subject.claim, "report": {"gates": _plain(gates), "settings": shown, "stopped": None}})

    def finish(verdict, released=False, stopped=None):
        # Only after the verdict, so the extra development runs cannot affect a gate,
        # the order of the simulations it uses or whether the holdout is released.
        reading = found()
        for gate in gates:
            if gate["name"] == "stress" and for_report:
                costs = next(c["numbers"] for c in gate["checks"] if c["name"] == "costs")
                costs.update(break_even_cost(development, lambda _params: r.source(), claim=subject.claim, start=r.start,
                                             starting_cash=starting_cash, settings=s, base_edge=r.edge.annual_mean,
                                             runs=costs["runs"], timing=r.timing()))
        five = isinstance(r.mix, TimeOfDayMix)
        if five and for_report:
            r.whole_day = {"development": whole_day(r.base, development, r.mix, r.block, s["bars_per_year"]), **r.whole_day}
        return Evaluation(verdict, reading.failure, _plain(gates), shown, released, r.start, subject.claim, _plain(r.figures),
                          _plain(r.risks), _plain(r.plain_rule),
                          r.mix.sizes.as_dict() if five else {}, list(reading.weaknesses), stopped, _plain(r.whole_day))

    for step in (_account_fit, _audit, _stress, _screen, lambda r: _evidence(r, holdout_bars)):
        gates.append(_with_funds_check(r, step(r)))
        if (r.first if step is _account_fit else r.base) is None:
            return finish(REJECTED)                 # it broke off, and there is nothing to measure
    reading = found()
    if reading.faults:
        return finish(REJECTED)

    def not_run(note):
        gates.append({"gate": len(GATES), "name": GATES[-1], "passed": None, "checks": [], "numbers": {"note": note}})

    tests = family_tests(subject.prior_holdout_runs, s)
    if tests["left"] < 1:
        gates.append(_gate("holdout", [_check(NO_TESTS_LEFT, False, f"the strategy's signal families have used fewer "
                                              f"than {tests['limit']} holdout runs", **tests)],
                           note="the family has no tests left, so the holdout was not run"))
        return finish(NOT_RELEASED)
    if release_holdout is None or reading.weaknesses and not despite_weaknesses:
        not_run("gates 1 to 5 found no fault; " + (
            "no holdout release was given, so the holdout was not run" if release_holdout is None else
            "they found weaknesses, and the final test was not ordered in spite of them, so the holdout was not run"))
        return finish(NOT_RELEASED)
    if before_release is not None:
        before_release(_plain(gates))
    try:
        full = release_holdout()
        if not _extends(full, development) or days_of(full.market, len(development.market)) != holdout_bars:
            raise ValueError("the released inputs must be the development inputs followed by holdout_bars more bars")
        gates.append(_with_funds_check(r, _holdout(r, full)))
    except HoldoutRejected as exc:
        gates.append(_gate("holdout", [_check(exc.check["name"], False, exc.check["rule"], **exc.check.get("numbers", {}))]))
    except Exception as exc:
        if (why := stopped(exc)) is None:
            raise
        # nothing of the test is kept, not even of a run that came to its end, so that nobody has seen a result
        for kept in (r.figures, r.risks, r.plain_rule, r.whole_day):
            for period in [p for p in kept if p != "development"]:
                del kept[period]
        not_run(f"the machine stopped the final test, which is neither a fault nor a result: {why}")
        return finish(NOT_FINISHED, released=True, stopped=why)
    return finish(REJECTED if found().faults else TESTED, released=True)
