"""The strategy developer's tools: check_constraints, run_research_backtest, submit_strategy
and decline.

A strategy is text that defines `decide(data, state, params)` and declares, at the top level,
`PARAMS = {...}` (a literal dict of names to numbers) and optionally `SIGNALS = ["sig-0001",
...]` (the registered signals it reads) and `STAND_INS = {"sig-0002": "sig-0001"}` (for a
signal with a late start, the signal read while it has no value). The engine reads the
declarations from the text without running it, and runs the text only in the runner's
locked-down child, one bar at a time (`engine.sim.sandboxed`). The account, its costs and its
rules are simulated here, in the trusted process, with the settings the run started with
(`engine.simconfig`).

A strategy is measured from its first measured bar (`engine.sim.measured`): the first bar by
which every signal it reads, or the signal's stand-in, has had a value and every fund it may
hold has had a price. check_constraints and run_research_backtest run it from there, and every
benchmark, walk-forward window and nearby value with it; both replies give the day as
`measured_from`, and the submission keeps it in its development record. A strategy with no
such bar is refused with check `measured_period` before any of its code runs.

Counting: check_constraints counts 1 trial once the code has run. run_research_backtest counts
one trial per distinct parameter setting it was asked to try (the declared values alone, or
each point of the grid), and at least 1, whether it then succeeds, is rejected or fails, once
the code has run; its trial-log entry also records the simulations run and the grid points
tried. Nearby parameters and the cost search add no trials. A call refused before
any code runs counts 0. submit_strategy and
decline count 0: what the first of them runs, and check_constraints beside its own run, are replays
with missed orders, which show no result (engine/tools/missed_orders.py).

What a strategy may build on (docs/evaluation.md, "What a strategy may build on"): in a store
that holds bars back from finders, it may read confirmed signals only, or by the instance's setting
those with enough expected strength as well (engine/confirmation.py),
and with `strategy_funds_from_signals` on it may hold only the funds its signals' cards name,
their inverse funds and cash (engine/sim/funds.py). check_constraints, run_research_backtest and
submit_strategy refuse anything else, naming the signal or the fund.
"""
from __future__ import annotations

import ast
import functools
import hashlib
import json
import math
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from itertools import product

import numpy as np

from .. import confirmation
from ..gates.claims import CLAIMS, FALLING, RETURN, claim_of
from ..gates.costs import break_even_cost
from ..gates.part_of_stress import measured_nearby, strategy_of
from ..gates.risk import checked as checked_risk
from ..ledger import AssignmentClosed, LedgerError
from ..runs import RunContext
from ..sim.accounting import Inputs as SimInputs
from ..sim.accounting import RuleBreach, build_inputs, inputs_from_market, simulate
from ..sim.benchmarks import compare_with_benchmarks
from ..sim.constraints import check_constraints as run_constraint_check
from ..sim.declared import DeclarationError, read_declarations, read_stand_ins, undeclared_numbers
from ..sim.funds import FUND_RULE, FundRecord, allowed_funds, inverse_in_store
from ..sim.measured import described, may_hold, measured_start, without_value
from ..sim.processes import Processes, Work, changeable
from ..sim.sandboxed import sandbox_factory
from ..sim.schedule import Schedule, ScheduleError, read_schedule
from ..sim.stats import stats as _stats_of
from ..sim.walkforward import Pool, nearby_parameters, walk_forward
from ..sources import has_web, take_origin
from ..staticcheck import check_code
from . import missed_orders
from .beside_mix import beside_mix, shown_of
from .common import Inputs, Rejected, Reply, no_later, static_check
from .how_strong import FROM_HERE, from_here
from .how_strong import STRENGTH as STRENGTH_SHOWN
from .overlap import overlap
from .records import _confirmation, may_read, signal_rule
from .signals import ORIGIN_FIELDS, ask_about_pages, declared_origin, values_of
from .sweep import whole_sweep
from .time_shift import SETTING as SHIFT
from .time_shift import NotMeasured, longest_horizon, section, time_shift
from .universe import store_names
from .what_it_did import SETTING as DETAILS
from .what_it_did import Decisions, did, what_it_did

MAX_GRID_POINTS = 20
MAX_GRID_VALUES = 10
HEADLINE = ("total_return", "annualised_return", "annualised_volatility", "sharpe", "max_drawdown",
            "average_invested", "orders", "turnover")
CHECK_NAMES = {"static": "the static check", "backtest": "a successful run_research_backtest of this exact code",
               "undeclared": "no undeclared numbers"}
MAX_IDEAS = 5                # ideas handed back to the finders with one decline or submission
MAX_IDEA_LENGTH = 500
MAX_TRIES = 200              # characters of `tries`, a developer's own line on a version
MEASURED_CHECK = "measured_period"      # the check that refuses a strategy with no bar to measure
STAND_IN_EXAMPLE = "STAND_INS = {\"<the late signal>\": \"<another signal listed in SIGNALS>\"}"
MEASURED_NOTE = ("The strategy is measured from this day: the first on which every signal it reads (or the signal's "
                 "stand-in) has a value and every fund it may hold has a price. Every result in this reply, each "
                 "benchmark's included, starts there from cash; the bars before it count for nothing, though the "
                 "strategy can still read them. The evaluator measures from the same day.")
MEASURED_NOTE_SESSIONS = ("First bar end by which every signal or stand-in has had a value and every eligible fund a price. All comparisons "
                          "start from cash here. Earlier bars are history only.")


# ---------- the account ----------

def cash_returns(market, fund: str | None, flat_annual: float) -> np.ndarray:
    """One return per bar for idle cash: the fund's daily total return (from its adjusted
    close), and the flat rate before its first bar or when it is not in the store. A return over
    bars the fund missed lands on its next bar; the missed bars earn nothing."""
    n = len(market)
    daily = (1.0 + flat_annual) ** (1.0 / 252) - 1.0
    if market.clock is not None:
        # Interest is credited at the open. Only yesterday's completed session can set its rate.
        ends = np.flatnonzero(market.clock["to_close"] == 0)
        rates = np.full(len(ends), daily)
        if fund in market.symbols:
            close = market.column(fund, "close")[ends[:-1]]
            have = np.flatnonzero(np.isfinite(close) & (close > 0))
            if len(have):
                rates[1 + have[0]:] = 0.0
                rates[1 + have[1:]] = close[have[1:]] / close[have[:-1]] - 1.0
        return np.maximum(rates, -1.0)
    rates = np.full(n, daily)
    if fund is None or fund not in market.symbols:
        return rates
    close = market.column(fund, "close")
    have = np.flatnonzero(np.isfinite(close) & (close > 0))
    if len(have) == 0:
        return rates
    rates[have[0]:] = 0.0
    rates[have[1:]] = close[have[1:]] / close[have[:-1]] - 1.0
    return np.maximum(rates, -1.0)


def build_account(settings: dict, names: dict[str, str], table, market, store_kind: str) -> tuple[SimInputs, dict]:
    """The simulator's inputs for these tables, and the settings with every fund name
    translated into the store's own names. `settings` are simulator settings
    (`engine.simconfig`), `names` maps the configuration's fund names to the store's,
    `table(dataset)` gives a dataset's rows and `market` is the market built from the same rows.
    The developer's backtest and the evaluator both build their inputs here."""
    allowed = {names[r] for r in settings["tradeable"] if r in names}
    tradeable = [s for s in market.symbols if s in allowed]
    benchmark = names.get(settings["benchmark_fund"])
    if benchmark not in allowed:
        raise RuntimeError("the benchmark fund of the configuration is not a tradeable fund of this store")
    costs = dict(settings["costs"])
    costs["spread_bps_by_fund"] = {names[r]: v for r, v in settings["costs"]["spread_bps_by_fund"].items() if r in names}
    cash_fund = names.get(settings["cash_rate_source"]) if settings["cash_rate_source"] else None
    rates = cash_returns(market, cash_fund, settings["cash_rate_flat_annual"])
    if market.clock is not None:
        inputs = inputs_from_market(market, splits=table("splits"), tradeable=tradeable, costs=costs, cash_returns=rates)
    else:
        inputs = build_inputs(table("bars_daily"), table("splits"), table("dividends"), tradeable=tradeable,
                              costs=costs, cash_returns=rates, store_kind=store_kind, symbols=list(market.symbols))
    if not np.array_equal(inputs.market.keys, market.keys):
        raise RuntimeError("the simulator's market does not line up with the run's data")
    local = {"tradeable": tradeable, "benchmark_fund": benchmark, "cash_fund": cash_fund,
             "starting_cash": settings["starting_cash"], "constraints": settings["constraints"],
             "max_orders_per_week": settings["constraints"]["max_orders_per_week"]}
    return inputs, local


def account(ctx: RunContext) -> tuple[SimInputs, dict]:
    """The simulator's inputs for this run, and its settings with every fund name translated
    into the store's own names. Worked out once per call."""
    if "account" not in ctx.cache:
        ctx.cache["account"] = build_account(ctx.simulator, store_names(ctx), ctx.table, ctx.market, ctx.store_kind)
    return ctx.cache["account"]


# ---------- the code ----------

def _declarations(code: str) -> tuple[dict, list[str], dict[str, str]]:
    try:
        declared, ids = read_declarations(code)
        return declared, ids, read_stand_ins(code)
    except DeclarationError as e:
        raise Rejected("declarations", str(e)) from None


def _cards(ctx: RunContext, ids: list[str]) -> dict[str, dict]:
    """The cards among `ids` that this run may see: registered signals of its store, seen through
    no later than its cap. Any other id is left for values_of to name, so nothing is read from a
    card the run may not see, its confirmation included."""
    cards = {}
    for sid in ids:
        try:
            card = ctx.ledger.read_signal(sid)
        except LedgerError:
            continue
        if card.get("store") == ctx.store and no_later(card.get("seen_through"), ctx.cap):
            cards[sid] = card
    return cards


def check_confirmed(ctx: RunContext, ids: list[str]) -> None:
    """Refuse, naming each, the signals a strategy may not read because they are unconfirmed or, in a run
    that chooses by strength, neither confirmed nor strong enough (engine/confirmation.py, `usable`).
    In a store that holds nothing back every signal may be read. A signal whose held-back
    measurement ends after this run's cap is refused without looking at that measurement, so
    neither the refusal nor its reason tells the run anything about bars after its cap."""
    problems = []
    cards = _cards(ctx, ids)
    if ctx.interval == "5m":
        problems.extend(f"{sid} is not a signal available on this track at this cap" for sid in ids if sid not in cards)
    for sid, card in cards.items():
        if not may_read(ctx, card):
            problems.append(confirmation.refusal(sid, _confirmation(ctx, card), signal_rule(ctx)))
    if problems:
        raise Rejected("signals", "; ".join(problems))


def fund_record(ctx: RunContext, ids: list[str]) -> FundRecord | None:
    """The funds a strategy reading these signals may hold, in the store's own names, or None
    when `strategy_funds_from_signals` is off."""
    if not ctx.settings["strategy_funds_from_signals"]:
        return None
    inverse = inverse_in_store(ctx.simulator.get("inverse_of") or {}, store_names(ctx))
    return FundRecord(allowed_funds(_cards(ctx, ids).values(), inverse))


def measured_bar(ctx: RunContext, signals: dict, stand_ins: dict[str, str],
                 funds: FundRecord | None) -> tuple[int, dict]:
    """The strategy's first measured bar and its description for the reply. It follows from the
    data and the declarations, so no code runs to find it. A strategy with no such bar cannot be
    measured and is refused, naming what never has a value."""
    inputs, _ = account(ctx)
    held = may_hold(inputs.tradeable, None if funds is None else funds.allowed)
    start = measured_start(inputs.market, signals, stand_ins, held)
    if start is None:
        missing = without_value(signals, stand_ins)
        if not missing:
            raise Rejected(MEASURED_CHECK, f"none of the funds the strategy may hold ({', '.join(held)}) has a price on "
                           "this run's data, so there is no bar from which it can be measured")
        raise Rejected(MEASURED_CHECK, f"{', '.join(missing)} {'has' if len(missing) == 1 else 'have'} no value on any "
                       "bar of this run's data, so there is no bar from which the strategy can be measured: a strategy "
                       "is measured from the first bar on which every signal it reads has a value. Read signals that "
                       "have values on this data, or give the late signal a stand-in that does, beside SIGNALS: "
                       f"{STAND_IN_EXAMPLE}")
    info = {**described(inputs.market, start, signals, stand_ins, held), "note": MEASURED_NOTE}
    if ctx.interval == "5m":
        info.update(sessions=len(np.unique(inputs.market.clock["session"][start:])),
                    note=MEASURED_NOTE_SESSIONS)
    return start, info


@dataclass(frozen=True)
class Prepared:
    """What the checks made before any code runs leave behind."""
    declared: dict                   # the declared parameters
    ids: list[str]                   # the signals it reads, stand-ins included
    stand_ins: dict[str, str]        # {signal: its stand-in}
    signals: dict                    # the signals' values
    funds: FundRecord | None         # the record of the funds it may hold, or None for no such rule
    start: int                       # its first measured bar
    measured: dict                   # that bar as the replies give it
    schedule: Schedule | None = None


def _schedule(ctx: RunContext, code: str) -> Schedule | None:
    if ctx.interval == "5m":
        try:
            return read_schedule(code)
        except ScheduleError as exc:
            raise Rejected("schedule", str(exc)) from None
    return None


def prepared(ctx: RunContext, code: str) -> Prepared:
    """Checks made before any code runs: the static check, the declarations, the signals (each
    must be confirmed where confirmation applies, a stand-in like any other) and that the
    strategy has a bar to be measured from."""
    static_check(ctx, code)
    declared, ids, stand_ins = _declarations(code)
    schedule = _schedule(ctx, code)
    ctx.cache["looked_further"] = True          # from here a refusal rests on the ledger or the data
    check_confirmed(ctx, ids)
    signals, funds = values_of(ctx, ids), fund_record(ctx, ids)
    check_group_reads(code, signals)
    start, measured = measured_bar(ctx, signals, stand_ins, funds)
    if schedule and not schedule.mask(ctx.market, start).any():
        raise Rejected("schedule", "no declared decision occurs in the measured period")
    return Prepared(declared, ids, stand_ins, signals, funds, start, measured, schedule)


def check_group_reads(code: str, signals: dict) -> None:
    """Refuse a strategy that asks for a group signal as a whole, or for a fund it does not rank,
    where the code writes that out: it would only fail once it had run."""
    problems = []
    for node in ast.walk(ast.parse(code)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "signal"
                and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
            continue
        sid, _, fund = node.args[0].value.partition(":")
        ranked = signals.get(sid)
        if isinstance(ranked, dict) and fund not in ranked:
            problems.append(f"{sid} ranks a group of funds and is read one fund at a time, such as "
                            f'signal("{sid}:{next(iter(ranked))}"); its funds are {", ".join(ranked)}')
    if problems:
        raise Rejected("signals", "; ".join(dict.fromkeys(problems)))


def take_claim(ctx: RunContext, inp: Inputs) -> str:
    """The optional `claim`: what the strategy is meant to do better than its fixed mix. Left out, it
    is `return`. The five-minute track measures no other claim yet."""
    claim = inp.args.get("claim")
    if claim is None:
        return RETURN
    if claim not in CLAIMS:
        inp.problem(f"claim must be one of: {', '.join(CLAIMS)}")
    elif claim != RETURN and ctx.interval == "5m":
        inp.problem(f"the claim {claim} is measured on daily bars only so far; leave claim out")
    return claim


def take_max_risk(ctx: RunContext, inp: Inputs) -> float | None:
    """The optional `max_risk`: the most the strategy says it will risk (engine/gates/risk.py)."""
    try:
        declared = checked_risk(inp.args.get("max_risk"))
    except ValueError as e:
        inp.problem(str(e))
        return None
    if declared is not None and ctx.interval == "5m":
        inp.problem("max_risk is measured on daily bars only so far; leave it out")
    return declared


def _started(ctx: RunContext):
    runs = ctx.cache.setdefault("simulations_run", [])

    def mark() -> None:
        ctx.code_ran = True
        runs.append(None)               # from several threads: a list takes it in one step
    return mark


def _factory(ctx: RunContext, code: str, inputs: SimInputs, signals: dict, funds: FundRecord | None):
    make, declared = changeable(lambda signals: sandbox_factory(ctx.runner, code, inputs.market, signals, tag=ctx.run_id,
                                                                on_start=_started(ctx)), signals)
    if funds is None:
        return make, declared
    return (lambda *given: funds.guard(make(*given))), declared


def _apart(ctx: RunContext, code: str, inputs: SimInputs, signals: dict, funds: FundRecord | None):
    """Processes for the simulations of one call, with the sources of `_factory`. None are needed for one at a time."""
    if ctx.runner.config.parallel == 1:
        return nullcontext()
    work = Work(inputs, code, signals, ctx.runner, ctx.run_id, None if funds is None else funds.allowed)
    return Processes(work, _started(ctx), funds, at_once=ctx.runner.config.parallel)


def _begun(section: Callable, thread: ThreadPoolExecutor, apart):
    """`section()` begun now, beside what the caller goes on with, and a call that gives its result. With one simulation at
    a time it runs when that call is made."""
    return thread.submit(section).result if apart else functools.cache(section)


def _funds_refused(funds: FundRecord | None, record: dict) -> None:
    """Refuse a backtest in which any simulation reached a fund outside the allowed ones."""
    if funds is not None and funds.breach is not None:
        raise Rejected("funds", funds.message(), record=dict(record, funds=_funds_record(funds)))


def _funds_record(funds: FundRecord | None) -> dict | None:
    if funds is None:
        return None
    return {"allowed": sorted(funds.allowed), "targeted": sorted(funds.targeted), "breach": funds.breach}


def _headline(stats: dict | None) -> dict | None:
    return None if stats is None else {k: stats.get(k) for k in HEADLINE}


def _breach(market, exc: RuleBreach) -> dict:
    return {"day": market.label(exc.bar), "rule": exc.rule, "detail": exc.detail[:300]}


def code_checksum(code: str, params: dict, signals: list[str], spec: dict | None = None) -> str:
    """One checksum over the code, the parameter values and the signals: what the evaluator runs."""
    payload = {"code": code, "params": params, "signals": signals}
    if spec and spec.get("store") == "intraday":
        payload.update({key: spec.get(key) for key in ("interval", "schedule", "placement_bars")})
    canonical = json.dumps(payload, sort_keys=True, allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _sha(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def execution(ctx: RunContext, schedule: Schedule | None) -> dict:
    if schedule is None:
        return {}
    return {"interval": ctx.interval, "schedule": schedule.as_dict(),
            "placement_bars": ctx.intraday_settings["placement_bars"]}


# ---------- check_constraints ----------

def check_constraints(ctx: RunContext, args: dict) -> Reply:
    """Input: {"code": strategy text}.

    Runs the strategy with its declared parameters over the run's data, from its first measured
    bar, and says whether every decision is permitted in the account. Output: {"permitted",
    "breach" (the first one: {"day", "rule", "detail"}, or null), "bars", "first_day",
    "last_day", "measured_from" ({"day", "bar", "bars", "last_to_start", "note"})}, and for a permitted strategy
    "missed_orders", whether it breaks off when an order now and then is not filled (engine/tools/missed_orders.py), and, where the
    run's settings have `backtest_details`, "did" (engine/tools/what_it_did.py).
    """
    inp = Inputs(args, "code")
    code = inp.code("decide", "(data, state, params)")
    inp.check()
    p = prepared(ctx, code)
    inputs, local = account(ctx)
    timing = execution(ctx, p.schedule)
    make_source, declared = _factory(ctx, code, inputs, p.signals, p.funds)
    source = make_source(declared)
    asked = Decisions(source)
    try:
        result = run_constraint_check(inputs, asked, local["constraints"], starting_cash=local["starting_cash"],
                                      start=p.start, schedule=p.schedule, placement_bars=timing.get("placement_bars"))
    finally:
        source.close()
    m = inputs.market
    detail = p.funds.message() if result.rule == FUND_RULE and p.funds is not None else result.detail
    breach = None if result.permitted else {"day": m.label(result.bar), "rule": result.rule,
                                            "detail": (detail or "")[:600]}
    if timing:
        timing["sessions"] = len(np.unique(m.clock["session"]))
    details = {"did": did(result.run, inputs, asked)} if ctx.settings.get(DETAILS) and result.permitted else {}
    missed = missed_orders.replayed(ctx, code, lambda: (p, inputs, local)) if result.permitted else None
    replays = {missed_orders.CHECK: missed_orders.shown(missed)} if missed else {}
    return Reply(result={**timing, "permitted": result.permitted, "breach": breach, **replays, **details, "bars": len(m), "first_day": m.label(0),
                         "last_day": m.label(len(m) - 1), "measured_from": p.measured},
                 trials=1, record={**timing, "permitted": result.permitted, "breach": breach, **details, "declared": declared,
                                   "signals": p.ids, "stand_ins": p.stand_ins, "funds": _funds_record(p.funds),
                                   "measured_from": p.measured, **({missed_orders.CHECK: missed} if missed else {})})


# ---------- run_research_backtest ----------

def _grid(value, declared: dict) -> dict | None:
    if value is None:
        return None
    rule = (f"grid must map declared parameter names to lists of 1 to {MAX_GRID_VALUES} numbers, with at most "
            f"{MAX_GRID_POINTS} combinations in all, such as {{\"window\": [10, 20, 40]}}")
    if not isinstance(value, dict) or not value:
        raise Rejected("input", rule)
    unknown = sorted(str(k)[:40] for k in value if k not in declared)
    if unknown:
        raise Rejected("input", f"grid names parameters that PARAMS does not declare: {', '.join(unknown)}")
    count, distinct = 1, {}
    for name, values in value.items():
        if (not isinstance(values, list) or not 1 <= len(values) <= MAX_GRID_VALUES
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not _finite(v) for v in values)):
            raise Rejected("input", rule)
        distinct[name] = list(dict.fromkeys(values))      # each value once, in the order given
        count *= len(distinct[name])
    if count > MAX_GRID_POINTS:
        raise Rejected("input", f"the grid has {count} combinations; at most {MAX_GRID_POINTS} are allowed")
    return distinct


def _too_short(market, p: Prepared, train: int) -> str:
    """Why too few bars are left. A stand-in is suggested only when signals alone set the start: it
    cannot bring forward the first price of a fund."""
    start, late = p.start, p.measured["last_to_start"]
    text = (f"the strategy is measured from day {market.label(start)}, the first on which every signal it reads has a "
            f"value and every fund it may hold has a price. That leaves {len(market) - start} bars, too few for a "
            f"walk-forward test whose first training window is {train} bars. Last to start: {', '.join(late)}")
    if set(late) <= set(p.ids):
        text += (". A stand-in for a signal that starts late can cover the earlier bars: "
                 f"{STAND_IN_EXAMPLE}, beside SIGNALS")
    return text


def _finite(v) -> bool:
    try:
        return math.isfinite(v)
    except OverflowError:
        return False


def _distinct_points(declared: dict, grid: dict | None) -> int:
    if not grid:
        return 1
    keys = list(grid)
    return len({tuple({**declared, **dict(zip(keys, combo))}.values()) for combo in product(*(grid[k] for k in keys))})


def run_research_backtest(ctx: RunContext, args: dict) -> Reply:
    """Input: {"code": strategy text, "grid": optional {parameter: [values]}, "claim": optional,
    one of CLAIMS, `return` when left out: which claim the outlook measures, "max_risk": optional, the most
    the strategy will risk, a share of the account, "tries": optional, a line in the developer's own words on what
    this version tries, kept in the trial log for search_ledger's `versions_of`, and where the instance's setting
    `backtest_time_shift` is on "time_shift": optional, true for the section below}.

    Output: the first measured day (`measured_from`: {"day", "bar", "bars", "last_to_start",
    "note"}); with a grid of several settings on daily bars, `sweep`: what they did together and each on its
    own, before any single one (engine/tools/sweep.py); the full-period statistics from that day and by year; where the run's
    settings have `backtest_details`, `what_it_did`, fund by fund (engine/tools/what_it_did.py); the four benchmarks from the
    same day; walk-forward results (per test block: its days, the parameters chosen on the
    training window before it, their training Sharpe ratio and the test statistics; and the
    tests chained, and `beside_fixed_mix`, each block and the chain beside the fixed mix over the same
    bars: engine/tools/beside_mix.py), its windows counted from that day; the nearby-parameter table; the
    undeclared numbers in the code; the counts of simulations and grid points; the cost
    multiple at which the return edge disappears; and the outlook:
    how the evaluator will measure the full-period run at its screen and evidence check, and the
    family's tests left (engine/tools/outlook.py), which runs no code and counts no trial; and, on daily bars,
    `overlap`: how closely its daily results follow those of the recorded strategies (engine/tools/overlap.py); and
    where it was asked for, `time_shift`: how much of the edge is left with its signals late, from the declared setting run again
    (engine/tools/time_shift.py), which counts no trial, since nothing is chosen among those runs.
    """
    inp = Inputs(args, "code", "grid", "claim", "max_risk", "tries", *(("time_shift",) if ctx.settings.get(SHIFT, False) else ()))
    code = inp.code("decide", "(data, state, params)")
    claim, max_risk, tries = take_claim(ctx, inp), take_max_risk(ctx, inp), inp.text("tries", MAX_TRIES, required=False)
    shift = inp.flag("time_shift")
    inp.check()
    static_check(ctx, code)
    grid = _grid(args.get("grid"), _declarations(code)[0])         # what is wrong with the call itself comes first
    p = prepared(ctx, code)
    inputs, local = account(ctx)
    if p.schedule is not None:
        from .intraday import backtest
        with _apart(ctx, code, inputs, p.signals, p.funds) as apart:
            return _with_tries(backtest(ctx, code, p, grid, apart, shift), tries)
    m, funds, start = inputs.market, p.funds, p.start
    s = ctx.settings
    train, test, gap = s["walk_forward_train_bars"], s["walk_forward_test_bars"], s["walk_forward_gap"]
    if train >= len(m):
        raise Rejected("walk_forward", f"the run's data has {len(m)} bars, too few for a walk-forward test whose first "
                                       f"training window is {train} bars")
    if train >= len(m) - start:
        raise Rejected("walk_forward", _too_short(m, p, train))
    # a refusal ends the processes first, and with them what the thread still waits for
    with ThreadPoolExecutor(1) as thread, _apart(ctx, code, inputs, p.signals, funds) as apart:
        return _with_tries(_backtest(ctx, code, p, grid, claim, max_risk, inputs, local, (train, test, gap), apart, thread, shift), tries)


def _with_tries(reply: Reply, tries: str | None) -> Reply:
    reply.record["tries"] = tries
    return reply


def _backtest(ctx: RunContext, code: str, p: Prepared, grid: dict | None, claim: str, max_risk: float | None,
              inputs: SimInputs, local: dict, windows: tuple[int, int, int], apart, thread: ThreadPoolExecutor,
              shift: bool = False) -> Reply:
    """The simulations of run_research_backtest on daily bars, and its reply. The cost search runs beside the walk-forward test
    and the nearby values: it runs one simulation after another for the most part, and would leave the other places empty."""
    ids, funds, start, m, (train, test, gap) = p.ids, p.funds, p.start, inputs.market, windows
    make_source, declared = _factory(ctx, code, inputs, p.signals, funds)
    options = dict(starting_cash=local["starting_cash"], max_orders_per_week=local["max_orders_per_week"])
    parallel = ctx.runner.config.parallel
    points = _distinct_points(declared, grid)
    ctx.cache["trials_once_run"] = points          # what the call counts even if it fails after its code has run
    record = {"declared": declared, "claim": claim, "max_risk": max_risk, "signals": ids, "stand_ins": p.stand_ins, "grid": grid,
              "grid_points": points,
              "measured_from": p.measured}

    source = make_source(declared)
    try:
        full = simulate(inputs, source, start=start, **options)        # kept for the outlook
        # Keep the developer's original buy-and-hold figures until the changed reply is benchmarked.
        with Pool(inputs, make_source, parallel, apart) as pool:
            report = compare_with_benchmarks(inputs, full, benchmark_fund=local["benchmark_fund"], reinvest=False,
                                             submit=pool.submit, **options)
    except RuleBreach as exc:
        _funds_refused(funds, record)
        raise Rejected("constraints", "the strategy breaks an account rule with its declared parameters: "
                                      f"day {m.label(exc.bar)}: {exc.rule}: {exc.detail[:300]}",
                       record=dict(record, breach=_breach(m, exc))) from None
    finally:
        source.close()
    from .outlook import backtest_outlook       # here: engine.evaluation imports this module
    clock = time.perf_counter()
    outlook, measures = backtest_outlook(ctx, full, inputs, local, code=code, declared=declared, ids=ids,
                                         claim=claim, max_risk=max_risk)
    outlook_seconds = round(time.perf_counter() - clock, 3)

    def cost_search() -> tuple[dict, int, float]:
        begun, runs = time.perf_counter(), []
        with Pool(inputs, make_source, parallel, apart and apart.aside) as pool:
            def submit(*task):
                runs.append(task)
                return pool.submit(*task)

            found = break_even_cost(inputs, make_source, declared, claim=claim, start=start,
                                    starting_cash=local["starting_cash"],
                                    settings=None if measures is None else measures.settings,
                                    base_edge=outlook.get("edge", {}).get("annual_edge"), submit=submit)
        return found, len(runs), round(time.perf_counter() - begun, 3)

    costs = _begun(cost_search, thread, apart)
    try:
        wf = walk_forward(inputs, make_source, declared, train_bars=train, test_bars=test, gap=gap, grid=grid,
                          parallel=parallel, start=start, apart=apart, full=full, funds=funds, **options)
    except RuleBreach as exc:
        _funds_refused(funds, record)
        raise Rejected("constraints", "the strategy breaks an account rule in a walk-forward simulation: "
                                      f"day {m.label(exc.bar)}: {exc.rule}: {exc.detail[:300]}",
                       record=dict(record, breach=_breach(m, exc))) from None
    record["outlook_seconds"] = outlook_seconds
    strategy = None                   # for the claim's figures of other settings, and for its figure from here on, by the outlook's settings and blocks
    if measures is not None:
        strategy = strategy_of(full, measures.dev.block, claim=claim, declared=declared, settings=measures.settings,
                               starting_cash=local["starting_cash"], benchmark_fund=local["benchmark_fund"])
    near = nearby_parameters(inputs, make_source, declared, parallel=parallel, start=start, apart=apart,
                             measure=strategy and partial(measured_nearby, strategy), **options)
    # a fund outside the signals' cards, reached in any simulation (a grid point or a neighbour)
    _funds_refused(funds, record)
    undeclared = [{"line": n.line, "value": n.value} for n in undeclared_numbers(code)]

    benchmarks = {}
    for name in ("buy_and_hold", "fixed_mix", "moving_average", "volatility_target"):
        entry = report[name]
        benchmarks[name] = ({"breach": {"day": m.label(entry["breach"]["bar"]), "rule": entry["breach"]["rule"],
                                        "detail": entry["breach"]["detail"][:300]}}
                            if "breach" in entry else _headline(entry))
    blocks = [{"test_first_day": m.label(b.start), "test_last_day": m.label(b.stop - 1),
               "train_last_day": m.label(b.train_stop - 1), "params": b.params, "train_sharpe": b.train_sharpe,
               "test": _headline(_stats_of(b.run))} for b in wf.blocks]
    nearby = []
    for row in near.rows:
        item = {"parameter": row["parameter"], "value": row["value"], "stats": _headline(row["stats"])}
        if "breach" in row:
            item["breach"] = {"day": m.label(row["breach"]["bar"]), "rule": row["breach"]["rule"],
                              "detail": row["breach"]["detail"][:300]}
        elif strategy is not None:
            item["claim_figures"] = shown_of(claim, row["measured"])
        nearby.append(item)
    simulations = 1 + wf.simulations + near.simulations
    result = {
        "bars": len(m), "first_day": m.label(0), "last_day": m.label(len(m) - 1),
        "measured_from": p.measured, "claim": claim, "max_risk": max_risk,
        "parameters": declared, "signals": ids, "stand_ins": p.stand_ins, "benchmark_fund": local["benchmark_fund"],
        "starting_cash": local["starting_cash"],
        **({"sweep": None} if points > 1 else {}),         # filled in below, and shown before any single setting
        "full_period": report["strategy"],
        **({"what_it_did": None} if ctx.settings.get(DETAILS) else {}),        # filled in once the outlook's mix is there
        "benchmarks": benchmarks,
        "walk_forward": {"train_bars": train, "test_bars": test, "gap": gap, "grid": grid, "blocks": blocks,
                         "chained": wf.stats},
        "nearby_parameters": nearby,
        "undeclared_numbers": undeclared,
        "simulations": simulations, "grid_points": points, "grid_points_tried": wf.grid_points_tried,
    }
    trials = max(1, points)
    result["trials_counted"] = trials
    # Finish the funds record first. A breach in an extra run only makes that edge unavailable.
    record.update(simulations=simulations, grid_points_tried=wf.grid_points_tried, undeclared_numbers=len(undeclared),
                  funds=_funds_record(funds))
    clock = time.perf_counter()
    result["walk_forward"]["beside_fixed_mix"] = beside_mix(full, wf, inputs, local, claim, measures)
    record["beside_mix_seconds"] = round(time.perf_counter() - clock, 3)
    found, record["break_even_simulations"], record["break_even_seconds"] = costs()
    result.update(found)
    clock = time.perf_counter()
    result["overlap"], record["overlap_simulations"] = overlap(ctx, full, inputs, local, measures)
    record["overlap_seconds"] = round(time.perf_counter() - clock, 3)
    if points > 1:
        clock = time.perf_counter()
        # last, so that a setting which fails only here cannot change what became of the backtest
        result["sweep"], record["sweep_simulations"] = whole_sweep(
            inputs, make_source, declared, grid, full, wf, result["walk_forward"]["beside_fixed_mix"], measures,
            options=options, parallel=parallel, apart=apart, strategy=strategy)
        record["sweep_seconds"] = round(time.perf_counter() - clock, 3)
    if shift:
        clock = time.perf_counter()
        result["time_shift"] = _time_shift(ctx, p, inputs, make_source, claim, None if measures is None else measures.settings, options, parallel, apart)
        record["time_shift_seconds"] = round(time.perf_counter() - clock, 3)
    if "what_it_did" in result:
        result["what_it_did"] = what_it_did(full, inputs, None if measures is None else measures.dev,
                                            measures.judge if measures is not None and claim == FALLING else None)
    result["outlook"] = outlook
    if ctx.settings.get(STRENGTH_SHOWN):
        clock = time.perf_counter()
        with Pool(inputs, make_source, parallel, apart) as pool:
            result[FROM_HERE] = from_here(ctx, strategy, full, lambda: outlook["figures"], result, near.rows, trials, pool.submit)
        record["from_here_seconds"] = round(time.perf_counter() - clock, 3)
    # `simulations` counts the results, several of which can come from one run; this the runs that were made, of every section
    record["simulations_run"] = len(ctx.cache["simulations_run"])
    record["backtest"] = result
    return Reply(result=result, trials=trials, record=record)


def _time_shift(ctx: RunContext, p: Prepared, inputs: SimInputs, make_source, claim: str, settings: Mapping | None, options: dict, parallel: int, apart) -> dict:
    """The section, or why there is none: it must never make a backtest fail."""
    if settings is None:
        return {"unavailable": "it is measured as the outlook is, and the outlook is unavailable"}
    try:
        return section(time_shift(inputs, make_source, p.declared, signals=p.ids, claim=claim, start=p.start,
                                  horizon=longest_horizon(map(ctx.ledger.read_signal, p.ids), ctx.interval), settings=settings, options=options,
                                  parallel=parallel, apart=apart))
    except NotMeasured as exc:
        return {"unavailable": str(exc)}
    except Exception as exc:  # noqa: BLE001
        return {"unavailable": f"the time shift could not be worked out ({type(exc).__name__})"}


# ---------- submit_strategy ----------

def _last_backtest(ctx: RunContext, sha: str, claim: str = RETURN, max_risk: float | None = None) -> dict | None:
    """This run's last successful backtest of this code with this claim and declared risk, so that the
    outlook frozen with a strategy is for what it states."""
    found = None
    for t in ctx.ledger.trials(ctx.run_id):
        if (t.get("tool") == "run_research_backtest" and t.get("status") == "ok" and t.get("code_sha256") == sha
                and claim_of(t) == claim and t.get("max_risk") == max_risk):
            found = t
    return found


def _same_strategy(a: dict, b: dict) -> bool:
    """Whether two specs are one strategy: the same code, parameters and signals, or, however the
    code is written, the same trades (every headline figure of the full period equal)."""
    if a.get("checksum") == b.get("checksum"):
        return True
    one, other = ((spec.get("development") or {}).get("full_period") or {} for spec in (a, b))
    return bool(one.get("orders")) and a.get("seen_through") == b.get("seen_through") and all(
        one.get(k) == other.get(k) for k in HEADLINE)


def _admissible(ctx: RunContext, limit: int | None, ids: list[str], store: str, new: dict):
    """The check write_strategy makes with the ledger's lock held: the run's assignment is still
    open (a decline that finished first closes it); the strategy has not been submitted with another
    claim or declared maximum risk, since a strategy makes one claim and gets one test; and the limit on strategies per
    signal, which a spec identical to one already frozen does not count against, since none is added."""
    def check(existing: list[dict], same: dict | None) -> None:
        closed = ctx.ledger.read_run(ctx.run_id).get("assignment_closed")
        if closed:
            raise Rejected("closed", f"this run's assignment was closed by {closed.get('by') or 'an earlier call'}; "
                                     "start a new run")
        for spec in existing:
            if spec.get("store") == store and claim_of(spec) != claim_of(new) and _same_strategy(spec, new):
                raise Rejected("claim", f"this strategy was submitted as {spec['strategy_id']} with the claim "
                                        f"{claim_of(spec)}. A strategy makes one claim and gets one test, so it cannot be "
                                        "submitted again with another")
            if spec.get("store") == store and spec.get("max_risk") != new.get("max_risk") and _same_strategy(spec, new):
                stated = "no max_risk" if spec.get("max_risk") is None else f"max_risk {spec['max_risk']:g}"
                raise Rejected("max_risk", f"this strategy was submitted as {spec['strategy_id']} with {stated}, which is "
                                           "frozen with it, so it cannot be submitted again with another")
        if limit is None or same is not None:
            return
        full = [sid for sid in ids
                if sum(1 for spec in existing if spec.get("store") == store and sid in (spec.get("signals") or []))
                >= limit]
        if full:
            raise Rejected("limit", f"at most {limit} strateg{'y' if limit == 1 else 'ies'} may be submitted on one "
                                    f"signal, and {', '.join(full)} already {'has' if len(full) == 1 else 'have'} "
                                    "that many")
    return check


def _missed_orders(ctx: RunContext, code: str, spec: dict, admissible: Callable) -> dict:
    """What the trial log keeps of the replays with missed orders before a hand-in is recorded. Rejected where one broke off,
    but not for code that this run was told so of before: that is recorded as it is."""
    existing = ctx.ledger.strategies()
    same = ctx.ledger.same_strategy(spec, existing)
    admissible(existing, same)                   # what the ledger would refuse is refused now
    if same is not None:
        return {}
    told = [t["id"] for t in ctx.ledger.trials(ctx.run_id) if t.get("tool") == "submit_strategy" and t.get("code_sha256") == _sha(code)
            and (t.get("rejection") or {}).get("check") == missed_orders.CHECK]
    if told:
        return {missed_orders.CHECK: {"told_in": told[-1]}}
    found = {missed_orders.CHECK: missed_orders.replayed(ctx, code, lambda: (prepared(ctx, code), *account(ctx)))}
    if found[missed_orders.CHECK]["broke_off"]:
        raise Rejected(missed_orders.CHECK, missed_orders.refusal(found[missed_orders.CHECK]), record=found)
    return found


def take_ideas(inp: Inputs, args: dict) -> list[str]:
    """The optional `ideas`: at most MAX_IDEAS texts of at most MAX_IDEA_LENGTH characters, each a
    relationship the developer thinks a finder should test. Kept for the owner; no tool returns them."""
    value = args.get("ideas")
    if value is None:
        return []
    if (not isinstance(value, list) or len(value) > MAX_IDEAS
            or not all(isinstance(v, str) and 0 < len(v.strip()) and len(v) <= MAX_IDEA_LENGTH for v in value)):
        inp.problem(f"ideas must be a list of at most {MAX_IDEAS} texts, each of 1 to {MAX_IDEA_LENGTH} characters")
        return []
    return [v.strip() for v in value]


def submit_strategy(ctx: RunContext, args: dict) -> Reply:
    """Input: {"code", "title", "description" (what it is meant to do), "rationale", "claim":
    optional, one of CLAIMS, `return` when left out, "max_risk": optional, "ideas": optional list of texts for the finders}.

    Refused, naming everything missing, unless: the static check passes; this exact code had a
    successful run_research_backtest in this run with the same claim and max_risk (which also means it kept to the
    account's rules); and the code holds no undeclared numbers. Refused too when it reads an unconfirmed
    signal (a stand-in is a signal like any other), or its backtest held a fund its signals'
    cards do not name, or when the same strategy was submitted with the other claim. Refused once, with check `missed_orders`,
    when it breaks off in a replay in which an order now and then is not filled (engine/tools/missed_orders.py): the same code
    handed in again is recorded. Otherwise the spec is frozen in the ledger for the evaluator, with the
    stand-ins it declares and, in its development record, the first measured day. Output:
    {"strategy_id", "checksum", "claim", "seen_through", "signals", "stand_ins", "trials_behind",
    "ideas_recorded"}. The replays show no result, so it counts no trials.

    A session with web access also says where the idea came from, as for register_signal.
    """
    web = has_web(ctx.record)
    inp = Inputs(args, "code", "title", "description", "rationale", "claim", "max_risk", "ideas", *(ORIGIN_FIELDS if web else ()))
    code = inp.code("decide", "(data, state, params)")
    title, description = inp.text("title", 120), inp.text("description", 2000)
    rationale = inp.text("rationale", 4000)
    claim, max_risk = take_claim(ctx, inp), take_max_risk(ctx, inp)
    ideas = take_ideas(inp, args)
    origin = take_origin(inp, args) if web else None
    inp.check()
    missing, problems = [], []
    if check_code(code, ctx.day_range):
        missing.append("static")
        problems.append("the code does not pass the static check (explore or check_constraints shows why)")
    try:
        declared, ids = read_declarations(code)
        stand_ins = read_stand_ins(code)
    except DeclarationError as e:
        raise Rejected("submit", f"cannot submit: {e}") from None
    check_confirmed(ctx, ids)
    trial = _last_backtest(ctx, _sha(code), claim, max_risk)
    funds = fund_record(ctx, ids)
    if funds is not None and trial is not None:
        held = (trial.get("funds") or {}).get("targeted")
        outside = sorted(set(held or []) - funds.allowed)
        if held is None:
            raise Rejected("funds", "the backtest of this code did not record the funds it held; run "
                                    "run_research_backtest again before submitting")
        if outside:
            funds.breach = {"fund": outside[0], "bar": None}
            raise Rejected("funds", funds.message())
    if trial is None:
        missing.append("backtest")
        sent = [t for t in ctx.ledger.trials(ctx.run_id) if t.get("tool") == "run_research_backtest"
                and t.get("status") == "ok" and t.get("code_sha256") == _sha(code)]
        with_claim = "" if not sent else (f" with the claim {claim}" if all(claim_of(t) != claim for t in sent) else
                                          f" with the claim {claim} and {'no max_risk' if max_risk is None else f'max_risk {max_risk:g}'}")
        problems.append(f"this exact code has no successful run_research_backtest{with_claim} in this run")
    undeclared = undeclared_numbers(code)
    if undeclared:
        missing.append("undeclared")
        shown = ", ".join(f"{n.value!r} on line {n.line}" for n in undeclared[:8])
        problems.append(f"the code holds numbers that are not declared in PARAMS ({shown}"
                        f"{' and more' if len(undeclared) > 8 else ''}); move each into PARAMS, or write it as a "
                        "result of declared values")
    if problems:
        raise Rejected("submit", "cannot submit yet: " + "; ".join(problems) + ". Required: "
                       + ", ".join(CHECK_NAMES[k] for k in missing),
                       [{"missing": k} for k in missing])
    ask_about_pages(ctx, origin)

    backtest = trial.get("backtest") or {}
    timing = execution(ctx, _schedule(ctx, code))
    totals = ctx.ledger.run_totals(ctx.run_id)
    log = ctx.ledger.trials(ctx.run_id)
    behind = {}
    for sid in ids:
        try:
            b = ctx.ledger.trials_behind_signal(sid)
            behind[sid] = {"trial_ids": len(b["trial_ids"]), "trials": b["trials"]}
        except LedgerError:
            behind[sid] = None
    spec = {
        "status": "submitted", "title": title, "description": description, "rationale": rationale, "claim": claim,
        **({} if max_risk is None else {"max_risk": max_risk}),
        "params": declared, "signals": ids, "stand_ins": stand_ins, **timing,
        "store": ctx.store, "store_kind": ctx.store_kind, "seen_through": ctx.cap, "run": ctx.run_id,
        "role": ctx.role, "backtest_trial_id": trial["id"],
        "development": backtest,
        "simulator": ctx.simulator,
        "research_settings": ctx.intraday_settings if timing else {
            k: ctx.settings[k] for k in ("walk_forward_train_bars", "walk_forward_test_bars", "walk_forward_gap")},
        "trials": {"run": {"calls": totals["calls"], "trials": totals["trials"],
                           "backtests": totals["by_tool"].get("run_research_backtest", {}).get("calls", 0),
                           "simulations": sum(int(t.get("simulations") or 0) for t in log),
                           "grid_points_tried": sum(int(t.get("grid_points_tried") or 0) for t in log)},
                   "signals": behind},
        "ancestry": [t["id"] for t in log],
    }
    if rule := signal_rule(ctx):          # what allowed its signals goes with it, and the evaluation judges by that
        spec["signal_rule"] = confirmation.kept_rule(rule, {sid: _confirmation(ctx, card) for sid, card in _cards(ctx, ids).items()})
    if origin:
        # for the owner and the final test (engine/evaluation.py): no reply says anything of it
        said, idea = declared_origin(ctx, origin)
        spec.update(web={**ctx.record["web"], **said}, **({"idea": idea} if idea else {}))
    if drew := ctx.record.get("features"):          # for the owner as well
        spec["features"] = drew
    spec["checksum"] = code_checksum(code, declared, ids, spec)
    admissible = _admissible(ctx, ctx.settings["max_strategies_per_signal"], ids, ctx.store, spec)
    replays = {}
    try:
        replays = _missed_orders(ctx, code, spec, admissible)
        spec, created = ctx.ledger.write_strategy(spec, code, admissible, ideas=ideas)
    except Rejected as r:
        raise Rejected(r.check, r.message, record={**replays, **r.record}, code=code) from None
    result = {"strategy_id": spec["strategy_id"], "status": "submitted", "checksum": spec["checksum"],
              "claim": claim, "max_risk": max_risk, "seen_through": ctx.cap, "params": declared, "signals": ids, "stand_ins": stand_ins,
              "trials_behind": spec["trials"], "ideas_recorded": len(ideas), **timing}
    if not created:
        # the same code, parameters and signals on the same data were frozen before: that spec stands
        result["already_submitted"] = (f"this exact strategy was submitted before as {spec['strategy_id']}; "
                                       "nothing new was written")
    return Reply(result=result, code=code, record={"strategy_id": spec["strategy_id"], "checksum": spec["checksum"],
                                                   "already_submitted": not created, "ideas": len(ideas), **replays})


# ---------- decline ----------

def decline(ctx: RunContext, args: dict) -> Reply:
    """Input: {"signal_ids": the registered signals considered, "reasons", "tried", "ideas":
    optional list of texts for the finders}.

    Records that these signals were closed with no strategy, and why, and closes the run's
    assignment: after it only list_universe, search_ledger and request_tool still answer. Output:
    {"decline_id", "signal_ids", "assignment": "closed", "trials", "ideas_recorded"}.
    """
    inp = Inputs(args, "signal_ids", "reasons", "tried", "ideas")
    reasons, tried = inp.text("reasons", 4000), inp.text("tried", 4000)
    ideas = take_ideas(inp, args)
    ids = args.get("signal_ids")
    # A five-minute assignment may have no visible cards at all. It must
    # still be possible to close it without guessing a hidden signal id.
    empty = ctx.interval == "5m" and ids == []
    if not empty and (not isinstance(ids, list) or not 1 <= len(ids) <= 20
            or not all(isinstance(i, str) and len(i) <= 40 for i in ids) or len(set(ids)) != len(ids)):
        inp.problem("signal_ids must be a list of 1 to 20 different registered signal ids, such as [\"sig-0001\"]")
    inp.check()
    if ctx.interval == "5m":
        check_confirmed(ctx, ids)
    problems = []
    for sid in ids:
        try:
            card = ctx.ledger.read_signal(sid)
        except LedgerError:
            problems.append(f"there is no registered signal {sid}")
            continue
        if card.get("store") != ctx.store or not no_later(card.get("seen_through"), ctx.cap):
            problems.append(f"{sid} is not a signal this run can work on")
    if problems:
        raise Rejected("signals", "; ".join(problems))
    totals = ctx.ledger.run_totals(ctx.run_id)
    try:
        entry, ctx.record = ctx.ledger.write_decline({
            "run": ctx.run_id, "role": ctx.role, "store": ctx.store, "store_kind": ctx.store_kind,
            "seen_through": ctx.cap, "signal_ids": ids, "reasons": reasons, "tried": tried,
            "ancestry": [t["id"] for t in ctx.ledger.trials(ctx.run_id)], "trials": totals["trials"],
            "backtests": totals["by_tool"].get("run_research_backtest", {}).get("calls", 0),
        }, ideas=ideas)
    except AssignmentClosed as e:
        raise Rejected("closed", f"{e}; start a new run") from None
    return Reply(result={"decline_id": entry["decline_id"], "signal_ids": ids, "assignment": "closed",
                         "trials": totals["trials"], "ideas_recorded": len(ideas)},
                 record={"decline_id": entry["decline_id"], "ideas": len(ideas)})
