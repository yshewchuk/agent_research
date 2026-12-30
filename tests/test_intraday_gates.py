"""The six gates on five-minute bars (engine/gates, docs/intraday-design.md "Decided in slice 4"), on made-up
markets in this process. The store, the ledger and the sandbox are in tests/test_intraday_evaluation.py."""
import dataclasses
from datetime import date
from functools import lru_cache

import numpy as np
import pytest

from engine.gates import REJECTED, TESTED, Subject, Timing, cut_inputs, evaluate, resolve_settings
from engine.gates.costs import scale_costs
from engine.gates.edge import edge_of, t_statistic
from engine.gates.settings import SESSIONS, for_sessions
from engine.intraday import session_schedule
from engine.sandbox.market import FIELDS, MarketData
from engine.sim.accounting import inputs_from_market, simulate
from engine.sim.schedule import parse_schedule
from engine.sim.time_of_day import Sizes, session_returns, time_of_day
from tests.study_intraday_checks import CASH, CONSTRAINTS, Plant, made, on_plant

FAST = {SESSIONS: {"stress": {"missed_order_seeds": 5, "resampling_samples": 200}, "evidence": {"samples": 500}}}
CHEAP = {"spread_bps": 0.1, "slippage_bps": 0.0}


@lru_cache(maxsize=1)
def planted():
    m = made(5, Plant("times", 0.6), first=date(2018, 1, 1), test=date(2019, 3, 1), last=date(2019, 9, 30))
    return m, cut_inputs(m.inputs, m.cap)


def judge(subject, development, full=None, settings=FAST, constraints=CONSTRAINTS, test_sessions=None):
    n = test_sessions or (len(np.unique(full.market.clock["session"][len(development.market):])) if full else 252)
    return evaluate(subject, development, release_holdout=None if full is None else lambda: full, settings=settings,
                    constraints=constraints, starting_cash=CASH, holdout_bars=n)


def gate(evaluation, name):
    return next(g for g in evaluation.gates if g["name"] == name)


def check(evaluation, gate_name, check_name):
    return next(c for c in gate(evaluation, gate_name)["checks"] if c["name"] == check_name)


def little(moves, first=date(2019, 1, 1), last=date(2020, 6, 30), costs=CHEAP):
    """One fund, A, that moves by `moves(rng, clock)` inside each bar and by nothing between bars. B never moves."""
    clock = session_schedule(first, last)
    inside = moves(np.random.default_rng(1), clock)
    close, still = np.exp(np.cumsum(inside)) * 50, np.full(len(inside), 50.0)
    raw = {"raw_close": np.c_[close, still], "raw_open": np.c_[close / np.exp(inside), still]}
    arrays = dict.fromkeys(FIELDS, raw["raw_close"]) | raw | {"open": raw["raw_open"], "dividend": np.zeros((len(close), 2))}
    market = MarketData(clock["key"], True, ["A", "B"], arrays, "disguised",
                        clock={k: clock[k] for k in ("session", "since_open", "to_close")})
    return inputs_from_market(market, costs=costs, cash_returns=0.0)


class Plan:
    """Holds what `weights(session, slot)` says; `session` counts from the market's first, `slot` from the open."""

    def __init__(self, market, weights):
        self.session = np.unique(market.clock["session"], return_inverse=True)[1]
        self.slot, self.weights = market.clock["since_open"], weights

    def decide(self, bar, holdings):
        return self.weights(int(self.session[bar]), int(self.slot[bar]))


def follows(weights, decisions, flat=True, **more):
    return Subject(lambda params, market: Plan(market, weights), {}, timing=Timing(parse_schedule(decisions, flat=flat), 1), **more)


# Bought at the open of bar 13 and sold at the open of bar 25, on every other session.
MORNING = ["open+11", "open+23"]


def every_other(session, slot):
    return {"A": 0.8} if session % 2 and slot < 20 else {}


def odd_sessions(clock):
    return np.unique(clock["session"], return_inverse=True)[1] % 2 == 1


def slots(clock, first, last):
    return (clock["since_open"] >= first) & (clock["since_open"] <= last)


# ---------- the path through the gates ----------

def test_a_real_effect_goes_through_all_six_gates_counted_in_sessions():
    m, development = planted()
    result = judge(on_plant(m, "times"), development, m.inputs)
    assert (result.verdict, result.failure) == (TESTED, None)
    assert [g["name"] for g in result.gates] == ["account_fit", "audit", "stress", "screen", "evidence", "holdout"]
    audit, test, sessions = gate(result, "audit")["numbers"], gate(result, "holdout")["numbers"], len(m.length)
    assert (audit["bars"], audit["counted_in"], audit["five_minute_bars"]) == (m.test_from, "sessions", m.cap)
    assert audit["edge"]["returns"] == m.test_from and audit["bars_with_fills"] <= m.test_from
    assert audit["block_bars"] == 10 and audit["longest_holding_sessions"] == 1
    assert test["bars"] == sessions - m.test_from and test["years"] == pytest.approx(test["bars"] / 252)
    changes = check(result, "evidence", "position_changes")
    assert changes["numbers"]["expected"] == pytest.approx(audit["bars_with_fills"] / m.test_from * test["bars"])
    assert "sessions with a fill" in changes["rule"]
    assert result.maximum_risk == {} and result.figures["development"]["steady"] is None
    # beside it, the accounts the developer's backtest shows
    beside = check(result, "stress", "benchmarks")["numbers"]["report"]
    assert set(beside) == {"strategy", "buy_and_hold", "time_of_day"} and beside["time_of_day"]["cost"] == 0


def test_the_t_statistic_takes_a_session_as_one_return():
    m, development = planted()
    subject = on_plant(m, "times")
    result = judge(subject, development)
    run = simulate(development, subject.make_source(subject.declared, development.market), starting_cash=CASH,
                   schedule=subject.timing.schedule, placement_bars=1)
    edge = session_returns(run) - time_of_day(development, run).returns
    assert len(edge) == m.test_from
    audit = gate(result, "audit")["numbers"]
    assert audit["edge"]["t"] == pytest.approx(t_statistic(edge, 10))
    # a session with several fills counts once
    bars = {f.bar for f in run.fills}
    traded = {int(development.market.clock["session"][b]) for b in bars}
    assert audit["bars_with_fills"] == len(traded) < len(bars)


def test_the_final_test_is_held_against_the_sizes_of_development():
    m, development = planted()
    subject = on_plant(m, "times")
    result = judge(subject, development, m.inputs)
    run = simulate(m.inputs, subject.make_source(subject.declared, m.inputs.market), starting_cash=CASH, start=m.cap,
                   schedule=subject.timing.schedule, placement_bars=1)
    sizes = Sizes.from_dict(result.sizes)                   # as the record keeps them
    frozen, own = (edge_of(run, time_of_day(m.inputs, run, s), 10, 252).t for s in (sizes, None))
    assert check(result, "holdout", "edge_t")["numbers"]["t"] == pytest.approx(frozen, abs=1e-12)
    assert abs(frozen - own) > 1e-3
    assert set(result.sizes["78"]["inside"]) == {"SC"} and len(result.sizes["78"]["inside"]["SC"]) == 78


def test_the_final_test_says_how_much_it_held_where_development_held_nothing():
    """In the final test one strategy also holds B, and A on the short sessions. It did neither in development."""
    def moves(rng, clock):
        return rng.normal(0, 0.0003, len(clock["key"])) + np.where(odd_sessions(clock) & slots(clock, 13, 24), 0.002, 0.0)

    inputs = little(moves, last=date(2020, 12, 31))
    clock = inputs.market.clock
    cap = int(np.searchsorted(clock["session"], (date(2020, 1, 1) - date(1970, 1, 1)).days))
    length = clock["since_open"] + clock["to_close"]
    first, short = len(np.unique(clock["session"][:cap])), set(np.unique(clock["session"], return_inverse=True)[1][length < 78])

    def as_before(session, slot):
        return {} if session in short else every_other(session, slot)

    def wider(session, slot):
        if session < first:
            return as_before(session, slot)
        return every_other(session, slot) | ({"B": 0.1} if slot < 20 else {})

    numbers = {}
    for weights in (as_before, wider):
        result = judge(follows(weights, MORNING), cut_inputs(inputs, cap), inputs)
        assert result.verdict == TESTED
        numbers[weights] = gate(result, "holdout")["numbers"]
    assert numbers[as_before]["held_beyond_the_mix"] == 0 and "note" not in numbers[as_before]
    subject = follows(wider, MORNING)
    run = simulate(inputs, subject.make_source({}, inputs.market), starting_cash=CASH, start=cap, schedule=subject.timing.schedule,
                   placement_bars=1)
    on_short = run.weights["A"].to_numpy() * (length[cap:] < 78)
    assert on_short.any() and numbers[wider]["held_beyond_the_mix"] == pytest.approx((run.weights["B"].to_numpy() + on_short).mean())
    assert "never held in development" in numbers[wider]["note"]


# ---------- what the track asks before any gate ----------

def test_only_the_return_claim_is_checked():
    m, development = planted()
    for more in ({"claim": "lower_risk"}, {"claim": "falling_markets"}, {"max_risk": 0.2}):
        with pytest.raises(ValueError, match="only the claim `return`"):
            judge(dataclasses.replace(on_plant(m, "times"), **more), development)


def test_a_strategy_has_a_timing_exactly_on_five_minute_bars():
    m, development = planted()
    with pytest.raises(ValueError, match="has a timing exactly"):
        judge(dataclasses.replace(on_plant(m, "times"), timing=None), development)


def test_the_track_has_thresholds_of_its_own():
    m, development = planted()
    subject = on_plant(m, "times")
    high = {"screen": {"min_t": 90.0}}
    assert judge(subject, development, settings={**FAST, **high}).verdict == "holdout_not_released"
    result = judge(subject, development, settings={SESSIONS: {**FAST[SESSIONS], **high}})
    assert result.failure is None and [w["check"] for w in result.weaknesses] == ["edge_t"]
    assert result.settings["screen"]["min_t"] == 90 and SESSIONS not in result.settings
    assert for_sessions(resolve_settings())["stress"]["fill_delay_bars"] == [1, 2]
    for bad in (1, [], [0], [1.5]):
        with pytest.raises(ValueError, match="intraday.stress.fill_delay_bars"):
            resolve_settings({SESSIONS: {"stress": {"fill_delay_bars": bad}}})
    with pytest.raises(ValueError, match="intraday.screen.min_t"):
        resolve_settings({SESSIONS: {"screen": {"min_t": True}}})


def test_a_check_of_the_wiring_is_part_of_the_audit():
    m, development = planted()
    found = [{"name": "development_signals_unchanged", "passed": False, "rule": "no later bar is read", "numbers": {"changed": ["sig-1"]}}]
    result = judge(dataclasses.replace(on_plant(m, "times"), audit_checks=lambda: found), development)
    assert (result.verdict, result.failure) == (REJECTED, {"gate": "audit", "checks": ["development_signals_unchanged"]})
    assert check(result, "audit", "development_signals_unchanged")["numbers"] == {"changed": ["sig-1"]}


def test_a_strategy_that_says_it_ends_every_session_flat_is_held_to_it():
    inputs = little(lambda rng, clock: rng.normal(0, 0.001, len(clock["key"])), last=date(2019, 4, 30))

    def too_late(flat):                 # its last decision cannot be filled before the close
        return follows(lambda session, slot: {"A": 0.5} if slot < 70 else {}, ["open+11", "close-1"], flat=flat)

    result = judge(too_late(True), inputs)
    assert result.verdict == REJECTED and result.failure["gate"] == "account_fit"
    assert "FLAT = True" in str(gate(result, "account_fit")["checks"])
    assert gate(judge(too_late(False), inputs), "account_fit")["passed"]


def test_the_promise_to_end_flat_holds_in_the_final_test_too():
    def moves(rng, clock):
        return rng.normal(0, 0.0003, len(clock["key"])) + np.where(odd_sessions(clock) & slots(clock, 13, 24), 0.002, 0.0)

    inputs = little(moves)
    cap = int(np.searchsorted(inputs.market.clock["session"], (date(2020, 1, 1) - date(1970, 1, 1)).days))
    first = len(np.unique(inputs.market.clock["session"][:cap]))

    def forgets(session, slot):         # from its 20th session of the final test on, it no longer sells
        return every_other(session, slot) if session < first + 20 else {"A": 0.8}

    result = judge(follows(forgets, MORNING), cut_inputs(inputs, cap), inputs)
    assert result.holdout_released and result.verdict == REJECTED
    assert result.failure == {"gate": "holdout", "checks": ["account_rules"]}


def test_the_released_bars_must_go_on_from_development_with_the_same_clock():
    m, development = planted()
    subject, was = on_plant(m, "times"), m.inputs.market
    other = MarketData(was.keys, True, was.symbols, was.arrays, was.store_kind, clock={**was.clock, "since_open": was.clock["since_open"] + 1})
    with pytest.raises(ValueError, match="development inputs followed by"):
        judge(subject, development, dataclasses.replace(m.inputs, market=other))
    with pytest.raises(ValueError, match="development inputs followed by"):
        judge(subject, development, m.inputs, test_sessions=len(m.inputs.market) - m.cap)      # bars, not sessions


# ---------- the stress checks ----------

@pytest.mark.parametrize("last, held", [(13, [False, False]), (14, [True, False]), (24, [True, True])])
def test_every_later_fill_must_keep_the_edge(last, held):
    """A rises on every other session from bar 13 to bar `last`. An order that is late buys at bar 14 or 15."""
    def moves(rng, clock):
        return rng.normal(0, 0.0003, len(clock["key"])) + np.where(odd_sessions(clock) & slots(clock, 13, last), 0.004, 0.0)

    late = check(judge(follows(every_other, MORNING), little(moves, costs={"spread_bps": 2.0, "slippage_bps": 0.0})), "stress", "late_fills")
    assert [(row["bars_late"], row["positive"]) for row in late["numbers"]["delays"]] == [(1, held[0]), (2, held[1])]
    assert late["passed"] is all(held)


def test_dearer_costs_make_the_first_bars_dearer_too():
    inputs = little(lambda rng, clock: rng.normal(0, 0.001, len(clock["key"])), last=date(2019, 3, 29),
                    costs={"spread_bps": 2.0, "slippage_bps": 1.0})
    was, dear = inputs.costs["A"], scale_costs(inputs, 3).costs["A"]
    assert was.open_rate > was.rate
    assert (dear.rate, dear.open_rate, dear.open_bars) == pytest.approx((3 * was.rate, 3 * was.open_rate, was.open_bars))


def test_an_edge_from_short_sessions_alone_does_not_hold():
    def moves(rng, clock):
        short = clock["since_open"] + clock["to_close"] < 78
        return rng.normal(0, 0.0001, len(short)) + np.where(slots(clock, 13, 24) & short, np.where(odd_sessions(clock), 0.03, -0.03), 0.0)

    result = judge(follows(every_other, MORNING), little(moves, last=date(2020, 12, 31), costs={"spread_bps": 1.0, "slippage_bps": 0.0}))
    short = check(result, "stress", "short_days")
    assert gate(result, "audit")["numbers"]["edge"]["annual_edge"] > 0 and check(result, "stress", "benchmarks")["passed"]
    assert short["passed"] is False and short["numbers"]["short_sessions"] == 5
    assert short["numbers"]["annual_edge"] < 0 < short["numbers"]["short_sessions_add_a_year"]


# ---------- holdings kept overnight ----------

def test_the_block_grows_with_the_sessions_a_position_is_held():
    """Held for 20 sessions, then not for 20: the average holding is 20 sessions, and a block is as long."""
    inputs = little(lambda rng, clock: rng.normal(0, 0.0003, len(clock["key"])), last=date(2020, 12, 31))
    result = judge(follows(lambda session, slot: {"A": 0.8} if session // 20 % 2 else {}, ["open+11"], flat=False), inputs)
    audit = gate(result, "audit")["numbers"]
    assert audit["holding_period_bars"] == pytest.approx(20, rel=0.15)
    assert audit["block_bars"] == int(np.ceil(audit["holding_period_bars"])) > 10
    assert audit["longest_holding_sessions"] == 21          # the session of the purchase and that of the sale count


# ---------- an idea from the web ----------

def test_the_sessions_a_web_source_can_have_seen_are_shown_apart():
    m, development = planted()
    subject = on_plant(m, "times")
    result = judge(dataclasses.replace(subject, discount=0.1, seen_bars=30), development, m.inputs)
    run = simulate(m.inputs, subject.make_source(subject.declared, m.inputs.market), starting_cash=CASH, start=m.cap,
                   schedule=subject.timing.schedule, placement_bars=1)
    growth = np.prod(1 + session_returns(run)[:30]) ** (252 / 30) - 1
    assert result.figures["holdout_seen"]["strategy"]["yearly_return"] == pytest.approx(growth)
