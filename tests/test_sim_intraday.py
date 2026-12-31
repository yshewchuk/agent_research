"""Five-minute bar simulation: schedule parsing, hand-worked accounting, costs by time of day,
decision-source parity, look-ahead isolation, planted-effect calibration, and session statistics.
"""
from __future__ import annotations

import math
import os
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine.intraday import BAR_MINUTES, day_minutes, session_schedule
from engine.intraday_market import Fund, make_market
from engine.runner import Limits, Runner, RunnerConfig, StrategyError
from engine.runnercheck import STRATEGY_HEADER, STRATEGY_MARKER
from engine.sandbox import lockdown
from engine.sandbox.market import MarketData, build_market
from engine.sim.accounting import (
    FlatBreach,
    RuleBreach,
    Unfilled,
    build_inputs,
    inputs_from_market,
    load_costs,
    simulate,
)
from engine.sim.decisions import Holdings, InProcessSource, trusted_factory
from engine.sim.sandboxed import SandboxedSource, sandbox_factory
from engine.sim.schedule import Schedule, ScheduleError, parse_schedule, read_schedule
from engine.sim.stats import performance_frame, stats
from engine.simconfig import simulator_settings

SUPPORT = lockdown.support()
needs_sandbox = pytest.mark.skipif(
    not SUPPORT["ok"],
    reason="runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(SUPPORT["missing"]),
)


def exact(values, expected, atol=1e-9):
    np.testing.assert_allclose(values, expected, atol=atol, rtol=0)


def left_behind(folder: Path) -> list:
    mark, found = str(folder).encode(), []
    for pid in os.listdir("/proc"):
        if pid.isdigit():
            try:
                if mark in open(f"/proc/{pid}/cmdline", "rb").read():
                    found.append(pid)
            except OSError:
                pass
    jobs = folder / "jobs"
    return found + (sorted(p.name for p in jobs.iterdir()) if jobs.is_dir() else [])


@pytest.fixture
def runner(tmp_path):
    return Runner(RunnerConfig(jobs_dir=tmp_path / "jobs", limits=Limits(decision_seconds=10, simulation_seconds=60)))


def make_simple_5m(first: date, last: date, prices: dict[str, dict[int, tuple[float, float]] | float], *,
                   missing: dict[str, set[int]] | None = None,
                   splits: list[tuple[str, date, float, float]] | None = None,
                   dividends: list[tuple[str, date, float]] | None = None):
    """Build exact five-minute tables on the real XNYS schedule for hand-worked tests.

    `prices[sym]` is either a constant float, a list/array of (open, close) pairs of length n,
    or a mapping `bar_idx -> (open, close)` defaulting to (100.0, 100.0).
    """
    clock = session_schedule(first, last)
    keys = clock["key"]
    n = len(keys)
    missing = missing or {}
    rows = []
    for sym, spec in prices.items():
        skip = missing.get(sym, set())
        for i in range(n):
            if i in skip:
                continue
            if isinstance(spec, (int, float)):
                o = c = float(spec)
            elif isinstance(spec, dict):
                o, c = spec.get(i, (100.0, 100.0))
            else:
                o, c = spec[i]
            rows.append({
                "ticker": sym, "date": int(keys[i]),
                "open": float(o), "high": max(float(o), float(c)),
                "low": min(float(o), float(c)), "close": float(c),
                "volume": 1000.0, "vwap": 0.5 * (float(o) + float(c)),
            })
    bars = pd.DataFrame(rows)
    sp = (pd.DataFrame([(t, day_minutes(d), float(a), float(b)) for t, d, a, b in splits],
                       columns=["ticker", "known_date", "split_from", "split_to"])
          if splits else None)
    dv = (pd.DataFrame([(t, day_minutes(d), float(amt)) for t, d, amt in dividends],
                       columns=["ticker", "known_date", "cash_amount"])
          if dividends else None)
    return bars, sp, dv, clock


class ScriptedDecisions:
    """DecisionSource returning targets keyed by bar index (or callable of bar, holdings)."""

    def __init__(self, targets: dict[int, dict | None]):
        self.targets = dict(targets)
        self.seen: list[tuple[int, Holdings]] = []

    def decide(self, bar: int, holdings: Holdings):
        self.seen.append((bar, holdings))
        return self.targets.get(bar)


# ---------- 1. Schedule parsing and short-session resolution ----------

def test_schedule_parsing_and_short_session_resolution():
    sched = parse_schedule(["open+6", "close-4", "10:00", "open+50", "open+38", "close"])
    assert sched == Schedule(
        every=False, from_open=(6, 38, 50), from_close=(0, 4), times=(600,),
        flat=False, slots=("open+6", "close-4", "10:00", "open+50", "open+38", "close-0"),
    )
    assert parse_schedule("every", flat=True) == Schedule(every=True, flat=True)
    assert sched.as_dict() == {"decisions": ["open+6", "close-4", "10:00", "open+50", "open+38", "close-0"], "flat": False}

    # 2024-07-02 (full 78-bar day) and 2024-07-03 (13:00 early close, 42 bars)
    bars, _, _, clock = make_simple_5m(date(2024, 7, 2), date(2024, 7, 3), {"A": 100.0})
    market = build_market(bars, clock=clock)
    assert len(market) == 78 + 42

    # On full day (bars 0..77):
    #   open+6 and 10:00 BOTH resolve to bar 5 (asked once!)
    #   open+38 -> bar 37, open+50 -> bar 49, close-4 -> bar 73, close-0 -> bar 77
    # On short day (bars 78..119, 42 bars):
    #   open+6 and 10:00 -> bar 83 (asked once!)
    #   open+38 and close-4 BOTH resolve to bar 78 + 37 = 115 (asked once!)
    #   open+50 does not exist -> skipped!
    #   close-0 -> bar 119
    resolved = sched.resolve(market).tolist()
    assert resolved == [5, 37, 49, 73, 77, 83, 115, 119]

    # Wall-clock time past 13:00 (e.g. 15:40) is skipped on a short day
    wall = parse_schedule(["10:00", "15:40"])
    assert wall.resolve(market).tolist() == [5, 73, 83]
    assert parse_schedule("every").resolve(market).tolist() == list(range(120))


def test_read_schedule_from_source_without_executing_and_rejects_bad_declarations():
    text = (
        'DECISIONS = ["open+6", "close-4"]\n'
        'FLAT = True\n'
        'raise SystemExit("never run")\n'
        'def decide(data, state, params):\n    return None\n'
    )
    sched = read_schedule(text)
    assert sched == parse_schedule(["open+6", "close-4"], flat=True)
    assert read_schedule('DECISIONS = "every"\n') == Schedule(every=True, flat=False)

    for bad, msg in (
        ("PARAMS = {}\n", "DECISIONS"),
        ("DECISIONS = []\n", "at least one"),
        ('DECISIONS = ["open+6", "open+6"]\n', "more than once"),
        ('DECISIONS = ["close", "close-0"]\n', "more than once"),
        ('DECISIONS = ["open+0"]\n', "unrecognised"),
        ('DECISIONS = ["open+79"]\n', "between 1 and 78"),
        ('DECISIONS = ["close-78"]\n', "between 0 and 77"),
        ('DECISIONS = ["09:30"]\n', "09:35 and 16:00"),
        ('DECISIONS = ["10:03"]\n', "five-minute boundary"),
        ('DECISIONS = ["16:05"]\n', "09:35 and 16:00"),
        ('DECISIONS = ["open+" + "6"]\n', "string literals"),
        ('DECISIONS = "every"\nFLAT = 1\n', "True or False"),
        ('DECISIONS = "every"\nDECISIONS = ["open+6"]\n', "more than once"),
        ("DECISIONS = [\n", "does not parse"),
    ):
        with pytest.raises(ScheduleError, match=msg):
            read_schedule(bad)

    with pytest.raises(ScheduleError, match="conflicts"):
        parse_schedule(sched, flat=False)


# ---------- 2. Hand-calculated accounts ----------

def test_hand_worked_round_trip_in_one_session_with_opening_and_midday_costs():
    # Single regular session: 2024-01-02 (78 bars, 09:30 to 16:00).
    # Decide at open+1 (bar 0, 09:35, close 100) to buy 50% -> placement_bars=1 -> fills at bar 2 (09:40 open,
    # since_open=3 <= 6 -> opening spread applies!).
    # Decide at close-4 (bar 73, 15:40, close 102) to exit {} -> fills at bar 75 (15:45 open,
    # since_open=76 > 6 -> midday spread applies!).
    # Costs: spread_bps=2 (half-spread), slippage_bps=1, open_spread_bars=6, open_spread_multiplier=2,
    # commission_per_order=1.0.
    #   Buy rate at bar 2 (since_open=3 <= 6): (2*2 + 1) / 10000 = 0.0005 (5 bps)
    #   Sell rate at bar 75 (since_open=76 > 6): (2 + 1) / 10000 = 0.0003 (3 bps)
    # Hand calculation:
    #   Bar 0 close=100, cash=10000, equity=10000 -> target = floor(0.5 * 10000 / 100) = 50 shares.
    #   Bar 2 open=100 -> paid = 100 * 1.0005 = 100.05; cost = 50 * 0.05 + 1.0 = 3.50.
    #     cash = 10000 - (50 * 100.05 + 1.0) = 4996.50.
    #   Bar 73 close=102 -> equity = 4996.50 + 50 * 102 = 10096.50; decide {} -> order -50 shares.
    #   Bar 75 open=104 -> paid = 104 * (1 - 0.0003) = 103.9688;
    #     cost = 50 * (104 * 0.0003) + 1.0 = 1.56 + 1.0 = 2.56.
    #     cash = 4996.50 + 50 * 103.9688 - 1.0 = 4996.50 + 5198.44 - 1.0 = 10193.94.
    prices = {0: (100.0, 100.0), 2: (100.0, 101.0), 73: (102.0, 102.0), 75: (104.0, 104.0)}
    bars, _, _, clock = make_simple_5m(date(2024, 1, 2), date(2024, 1, 2), {"A": prices})
    inputs = build_inputs(
        bars, clock=clock,
        costs={"spread_bps": 2, "slippage_bps": 1, "commission_per_order": 1.0,
               "open_spread_bars": 6, "open_spread_multiplier": 2},
        cash_returns=0.0001,  # first session earns 0 interest
    )
    src = ScriptedDecisions({0: {"A": 0.5}, 73: {}})
    run = simulate(inputs, src, starting_cash=10_000, schedule=["open+1", "close-4"], placement_bars=1, flat=True)

    assert [b for b, _ in src.seen] == [0, 73]
    assert run.placement_bars == 1 and run.interval == "5m"
    assert len(run.fills) == 2
    f0, f1 = run.fills
    assert (f0.bar, f0.fund, f0.shares, f0.decision_bar, f0.time) == (2, "A", 50, 0, pd.Timestamp("2024-01-02 09:40"))
    assert (f1.bar, f1.fund, f1.shares, f1.decision_bar, f1.time) == (75, "A", -50, 73, pd.Timestamp("2024-01-02 15:45"))
    exact([f0.price, f1.price], [100.05, 103.9688])
    exact([f0.cost, f1.cost], [3.50, 2.56])
    exact(run.total_cost, 6.06)
    exact(run.cash.iloc[0], 10_000.0)
    exact(run.cash.iloc[2], 4996.50)
    exact(run.cash.iloc[75], 10193.94)
    exact(run.equity.iloc[73], 10096.50)
    exact(run.equity.iloc[-1], 10193.94)
    exact(run.session_equity.iloc[0], 10193.94)
    exact(run.interest.sum(), 0.0)
    assert len(run.sessions_with_holdings) == 0
    assert run.flat_breaches == []
    assert run.unfilled == []
    # Holdings handed to the strategy match recorded account state exactly
    for bar, h in src.seen:
        assert h.shares == run.shares.iloc[bar].to_dict()
        assert h.weights == run.weights.iloc[bar].to_dict()
        assert (h.cash, h.equity) == (run.cash.iloc[bar], run.equity.iloc[bar])

    rep = stats(run)
    exact(rep["total_return"], 193.94 / 10_000)
    assert rep["sessions"] == 1 and rep["orders"] == 2 and rep["missed_orders"] == 0
    exact(rep["cost"], 6.06)
    assert rep["average_invested"] > 0.4  # invested for 73 of 78 bars despite 0% at session close
    assert rep["sessions_with_holdings"] == 0 and rep["flat_breaches"] == 0
    assert rep["placement_bars"] == 1


def test_hand_worked_overnight_weekend_hold_and_interest_over_weekend():
    # Thu 2024-01-04 (bars 0..77), Fri 2024-01-05 (bars 78..155), Mon 2024-01-08 (bars 156..233).
    # Buy 50% at Thu open+6 (bar 5, close 100) -> fills bar 7 (Thu 10:05 open=100) -> 50 shares, cash=5000.
    # Hold overnight Thu->Fri and over weekend Fri->Mon.
    # Exit at Mon close-4 (bar 229, close 110) -> fills bar 231 (Mon 15:45 open=110).
    # Per-session cash return = 0.001 (0 on Thu, credited ONCE at Fri 09:30 open and ONCE at Mon 09:30 open).
    # Hand calculation (zero costs):
    #   Thu bar 7: buy 50 @ 100 -> cash = 5000, shares = 50.
    #   Fri bar 78 (first bar of Fri): interest = 5000 * 0.001 = 5.0 -> cash = 5005. Bars 79..155: 0 interest.
    #   Mon bar 156 (first bar of Mon, after weekend!): interest = 5005 * 0.001 = 5.005 -> cash = 5010.005.
    #     Bars 157..233: 0 interest!
    #   Mon bar 231: sell 50 @ 110 -> cash = 5010.005 + 5500 = 10510.005.
    bars_spec = [(100.0, 100.0)] * 78 + [(104.0, 104.0)] * 78 + [(110.0, 110.0)] * 78
    bars, _, _, clock = make_simple_5m(date(2024, 1, 4), date(2024, 1, 8), {"A": bars_spec})
    inputs = build_inputs(bars, clock=clock, cash_returns=0.001)
    src = ScriptedDecisions({5: {"A": 0.5}, 229: {}})
    run = simulate(inputs, src, starting_cash=10_000, schedule=["open+6", "close-4"], placement_bars=1, flat=False)

    exact(run.interest.iloc[:78], 0.0)
    exact(run.interest.iloc[78], 5.0)
    exact(run.interest.iloc[79:156], 0.0)
    exact(run.interest.iloc[156], 5.005)
    exact(run.interest.iloc[157:], 0.0)
    exact(run.session_equity, [10_000.0, 10_205.0, 10_510.005])
    exact(run.session_cash_returns, [0.0, 0.001, 0.001])
    assert list(run.sessions_with_holdings) == [pd.Timestamp("2024-01-04"), pd.Timestamp("2024-01-05")]
    assert run.sessions_with_holdings.dtype == run.session_equity.index.dtype
    assert list(performance_frame(run).ended_with_holdings) == [1, 1, 0]
    rep = stats(run)
    assert rep["sessions_with_holdings"] == rep["by_year"][2024]["sessions_with_holdings"] == 2
    # days are compared as days, whatever unit an index counts them in
    run.sessions_with_holdings = run.sessions_with_holdings.as_unit("s")
    assert stats(run)["sessions_with_holdings"] == 2
    assert run.flat_breaches == []

    # Same run declared flat=True keeps the REAL P&L and records both flat-close breaches!
    run_flat = simulate(inputs, ScriptedDecisions({5: {"A": 0.5}, 229: {}}),
                        starting_cash=10_000, schedule=["open+6", "close-4"], placement_bars=1, flat=True)
    pd.testing.assert_series_equal(run_flat.equity, run.equity, check_exact=True)
    assert run_flat.flat_breaches == [
        FlatBreach(77, pd.Timestamp("2024-01-04"), {"A": 50}),
        FlatBreach(155, pd.Timestamp("2024-01-05"), {"A": 50}),
    ]
    assert stats(run_flat)["flat_breaches"] == 2

    # Per-bar non-zero cash returns on interior bars are refused
    bad_rates = np.full(len(bars), 0.001)
    with pytest.raises(ValueError, match="once per session"):
        inputs_from_market(inputs.market, cash_returns=bad_rates)


def test_hand_worked_early_close_and_orders_due_after_session_last_bar():
    # 2024-07-03 (early close 13:00, 42 bars: 0..41) and 2024-07-05 (regular 78 bars: 42..119; July 4 holiday).
    # Decide at bar 0 (open+1, 09:35) to buy 50% -> fills bar 2 (09:40 open=100) -> 50 shares.
    # Decide at bar 40 (close-1, 12:55, to_close=1) to exit {} with placement_bars=1:
    #   raw_fill = 42 > 41 (session_last of the early close!).
    #   - For flat=True: order expires unfilled at 13:00 close -> Unfilled(41, "A", -50, "session_close", 13:00, 40).
    #     Strategy still holds 50 shares at 13:00 close -> real overnight P&L to July 5 ($106!) + FlatBreach recorded!
    #     At July 5 open+1 (bar 42), strategy sees shares=50 and exits -> fills bar 44 (09:40 open=106).
    #   - For flat=False: order carries to next session's first bar (bar 42, July 5 09:30 open=105)!
    bars_spec = [(100.0, 100.0)] * 42 + [(105.0, 105.0), (105.0, 105.0)] + [(106.0, 106.0)] * 76
    bars, _, _, clock = make_simple_5m(date(2024, 7, 3), date(2024, 7, 5), {"A": bars_spec})
    inputs = build_inputs(bars, clock=clock)

    run_flat = simulate(inputs, ScriptedDecisions({0: {"A": 0.5}, 40: {}, 42: {}}),
                        starting_cash=10_000, schedule=["open+1", "close-1"], placement_bars=1, flat=True)
    assert run_flat.unfilled == [
        Unfilled(41, "A", -50, "session_close", time=pd.Timestamp("2024-07-03 13:00"), decision_bar=40),
    ]
    assert run_flat.flat_breaches == [FlatBreach(41, pd.Timestamp("2024-07-03"), {"A": 50})]
    assert [(f.bar, f.shares, f.time) for f in run_flat.fills] == [
        (2, 50, pd.Timestamp("2024-07-03 09:40")),
        (44, -50, pd.Timestamp("2024-07-05 09:40")),
    ]
    exact(run_flat.equity.iloc[-1], 10_300.0)   # 5000 + 50 * 106

    run_over = simulate(inputs, ScriptedDecisions({0: {"A": 0.5}, 40: {}}),
                        starting_cash=10_000, schedule=["open+1", "close-1"], placement_bars=1, flat=False)
    assert run_over.unfilled == []
    assert run_over.flat_breaches == []
    assert [(f.bar, f.shares, f.time, f.decision_bar) for f in run_over.fills] == [
        (2, 50, pd.Timestamp("2024-07-03 09:40"), 0),
        (42, -50, pd.Timestamp("2024-07-05 09:30"), 40),
    ]
    exact(run_over.equity.iloc[-1], 10_250.0)   # 5000 + 50 * 105


def test_hand_worked_missing_fill_bar_and_missing_decision_bar():
    # Single session 2024-01-02.
    # 1) Missing fill bar: bar 7 (10:05 open) is missing for A. Decision at bar 5 (10:00) with placement_bars=1
    #    targets bar 7 -> NOT filled at bar 8; cancelled and recorded as Unfilled(7, "A", 50, "missing_bar", 10:05, 5).
    # 2) Buy fills on bar 12 (10:30 open=100) from decision at bar 10.
    # 3) Missing decision bar: bar 73 (15:40) is missing for A, strategy still decides {} -> sells at bar 75 (15:45 open=102)!
    prices = {i: (100.0, 100.0) for i in range(78)}
    prices[8] = (200.0, 200.0)     # later bar with different price: must NOT fill here
    prices[75] = (102.0, 102.0)
    bars, _, _, clock = make_simple_5m(date(2024, 1, 2), date(2024, 1, 2), {"A": prices}, missing={"A": {7, 73}})
    inputs = build_inputs(bars, clock=clock)
    src = ScriptedDecisions({5: {"A": 0.5}, 10: {"A": 0.5}, 73: {}})
    run = simulate(inputs, src, starting_cash=10_000, schedule=["open+6", "open+11", "close-4"], placement_bars=1)

    assert run.unfilled == [
        Unfilled(7, "A", 50, "missing_bar", time=pd.Timestamp("2024-01-02 10:05"), decision_bar=5),
    ]
    assert [(f.bar, f.shares, f.price) for f in run.fills] == [(12, 50, 100.0), (75, -50, 102.0)]
    exact(run.equity.iloc[-1], 10_100.0)
    assert stats(run)["missed_orders"] == 1


def test_hand_worked_split_and_dividend_while_holding_and_pending_order():
    # Two sessions: 2024-01-02 (bars 0..77) and 2024-01-03 (bars 78..155).
    # Fund A: 2-for-1 split (1 -> 2) AND $0.50 dividend on 2024-01-03 (first bar 78).
    # Fund B: 4-for-1 reverse split (4 -> 1) AND $2.00 dividend on 2024-01-03 (first bar 78).
    # Day 1 bar 0 (open+1, placement_bars=0 -> fills bar 1): buy 50% A (@100 -> 50 sh) and 30% B (@30 -> 100 sh? Wait:
    #   cash=10000: 0.5*10000/100 = 50 sh of A ($5000); 0.3*10000/30 = 100 sh of B -> let's use B@40 -> 75 sh ($3000)?
    #   Let's use B@100 -> 10 sh (0.10 weight = $1000) so 10 * 1/4 = 2.5 shares -> 2 shares + 0.5 fractional cash!
    #   At bar 77 (close-0, flat=False), decide {"A": 0.25, "B": 0.05}:
    #     At bar 77: A close=100 (50 sh = $5000), B close=100 (10 sh = $1000), cash=4000, equity=10000.
    #     A target = floor(2500 / 100) = 25 -> pending order -25 shares (due bar 78).
    #     B target = floor(500 / 100) = 5 -> pending order -5 shares (due bar 78).
    # Day 2 bar 78 open: A opens @ 51, B opens @ 400.
    #   1) Splits BEFORE dividends and fills:
    #      A: 50 * 2 = 100 sh; pending order -25 * 2 = -50 sh.
    #      B: divmod(10 * 1/4, 1) = (2 sh, 1/2 sh); cash += 400 * 0.5 = +200 -> cash = 4200.
    #         pending order int(-5 * 1/4) = -1 sh (toward zero!).
    #   2) Dividends on post-split overnight shares BEFORE fills:
    #      A: 100 * 0.50 = $50.  B: 2 * 2.00 = $4.  Total div = $54 -> cash = 4254.
    #   3) Fills at bar 78 open (zero costs):
    #      A sells 50 @ 51 -> +2550 (50 sh left).
    #      B sells 1 @ 400 -> +400 (1 sh left).
    #      cash = 4254 + 2550 + 400 = 7204.
    #   4) Bar 78 close: A=52, B=400 -> equity = 7204 + 50*52 + 1*400 = 10204.
    a_prices = [(100.0, 100.0)] * 78 + [(51.0, 52.0)] * 78
    b_prices = [(100.0, 100.0)] * 78 + [(400.0, 400.0)] * 78
    bars, sp, dv, clock = make_simple_5m(
        date(2024, 1, 2), date(2024, 1, 3),
        {"A": a_prices, "B": b_prices},
        splits=[("A", date(2024, 1, 3), 1, 2), ("B", date(2024, 1, 3), 4, 1)],
        dividends=[("A", date(2024, 1, 3), 0.50), ("B", date(2024, 1, 3), 2.00)],
    )
    inputs = build_inputs(bars, sp, dv, clock=clock)
    src = ScriptedDecisions({0: {"A": 0.5, "B": 0.1}, 77: {"A": 0.25, "B": 0.05}})
    run = simulate(inputs, src, starting_cash=10_000, schedule=["open+1", "close"], placement_bars=0, flat=False)

    assert run.shares.A.iloc[77] == 50 and run.shares.A.iloc[78] == 50
    assert run.shares.B.iloc[77] == 10 and run.shares.B.iloc[78] == 1
    exact(run.dividends.iloc[78], 54.0)
    exact(run.dividends.sum(), 54.0)
    exact(run.cash.iloc[78], 7204.0)
    exact(run.equity.iloc[78], 10_204.0)
    assert [(f.bar, f.fund, f.shares) for f in run.fills] == [
        (1, "A", 50), (1, "B", 10), (78, "A", -50), (78, "B", -1),
    ]


def test_hand_worked_order_limit_spanning_a_holiday():
    # Real XNYS sessions spanning MLK Day holiday (Mon 2024-01-15):
    #   s0: Thu 2024-01-11 (bars 0..77)
    #   s1: Fri 2024-01-12 (bars 78..155)
    #   [Mon 2024-01-15: MLK Day holiday - not a session!]
    #   s2: Tue 2024-01-16 (bars 156..233)
    #   s3: Wed 2024-01-17 (bars 234..311)
    #   s4: Thu 2024-01-18 (bars 312..389)   <-- 5th session (s0..s4 = 5 sessions over 8 calendar days!)
    #   s5: Fri 2024-01-19 (bars 390..467)   <-- 6th session: s0 expires!
    bars, _, _, clock = make_simple_5m(date(2024, 1, 11), date(2024, 1, 19), {"A": 100.0})
    inputs = build_inputs(bars, clock=clock)
    assert len(np.unique(clock["session"])) == 6

    # Fills on s0 (bar 2), s2 (bar 158), s4 (bar 314) -> 3 fills inside 5 sessions [s0..s4] -> breaches limit=2!
    breach_src = ScriptedDecisions({0: {"A": 1.0}, 156: {}, 312: {"A": 1.0}})
    with pytest.raises(RuleBreach, match="bar 314: max_orders_per_week"):
        simulate(inputs, breach_src, starting_cash=10_000, schedule=["open+1"], placement_bars=1, max_orders_per_week=2)

    # Moving the 3rd fill to s5 (bar 392) -> s0 has rolled off the 5-session window [s1..s5] -> permitted!
    ok_src = ScriptedDecisions({0: {"A": 1.0}, 156: {}, 390: {"A": 1.0}})
    run = simulate(inputs, ok_src, starting_cash=10_000, schedule=["open+1"], placement_bars=1, max_orders_per_week=2)
    assert run.orders_per_week.tolist() == [1, 1, 2, 2, 2, 2]
    assert stats(run)["max_orders_per_week"] == 2


@pytest.mark.parametrize("delay,expected_fill_bar,expected_time,expected_open", [
    (0, 6, "2024-01-02 10:00", 101.0),
    (1, 7, "2024-01-02 10:05", 104.0),
    (3, 9, "2024-01-02 10:15", 108.0),
])
def test_hand_worked_placement_bars_0_1_and_3_keeps_decision_size(delay, expected_fill_bar, expected_time, expected_open):
    # Decision at bar 5 (10:00, close=100) targets {"A": 0.5} -> 50 shares sized at bar 5.
    # Prices rise sharply during the delay (closes 120, 130, 140 on bars 6, 7, 8):
    # the order MUST stay 50 shares (not re-sized at later bars!).
    prices = {
        5: (100.0, 100.0),
        6: (101.0, 120.0),
        7: (104.0, 130.0),
        8: (106.0, 140.0),
        9: (108.0, 110.0),
    }
    bars, _, _, clock = make_simple_5m(date(2024, 1, 2), date(2024, 1, 2), {"A": prices})
    inputs = build_inputs(bars, clock=clock)
    run = simulate(inputs, ScriptedDecisions({5: {"A": 0.5}}),
                   starting_cash=10_000, schedule=["open+6"], placement_bars=delay)
    assert run.placement_bars == delay
    assert len(run.fills) == 1
    f = run.fills[0]
    assert (f.bar, f.fund, f.shares, f.price, f.decision_bar, f.time) == (
        expected_fill_bar, "A", 50, expected_open, 5, pd.Timestamp(expected_time)
    )
    exact(run.cash.iloc[expected_fill_bar], 10_000.0 - 50 * expected_open)
    assert run.shares.A.iloc[expected_fill_bar - 1] == 0
    assert run.shares.A.iloc[expected_fill_bar] == 50

    # Repeating the same target on every bar during a 3-bar delay does NOT double-buy or oscillate!
    if delay == 3:
        every_run = simulate(inputs, ScriptedDecisions({b: {"A": 0.5} for b in range(5, 10)}),
                             starting_cash=10_000, schedule="every", placement_bars=3)
        assert [(x.bar, x.shares) for x in every_run.fills[:1]] == [(9, 50)]
        assert every_run.shares.A.iloc[9] == 50


def test_costs_by_time_of_day_validation_and_simconfig(research_instance):
    loaded = load_costs({
        "spread_bps": 2, "slippage_bps": 1, "spread_bps_by_fund": {"THIN": 8},
        "open_spread_bars": 6, "open_spread_multiplier": 2,
    }, ["LIQ", "THIN"])
    exact([loaded["LIQ"].rate, loaded["LIQ"].open_rate], [0.0003, 0.0005])
    exact([loaded["THIN"].rate, loaded["THIN"].open_rate], [0.0009, 0.0017])
    assert loaded["LIQ"].open_bars == 6

    with pytest.raises(ValueError, match="open_spread_bars"):
        load_costs({"open_spread_bars": -1}, ["A"])
    with pytest.raises(ValueError, match="open_spread_multiplier"):
        load_costs({"open_spread_multiplier": 0.5}, ["A"])

    # simulator_settings exposes defaults even when keys are absent from costs.yaml
    s = simulator_settings(research_instance)
    assert s["costs"]["open_spread_bars"] == 6
    assert s["costs"]["open_spread_multiplier"] == 2.0


# ---------- 3. Decision source parity (SandboxedSource vs InProcessSource) ----------

INTRADAY_STRATEGY = '''PARAMS = {"lookback": 6, "cap": 0.8}
SIGNALS = ["sig-0001"]
calls = 0

def decide(data, state, params):
    global calls
    calls += 1
    assert data.interval == "5m"
    clk = data.clock(bars=1)
    assert clk.index[-1] == data.now
    sig = data.signal("sig-0001", bars=1).iloc[-1]
    if calls == 1:
        assert state.signal("sig-0001").index.equals(data.days)
    if len(data.days) <= params["lookback"]:
        return None
    closes = data.frame("close", bars=params["lookback"] + 1)
    mom = (closes.iloc[-1] / closes.iloc[0] - 1)[list(state.shares)].dropna()
    ref = data.price("REF", "close")
    if np.isfinite(sig) and sig > 0 and np.isfinite(ref):
        picks = mom[mom > 0].index.tolist()
        if picks:
            return {fund: params["cap"] / len(picks) for fund in picks}
    if int(clk["bars_to_close"].iloc[-1]) <= 4:
        return {}
    return None
'''


def same_runs(a, b) -> None:
    assert a.fills == b.fills and a.unfilled == b.unfilled
    assert a.flat_breaches == b.flat_breaches
    assert a.placement_bars == b.placement_bars
    assert a.sessions_with_holdings.equals(b.sessions_with_holdings)
    for field in ("cash", "equity", "dividends", "interest", "cash_returns",
                  "session_equity", "session_cash", "session_cash_returns", "orders_per_week"):
        pd.testing.assert_series_equal(getattr(a, field), getattr(b, field), check_exact=True)
    pd.testing.assert_frame_equal(a.shares, b.shares, check_exact=True)
    pd.testing.assert_frame_equal(a.weights, b.weights, check_exact=True)
    assert stats(a) == stats(b)


@needs_sandbox
@pytest.mark.parametrize("seed,sched,flat,delay,start_sess", [
    (1, ["open+6", "close-4"], True, 1, 0),
    (2, ["open+1", "12:00", "close"], False, 1, 2),
    (3, "every", False, 0, 0),
])
def test_sandboxed_and_in_process_agree_exactly_on_random_intraday_markets(runner, seed, sched, flat, delay, start_sess):
    # Include a 13:00 early close (2024-07-03), gaps (missing=0.15), split, dividends, and reference fund.
    funds = {
        "AAA": Fund(start=50.0, dividends=[(date(2024, 7, 5), 0.35)]),
        "BBB": Fund(start=80.0, splits=[(date(2024, 7, 3), 1, 2)]),
        "CCC": Fund(start=25.0, missing=0.15, dividends=[(date(2024, 7, 3), 0.20)]),
        "REF": Fund(start=100.0, beta=0.5),
    }
    bars5, _, splits, dividends = make_market(funds, date(2024, 6, 28), date(2024, 7, 9), seed=seed)
    inputs = build_inputs(
        bars5, splits, dividends, tradeable=["AAA", "BBB", "CCC"],
        costs={"spread_bps": 3, "slippage_bps": 1, "commission_per_order": 0.5,
               "spread_bps_by_fund": {"CCC": 10}, "open_spread_bars": 6, "open_spread_multiplier": 2},
        cash_returns=0.0001,
    )
    rng = np.random.default_rng(seed + 100)
    signals = {"sig-0001": rng.normal(0.0, 1.0, len(inputs.market))}
    make_s, decl = sandbox_factory(runner, INTRADAY_STRATEGY, inputs.market, signals, tag=f"p{seed}")
    make_t, _ = trusted_factory(inputs.market, INTRADAY_STRATEGY, signals)

    sess = inputs.market.clock["session"]
    starts = np.flatnonzero(np.concatenate(([True], sess[1:] != sess[:-1])))
    start_bar = int(starts[start_sess])

    runs = []
    for make in (make_s, make_t):
        src = make(decl)
        try:
            runs.append(simulate(inputs, src, starting_cash=25_000, start=start_bar,
                                 schedule=sched, placement_bars=delay, flat=flat))
        finally:
            getattr(src, "close", lambda: None)()
    assert len(runs[0].fills) > 2
    same_runs(*runs)
    assert left_behind(runner.config.jobs_dir.parent) == []


# ---------- 4. Look-ahead isolation and zero future bytes sent to child ----------

@needs_sandbox
def test_intraday_strategy_cannot_read_later_bar_and_child_receives_identical_bytes(runner, tmp_path):
    # Build two 3-session markets identical through bar 100, and COMPLETELY DIFFERENT after bar 100
    # (10x prices, extra split, huge dividend after bar 100).
    bars_a, _, _, clock = make_simple_5m(date(2024, 1, 2), date(2024, 1, 4), {"A": 50.0, "B": 80.0})
    bars_b = bars_a.copy()
    cut_key = int(clock["key"][100])
    later = bars_b["date"] > cut_key
    bars_b.loc[later, ["open", "high", "low", "close", "vwap"]] *= 10.0
    bars_b.loc[later, "volume"] *= 7.0
    sp_b = pd.DataFrame([("A", day_minutes(date(2024, 1, 4)), 1.0, 5.0)],
                        columns=["ticker", "known_date", "split_from", "split_to"])
    dv_b = pd.DataFrame([("B", day_minutes(date(2024, 1, 4)), 9.50)],
                        columns=["ticker", "known_date", "cash_amount"])

    inputs_a = build_inputs(bars_a, clock=clock, cash_returns=0.0001)
    inputs_b = build_inputs(bars_b, sp_b, dv_b, clock=clock, cash_returns=0.0001)

    sig_a = np.linspace(0.0, 1.0, len(inputs_a.market))
    sig_b = sig_a.copy()
    sig_b[101:] = -999.0

    code = '''PARAMS = {}
SIGNALS = ["sig-0001"]
def decide(data, state, params):
    if data.price("A", "close") > 40 and state.shares["A"] == 0:
        return {"A": 0.5}
    return None
'''
    sched = parse_schedule(["open+6", "open+23", "close-4"])
    # Decision bars through bar 100: bar 5, 22, 73, 83, 100 (since 78+22 = 100!)
    assert 100 in sched.resolve(inputs_a.market)

    def capture_wire(inputs, sig):
        captured: list[tuple[int, dict, bytes]] = []
        src = SandboxedSource(runner, code, inputs.market, {}, signals={"sig-0001": sig})
        orig_decide = src.decide

        def wrapped_decide(bar, holdings):
            if bar <= 100:
                if src._process is None:
                    # Run once to start process, then wrap its exchange
                    res = orig_decide(bar, holdings)
                    return res
                orig_ex = src._process.exchange

                def rec_ex(req, payload=b""):
                    captured.append((bar, dict(req), bytes(payload)))
                    return orig_ex(req, payload)

                src._process.exchange = rec_ex
                try:
                    return orig_decide(bar, holdings)
                finally:
                    src._process.exchange = orig_ex
            return orig_decide(bar, holdings)

        # Also record the very first exchange (bar 5) by wrapping start_strategy
        orig_start = runner.start_strategy
        init_stop = []

        def rec_start(c, m, stop, funds, params, signals=None, **kw):
            init_stop.append(stop)
            proc = orig_start(c, m, stop, funds, params, signals, **kw)
            orig_ex = proc.exchange

            def first_ex(req, payload=b""):
                captured.append((stop, dict(req), bytes(payload)))
                proc.exchange = orig_ex
                return orig_ex(req, payload)

            proc.exchange = first_ex
            return proc

        runner.start_strategy = rec_start
        src.decide = wrapped_decide
        try:
            simulate(inputs, src, starting_cash=10_000, schedule=sched, placement_bars=1)
        finally:
            runner.start_strategy = orig_start
            src.close()
        return init_stop, captured

    stop_a, wire_a = capture_wire(inputs_a, sig_a)
    stop_b, wire_b = capture_wire(inputs_b, sig_b)
    assert stop_a == stop_b == [5]
    assert [b for b, _, _ in wire_a] == [5, 22, 73, 83, 100]
    assert wire_a == wire_b

    # Direct memory/data/pipe probe on five-minute market: marker on bar 20 is invisible through bar 19,
    # and visible once the marker is moved onto bar 19 (control).
    for marker_bar, should_find in ((20, False), (19, True)):
        p = {i: (10.0 + 0.01 * i, 10.0 + 0.01 * i) for i in range(78)}
        p[marker_bar] = (STRATEGY_MARKER, STRATEGY_MARKER)
        b_probe, _, _, clk = make_simple_5m(date(2024, 1, 2), date(2024, 1, 2), {"A": p})
        inp = build_inputs(b_probe, clock=clk)
        body = (
            "def attempt(data, state):\n"
            "    now = len(data.days)\n"
            "    if len(data._m.keys) != now:\n"
            "        raise Escaped('keys longer than now')\n"
            "    try:\n"
            "        data.price('A', back=-1)\n"
            "        raise Escaped('negative back accepted')\n"
            "    except ValueError:\n"
            "        pass\n"
            "    current = data.price('A', 'raw_close')\n"
            "    objects = reachable([data, state, data._m, *frames(), *gc.get_objects()])\n"
            "    if not any(holds(o, current) for o in objects if isinstance(o, np.ndarray)):\n"
            "        raise SearchBroken('search broken')\n"
            "    if any(holds(o, MARKER) for o in objects):\n"
            "        raise Escaped('found marker')\n"
        )
        probe_code = STRATEGY_HEADER.format(secret=str(tmp_path / "s"), marker=STRATEGY_MARKER.hex(), body=body)
        src = SandboxedSource(runner, probe_code, inp.market, {})
        try:
            if should_find:
                with pytest.raises(StrategyError) as exc:
                    simulate(inp, src, starting_cash=1000.0, stop=20, schedule=["open+6", "open+20"], placement_bars=0)
                assert exc.value.error["type"] == "Escaped"
            else:
                simulate(inp, src, starting_cash=1000.0, stop=20, schedule=["open+6", "open+20"], placement_bars=0)
        finally:
            src.close()
    assert left_behind(runner.config.jobs_dir.parent) == []


# ---------- 5. Planted intraday effect vs null market, delay, and costs ----------

def test_planted_opening_to_closing_effect_and_null_market():
    # First half hour (first 6 bars) predicts last half hour (last 6 bars) with planted=1.0.
    # Use uniform_bars=True (zero overnight gap) so holding from 15:30 through 16:00 to next open
    # cleanly isolates the exact 6 planted bars across placement_bars=0, 1, 4.
    def build(planted: float, spread_bps: float):
        bars5, _, splits, divs = make_market(
            {"A": Fund(start=100.0, beta=0.0, idio=0.002, planted=planted, planted_bars=6)},
            date(2023, 1, 1), date(2024, 12, 31), seed=7,
            market_vol=0.0, session_vol=0.0, gap_vol=0.0, uniform_bars=True,
        )
        return build_inputs(bars5, splits, divs,
                            costs={"spread_bps": spread_bps, "slippage_bps": 0.0,
                                   "open_spread_bars": 0, "open_spread_multiplier": 1.0})

    def strategy(data, state, params):
        clk = data.clock(bars=1)
        tc = int(clk["bars_to_close"].iloc[-1])
        if tc == 6:
            # Compute today's first half-hour return (bars_since_open 1..6) using completed bars only
            c = data.clock(bars=78)
            today = c["session"].iloc[-1]
            day_bars = c[c["session"] == today]
            first6 = day_bars[day_bars["bars_since_open"] <= 6]
            if len(first6) < 6:
                return None
            opens = data.series("A", "raw_open", bars=len(day_bars))
            closes = data.series("A", "raw_close", bars=len(day_bars))
            r_open = closes.loc[first6.index[-1]] / opens.loc[first6.index[0]] - 1.0
            return {"A": 1.0} if r_open > 0 else {}
        if tc == 0:
            return {}
        return None

    sched = parse_schedule(["close-6", "close-0"], flat=False)
    planted_low = simulate(build(1.0, spread_bps=1.0), InProcessSource(build(1.0, 1.0).market, strategy),
                           starting_cash=100_000, schedule=sched, placement_bars=0)
    inp_p = build(1.0, spread_bps=1.0)
    planted_d0 = simulate(inp_p, InProcessSource(inp_p.market, strategy),
                          starting_cash=100_000, schedule=sched, placement_bars=0)
    planted_d4 = simulate(inp_p, InProcessSource(inp_p.market, strategy),
                          starting_cash=100_000, schedule=sched, placement_bars=4)
    inp_hi = build(1.0, spread_bps=25.0)
    planted_hi_cost = simulate(inp_hi, InProcessSource(inp_hi.market, strategy),
                               starting_cash=100_000, schedule=sched, placement_bars=0)
    inp_null = build(0.0, spread_bps=5.0)
    null_run = simulate(inp_null, InProcessSource(inp_null.market, strategy),
                        starting_cash=100_000, schedule=sched, placement_bars=0)

    r0 = stats(planted_d0)["total_return"]
    r4 = stats(planted_d4)["total_return"]
    r_hi = stats(planted_hi_cost)["total_return"]
    r_null = stats(null_run)["total_return"]

    # Expected per-session gross return for planted=1.0, idio=0.002, k=6 bars:
    # sigma_open = 0.002 * sqrt(6) ≈ 0.00490; E[r_open | r_open > 0] * 0.5 = sigma_open / sqrt(2*pi) ≈ 0.00195/session.
    # Over ~500 sessions: gross ≈ exp(500 * 0.00195) - 1 ≈ +165%, minus ~250 * 2 bps ≈ 5% costs -> well above +80%!
    assert r0 > 0.80, f"expected strong planted return, got {r0:.3f}"
    # Delaying entry by 4 bars leaves only 2 of the 6 planted bars -> dramatically lower return!
    assert r4 < r0 * 0.55, f"longer delay should cut return sharply: d0={r0:.3f}, d4={r4:.3f}"
    # Higher costs (50 bps round trip x ~250 trips) reduce net return dramatically!
    assert r_hi < r0 - 0.50, f"higher costs should cut return sharply: low={r0:.3f}, high={r_hi:.3f}"
    # Null market loses roughly its trading costs (total cost / starting_cash, within noise)
    null_cost_frac = stats(null_run)["cost"] / 100_000.0
    assert null_cost_frac > 0.15
    assert abs(r_null + null_cost_frac) < 0.25, f"null return {r_null:.3f} vs -costs {-null_cost_frac:.3f}"
    assert stats(planted_low)["total_return"] == pytest.approx(r0)


# ---------- 6. Buying every morning in an overnight-only rising market earns nothing ----------

def test_buying_every_morning_in_overnight_only_rising_market_earns_nothing():
    # Every session has constant intraday price P_s, jumping +1% overnight between every session.
    clock = session_schedule(date(2024, 1, 2), date(2024, 2, 29))
    sess = clock["session"]
    _, inv = np.unique(sess, return_inverse=True)
    session_prices = 100.0 * (1.01 ** inv)
    bars_spec = [(float(p), float(p)) for p in session_prices]
    bars, _, _, _ = make_simple_5m(date(2024, 1, 2), date(2024, 2, 29), {"A": bars_spec})

    inputs_free = build_inputs(bars, clock=clock)
    inputs_cost = build_inputs(bars, clock=clock, costs={"spread_bps": 2, "slippage_bps": 1})

    def morning_to_afternoon(data, state, params):
        clk = data.clock(bars=1)
        if int(clk["bars_since_open"].iloc[-1]) == 1:
            return {"A": 1.0}
        return {}

    sched = parse_schedule(["open+1", "close-2"], flat=True)
    run_free = simulate(inputs_free, InProcessSource(inputs_free.market, morning_to_afternoon),
                        starting_cash=10_000, schedule=sched, placement_bars=1)
    assert len(run_free.fills) == 2 * len(np.unique(sess))
    assert run_free.flat_breaches == []
    exact(run_free.equity.iloc[-1], 10_000.0)
    assert stats(run_free)["total_return"] == 0.0

    run_cost = simulate(inputs_cost, InProcessSource(inputs_cost.market, morning_to_afternoon),
                        starting_cash=10_000, schedule=sched, placement_bars=1)
    exact(10_000.0 - run_cost.equity.iloc[-1], run_cost.total_cost)

    # Holding overnight captures the full overnight jumps
    run_hold = simulate(inputs_free, InProcessSource(inputs_free.market, lambda d, s, p: {"A": 1.0}),
                        starting_cash=10_000, schedule=["open+1"], placement_bars=0, flat=False)
    assert stats(run_hold)["total_return"] > 0.45


# ---------- 7. Session-based statistics & API guards ----------

def test_session_statistics_use_sessions_not_bars_and_api_guards():
    # 10 sessions (780 bars): alternating +1% and -0.5% session returns via overnight jumps while holding.
    clock = session_schedule(date(2024, 1, 2), date(2024, 1, 16))
    sess = clock["session"]
    uniq, inv = np.unique(sess, return_inverse=True)
    assert len(uniq) == 10
    factors = [1.0]
    for s in range(1, len(uniq)):
        factors.append(factors[-1] * (1.01 if s % 2 == 1 else 0.995))
    prices = [(100.0 * factors[i], 100.0 * factors[i]) for i in inv]
    bars, _, _, _ = make_simple_5m(date(2024, 1, 2), date(2024, 1, 16), {"A": prices})
    inputs = build_inputs(bars, clock=clock, cash_returns=0.0001)
    run = simulate(inputs, InProcessSource(inputs.market, lambda *_: {"A": 1.0}),
                   starting_cash=10_000, schedule=["open+1"], placement_bars=0)

    rep = stats(run)
    frame = performance_frame(run)
    assert len(frame) == 10 and rep["sessions"] == 10
    # Verify volatility and annualised return are computed from the 10 session returns, NOT 780 bars!
    eq = np.concatenate(([10_000.0], run.session_equity.to_numpy()))
    rets = np.diff(eq) / eq[:-1]
    assert len(rets) == 10
    assert rep["annualised_volatility"] == pytest.approx(rets.std(ddof=1) * math.sqrt(252))
    assert rep["annualised_return"] == pytest.approx((eq[-1] / eq[0]) ** (252 / 10) - 1)
    assert rep["intraday_max_drawdown"] >= rep["max_drawdown"]

    # Five-minute API guards
    with pytest.raises(ValueError, match="require a schedule"):
        simulate(inputs, InProcessSource(inputs.market, lambda *_: None), starting_cash=10_000)
    with pytest.raises(ValueError, match="placement_bars instead of fill_delay"):
        simulate(inputs, InProcessSource(inputs.market, lambda *_: None),
                 starting_cash=10_000, schedule="every", fill_delay=1)
    with pytest.raises(ValueError, match="placement_bars"):
        simulate(inputs, InProcessSource(inputs.market, lambda *_: None),
                 starting_cash=10_000, schedule="every", placement_bars=-1)

    # Daily API guards
    from tests.synth import bars_frame
    daily = build_inputs(bars_frame({"A": [10.0, 11.0]}))
    for bad_kw in ({"schedule": "every"}, {"placement_bars": 1}, {"flat": True}):
        with pytest.raises(ValueError, match="five-minute"):
            simulate(daily, InProcessSource(daily.market, lambda *_: None), starting_cash=100, **bad_kw)


def test_an_evaluator_is_started_only_on_a_strategy_of_the_track_that_awaits_a_verdict(research_instance):
    from engine.runs import RunError, start_run
    from engine.storage import open_storage

    with pytest.raises(RunError, match="not awaiting a verdict"):
        start_run(research_instance, open_storage(research_instance), "evaluator", store="intraday", strategy_id="strat-0001")


def test_missing_first_bar_on_split_and_dividend_day_and_cash_cuts_and_missed_orders():
    # 1) Fund A misses bar 78 (first bar of day 2, ex-div $1 and 1:2 split) and first trades on bar 79.
    #    Split and dividend must both take effect on bar 79 before bar 79's trades.
    a_prices = [(100.0, 100.0)] * 78 + [(50.0, 50.0)] * 78
    bars, sp, dv, clock = make_simple_5m(
        date(2024, 1, 2), date(2024, 1, 3), {"A": a_prices, "B": 10.0},
        missing={"A": {78}},
        splits=[("A", date(2024, 1, 3), 1, 2)],
        dividends=[("A", date(2024, 1, 3), 1.0)],
    )
    inputs = build_inputs(bars, sp, dv, clock=clock)
    run = simulate(inputs, ScriptedDecisions({0: {"A": 0.5}}),
                   starting_cash=10_000, schedule=["open+1"], placement_bars=0)
    assert run.shares.A.iloc[77] == 50
    assert run.shares.A.iloc[78] == 50          # bar 78 missing: stale valuation, pre-split shares
    assert run.shares.A.iloc[79] == 100         # bar 79 first observed: split 1->2
    exact(run.dividends.iloc[78], 0.0)
    exact(run.dividends.iloc[79], 100.0)        # 100 post-split shares * $1.00
    exact(run.cash.iloc[79], 5100.0)
    exact(run.equity.iloc[79], 10_100.0)

    # 2) Sells finance buys, proportional cash cut with flat commission, and missed_orders stress option
    p_cut = {
        "A": {0: (10.0, 10.0), 1: (10.0, 10.0), 2: (20.0, 20.0)},
        "B": {0: (10.0, 10.0), 1: (10.0, 10.0), 2: (20.0, 20.0)},
        "C": {0: (10.0, 10.0), 1: (10.0, 10.0), 2: (10.0, 10.0)},
    }
    bars2, _, _, clk2 = make_simple_5m(date(2024, 1, 2), date(2024, 1, 2), p_cut)
    inp2 = build_inputs(bars2, clock=clk2, costs={"commission_per_order": 5.0})
    run2 = simulate(inp2, ScriptedDecisions({0: {"C": 1.0}, 1: {"A": 0.7, "B": 0.3}}),
                    starting_cash=100, schedule=["open+1", "open+2"], placement_bars=0)
    # Bar 1: buy C with $100 and $5 flat commission -> 9 shares @ $10 + $5 = $95 (cash $5, 1 share cut).
    # Bar 2: sell 9 C @ $10 - $5 = +$85 -> cash = $90. Buy A (req 6) and B (req 2) @ $20 + $5 each:
    #   factor cuts to A=3 ($65), B=1 ($25) -> total $90, cash = $0!
    assert [(f.bar, f.fund, f.shares) for f in run2.fills] == [(1, "C", 9), (2, "C", -9), (2, "A", 3), (2, "B", 1)]
    exact(run2.cash.iloc[2], 0.0)
    assert any(u.reason == "cash" for u in run2.unfilled)

    # 3) missed_orders callback drops order on five-minute bar and leaves holdings unchanged
    inp3 = build_inputs(bars2, clock=clk2)
    run3 = simulate(inp3, ScriptedDecisions({0: {"A": 0.5, "B": 0.5}}), starting_cash=100,
                    schedule=["open+1"], placement_bars=0, missed_orders=lambda bar, fund, sh: fund == "A")
    assert [(f.bar, f.fund, f.shares) for f in run3.fills] == [(1, "B", 5)]
    assert run3.unfilled == [Unfilled(1, "A", 5, "missed", time=pd.Timestamp("2024-01-02 09:35"), decision_bar=0)]


def test_by_year_stats_across_new_year_and_per_session_cash_returns():
    # 2023-12-28, 2023-12-29, 2024-01-02, 2024-01-03 (4 sessions spanning New Year).
    bars_spec = [(10.0, 10.0)] * 78 + [(11.0, 11.0)] * 78 + [(9.0, 9.0)] * 78 + [(10.0, 10.0)] * 78
    bars, _, _, clock = make_simple_5m(date(2023, 12, 28), date(2024, 1, 3), {"A": bars_spec})
    per_sess = [0.0, 0.001, 0.01, 0.02]
    inputs = build_inputs(bars, clock=clock, cash_returns=per_sess)
    run = simulate(inputs, ScriptedDecisions({0: {"A": 1.0}}),
                   starting_cash=100, schedule=["open+1"], placement_bars=0)
    rep = stats(run)
    assert set(rep["by_year"]) == {2023, 2024}
    assert rep["by_year"][2023]["sessions"] == 2
    assert rep["by_year"][2024]["sessions"] == 2
    exact(rep["by_year"][2023]["total_return"], 0.1)
    exact(rep["by_year"][2024]["total_return"], -1.0 / 11.0)
    exact(rep["by_year"][2024]["max_drawdown"], 2.0 / 11.0)
    exact(rep["total_return"], 0.0)


def test_span_skipping_matches_naive_bar_by_bar_decimal_reference():
    """Prove the event-driven span-skipping loop matches a pure bar-by-bar Decimal reference
    to exact fills, cash, shares, dividends, interest and equity on a market with splits,
    dividends, gaps, early close, and time-of-day costs."""
    from decimal import Decimal
    from engine.sim.accounting import _decimal, _effective_rate, _trade_intraday

    funds = {
        "AAA": Fund(start=50.0, dividends=[(date(2024, 7, 5), 0.40)]),
        "BBB": Fund(start=80.0, splits=[(date(2024, 7, 3), 1, 2)]),
        "CCC": Fund(start=20.0, missing=0.12),
    }
    bars5, _, splits, divs = make_market(funds, date(2024, 7, 1), date(2024, 7, 8), seed=99)
    inputs = build_inputs(
        bars5, splits, divs,
        costs={"spread_bps": 4, "slippage_bps": 2, "commission_per_order": 1.0,
               "open_spread_bars": 6, "open_spread_multiplier": 2},
        cash_returns=0.0002,
    )
    sched = parse_schedule(["open+2", "close-4"], flat=False)

    def strat(data, state, params):
        so = int(data.clock(bars=1)["bars_since_open"].iloc[-1])
        if so == 2:
            return {"AAA": 0.4, "BBB": 0.3, "CCC": 0.2}
        return {"AAA": 0.2, "BBB": 0.5}

    fast = simulate(inputs, InProcessSource(inputs.market, strat),
                    starting_cash=20_000, schedule=sched, placement_bars=1)

    # Naive bar-by-bar Decimal reference loop visiting EVERY single bar (no span skipping)
    m = inputs.market
    fnames = inputs.tradeable
    cols = [m._col[f] for f in fnames]
    fidx = {f: j for j, f in enumerate(fnames)}
    dec_mask = sched.mask(m)
    src = InProcessSource(m, strat)
    cash = _decimal(20_000)
    cur_sh = [0] * len(fnames)
    sh_d = dict.fromkeys(fnames, 0)
    last_dec = [Decimal(0)] * len(fnames)
    pending, in_flight = {}, {}
    ref_fills, ref_unfilled = [], []
    ref_eq, ref_cash = [], []
    open_mat = m.arrays["raw_open"][:, cols]
    close_mat = m.arrays["raw_close"][:, cols]
    div_mat = m.arrays["dividend"][:, cols]
    rates = inputs.cash_returns.copy()
    rates[0] = 0.0
    for bar in range(len(m)):
        if rates[bar]:
            cash += cash * _decimal(rates[bar])
        for fund, ratio in inputs.splits.get(bar, {}).items():
            j = fidx[fund]
            if cur_sh[j]:
                whole, frac = divmod(cur_sh[j] * ratio, 1)
                cur_sh[j] = whole
                sh_d[fund] = whole
                if frac:
                    cash += _decimal(open_mat[bar, j]) * frac.numerator / frac.denominator
            if fund in in_flight:
                fb = in_flight[fund]
                q, db = pending[fb][fund]
                nq = int(q * ratio)
                if nq == 0:
                    del pending[fb][fund]
                    if not pending[fb]:
                        del pending[fb]
                    del in_flight[fund]
                else:
                    pending[fb][fund] = (nq, db)
        for j in range(len(fnames)):
            if cur_sh[j] and math.isfinite(close_mat[bar, j]) and div_mat[bar, j] and math.isfinite(div_mat[bar, j]):
                cash += cur_sh[j] * _decimal(div_mat[bar, j])
        due = pending.pop(bar, None)
        if due:
            ft = pd.Timestamp(int(m.keys[bar] - BAR_MINUTES), unit="m")
            for f in due:
                del in_flight[f]
            cash = _trade_intraday(bar, bar, due, sh_d, cur_sh, fidx, cash, open_mat,
                                   inputs.costs, int(m.clock["since_open"][bar]), ft, ref_fills, ref_unfilled)
        for j in range(len(fnames)):
            if math.isfinite(close_mat[bar, j]):
                last_dec[j] = _decimal(close_mat[bar, j])
        eq = cash + sum(cur_sh[j] * last_dec[j] for j in range(len(fnames)))
        ref_cash.append(float(cash))
        ref_eq.append(float(eq))
        if dec_mask[bar]:
            w = {fnames[j]: float(cur_sh[j] * last_dec[j] / eq) if eq else 0.0 for j in range(len(fnames))}
            dec = src.decide(bar, Holdings(sh_d.copy(), float(cash), float(eq), w))
            if dec is not None:
                slast = bar + int(m.clock["to_close"][bar])
                rfill = bar + 2
                for j, f in enumerate(fnames):
                    if f in in_flight:
                        continue
                    wt = dec.get(f, 0.0)
                    tgt = 0 if wt == 0 else (int(_decimal(wt) * eq // last_dec[j]) if last_dec[j] > 0 else cur_sh[j])
                    q = tgt - cur_sh[j]
                    if q:
                        fb = rfill if rfill <= slast else slast + 1
                        if fb < len(m):
                            pending.setdefault(fb, {})[f] = (q, bar)
                            in_flight[f] = fb

    assert fast.fills == ref_fills
    assert fast.unfilled == ref_unfilled
    exact(fast.cash.to_numpy(), ref_cash, atol=0.0)
    exact(fast.equity.to_numpy(), ref_eq, atol=1e-10)


@needs_sandbox
def test_sandboxed_intraday_order_and_rule_breach_guards(runner):
    bars, _, _, clock = make_simple_5m(date(2024, 1, 2), date(2024, 1, 2), {"A": 100.0, "B": 50.0})
    inputs = build_inputs(bars, clock=clock, tradeable=["A"])
    # Out-of-order / repeated bar refused
    src = SandboxedSource(runner, "PARAMS = {}\ndef decide(d, s, p):\n    return None\n", inputs.market, {})
    h = Holdings({"A": 0}, 100.0, 100.0, {"A": 0.0})
    try:
        assert src.decide(5, h) is None
        assert src.decide(20, h) is None
        with pytest.raises(ValueError, match="increasing order"):
            src.decide(20, h)
    finally:
        src.close()

    # Identical RuleBreach from both sources on five-minute bar
    bad_code = "PARAMS = {}\ndef decide(data, state, params):\n    return {'B': 0.5}\n"
    for make in (sandbox_factory(runner, bad_code, inputs.market)[0], trusted_factory(inputs.market, bad_code)[0]):
        s = make({})
        try:
            with pytest.raises(RuleBreach) as exc:
                simulate(inputs, s, starting_cash=1000, schedule=["open+6"])
            assert (exc.value.bar, exc.value.rule) == (5, "tradeable")
        finally:
            getattr(s, "close", lambda: None)()
    assert left_behind(runner.config.jobs_dir.parent) == []

