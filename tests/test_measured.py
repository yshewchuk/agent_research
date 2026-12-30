"""A strategy is measured from when its pieces exist (engine/sim/measured.py).

The first measured bar is the first by which every signal the strategy reads, or the signal's
stand-in, has had a value and every fund it may hold has had a price. These tests work the rule out
by hand on small made-up markets, and run trusted strategy text in this process, so they need no
sandbox. The same rule through the developer's tools and the evaluation is in
tests/test_measured_tools.py.
"""
import math

import numpy as np
import pytest

from engine.gates import Subject, cut_inputs, development_edge, evaluate, in_process_factory, resolve_settings
from engine.gates.core import _holdout, _measured_from, _Run
from engine.sim.accounting import build_inputs, simulate
from engine.sim.benchmarks import benchmark_report, compare_with_benchmarks
from engine.sim.constraints import check_constraints
from engine.sim.decisions import InProcessSource, trusted_factory
from engine.sim.declared import DeclarationError, read_declarations, read_stand_ins
from engine.sim.measured import (described, first_value, fund_starts, funds_from, may_hold, measured_start,
                                 signal_starts, signals_from, without_value)
from engine.sim.stats import stats
from engine.sim.walkforward import nearby_parameters, walk_forward
from tests.synth import bars_frame, random_walk

NAN = float("nan")
CONSTRAINTS = {"long_only": True, "allow_shorting": False, "allow_margin": False, "max_orders_per_week": 20}
FAST = {"stress": {"missed_order_seeds": 2, "resampling_samples": 20}, "evidence": {"samples": 20}}


# ---------- the signals' part, with and without a stand-in ----------

def test_a_signal_counts_from_its_first_value_and_a_stand_in_covers_the_bars_before_it():
    late = np.array([NAN, NAN, NAN, 1.0, 2.0, NAN, 3.0])          # a later gap does not move the start
    early = np.array([NAN, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0])
    never = np.full(7, NAN)
    assert first_value(late) == 3 and first_value(early) == 1 and first_value(never) is None
    assert signals_from({}) == 0                                    # a strategy that reads no signal
    assert signals_from({"late": late}) == 3
    assert signals_from({"late": late, "early": early}) == 3        # every signal must have had a value
    # with the early signal as its stand-in, the late one counts from the stand-in's first value
    assert signal_starts({"late": late, "early": early}, {"late": "early"}) == {"late": 1, "early": 1}
    assert signals_from({"late": late, "early": early}, {"late": "early"}) == 1
    # a signal with no value at all has no bar, and neither does one whose stand-in has none
    assert signals_from({"never": never}) is None and without_value({"never": never, "early": early}) == ["never"]
    assert signals_from({"never": never, "early": early}, {"never": "early"}) == 1
    assert signals_from({"late": late, "never": never}, {"late": "never"}) is None
    assert without_value({"late": late, "never": never}, {"late": "never"}) == ["never"]


@pytest.mark.parametrize("text, expected", [
    ('SIGNALS = ["sig-0002", "sig-0001"]\nSTAND_INS = {"sig-0002": "sig-0001"}\n', {"sig-0002": "sig-0001"}),
    ('SIGNALS = ["sig-0001"]\nSTAND_INS = {}\n', {}),
    ('SIGNALS = ["sig-0001"]\n', {}),
    ("", {}),
])
def test_stand_ins_are_read_from_the_text_without_running_it(text, expected):
    code = "PARAMS = {}\n" + text + "raise SystemExit\n\ndef decide(data, state, params):\n    return None\n"
    assert read_stand_ins(code) == expected
    assert read_declarations(code)[0] == {}


@pytest.mark.parametrize("declaration, message", [
    ('STAND_INS = [("sig-0002", "sig-0001")]', "STAND_INS must be a dict"),
    ('STAND_INS = {"sig-0002": other}', "STAND_INS must be a dict"),
    ('STAND_INS = {"late": "sig-0001"}', "STAND_INS must be a dict"),
    ('STAND_INS = {**other}', "STAND_INS must be a dict"),
    ('STAND_INS = {"sig-0002": "sig-0009"}', "STAND_INS names sig-0009, which SIGNALS does not list"),
    ('STAND_INS = {"sig-0009": "sig-0001"}', "STAND_INS names sig-0009, which SIGNALS does not list"),
    ('STAND_INS = {"sig-0002": "sig-0002"}', "its own stand-in"),
    ('STAND_INS = {"sig-0002": "sig-0001", "sig-0002": "sig-0003"}', "names 'sig-0002' twice"),
    ('STAND_INS = {"sig-0002": "sig-0001", "sig-0001": "sig-0003"}', "a stand-in of its own"),
    ('STAND_INS = {"sig-0002": "sig-0001"}\nSTAND_INS = {}', "assigned more than once"),
])
def test_a_stand_in_that_is_not_listed_or_not_written_out_is_refused_by_every_reader(declaration, message):
    code = ('PARAMS = {}\nSIGNALS = ["sig-0001", "sig-0002", "sig-0003"]\n' + declaration
            + "\n\ndef decide(data, state, params):\n    return None\n")
    for read in (read_stand_ins, read_declarations):
        with pytest.raises(DeclarationError, match=message):
            read(code)
    # the trusted loader reads the same declarations, so a malformed one never runs either
    inputs = build_inputs(bars_frame({"A": [10.0] * 4}))
    with pytest.raises(DeclarationError, match=message):
        trusted_factory(inputs.market, code)


# ---------- the hand calculation: a fall before the signal starts ----------

# One fund, A, no costs and no interest. It falls from 100 to 50 over bars 0 to 5 and is nearly
# flat afterwards. Each bar opens at the close before.
CLOSES = [100, 90, 80, 70, 60, 50, 50, 51, 51, 50, 50, 50]
# The signal has no value while the fund falls. From bar 5 it says: in, in, out, out, ...
SIGNAL = np.array([NAN] * 5 + [1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0])
FALL = '''
PARAMS = {"weight": 0.5}
SIGNALS = ["sig-0001"]

def decide(data, state, params):
    value = state.signal("sig-0001").iloc[-1]
    if not math.isfinite(value):
        return None                                   # no signal yet: the account stays in cash
    if value > 0:
        return None if state.shares["A"] else {"A": params["weight"]}
    return {}
'''
CASH = 100_000
# The strategy, whichever bar it starts on: nothing until the signal's first value at bar 5. Then
# 0.5 * 100000 / 50 = 1000 shares bought at bar 6's open of 50, worth 51000 at bar 7's close,
# sold at bar 8's open of 51. Its equity is 100000 up to bar 6 and 101000 from bar 7: one
# return of 1% at bar 7 and none anywhere else. Its closing weights are 1/2 at bar 6 and
# 51/101 at bar 7.
#
# Measured from bar 5 (7 bars): the average weight is (1/2 + 51/101) / 7 = 29/202. The fixed mix
# at that weight buys int(29/202 * 100000 / 50) = 287 shares at bar 6's open, and holds them:
# 100000, 100000, 100287, 100287, 100000, 100000, 100000.
EDGE_FROM_5 = [0.0, 0.01 - 287 / 100_000, 0.0, 287 / 100_287, 0.0, 0.0]
# Measured from bar 0 (12 bars), as before the rule: the average weight is (1/2 + 51/101) / 12 =
# 203/2424. The fixed mix buys int(203/2424 * 100000 / 100) = 83 shares at bar 1's open of 100,
# and loses 830 on each of the five falling bars, while the strategy sits in cash because its
# signal does not exist yet: 100000, 99170, 98340, 97510, 96680, 95850, 95850, 95933, 95933,
# 95850, 95850, 95850.
EDGE_FROM_0 = [830 / 100_000, 830 / 99_170, 830 / 98_340, 830 / 97_510, 830 / 96_680, 0.0,
               0.01 - 83 / 95_850, 0.0, 83 / 95_933, 0.0, 0.0]


def fall_market():
    return build_inputs(bars_frame({"A": np.array(CLOSES, dtype=float)}))


def fall_run(inputs, start):
    return simulate(inputs, InProcessSource(inputs.market, FALL, {"sig-0001": SIGNAL}), starting_cash=CASH, start=start)


def test_the_edge_is_the_one_earned_from_the_first_measured_bar_worked_by_hand():
    inputs, settings = fall_market(), resolve_settings(None)
    assert signals_from({"sig-0001": SIGNAL}) == 5
    before = development_edge(fall_run(inputs, 0), inputs, starting_cash=CASH, settings=settings)
    after = development_edge(fall_run(inputs, 5), inputs, starting_cash=CASH, settings=settings)
    assert before.weights == {"A": pytest.approx(203 / 2424)} and after.weights == {"A": pytest.approx(29 / 202)}
    assert before.edge.returns == pytest.approx(EDGE_FROM_0, abs=1e-15)
    assert after.edge.returns == pytest.approx(EDGE_FROM_5, abs=1e-15)
    # before the rule the fall alone, which the strategy had no means to avoid, was four fifths
    # of its edge; from the first measured bar the edge is what the two trades earned
    fall = sum(EDGE_FROM_0[:5])
    assert fall / sum(EDGE_FROM_0) == pytest.approx(0.8085, abs=1e-4)
    assert before.edge.annual_mean == pytest.approx(252 * sum(EDGE_FROM_0) / 11)
    assert after.edge.annual_mean == pytest.approx(252 * sum(EDGE_FROM_5) / 6)
    assert before.edge.annual_mean > 2.8 * after.edge.annual_mean
    assert sum(EDGE_FROM_0) - fall == pytest.approx(sum(EDGE_FROM_5), abs=2e-5)     # the same two trades


def _gates(signals_from_bar):
    inputs = fall_market()
    subject = Subject(in_process_factory(FALL, {"sig-0001": SIGNAL}), {"weight": 0.5}, signals_from=signals_from_bar)
    found = evaluate(subject, inputs, release_holdout=None, settings=FAST, constraints=CONSTRAINTS,
                     starting_cash=CASH, holdout_bars=2)
    return found, {g["name"]: g for g in found.gates}


def test_the_gates_measure_the_strategy_and_every_benchmark_from_the_first_measured_bar():
    found, gates = _gates(signals_from({"sig-0001": SIGNAL}))
    assert found.measured_from == 5
    audit = gates["audit"]["numbers"]
    assert audit["bars"] == 7 and audit["edge"]["returns"] == 6
    assert audit["edge"]["annual_edge"] == pytest.approx(252 * sum(EDGE_FROM_5) / 6)
    assert audit["average_weights"] == {"A": pytest.approx(29 / 202)}
    assert audit["total_return"] == pytest.approx(0.01) and audit["orders"] == 2
    checks = {c["name"]: c for c in gates["stress"]["checks"]}
    assert checks["costs"]["numbers"]["runs"][0]["annual_edge"] == pytest.approx(audit["edge"]["annual_edge"])
    report = checks["benchmarks"]["numbers"]["report"]
    # buy and hold from bar 5 buys 2000 shares at 50 and ends at 50; from bar 0 it would have lost half
    assert report["buy_and_hold"]["total_return"] == pytest.approx(0.0)
    assert report["fixed_mix"]["total_return"] == pytest.approx(0.0) and report["fixed_mix"]["orders"] == 1
    assert report["strategy"]["total_return"] == pytest.approx(0.01)
    assert "measured_from" not in found.as_dict()                     # beside the report, not in it

    # the behaviour before the rule, which a subject measured from bar 0 still shows: the fall is credited
    old, old_gates = _gates(0)
    assert old.measured_from == 0 and old_gates["audit"]["numbers"]["bars"] == 12
    assert old_gates["audit"]["numbers"]["edge"]["annual_edge"] == pytest.approx(252 * sum(EDGE_FROM_0) / 11)
    old_report = {c["name"]: c for c in old_gates["stress"]["checks"]}["benchmarks"]["numbers"]["report"]
    assert old_report["buy_and_hold"]["total_return"] == pytest.approx(-0.5)
    with pytest.raises(ValueError, match="signals_from must be a bar of the development inputs"):
        _gates(12)


def test_a_stand_in_covers_the_early_bars_and_the_strategy_is_measured_through_the_fall():
    # an earlier signal, with a value from bar 1, that keeps the account in the fund while it falls
    early = np.array([NAN] + [1.0] * 11)
    code = FALL.replace('SIGNALS = ["sig-0001"]', 'SIGNALS = ["sig-0001", "sig-0002"]\n'
                        'STAND_INS = {"sig-0001": "sig-0002"}').replace(
        '    if not math.isfinite(value):\n        return None',
        '    if not math.isfinite(value):\n        value = state.signal("sig-0002").iloc[-1]\n'
        '    if not math.isfinite(value):\n        return None')
    signals = {"sig-0001": SIGNAL, "sig-0002": early}
    assert read_stand_ins(code) == {"sig-0001": "sig-0002"} and signals_from(signals, read_stand_ins(code)) == 1
    inputs = fall_market()
    run = simulate(inputs, InProcessSource(inputs.market, code, signals), starting_cash=CASH, start=1)
    # bought at bar 2's open of 90 on the stand-in's first value: 0.5 * 100000 / 90 = 555 shares,
    # held down to 51 and sold at bar 8's open: 555 * (51 - 90) = -21645
    assert run.start == 1 and [f.shares for f in run.fills] == [555, -555]
    assert run.equity.iloc[-1] == pytest.approx(CASH - 21_645)
    subject = Subject(in_process_factory(code, signals), {"weight": 0.5}, signals_from=1)
    found = evaluate(subject, inputs, release_holdout=None, settings=FAST, constraints=CONSTRAINTS,
                     starting_cash=CASH, holdout_bars=2)
    assert found.measured_from == 1 and found.gates[1]["numbers"]["bars"] == 11
    assert found.gates[1]["numbers"]["total_return"] == pytest.approx(-0.21645)


# ---------- the funds' part ----------

HOLD_B = 'PARAMS = {"weight": 0.5}\n\ndef decide(data, state, params):\n    return {"B": params["weight"]}\n'
HOLD_A = HOLD_B.replace('"B"', '"A"')
# B once it has a price, and A before that
B_WHEN_LISTED = ('PARAMS = {"weight": 0.5}\n\ndef decide(data, state, params):\n'
                 '    listed = math.isfinite(data.series("B").iloc[-1])\n'
                 '    return {"B": params["weight"]} if listed else {"A": params["weight"]}\n')


def late_fund_market(n=30, listed=8, seed=4):
    """Fund A from the first bar, and fund B with no bar before `listed`."""
    bars = bars_frame({"A": random_walk(n, seed), "B": random_walk(n, seed + 1, start=20.0)})
    days = sorted(set(bars.date))
    return build_inputs(bars[(bars.ticker == "A") | (bars.date >= days[listed])].reset_index(drop=True))


def test_a_strategy_is_measured_from_the_first_price_of_every_fund_it_may_hold():
    m = late_fund_market().market
    late = {"late": np.array([NAN] * 11 + [1.0] * 19)}
    assert fund_starts(m, ["A", "B"]) == {"A": 0, "B": 8}
    # the funds rule narrows the tradeable funds; without it a strategy may hold any of them
    assert may_hold(["A", "B"], frozenset({"A", "R"})) == ["A"] and may_hold(["A", "B"], None) == ["A", "B"]
    assert funds_from(m, ["A"]) == 0 and funds_from(m, ["A", "B"]) == 8 and funds_from(m, []) == 0
    # the signals' bar and the funds' bar together: the later of the two, and what set it
    assert measured_start(m, {}, {}, ["A", "B"]) == 8 and measured_start(m, late, {}, ["A", "B"]) == 11
    assert described(m, 8, {}, {}, ["A", "B"]) == {"day": m.label(8), "bar": 8, "bars": 22, "last_to_start": ["B"]}
    assert described(m, 11, late, {}, ["A", "B"])["last_to_start"] == ["late"]
    assert described(m, 0, {}, {}, ["A"]) == {"day": m.label(0), "bar": 0, "bars": 30, "last_to_start": []}
    assert measured_start(m, {"never": np.full(30, NAN)}, {}, ["A"]) is None


def test_a_fund_with_no_price_on_the_data_is_left_out_and_with_none_priced_no_bar_qualifies():
    full = late_fund_market()
    early = cut_inputs(full, 8).market                  # these bars end before B is listed
    assert fund_starts(early, ["A", "B"]) == {"A": 0}
    assert funds_from(early, ["A", "B"]) == 0 and funds_from(early, ["B"]) is None
    assert measured_start(early, {}, {}, ["B"]) is None
    with pytest.raises(ValueError, match="none of the funds"):
        _evaluated(HOLD_B, cut_inputs(full, 8), allowed_funds=frozenset({"B"}))


def _evaluated(text, inputs, **subject):
    return evaluate(Subject(in_process_factory(text), {"weight": 0.5}, **subject), inputs, release_holdout=None,
                    settings=FAST, constraints=CONSTRAINTS, starting_cash=10_000, holdout_bars=2)


def test_the_gates_start_at_the_first_price_of_every_fund_the_strategy_may_hold():
    inputs = late_fund_market()
    for text, allowed, signals, expected in (
        (HOLD_B, {"B"}, 0, 8), (HOLD_A, {"A"}, 0, 0),
        (HOLD_A, {"A", "B"}, 0, 8),                     # it may hold B, whether or not it does
        (HOLD_A, None, 0, 8),                           # no rule on the funds: any tradeable one
        (HOLD_B, {"B"}, 11, 11), (HOLD_A, {"A"}, 3, 3),
    ):
        allowed = None if allowed is None else frozenset(allowed)
        found = _evaluated(text, inputs, allowed_funds=allowed, signals_from=signals)
        assert found.measured_from == expected and found.gates[1]["numbers"]["bars"] == 30 - expected


@pytest.mark.parametrize("bars", [1, 2, 5])
def test_a_period_too_short_to_measure_is_weak_and_no_fault(bars):
    inputs = late_fund_market()
    found = _evaluated(HOLD_A, inputs, allowed_funds=frozenset({"A"}), signals_from=30 - bars)
    assert found.measured_from == 30 - bars and found.verdict == "holdout_not_released" and not found.holdout_released
    assert "screen" in [w["gate"] for w in found.weaknesses]
    assert found.gates[1]["numbers"]["edge"]["t"] is None


def test_the_holdout_run_starts_later_when_a_fund_it_may_hold_is_first_priced_inside_the_holdout():
    full = late_fund_market(n=40, listed=27)
    cap = 24
    development, settings = cut_inputs(full, cap), resolve_settings(FAST)

    def holdout_numbers(text, allowed):
        r = _Run(Subject(in_process_factory(text), {"weight": 0.5}, allowed_funds=frozenset(allowed)), development,
                 settings, CONSTRAINTS, 10_000, "A", 20)
        r.start = _measured_from(r)
        assert r.start == 0                             # B has no price in development, so A alone sets it
        dev = development_edge(r.run(), development, starting_cash=10_000, settings=settings)
        r.weights, r.block = dev.weights, dev.block
        return _holdout(r, full)["numbers"]

    # B is listed at bar 27, inside the holdout: a strategy that may hold it is measured from there
    late = holdout_numbers(B_WHEN_LISTED, {"A", "B"})
    assert late["first_bar"] == 27 and late["bars"] == 13
    # every piece exists before the holdout starts: unaffected, from the holdout's first bar
    early = holdout_numbers(HOLD_A, {"A"})
    assert early["first_bar"] == cap and early["bars"] == 16


# ---------- the other simulations start there too ----------

def test_the_benchmarks_start_on_the_strategys_first_bar():
    inputs = build_inputs(bars_frame({"A": random_walk(60, 1), "B": random_walk(60, 2)}), costs={"spread_bps": 5})
    text = 'PARAMS = {}\n\ndef decide(data, state, params):\n    return {"A": 0.6}\n'
    strategy = simulate(inputs, InProcessSource(inputs.market, text), starting_cash=10_000, start=13)
    report = compare_with_benchmarks(inputs, strategy, benchmark_fund="A", starting_cash=10_000)
    again = benchmark_report(inputs, InProcessSource(inputs.market, text), benchmark_fund="A", starting_cash=10_000,
                             start=13)
    assert report == again
    # each comparison is in the market from bar 14, the open after the first measured bar: none
    # waits for a count that began at the market's first bar
    whole = benchmark_report(inputs, InProcessSource(inputs.market, text), benchmark_fund="A", starting_cash=10_000)
    for name in ("buy_and_hold", "fixed_mix", "volatility_target"):
        assert report[name]["orders"] >= 1 and report[name] != whole[name]
    closes = inputs.market.column("A", "raw_close")
    opens = inputs.market.column("A", "raw_open")
    shares = int(10_000 // closes[13])
    cost = shares * opens[14] * (1 + 5 / 10_000)
    assert report["buy_and_hold"]["total_return"] == pytest.approx((10_000 - cost + shares * closes[-1]) / 10_000 - 1)


def test_the_account_check_runs_from_the_first_measured_bar():
    inputs = build_inputs(bars_frame({"A": [10.0] * 12}))
    # a rule broken only on bar 2, before the measurement starts, is not part of what is measured
    text = ('PARAMS = {}\n\ndef decide(data, state, params):\n'
            '    return {"A": -1} if len(data.days) == 3 else {"A": 0.5}\n')
    limits = dict(starting_cash=1000)
    assert not check_constraints(inputs, InProcessSource(inputs.market, text), CONSTRAINTS, **limits).permitted
    assert check_constraints(inputs, InProcessSource(inputs.market, text), CONSTRAINTS, start=5, **limits).permitted


CHOICE = '''
PARAMS = {"choice": 0, "weight": 0.5}

def decide(data, state, params):
    return {"AB"[int(params["choice"])]: params["weight"]}
'''


def test_the_walk_forward_windows_and_the_nearby_values_are_counted_from_the_first_measured_bar():
    inputs = build_inputs(bars_frame({"A": random_walk(40, 3), "B": random_walk(40, 4)}))
    make, declared = trusted_factory(inputs.market, CHOICE)
    result = walk_forward(inputs, make, declared, starting_cash=10_000, train_bars=10, test_bars=8, gap=2,
                          grid={"choice": [0, 1]}, start=9)
    assert [(b.start, b.stop, b.train_stop) for b in result.blocks] == [(19, 27, 17), (27, 35, 25), (35, 40, 33)]
    # each training run covers bars 9 to its stop and no earlier one: the choice is the fund with the
    # better Sharpe ratio there
    for block in result.blocks:
        sharpe = [simulate(inputs, make({"choice": c, "weight": 0.5}), starting_cash=10_000, start=9,
                           stop=block.train_stop) for c in (0, 1)]
        best = max((0, 1), key=lambda c: stats(sharpe[c])["sharpe"])
        assert block.params["choice"] == best and block.train_sharpe == stats(sharpe[best])["sharpe"]
    from_zero = walk_forward(inputs, make, declared, starting_cash=10_000, train_bars=10, test_bars=8, gap=2,
                             grid={"choice": [0, 1]})
    assert [b.start for b in from_zero.blocks] == [10, 18, 26, 34]
    with pytest.raises(ValueError, match="train_bars < bars from the start"):
        walk_forward(inputs, make, declared, starting_cash=10_000, train_bars=10, test_bars=8, start=30)
    near = nearby_parameters(inputs, make, {"choice": 0, "weight": 0.5}, starting_cash=10_000, start=9)
    for row in near.rows:
        direct = simulate(inputs, make(row["params"]), starting_cash=10_000, start=9)
        assert row["stats"]["total_return"] == pytest.approx(direct.equity.iloc[-1] / 10_000 - 1)
        assert math.isfinite(row["stats"]["total_return"])
