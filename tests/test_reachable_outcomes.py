"""Five-minute returns run between two prices an order can get: by hand, against the simulator, and
in `study`. The size of a move beside the cost of a round trip. Cards measured under the first
definition: their numbers, pinned from the engine as it was, their re-check, and their relation to
new cards. Everything here is made up. The hand market is that of tests/test_intraday_outcomes.py."""
import json
import re
import math
from dataclasses import replace
from datetime import date
from functools import partial

import numpy as np
import pytest

from engine import tools
from engine.config import ConfigError, Instance
from engine.confirmation import confirmation
from engine.groups import MIN_FUNDS
from engine.instance import init_instance
from engine.intraday_market import Fund, make_market, write_market
from engine.ledger import Ledger
from engine.outcomes import (FIRST_DEFINITION, GroupSpec, OutcomeSpec, baseline_values, definition_note, outcome_menu, outcome_values,
                             parse_outcome, session_spans, stored_outcome, target_of)
from engine.measure import spearman
from engine.payoff import extremes, group_delay
from engine.recheck import recheck
from engine.runs import end_run, start_run
from engine.sandbox import fills, lockdown, study
from engine.sim.accounting import Cost, build_inputs, simulate
from engine.simconfig import trading_costs
from engine.sizes import move_and_cost, without_costs
from engine.storage import open_storage
from engine.tools import signals as signals_module
from tests.stores import set_config
from tests.test_intraday_outcomes import FULL, HALF, at, hand_market, price
from tests.test_sim_intraday import ScriptedDecisions, make_simple_5m

needs_sandbox = pytest.mark.skipif(not lockdown.support()["ok"], reason="runner isolation is not available here")


def ret(window, horizon=None, d=1, kind="forward_return", b=None):
    return OutcomeSpec(kind, "AAA", horizon, b, window, placement_bars=d)


# ---------- by hand ----------

def test_a_return_starts_and_ends_at_opens_an_order_can_get():
    m = hand_market()
    y = outcome_values(m, ret("bars", 3))
    o = lambda s, i: price(s, i)[0]
    assert y[at(0, 9)] == pytest.approx(o(0, 14) / o(0, 11) - 1)         # one bar to place it, then three held
    # decided at the last bar but one or later, an order waits for the next session's first open
    assert y[at(0, 76)] == y[at(0, 77)] == pytest.approx(o(1, 3) / o(1, 0) - 1)
    assert y[at(0, 75)] == pytest.approx(o(1, 2) / o(0, 77) - 1)
    # an exit due at the second open of a session was decided before the close, and fills at the first
    assert y[at(0, 73)] == pytest.approx(o(1, 0) / o(0, 75) - 1) == y[at(0, 74)] + (o(1, 0) / o(0, 75) - o(1, 0) / o(0, 76))
    assert np.isfinite(y[-6]) and np.isnan(y[-5:]).all()                 # past the end of the data

    y = outcome_values(m, ret("to_close"))
    assert y[at(1, 30)] == pytest.approx(o(1, HALF - 1) / o(1, 32) - 1)
    assert np.isfinite(y[at(1, HALF - 5)]) and np.isnan(y[at(1, HALF - 4):at(2, 0)]).all()     # no room for two orders

    y = outcome_values(m, ret("overnight"))
    assert y[at(0, 0)] == y[at(0, FULL - 3)] == pytest.approx(o(1, 0) / o(0, FULL - 1) - 1)
    assert np.isnan(y[at(0, FULL - 2):at(1, 0)]).all() and np.isnan(y[at(2, 0):]).all()

    pair = outcome_values(m, ret("to_close", kind="forward_relative_return", b="BBB"))
    t = at(2, 70)
    assert pair[t] == pytest.approx(o(2, 77) / o(2, 72) - (o(2, 77) + 50) / (o(2, 72) + 50))


def test_volatility_and_volume_need_no_fill_and_are_as_they_were():
    m = hand_market()
    for kind in ("forward_volatility", "forward_downside_volatility", "forward_volume"):
        for window, h in (("bars", 1), ("bars", 6), ("to_close", None)):
            now = OutcomeSpec(kind, "AAA", h, None, window)
            np.testing.assert_array_equal(outcome_values(m, now), outcome_values(m, replace(now, definition=FIRST_DEFINITION)))


@pytest.mark.parametrize("d", [0, 1, 3])
def test_the_simulator_trades_exactly_the_windows_the_outcomes_measure(d):
    """An order decided at each bar, and an exit decided so as to fill where the window ends, buy and
    sell at the outcome's two prices. Where the window cannot be entered there is no outcome."""
    rng = np.random.default_rng(d)
    n = 42 + 78                                                      # an early close, then a full day
    quotes = [(float(p), float(p)) for p in 100 * np.exp(np.cumsum(0.002 * rng.normal(size=n)))]
    bars, _, _, clock = make_simple_5m(date(2024, 7, 3), date(2024, 7, 5), {"AAA": quotes})
    inputs = build_inputs(bars, clock=clock)
    for spec in (ret("bars", d + 1, d), ret("bars", d + 4, d), ret("bars", 50, d), ret("to_close", None, d),
                 ret("overnight", None, d)):
        y = outcome_values(inputs.market, spec)
        enter, leave = fills.window(spec.window, clock["to_close"], spec.horizon, d)
        for t in [0, 5, 30, *range(33, 42), 50, 90, 112]:
            if not 0 <= enter[t] < leave[t] < n:
                assert math.isnan(y[t])
                continue
            # the bar whose decision fills at the entry (overnight waits for it), and at the exit
            buy = enter[t] - 1 - d if spec.window == "overnight" else t
            sell = max(enter[t], leave[t] - 1 - d)
            run = simulate(inputs, ScriptedDecisions({buy: {"AAA": 0.5}, sell: {}}), starting_cash=1e6, schedule="every",
                           placement_bars=d)
            bought, sold = run.fills
            assert (bought.bar, sold.bar) == (enter[t], leave[t]), (spec, t)
            assert y[t] == pytest.approx(sold.price / bought.price - 1)


def test_study_shows_the_same_windows_under_the_runs_own_placement_delay():
    m = hand_market()
    m.placement_bars = 3
    for doc in ({"window": "to_close"}, {"window": "overnight"}, {"window": "bars", "horizon": 9}):
        doc = {"kind": "forward_return", "symbol": "AAA", **doc}
        np.testing.assert_array_equal(study.outcome(m.view(), doc), outcome_values(m, parse_outcome(
            doc, m.symbols, interval="5m", placement_bars=3)))
    with pytest.raises(ValueError, match="4 or more for a return"):
        study.outcome(m.view(), {"kind": "forward_return", "symbol": "AAA", "horizon": 3})


def test_the_shortest_return_and_the_menu_follow_the_placement_delay():
    doc = {"kind": "forward_return", "symbol": "AAA", "horizon": 1}
    with pytest.raises(ValueError, match="2 or more for a return"):
        parse_outcome(doc, ["AAA"], interval="5m")
    assert parse_outcome(doc, ["AAA"], interval="5m", placement_bars=0).horizon == 1
    assert parse_outcome(dict(doc, kind="forward_volume"), ["AAA"], interval="5m").horizon == 1
    menu = outcome_menu(interval="5m")
    assert menu["horizon"]["min_for_a_return"] == 2 and "last 4 bars" in menu["no_entry"] and "last 2" in menu["no_entry"]
    assert "10:00 fills at 10:05" in menu["fills"]
    m = hand_market()
    for d, late, latest in ((0, 2, 1), (1, 4, 2), (2, 6, 3)):             # what the menu says is what happens
        assert f"last {late} bars" in outcome_menu(interval="5m", placement_bars=d)["no_entry"]
        assert np.isnan(outcome_values(m, ret("to_close", d=d))[:FULL]).sum() == late
        assert np.isnan(outcome_values(m, ret("overnight", d=d))[:FULL]).sum() == latest


def test_the_way_there_begins_at_the_entry_and_ends_before_the_exit():
    m = hand_market()
    o, low, high = (m.column("AAA", f) for f in ("open", "low", "high"))
    t, last = at(1, 20), at(1, HALF - 1)
    drop, gain = extremes(m, ret("to_close"))
    assert drop[t] == pytest.approx(min(0, low[t + 2:last].min() / o[t + 2] - 1)) and np.isnan(drop[last - 3:last + 1]).all()
    assert gain[t] == pytest.approx(max(high[t + 2:last].max(), o[last]) / o[t + 2] - 1)
    drop, gain = extremes(m, ret("overnight"))                           # the session's last bar is held too
    assert drop[t] == pytest.approx(low[last] / o[last] - 1) and gain[t] == pytest.approx(o[last + 1] / o[last] - 1)


def test_a_window_spans_the_sessions_between_its_fills():
    sessions, ends = session_spans(hand_market(), ret("bars", 3))
    assert (ends[at(0, 9)], ends[at(0, 73)], ends[at(0, 77)]) == (0, 1, 1)


# ---------- the entry ----------

def test_a_return_can_start_at_the_very_next_open():
    m = hand_market()
    o = lambda s, i: price(s, i)[0]
    fast = lambda window, h=None, **kw: replace(ret(window, h, **kw), entry="next_open")
    y = outcome_values(m, fast("bars", 1))
    assert y[at(0, 9)] == pytest.approx(o(0, 11) / o(0, 10) - 1)
    assert y[at(0, 77)] == pytest.approx(o(1, 1) / o(1, 0) - 1) and y[at(0, 76)] == pytest.approx(o(1, 0) / o(0, 77) - 1)
    y = outcome_values(m, fast("to_close"))
    assert y[at(1, 30)] == pytest.approx(o(1, HALF - 1) / o(1, 31) - 1)
    assert np.isfinite(y[at(1, HALF - 3)]) and np.isnan(y[at(1, HALF - 2):at(2, 0)]).all()
    y = outcome_values(m, fast("overnight"))
    assert y[at(0, 76)] == pytest.approx(o(1, 0) / o(0, 77) - 1) and np.isnan(y[at(0, 77)])
    # the same as if placing an order took no time at all
    for window, h in (("bars", 5), ("to_close", None), ("overnight", None)):
        np.testing.assert_array_equal(outcome_values(m, fast(window, h)), outcome_values(m, ret(window, h, d=0)))


def test_the_entry_is_part_of_what_is_predicted():
    doc = {"kind": "forward_return", "symbol": "AAA", "window": "bars", "horizon": 3}
    plain, by_hand, fast = (parse_outcome({**doc, **more}, ["AAA"], interval="5m")
                            for more in ({}, {"entry": "by_hand"}, {"entry": "next_open"}))
    assert plain == by_hand and "entry" not in plain.as_dict() and plain.key() == '["forward_return","AAA",3,"bars"]'
    assert fast.key() == '["forward_return","AAA",3,"bars",{"entry":"next_open"}]' and fast.as_dict()["entry"] == "next_open"
    paid = parse_outcome({**doc, "entry": "next_open", "claim": "payoff"}, ["AAA"], interval="5m")
    assert target_of(paid.key()) == fast.key() == target_of(fast.key()) != target_of(plain.key())
    again = stored_outcome({"outcome": paid.as_dict(), "measured_by": {"definition": 3, "placement_bars": 1}}, ["AAA"], 20, "5m")
    assert again == paid
    assert parse_outcome({**doc, "horizon": 1, "entry": "next_open"}, ["AAA"], interval="5m").wait == 0
    for bad, problem in ((dict(doc, horizon=1), "may be 1"), (dict(doc, entry="soon"), "must be one of"),
                         (dict(doc, kind="forward_volume", entry="next_open"), "only for return outcomes")):
        with pytest.raises(ValueError, match=problem):
            parse_outcome(bad, ["AAA"], interval="5m")
    with pytest.raises(ValueError, match="for five-minute returns"):
        parse_outcome({"kind": "forward_return", "symbol": "AAA", "horizon": 3, "entry": "next_open"}, ["AAA"], 20)
    menu = json.dumps(outcome_menu(interval="5m"))
    assert "next_open" in menu and "next_open" not in json.dumps(outcome_menu(20))


# ---------- the size of the move beside the cost ----------

def test_the_size_is_measured_from_the_average_and_the_cost_is_the_simulators():
    m = hand_market()
    n, spec = len(m), ret("to_close")
    y = outcome_values(m, spec)
    signal = np.arange(n) % 5 * 1.0
    use = np.isfinite(y)
    costs = {"AAA": Cost(0.0003, 0.0, 0.0, open_rate=0.0005, open_bars=6), "BBB": Cost(0.0002, 1.0, 0.0, 0.0002, 6)}
    whole = move_and_cost(m, signal, spec, 0, costs)
    got, cost = whole["move_size"], whole["trading_cost"]
    assert got["unit"] == "basis points" and got["average_outcome"] == pytest.approx(1e4 * y[use].mean())
    assert got["high_less_average"] == pytest.approx(1e4 * (y[use & (signal == 4)].mean() - y[use].mean()))
    assert got["low_less_average"] == pytest.approx(1e4 * (y[use & (signal == 0)].mean() - y[use].mean()))
    # entered in a session's first six bars it costs 5 and leaves at 3; otherwise 3 and 3
    early = (m.clock["since_open"][np.flatnonzero(use) + 2] <= 6).mean()
    assert cost["round_trip_cost"] == {"AAA": pytest.approx(6 + 2 * early)} and "commissions" not in cost
    both = move_and_cost(m, signal, ret("to_close", kind="forward_relative_return", b="BBB"), 0, costs)["trading_cost"]
    assert set(both["round_trip_cost"]) == {"AAA", "BBB"} and both["round_trip_cost"]["BBB"] == pytest.approx(4)
    assert move_and_cost(m, signal, spec, 0, None)["trading_cost"] is None
    flat = move_and_cost(m, np.ones(n), spec, 0, costs)["move_size"]
    assert flat["high_less_average"] is None and flat["average_outcome"] == got["average_outcome"]
    assert move_and_cost(m, np.full(n, np.nan), spec, 0, costs)["move_size"]["average_outcome"] is None
    dear = move_and_cost(m, signal, spec, 0, {"AAA": Cost(0.0003, 1.5, 0.01, 0.0005, 6)})["trading_cost"]
    assert dear["commissions"] == {"per_order": 1.5, "per_share": 0.01}
    # what a finder reads: the size and never the cost, on cards from before the two were apart too
    assert without_costs(whole) == {"move_size": got}
    assert without_costs({"size_and_cost": {**got, **dear}, "bars": 3}) == {"move_size": got, "bars": 3}
    assert without_costs(None) is None


def test_the_size_for_a_group_is_against_each_days_mean():
    from tests.study_luck import market
    m = market(np.random.default_rng(3), n=60, funds=5)
    spec = GroupSpec(tuple(m.symbols), 2)
    values = np.random.default_rng(4).normal(size=(60, 5))
    y = np.column_stack([outcome_values(m, OutcomeSpec("forward_return", s, 2)) for s in m.symbols])
    days = np.isfinite(y).all(axis=1)
    assert MIN_FUNDS <= 5 and days.sum() == 57
    top = y[days, values[days].argmax(axis=1)] - y[days].mean(axis=1)
    whole = move_and_cost(m, values, spec, 0, {s: Cost(0.0003, 0, 0) for s in m.symbols})
    got = whole["move_size"]
    assert got["high_less_average"] == pytest.approx(1e4 * top.mean())
    assert whole["trading_cost"]["round_trip_cost"] == {s: pytest.approx(6) for s in m.symbols}          # daily: no dearer opening


def test_a_group_entered_later_keeps_its_exit():
    from tests.study_luck import market
    m = market(np.random.default_rng(3), n=60, funds=5)
    spec = GroupSpec(tuple(m.symbols), 3)
    values = np.random.default_rng(4).normal(size=(60, 5))
    o = np.column_stack([m.column(s, "open") for s in m.symbols])
    got = group_delay(m, spec, values)
    days = range(60 - 4)
    for row, wait in zip(got["entered"], (0, 1, 2, 5)):
        each = [spearman(values[t], o[t + 4] / o[t + 1 + wait]) for t in days] if wait < 3 else None
        assert row["opens_waited"] == wait and row["rank_correlation"] == (each and pytest.approx(np.mean(each)))
    assert got["days"] == len(days)


def test_an_entry_few_days_can_make_does_not_take_the_days_of_the_others():
    from tests.study_luck import market
    m = market(np.random.default_rng(3), n=60, funds=MIN_FUNDS)
    spec = GroupSpec(tuple(m.symbols), 3)
    values = np.full((60, MIN_FUNDS), np.nan)
    spoken = np.arange(0, 56, 5)
    values[spoken] = np.random.default_rng(4).normal(size=(len(spoken), MIN_FUNDS))
    m.arrays["open"][spoken + 3, 0] = np.nan          # one fund has no open three days after each signal
    o = m.arrays["open"]
    got = group_delay(m, spec, values)
    assert got["days"] == len(spoken)
    for row, wait in zip(got["entered"], (0, 1, 2, 5)):
        each = [spearman(values[t], o[t + 4] / o[t + 1 + wait]) for t in spoken] if wait < 2 else None
        assert row["opens_waited"] == wait and row["rank_correlation"] == (each and pytest.approx(np.mean(each)))


def test_the_costs_of_a_run_come_from_the_instance_and_are_checked(tmp_path):
    inst = Instance(init_instance(tmp_path / "inst", "research"))
    assert trading_costs(inst)["spread_bps"] == 2.0
    set_config(inst, "costs", spread_bps=-1)
    with pytest.raises(ConfigError, match="spread_bps must be"):
        trading_costs(inst)
    (inst.config_dir / "costs.yaml").unlink()
    assert trading_costs(inst) is None


# ---------- cards measured under the first definition ----------

BLOCKS = {"discovery_start": "2019-01-01", "signal_test_start": "2019-07-01", "strategy_test_start": "2019-10-01"}
LAST_BARS = ("def signal(data):\n    c = data.series('AAA')\n    return c / c.shift(6) - 1\n")
OUTCOME = {"kind": "forward_return", "symbol": "AAA", "window": "to_close"}
RISK = {"kind": "forward_volatility", "symbol": "AAA", "window": "to_close"}


# (usable bars, rank correlation, the baseline's, the partial one, high less low): the finder's bars, then the held-back
PINNED = {
    "sig-0001": ((9542, 0.026323150406801502, 0.0974175576009731, 0.03056462802643444, 0.0003608625530081151),
                 (4892, 0.05872348968524055, -0.14683438025812362, 0.05441839246802962, 0.0006565621252683114)),
    "sig-0002": ((9542, -0.021270519797156877, 0.5565004331483633, -0.03945502028954672, -0.00026728654558740884),
                 (4892, -0.047736342421723414, 0.5790685612398998, 0.0012619222108108184, -0.0005289655719003259)),
}


def made(folder) -> Instance:
    inst = Instance(init_instance(folder, "research"))
    bars, daily, splits, dividends = make_market({"AAA": Fund(), "BBB": Fund()}, date(2019, 1, 2), date(2019, 9, 30), seed=2)
    write_market(inst, bars, daily, splits, dividends, blocks=BLOCKS, cap_date="2019-06-30")
    set_config(inst, "research", bootstrap_samples=50, lookahead_bands=1, lookahead_bands_at_registration=1)
    return inst


def registered(inst, outcome) -> str:
    rid = start_run(inst, open_storage(inst), "finder", "intraday")["id"]
    try:
        trial = tools.test_signal(inst, rid, {"code": LAST_BARS, "outcome": outcome})
        assert trial["status"] == "ok", trial
        done = tools.register_signal(inst, rid, {"trial_id": trial["trial_id"], "title": "t", "predicts": "p", "reason": "r"})
        assert done["status"] == "ok", done
        return done["result"]["signal_id"]
    finally:
        end_run(inst, rid)


@pytest.fixture(scope="module")
def inst(tmp_path_factory) -> Instance:
    """sig-0001 and sig-0002 as the engine registered them before definitions were numbered: measured
    by the first, with nothing on the trial or the card that says so."""
    inst = made(tmp_path_factory.mktemp("old") / "inst")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(signals_module, "parse_outcome", partial(parse_outcome, definition=FIRST_DEFINITION))
        patch.setattr(signals_module, "measured_by", lambda *a: None)
        registered(inst, OUTCOME), registered(inst, RISK)
    for sid in ("sig-0001", "sig-0002"):
        file = inst.ledger_dir / "signals" / sid / "card.json"
        card = json.loads(file.read_text())
        assert "measured_by" not in card
        card["unseen"].pop("judged")                                    # before the present rule of confirmation
        card["confirmation"] = confirmation(card)
        with Ledger(inst.ledger_dir)._writing("a test's card"):
            file.write_text(json.dumps(card, sort_keys=True, indent=2) + "\n")
    return inst


@needs_sandbox
def test_an_old_card_is_checked_again_exactly_as_it_was_measured(inst):
    before = {sid: Ledger(inst.ledger_dir).read_signal(sid) for sid in ("sig-0001", "sig-0002")}
    rows = {r["signal_id"]: r for r in recheck(inst, "intraday")}
    assert not any("left_alone" in r for r in rows.values()), rows          # each result was reproduced to the last figure
    for sid, card in before.items():
        assert rows[sid]["plain"] == pytest.approx(card["unseen"]["measurements"]["rank_correlation"], abs=1e-12)
        assert not {"move_size", "size_and_cost"} & set(card["measurements"])
    assert rows["sig-0001"]["judged"]["result"] == rows["sig-0001"]["plain"] and rows["sig-0001"]["judged"]["rule"] == 2
    assert rows["sig-0002"]["judged"]["rule"] == 3                          # the volatility card, against today's baseline
    # and it matters: under today's definition the return card's result is another one
    file = inst.ledger_dir / "signals" / "sig-0001" / "card.json"
    kept = file.read_text()
    try:
        with Ledger(inst.ledger_dir)._writing("a test's card"):
            file.write_text(json.dumps(dict(json.loads(kept), measured_by={"definition": 2, "placement_bars": 1})))
        row, = recheck(inst, "intraday", ["sig-0001"])
        assert "does not reproduce" in row["left_alone"]
    finally:
        with Ledger(inst.ledger_dir)._writing("a test's card"):
            file.write_text(kept)


@needs_sandbox
def test_the_first_definition_gives_the_figures_the_engine_gave_then(inst):
    """Pinned from the engine before this definition existed, on the same made-up store."""
    ledger = Ledger(inst.ledger_dir)
    for sid, want in PINNED.items():
        card = ledger.read_signal(sid)
        for m, figures in zip((card["measurements"], card["unseen"]["measurements"]), want):
            got = (m["usable_bars"], m["rank_correlation"], m["baseline"]["rank_correlation"],
                   m["baseline"]["partial_rank_correlation"], m["high_low"]["mean_difference"])
            assert got == pytest.approx(figures, rel=1e-9)


@needs_sandbox
def test_a_new_card_with_the_same_formula_is_related_to_the_old_one(inst):
    new = registered(inst, OUTCOME)
    ledger = Ledger(inst.ledger_dir)
    card, old = ledger.read_signal(new), ledger.read_signal("sig-0001")
    assert (card["status"], card["duplicate_of"]) == ("duplicate", "sig-0001")
    assert card["outcome_key"] == old["outcome_key"] and card["outcome"] == old["outcome"]
    assert card["measured_by"] == {"definition": 3, "placement_bars": 1}
    assert card["measurements"]["registered"]["same_outcome_signals"] == ["sig-0001"]
    assert card["measurements"]["trading_cost"]["round_trip_cost"]["AAA"] > 0
    assert card["unseen"]["measurements"]["trading_cost"]["round_trip_cost"]["AAA"] > 0
    assert card["measurements"]["usable_bars"] < old["measurements"]["usable_bars"]           # the last bars are too late
    rid = start_run(inst, open_storage(inst), "finder", "intraday")["id"]
    try:
        items = [tools.search_ledger(inst, rid, {"id": i})["result"]["item"] for i in ("sig-0001", "sig-0002", new)]
        # the other claim on the old card's outcome is still refused
        trial = tools.test_signal(inst, rid, {"code": LAST_BARS, "outcome": dict(OUTCOME, claim="payoff")})
        refused = tools.register_signal(inst, rid, {"trial_id": trial["trial_id"], "title": "t", "predicts": "p", "reason": "r"})
    finally:
        end_run(inst, rid)
    assert "before an order placed by hand can fill" in items[0]["measured_under"]
    assert "one plain average" in items[1]["measured_under"] and "measured_under" not in items[2]
    assert refused["rejection"]["check"] == "claim" and "sig-0001" in refused["rejection"]["message"]


@needs_sandbox
def test_a_quick_move_is_measured_registered_and_checked_from_the_same_entry(inst):
    """The whole way of a signal under the quicker entry, and what each role reads of it."""
    fast = {"kind": "forward_return", "symbol": "AAA", "window": "bars", "horizon": 1, "entry": "next_open"}
    drawn = {"set": "s", "list": "s_1.csv", "seed": 1, "factors": {"zebra": None}}
    record = start_run(inst, open_storage(inst), "finder", "intraday", drawn=drawn)
    rid = record["id"]
    assert record["round"] == drawn
    try:
        trial = tools.test_signal(inst, rid, {"code": LAST_BARS, "outcome": fast})
        done = tools.register_signal(inst, rid, {"trial_id": trial["trial_id"], "title": "t", "predicts": "p", "reason": "r"})
        sid = done["result"]["signal_id"]
        read = tools.search_ledger(inst, rid, {"id": sid})
    finally:
        end_run(inst, rid)
    assert trial["trials"] == 1 and done["status"] == "ok"                    # the later entries count no trial
    shown = trial["result"]["measurements"]
    assert shown["move_size"]["unit"] == "basis points"
    assert [r["opens_waited"] for r in shown["delay"]["entered"]] == [0, 1, 2, 5]
    for reply in (trial, done, read):
        assert not re.search("cost|commission|spread_bps|slippage", json.dumps(reply)), reply
    ledger = Ledger(inst.ledger_dir)
    card = ledger.read_signal(sid)
    assert card["outcome"] == fast and card["measured_by"] == {"definition": 3, "placement_bars": 1}
    assert card["needs_fast_action"] is card["measurements"]["delay"]["needs_fast_action"] is done["result"]["needs_fast_action"]
    assert read["result"]["item"]["needs_fast_action"] is card["needs_fast_action"]
    assert card["status"] == "registered"                                     # not a copy of the ones for other outcomes
    # judged on the held-back bars from the same entry, and again to the last figure
    judged = card["unseen"]["judged"]["result"]
    assert judged == card["unseen"]["measurements"]["rank_correlation"] and card["unseen"]["measurements"]["trading_cost"]
    file = inst.ledger_dir / "signals" / sid / "card.json"
    old = json.loads(file.read_text())
    old["unseen"].pop("judged")                                               # as if judged by the rule before
    with ledger._writing("a test's card"):
        file.write_text(json.dumps(old))
    row, = recheck(inst, "intraday", [sid])
    assert row["judged"]["result"] == pytest.approx(judged, abs=1e-12)
    spec = stored_outcome(card, ["AAA", "BBB"], 20, "5m")
    assert spec.wait == 0 and spec.key() == card["outcome_key"]


@needs_sandbox
def test_a_card_of_the_second_definition_is_checked_again_as_it_was_measured(inst):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(signals_module, "parse_outcome", partial(parse_outcome, definition=2))
        sid = registered(inst, dict(OUTCOME, symbol="BBB"))
    ledger = Ledger(inst.ledger_dir)
    card = ledger.read_signal(sid)
    assert card["measured_by"] == {"definition": 2, "placement_bars": 1} and "needs_fast_action" not in card
    assert [r["bars_later"] for r in card["measurements"]["delay"]["entered"]] == [0, 1, 2, 5]
    assert "moved the whole window" in definition_note(card, "5m", 1)
    file = inst.ledger_dir / "signals" / sid / "card.json"
    old = json.loads(file.read_text())
    old["unseen"].pop("judged")                                               # as if judged by the rule before
    with ledger._writing("a test's card"):
        file.write_text(json.dumps(old))
    row, = recheck(inst, "intraday", [sid])
    assert "left_alone" not in row, row                                       # reproduced to the last figure


def test_a_card_measured_with_another_placement_delay_says_so():
    card = {"outcome": OUTCOME, "measured_by": {"definition": 2, "placement_bars": 1}}
    assert definition_note(card, "5m", 1) is None and "took 1 bar(s) to place, and take 3" in definition_note(card, "5m", 3)
    assert definition_note({**card, "outcome": RISK}, "5m", 3) is None


def test_a_stored_outcome_is_read_under_its_own_definition():
    card = {"outcome": {"kind": "forward_return", "symbol": "AAA", "window": "bars", "horizon": 1}}
    assert stored_outcome(card, ["AAA"], 20, "5m").definition == FIRST_DEFINITION           # shorter than allowed today
    spec = stored_outcome({**card, "outcome": OUTCOME, "measured_by": {"definition": 2, "placement_bars": 3}}, ["AAA"], 20, "5m")
    assert (spec.definition, spec.placement_bars) == (2, 3) and spec.key() == replace(spec, definition=1).key()
    with pytest.raises(ValueError, match="does not know"):
        stored_outcome({**card, "measured_by": {"definition": 9}}, ["AAA"], 20, "5m")
    m = hand_market()
    old = replace(ret("bars", 6), kind="forward_volume", definition=FIRST_DEFINITION)
    assert np.isfinite(baseline_values(m, old)).sum() == 0                                  # three sessions: too few

