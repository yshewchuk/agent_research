"""Session accounting, admission and developer tools, using only made-up markets."""
import json
from datetime import date
from functools import partial

import numpy as np
import pytest

from engine import tools
from engine.agents import text_prefix
from engine.agents.toolserver import ToolSession, tool_definitions
from engine.cli import main
from engine.config import ConfigError, Instance
from engine.instance import TEMPLATES
from engine.evaluation import EvaluationError, checked_spec, evaluate_strategy
from engine.gates import default_settings, development_edge
from engine.gates.settings import for_sessions
from engine.intraday import developer_settings, session_schedule
from engine.intraday_market import Fund, make_market, write_market
from engine.ledger import Ledger
from engine.ranking import strategy_shift
from engine.runs import end_run, open_run, start_run
from engine.sandbox import lockdown
from engine.sim.accounting import build_inputs, simulate
from engine.sim.constraints import check_constraints
from engine.sim.schedule import parse_schedule
from engine.sim.time_of_day import session_returns, time_of_day
from engine.sim.walkforward import session_windows, walk_forward_sessions
from engine.storage import open_storage
from engine.tools import strategies
from engine.tools.intraday import _beside, _edge_of, _stress
from engine.tools.strategies import cash_returns, code_checksum
from engine.tools.time_shift import CAVEATS, section, time_shift
from tests.stores import set_config
from tests.test_sim_intraday import ScriptedDecisions, make_simple_5m

SUPPORT = lockdown.support()
sandbox = pytest.mark.skipif(not SUPPORT["ok"], reason="requires the locked-down strategy runner")
SETTINGS = for_sessions(default_settings())


def measured(data, run):
    return development_edge(run, data, starting_cash=run.starting_cash, settings=SETTINGS)


def market(first, last, prices, costs=None, **events):
    bars, sp, dv, clock = make_simple_5m(first, last, {"A": prices}, **events)
    return build_inputs(bars, sp, dv, clock=clock, costs=costs)


def test_profile_uses_the_right_side_of_each_fill_and_includes_days_out():
    # One invested day and one day out. Each has one move after purchase
    # and one after sale. Neither account should earn the second move.
    prices = [(100, 100)] * 156
    for first, last in [(0, 110), (78, 80)]:
        prices[first + 7:first + 76] = [(100, 100)] * 69
        prices[first + 76] = (100, last)
        prices[first + 77] = (last, 200)
    data = market(date(2024, 1, 2), date(2024, 1, 3), prices)
    run = simulate(data, ScriptedDecisions({5: {"A": 1}, 75: {}}),
                   schedule=["open+6", "close-2"], starting_cash=10000, start=5)
    assert session_returns(run) == pytest.approx([.1, 0])
    mix = time_of_day(data, run)
    assert mix.returns == pytest.approx([.05, -.10])
    assert mix.stats["total_return"] == pytest.approx(1.05 * .90 - 1)
    assert mix.stats["cost"] == 0 and mix.holding_sessions == 1


def test_identical_hours_remove_market_moves_and_preserve_costs():
    prices = [(100, 100)] * 156
    for first, last in [(0, 120.0002), (78, 80)]:
        prices[first + 76] = (100, last)
        prices[first + 77] = (last, last)
    data = market(date(2024, 1, 2), date(2024, 1, 3), prices, {"commission_per_order": 1})
    run = simulate(data, ScriptedDecisions({5: {"A": 1}, 75: {}, 83: {"A": 1}, 153: {}}),
                   schedule=["open+6", "close-2"], starting_cash=1_000_001)
    edge = session_returns(run) - time_of_day(data, run).returns
    # Both purchases use all cash after a one-dollar commission. The entry
    # commission also forgoes the return on that dollar before the exit.
    assert edge == pytest.approx([-2.200002 / 1_000_001, -1.8 / 1_200_001], abs=1e-12)


def test_overnight_missing_open_events_and_long_holdings():
    start, last = date(2024, 1, 2), date(2024, 1, 25)
    n = len(session_schedule(start, last)["key"])
    data = market(start, last, [(100, 100)] * 78 + [(49, 49)] * (n - 78),
                  missing={"A": {78}}, splits=[("A", date(2024, 1, 3), 1, 2)],
                  dividends=[("A", date(2024, 1, 3), 1)])
    run = simulate(data, ScriptedDecisions({0: {"A": 1}}), schedule=["open+1"], starting_cash=10000)
    mix = time_of_day(data, run)
    assert np.max(np.abs(mix.returns)) < 1e-12
    edge = _edge_of(measured(data, run))
    # bought once and never sold: held twice as long as the 17 sessions there are, by what it traded
    assert edge["longest_holding_sessions"] == len(run.session_equity) == 17
    assert edge["block_sessions"] == 34 and edge["t"] is None


def test_the_block_follows_the_average_holding_and_not_the_longest():
    # always in the fund, with a quarter of the money moved out and in again on alternate days: sizes by a forecast
    first, last = date(2023, 1, 3), date(2023, 12, 29)
    n = len(session_schedule(first, last)["key"])
    path = 100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, .001, n)))
    data = market(first, last, [(p, p) for p in path])
    asked = parse_schedule(["open+6"]).resolve(data.market)
    run = simulate(data, ScriptedDecisions({int(b): {"A": (.9, .65)[i % 2]} for i, b in enumerate(asked)}),
                   schedule=["open+6"], starting_cash=100_000)
    edge = _edge_of(measured(data, run))
    assert edge["longest_holding_sessions"] == edge["sessions"] == len(run.session_equity)
    assert edge["block_sessions"] == 10 and edge["t"] is not None


def test_flat_breach_stops_constraints_before_a_later_order_limit_breach():
    data = market(date(2024, 1, 2), date(2024, 1, 3), 100)
    # Buy on the first day and sell on the second. The sale would exceed the limit.
    source = ScriptedDecisions({0: {"A": 1}, 78: {}})
    result = check_constraints(data, source, {"max_orders_per_week": 1}, starting_cash=10000,
                               schedule=parse_schedule(["open+1"], flat=True))
    assert not result.permitted and (result.bar, result.rule) == (77, "flat")
    assert [bar for bar, _ in source.seen] == [0]


def test_walk_forward_across_holiday_and_early_close_starts_each_test_flat():
    data = market(date(2024, 7, 1), date(2024, 7, 10), 100)
    m = data.market
    windows = session_windows(m, 5, 3, 2, 1)
    assert [(m.label(a), m.label(b - 1), m.label(c - 1)) for a, b, c in windows] == [
        ("2024-07-05 09:35", "2024-07-08 16:00", "2024-07-02 16:00"),
        ("2024-07-09 09:35", "2024-07-10 16:00", "2024-07-05 16:00")]
    schedule = parse_schedule(["open+6"])

    def make(params):
        return ScriptedDecisions({i: {"A": params["size"]} for i in schedule.resolve(m)})

    wf = walk_forward_sessions(data, make, {"size": 1}, windows=windows, start=5, starting_cash=10000,
                               max_orders_per_week=5, schedule=schedule, placement_bars=1, grid={"size": [1, .5]})
    assert wf.grid_points_tried == 4 and wf.simulations == 4
    assert wf.stats["sessions"] == 4 and wf.stats["orders"] == 2
    for b in wf.blocks:
        assert b.run.shares.iloc[0].A == 0 and b.run.shares.iloc[-1].A == 100


def test_the_blocks_beside_the_time_of_day_mix_are_measured_as_the_outlook_measures_the_full_period():
    first, last = date(2024, 1, 2), date(2024, 3, 28)
    n = len(session_schedule(first, last)["key"])
    path = 100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, .001, n)))
    data = market(first, last, [(p, p) for p in path])
    m, schedule = data.market, parse_schedule(["open+6", "close-6"])
    slots = schedule.resolve(m)

    def make(params):           # in the fund for the middle of every second session
        return ScriptedDecisions({int(b): {"A": 1} if i % 4 == 0 else {} for i, b in enumerate(slots)})

    options = dict(starting_cash=10000, schedule=schedule, placement_bars=1)
    full = simulate(data, make({}), **options)
    dev = measured(data, full)
    whole, outlook = dev.mix, _edge_of(dev)

    def beside(windows):
        wf = walk_forward_sessions(data, make, {}, windows=windows, start=0, max_orders_per_week=None, **options)
        return _beside(m, full, dev, wf, [measured(data, b.run) for b in wf.blocks], 10000)

    # one block over the full period is the outlook's own measure of it
    found = beside([(0, len(m), 0)])
    one, chained = (dict(zip(found["columns"], line)) for line in found["rows"])
    assert {**one, "first_day": "chained"} == chained and one["first_day"] == "2024-01-02"
    assert chained["annual_edge"] == round(outlook["annual_edge"], 4) == found["claim_figures"]["annual_edge"]
    assert found["claim_figures"]["t"] == round(outlook["t"], 2) and chained["mix_sharpe"] == round(whole.stats["sharpe"], 2)
    assert chained["mix_worst_fall"] == round(whole.stats["max_drawdown"], 4)
    assert chained["mix_yearly_return"] == pytest.approx(whole.stats["annualised_return"], abs=6e-5)
    ((year, earned),) = found["by_year"]["rows"]
    assert year == 2024 and earned / outlook["sessions"] * 252 == pytest.approx(outlook["annual_edge"], abs=1e-3)

    # two blocks: each beside its own mix, and joined
    found = beside(session_windows(m, 0, 21, 20, 1))
    assert [line[:2] for line in found["rows"]][-1] == ["chained", outlook["sessions"] - 21]
    assert len(found["rows"]) > 2 and sum(line[1] for line in found["rows"][:-1]) == outlook["sessions"] - 21
    assert "sessions hold" in found["one_block"]


def test_last_bar_edge_and_five_session_windfall_do_not_survive_stress():
    first, last = date(2024, 1, 2), date(2024, 1, 16)
    n = len(session_schedule(first, last)["key"])
    prices = [(100, 100)] * n
    prices[-1] = (100, 110)
    data = market(first, last, prices)
    schedule = parse_schedule(["close-1"], flat=True)

    def make(params):
        return ScriptedDecisions({int(b): {"A": 1} for b in schedule.resolve(data.market)})

    options = dict(starting_cash=10000, schedule=schedule, placement_bars=1)
    run = simulate(data, make({}), **options)
    assert not run.fills
    stress = _stress(data, make, {}, options, SETTINGS, 1, run, measured(data, run))
    assert stress["immediate"]["flat_breaches"] > 0
    assert stress["immediate"]["total_return"] > 0
    assert stress["two_bars_later"]["total_return"] == 0

    prices = [(100, 100)] * n
    for day in range(5):
        prices[78 * day + 76] = (100, 110)
        prices[78 * day + 77] = (110, 110)
    data = market(first, last, prices)
    schedule = parse_schedule(["open+6", "close-2"], flat=True)

    def make(params):
        return ScriptedDecisions({int(b): {"A": 1} if b % 78 == 5 else {} for b in schedule.resolve(data.market)})

    options.update(schedule=schedule)
    run = simulate(data, make({}), **options)
    # Whole shares bought at 100 each day, with the unspent balance held in cash.
    assert run.session_equity.iloc[:5].tolist() == [11000, 12100, 13310, 14640, 16100]
    stress = _stress(data, make, {}, options, SETTINGS, 1, run, measured(data, run))
    assert stress["without_best_five"]["total_return"] == pytest.approx(0)


def test_random_selection_has_no_edge_over_many_histories():
    first, last = date(2019, 1, 2), date(2020, 5, 1)
    slots = session_schedule(first, last)
    prices = [(100, 100)] * len(slots["key"])
    rng = np.random.default_rng(21)
    exits = np.flatnonzero(slots["to_close"] == 0)
    for end in exits:
        final = 100 + rng.normal()
        prices[end - 1] = (100, final)
        prices[end] = (final, final)
    data = market(first, last, prices)
    scores, means = [], []
    for seed in range(80):
        picked = exits[np.random.default_rng(seed).random(len(exits)) < .5]
        # Earlier entry than exit, allowing the entry to fill first.
        targets = {int(e - 4): {"A": 1} for e in picked} | {int(e - 2): {} for e in picked}
        run = simulate(data, ScriptedDecisions(targets), schedule=["close-4", "close-2"], starting_cash=1e6)
        edge = _edge_of(measured(data, run))
        scores.append(edge["t"])
        means.append(edge["annual_edge"])
    assert abs(np.mean(means)) < .025 and abs(np.mean(scores)) < .35
    assert .7 < np.std(scores) < 1.4


CODE = '''PARAMS = {"size": 1}
SIGNALS = ["sig-0001"]
DECISIONS = ["close-7", "close-2"]
FLAT = True
def decide(data, state, params):
    reading = data.signal("sig-0001", bars=1).iloc[-1]
    return {"FABLE-01": params["size"]} if reading > 0 else {}
'''


def test_agent_texts_and_defaults(research_instance):
    assert text_prefix("developer", "intraday") == "developer_intraday"
    names = {t.name: t for t in tool_definitions("developer", "intraday")}
    assert all("trial" in t.description for t in names.values())
    assert "DECISIONS" in names["check_constraints"].description
    texts = [t.description for t in names.values()] + [(TEMPLATES / "roles" / "developer_intraday.md").read_text()]
    for untrue in ("uncalibrated", "remains closed", "No verdict is available"):          # the track has its own checks
        assert not any(untrue in " ".join(text.split()) for text in texts), untrue
    assert "DECISIONS" not in str(tool_definitions("developer"))
    assert names["decline"].input_schema["properties"]["signal_ids"]["minItems"] == 0
    daily = {t.name: t for t in tool_definitions("developer")}
    for name in ("run_research_backtest", "submit_strategy"):
        assert daily[name].input_schema["properties"]["claim"]["enum"] == [
            "return", "lower_risk", "steady_growth", "falling_markets"]
        assert not {"claim", "max_risk"} & set(names[name].input_schema["properties"])
        assert "max_risk" in daily[name].input_schema["properties"]
    assert daily["decline"].input_schema["properties"]["signal_ids"]["minItems"] == 1
    inst = research_instance
    section = inst.data_settings["intraday"]
    defaults = developer_settings(inst)
    for key in defaults:
        section.pop(key)
    set_config(inst, "data", intraday=section)
    assert developer_settings(Instance(inst.path)) == defaults
    for key in defaults:
        with pytest.raises(ConfigError, match=key):
            set_config(inst, "data", intraday={**section, key: True})
            developer_settings(Instance(inst.path))
    set_config(inst, "data", intraday=section)
    assert main(["upgrade-instance", "--instance", str(inst.path), "--apply"]) == 0
    assert defaults.items() <= Instance(inst.path).data_settings["intraday"].items()


@pytest.fixture(scope="module")
def developer(tmp_path_factory):
    path = tmp_path_factory.mktemp("developer-track") / "inst"
    assert main(["agent", "intraday-market", "--out", str(path), "--market", "developer"]) == 0
    inst = Instance(path)
    set_config(inst, "research", finder_unseen_bars=0)
    return inst


def call(session, name, **args):
    doc = session.call(name, args).document
    assert doc["status"] == "ok", doc
    return doc["result"]


@sandbox
@pytest.mark.heavy
def test_scripted_developer_submits_and_traces(developer, capsys):
    inst = developer
    set_config(inst, "research", backtest_details=True)
    record = start_run(inst, open_storage(inst), "developer", "intraday")
    set_config(inst, "research", backtest_details=False)              # the run keeps what it started with
    rid = record["id"]
    session = ToolSession(inst, rid)
    saved = inst.data_settings["intraday"]
    set_config(inst, "data", intraday={**saved, "placement_bars": 3})
    universe = call(session, "list_universe")
    assert universe["account"]["placement_bars"] == 1
    assert universe["account"]["costs"]["open_spread_bars"] == 6
    assert universe["research"]["walk_forward_train_sessions"] == 756
    assert universe["days"]["last"].startswith("2022-12-30")
    assert universe["bars"]["sessions"] > 1500 and universe["blocks"]["strategy_test_start"] == "2023-01-01"
    set_config(inst, "data", intraday=saved)
    item = call(session, "search_ledger", id="sig-0001")["item"]
    assert item["confirmation"]["status"] == "confirmed" and "measurements" in item["unseen"]
    table = call(session, "explore", code='def explore(data):\n    return {"n": data.signal("sig-0001").count()}')
    assert table["table"]["rows"] == [["n", universe["bars"]["sessions"]]]
    chart = call(session, "chart", code='def chart(data):\n    return {"signal": data.signal("sig-0001")}')
    assert chart["picture"] == "attached"
    for name in ("run_research_backtest", "submit_strategy"):       # one claim so far on five-minute bars
        refused = getattr(tools, name)(inst, rid, {"code": CODE, "claim": "lower_risk", "title": "Pulse",
                                                   "description": "Test", "rationale": "Test"})
        assert refused["status"] == "rejected" and refused["trials"] == 0 and "claim" in json.dumps(refused)
    checked = call(session, "check_constraints", code=CODE)
    assert checked["permitted"] and checked["measured_from"]["bar"] == 70
    assert checked["did"]["orders"] >= checked["did"]["decisions_with_a_target"] > 0 and "warning" not in checked["did"]
    grid = {"size": [.5, 1, 1]}
    unused = call(session, "search_ledger", not_used_in="backtests")["counts"]["signals"]
    result = call(session, "run_research_backtest", code=CODE, grid=grid, tries="Hold while the pulse is on")
    assert "overlap" not in result                                  # on daily bars only
    assert result["trials_counted"] == 2 and result["grid_points_tried"] == 6
    assert result["simulations"] == 8  # declared run reused, one other grid point, three tests, three stresses
    assert result["measured_from"] == checked["measured_from"]
    assert set(result["benchmarks"]) == {"buy_and_hold", "time_of_day"}
    assert result["placement_bars"] == 1 and result["stress"]["two_bars_later"]["placement_bars"] == 3
    assert result["manual_orders"]["max_days_in_five_sessions"] == 5
    assert len(result["manual_orders"]["decision_times_new_york"]) == 4
    assert set(result["outlook"]) == {"benchmark", "note", "edge"}
    assert result["outlook"]["edge"]["t"] > 5
    assert result["outlook"]["edge"]["sessions"] == result["full_period"]["sessions"]
    assert result["walk_forward"]["chained"]["sharpe"] > 2
    assert all(b["edge"]["annual_edge"] > 0 for b in result["walk_forward"]["blocks"])
    beside = result["walk_forward"]["beside_fixed_mix"]
    rows = [dict(zip(beside["columns"], line)) for line in beside["rows"]]
    assert [r["annual_edge"] for r in rows[:-1]] == [round(b["edge"]["annual_edge"], 4) for b in result["walk_forward"]["blocks"]]
    assert rows[-1]["first_day"] == "chained" and rows[-1]["sharpe"] == round(result["walk_forward"]["chained"]["sharpe"], 2)
    assert beside["claim_figures"]["t"] > 2 and len(beside["by_year"]["rows"]) == len(result["full_period"]["by_year"])
    found = result["what_it_did"]
    (own,) = [dict(zip(found["columns"], line)) for line in found["rows"]]
    assert own["orders"] == result["full_period"]["orders"] == checked["did"]["orders"]
    assert own["yearly_edge"] + found["edge_from_cash_interest"] == pytest.approx(result["outlook"]["edge"]["annual_edge"], abs=1.1e-4)
    assert found["sessions_held_overnight"] == result["full_period"]["sessions_with_holdings"] == 0          # it ends each day flat
    assert own["spell_bars"] == [5, 5, 5] and found["first_position"]["day"][:10] == own["first_day"]
    submitted = call(session, "submit_strategy", code=CODE, title="Pulse", description="Test", rationale="Test")
    sid = submitted["strategy_id"]
    tried = call(session, "search_ledger", versions_of="sig-0001")["tried"]
    row = dict(zip(tried["columns"], tried["rows"][0]))
    assert (row["tries"], row["submitted_as"], row["params"]["size"]) == ("Hold while the pulse is on", sid, [1, .5])
    assert (row["annual_edge"], row["t"]) == (round(result["outlook"]["edge"]["annual_edge"], 4), round(result["outlook"]["edge"]["t"], 2))
    assert row["walk_forward_sharpe"] == round(result["walk_forward"]["chained"]["sharpe"], 2)
    assert row["schedule"] == {"decisions": ["close-7", "close-2"], "flat": True} and row["funds"]
    assert call(session, "search_ledger", not_used_in="strategies")["counts"]["signals"] == unused - 1
    end_run(inst, rid)
    ledger = Ledger(inst.ledger_dir)
    spec, code = checked_spec(ledger, sid)
    assert spec["interval"] == "5m" and spec["schedule"] == {"decisions": ["close-7", "close-2"], "flat": True}
    assert spec["placement_bars"] == 1 and spec["development"] == result
    for key, val in [("placement_bars", 0), ("interval", "1d"), ("schedule", dict(spec["schedule"], flat=False))]:
        assert spec["checksum"] != code_checksum(code, spec["params"], spec["signals"], dict(spec, **{key: val}))
    with pytest.raises(EvaluationError, match="is not after the seen-through day"):       # this market ends there
        evaluate_strategy(inst, sid)
    assert not ledger.holdout_releases()
    assert ledger.run_totals(rid)["trials"] == 5
    args = ["--instance", str(inst.path)]
    assert main(["handoff", *args, "--run", rid]) == 0
    assert main(["trace", *args, "--strategy", sid]) == 0
    assert main(["run", "list", *args]) == 0
    page = capsys.readouterr().out
    assert "time_of_day" in page and "--store intraday --role evaluator" in page


@sandbox
@pytest.mark.heavy
def test_the_time_shift_moves_a_strategy_by_whole_sessions(developer, monkeypatch, capsys):
    inst = developer
    monkeypatch.setattr(strategies, "time_shift", partial(time_shift, count=4))
    monkeypatch.setattr(strategy_shift, "time_shift", partial(time_shift, count=4))
    rid = start_run(inst, open_storage(inst), "developer", "intraday")["id"]
    refused = tools.run_research_backtest(inst, rid, {"code": CODE, "time_shift": True})
    assert "unknown input field(s): time_shift" in refused["rejection"]["message"] and refused["trials"] == 0
    end_run(inst, rid)
    set_config(inst, "research", backtest_time_shift=True)
    try:
        rid = start_run(inst, open_storage(inst), "developer", "intraday")["id"]
    finally:
        set_config(inst, "research", backtest_time_shift=False)
    session = ToolSession(inst, rid)
    result = call(session, "run_research_backtest", code=CODE, time_shift=True)
    found, trial = result["time_shift"], Ledger(inst.ledger_dir).trials(rid)[-1]
    assert result["trials_counted"] == trial["trials"] == 1 and trial["time_shift_seconds"] > 0
    (row,) = found["delayed"]
    assert row["late"] == "all signals" and row["versions"] == 4 and abs(row["left"]) < 0.3 < 1 < 10 * found["own"] and found["what_it_does_not_say"] == CAVEATS
    first = open_run(inst, rid).market.clock["session"][result["measured_from"]["bar"]:]
    assert found["sessions"] == pytest.approx(0.75 * len(np.unique(first)), abs=2) and found["measured_to"] == "2022-12-30" and "sessions late" in found["note"]
    sid = call(session, "submit_strategy", code=CODE, title="Pulse late", description="Test", rationale="Test")["strategy_id"]
    assert "time_shift" not in json.dumps(call(session, "search_ledger", id=sid))
    end_run(inst, rid)
    # the owner's command runs it again on a new copy, and finds the same
    assert main(["strategies", "shift", "--strategy", sid, "--instance", str(inst.path)]) == 0
    page, (kept,) = capsys.readouterr().out, Ledger(inst.ledger_dir).time_shifts(sid)
    assert section(kept) == found and kept["interval"] == "5m"
    assert "sessions, at the same time of day, in each row" in page and "beyond its own mix by time of day" in page and CAVEATS in page


@sandbox
@pytest.mark.heavy
def test_scripted_empty_signal_decline_and_admission(developer):
    inst = developer
    rid = start_run(inst, open_storage(inst), "developer", "intraday")["id"]
    session = ToolSession(inst, rid)
    empty = CODE.replace("0001", "0002").replace("FABLE-01", "FABLE-02")
    assert call(session, "search_ledger", id="sig-0002")["item"]["confirmation"]["status"] == "confirmed"
    code = empty.replace('["close-7", "close-2"]', '"every"')
    refused = tools.run_research_backtest(inst, rid, {"code": code, "grid": {"size": [i / 10 for i in range(9)]}})
    assert refused["trials"] == 0 and refused["rejection"]["check"] == "simulation_limit"
    assert "grid points fit" in refused["rejection"]["message"]
    assert "times per session fit" in refused["rejection"]["message"]
    bad = tools.check_constraints(inst, rid, {"code": CODE.replace("DECISIONS", "MISSING")})
    assert bad["rejection"]["check"] == "schedule" and bad["trials"] == 0
    wrong = call(session, "check_constraints", code=empty.replace("FABLE-02", "FABLE-01"))
    assert not wrong["permitted"] and wrong["breach"]["rule"] == "fund_not_named_by_signals"
    broken = tools.run_research_backtest(inst, rid, {"code": empty.replace("close-2", "close-1"),
                                                    "grid": {"size": [.5, 1]}})
    assert broken["rejection"]["check"] == "constraints" and broken["trials"] == 2
    result = call(session, "run_research_backtest", code=empty)
    assert result["outlook"]["edge"]["annual_edge"] < .02
    assert result["walk_forward"]["chained"]["sharpe"] < 1
    assert call(session, "decline", signal_ids=["sig-0002"], reasons="No edge", tried="Activity")["trials"] == 4
    assert tools.check_constraints(inst, rid, {"code": empty})["rejection"]["check"] == "closed"
    end_run(inst, rid)


@sandbox
def test_strategy_test_prices_never_cross_the_cut(research_instance):
    inst = research_instance
    blocks = dict(discovery_start="2024-01-03", signal_test_start="2024-01-10", strategy_test_start="2024-01-19",
                  walk_forward_train_sessions=6, walk_forward_test_sessions=5)
    bars, daily, splits, dividends = make_market({"A": Fund()}, date(2024, 1, 2), date(2024, 1, 26), 13)
    set_config(inst, "research", strategy_funds_from_signals=False)
    code = '''PARAMS = {}
DECISIONS = ["open+1"]
def decide(data, state, params):
    return {"A": 1} if not state.shares["A"] else None
'''
    answers = []
    for factor in (1, 100):
        mask = bars.date >= date(2024, 1, 19)
        bars.loc[mask, ["open", "close", "low", "high", "vwap"]] *= factor
        write_market(inst, bars, daily, splits, dividends, blocks=blocks)
        rid = start_run(inst, open_storage(inst), "developer", "intraday")["id"]
        ctx = open_run(inst, rid)
        assert ctx.table("bars_5m").date.max() == date(2024, 1, 18)
        assert ctx.market.label(0) == "2024-01-03 09:35"
        assert ctx.market.label(len(ctx.market) - 1) == "2024-01-18 16:00"
        session = ToolSession(inst, rid)
        answers.append([call(session, "list_universe"), call(session, "check_constraints", code=code),
                        call(session, "run_research_backtest", code=code),
                        call(session, "explore", code='def explore(data):\n    return {"last": data.price("A")}')])
        end_run(inst, rid)
    assert answers[0] == answers[1]


def test_intraday_cash_rate_at_open_only_knows_completed_sessions():
    first, last = date(2024, 1, 2), date(2024, 1, 5)
    prices = [(100, 100)] * 78 + [(110, 110)] * 78 + [(99, 99)] * 78 + [(200, 200)] * 78
    m = market(first, last, prices).market
    assert cash_returns(m, "A", 0) == pytest.approx([0, 0, .1, -.1])


def test_unconfirmed_wrong_track_and_later_signals_are_unreadable(research_instance):
    inst = research_instance
    blocks = dict(discovery_start="2024-01-02", signal_test_start="2024-01-10", strategy_test_start="2024-01-19")
    write_market(inst, *make_market({"A": Fund()}, date(2024, 1, 2), date(2024, 1, 18), 12), blocks=blocks)
    set_config(inst, "research", finder_unseen_bars=0)
    ledger = Ledger(inst.ledger_dir)
    for store, last, bounds in (("curated", "2024-01-18", [.1, .3]), ("intraday", "2024-01-19", [.1, .3]),
                                ("intraday", "2024-01-18", [-.1, .3])):
        ledger.write_signal({"store": store, "seen_through": "2024-01-09", "status": "registered",
                             "measurements": {"rank_correlation": .2},
                             "unseen": {"last_day": last, "measurements": {"rank_correlation_range_90": bounds}}},
                            'def signal(data):\n    return data.series("A")')
    rid = start_run(inst, open_storage(inst), "developer", "intraday")["id"]
    listed = tools.search_ledger(inst, rid)["result"]
    assert listed["signals"]["rows"] == {} and listed["counts"]["signals"] == 0 and "left_out" not in listed
    for sid in ["sig-0001", "sig-0002", "sig-0003"]:
        for name, args in [
            ("search_ledger", {"id": sid}),
            ("explore", {"code": f'def explore(data):\n    return {{"n": data.signal("{sid}").count()}}'}),
            ("chart", {"code": f'def chart(data):\n    return {{"x": data.signal("{sid}")}}'}),
            ("check_constraints", {"code": CODE.replace("sig-0001", sid)}),
            ("run_research_backtest", {"code": CODE.replace("sig-0001", sid)}),
            ("submit_strategy", {"code": CODE.replace("sig-0001", sid), "title": "T", "description": "D",
                                 "rationale": "R"}),
        ]:
            doc = tools.call_tool(inst, rid, name, args)
            assert doc["status"] == "rejected" and doc["trials"] == 0
            assert doc["rejection"]["check"] == ("id" if name == "search_ledger" else "signals")
    closed = tools.decline(inst, rid, {"signal_ids": [], "reasons": "No confirmed cards", "tried": "Read ledger"})
    assert closed["result"]["assignment"] == "closed"
    end_run(inst, rid)
