"""Whether a strategy keeps to the rules when an order now and then is not filled, before it is handed in (engine/gates/missed_orders.py and
engine/tools/missed_orders.py). Made-up markets only."""
import dataclasses
import json
from datetime import date

import pytest

from engine import tools
from engine.agents.toolserver import tool_definitions
from engine.gates import default_settings
from engine.gates.core import Replays, Subject, Timing, _Run
from engine.gates.missed_orders import CODE_FAILED, break_off, strategy_of
from engine.gates.settings import for_sessions
from engine.intraday_market import Fund, make_market, write_market
from engine.ledger import Ledger
from engine.runner import RunnerError, StrategyError
from engine.runs import open_run, start_run
from engine.sandbox import lockdown
from engine.sim.accounting import build_inputs
from engine.sim.decisions import trusted_factory
from engine.sim.funds import FundRecord
from engine.sim.schedule import read_schedule
from engine.storage import open_storage
from engine.tools import missed_orders
from engine.tools.common import Rejected
from tests.agentkit import make_instance
from tests.stores import set_config
from tests.synth import random_walk, two_fund_market
from tests.test_sim_intraday import make_simple_5m

SUPPORT = lockdown.support()
sandbox = pytest.mark.skipif(not SUPPORT["ok"], reason="needs the sandbox: " + "; ".join(SUPPORT["missing"]))

# sells everything every few days, and the day after adds a new weight to whatever it still holds
ADDS = '''PARAMS = {"every": 20, "funds": 2, "weight": 0.6}


def decide(data, state, params):
    turn, phase = divmod(len(data.days), params["every"])
    if phase == 0:
        return {}
    if phase != 1:
        return None
    target = {fund: weight for fund, weight in state.weights.items() if weight}
    target["AAA" if turn % params["funds"] else "BBB"] = params["weight"]
    return target
'''
# the same trades, with a whole set of targets each time
WHOLE = ADDS.replace('    target = {fund: weight for fund, weight in state.weights.items() if weight}\n', '    target = {}\n')
# and the same twice a day on five-minute bars: out before the close, in again the next morning
ADDS_5M = '''PARAMS = {"morning": 2, "funds": 2, "weight": 0.6}
DECISIONS = ["open+2", "close-4"]


def decide(data, state, params):
    clock = data.clock()
    if clock.bars_since_open.iloc[-1] > params["morning"]:
        return {}
    target = {fund: weight for fund, weight in state.weights.items() if weight}
    target["AAA" if clock.session.nunique() % params["funds"] else "BBB"] = params["weight"]
    return target
'''
WHOLE_5M = ADDS_5M.replace('    target = {fund: weight for fund, weight in state.weights.items() if weight}\n', '    target = {}\n')
FORM = {"title": "Turns", "description": "takes turns", "rationale": "made up"}


def daily(n=400):
    return build_inputs(*two_fund_market(n), costs={"spread_bps": 3, "slippage_bps": 1})


def five_minutes():
    first, last = date(2024, 1, 2), date(2024, 1, 26)
    walks = {name: random_walk(18 * 78, seed, vol=0.001) for name, seed in (("AAA", 1), ("BBB", 2))}
    bars, splits, dividends, clock = make_simple_5m(first, last, {name: [(c, c) for c in walk] for name, walk in walks.items()})
    return build_inputs(bars, splits, dividends, clock=clock, costs={"spread_bps": 1})


def asked(inputs, code, start=3, **more):
    """(the strategy as its replays take it, its source) on either track."""
    settings = default_settings()
    if inputs.market.clock is not None:
        settings, more = for_sessions(settings), {"timing": Timing(read_schedule(code), 1), **more}
    make_source, declared = trusted_factory(inputs.market, code)
    return strategy_of(declared, settings=settings, starting_cash=10_000, start=start, **more), make_source


def broken_off(inputs, code, count=20):
    strategy, make_source = asked(inputs, code)
    return [break_off(inputs, make_source, strategy, i) for i in range(count)]


# ---------- the replays ----------

@pytest.mark.parametrize("market, code", [(daily, ADDS), (five_minutes, ADDS_5M)])
def test_they_break_off_where_the_stress_checks_replays_do(market, code):
    """The same chance, seeds, first bar, times of decision and costs: each breaks off on the same bar, or not at all."""
    inputs = market()
    strategy, make_source = asked(inputs, code)
    subject = Subject(lambda params, _market: make_source(params), strategy.subject.declared, timing=strategy.subject.timing)
    gate = _Run(subject, inputs, strategy.settings, {}, 10_000, "AAA", limit=0, block=10, start=3)
    theirs = [Replays(gate)(("missed", i))[0][1] for i in range(20)]
    found = broken_off(inputs, code)
    assert found == [(b["bar"], b["rule"], b["detail"]) if (b := numbers.get("breach")) else None for numbers in theirs]
    assert {f[1:] for f in found if f} == {("no_margin", "weights sum to more than 1")} and any(found)
    assert all(f or "annual_edge" in numbers for f, numbers in zip(found, theirs))


@pytest.mark.parametrize("market, code", [(daily, WHOLE), (five_minutes, WHOLE_5M)])
def test_a_strategy_that_sets_out_every_target_anew_never_breaks_off(market, code):
    assert broken_off(market(), code) == [None] * 20


def test_one_that_seldom_turns_breaks_off_in_some_of_them_only():
    found = broken_off(daily(), ADDS.replace('"every": 20', '"every": 120'))
    assert 0 < sum(f is not None for f in found) < 10


def test_the_chance_and_the_seed_are_those_of_the_settings():
    inputs = daily()
    strategy, make_source = asked(inputs, ADDS)
    never = {**strategy.settings, "stress": {**strategy.settings["stress"], "missed_order_probability": 0.0}}
    other = {**strategy.settings, "stress": {**strategy.settings["stress"], "seed": 7}}
    first = broken_off(inputs, ADDS, 8)
    assert [break_off(inputs, make_source, dataclasses.replace(strategy, settings=never), i) for i in range(8)] == [None] * 8
    assert [break_off(inputs, make_source, dataclasses.replace(strategy, settings=other), i) for i in range(8)] != first


def raising(error):
    class Source:
        def __init__(self, params):
            pass

        def decide(self, bar, holdings):
            if bar == 30:
                raise error
    return Source


def test_an_error_of_the_code_is_a_break_off_and_a_stop_of_the_machine_is_none():
    inputs = daily(60)
    strategy, _ = asked(inputs, ADDS)

    def found(kind, line, message="equity 10234.56"):
        return break_off(inputs, raising(StrategyError({"type": kind, "line": line, "message": message})), strategy, 0)

    assert found("TypeError", 12) == (30, CODE_FAILED, "the code raised TypeError on line 12")
    assert found("Equity10234", 12) == (30, CODE_FAILED, "the code raised an error on line 12")
    assert found("BadOutput", None) == (30, CODE_FAILED, "the code failed, or gave an answer that the engine does not accept")
    for error in (StrategyError({"type": "TimeLimit", "line": None, "message": "too slow"}), RunnerError("no sandbox")):
        with pytest.raises(type(error)):
            break_off(inputs, raising(error), strategy, 0)


def test_a_name_that_the_code_made_up_is_not_repeated():
    inputs = daily(60)
    strategy, _ = asked(inputs, ADDS)
    record = FundRecord(frozenset({"AAA"}))

    def found(decision, guarded):
        class Source:
            def decide(self, bar, holdings):
                return decision(holdings)
        return break_off(inputs, lambda params: record.guard(Source()) if guarded else Source(), strategy, 0)[1:]

    for guarded, rule in ((False, "unknown_fund"), (True, "fund_not_named_by_signals")):
        assert found(lambda h: {f"equity {h.equity}": 1}, guarded) == (rule, "a weight for a name that is no fund of this data")
        assert found(lambda h: {f"AAA' {h.equity}": 1}, guarded)[1] == "a weight for a name that is no fund of this data"
    assert found(lambda h: {"BBB": 1}, True) == ("fund_not_named_by_signals", "'BBB' is not named by the strategy's signals")


# ---------- the tools ----------

@pytest.fixture(scope="module")
def inst(tmp_path_factory):
    inst = make_instance(tmp_path_factory.mktemp("missed") / "inst")
    set_config(inst, "research", walk_forward_train_bars=200, walk_forward_test_bars=100, walk_forward_gap=2)
    return inst


@pytest.fixture(scope="module")
def five(tmp_path_factory):
    inst = make_instance(tmp_path_factory.mktemp("missed-5m") / "inst")
    blocks = dict(discovery_start="2024-01-02", signal_test_start="2024-01-10", strategy_test_start="2024-01-27",
                  walk_forward_train_sessions=8, walk_forward_test_sessions=5)
    write_market(inst, *make_market({"AAA": Fund(), "BBB": Fund()}, date(2024, 1, 2), date(2024, 1, 26), 13), blocks=blocks)
    return inst


def begin(inst, store="disguised"):
    return start_run(inst, open_storage(inst), "developer", store)["id"]


def backtested(inst, rid, code):
    doc = tools.run_research_backtest(inst, rid, {"code": code})
    assert doc["status"] == "ok", doc
    return doc


def handed_in(inst, rid, code):
    return tools.submit_strategy(inst, rid, {"code": code, **FORM})


@sandbox
@pytest.mark.parametrize("track, adds, whole", [("daily", ADDS, WHOLE), ("five", ADDS_5M, WHOLE_5M)])
def test_both_tools_say_so_and_the_same_code_is_recorded_the_second_time(track, adds, whole, request):
    inst = request.getfixturevalue("inst" if track == "daily" else "five")
    rid, ledger = begin(inst, "disguised" if track == "daily" else "intraday"), Ledger(inst.ledger_dir)
    checked = tools.check_constraints(inst, rid, {"code": adds})
    assert checked["status"] == "ok" and checked["trials"] == 1 and checked["result"]["permitted"] is True
    said = checked["result"]["missed_orders"]
    assert set(said) == {"ran", "broke_off", "not_run", "first", "note"} and said["ran"] == 8 and said["not_run"] == 0 < said["broke_off"]
    assert said["first"]["rule"] == "no_margin" and set(said["first"]) == {"day", "rule", "detail"} and "state.weights" in said["note"]
    fine = tools.check_constraints(inst, rid, {"code": whole})["result"]["missed_orders"]
    assert fine == {"ran": 8, "broke_off": 0, "not_run": 0, "first": None}

    backtested(inst, rid, adds)
    before, trials = ledger.strategies(), ledger.run_totals(rid)["trials"]
    refused = handed_in(inst, rid, adds)
    assert refused["status"] == "rejected" and refused["trials"] == 0 and refused["rejection"]["check"] == "missed_orders"
    message = refused["rejection"]["message"]
    assert set(refused["rejection"]) == {"check", "message"} and ledger.strategies() == before
    for part in (f"{said['broke_off']} of these runs broke off", f"{said['first']['day']}: no_margin: weights sum to more than 1",
                 "leaves the old position in place", "`state.weights` and `state.shares`", "hand it in again", "recorded as it is"):
        assert part in message, part
    log = ledger.trials(rid)[-1]
    assert log["code_ran"] is False and log["missed_orders"]["first"] == said["first"] and len(log["missed_orders"]["runs"]) == 8
    assert [set(row) for row in log["missed_orders"]["runs"]].count({"breach"}) == said["broke_off"] and log["missed_orders"]["seconds"] > 0

    again = handed_in(inst, rid, adds)
    assert again["status"] == "ok" and again["trials"] == 0 and len(ledger.strategies()) == len(before) + 1
    assert ledger.trials(rid)[-1]["missed_orders"] == {"told_in": refused["trial_id"]}
    assert handed_in(inst, rid, adds)["result"]["strategy_id"] == again["result"]["strategy_id"]       # as before for one on record
    assert "missed_orders" not in ledger.trials(rid)[-1] and ledger.run_totals(rid)["trials"] == trials

    backtested(inst, rid, whole)
    assert handed_in(inst, rid, whole)["status"] == "ok"
    assert ledger.trials(rid)[-1]["missed_orders"]["broke_off"] == 0
    # what later sessions can look up holds nothing of the replays
    later = begin(inst, "disguised" if track == "daily" else "intraday")
    for spec in ledger.strategies():
        item = json.dumps(tools.search_ledger(inst, later, {"id": spec["strategy_id"]})) + json.dumps({**spec, "development": None})
        assert "broke_off" not in item and "told_in" not in item


@sandbox
def test_without_a_finding_the_record_is_as_it_was(inst, monkeypatch):
    ledger, specs, replies = Ledger(inst.ledger_dir), [], []
    for weight, replays in ((0.5, True), (0.45, False)):           # one code would be one strategy, so they differ in a number
        code = WHOLE.replace("0.6", str(weight))
        if not replays:
            monkeypatch.setattr(missed_orders, "replayed", lambda *_: {"ran": 0, "broke_off": 0, "not_run": 0, "first": None})
        rid = begin(inst)
        tools.check_constraints(inst, rid, {"code": code})
        backtested(inst, rid, code)
        done = handed_in(inst, rid, code)
        specs.append(ledger.read_strategy(done["result"]["strategy_id"]))
        replies.append(done["result"])
    assert replies[0].keys() == replies[1].keys() and specs[0].keys() == specs[1].keys()
    assert specs[0]["trials"] == specs[1]["trials"] and "missed" not in json.dumps({**specs[0], "development": None})


LEAKS = '''PARAMS = {"every": 20, "funds": 2, "after": 2, "weight": 0.6}


def decide(data, state, params):
    turn, phase = divmod(len(data.days), params["every"])
    if phase == 0:
        return {}
    if phase == params["after"] and not any(state.shares.values()):
        raise ValueError(f"equity {state.equity:.6f}")
    return {"AAA" if turn % params["funds"] else "BBB": params["weight"]} if phase == 1 else None
'''


@sandbox
def test_no_figure_of_a_replay_is_told_or_kept(inst):
    """Its code raises an error with the worth of the account in it when a purchase was not filled, and never otherwise."""
    rid, ledger = begin(inst), Ledger(inst.ledger_dir)
    reply = tools.check_constraints(inst, rid, {"code": LEAKS})
    assert reply["result"]["permitted"] is True and reply["result"]["missed_orders"]["broke_off"] > 0
    backtested(inst, rid, LEAKS)
    refused = handed_in(inst, rid, LEAKS)
    assert "the code raised ValueError on line 9" in refused["rejection"]["message"]
    for doc in (reply["result"]["missed_orders"], refused["rejection"], *(t["missed_orders"] for t in ledger.trials(rid) if "missed_orders" in t)):
        text = json.dumps(doc)
        assert "equity" not in text and not any(word in text for word in ("return", "edge", "sharpe"))


@sandbox
def test_what_did_not_run_is_no_finding(inst, monkeypatch):
    rid, ledger, code = begin(inst), Ledger(inst.ledger_dir), ADDS.replace("0.6", "0.55")
    backtested(inst, rid, code)
    monkeypatch.setattr(missed_orders, "SECONDS", 0.0)
    said = tools.check_constraints(inst, rid, {"code": code})["result"]
    assert said["permitted"] is True
    assert said["missed_orders"] == {"ran": 0, "broke_off": 0, "not_run": 8, "first": None, "note": missed_orders.NOT_RUN}
    done = handed_in(inst, rid, code)                              # it would break off, had there been the time
    assert done["status"] == "ok" and "missed" not in json.dumps(done)
    assert {row["stopped"] for row in ledger.trials(rid)[-1]["missed_orders"]["runs"]} == {missed_orders.NO_TIME}


@sandbox
@pytest.mark.parametrize("what", ["the machine stops some", "no data", "no processes"])
def test_an_outage_or_a_stop_does_not_hold_a_hand_in_up(inst, monkeypatch, what):
    weight = {"the machine stops some": 0.51, "no data": 0.52, "no processes": 0.53}[what]
    rid, ledger, code = begin(inst), Ledger(inst.ledger_dir), WHOLE.replace("0.6", str(weight))
    backtested(inst, rid, code)
    if what == "the machine stops some":
        real = missed_orders.Processes.__call__

        def call(self, task, strategy, i):
            if i in (1, 6):
                raise RunnerError("an engine process that ran a simulation ended early")
            return real(self, task, strategy, i)
        monkeypatch.setattr(missed_orders.Processes, "__call__", call)
    elif what == "no data":
        from engine.tools import strategies
        monkeypatch.setattr(strategies, "account", lambda ctx: (_ for _ in ()).throw(OSError("the connection broke off")))
    else:
        monkeypatch.setattr(missed_orders, "Processes", lambda *_: (_ for _ in ()).throw(RunnerError("cannot start an engine process")))
    done = handed_in(inst, rid, code)
    assert done["status"] == "ok" and done["trials"] == 0
    found = ledger.trials(rid)[-1]["missed_orders"]
    assert found["not_run"] == (2 if what == "the machine stops some" else 8) == 8 - found["ran"] and found["broke_off"] == 0


@sandbox
def test_after_its_time_no_new_replay_starts_and_what_ran_counts(inst, monkeypatch):
    """One at a time here, and without processes of their own: the third finds the time used up."""
    runner = (inst.config_dir / "runner.yaml").read_text()
    clock, real = [0.0], missed_orders.break_off

    def slow(*given):
        clock[0] += 31.0
        return real(*given)

    monkeypatch.setattr(missed_orders, "break_off", slow)
    monkeypatch.setattr(missed_orders.time, "monotonic", lambda: clock[0])
    set_config(inst, "runner", parallel_simulations=1)
    try:
        ctx = open_run(inst, begin(inst))
        from engine.tools.strategies import account, prepared
        found = missed_orders.replayed(ctx, ADDS, lambda: (prepared(ctx, ADDS), *account(ctx)))
    finally:
        (inst.config_dir / "runner.yaml").write_text(runner)
    assert (found["ran"], found["not_run"], found["seconds"]) == (2, 6, 62.0) and ctx.code_ran is False
    assert [row.get("stopped") for row in found["runs"]][2:] == [missed_orders.NO_TIME] * 6


@sandbox
def test_what_the_ledger_would_refuse_is_refused_before_anything_runs(inst, monkeypatch):
    rid, code = begin(inst), ADDS.replace("0.6", "0.57")
    monkeypatch.setattr(missed_orders, "SECONDS", 0.0)
    backtested(inst, rid, code)
    assert handed_in(inst, rid, code)["status"] == "ok"
    monkeypatch.setattr(missed_orders, "replayed", lambda *_: pytest.fail("nothing has to run"))
    assert "already_submitted" in handed_in(inst, rid, code)["result"]
    assert tools.run_research_backtest(inst, rid, {"code": code, "claim": "lower_risk"})["status"] == "ok"
    other = tools.submit_strategy(inst, rid, {"code": code, "claim": "lower_risk", **FORM})
    assert other["rejection"]["check"] == "claim"


@sandbox
def test_what_the_replays_found_is_kept_when_the_ledger_refuses_after_them(inst, monkeypatch):
    def refuse(*_args, **_named):
        raise Rejected("closed", "another submission came first")

    rid, code = begin(inst), ADDS.replace("0.6", "0.58")
    backtested(inst, rid, code)
    monkeypatch.setattr(missed_orders, "SECONDS", 0.0)
    monkeypatch.setattr(Ledger, "write_strategy", refuse)
    assert handed_in(inst, rid, code)["rejection"]["check"] == "closed"
    assert Ledger(inst.ledger_dir).trials(rid)[-1]["missed_orders"]["not_run"] == missed_orders.REPLAYS


# ---------- the words ----------

@pytest.mark.parametrize("store", ["curated", "intraday"])
def test_both_tools_are_described_with_it_on_either_track_and_nothing_else_is(store):
    told = {t.name: t.description for t in tool_definitions("developer", store)}
    assert "`missed_orders` says whether it still keeps to the rules" in told["check_constraints"]
    assert "the same code again to have it recorded as it is" in told["submit_strategy"]
    assert not any("order now and then" in text for name, text in told.items() if name not in ("check_constraints", "submit_strategy"))
    for said in (told["submit_strategy"], missed_orders.WHY, missed_orders.NOT_RUN):           # nothing of how the later checks judge
        assert not any(word in said for word in ("20 ", "0.1", "fault", "strength", "stress"))
