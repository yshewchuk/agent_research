"""What a session hears of its time (engine/agents/session_time.py), with a clock that the tests set."""
import json
import threading
import time

import anyio
import pytest
from mcp import Client

from engine.agents import toolserver
from engine.agents.launcher import run_agent
from engine.agents.session_time import CUT_OFF, LIMIT, TIME_FILE, SessionTime, begin, end
from engine.agents.settings import Budget, load_budget
from engine.agents.toolserver import ToolSession, build_server
from engine.ledger import Ledger
from engine.runs import start_run
from engine.storage import open_storage
from tests.agentkit import FINDER_TOOLS, make_instance, set_budget, use_stub
from tests.stores import set_config
from tests.test_tools_developer import TREND
from tests.test_toolserver import call, needs_sandbox

NOTHING = ("report_nothing_found", {"summary": "s", "reasons": "r"})
SLOW = "def explore(data):\n    while True:\n        pass\n"


@pytest.fixture
def inst(tmp_path):
    return make_instance(tmp_path / "inst")


class Clock:
    """A session's clock, in minutes since it began."""

    def __init__(self):
        self.minutes = 0.0

    def __call__(self) -> float:
        return 5000.0 + self.minutes * 60


def started(inst, role="finder", budget=Budget(max_minutes=100.0)) -> tuple[ToolSession, Clock]:
    run_id, clock = start_run(inst, open_storage(inst), role, "disguised")["id"], Clock()
    folder = inst.reports_dir / "runs" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    begin(folder, clock(), budget)
    return again(inst, run_id, clock), clock


def again(inst, run_id, clock) -> ToolSession:
    session = ToolSession(inst, run_id)
    session.time.clock = clock
    return session


def heard(session, name="search_ledger", args=None) -> dict:
    return session.call(name, args or {}).document["budget"]


@pytest.fixture
def slow_tools(monkeypatch):
    """Tools for new work that take as many minutes as they are told to, and log it."""
    def use(clock):
        real = toolserver.call_tool

        def call_tool(inst, run_id, name, args):
            if name not in toolserver.SPENDING_TOOLS:
                return real(inst, run_id, name, args)
            clock.minutes += args["minutes"]
            Ledger(inst.ledger_dir).append_trial(run_id, {"tool": name, "status": "ok", "trials": 1, "seconds": args["minutes"] * 60.0})
            return {"tool": name, "run": run_id, "status": "ok", "trials": 1, "result": {}}
        monkeypatch.setattr(toolserver, "call_tool", call_tool)
    return use


# ---------- what a reply says ----------

@pytest.mark.parametrize("role, quarter, tenth", [
    ("finder", "register what has held up so far with register_signal", "report that nothing did with report_nothing_found"),
    ("developer", "hand in the best version you have so far with submit_strategy", "submit the best version you have backtested with submit_strategy"),
    ("evaluator", "bring the submission you are on to its evaluation", "name the submissions that remain unfinished")])
def test_each_notice_comes_once_and_in_time(inst, role, quarter, tenth):
    session, clock = started(inst, role)
    said = {}
    for minute in (0, 30, 49, 50, 51, 60, 74.5, 75, 76, 89, 90, 91, 99.5):
        clock.minutes = minute
        budget = heard(session, "list_universe")
        assert budget["minutes_left"] == -(-(100 - minute) // 1) and "note" not in budget
        if "time_note" in budget:
            said[minute] = budget["time_note"]
    assert list(said) == [50, 75, 90]
    assert said[50] == "About 50 of this session's 100 minutes are left."
    assert said[75].startswith("About 25 of this session's 100 minutes are left. What is not ") and quarter in said[75]
    assert said[90].startswith("About 10 of this session's 100 minutes are left. If ") and tenth in said[90]


def test_a_failed_call_says_the_minutes_too_and_a_server_without_a_session_says_nothing_of_time(inst):
    session, clock = started(inst)
    clock.minutes = 40.5
    assert heard(session, "no_such_tool")["minutes_left"] == 60
    alone = ToolSession(inst, start_run(inst, open_storage(inst), "finder", "disguised")["id"])
    assert alone.time is None and set(heard(alone)) == {"calls_left", "trials_left"}


def test_the_slowest_calls_are_named_and_a_long_one_goes_past_a_notice(inst, slow_tools):
    session, clock = started(inst, "developer")
    slow_tools(clock)
    assert "time_note" not in heard(session, "check_constraints", {"minutes": 3})
    assert "time_note" not in heard(session, "run_research_backtest", {"minutes": 12})
    assert "time_note" not in heard(session, "explore", {"minutes": 1.2})
    clock.minutes = 50
    assert heard(session)["time_note"] == ("About 50 of this session's 100 minutes are left. Your slowest calls so far: "
                                           "run_research_backtest took 12 minutes, check_constraints took 3 minutes.")
    # from 50 minutes left to 9: the notice at a quarter is not made up for afterwards
    long = heard(session, "run_research_backtest", {"minutes": 41})["time_note"]
    assert long.startswith("About 9 of this session's 100 minutes are left. If you have not handed in yet, do it now")
    assert long.endswith(" Another run_research_backtest like your slowest so far, which took 41 minutes, may not finish in the time left.")
    assert "time_note" not in heard(session)
    assert [n["notice"] for n in end(session.time.file.parent)["time"]["notices"]] == ["half", "tenth"]


def test_a_call_that_may_not_fit_again_is_named_after_each_such_call(inst, slow_tools):
    session, clock = started(inst)
    slow_tools(clock)
    heard(session, "test_signal", {"minutes": 20})
    clock.minutes = 79
    heard(session)                                                    # the notice at a quarter
    assert "time_note" not in heard(session, "chart", {"minutes": 0.5})
    for _ in range(2):
        assert heard(session, "test_signal", {"minutes": 1})["time_note"] == (
            "Another test_signal like your slowest so far, which took 20 minutes, may not finish in the time left.")
    assert "time_note" not in heard(session)                          # and not after a call that only reads


def test_short_calls_and_used_up_trials(inst, slow_tools):
    set_budget(inst, max_trials=1)
    session, clock = started(inst)
    slow_tools(clock)
    heard(session, "chart", {"minutes": 0.5})
    clock.minutes = 50
    budget = heard(session)
    assert budget["time_note"] == "About 50 of this session's 100 minutes are left. None of your calls so far took longer than a minute."
    assert "used up (trials)" in budget["note"]


def test_nothing_more_is_said_once_the_assignment_is_closed(inst):
    session, clock = started(inst)
    clock.minutes = 80
    assert "time_note" not in heard(session, *NOTHING)
    clock.minutes = 95
    assert "time_note" not in heard(session)


# ---------- the last stretch ----------

@pytest.mark.parametrize("role, closed, open_tools", [
    ("finder", ("explore", "chart", "test_signal"), ("list_universe", "search_ledger", "register_signal", "request_tool", "report_nothing_found")),
    ("developer", ("explore", "chart", "check_constraints", "run_research_backtest"),
     ("list_universe", "search_ledger", "submit_strategy", "request_tool", "decline")),
    ("evaluator", ("evaluate",), ("list_universe", "list_submissions", "request_tool", "nothing_to_evaluate"))])
def test_the_tools_for_new_work_close_and_the_others_answer(inst, role, closed, open_tools):
    session, clock = started(inst, role)
    clock.minutes = 100.2
    for name in closed:
        doc = session.call(name, {}).document
        assert doc["status"] == "rejected" and doc["rejection"]["check"] == "budget", name
        message = doc["rejection"]["message"]
        assert message.startswith("This session's time for new work is over, so ") and message.endswith("The session stops in about 15 minutes.")
        assert doc["budget"]["minutes_left"] == 0 and doc["budget"]["note"] == message and "time_note" not in doc["budget"]
    for name in open_tools:
        doc = session.call(name, {}).document
        assert (doc.get("rejection") or {}).get("check") != "budget", name
    clock.minutes = 114.5
    assert heard(session, "list_universe")["note"].endswith("The session stops very soon.")
    assert all(t["rejection"]["check"] == "budget" and not t["code_ran"] for t in Ledger(inst.ledger_dir).trials(session.run_id)
               if t["tool"] in closed)


@needs_sandbox
def test_a_strategy_is_submitted_in_the_last_stretch(inst):
    set_config(inst, "research", walk_forward_train_bars=200, walk_forward_test_bars=100, walk_forward_gap=2)
    session, clock = started(inst, "developer")
    backtest = session.call("run_research_backtest", {"code": TREND}).document
    assert backtest["status"] == "ok", backtest
    clock.minutes = 101
    done = session.call("submit_strategy", {"code": TREND, "title": "t", "description": "d", "rationale": "r"}).document
    assert done["status"] == "ok", done
    kept, = end(session.time.file.parent)["time"]["handed_in"]
    assert (kept["tool"], kept["after"], kept["minutes_left"]) == ("submit_strategy", LIMIT, 0)


@pytest.mark.parametrize("minute, after", [(10, None), (55, "half"), (80, "quarter"), (95, "tenth"), (105, LIMIT)])
def test_the_record_says_after_which_notice_something_was_handed_in(inst, minute, after):
    session, clock = started(inst)
    clock.minutes = minute
    heard(session)
    heard(session, *NOTHING)
    kept = end(session.time.file.parent)["time"]
    assert [(h["tool"], h["after"]) for h in kept["handed_in"]] == [("report_nothing_found", after)]
    assert [n["notice"] for n in kept["notices"]] == ([after] if after in ("half", "quarter", "tenth") else [])
    assert not session.time.file.exists() and end(session.time.file.parent) == {}


def test_a_server_started_again_keeps_the_time_and_the_notices(inst):
    session, clock = started(inst)
    clock.minutes = 60
    assert "time_note" in heard(session)
    session = again(inst, session.run_id, clock)
    assert (budget := heard(session))["minutes_left"] == 40 and "time_note" not in budget
    clock.minutes = 100
    assert again(inst, session.run_id, clock).call("explore", {}).document["rejection"]["check"] == "budget"


def test_only_the_tools_for_new_work_are_cut_off_and_never_an_evaluation(inst):
    session, clock = started(inst, "evaluator")
    assert session.time_for("evaluate") is None and session.time_for("list_universe") is None
    session, clock = started(inst)
    clock.minutes = 99
    assert session.time_for("explore") == 60 and session.time_for("register_signal") is None


def test_a_call_under_way_when_the_time_is_up_is_answered_at_once(inst, monkeypatch):
    session, clock = started(inst, "developer")
    real, go_on, done = toolserver.call_tool, threading.Event(), threading.Event()

    def call_tool(inst, run_id, name, args):
        if name != "run_research_backtest":
            return real(inst, run_id, name, args)
        go_on.wait(30)
        Ledger(inst.ledger_dir).append_trial(run_id, {"tool": name, "status": "ok", "trials": 1, "seconds": 60.0})
        done.set()
        return {"tool": name, "run": run_id, "status": "ok", "trials": 1, "result": {}}

    monkeypatch.setattr(toolserver, "call_tool", call_tool)
    clock.minutes = 100 - 0.3 / 60                                     # 0.3 seconds before the end

    async def work():
        async with Client(build_server(session)) as client:
            doc, result = await call(client, "run_research_backtest", {"code": "x"})
            clock.minutes = 100.5
            return doc, result.is_error, (await call(client, "search_ledger"))[0]

    doc, failed, after = anyio.run(work)
    go_on.set()
    assert doc["status"] == "rejected" and doc["rejection"]["check"] == "budget" and doc["trials"] == 0 and not failed
    assert doc["rejection"]["message"].startswith(CUT_OFF + "This session's time for new work is over") and session.cut_off
    assert after["status"] == "ok" and after["budget"]["minutes_left"] == 0
    assert done.wait(5)                                                # its work went on, and is on record
    assert [t["status"] for t in Ledger(inst.ledger_dir).trials(session.run_id) if t["tool"] == "run_research_backtest"] == ["rejected", "ok"]


# ---------- the launcher ----------

@needs_sandbox
def test_a_session_hands_in_after_a_call_that_took_too_long(inst, tmp_path):
    """The whole way, by the clock on the wall: code that would run for half a minute, in a session of six seconds."""
    use_stub(inst, tmp_path / "stub", {"mode": "tools", "calls": [["list_universe", {}], ["explore", {"code": SLOW}], list(NOTHING)]}, tmp_path / "work")
    set_budget(inst, max_minutes=0.1, minutes_to_hand_in=1)
    summary = run_agent(inst, "finder", "disguised", "finder_open.md", say=lambda text: None)
    assert summary["ended"] == "finished" and summary["nothing_found_reported"] and 5 < summary["wall_seconds"] < 25
    assert [(h["tool"], h["after"]) for h in summary["time"]["handed_in"]] == [("report_nothing_found", LIMIT)]
    assert summary["budget"]["max_minutes"] == 0.1 and summary["budget"]["minutes_to_hand_in"] == 1
    assert "time for new work is over" in Ledger(inst.ledger_dir).trials(summary["run"])[1]["rejection"]["message"]
    folder = inst.reports_dir / "runs" / summary["run"]
    assert not (folder / TIME_FILE).exists() and json.loads((folder / "agent_summary.json").read_text())["time"] == summary["time"]


@pytest.mark.parametrize("more, detail", [(0.03, "its limit of 0.02 minutes and the 0.03 more to hand in and was stopped"),
                                          (0, "its limit of 0.02 minutes and was stopped")])
def test_the_session_is_stopped_after_the_last_stretch(inst, tmp_path, more, detail):
    use_stub(inst, tmp_path / "stub", {"mode": "fake", "tools": FINDER_TOOLS, "then": "hang"}, tmp_path / "work")
    set_budget(inst, max_minutes=0.02, minutes_to_hand_in=more)
    begun = time.monotonic()
    summary = run_agent(inst, "finder", "disguised", "finder_open.md", say=lambda text: None)
    assert summary["ended"] == "time_limit" and summary["detail"].endswith(detail)
    assert time.monotonic() - begun > (0.02 + more) * 60 and summary["time"] == {"notices": [], "handed_in": []}


def test_an_instance_without_the_line_gets_fifteen_minutes(inst):
    budgets = inst.load_config("budgets")
    assert budgets["per_run"].pop("minutes_to_hand_in") == 15
    (inst.config_dir / "budgets.yaml").write_text(json.dumps(budgets))
    assert load_budget(inst).minutes_to_hand_in == 15 and load_budget(inst).session_minutes == 105
    set_budget(inst, minutes_to_hand_in=0)
    assert load_budget(inst).session_minutes == 90
