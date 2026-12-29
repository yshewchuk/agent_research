"""What an agent asks for: how it is recorded, what the owner sees of it, and that no agent
ever learns of it. All data is made up."""
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pytest

from engine import tools
from engine.agents.toolserver import ToolSession, tool_definitions
from engine.cli import main
from engine.config import Instance
from engine.instance import init_instance
from engine.intraday_market import Fund, make_market, write_market
from engine.ledger import Ledger, LedgerError
from engine.runs import end_run, start_run
from engine.sandbox import lockdown
from engine.storage import open_storage
from engine.toolrequests import groups, listing, printable
from engine.tools import ROLE_TOOLS, TOOLS
from engine.tools.common import NOT_IN_THE_TRIAL_LOG
from engine.tools.records import MAX_REQUESTS, REQUEST_REPLY
from engine.tools.strategies import code_checksum
from tests.agentkit import make_instance, set_budget
from tests.stores import set_config

SUPPORT = lockdown.support()
needs_sandbox = pytest.mark.skipif(not SUPPORT["ok"], reason="sandbox unavailable: " + ", ".join(SUPPORT["missing"]))
ASK = {"need": "Tables with more than one header row.", "why": "To compare funds and periods in one view."}
ROLES = ("finder", "developer", "evaluator")

SIGNAL = 'def signal(data):\n    return data.series("AAA").pct_change()\n'
STRATEGY = '''PARAMS = {"size": 0.5}
SIGNALS = ["sig-0001"]
def decide(data, state, params):
    return {"AAA": params["size"]} if state.signal("sig-0001").iloc[-1] > 0 else {}
'''


def register(ledger, store="disguised", seen=5399, **extra):
    return ledger.write_signal(dict(store=store, seen_through=seen, title="Activity", predicts="Activity tomorrow",
                                    reason="Demand persists", status="registered", **extra), SIGNAL)["signal_id"]


def submit(ledger, store="disguised", seen=5399, code=STRATEGY):
    params, signals = {"size": 0.5}, ["sig-0001"]
    return ledger.write_strategy({
        "status": "submitted", "title": "Flow", "description": "Follow demand", "rationale": "It persists",
        "params": params, "signals": signals, "store": store, "seen_through": seen, "run": None,
        "checksum": code_checksum(code, params, signals)}, code)[0]["strategy_id"]


@pytest.fixture
def inst(tmp_path) -> Instance:
    inst = make_instance(tmp_path / "inst")
    set_config(inst, "research", walk_forward_train_bars=200, walk_forward_test_bars=100, walk_forward_gap=2)
    ledger = Ledger(inst.ledger_dir)
    register(ledger)
    submit(ledger)
    return inst


def start(inst, role="finder", store="disguised", assignment=None) -> str:
    return start_run(inst, open_storage(inst), role, store, assignment)["id"]


def requests_of(inst) -> list[dict]:
    return Ledger(inst.ledger_dir).tool_requests()


# ---------- the tool ----------

def test_every_role_is_offered_it_on_every_store_in_the_same_words():
    offered = [next(t for t in tool_definitions(role, store) if t.name == "request_tool")
               for role in ROLES for store in ("curated", "disguised", "intraday")]
    assert all(t == offered[0] for t in offered) and set(ROLE_TOOLS) == set(ROLES)
    assert offered[0].input_schema["required"] == ["need", "why"]
    for phrase in ("costs no trials", "after the assignment is closed", "will not appear in this session",
                   "does not close an assignment"):
        assert phrase in offered[0].description, phrase


@pytest.mark.parametrize("role, text, named", [
    ("finder", "Look here.\n", None),
    ("developer", "Work on sig-0001 and no other. sig-0001 is confirmed.\n", {"signals": ["sig-0001"], "strategy_id": None}),
    ("evaluator", "Review str-0001.\n", {"signals": [], "strategy_id": "str-0001"}),
    ("evaluator", "Review what awaits a verdict.\n", {"signals": [], "strategy_id": "str-0001"}),
    ("evaluator", "Review what reads sig-0001.\n", {"signals": ["sig-0001"], "strategy_id": "str-0001"}),
])
def test_a_request_is_recorded_with_what_the_owner_needs_to_place_it(inst, tmp_path, role, text, named):
    assignment = tmp_path / "job.md"
    assignment.write_text(text)
    rid = start(inst, role, assignment=assignment)
    doc = tools.request_tool(inst, rid, dict(ASK, title=" Wider tables "))
    assert doc == {"tool": "request_tool", "run": rid, "status": "ok", "trials": 0,
                   "result": {"request": REQUEST_REPLY}, "run_totals": {"calls": 0, "trials": 0}}
    request, = requests_of(inst)
    assert request.pop("time") and len(request["assignment"].pop("sha256")) == 64
    assert request == {
        "request_id": "req-0001", "run": rid, "role": role, "store": "disguised", "store_kind": "disguised",
        "seen_through": 5399, "assignment": {"file": "job.md"}, "title": "Wider tables", **ASK,
        "working_on": named and {"trial_id": None, "tool": None, **named}, "marks": [], "status": "open"}
    ledger = Ledger(inst.ledger_dir)
    assert ledger.trials(rid) == [] and ledger.commit_messages()[0] == f"tool request in {rid}"
    assert ledger._git("status", "--porcelain") == ""
    assert ledger.read_run(rid)["assignment_closed"] is None


@pytest.mark.parametrize("entry, expected", [
    (dict(tool="test_signal", code="x = 1\n"), {"signals": [], "strategy_id": None}),
    (dict(tool="register_signal", code="x = 1\n", signal_id="sig-0007"), {"signals": ["sig-0007"], "strategy_id": None}),
    (dict(tool="run_research_backtest", code="x = 1\n", signals=["sig-0001", "sig-0002"]),
     {"signals": ["sig-0001", "sig-0002"], "strategy_id": None}),
    (dict(tool="read_submission", strategy_id="str-0001"), {"signals": [], "strategy_id": "str-0001"}),
])
def test_it_names_the_signal_or_strategy_last_worked_on(inst, entry, expected):
    rid = start(inst, "developer")
    ledger = Ledger(inst.ledger_dir)
    ledger.append_trial(rid, dict(tool="check_constraints", status="ok", trials=1, signals=["sig-0009"]), "y = 2\n")
    code = entry.pop("code", None)
    newest = ledger.append_trial(rid, dict(entry, status="ok", trials=0), code)
    ledger.append_trial(rid, dict(tool="search_ledger", status="ok", trials=0))
    tools.request_tool(inst, rid, ASK)
    assert requests_of(inst)[0]["working_on"] == {"trial_id": newest["id"], "tool": entry["tool"], **expected}


@pytest.mark.parametrize("role", ROLES)
def test_it_answers_after_the_budget_is_used_up_and_the_assignment_closed_and_costs_nothing(inst, role):
    set_budget(inst, max_tool_calls=1, max_trials=1)
    rid = start(inst, role)
    session, ledger = ToolSession(inst, rid), Ledger(inst.ledger_dir)
    before = session.call("request_tool", ASK).document
    assert before["budget"] == {"calls_left": 1, "trials_left": 1}
    assert session.call("list_universe", {}).document["budget"]["calls_left"] == 0
    ledger.update_run(rid, "closed", assignment_closed={"by": "a test", "time": "now"})
    log, record = ledger.trials(rid), ledger.read_run(rid)
    after = session.call("request_tool", {"need": "Something else entirely", "why": "Another reason"}).document
    assert after["status"] == "ok" and after["result"] == before["result"] == {"request": REQUEST_REPLY}
    assert ledger.trials(rid) == log and ledger.read_run(rid) == record and len(requests_of(inst)) == 2
    end_run(inst, rid)
    with pytest.raises(Exception, match="has ended"):
        tools.request_tool(inst, rid, ASK)


@pytest.mark.parametrize("args, message", [
    ({"why": "w"}, "need is required and must be text"),
    ({"need": "n"}, "why is required and must be text"),
    (dict(ASK, need="x" * 4001), "need is longer than 4000 characters"),
    (dict(ASK, title=7), "title is optional, and must be text when given"),
    (dict(ASK, role="owner"), "unknown input field(s): role; this tool takes: need, why, title"),
    ([], "the tool's input must be a JSON object"),
])
def test_a_request_out_of_form_is_refused_and_leaves_nothing(inst, args, message):
    rid = start(inst)
    doc = tools.call_tool(inst, rid, "request_tool", args)
    assert doc["status"] == "rejected" and doc["rejection"]["message"] == message and "trial_id" not in doc
    assert requests_of(inst) == [] and Ledger(inst.ledger_dir).trials(rid) == []


def test_one_run_cannot_fill_the_ledger_even_with_calls_sent_together(inst):
    rid, ledger = start(inst), Ledger(inst.ledger_dir)
    for i in range(MAX_REQUESTS - 1):
        ledger.write_tool_request(dict(ASK, run=rid), MAX_REQUESTS)
    with ThreadPoolExecutor(3) as pool:
        docs = list(pool.map(lambda _: tools.request_tool(inst, rid, ASK), range(3)))
    assert sorted(d["status"] for d in docs) == ["ok", "rejected", "rejected"]
    refused = next(d for d in docs if d["status"] == "rejected")["rejection"]
    assert refused["check"] == "limit" and "final report" in refused["message"]
    assert tools.request_tool(inst, start(inst), ASK)["status"] == "ok"          # another run has its own count
    assert [r["request_id"] for r in requests_of(inst)] == [f"req-{i:04d}" for i in range(1, MAX_REQUESTS + 2)]


# ---------- no channel between agents ----------

def daily_calls():
    own = STRATEGY + "# another\n"                          # str-0001 has the first
    explore = {"code": 'def explore(data):\n    return data.frame().pct_change().corr().round(3)\n'}
    read = {"code": 'def explore(data):\n    return {"last": data.signal("sig-0001").iloc[-1]}\n'}
    chart = {"series": [{"symbol": "AAA"}, {"symbol": "BBB"}]}
    outcome = {"kind": "forward_return", "symbol": "BBB", "horizon": 5}
    return {
        "finder": [("list_universe", {}), ("search_ledger", {}), ("explore", explore), ("chart", chart),
                   ("test_signal", {"code": SIGNAL.replace("AAA", "CCC"), "outcome": outcome}),
                   ("register_signal", {"trial_id": "$last", "title": "T", "predicts": "p", "reason": "r"}),
                   ("correct_signal", {"signal_id": "sig-0002", "correction": "c"}),
                   ("search_ledger", {"id": "sig-0002"}), ("search_ledger", {"id": "str-0001"}),
                   ("report_nothing_found", {"summary": "s", "reasons": "r", "tried": "t"}), ("explore", explore)],
        "developer": [("list_universe", {}), ("search_ledger", {"id": "sig-0001"}), ("explore", read), ("chart", chart),
                      ("check_constraints", {"code": own}), ("run_research_backtest", {"code": own}),
                      ("submit_strategy", {"code": own, "title": "T", "description": "d", "rationale": "r"}),
                      ("search_ledger", {}), ("search_ledger", {"id": "str-0002"}),
                      ("decline", {"signal_ids": ["sig-0001"], "reasons": "r", "tried": "t"}), ("explore", read)],
        "evaluator": [("list_universe", {}), ("list_submissions", {}), ("read_submission", {"strategy_id": "str-0001"}),
                      ("nothing_to_evaluate", {}),
                      ("review_code", {"strategy_id": "str-0001", "finding": "reject", "category": "other", "evidence": [
                          {"source": "strategy", "quote": STRATEGY.splitlines()[0], "why": "made up"}]}),
                      ("evaluate", {"strategy_id": "str-0001"}), ("list_submissions", {})],
    }


def intraday_calls():
    """The same calls with a window for the horizon and a schedule in the strategies."""
    text = json.dumps({role: daily_calls()[role] for role in ("finder", "developer")})
    for old, new in (('"horizon": 5', '"window": "to_close"'), ("\\nSIGNALS", '\\nDECISIONS = [\\"open+6\\"]\\nSIGNALS')):
        assert old in text
        text = text.replace(old, new)
    return json.loads(text)


def intraday_instance(folder) -> Instance:
    inst = Instance(init_instance(folder, "research"))
    write_market(inst, *make_market({f: Fund() for f in ("AAA", "BBB", "CCC")}, date(2024, 1, 2), date(2024, 1, 26), 13),
                 blocks=dict(discovery_start="2024-01-03", signal_test_start="2024-01-10",
                             strategy_test_start="2024-01-19", walk_forward_train_sessions=6,
                             walk_forward_test_sessions=5))
    set_config(inst, "research", strategy_funds_from_signals=False, min_independent_windows=0)
    register(Ledger(inst.ledger_dir), "intraday", "2024-01-09", measurements={"rank_correlation": .2},
             outcome={"kind": "forward_return", "symbol": "AAA", "window": "to_close"},
             unseen={"last_day": "2024-01-18", "measurements": {"rank_correlation_range_90": [.1, .3]}})
    return inst


@needs_sandbox
@pytest.mark.parametrize("track", ["daily", "five-minute"])
def test_no_reply_of_any_tool_changes_with_what_agents_asked_for(tmp_path, request, track):
    """Two copies of one instance with the same open runs. In one, every run asks for something
    before each of its calls, runs of the other roles have asked before, and the owner has
    answered some. Every other tool must reply with the same bytes, budget and ids included."""
    if track == "daily":
        quiet, store, calls = request.getfixturevalue("inst"), "disguised", daily_calls()
    else:
        quiet, store, calls = intraday_instance(tmp_path / "made-up"), "intraday", intraday_calls()
    runs = {role: start(quiet, role, store) for role in calls}
    other = {role: start(quiet, role, store) for role in calls}
    # under the same name, since the server takes the instance's name out of every reply
    asking = Instance(shutil.copytree(quiet.path, tmp_path / "copy" / quiet.path.name))
    for rid in other.values():
        assert tools.request_tool(asking, rid, ASK)["status"] == "ok"
    Ledger(asking.ledger_dir).mark_tool_requests(["req-0001"], "built", "done")

    for role, steps in calls.items():
        assert {name for name, _ in steps} == set(ROLE_TOOLS[role]) - {"request_tool"}
        sessions, last = [ToolSession(i, runs[role]) for i in (quiet, asking)], None
        for name, args in steps:
            args = {k: last if v == "$last" else v for k, v in args.items()}
            assert sessions[1].call("request_tool", ASK).document["result"] == {"request": REQUEST_REPLY}
            replies = [s.call(name, args) for s in sessions]
            assert replies[0].text() == replies[1].text() and replies[0].image == replies[1].image, name
            assert "req-0" not in replies[1].text() and ASK["need"] not in replies[1].text()
            last = replies[0].document["trial_id"]
        done = {t["tool"] for t in Ledger(quiet.ledger_dir).trials(runs[role]) if t["status"] == "ok"}
        assert set(ROLE_TOOLS[role]) - done == {"request_tool"} | (       # each did its work; one had none to close
            {"nothing_to_evaluate"} if role == "evaluator" else set())
    assert not requests_of(quiet) and len(requests_of(asking)) == len(other) + sum(map(len, calls.values()))


def test_only_the_owner_can_read_or_answer_requests():
    names = [n for n in TOOLS if "request" in n]
    assert names == ["request_tool"] == [n for n in NOT_IN_THE_TRIAL_LOG if n in TOOLS]


# ---------- the owner's command ----------

def ask(ledger, need, *, title=None, role="finder", run="run-a", why="It would help."):
    return ledger.write_tool_request(dict(run=run, role=role, store="disguised", title=title, need=need, why=why,
                                          assignment={"file": "job.md"}, working_on=None), 50)["request_id"]


def shown(inst, capsys, *args) -> str:
    assert main(["tool-requests", "list", "--instance", str(inst.path), *args]) == 0
    return capsys.readouterr().out


def test_the_owner_sees_like_requests_together_and_open_ones_first(calibration_instance, capsys):
    inst = calibration_instance
    ledger = Ledger(inst.ledger_dir)
    assert shown(inst, capsys) == "No tool requests.\n"
    ask(ledger, "A table with a row for each fund does not fit in 400 cells. Let a table hold more cells.")
    ask(ledger, "Say which line of my function failed in the error message.", title="Clearer errors")
    ask(ledger, "Raise the limit of cells in a table, so that a row for each fund fits.", role="developer", run="run-b")
    ask(ledger, "Two charts side by side.", role="evaluator", run="run-c")
    files = {f.name: f.read_bytes() for f in (inst.ledger_dir / "tool_requests").iterdir()}

    command = ["tool-requests", "mark", "--instance", str(inst.path)]
    assert main([*command, "req-0001", "--as", "planned", "--note", "After the\nnext\x1b[2J release"]) == 0
    assert main([*command, "req-0002", "req-0002", "--as", "declined", "--note", "Already there"]) == 0
    capsys.readouterr()
    text = shown(inst, capsys)
    assert text.startswith("4 tool request(s): 2 open, 1 planned, 1 declined. ")
    order = [line.split()[:3] for line in text.splitlines() if line.startswith("req-")]
    assert order == [["req-0003", "open", "developer"], ["req-0001", "planned", "finder"],
                     ["req-0004", "open", "evaluator"], ["req-0002", "declined", "finder"]]
    assert "== 2 that look alike, from 2 run(s) ==\nreq-0003" in text
    for part in ("disguised  run-b", "assignment: job.md; working on: nothing yet", "    | title: Clearer errors",
                 "    | why: It would help.", ": After the next[2J release"):
        assert part in text, part
    assert "req-0002" not in shown(inst, capsys, "--open") and "req-0001" in shown(inst, capsys, "--open")

    # the requests are as they were written, and every answer is kept
    assert {n: (inst.ledger_dir / "tool_requests" / n).read_bytes() for n in files} == files
    assert main([*command, "req-0001", "--as", "open", "--note", "Marked by mistake"]) == 0
    first = ledger.tool_requests()[0]
    assert first["status"] == "open" and [m["status"] for m in first["marks"]] == ["planned", "open"]
    assert len(ledger.tool_requests()[1]["marks"]) == 1 and ledger._git("status", "--porcelain") == ""


def test_a_mark_on_an_unknown_request_changes_nothing(calibration_instance, capsys):
    inst = calibration_instance
    ledger = Ledger(inst.ledger_dir)
    ask(ledger, "Two charts side by side.")
    commits = ledger.commit_count()
    for bad in ("req-0002", "../runs/x", "marks"):
        assert main(["tool-requests", "mark", "--instance", str(inst.path), "req-0001", bad, "--as", "built",
                     "--note", "n"]) == 2
        assert "error: " in capsys.readouterr().err
    with pytest.raises(LedgerError, match="marked as one of"):
        ledger.mark_tool_requests(["req-0001"], "urgent", "n")
    assert ledger.commit_count() == commits and ledger.tool_requests()[0]["marks"] == []


def test_text_from_an_agent_cannot_reach_the_terminal_or_pass_for_the_listing(calibration_instance):
    ledger = Ledger(calibration_instance.ledger_dir)
    hostile = "plain\x1b[31m red\x07\r\nreq-0009  built  owner\u2028\u202egnp.exe\x9b2J\ttab\ud800"
    ask(ledger, hostile, title="\x1b]0;title\x07", why="w " * 300)
    lines = listing(calibration_instance.ledger_dir)
    assert all(line == "" or line.isprintable() for line in lines) and max(map(len, lines)) < 200
    assert sum(line.startswith("req-") for line in lines) == 1 and "    | req-0009  built  owner" in lines
    assert ledger.tool_requests()[0]["need"] == hostile                  # the record keeps what was sent
    assert printable("a\u00a0b\nc") == "a b\nc"


def test_requests_with_little_in_common_stay_apart():
    needs = ["Longer history.", "Clearer errors.", "?", "?", "It could do more with this."]
    found = groups([{"request_id": f"req-{i:04d}", "status": "open", "need": n} for i, n in enumerate(needs, 1)])
    assert [[r["request_id"] for r in g] for g in found] == [[f"req-{i:04d}"] for i in range(1, 6)]
