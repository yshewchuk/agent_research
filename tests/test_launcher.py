"""The launcher, with a stub executable standing in for `claude`. Nothing here calls a model
or the network. The stub's tool calls are ones that run no submitted code, so these tests do
not need the runner's sandbox."""
import csv
import hashlib
import json
import os
import threading
import time

import pytest
import yaml

from engine import runs
from engine.agents import AgentError
from engine.agents import launcher as launcher_module
from engine.agents.launcher import ALLOWED_EXTRA_TOOLS, agent_environment, check_init, run_agent, without_pictures
from engine.agents.settings import load_agents_config
from engine.agents.toolserver import ToolSession
from engine.assignments import drawn_from
from engine.cli import main
from engine.config import ConfigError
from engine.instance import TEMPLATES
from engine.ledger import Ledger
from engine.runner import NotReady
from engine.storage import open_storage
from tests import agent_stub
from tests.agentkit import FINDER_TOOLS, MODEL, make_instance, set_budget, use_stub
from tests.stores import set_config

ALLOWED_ENVIRONMENT = {"PATH", "HOME", "LANG", "CLAUDE_CODE_DISABLE_AUTO_MEMORY", "CLAUDE_CODE_DISABLE_CLAUDE_MDS",
                       "CLAUDE_CODE_RETRY_WATCHDOG", "CLAUDE_CODE_MAX_RETRIES", "CLAUDE_CODE_RETRY_WATCHDOG_MAX_WAIT_MS",
                       "CLAUDE_CODE_RETRY_WATCHDOG_MAX_USAGE_LIMIT_WAIT_MS"}
SESSION = {"mode": "tools", "calls": [
    ["list_universe", {}],
    ["chart", {"series": [{"symbol": "AAA"}, {"symbol": "BBB"}], "rebase": True, "ratio": True}],
    ["report_nothing_found", {"summary": "nothing held up", "reasons": "a stub looked at one chart", "tried": "one chart"}],
], "final_text": "Final report: I charted two funds and registered nothing."}


@pytest.fixture
def inst(tmp_path):
    return make_instance(tmp_path / "inst")


@pytest.fixture
def work(tmp_path):
    return tmp_path / "agent-work"


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def gone(pid: int, within: float = 5.0) -> bool:
    end = time.monotonic() + within
    while alive(pid) and time.monotonic() < end:
        time.sleep(0.05)
    return not alive(pid)


def nothing_left(inst, work) -> bool:
    copies = [p for p in inst.cache_dir.iterdir() if p.name.startswith("workingcopy-")]
    return not copies and (not work.exists() or not any(work.iterdir()))


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# ---------- where a result comes from ----------

def test_the_record_keeps_the_choices_behind_a_drawn_text_and_how_the_session_ended(inst, work, tmp_path, monkeypatch):
    assert main(["draw-assignments", "--instance", str(inst.path), "--set", "finders_daily", "--store", "disguised",
                 "--sessions", "2", "--seed", "5"]) == 0
    use_stub(inst, tmp_path / "stub", SESSION, work)
    drawn = run_agent(inst, "finder", "disguised", "finders_daily_5_02.md")
    record = Ledger(inst.ledger_dir).read_run(drawn["run"])
    with open(inst.path / "assignments" / "finders_daily_5.csv", newline="") as f:
        listed = list(csv.DictReader(f))[1]
    assert record["round"] == {"set": "finders_daily", "list": "finders_daily_5.csv", "seed": 5,
                               "factors": {name: listed[name] or None for name in ("predict", "data", "how_far", "begin")}}
    assert record["assignment"]["text"].strip() == (inst.path / "assignments" / listed["file"]).read_text().strip()
    kept = record["session"]
    assert kept == {**{key: drawn.get(key) for key in ("ended", "detail", "lost_to_provider", "provider", "cost_usd", "credits", "turns", "role_file")},
                    "minutes": round(drawn["wall_seconds"] / 60, 1)}
    assert (kept["ended"], kept["provider"], kept["lost_to_provider"]) == ("finished", "claude", None) and kept["cost_usd"] and kept["turns"]
    assert record["totals"]["calls"] == drawn["tool_calls"]["total"] == 3 and record["assignment_closed"]["by"] == "report_nothing_found"
    head, modified = record["measured_with"]["engine_commit"], record["measured_with"]["engine_modified"]
    assert (head, modified) == runs.engine_commit()

    # a text from no round, and an engine without git
    monkeypatch.setattr(runs, "engine_commit", lambda: (None, None))
    other = Ledger(inst.ledger_dir).read_run(run_agent(inst, "finder", "disguised", "finder_open.md")["run"])
    assert "round" not in other and other["session"]["ended"] == "finished"
    assert (other["measured_with"]["engine_commit"], other["measured_with"]["engine_modified"]) == (None, None)


def test_a_run_started_by_hand_keeps_the_choices_too(inst, capsys):
    assert main(["draw-assignments", "--instance", str(inst.path), "--set", "finders_daily", "--store", "disguised", "--sessions", "2", "--seed", "5"]) == 0
    file = inst.path / "assignments" / "finders_daily_5_02.md"

    def started() -> dict:
        capsys.readouterr()
        assert main(["run", "start", "--instance", str(inst.path), "--role", "finder", "--store", "disguised", "--assignment", str(file)]) == 0
        return runs.end_run(inst, capsys.readouterr().out.strip())

    known = drawn_from(file, file.read_text())
    assert known["seed"] == 5 and started()["round"] == known
    file.write_text(file.read_text() + "One more thing.\n")
    assert "round" not in started()                                          # no longer the drawn text


def test_the_record_of_a_lost_session_says_so(inst, work, tmp_path, monkeypatch):
    use_stub(inst, tmp_path / "stub", {"mode": "fake", "tools": FINDER_TOOLS, "then": "exit"}, work)
    kept = Ledger(inst.ledger_dir).read_run(run_agent(inst, "finder", "disguised", "finder_open.md")["run"])
    assert kept["status"] == "closed" and kept["session"]["ended"] == "error" and kept["session"]["detail"] and kept["session"]["cost_usd"] is None

    # what a provider's session says of itself is kept as it is
    summary = {"ended": "error", "detail": "the service failed", "lost_to_provider": True, "provider": "codex", "cost_usd": None, "credits": 4.5,
               "turns": 7, "wall_seconds": 90.0, "role_file": {"file": "finder.md"}, "final_text": "left out"}
    assert launcher_module._for_record(summary) == {
        "ended": "error", "detail": "the service failed", "lost_to_provider": True, "provider": "codex", "cost_usd": None, "credits": 4.5,
        "turns": 7, "minutes": 1.5, "role_file": {"file": "finder.md"}}


def test_no_agent_is_shown_where_a_result_comes_from(inst):
    word = "zebra"
    about = {"set": word, "list": f"{word}.csv", "seed": 77123, "factors": {word: word}}
    storage = open_storage(inst)
    earlier = runs.start_run(inst, storage, "finder", "disguised", drawn=about)["id"]
    ToolSession(inst, earlier).call("report_nothing_found", {"summary": "s", "reasons": "r"})
    runs.end_run(inst, earlier, {"ended": word, "detail": word, "cost_usd": 77123})
    record = Ledger(inst.ledger_dir).read_run(earlier)
    assert record["round"] == about and record["session"]["ended"] == word and record["status"] == "closed"
    searches = [("search_ledger", args) for args in ({}, {"group": "nothing_found"}, {"id": "nf-0001"})]
    last = {"finder": ("report_nothing_found", {"summary": "s", "reasons": "r"}), "developer": ("decline", {"signal_ids": [], "reasons": "r"}),
            "evaluator": ("list_submissions", {})}
    for role, closing in last.items():
        session = ToolSession(inst, runs.start_run(inst, storage, role, "disguised", drawn=about)["id"])
        assert Ledger(inst.ledger_dir).read_run(session.run_id)["round"] == about
        calls = [("list_universe", {}), *searches, ("request_tool", {"need": "n", "why": "w"}), closing]
        replies = [session.call(name, args).text() for name, args in calls if name in session.tool_names]
        assert len(replies) > 1 and not [r for r in replies if word in r or "77123" in r], role
        runs.end_run(inst, session.run_id)


# ---------- a normal session ----------

def test_a_session_leaves_a_transcript_and_a_summary_and_no_working_copy(inst, work, tmp_path, monkeypatch):
    stub = use_stub(inst, tmp_path / "stub", SESSION, work)
    for name, value in (("SECRET_TOKEN", "parent-secret"), ("CLAUDECODE", "1"), ("CLAUDE_CODE_ENTRYPOINT", "cli"),
                        ("ANTHROPIC_API_KEY", "parent-key"), ("MASSIVE_API_KEY", "parent-data-key")):
        monkeypatch.setenv(name, value)
    said = []
    summary = run_agent(inst, "finder", "disguised", "finder_open.md", variant="a", max_turns=7, say=said.append)

    run_id = summary["run"]
    assert summary["ended"] == "finished" and summary["detail"] == "" and summary["exit_status"] == 0
    assert summary["model"] == MODEL and summary["session"]["model"] == MODEL and summary["variant"] == "a"
    assert summary["turns"] == 4 and summary["cost_usd"] == 0.0123 and summary["usage"]["output_tokens"] == 20
    assert summary["permission_denials"] == [] and summary["max_turns"] == 7 and summary["wall_seconds"] > 0
    assert summary["final_text"] == SESSION["final_text"]
    assert summary["tool_calls"]["total"] == 3 and summary["trials"] == 1
    assert summary["tool_calls"]["by_tool"] == {
        "list_universe": {"calls": 1, "ok": 1, "rejected": 0, "error": 0, "trials": 0},
        "chart": {"calls": 1, "ok": 1, "rejected": 0, "error": 0, "trials": 1},
        "report_nothing_found": {"calls": 1, "ok": 1, "rejected": 0, "error": 0, "trials": 0}}
    assert summary["stream"]["tool_uses"] == {f"mcp__research__{name}": 1 for name, _ in SESSION["calls"]}
    assert summary["signals_registered"] == [] and summary["nothing_found_reported"] is True
    assert summary["budget"]["calls_left"] == 397 and summary["budget"]["trials_left"] == 299
    assert summary["pictures_seen"] == 1 and summary["session"]["tools"] == FINDER_TOOLS
    assert summary["run_ended"] is True and summary["work_dir_removed"] is True and summary["work_dir_left_behind"] == []

    # the texts the agent was given, by checksum: the template role text and the assignment with its method
    role_text = (TEMPLATES / "roles" / "finder.md").read_text()
    assignment = (TEMPLATES / "assignments" / "finder_open.md").read_text()
    method = (TEMPLATES / "assignments" / "finder_method_a.md").read_text()
    assert summary["role_file"] == {"file": "finder.md", "sha256": sha(role_text), "from_templates": False}
    assert summary["assignment"]["sha256"] == sha(assignment) and summary["assignment"]["method_file"] == "finder_method_a.md"

    # the records, in the instance and nowhere else
    folder = inst.reports_dir / "runs" / run_id
    assert summary["summary_file"] == str(folder / "agent_summary.json")
    on_disk = json.loads((folder / "agent_summary.json").read_text())
    assert on_disk["ended"] == "finished" and on_disk["run"] == run_id and on_disk["final_text"] == summary["final_text"]
    events = [json.loads(line) for line in (folder / "transcript.jsonl").read_text().splitlines()]
    assert [e["type"] for e in events] == ["system", "assistant", "user", "assistant", "user", "assistant", "user",
                                           "assistant", "result"]
    assert events[0]["subtype"] == "init" and events[-1]["num_turns"] == 4
    picture = events[4]["message"]["content"][0]["content"][1]["source"]
    assert picture["data"] == "[picture data left out]" and picture["data_length"] > 1000
    assert events[4]["tool_use_result"]["content"][1]["source"] == picture       # the stream's second copy, also left out
    chart = next((folder / "charts").glob("chart-*.png"))
    assert picture["data_sha256"] == hashlib.sha256(chart.read_bytes()).hexdigest()
    assert (folder / "transcript.jsonl").stat().st_size < 60_000 and (folder / "transcript.jsonl").stat().st_mode & 0o077 == 0

    # the run is ended and its record holds exactly what the agent was told
    record = Ledger(inst.ledger_dir).read_run(run_id)
    assert record["status"] == "closed" and record["totals"]["calls"] == 3
    assert record["model"] == summary["model"] and record["effort"] == summary["effort"] == "medium"
    assert record["assignment"]["text"] == assignment.strip() + "\n\n" + method.strip() + "\n"
    assert record["assignment"]["sha256"] == summary["assignment"]["prompt_sha256"]
    assert nothing_left(inst, work)

    # what the process was started with
    (seen,) = agent_stub.observed(stub)
    assert set(seen["env"]) == ALLOWED_ENVIRONMENT
    assert seen["env"]["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1" and seen["env"]["CLAUDE_CODE_DISABLE_CLAUDE_MDS"] == "1"
    assert seen["cwd_entries"] == [] and seen["stdin"] == ""
    assert os.path.dirname(seen["cwd"]) == str(work) and len(os.path.basename(seen["cwd"])) == 12
    assert str(inst.path) not in seen["cwd"] and not os.path.exists(seen["cwd"]) and not os.path.exists(seen["private_dir"])
    argv = seen["argv"]
    assert argv[0] == "-p" and argv[1] == record["assignment"]["text"]
    for flag, value in (("--tools", ""), ("--allowedTools", "mcp__research__*"), ("--permission-mode", "dontAsk"),
                        ("--setting-sources", "project"), ("--model", MODEL), ("--effort", "medium"), ("--max-turns", "7"),
                        ("--output-format", "stream-json")):
        assert argv[argv.index(flag) + 1] == value
    for flag in ("--strict-mcp-config", "--verbose", "--no-session-persistence"):
        assert flag in argv
    assert "--dangerously-skip-permissions" not in argv and "bypassPermissions" not in argv and "--max-budget-usd" not in argv
    assert seen["system_prompt"] == role_text
    server = seen["mcp_config"]["mcpServers"]
    assert list(server) == ["research"] and server["research"]["args"][1:] == [
        "engine.agents.toolserver", "--run", run_id, "--instance", str(inst.path)]
    assert set(server["research"]["env"]) == {"PATH", "HOME", "LANG"}
    assert any("finished" in line for line in said)


def test_a_call_refused_for_its_form_is_in_the_statuses_and_not_in_the_calls(inst, work, tmp_path):
    use_stub(inst, tmp_path / "stub", {**SESSION, "calls": [["explore", {}], *SESSION["calls"]]}, work)
    summary = run_agent(inst, "finder", "disguised", "finder_open.md", say=lambda text: None)
    by_tool = summary["tool_calls"]["by_tool"]
    assert by_tool["explore"] == {"calls": 0, "ok": 0, "rejected": 1, "error": 0, "trials": 0}
    assert summary["tool_calls"]["total"] == sum(t["calls"] for t in by_tool.values()) == 3


def test_the_agent_command_prints_where_the_records_are(inst, work, tmp_path, capsys):
    use_stub(inst, tmp_path / "stub", SESSION, work)
    set_budget(inst, max_usd=2.5)
    assert main(["agent", "run", "--instance", str(inst.path), "--role", "finder", "--store", "disguised",
                 "--assignment", "finder_open.md"]) == 0
    out = capsys.readouterr().out
    assert "finished" in out and "agent_summary.json" in out and "transcript.jsonl" in out
    (seen,) = agent_stub.observed(tmp_path / "stub")
    assert seen["argv"][seen["argv"].index("--max-budget-usd") + 1] == "2.5"
    assert seen["argv"][seen["argv"].index("--max-turns") + 1] == "150"           # the template's default


def test_an_api_key_comes_from_the_instance_and_never_from_the_launcher(inst, work, tmp_path, monkeypatch):
    stub = use_stub(inst, tmp_path / "stub", SESSION, work, auth="api_key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "parent-key")
    with pytest.raises(AgentError, match="ANTHROPIC_API_KEY is not set"):
        run_agent(inst, "finder", "disguised", "finder_open.md", say=lambda text: None)
    (inst.path / ".env").write_text("ANTHROPIC_API_KEY=" + "instance-key-not-real\n")
    inst._env = None
    summary = run_agent(inst, "finder", "disguised", "finder_open.md", say=lambda text: None)
    assert summary["ended"] == "finished"
    (seen,) = agent_stub.observed(stub)
    assert set(seen["env"]) == ALLOWED_ENVIRONMENT | {"ANTHROPIC_API_KEY"}
    assert seen["env"]["ANTHROPIC_API_KEY"] == "instance-key-not-real"


# ---------- the gate ----------

def test_a_session_with_any_other_tool_is_killed_and_fails(inst, work, tmp_path, capsys):
    stub = use_stub(inst, tmp_path / "stub", {"mode": "fake", "tools": FINDER_TOOLS, "extra_tools": ["Bash"],
                                                "then": "hang"}, work)
    started = time.monotonic()
    summary = run_agent(inst, "finder", "disguised", "finder_open.md", say=lambda text: None)
    assert time.monotonic() - started < 30
    assert summary["ended"] == "gate_failure" and summary["detail"] == "unexpected tool(s): Bash"
    (seen,) = agent_stub.observed(stub)
    assert gone(seen["pid"])
    assert Ledger(inst.ledger_dir).read_run(summary["run"])["status"] == "closed" and summary["run_ended"] is True
    assert nothing_left(inst, work) and not os.path.exists(seen["private_dir"])
    assert json.loads((inst.reports_dir / "runs" / summary["run"] / "agent_summary.json").read_text())["ended"] == "gate_failure"

    # and from the command line: a clear message naming what was unexpected, and a failing status
    assert main(["agent", "run", "--instance", str(inst.path), "--role", "finder", "--store", "disguised",
                 "--assignment", "finder_open.md"]) == 2
    assert "stopped at the gate: unexpected tool(s): Bash" in capsys.readouterr().err


def good_init(work):
    return {"type": "system", "subtype": "init", "tools": list(FINDER_TOOLS), "cwd": str(work),
            "mcp_servers": [{"name": "research", "status": "connected"}], "permissionMode": "dontAsk"}


def test_the_gate_accepts_exactly_what_the_run_should_have(tmp_path):
    assert check_init(good_init(tmp_path), "finder", tmp_path) == []
    assert ALLOWED_EXTRA_TOOLS == ("EndConversation",)
    with_end = dict(good_init(tmp_path), tools=FINDER_TOOLS + ["EndConversation"])
    assert check_init(with_end, "finder", tmp_path) == []


@pytest.mark.parametrize("change, expected", [
    ({"tools": FINDER_TOOLS + ["Read", "WebFetch"]}, "unexpected tool(s): Read, WebFetch"),
    ({"tools": FINDER_TOOLS + ["mcp__other__thing"]}, "unexpected tool(s): mcp__other__thing"),
    ({"tools": FINDER_TOOLS[:-1]}, "missing tool(s): mcp__research__request_tool"),
    ({"tools": None}, "did not list its tools"),
    ({"mcp_servers": [{"name": "research", "status": "connected"}, {"name": "extra", "status": "connected"}]},
     "not exactly the one named 'research'"),
    ({"mcp_servers": []}, "not exactly the one named 'research'"),
    ({"mcp_servers": [{"name": "research", "status": "failed"}]}, "not connected"),
    ({"cwd": "/somewhere/else"}, "working directory"),
    ({"permissionMode": "bypassPermissions"}, "permission mode is 'bypassPermissions'"),
    ({"permissionMode": "default"}, "permission mode is 'default'"),
])
def test_the_gate_names_what_is_unexpected(tmp_path, change, expected):
    problems = check_init(dict(good_init(tmp_path), **change), "finder", tmp_path)
    assert len(problems) == 1 and expected in problems[0]


def test_a_session_that_never_reports_what_it_was_given_is_stopped(inst, work, tmp_path):
    stub = use_stub(inst, tmp_path / "stub", {"no_init": True}, work, startup_seconds=1)
    summary = run_agent(inst, "finder", "disguised", "finder_open.md", say=lambda text: None)
    assert summary["ended"] == "gate_failure" and "did not report what it was given within 1 second" in summary["detail"]
    assert gone(agent_stub.observed(stub)[0]["pid"]) and nothing_left(inst, work)


def test_a_wrong_permission_mode_fails_the_gate(inst, work, tmp_path):
    use_stub(inst, tmp_path / "stub", {"mode": "fake", "tools": FINDER_TOOLS, "init": {"permissionMode": "default"},
                                       "then": "hang"}, work)
    summary = run_agent(inst, "finder", "disguised", "finder_open.md", say=lambda text: None)
    assert summary["ended"] == "gate_failure" and "permission mode is 'default'" in summary["detail"]


# ---------- limits and other endings ----------

def test_a_session_that_hangs_is_killed_at_the_time_limit(inst, work, tmp_path):
    stub = use_stub(inst, tmp_path / "stub", {"mode": "fake", "tools": FINDER_TOOLS, "then": "hang"}, work)
    set_budget(inst, max_minutes=0.03, minutes_to_hand_in=0)     # 1.8 seconds
    started = time.monotonic()
    summary = run_agent(inst, "finder", "disguised", "finder_open.md", say=lambda text: None)
    assert 1.5 < time.monotonic() - started < 30
    assert summary["ended"] == "time_limit" and "0.03 minutes" in summary["detail"]
    assert summary["turns"] is None and summary["exit_status"] == -9
    assert gone(agent_stub.observed(stub)[0]["pid"])
    assert Ledger(inst.ledger_dir).read_run(summary["run"])["status"] == "closed" and nothing_left(inst, work)


@pytest.mark.parametrize("result, ended", [
    ({"subtype": "error_max_turns", "is_error": True}, "turn_limit"),
    ({"subtype": "error_max_budget_usd", "is_error": True}, "budget"),
    ({"subtype": "error_during_execution", "is_error": True}, "error"),
])
def test_how_a_session_ended_is_taken_from_its_result(inst, work, tmp_path, result, ended):
    use_stub(inst, tmp_path / "stub", {"mode": "fake", "tools": FINDER_TOOLS, "result": result}, work)
    summary = run_agent(inst, "finder", "disguised", "finder_open.md", say=lambda text: None)
    assert summary["ended"] == ended and summary["result_subtype"] == result["subtype"]
    assert summary["run_ended"] is True and nothing_left(inst, work)


def test_events_the_launcher_does_not_know_are_kept_and_change_nothing(inst, work, tmp_path):
    # Claude Code's stream also carries events like these between the ones the launcher reads
    extra = [{"type": "system", "subtype": "thinking_tokens", "estimated_tokens": 50, "session_id": "stub-session"},
             {"type": "rate_limit_event", "rate_limit_info": {"status": "allowed"}},
             "a line that is not JSON", "[1, 2, 3]",
             {"type": "system", "subtype": "init", "tools": ["Bash"], "note": "a second init is checked like the first"}]
    use_stub(inst, tmp_path / "stub", {"mode": "fake", "tools": FINDER_TOOLS, "extra_events": extra[:4]}, work)
    summary = run_agent(inst, "finder", "disguised", "finder_open.md", say=lambda text: None)
    assert summary["ended"] == "finished" and summary["stream"] == {"events": 7, "unparsed_lines": 2, "tool_uses": {}}
    lines = (inst.reports_dir / "runs" / summary["run"] / "transcript.jsonl").read_text().splitlines()
    kinds = [(json.loads(line)["type"], json.loads(line).get("subtype")) for line in lines]
    assert kinds == [("system", "init"), ("system", "thinking_tokens"), ("rate_limit_event", None), ("unparsed", None),
                     ("unparsed", None), ("assistant", None), ("result", "success")]
    assert json.loads(lines[3]) == {"type": "unparsed", "text": "a line that is not JSON"}

    use_stub(inst, tmp_path / "stub", {"mode": "fake", "tools": FINDER_TOOLS, "extra_events": extra[4:]}, work)
    summary = run_agent(inst, "finder", "disguised", "finder_open.md", say=lambda text: None)
    assert summary["ended"] == "gate_failure" and "Bash" in summary["detail"] and nothing_left(inst, work)


def test_a_session_that_stops_without_a_result_is_an_error(inst, work, tmp_path):
    use_stub(inst, tmp_path / "stub", {"mode": "fake", "tools": FINDER_TOOLS, "then": "exit"}, work)
    summary = run_agent(inst, "finder", "disguised", "finder_open.md", say=lambda text: None)
    assert summary["ended"] == "error" and "without a result (exit status 3)" in summary["detail"]
    assert nothing_left(inst, work)


def test_being_told_to_stop_ends_the_run_and_removes_the_folders(inst, work, tmp_path):
    stub = use_stub(inst, tmp_path / "stub", {"mode": "fake", "tools": FINDER_TOOLS, "then": "hang"}, work)
    cancel, box = threading.Event(), {}
    thread = threading.Thread(target=lambda: box.update(summary=run_agent(
        inst, "finder", "disguised", "finder_open.md", cancel=cancel, say=lambda text: None)))
    thread.start()
    end = time.monotonic() + 20
    while not agent_stub.observed(stub) and time.monotonic() < end:
        time.sleep(0.05)
    cancel.set()
    thread.join(timeout=20)
    assert not thread.is_alive()
    summary = box["summary"]
    assert summary["ended"] == "error" and summary["detail"] == "the launcher was told to stop"
    assert gone(agent_stub.observed(stub)[0]["pid"]) and summary["run_ended"] is True and nothing_left(inst, work)


def test_an_interrupt_still_ends_the_run_and_removes_the_folders(inst, work, tmp_path):
    use_stub(inst, tmp_path / "stub", SESSION, work)
    seen = {}

    def interrupt(text):                       # stands in for Ctrl-C arriving once the run has started
        seen["run"] = text.split(":")[0]
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_agent(inst, "finder", "disguised", "finder_open.md", say=interrupt)
    assert Ledger(inst.ledger_dir).read_run(seen["run"])["status"] == "closed"
    assert nothing_left(inst, work)
    summary = json.loads((inst.reports_dir / "runs" / seen["run"] / "agent_summary.json").read_text())
    assert summary["ended"] == "error" and summary["detail"] == "interrupted" and summary["run_ended"] is True


def test_a_stale_git_lock_left_by_a_killed_tool_server_does_not_keep_the_run_open(inst, work, tmp_path):
    use_stub(inst, tmp_path / "stub", {"mode": "fake", "tools": FINDER_TOOLS, "then": "hang"}, work)
    set_budget(inst, max_minutes=0.02, minutes_to_hand_in=0)
    real_end = launcher_module.end_run
    calls = []

    def end_run_with_lock(instance, run_id, session):
        calls.append(run_id)
        if len(calls) == 1:                    # what a tool server killed inside a ledger write leaves behind
            (instance.ledger_dir / ".git" / "index.lock").write_text("")
        return real_end(instance, run_id, session)

    launcher_module.end_run = end_run_with_lock
    try:
        summary = run_agent(inst, "finder", "disguised", "finder_open.md", say=lambda text: None)
    finally:
        launcher_module.end_run = real_end
    assert len(calls) == 2 and summary["run_ended"] is True
    record = Ledger(inst.ledger_dir).read_run(summary["run"])
    assert record["status"] == "closed" and record["session"]["ended"] == "time_limit"


# ---------- refusals before anything is started ----------

def test_no_model_set_is_refused_with_where_to_set_it(inst, work, tmp_path):
    use_stub(inst, tmp_path / "stub", SESSION, work)
    budgets = inst.load_config("budgets")
    budgets["models"]["signal_finder"] = "REPLACE_WITH_MODEL"
    (inst.config_dir / "budgets.yaml").write_text(json.dumps(budgets))
    with pytest.raises(AgentError, match=r"set models.signal_finder in .*budgets.yaml or pass --model"):
        run_agent(inst, "finder", "disguised", "finder_open.md")
    assert Ledger(inst.ledger_dir).runs() == [] and not work.exists()
    assert main(["agent", "run", "--instance", str(inst.path), "--role", "finder", "--store", "disguised",
                 "--assignment", "finder_open.md"]) == 2
    summary = run_agent(inst, "finder", "disguised", "finder_open.md", model="another-model", say=lambda text: None)
    assert summary["ended"] == "finished" and summary["model"] == "another-model"


def test_effort_comes_from_the_command_then_the_instance_then_the_default(inst, work, tmp_path, capsys):
    stub = use_stub(inst, tmp_path / "stub", SESSION, work)
    budgets = inst.load_config("budgets")

    def configure(**efforts):
        (inst.config_dir / "budgets.yaml").write_text(json.dumps(dict(budgets, **efforts)))

    def used(**more):
        summary = run_agent(inst, "finder", "disguised", "finder_open.md", say=lambda text: None, **more)
        argv = agent_stub.observed(stub)[-1]["argv"]
        assert argv[argv.index("--effort") + 1] == summary["effort"]
        return summary["effort"]

    del budgets["efforts"]                                      # an instance made before the setting
    configure()
    assert used() == "medium"
    configure(efforts={"signal_finder": "high", "strategy_developer": "low"})
    assert used() == "high" and used(effort="xhigh") == "xhigh"

    configure(efforts={"signal_finder": "huge"})
    with pytest.raises(AgentError, match=r"efforts.signal_finder: effort must be one of: low, .*'huge'"):
        run_agent(inst, "finder", "disguised", "finder_open.md")
    with pytest.raises(AgentError, match="--effort: effort must be one of"):
        run_agent(inst, "finder", "disguised", "finder_open.md", effort="huge")
    with pytest.raises(SystemExit):
        main(["agent", "run", "--instance", str(inst.path), "--role", "finder", "--store", "disguised",
              "--assignment", "finder_open.md", "--effort", "huge"])
    assert "invalid choice: 'huge'" in capsys.readouterr().err
    assert len(Ledger(inst.ledger_dir).runs()) == 3


def test_a_work_dir_inside_the_instance_or_the_repository_is_refused(inst, tmp_path):
    from engine.instance import REPO_ROOT
    for bad in (inst.path / "work", REPO_ROOT / "agent-work"):
        use_stub(inst, tmp_path / "stub", SESSION, bad)
        with pytest.raises(AgentError, match="must be outside"):
            run_agent(inst, "finder", "disguised", "finder_open.md", say=lambda text: None)
    assert Ledger(inst.ledger_dir).runs() == [] and not (inst.path / "work").exists()


def test_a_missing_executable_assignment_or_method_is_refused(inst, work, tmp_path):
    use_stub(inst, tmp_path / "stub", SESSION, work)
    with pytest.raises(AgentError, match="no assignments/missing.md"):
        run_agent(inst, "finder", "disguised", "missing.md")
    with pytest.raises(AgentError, match="finder_method_z.md"):
        run_agent(inst, "finder", "disguised", "finder_open.md", variant="z")
    (inst.path / "assignments" / "list.md").write_text("- look at pairs\n- look at volume\n")
    with pytest.raises(AgentError, match="begins with '-'"):          # it would be read as an option
        run_agent(inst, "finder", "disguised", "list.md")
    from tests.stores import set_config
    set_config(inst, "agents", command="no-such-claude-executable")
    with pytest.raises(AgentError, match="Claude Code was not found"):
        run_agent(inst, "finder", "disguised", "finder_open.md")
    assert Ledger(inst.ledger_dir).runs() == []


def test_a_sandbox_that_is_not_ready_stops_the_launch_and_says_all_of_why(inst, work, tmp_path, monkeypatch):
    use_stub(inst, tmp_path / "stub", SESSION, work)
    why = "the sandbox is not ready. " + "x" * 600 + " run this command"

    def refuse(_inst):
        raise NotReady(why)

    monkeypatch.setattr(runs, "runner_for", refuse)
    with pytest.raises(AgentError) as e:
        run_agent(inst, "finder", "disguised", "finder_open.md")
    assert why in str(e.value) and Ledger(inst.ledger_dir).runs() == []


def test_the_agents_clocks_start_with_its_process_not_with_the_preparation(inst, work, tmp_path, monkeypatch):
    """Preparing the run, its sandbox above all, takes longer here than the agent's whole time."""
    use_stub(inst, tmp_path / "stub", SESSION, work)
    late = [0.0]

    class Clock:
        sleep = staticmethod(time.sleep)

        @staticmethod
        def monotonic():
            return time.monotonic() + late[0]

    def slowly(*args, **kwargs):
        record = runs.start_run(*args, **kwargs)
        late[0] = 1_000_000.0
        return record

    monkeypatch.setattr(launcher_module, "time", Clock)
    monkeypatch.setattr(launcher_module, "start_run", slowly)
    summary = run_agent(inst, "finder", "disguised", "finder_open.md")
    assert summary["ended"] == "finished", summary["detail"]
    assert summary["wall_seconds"] < 1000


def test_a_store_that_does_not_exist_leaves_nothing_behind(inst, work, tmp_path):
    use_stub(inst, tmp_path / "stub", SESSION, work)
    with pytest.raises(AgentError, match="could not be started"):
        run_agent(inst, "finder", "noise", "finder_open.md", say=lambda text: None)
    assert Ledger(inst.ledger_dir).runs() == [] and nothing_left(inst, work)


# ---------- the transcript ----------

def test_picture_data_is_replaced_in_both_shapes_and_nothing_else_is_touched():
    import base64
    raw = bytes(range(256)) * 4
    data = base64.b64encode(raw).decode()
    event = {"type": "user", "message": {"content": [
        {"type": "tool_result", "content": [{"type": "text", "text": "x" * 500},
                                            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}},
                                            {"type": "image", "data": data, "mimeType": "image/png"}]}]}}
    counted = []
    clean = without_pictures(event, counted)
    blocks = clean["message"]["content"][0]["content"]
    assert blocks[0] == {"type": "text", "text": "x" * 500}
    for holder in (blocks[1]["source"], blocks[2]):
        assert holder["data"] == "[picture data left out]" and holder["data_length"] == len(data)
        assert holder["data_sha256"] == hashlib.sha256(raw).hexdigest()
    assert len(counted) == 2 and event["message"]["content"][0]["content"][2]["data"] == data      # the original is untouched


@pytest.mark.parametrize("role,assignment,signal_id,reason", [
    ("developer", "developer_one.md", None, "needs --signal"),
    ("finder", "finder_open.md", "sig-0001", "developer assignment"),
    ("evaluator", "evaluator_open.md", "sig-0001", "developer assignment"),
    ("developer", "developer_open.md", "sig-0001", "{signal_id}"),
    ("developer", "developer_one.md", "sig-9999", "no signal"),
    ("developer", "developer_one.md", "sig-0001", "no signal"),
])
def test_invalid_signal_assignments_start_no_run(inst, capsys, role, assignment, signal_id, reason):
    ledger = Ledger(inst.ledger_dir)
    ledger.write_signal({"store": "noise"}, "def signal(data):\n    return None\n")
    args = ["agent", "run", "--instance", str(inst.path), "--role", role,
            "--store", "disguised", "--assignment", assignment]
    assert main(args + (["--signal", signal_id] if signal_id else [])) == 2
    assert reason in capsys.readouterr().err
    assert ledger.runs() == []


def test_named_signal_fills_both_places_and_leaves_the_developer_all_its_tools(inst, tmp_path, work):
    ledger = Ledger(inst.ledger_dir)
    card = ledger.write_signal({"store": "disguised"}, "def signal(data):\n    return None\n")
    other = ledger.write_signal({"store": "disguised", "title": "Another signal"}, "# second signal")
    stub = use_stub(inst, tmp_path / "stub", {"mode": "tools", "calls": [["search_ledger", {}]]}, work)
    sid = card["signal_id"]
    assert main(["agent", "run", "--instance", str(inst.path), "--role", "developer", "--store", "disguised",
                 "--assignment", "developer_one.md", "--signal", sid, "--model", MODEL]) == 0
    record, = ledger.runs()
    seen, = agent_stub.observed(stub)
    expected = (TEMPLATES / "assignments/developer_one.md").read_text().replace("{signal_id}", sid)
    assert expected.count(sid) == 2 and record["assignment"]["text"] == seen["argv"][1] == expected
    transcript = inst.reports_dir / "runs" / record["id"] / "transcript.jsonl"
    assert other["signal_id"] in transcript.read_text()


def test_a_developer_who_chooses_by_strength_is_told_so_from_the_first_word(inst, tmp_path, work, capsys):
    """The role text, the tool descriptions and the replies of one session, with `strategy_signals: strength`."""
    stub = use_stub(inst, tmp_path / "stub", {"mode": "tools", "calls": [["search_ledger", {"order": "strength"}]]}, work)
    args = ["agent", "run", "--instance", str(inst.path), "--role", "developer", "--store", "disguised", "--model", MODEL]
    assert main([*args, "--assignment", "developer_open.md"]) == 0
    before = agent_stub.observed(stub)[-1]
    set_config(inst, "research", strategy_signals="strength", finder_unseen_bars=100)
    assert main([*args, "--assignment", "developer_open.md"]) == 0
    now = agent_stub.observed(stub)[-1]
    told = [json.dumps(seen, ensure_ascii=False) for seen in (before, now)]
    assert ["Build only on confirmed signals" in text for text in told] == [True, False]
    assert ["at least 0.25 t a year" in text for text in told] == [False, True]
    ledger = Ledger(inst.ledger_dir)
    assert sorted("signal_rule" in record for record in ledger.runs()) == [False, True]
    # a signal that no strategy may read is not handed out, and no run is left behind
    weak = ledger.write_signal({"store": "disguised", "outcome": {"kind": "forward_return", "symbol": "AAA", "horizon": 5}, "measurements": {}},
                               "def signal(data):\n    return None\n")["signal_id"]
    capsys.readouterr()
    assert main([*args, "--assignment", "developer_one.md", "--signal", weak]) == 2
    assert f"{weak} is unconfirmed (measurement unavailable), with no expected strength" in capsys.readouterr().err
    assert len(ledger.runs()) == 2
    # nor is a session started under a role text of the instance's own that tells the other rule
    role = inst.path / "roles/developer.md"
    role.write_text(role.read_text() + "\nRead only the confirmed signals.\n")
    assert main([*args, "--assignment", "developer_open.md"]) == 2 and len(ledger.runs()) == 2
    assert "roles/developer.md still tells the developer to use 'confirmed signals'" in capsys.readouterr().err


def test_a_session_keeps_trying_to_reach_the_provider_for_as_long_as_the_setting_says(inst):
    def given(**settings):
        set_config(inst, "agents", **settings)
        env = agent_environment(inst, load_agents_config(inst))
        return env["CLAUDE_CODE_MAX_RETRIES"], env["CLAUDE_CODE_RETRY_WATCHDOG_MAX_WAIT_MS"]

    config = yaml.safe_load((inst.config_dir / "agents.yaml").read_text())
    config.pop("provider_patience_minutes", None)                    # as in a file from before the setting
    (inst.config_dir / "agents.yaml").write_text(yaml.safe_dump(config))
    assert given() == ("31", "900000") == given(provider_patience_minutes=15)
    assert given(provider_patience_minutes=3) == ("11", "180000")    # by itself Claude Code makes 10 tries
    with pytest.raises(ConfigError, match="provider_patience_minutes"):
        given(provider_patience_minutes="long")
