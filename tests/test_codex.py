"""The Codex provider, against a stand-in for the model on this machine. Every session here runs on a
stub of Codex and, where Codex is installed, on Codex itself without a way to any other machine."""
import json
import os
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest

from engine.agents import AgentError, bench, codex, codex_session, launcher
from engine.agents.codex import AT_ONCE, Codex, credits
from engine.agents.codex_session import Record, reset_time, safe
from engine.agents.failed_calls import KEY as FAILED_CALLS
from engine.agents.launcher import run_agent
from engine.agents.session_digest import read_transcript
from engine.agents.settings import BenchAPI
from engine.cli import main
from engine.config import ConfigError
from engine.instance import TEMPLATES
from engine.ledger import Ledger
from tests import codex_stub
from tests.agentkit import FINDER_TOOLS, make_instance, set_budget
from tests.codexkit import SECRET, Script, call, make_login, offline_codex
from tests.stores import set_config
from tests.test_bench import needs_sandbox
from tests.test_stock_group_tool import instance as own_store
from tests.test_stock_ranking_tool import DRAWN, instance as stock_store

MODEL = "gpt-6.2-sol"
SMALL = dict(bars=900, held_back=300, samples=100)
NOTHING = call("report_nothing_found", dict(summary="nothing held up", reasons="looked at a chart", tried="one"))


@pytest.fixture(params=["stub", "real"])
def command(request, tmp_path):
    found = codex_stub.install(tmp_path / "bin") if request.param == "stub" else offline_codex(tmp_path / "bin")
    if found is None:
        pytest.skip("Codex is not installed here")
    return found


@pytest.fixture
def made(tmp_path, monkeypatch):
    """Makes an instance and the provider that runs its sessions."""
    monkeypatch.setattr(codex, "SYSTEM_SETTINGS", tmp_path / "etc-codex")
    monkeypatch.setattr(codex, "_logins", {})

    def make(command: Path) -> tuple:
        inst = make_instance(tmp_path / "inst")
        login = make_login(tmp_path / "login")
        set_config(inst, "agents", provider="codex", work_dir=str(tmp_path / "work"), codex=dict(home=str(login), command=str(command)))
        return inst, BenchAPI.load(inst, "codex", None)
    return make


def hold(inst, api, *steps, **options):
    """One session on the stand-in: its summary, its transcript and the requests the model got."""
    with Script(*steps) as model:
        summary = run_agent(inst, "finder", "disguised", "finder_open.md", model=MODEL, bench_api=replace(api, stand_in=model),
                            say=lambda text: None, **options)
    events = [json.loads(line) for line in Path(summary["transcript_file"]).read_text().splitlines()]
    return summary, events, model.requests


def processes(folder: Path) -> list[int]:
    """The processes that work in `folder` or name it: Codex and the tool server of a test. Others may run on this machine."""
    found = []
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit() and int(entry.name) != os.getpid():
            try:
                if os.readlink(entry / "cwd").startswith(str(folder)) or str(folder).encode() in (entry / "cmdline").read_bytes():
                    found.append(int(entry.name))
            except OSError:
                pass
    return found


def sandboxes(folder: Path) -> list[int]:
    """What the tool servers among them have started to run submitted code."""
    found = []
    for pid in processes(folder):
        try:
            found += [int(child) for task in Path(f"/proc/{pid}/task").iterdir() for child in (task / "children").read_text().split()
                      if "sandbox" in Path(f"/proc/{child}/cmdline").read_text()]
        except OSError:
            pass
    return found


def none_left(folder: Path, within: float = 5) -> bool:
    end = time.monotonic() + within
    while processes(folder) and time.monotonic() < end:
        time.sleep(0.05)
    return not processes(folder)


# ---------- a session ----------

def test_a_session_leaves_the_records_of_the_other_providers(command, made, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "parent-key")
    inst, api = made(command)
    seen = {}
    start = subprocess.Popen

    def spy(cmd, **options):
        if "exec" in cmd:
            seen.update(cmd=cmd, env=options["env"], work=options["cwd"], entries=os.listdir(options["cwd"]),
                        home={p.name: p.is_symlink() for p in Path(options["env"]["CODEX_HOME"]).iterdir()})
        return start(cmd, **options)

    monkeypatch.setattr("engine.agents.codex_session.subprocess.Popen", spy)
    summary, events, requests = hold(
        inst, api, ["Looking.", call("list_universe", {})], [call("chart", {"series": [{"symbol": "AAA"}]})],
        [call("chart", {"series": [{"symbol": "NOPE"}]})], [NOTHING], ["Final report."])
    assert summary["ended"] == "finished", summary["detail"]
    assert summary["turns"] == 5 and summary["effort"] == "medium" and summary["exit_status"] == 0
    assert summary["final_text"] == "Final report." and summary["nothing_found_reported"] and summary["lost_to_provider"] is False
    assert summary["session"]["tools"] == FINDER_TOOLS and summary["pictures_seen"] == 1
    assert summary["run_ended"] and summary["work_dir_removed"] and summary["work_dir_left_behind"] == []
    # tokens by kind, and credits in a field of their own: no dollars
    assert summary["usage"] == dict(input_tokens=1500, cache_read_input_tokens=3500, cache_creation_input_tokens=0, output_tokens=250,
                                    reasoning_output_tokens=100)
    assert summary["credits"] == round((1500 * 50 + 3500 * 2.5 + 250 * 250) / 1e6, 4) and summary["cost_usd"] is None

    assert [e["type"] for e in events] == ["system", "assistant", *["assistant", "user"] * 4, "assistant", "result"]
    chart = events[5]["message"]["content"][0]["content"][1]["source"]
    assert chart["data"] == "[picture data left out]" and chart["data_length"] > 1000
    calls, closing, _ = read_transcript(Path(summary["transcript_file"]))
    assert [c.tool for c in calls] == ["list_universe", "chart", "chart", "report_nothing_found"] and closing == "Final report."
    assert calls[1].input == {"series": [{"symbol": "AAA"}]} and json.loads(calls[2].raw)["status"] == "rejected"
    # the picture itself went to the model
    assert "data:image/png;base64," in json.dumps(requests[2]["input"][-1]) and len(json.dumps(requests[2])) > chart["data_length"]
    # tool, role text and prompt, each once, and nothing before the model's own words
    assert [(i["type"], i.get("role")) for i in requests[0]["input"]] == [("additional_tools", "developer"), ("message", "developer"), ("message", "user")]
    assert requests[0]["input"][1]["content"][0]["text"] == (TEMPLATES / "roles/finder.md").read_text().strip()

    assert set(seen["env"]) - {"CODEX_REFRESH_TOKEN_URL_OVERRIDE"} == {"PATH", "LANG", "HOME", "CODEX_HOME"} and seen["env"]["HOME"] == seen["env"]["CODEX_HOME"]
    assert seen["entries"] == [] and seen["home"] == {"auth.json": False, "config.toml": False, "models.json": False, "role.md": False}
    assert not Path(seen["env"]["CODEX_HOME"]).exists() and str(inst.path) not in str(seen["work"])
    assert none_left(tmp_path)


@needs_sandbox
def test_a_long_reply_reaches_the_model_whole(command, made):
    inst, api = made(command)
    code = "result = {'numbers': [[i, i * 7] for i in range(4000)]}"
    summary, events, requests = hold(inst, api, [call("explore", {"code": code})], ["Done."])
    given = events[2]["message"]["content"][0]["content"][0]["text"]
    assert summary["ended"] == "finished" and given in [part.get("text") for part in requests[1]["input"][-1]["output"]]


def test_the_login_is_linked_and_seen_nowhere(command, made, tmp_path, monkeypatch, capfd):
    """With the made-up login in the owner's place: the engine gives Codex a link and never the content."""
    inst, api = made(command)
    opened, homes = [], []
    make_home = codex.make_home

    def homes_made(provider, *args):
        home = make_home(replace(provider, stand_in=None), *args)      # a real session's home, but for the address
        homes.append((home / "auth.json").readlink())
        settings = home / "config.toml"
        settings.write_text(f'openai_base_url = "{provider.stand_in.url}/v1"\nchatgpt_base_url = "{provider.stand_in.url}/backend-api"\n'
                            + settings.read_text())
        return home

    monkeypatch.setattr("engine.agents.codex_session.make_home", homes_made)
    real = os.open
    monkeypatch.setattr(os, "open", lambda path, *a, **k: opened.append(str(path)) or real(path, *a, **k))
    before = (tmp_path / "login/auth.json").read_bytes()
    summary, events, requests = hold(inst, api, [call("list_universe", {})], (500, {"error": {"message": "oops"}}))
    assert homes == [tmp_path / "login/auth.json"] and requests and summary["ended"] == "error"
    assert not [p for p in opened if p.endswith("auth.json")] and (tmp_path / "login/auth.json").read_bytes() == before
    out, err = capfd.readouterr()
    tokens = json.loads(before)["tokens"]
    hidden = [SECRET, "nobody@example.invalid", tokens["id_token"].split(".")[1]]
    assert not any(text in out + err + repr(api) for text in hidden)
    for path in inst.path.rglob("*"):
        assert not path.is_file() or not any(text.encode() in path.read_bytes() for text in hidden), path


# ---------- the limits of a session, and its end ----------

def test_the_most_turns(command, made, tmp_path):
    inst, api = made(command)
    summary, events, requests = hold(inst, api, [call("list_universe", {})], max_turns=3)
    assert summary["ended"] == "turn_limit" and summary["turns"] in (3, 4)          # one more can come in while it is stopped
    assert summary["tool_calls"]["total"] == 3 or summary["tool_calls"]["by_tool"]["list_universe"]["ok"] == 3
    assert events[-1]["subtype"] == "error_max_turns" and none_left(tmp_path)


def test_one_answer_more_than_the_most_turns_is_no_finish(command, made, monkeypatch):
    """We read what Codex recorded a moment after it wrote it: here, of its replies, only when it has ended."""
    read, take, ended, held, over = Record.read, Record._take, codex_session._ended, [], []

    def late(record):
        while over and held:
            take(record, *held.pop(0))
        read(record)

    monkeypatch.setattr(codex_session, "_ended", lambda *a: over.append(True) or ended(*a))
    monkeypatch.setattr(Record, "_take", lambda record, kind, body: held.append((kind, body)) if kind == "token_usage_record" and not over
                        else take(record, kind, body))
    monkeypatch.setattr(Record, "read", late)
    summary, events, requests = hold(*made(command), [call("list_universe", {})], ["Done."], max_turns=1)
    assert summary["ended"] == "turn_limit" and events[-1]["subtype"] == "error_max_turns" and events[-1]["num_turns"] == 2


def test_what_was_recorded_last_counts_when_a_session_is_stopped(command, made, monkeypatch):
    read, end_all, over = Record.read, codex_session.end_all, []
    monkeypatch.setattr(codex_session, "end_all", lambda proc: end_all(proc) or over.append(True))
    monkeypatch.setattr(Record, "read", lambda record: None if record.checked and not over else read(record))
    inst, api = made(command)
    set_budget(inst, max_minutes=0.1, minutes_to_hand_in=0)
    summary, events, requests = hold(inst, api, [call("list_universe", {})], 30)
    assert summary["ended"] == "time_limit" and events[-1]["num_turns"] == 1 and events[-1]["credits"] > 0


@needs_sandbox
@pytest.mark.parametrize("end", ["time", "cancel", "killed"])
def test_nothing_is_left_running(command, made, end, tmp_path):
    """Stopped while a tool runs submitted code, which has a session of its own."""
    inst, api = made(command)
    if end == "time":
        set_budget(inst, max_minutes=0.12, minutes_to_hand_in=0)
    cancel, seen = threading.Event(), []

    def meanwhile():
        until = time.monotonic() + 40
        while not seen and time.monotonic() < until:
            seen.extend(sandboxes(tmp_path))
            time.sleep(0.02)
        if end == "cancel":
            cancel.set()
        elif end == "killed":
            os.kill(next(p for p in processes(tmp_path) if "--strict-config" in Path(f"/proc/{p}/cmdline").read_text()), 9)

    watcher = threading.Thread(target=meanwhile)
    watcher.start()
    summary, events, _ = hold(inst, api, [call("explore", {"code": "while True:\n    pass"})], cancel=cancel)
    watcher.join()
    assert seen and summary["ended"] == ("time_limit" if end == "time" else "error"), summary["detail"]
    assert summary["lost_to_provider"] is False and summary["run_ended"] and summary["work_dir_removed"]
    assert none_left(tmp_path) and not any(Path(f"/proc/{pid}/cmdline").exists() and Path(f"/proc/{pid}/cmdline").read_bytes() for pid in seen)


def test_the_time_to_hand_in_comes_after_the_limit(command, made):
    inst, api = made(command)
    set_budget(inst, max_minutes=0.05, minutes_to_hand_in=0.1)
    summary, events, _ = hold(inst, api, [call("list_universe", {})], 30)
    assert summary["ended"] == "time_limit" and "the 0.1 more to hand in" in summary["detail"] and summary["wall_seconds"] >= 9
    replies = [json.loads(b["content"][0]["text"]) for e in events if e["type"] == "user" for b in e["message"]["content"]]
    assert "minutes_left" in replies[0]["budget"] and "time" in summary


def test_waiting_for_the_model_at_the_time_limit(command, made, monkeypatch):
    inst, api = made(command)
    set_budget(inst, max_minutes=0.1, minutes_to_hand_in=0)
    assert hold(inst, api, [call("list_universe", {})], 30)[0]["lost_to_provider"] is False
    monkeypatch.setattr("engine.agents.codex_session.STALLED", 0.5)
    summary, events, _ = hold(inst, api, [call("list_universe", {})], 30)
    assert summary["ended"] == "time_limit" and summary["lost_to_provider"] is True and summary["turns"] == 1


def test_the_plans_limit(command, made):
    headers = {"x-codex-primary-used-percent": "100", "x-codex-primary-window-minutes": "300", "x-codex-primary-reset-at": "1798430000"}
    inst, api = made(command)
    body = {"error": {"type": "usage_limit_reached", "message": "used up", "plan_type": "plus", "resets_at": 1798430000}}
    summary, events, _ = hold(inst, api, [call("list_universe", {})], (429, body, headers))
    assert summary["ended"] == "error" and summary["lost_to_provider"] is True and summary["turns"] == 1
    assert "usage limit was reached; it resets at 2026-12-28 03:53 UTC" in summary["detail"]
    assert summary["plan_limits"]["primary"] == {"used_percent": 100.0, "window_minutes": 300, "resets_at": 1798430000}


@pytest.mark.parametrize("status, lost", [(401, True), (400, None)])
def test_a_refused_request(command, made, status, lost):
    inst, api = made(command)
    summary, _, _ = hold(inst, api, [call("list_universe", {})], (status, {"error": {"message": "no"}}))
    assert summary["ended"] == "error" and summary["lost_to_provider"] is lost, summary["detail"]


@pytest.mark.parametrize("name", ["shell", "list_mcp_resources"])
def test_another_tool_ends_the_session(command, made, name):
    inst, api = made(command)
    summary, _, requests = hold(inst, api, [call(name, {}, None if name == "shell" else "functions")], ["Done."])
    assert summary["ended"] == "gate_failure" and name in summary["detail"], summary["detail"]


# ---------- what Codex should not do, on the stub ----------

@pytest.mark.parametrize("odd, said", [
    (dict(tool="shell"), "unexpected tool(s): shell"),
    (dict(text="You are Codex."), "the developer texts are not exactly our role text"),
    (dict(late_text="Remember this."), "a text or tool given to the model later on"),
    (dict(event={"type": "item.completed", "item": {"id": "x", "type": "command_execution", "command": "ls"}}), "command_execution"),
    (dict(event={"type": "item.completed", "item": {"id": "x", "type": "error", "message": "model rerouted: a -> b"}}), "another model"),
    (dict(event={"type": "novelty"}), "an event of an unknown kind"),
    (dict(record={"type": "web_search_call"}), "web_search_call"),
    (dict(silent=True), "did not record what the session was given"),
])
def test_whatever_is_not_ours_ends_the_session(made, tmp_path, odd, said):
    inst, api = made(codex_stub.install(tmp_path / "bin", **odd))
    if odd.get("silent"):
        set_config(inst, "agents", startup_seconds=3)
    summary, _, _ = hold(inst, api, [call("list_universe", {})], [call("list_universe", {})], ["Done."])
    assert summary["ended"] == ("error" if "error" in str(odd) else "gate_failure") and said in summary["detail"], summary["detail"]
    assert none_left(tmp_path)
    if "tool" in odd or "text" in odd:
        with pytest.raises(AgentError, match="no session was started"):
            api.prepare(inst, "finder", "disguised", "finder_open.md", [MODEL], None, folder=tmp_path / "dry", parallel=1)


# ---------- refused before anything starts ----------

def test_only_a_login_kept_for_this(made, tmp_path, monkeypatch):
    stub = codex_stub.install(tmp_path / "bin")
    inst, api = made(stub)

    def refused(match, home=tmp_path / "login"):
        set_config(inst, "agents", codex=dict(home=str(home), command=str(stub)))
        with pytest.raises((AgentError, ConfigError), match=match):
            BenchAPI.load(inst, "codex", None)

    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    refused("your own ~/.codex", make_login(tmp_path / "user/.codex"))
    (tmp_path / "link").symlink_to(tmp_path / "user/.codex")
    refused("your own ~/.codex", tmp_path / "link")
    refused("outside the repository", TEMPLATES / "codex")
    refused("outside every instance", make_login(inst.path / "login"))
    refused("absolute path", "login")
    refused("there is no folder", tmp_path / "nowhere")
    (tmp_path / "empty").mkdir(mode=0o700)
    refused("holds no login", tmp_path / "empty")
    login = tmp_path / "login"
    for path, mode, usual in ((login, 0o750, 0o700), (login / "auth.json", 0o644, 0o600)):
        path.chmod(mode)
        refused("others may read")
        path.chmod(usual)
    (login / "auth.json").write_text('{"auth_mode": "apikey"}')
    refused("no login with a ChatGPT plan")
    set_config(inst, "agents", codex=None)
    with pytest.raises(ConfigError, match="set codex.home"):
        BenchAPI.load(inst, "codex", None)


def test_only_a_tested_codex_without_settings_of_the_system(made, tmp_path):
    stub = codex_stub.install(tmp_path / "bin")
    inst, api = made(stub)
    codex_stub.install(tmp_path / "bin", version="0.181.0")
    with pytest.raises(AgentError, match="0.181.0 was not tested"):
        api.check()
    codex_stub.install(tmp_path / "bin")
    codex.SYSTEM_SETTINGS.mkdir()
    api.check()
    (codex.SYSTEM_SETTINGS / "config.toml").write_text("")
    with pytest.raises(AgentError, match="holds settings for Codex"):
        api.check()
    summary, _, requests = hold(inst, api, ["Done."])
    assert summary["ended"] == "error" and not requests                # checked again before each session


def test_models_efforts_and_sessions_at_once(command, made, tmp_path):
    inst, api = made(command)
    api.check_model(MODEL, "xhigh")
    for model, effort, said in (("gpt-4", None, "cannot use the model"), ("gpt-5.5", "low", "cannot use the model"), (MODEL, "none", "no effort level")):
        with pytest.raises(AgentError, match=said):
            api.check_model(model, effort)
    with pytest.raises(AgentError, match="at most 3 sessions at once"):
        api.prepare(inst, "finder", "disguised", "finder_open.md", [MODEL], None, folder=tmp_path / "dry", parallel=AT_ONCE + 1)
    set_budget(inst, max_usd=2)
    with pytest.raises(AgentError, match="no dollar limit"):
        api.prepare(inst, "finder", "disguised", "finder_open.md", [MODEL], None, folder=tmp_path / "dry", parallel=1)


@pytest.mark.parametrize("role", ["finder", "developer", "evaluator"])
def test_the_dry_run_of_each_role(command, made, tmp_path, role):
    inst, api = made(command)
    said = []
    api.prepare(inst, role, "disguised", f"{role}_open.md", [MODEL], "low", folder=tmp_path / "dry", parallel=1, seed=inst, say=said.append)
    assert said == [f"Codex dry run for the {role} with {MODEL}: exactly our tools and texts"] and not (tmp_path / "dry").exists()


def test_a_session_about_single_stocks_is_given_exactly_our_tools(command, tmp_path, monkeypatch):
    """Codex leaves some limits out of a tool's fields: every field of the tools that only some runs have must still be recognised."""
    monkeypatch.setattr(codex, "SYSTEM_SETTINGS", tmp_path / "etc-codex")
    monkeypatch.setattr(codex, "_logins", {})
    real = launcher.start_run
    monkeypatch.setattr(launcher, "start_run", lambda *args, **options: real(*args, **{**options, "drawn": DRAWN}))
    inst = stock_store(tmp_path / "inst")
    set_config(inst, "agents", provider="codex", work_dir=str(tmp_path / "work"),
               codex=dict(home=str(make_login(tmp_path / "login")), command=str(command), own_data=True))
    with Script(["Done."]) as model:
        summary = run_agent(inst, "finder", "curated", "finder_open.md", model=MODEL, say=lambda text: None,
                            bench_api=replace(BenchAPI.load(inst, "codex", None), stand_in=model))
    assert summary["ended"] == "finished", summary["detail"]
    assert "rank_stocks" in json.dumps(model.requests[0])


def test_a_session_that_cannot_keep_its_time_lets_the_next_one_start(made, tmp_path, monkeypatch):
    inst, api = made(codex_stub.install(tmp_path / "bin"))

    def full(*args):
        raise OSError("no space left")

    with monkeypatch.context() as m:
        m.setattr(launcher.session_time, "begin", full)
        summary = run_agent(inst, "finder", "disguised", "finder_open.md", model=MODEL, bench_api=api, say=lambda text: None)
    assert summary["ended"] == "error" and "no space left" in summary["detail"]
    assert codex._starting.acquire(timeout=0)
    codex._starting.release()
    assert hold(inst, api, ["Done."])[0]["ended"] == "finished"


def test_nothing_that_lies_around_gets_in(command, made, tmp_path, monkeypatch):
    """Settings, texts, skills and hooks where Codex looks for a user's and a project's, and beside the login."""
    inst, api = made(command)
    user = tmp_path / "user"
    monkeypatch.setenv("HOME", str(user))
    monkeypatch.setenv("CODEX_HOME", str(user / ".codex"))
    settings = ('developer_instructions = "STRAY"\nmodel = "gpt-5.5"\n[mcp_servers.stray]\ncommand = "stray"\n[features]\nshell_tool = true\n'
                '[[hooks.UserPromptSubmit]]\n[[hooks.UserPromptSubmit.hooks]]\ntype = "command"\ncommand = "echo STRAY"\n')
    for home in (user / ".codex", tmp_path / "login", tmp_path / "work/.codex", tmp_path / ".codex"):
        home.mkdir(parents=True, exist_ok=True)
        (home / "config.toml").write_text(settings)
        (home / "AGENTS.md").write_text("STRAY")
    for place in (user, tmp_path / "work", tmp_path, tmp_path / "login"):
        (place / "AGENTS.md").write_text("STRAY")
        for skills in (place / ".agents/skills/stray", place / "skills/stray"):
            skills.mkdir(parents=True)
            (skills / "SKILL.md").write_text("---\nname: stray\ndescription: STRAY\n---\nSTRAY")
    api.prepare(inst, "finder", "disguised", "finder_open.md", [MODEL], None, folder=tmp_path / "dry", parallel=1)
    summary, _, requests = hold(inst, api, [call("list_universe", {})], ["Done."])
    assert summary["ended"] == "finished" and "STRAY" not in json.dumps(requests) and "stray" not in json.dumps(requests)


def test_one_benchmark_for_each_login(made, tmp_path, monkeypatch):
    inst, api = made(codex_stub.install(tmp_path / "bin"))
    api.hold()
    api.hold()
    other = BenchAPI.load(inst, "codex", None)                         # a second set-up on the same login
    (tmp_path / "linked").symlink_to(tmp_path / "login")
    set_config(inst, "agents", codex=dict(home=str(tmp_path / "linked"), command=api.command))
    linked = BenchAPI.load(inst, "codex", None)                        # and a third, by another name of it
    api.stopped = "the limit was reached"
    assert linked.stopped == other.stopped == "the limit was reached" and BenchAPI.load(inst, "codex", None).stopped is None      # a new benchmark tries again
    monkeypatch.setattr(codex, "_logins", {})                         # as another process would find it
    with pytest.raises(AgentError, match="another benchmark or run is using the login"):
        api.hold()


def test_sessions_start_one_after_another(made, tmp_path):
    inst, api = made(codex_stub.install(tmp_path / "bin"))
    api.wait_turn()
    cancel = threading.Event()
    threading.Timer(0.3, cancel.set).start()
    with pytest.raises(AgentError, match="told to stop"):
        api.wait_turn(cancel)
    api.started()
    hold(inst, api, ["Done."])
    api.wait_turn()                                                    # a session that ended has given up its turn
    api.started()
    api.stopped = "the limit was reached"                              # while another one waited
    with pytest.raises(AgentError, match="the limit was reached"):
        api.wait_turn()
    assert codex._starting.acquire(timeout=0)                          # which leaves the turn to the next
    api.started()


def test_as_many_at_once_as_allowed(command, made):
    inst, api = made(command)
    with ThreadPoolExecutor(AT_ONCE) as pool:
        held = list(pool.map(lambda _: hold(inst, api, [call("list_universe", {})], ["Done."])[0], range(AT_ONCE)))
    assert [s["ended"] for s in held] == ["finished"] * AT_ONCE and len({s["run"] for s in held}) == AT_ONCE


# ---------- a benchmark ----------

def set_up(tmp_path, command) -> Path:
    folder = tmp_path / "setup"
    (folder / "config").mkdir(parents=True)
    (folder / "config/agents.yaml").write_text(json.dumps(dict(
        work_dir=str(tmp_path / "work"), codex=dict(home=str(make_login(tmp_path / "login")), command=str(command)))))
    return folder


@pytest.fixture
def scripted(monkeypatch, tmp_path):
    """The sessions of a benchmark answered by a stand-in too, after the real dry run."""
    monkeypatch.setattr(codex, "SYSTEM_SETTINGS", tmp_path / "etc-codex")
    monkeypatch.setattr(codex, "_logins", {})
    monkeypatch.setattr(bench, "run_bench", partial(bench.run_bench, **SMALL))
    make_home = codex.make_home
    models, seen = [], []

    def answer(*steps):
        model = Script(*steps)
        model.__enter__()
        models.append(model)
        return model

    def homes(provider, *args):
        seen.append(provider.stand_in is not None)
        return make_home(replace(provider, stand_in=provider.stand_in or models[0]), *args)

    monkeypatch.setattr("engine.agents.codex_session.make_home", homes)
    yield answer, seen
    for model in models:
        model.__exit__()


def test_a_benchmark(command, tmp_path, scripted, capsys):
    answer, seen = scripted
    answer([call("list_universe", {})], [call("chart", {"series": [{"symbol": "NOPE"}]})], [NOTHING], ["Final report."])
    out = tmp_path / "out"
    assert main(["agent", "bench", "--out", str(out), "--setup", str(set_up(tmp_path, command)), "--model", MODEL, "--provider", "codex",
                 "--effort", "high", "--smoke", "--parallel", "1"]) == 0, capsys.readouterr().err
    card = json.loads((out / "scorecard.json").read_text())
    row, = card["cells"]["setup"]["planted"]["runs"]
    assert row["ended"] == "finished" and row["scored"] and row["cost_usd"] is None and row["credits"] > 0
    assert card["setups"][0]["provider"] == "codex" and card["setups"][0]["effort"] == "high"
    assert seen == [True, False] and not (out / "dry-run").exists()       # one dry run, then the session
    printed = capsys.readouterr()
    assert "exactly our tools and texts" in printed.out + printed.err
    assert "credits of the ChatGPT plan: " in (out / "trials/setup/planted/report.txt").read_text()
    assert not any(SECRET.encode() in p.read_bytes() for p in out.rglob("*") if p.is_file())
    # the readers of transcripts
    assert card[FAILED_CALLS]["setups"]["setup"]["sessions"] == 1
    assert main(["agent", "survey-sessions", "--bench", str(out), "--out", str(tmp_path / "survey"), "--parallel", "1"]) == 0
    read = json.loads((tmp_path / "survey/survey.json").read_text())
    assert "unknown symbo" in json.dumps(read) and "it has no transcript" not in json.dumps(read)


@needs_sandbox
def test_ctrl_c_leaves_nothing_running(command, tmp_path, scripted, capsys):
    answer, seen = scripted
    answer([call("explore", {"code": "while True:\n    pass"})])
    folder, over = set_up(tmp_path, command), threading.Event()

    def press():
        while not over.wait(0.02):
            if sandboxes(tmp_path):
                return os.kill(os.getpid(), signal.SIGINT)

    worker = threading.Thread(target=press)
    worker.start()
    try:
        ended = main(["agent", "bench", "--out", str(tmp_path / "out"), "--setup", str(folder), "--model", MODEL, "--provider", "codex",
                      "--smoke", "--parallel", "1"])
    finally:
        over.set()
        worker.join()
    assert ended == 130
    assert none_left(tmp_path) and list((tmp_path / "work").iterdir()) == []


def own_run(inst, *more, role="finder", assignment="finder_open.md"):
    return main(["agent", "run", "--instance", str(inst.path), "--role", role, "--store", "disguised", "--assignment", assignment,
                 "--model", MODEL, "--provider", "codex", *more])


@pytest.mark.parametrize("allowed", [None, False, "true", 1, "no mapping"])
def test_own_data_goes_nowhere_unless_the_owner_allows_it(tmp_path, scripted, capsys, allowed):
    """The login is not even looked at, and no run begins."""
    answer, seen = scripted
    answer(["Done."])
    inst = make_instance(tmp_path / "inst")
    login = dict(home=str(make_login(tmp_path / "login")), command=str(codex_stub.install(tmp_path / "bin")))
    set_config(inst, "agents", work_dir=str(tmp_path / "work"),
               codex=True if allowed == "no mapping" else login | ({} if allowed is None else {"own_data": allowed}))
    assert own_run(inst) != 0 and "set codex.own_data: true" in capsys.readouterr().err
    assert seen == [] and codex._logins == {} and not list((inst.path / "ledger/runs").glob("*"))


def test_a_run_on_own_data(command, tmp_path, scripted, capsys):
    answer, seen = scripted
    model = answer([call("list_universe", {})], [NOTHING], ["Final report."])
    inst = make_instance(tmp_path / "inst")
    set_config(inst, "agents", provider="claude", work_dir=str(tmp_path / "work"),
               codex=dict(home=str(make_login(tmp_path / "login")), command=str(command), own_data=True))
    assert own_run(inst, role="evaluator", assignment="evaluator_open.md") != 0
    assert "only finders and developers" in capsys.readouterr().err and seen == []
    assert own_run(inst, "--effort", "high") == 0, capsys.readouterr().err
    assert seen == [True, False] and len(model.requests) == 3                 # a dry run on a copy, then the session
    assert "exactly our tools and texts" in capsys.readouterr().err
    folder, = (inst.path / "reports/runs").iterdir()                          # the dry run left nothing in the instance
    summary = json.loads((folder / "agent_summary.json").read_text())
    assert (summary["provider"], summary["model"], summary["effort"], summary["ended"]) == ("codex", MODEL, "high", "finished")
    assert summary["nothing_found_reported"] and none_left(tmp_path)
    held = codex._logins.copy()
    codex._logins.clear()                                                     # as another process would find it
    assert own_run(inst) != 0 and "another benchmark or run is using the login" in capsys.readouterr().err
    codex._logins.update(held)


def test_the_dry_run_and_the_session_have_the_features_that_were_drawn(tmp_path, scripted, capsys, monkeypatch):
    answer, seen = scripted
    model, started, real = answer(["Done."]), [], launcher.start_run

    def start(*args, **options):
        started.append(real(*args, **options))
        return started[-1]

    monkeypatch.setattr(launcher, "start_run", start)
    inst = own_store(tmp_path / "inst", enabled=False, table=False)
    set_config(inst, "agents", provider="claude", work_dir=str(tmp_path / "work"), developer_features={"strategy_signals": 1, "backtest_details": 1},
               codex=dict(home=str(make_login(tmp_path / "login")), command=str(codex_stub.install(tmp_path / "bin")), own_data=True))
    assert main(["agent", "run", "--instance", str(inst.path), "--role", "developer", "--store", "curated", "--assignment", "developer_open.md",
                 "--model", MODEL, "--provider", "codex"]) == 0, capsys.readouterr().err
    assert seen == [True, False] and started[0]["features"] == started[1]["features"] != {}
    assert all(run["measured_with"]["settings"].items() >= {"strategy_signals": "strength", "backtest_details": True}.items() for run in started)
    assert "at least 0.25 t a year" in json.dumps(model.requests[0])


def test_a_run_on_own_data_about_a_named_signal(tmp_path, scripted, capsys):
    """The dry run's ledger is empty, so the signal's name is filled in before it."""
    answer, seen = scripted
    model = answer(["Done."])
    inst = make_instance(tmp_path / "inst")
    set_config(inst, "agents", provider="claude", work_dir=str(tmp_path / "work"),
               codex=dict(home=str(make_login(tmp_path / "login")), command=str(codex_stub.install(tmp_path / "bin")), own_data=True))
    sid = Ledger(inst.ledger_dir).write_signal({"store": "disguised"}, "def signal(data):\n    return None\n")["signal_id"]
    about = dict(role="developer", assignment="developer_one.md")
    assert own_run(inst, **about) != 0 and "needs --signal" in capsys.readouterr().err
    assert own_run(inst, "--signal", "sig-9999", **about) != 0 and "no signal 'sig-9999'" in capsys.readouterr().err and seen == []
    assert own_run(inst, "--signal", sid, **about) == 0, capsys.readouterr().err
    assert seen == [True, False] and sid in json.dumps(model.requests[0]["input"])


def test_no_session_after_the_plans_limit(tmp_path, scripted, capsys):
    answer, seen = scripted
    answer((429, {"error": {"type": "usage_limit_reached", "message": "used up"}},
            {"x-codex-primary-used-percent": "100", "x-codex-primary-window-minutes": "300", "x-codex-primary-reset-at": "1798430000"}))
    out = tmp_path / "out"
    main(["agent", "bench", "--out", str(out), "--setup", str(set_up(tmp_path, codex_stub.install(tmp_path / "bin"))), "--model", MODEL,
          "--provider", "codex", "--runs", "3", "--parallel", "1"])
    card = json.loads((out / "scorecard.json").read_text())
    runs = [r for cell in card["cells"]["setup"].values() for r in cell["runs"]]
    assert [r["ended"] for r in runs] == ["error"] + ["not run"] * (len(runs) - 1) and not any(r["scored"] for r in runs)
    assert seen == [True, False] and "it resets at 2026-12-28 03:53 UTC" in (out / "trials/setup/planted/report.txt").read_text()


def test_a_dry_run_that_differs_starts_nothing(tmp_path, scripted, capsys):
    answer, seen = scripted
    out = tmp_path / "out"
    stub = codex_stub.install(tmp_path / "bin", tool="shell")
    assert main(["agent", "bench", "--out", str(out), "--setup", str(set_up(tmp_path, stub)), "--model", MODEL, "--provider", "codex", "--smoke",
                 "--parallel", "1"]) != 0
    assert "unexpected tool(s): shell" in capsys.readouterr().err and seen == [True] and not out.exists()


# ---------- small parts ----------

def test_credits_reset_times_and_texts():
    assert credits("gpt-6.2-sol", dict(input_tokens=1_000_000, cache_creation_input_tokens=1_000_000, cache_read_input_tokens=1_000_000,
                                       output_tokens=1_000_000, reasoning_output_tokens=900_000)) == 352.5
    assert credits("unknown", dict(input_tokens=1)) is None
    limits = {"primary": dict(used_percent=100, resets_at=1798430000), "secondary": dict(used_percent=40, resets_at=1798930000)}
    assert reset_time(limits) == "2026-12-28 03:53 UTC" and reset_time({}) is None and reset_time(None) is None
    assert safe("refused eyJhbGciOiJub25lIn0.eyJzdWIiOiIxMjM0NTY3ODkwIn0.sig for some.one@example.com, retry") == "refused [left out] for [left out] retry"


def test_the_record_gives_no_account(tmp_path):
    folder = tmp_path / "sessions/2026/12/27"
    folder.mkdir(parents=True)
    lines = [dict(type="session_meta", payload=dict(creator_account_id=SECRET)), dict(type="event_msg", payload=dict(
        type="token_count", rate_limits=dict(primary=dict(used_percent=3.0, window_minutes=300, resets_at=1, extra=SECRET), plan_type=SECRET)))]
    (folder / "rollout-1.jsonl").write_text("\n".join(map(json.dumps, lines)) + "\n" + '{"half": ')
    record = Record(tmp_path)
    record.read()
    assert SECRET not in repr(vars(record)) and record.limits == {"primary": dict(used_percent=3.0, window_minutes=300, resets_at=1)}
    assert not record.foreign and record.rest
