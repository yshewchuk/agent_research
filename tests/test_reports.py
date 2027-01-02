"""Reports behind summaries (engine/tools/reports.py): who may open which, and that what is opened is the whole result. Nothing here needs a
sandbox. What the summaries say is in tests/test_summaries.py."""
import fcntl
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from engine import tools
from engine.agents import agent_tool_names
from engine.agents.launcher import run_agent
from engine.agents.toolserver import ToolSession, tool_definitions
from engine.instance import REPO_ROOT
from engine.ledger import Ledger
from engine.runs import end_run, start_run
from engine.storage import open_storage
from engine.tools import reports, summaries
from engine.tools.common import Rejected
from engine.tools.reports import FOLDER, IN_SHORT, LOG, SETTING, TOLD, TOOL, Reports, clean_up, cut, size
from tests import agent_stub
from tests.agentkit import holding, make_instance, use_stub
from tests.stores import set_config


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return make_instance(tmp_path_factory.mktemp("reports") / "inst")


@pytest.fixture
def session(base):
    """session(role, on=True): a new session of its own."""
    started = []

    def start(role="developer", on=True):
        set_config(base, "research", **{SETTING: on})
        started.append(start_run(base, open_storage(base), role, "disguised")["id"])
        return ToolSession(base, started[-1])
    yield start
    set_config(base, "research", **{SETTING: False})
    for run in started:
        end_run(base, run)


def ask(session, name, **args) -> dict:
    doc = session.call(name, args).document
    assert doc["status"] == "ok", doc
    return doc["result"]


def refused(asking, **args) -> str:
    doc = asking.call(TOOL, args).document
    assert doc["status"] == "rejected" and "result" not in doc, doc
    return doc["rejection"]["message"]


# ---------- the switch ----------

@pytest.mark.parametrize("role", ["finder", "developer"])
@pytest.mark.parametrize("store", ["curated", "intraday"])
def test_the_tool_is_offered_with_the_switch_alone_and_every_provider_gets_the_same_list(role, store):
    def record(**settings):
        return {"role": role, "store": store, "measured_with": {"settings": settings}}

    without, off, on = (tool_definitions(role, store, r) for r in (None, record(**{SETTING: False}), record(**{SETTING: True})))
    assert off == without and TOOL not in {t.name for t in off} and "report" not in str([t.input_schema for t in off if t.name == "test_signal"])
    assert [t.name for t in on] == [*(t.name for t in off), TOOL]
    for before, now in zip(off, on):
        if before.name not in IN_SHORT:
            assert before == now
            continue
        assert now.description == before.description + IN_SHORT[before.name]
        fields = {k: v for k, v in before.input_schema["properties"].items() if k != "short"}
        assert now.input_schema == {**before.input_schema, "properties": fields}
    # Claude Code is allowed these by name, Codex checks the list it was given, and API sessions are sent the definitions
    assert agent_tool_names(role, record(**{SETTING: True})) == [f"mcp__research__{t.name}" for t in on]
    assert not any(word in " ".join((*IN_SHORT.values(), reports.DESCRIPTION, TOLD)).lower() for word in ("half", "drawn", "token", "no need", "only if"))


def test_an_evaluator_never_has_it(session):
    record = {"role": "evaluator", "measured_with": {"settings": {SETTING: True}}}
    assert not reports.on(record) and TOOL not in tools.tools_for("evaluator", record)
    evaluator = session("evaluator")
    assert evaluator.reports is None and "report" not in ask(evaluator, "list_universe")


def test_without_the_switch_a_reply_is_what_the_tool_gave(session, base):
    off = session(on=False)
    for name in ("list_universe", "search_ledger"):
        doc = off.call(name, {}).document
        assert doc["result"] == tools.call_tool(base, off.run_id, name, {})["result"] and set(doc) == {
            "tool", "run", "trial_id", "status", "trials", "result", "run_totals", "budget"}
    assert off.call(TOOL, {"report": "r1"}).failed and not Reports(base, off.run_id).folder.exists()
    with pytest.raises(tools.ToolError):
        tools.call_tool(base, off.run_id, TOOL, {"report": "r1"})


# ---------- a report ----------

def test_a_report_is_the_result_without_the_switch_key_by_key_and_its_sections_make_the_whole(session, base):
    for role in ("finder", "developer"):
        on, off = session(role), session(role, on=False)
        short, full = ask(on, "list_universe"), ask(off, "list_universe")
        about = short["report"]
        assert about["number"] == "r1" and about["characters"] == size(full) and size(short) < size(full)
        whole = ask(on, TOOL, report="r1")
        assert whole == {"report": "r1", "tool": "list_universe", "sections": "all", "content": full}
        parts = {name: ask(on, TOOL, report="r1", sections=[name]) for name in about["sections"]}
        assert all(size(part["content"]) == about["sections"][name] and part["sections"] == [name] for name, part in parts.items())
        together = ask(on, TOOL, report="r1", sections=[*reversed(about["sections"])])
        assert json.dumps(together["content"]) == json.dumps(full)
        assert sum(about["sections"].values()) < 1.05 * size(full) + 400                       # and hardly anything stands in two of them


def leaves(document, at=()):
    """{path: value} of a result."""
    if isinstance(document, (dict, list)) and document:
        for key, value in document.items() if isinstance(document, dict) else enumerate(document):
            yield from leaves(value, (*at, key))
    else:
        yield at, document


@pytest.mark.parametrize("document", [
    {"a": {"b": list(range(300)), "c": 1, "d": {}}, "e": "x" * 500, "f": None, "g": []}, {"a": {"b": {"c": "y" * 900, "d": [1]}, "e": 2}}, {}, {"z": 0}])
def test_sections_hold_every_part_once(document):
    sections = summaries.sections_of(document, ("a", "a.b"))
    paths = [tuple(path) for of in sections.values() for path in of]
    assert len(set(paths)) == len(paths) and cut(document, paths) == document
    assert [leaf for path in paths for leaf in leaves(cut(document, [path]))] and sorted(str(leaf) for path in paths for leaf in leaves(cut(document, [path]))) == sorted(
        map(str, leaves(document))) if document else not paths


def test_a_report_costs_nothing_and_is_nowhere_in_the_ledger(session, base):
    on, ledger = session(), Ledger(base.ledger_dir)
    full = tools.call_tool(base, on.run_id, "list_universe")["result"]
    ask(on, "list_universe")
    before, calls, left = ledger.trials(on.run_id), ledger.run_totals(on.run_id), on.remaining()
    for args in ({"report": "r1"}, {"report": "r1", "sections": ["interface.ta"]}, {"report": "r9"}, {"wrong": 1}):
        doc = on.call(TOOL, args).document
        assert doc["trials"] == 0 and "trial_id" not in doc
    assert ledger.trials(on.run_id) == before and ledger.run_totals(on.run_id) == calls and on.remaining() == left
    words = next(text for text in full["interface"]["ta"]["volatility"].values() if len(text) > 30)       # in no summary
    assert holding(base.reports_dir, json.dumps(words, ensure_ascii=False)[1:-1]) and not holding(base.ledger_dir, words)
    assert ask(on, "search_ledger", query="r1")["counts"] == {"signals": 0, "nothing_found": 0, "strategies": 0, "declines": 0}


# ---------- one session's reports are its own ----------

ODD = ["R1", "r01", "r0", "r-1", "r 1", "1", "r1.json", "r1\n/r1", "r1/../r1", "../reply_reports/r1", "./r1", "log", LOG, "r1;r2", "r\u0661", "r1\x00", "r1e0",
       "r9999999", "*", "r*", "r[1]", "~/r1"]


def test_no_session_can_open_what_another_was_given(session, base):
    mine, other = session(), session("finder")
    for _ in range(2):
        ask(mine, "list_universe")
    assert refused(other, report="r1") == "this session has no reports yet"
    ask(other, "list_universe")
    assert "test_signal" in str(ask(other, TOOL, report="r1")) and "submit_strategy" in str(ask(mine, TOOL, report="r1"))
    assert refused(other, report="r2") == "this session has no such report; it has r1"
    folders = [str(Reports(base, mine.run_id).folder / "r2"), str(Reports(base, mine.run_id).folder / "r2.json"), mine.run_id, f"{mine.run_id}/r2",
               f"../../{mine.run_id}/reply_reports/r2"]
    for number in (*ODD, *folders, f"{'../' * 9}etc/passwd"):
        assert mine.run_id not in (said := refused(other, report=number)) or len(number) > 20, number
        assert "r2" not in said.partition("it has")[2]
    for wrong in (1, None, True, ["r1"], {"run": mine.run_id}):
        refused(other, report=wrong)
    for more in ({"run": mine.run_id}, {"path": "/"}, {"session": mine.run_id}):
        assert "unknown input field" in refused(other, report="r1", **more)
    for names in ([], "interface", [1], ["nothing"], ["../r1"], ["interface.ta", "__class__"]):
        refused(other, report="r1", sections=names)


def test_a_file_that_was_not_made_here_for_this_session_is_not_read(session, base):
    mine, other = session(), session()
    for one in (mine, other):
        ask(one, "list_universe")
    ask(mine, "list_universe")
    theirs, own = Reports(base, mine.run_id), Reports(base, other.run_id)
    own.note(given="r2", tool="list_universe", sections={}, characters=1, summary_characters=1)
    place, target = own.folder / "r2.json", theirs.folder / "r2.json"

    def fifo():
        os.mkfifo(place)
    for put in (lambda: place.symlink_to(target), lambda: os.link(target, place), lambda: place.write_bytes(target.read_bytes()), place.mkdir, fifo,
                lambda: place.write_text("{"), lambda: place.write_text("[]"), lambda: None,
                lambda: place.write_bytes(target.read_bytes().replace(mine.run_id.encode(), other.run_id.encode()).replace(b'"r2"', b'"r3"', 1))):
        put()
        assert refused(other, report="r2").startswith(f"report r2 {'can no longer be read' if os.path.lexists(place) else 'is no longer kept'}")
        place.rmdir() if place.is_dir() and not place.is_symlink() else place.unlink(missing_ok=True)
    # nor through a folder that leads to another session's
    own.folder.rename(own.folder.with_name("away"))
    own.folder.symlink_to(theirs.folder)
    with pytest.raises(Rejected):
        own.open("r1")
    own.folder.unlink()
    own.folder.with_name("away").rename(own.folder)
    assert own.open("r1")["run"] == other.run_id
    assert (own.folder.stat().st_mode & 0o777, (own.folder / "r1.json").stat().st_mode & 0o777, own.log_file.stat().st_mode & 0o777) == (0o700, 0o600, 0o600)


# ---------- what goes wrong ----------

def test_a_report_that_was_not_finished_cannot_be_read_and_the_agent_gets_the_whole_result(session, base, monkeypatch):
    on = session()
    full, kept = tools.call_tool(base, on.run_id, "list_universe")["result"], Reports(base, on.run_id)
    real = json.dump

    def breaks(document, fh, **more):
        fh.write(json.dumps(document)[:1000])
        raise OSError("disk full")
    for where, name, failing in ((reports.json, "dump", breaks), (reports.os, "replace", lambda *a: breaks({}, SimpleNamespace(write=len))),
                                 (summaries, "of_universe", lambda full: {}["x"])):
        with monkeypatch.context() as m:
            m.setattr(where, name, failing)
            assert ask(on, "list_universe") == full
        assert refused(on, report="r1") == "this session has no reports yet" and not list(kept.folder.glob("r*") if kept.folder.exists() else ())
        assert not list(kept.folder.glob("*.part"))
    assert json.dump is real
    # cut off between the file and its line, and in the middle of the line: the number is given out again
    ask(on, "list_universe")
    (kept.folder / "r2.json").write_text("left over")
    with open(kept.log_file, "a") as fh:
        fh.write('{"given": "r2", "tool": "list_un')
    assert refused(on, report="r2") == "this session has no such report; it has r1"
    assert ask(on, "list_universe")["report"]["number"] == "r2" and ask(on, TOOL, report="r2")["content"] == full
    assert ask(on, TOOL, report="r1")["content"] == full


def test_a_call_that_ends_after_the_sessions_time_leaves_no_report(session, base):
    on = session()
    result = {"claim": "return", "x": list(range(5000))}
    on.time = SimpleNamespace(over=lambda: True)
    doc = {"tool": "run_research_backtest", "status": "ok", "result": result}
    on._in_short(doc, {})
    assert doc["result"] is result and not Reports(base, on.run_id).folder.exists()
    doc = {"tool": "list_universe", "status": "ok", "result": tools.call_tool(base, on.run_id, "list_universe")["result"]}
    on._in_short(doc, {})                       # this one is no new work, and the agent still gets its answer
    assert doc["result"]["report"]["number"] == "r1"


def test_a_short_result_comes_whole_without_a_report(session, base):
    on = session()
    found = ask(on, "search_ledger")
    assert "report" not in found and found["detail"] == ask(session(on=False), "search_ledger")["detail"]
    given = Reports(base, on.run_id).keep("search_ledger", {"a": 1}, {"general": [["a"]]}, {"a": 1}, "nothing")
    assert given == {"a": 1} and not Reports(base, on.run_id).given()


def test_calls_sent_together_get_numbers_of_their_own(session, base):
    on = session()
    with ThreadPoolExecutor(8) as pool:
        found = list(pool.map(lambda k: ask(on, "list_universe")["report"]["number"], range(16)))
    assert sorted(found) == sorted(f"r{k}" for k in range(1, 17)) and list(Reports(base, on.run_id).given()) == [f"r{k}" for k in range(1, 17)]


# ---------- reports of sessions long over ----------

NOW = time.time()
DAY = 86400


def aged(run: Reports, days: float, log_days: float | None = None) -> int:
    """Make the run's reports unused for so many days, and give their bytes. `log_days`: another age of the log, as after a reading."""
    files = [*run.folder.iterdir()]
    for path, old in (*((f, days) for f in files), (run.folder, days), (run.log_file, days if log_days is None else log_days)):
        os.utime(path, (NOW - old * DAY,) * 2)
    return sum(f.stat().st_size for f in files)


def left_by(inst, name: str, days: float, log_days: float | None = None) -> int:
    """The report folder of a session that is over, with one report and what else lies there."""
    run = Reports(inst, name)
    run.keep("list_universe", {"x": "y" * 5000}, {"x": [["x"]]}, {}, "x")
    for other in ("transcript.jsonl", "summary.json"):
        (run.folder.parent / other).write_text("kept")
    return aged(run, days, log_days)


def test_reports_unused_for_a_fortnight_go_and_nothing_else_of_the_run(tmp_path):
    inst = make_instance(tmp_path / "inst")
    assert clean_up(inst, NOW) == (0, 0)
    sizes = {name: left_by(inst, name, *days) for name, days in (("over", (15,)), ("read-since", (15, 13)), ("new", (13,)))}
    (Reports(inst, "over").folder / "half.part").write_text("z" * 7)            # of a machine that stopped
    os.utime(Reports(inst, "over").folder / "half.part", (0, 0))
    os.utime(Reports(inst, "over").folder, (NOW - 15 * DAY,) * 2)
    (inst.reports_dir / "runs" / "without").mkdir()
    before = Reports(inst, "over").given()
    set_config(inst, "data", kept_reports_days=16)
    assert clean_up(inst, NOW) == (sum(sizes.values()) + 7, 0)
    data = inst.load_config("data")
    del data["kept_reports_days"]
    (inst.path / "config" / "data.yaml").write_text(json.dumps(data))           # JSON is YAML too
    assert clean_up(inst, NOW) == (sizes["read-since"] + sizes["new"], sizes["over"] + 7)
    over = Reports(inst, "over")
    assert sorted(p.name for p in over.folder.parent.iterdir()) == sorted([LOG, "summary.json", "transcript.jsonl"])
    assert over.given() == before and reports.for_the_owner(inst, "over")["given"] == 1
    with pytest.raises(Rejected, match="report r1 is no longer kept"):
        over.open("r1")
    assert over.keep("list_universe", {"x": "y" * 5000}, {"x": [["x"]]}, {}, "x")["report"]["number"] == "r2" and over.open("r2")
    assert all(Reports(inst, name).open("r1") for name in ("read-since", "new"))


def test_no_report_of_a_running_session_goes_however_old_and_those_of_one_that_was_cut_off_do(tmp_path):
    """With the tool server that a session has. The run stays open in the ledger all the time."""
    inst = make_instance(tmp_path / "inst")
    set_config(inst, "research", **{SETTING: True})
    record = start_run(inst, open_storage(inst), "developer", "disguised")
    run = Reports(inst, record["id"])
    server = subprocess.Popen([sys.executable, "-m", "engine.cli", "tool-server", "--run", record["id"], "--instance", str(inst.path)], cwd=REPO_ROOT,
                              stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        until = time.monotonic() + 120
        while free(run.folder.parent):
            assert server.poll() is None and time.monotonic() < until
            time.sleep(0.1)
        takes = left_by(inst, record["id"], 400)
        assert clean_up(inst, NOW) == (takes, 0) and run.open("r1")
    finally:
        server.kill()
        server.wait()
        server.stdin.close()
    assert Ledger(inst.ledger_dir).read_run(record["id"])["status"] == "open"
    assert clean_up(inst, NOW) == (0, takes) and not run.folder.exists()
    # a session within this process, which has given no report since it began
    on = ToolSession(inst, record["id"])
    left_by(inst, record["id"], 400)
    assert clean_up(inst, NOW)[1] == 0 and refused(on, report="r1").startswith("report r1 is no longer kept") and ask(on, TOOL, report="r2")
    aged(run, 400)
    del on
    assert clean_up(inst, NOW)[1] > 0
    end_run(inst, record["id"])


def free(folder) -> bool:
    """Whether nobody holds the folder's lock."""
    if not folder.exists():
        return True
    fd = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
    finally:
        os.close(fd)


def test_the_clean_up_follows_no_link_and_stays_in_the_runs_folder(tmp_path):
    inst = make_instance(tmp_path / "inst")
    left_by(inst, "away", 400)
    runs = inst.reports_dir / "runs"
    outside = tmp_path / "outside"
    (runs / "away").rename(outside)                                             # with a folder of reports in it
    os.utime(outside / FOLDER, (0, 0))
    (runs / "a-link").symlink_to(outside)
    (runs / "to-its-reports").mkdir()
    (runs / "to-its-reports" / FOLDER).symlink_to(outside / FOLDER)
    (runs / "a-file").mkdir()
    (runs / "a-file" / FOLDER).write_text("x")
    (runs / FOLDER).mkdir()                                                     # not within a run's folder
    (runs / FOLDER / "r1.json").write_text("x")
    before = sorted(str(p) for p in (*outside.rglob("*"), *runs.rglob("*")))
    assert clean_up(inst, NOW) == (0, 0) and sorted(str(p) for p in (*outside.rglob("*"), *runs.rglob("*"))) == before
    # a link among the reports goes, and what it leads to stays
    left_by(inst, "over", 400)
    folder = Reports(inst, "over").folder
    (folder / "r2.json").symlink_to(outside / FOLDER / "r1.json")
    (folder / "deeper").symlink_to(outside)
    for link in ("r2.json", "deeper"):
        os.utime(folder / link, (0, 0), follow_symlinks=False)
    os.utime(folder, (0, 0))
    assert clean_up(inst, NOW)[1] > 0 and not folder.exists()
    assert sorted(str(p) for p in outside.rglob("*")) == [p for p in before if p.startswith(f"{outside}/")]


def test_two_clean_ups_at_a_time_do_it_once(tmp_path):
    inst = make_instance(tmp_path / "inst")
    takes = sum(left_by(inst, f"run-{k}", 20 if k % 4 else 1) for k in range(80))
    with ProcessPoolExecutor(4) as pool:
        done = list(pool.map(clean_up, [inst] * 8, [NOW] * 8))
    left, _ = clean_up(inst, NOW)
    assert sum(deleted for _, deleted in done) == takes - left > 0 == clean_up(inst, NOW)[1]
    assert sorted(p.parent.name for p in (inst.reports_dir / "runs").glob(f"*/{FOLDER}")) == sorted(f"run-{k}" for k in range(0, 80, 4))
    left_by(inst, "run-1", 20)
    fd = os.open(inst.reports_dir / "runs" / "run-1", os.O_RDONLY)              # one is at it
    fcntl.flock(fd, fcntl.LOCK_EX)
    assert clean_up(inst, NOW)[1] == 0
    os.close(fd)
    assert clean_up(inst, NOW)[1] > 0


# ---------- for the owner ----------

def test_the_owner_sees_what_was_given_and_what_was_opened(tmp_path):
    inst = make_instance(tmp_path / "inst")
    set_config(inst, "research", **{SETTING: True})
    calls = [["list_universe", {}], ["list_universe", {}], [TOOL, {"report": "r2", "sections": ["interface.ta", "interface.data"]}], [TOOL, {"report": "r2"}],
             [TOOL, {"report": "r7"}]]
    stub = use_stub(inst, tmp_path / "stub", {"mode": "tools", "calls": calls}, tmp_path / "work")
    budgets = inst.load_config("budgets")
    budgets["models"]["strategy_developer"] = budgets["models"]["signal_finder"]
    set_config(inst, "budgets", **budgets)
    summary = run_agent(inst, "developer", "disguised", "developer_open.md")
    assert summary["ended"] == "finished" and summary["tool_calls"]["total"] == 2, summary          # the two list_universe
    found = summary[SETTING]
    given = list(Reports(inst, summary["run"]).given().values())
    assert found == {"given": 2, "opened": 1, "refused": 1, "what_was_opened": {"r2": {"tool": "list_universe", "times": 2, "sections": ["interface.data", "interface.ta", "all"]}},
                     "characters_in_summaries": sum(g["summary_characters"] for g in given), "characters_in_reports_opened": found["characters_in_reports_opened"],
                     "characters_in_full_results": sum(g["characters"] for g in given)}
    assert found["characters_in_reports_opened"] > given[1]["characters"]
    seen, = agent_stub.observed(stub)
    assert TOLD in str(seen) and "drew" not in TOLD
    # and a session without it is told nothing and has nothing in its summary
    set_config(inst, "research", **{SETTING: False})
    agent_stub.set_scenario(stub, {"mode": "tools", "calls": [["report_nothing_found", {"summary": "s", "reasons": "r"}]]})
    other = run_agent(inst, "finder", "disguised", "finder_open.md")
    assert SETTING not in other and TOLD not in str(agent_stub.observed(stub)[-1]) and reports.for_the_owner(inst, other["run"]) is None

