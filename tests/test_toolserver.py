"""The tool server, driven by a real MCP client over stdio against a synthetic instance on
the local storage backend. The tests that submit code need the runner's sandbox and are
skipped without it; the others use only tools that run no submitted code."""
import base64
import json
import subprocess
import sys
from pathlib import Path

import anyio
import pytest
from mcp import Client, StdioServerParameters

from engine import tools
from engine.agents import ROLE_TOOLS
from engine.agents.toolserver import BUDGET_MESSAGE, ENGINE_FAILURE_MESSAGE, TOOL_SPECS, Scrubber, ToolSession
from engine.instance import REPO_ROOT
from engine.ledger import Ledger
from engine.runs import end_run, start_run
from engine.sandbox import lockdown
from engine.storage import open_storage
from engine.tools import TOOL_NAMES
from tests.agentkit import make_instance, set_budget
from tests.stores import set_config

SUPPORT = lockdown.support()
needs_sandbox = pytest.mark.skipif(
    not SUPPORT["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(SUPPORT["missing"]))

FINDER = ["list_universe", "explore", "chart", "test_signal", "register_signal", "correct_signal", "search_ledger",
          "report_nothing_found", "request_tool"]
CHART = {"series": [{"symbol": "AAA"}, {"symbol": "BBB"}], "rebase": True, "ratio": True}
SPREAD = """\
def signal(data):
    ratio = np.log(data.series('AAA') / data.series('BBB'))
    return -ta.zscore(ratio, 30)
"""
PAIR_OUTCOME = {"kind": "forward_relative_return", "symbol": "AAA", "symbol_b": "BBB", "horizon": 5}


def server_for(inst, run_id) -> StdioServerParameters:
    return StdioServerParameters(command=sys.executable, args=["-m", "engine.agents.toolserver", "--run", run_id,
                                                               "--instance", str(inst.path)])


def with_client(inst, run_id, work):
    """Run `work(client)` against a tool server started for the run, over stdio."""
    async def main():
        async with Client(server_for(inst, run_id)) as client:
            return await work(client)
    return anyio.run(main)


async def call(client, name, args=None):
    """One call: (the JSON document, the whole result)."""
    result = await client.call_tool(name, args or {})
    assert result.content[0].type == "text"
    return json.loads(result.content[0].text), result


def new_run(inst, store="disguised") -> str:
    return start_run(inst, open_storage(inst), "finder", store)["id"]


@pytest.fixture
def inst(tmp_path):
    return make_instance(tmp_path / "inst")


# ---------- what is offered ----------

def test_the_server_offers_exactly_the_finders_tools(inst):
    run_id = new_run(inst)

    async def work(client):
        return await client.list_tools(), client.server_capabilities, client.server_info

    listed, capabilities, info = with_client(inst, run_id, work)
    assert [t.name for t in listed.tools] == FINDER == list(ROLE_TOOLS["finder"]) and set(FINDER) < set(TOOL_NAMES)
    assert info.name == "research"
    assert capabilities.tools is not None and capabilities.resources is None and capabilities.prompts is None
    for tool in listed.tools:
        schema = tool.input_schema
        assert schema["type"] == "object" and schema["additionalProperties"] is False
        assert len(tool.description) > 200 and "trial" in tool.description       # every description says what it costs
        # no input can choose another run, role, store or instance
        assert not {"run", "run_id", "role", "store", "instance", "path"} & set(schema["properties"])
    by_name = {t.name: t for t in listed.tools}
    assert by_name["list_universe"].input_schema["properties"] == {}
    assert by_name["explore"].input_schema["required"] == ["code"]
    assert by_name["test_signal"].input_schema["required"] == ["code", "outcome"]
    assert by_name["register_signal"].input_schema["required"] == ["trial_id", "title", "predicts", "reason"]
    assert by_name["report_nothing_found"].input_schema["required"] == ["summary", "reasons"]
    for name in ("explore", "chart", "test_signal"):                              # one short example of the code's shape
        assert f"def {'signal' if name == 'test_signal' else name}(data):" in by_name[name].description
    end_run(inst, run_id)


def test_the_server_offers_exactly_the_developers_tools(inst):
    run_id = start_run(inst, open_storage(inst), "developer", "disguised")["id"]

    async def work(client):
        return await client.list_tools()

    listed = with_client(inst, run_id, work)
    assert [t.name for t in listed.tools] == list(ROLE_TOOLS["developer"]) == [
        "list_universe", "search_ledger", "explore", "chart", "check_constraints", "run_research_backtest",
        "submit_strategy", "decline", "request_tool"]
    by_name = {t.name: t for t in listed.tools}
    for tool in listed.tools:
        schema = tool.input_schema
        assert schema["type"] == "object" and schema["additionalProperties"] is False
        assert len(tool.description) > 200 and "trial" in tool.description
        assert not {"run", "run_id", "role", "store", "instance", "path"} & set(schema["properties"])
    assert "`account`" in by_name["list_universe"].description and "outcome menu" not in by_name["list_universe"].description
    assert by_name["run_research_backtest"].input_schema["required"] == ["code"]
    assert by_name["submit_strategy"].input_schema["required"] == ["code", "title", "description", "rationale"]
    assert by_name["decline"].input_schema["required"] == ["signal_ids", "reasons", "tried"]
    for name in ("check_constraints", "run_research_backtest"):
        assert "decide(data, state, params)" in by_name[name].description
    end_run(inst, run_id)


def test_descriptions_are_written_for_every_tool_of_every_role():
    for role, names in ROLE_TOOLS.items():
        assert set(names) <= set(TOOL_SPECS), role


def test_the_statuses_a_card_can_have_are_the_ones_the_agent_is_told_about():
    from engine.tools.signals import COMPARED_STATUSES
    for status in (*COMPARED_STATUSES, "duplicate"):
        assert f"`{status}`" in TOOL_SPECS["register_signal"]["description"], status
    assert "`not_compared_with`" in TOOL_SPECS["register_signal"]["description"]


VALID = {
    "review_code": {"strategy_id": "str-0001", "finding": "clean"},
    "evaluate": {"strategy_id": "str-0001"},
    "read_submission": {"strategy_id": "str-0001"},
    "search_ledger": {},
    "chart": {"series": [{"symbol": "AAA"}]},
    "test_signal": {"code": SPREAD, "outcome": PAIR_OUTCOME},
    "register_signal": {"trial_id": "t", "title": "t", "predicts": "p", "reason": "r"},
    "correct_signal": {"signal_id": "sig-0001", "correction": "c"},
    "report_nothing_found": {"summary": "s", "reasons": "r", "tried": "t"},
    "submit_strategy": {"code": "x", "title": "t", "description": "d", "rationale": "r"},
    "decline": {"signal_ids": ["sig-0001"], "reasons": "r", "tried": "t"},
    "run_research_backtest": {"code": "x"},
    "request_tool": {"need": "n", "why": "w"},
}
DEVELOPER_ONLY = ("submit_strategy", "decline", "run_research_backtest")
LIMITED = [(name, field, spec["maxLength"]) for name in sorted(TOOL_SPECS)
           for field, spec in TOOL_SPECS[name]["schema"]["properties"].items() if "maxLength" in spec]


def test_every_text_field_of_the_closing_tools_states_a_limit():
    assert {(name, field) for name, field, _ in LIMITED} == {
        ("review_code", "strategy_id"), ("review_code", "notes"), ("evaluate", "strategy_id"),
        ("read_submission", "strategy_id"),
        ("search_ledger", "query"), ("chart", "title"), ("test_signal", "note"),
        ("register_signal", "trial_id"), ("register_signal", "title"), ("register_signal", "predicts"),
        ("register_signal", "reason"), ("register_signal", "notes"),
        ("correct_signal", "signal_id"), ("correct_signal", "correction"),
        ("report_nothing_found", "summary"), ("report_nothing_found", "reasons"), ("report_nothing_found", "tried"),
        ("search_ledger", "id"), ("submit_strategy", "title"), ("submit_strategy", "description"),
        ("submit_strategy", "rationale"), ("decline", "reasons"), ("decline", "tried"),
        ("run_research_backtest", "tries"),
        ("request_tool", "need"), ("request_tool", "why"), ("request_tool", "title")}


@pytest.mark.parametrize("name, field, limit", LIMITED, ids=lambda v: str(v))
def test_the_text_limits_in_the_schemas_are_the_engines(inst, name, field, limit):
    """The schema tells the agent the limit; the engine enforces it. This keeps the two equal."""
    role = "developer" if name in DEVELOPER_ONLY else "finder" if name in ROLE_TOOLS["finder"] else "evaluator"
    run_id = start_run(inst, open_storage(inst), role, "disguised")["id"]
    doc = tools.call_tool(inst, run_id, name, dict(VALID[name], **{field: "x" * (limit + 1)}))
    assert doc["status"] == "rejected" and doc["rejection"]["check"] == "input"
    assert doc["rejection"]["message"] == f"{field} is longer than {limit} characters"
    assert f"At most {limit} characters." in TOOL_SPECS[name]["schema"]["properties"][field]["description"]
    end_run(inst, run_id)


def test_fields_that_ran_together_are_pointed_out(inst):
    """Seen with a real model: a long text field closed with the wrong mark swallows the next field."""
    run_id = new_run(inst)
    session = ToolSession(inst, run_id)
    swallowed = {"summary": 'nothing held up</summary>\n<parameter name="reasons">too thin to defend'}
    doc = session.call("report_nothing_found", swallowed).document
    assert doc["status"] == "rejected" and doc["rejection"]["message"] == "reasons is required and must be text"
    assert doc["hint"] == ("The text sent as `summary` contains the start of another field, `reasons`: the two ran together "
                           "when the call was written, so `reasons` did not arrive as a field of its own. Send the call "
                           "again with each field separate.")
    plain = session.call("report_nothing_found", {"summary": "nothing held up"}).document
    assert plain["status"] == "rejected" and "hint" not in plain
    assert "hint" not in session.call("search_ledger", {"query": "ratio < 1 and > 0"}).document
    done = session.call("report_nothing_found", {"summary": "s", "reasons": "r",
                                                 "tried": 'charts</tried>\n<parameter name="extra">more'}).document
    assert done["status"] == "ok" and done["hint"].endswith("The call was carried out with the text as it arrived.")
    assert "`tried` contains the start of another field, `extra`" in done["hint"]
    assert all("hint" not in entry for entry in Ledger(inst.ledger_dir).trials(run_id))     # a word to the agent only
    end_run(inst, run_id)


@needs_sandbox
def test_what_the_descriptions_say_about_rank_correlation_is_true(inst):
    """The descriptions say pandas' own Spearman option fails for two Series and name what to
    use. If this test fails because the option now works, take that sentence out of them."""
    for name in ("explore", "chart", "test_signal"):
        assert "`a.rank().corr(b.rank())`, not `a.corr(b, method='spearman')`" in TOOL_SPECS[name]["description"]
    run_id = new_run(inst)
    pair = "    a, b = data.series('AAA').pct_change(), data.series('BBB').pct_change()\n"
    fails = tools.explore(inst, run_id, {"code": "def explore(data):\n" + pair + "    return {'r': a.corr(b, method='spearman')}\n"})
    assert fails["status"] == "error" and fails["error"]["type"] == "ModuleNotFoundError"
    works = tools.explore(inst, run_id, {"code": "def explore(data):\n" + pair + "    return {'r': a.rank().corr(b.rank())}\n"})
    assert works["status"] == "ok" and 0.1 < works["result"]["table"]["rows"][0][0] < 1.0
    end_run(inst, run_id)


# ---------- every tool, and what the replies may not contain ----------

@needs_sandbox
def test_every_tool_answers_and_no_reply_says_where_the_agent_is(tmp_path):
    # the store is the one whose own name must never reach an agent
    inst = make_instance(tmp_path / "the-instance-name", store="noise")
    run_id = new_run(inst, "noise")
    record = Ledger(inst.ledger_dir).read_run(run_id)
    secret_path = str(inst.path / "cache" / record["working_copy"])

    async def work(client):
        replies = []

        async def do(name, args=None):
            doc, result = await call(client, name, args)
            replies.append((name, doc, result))
            return doc, result

        universe, _ = await do("list_universe")
        await do("search_ledger")
        table, _ = await do("explore", {"code": "def explore(data):\n    return data.frame().pct_change().corr().round(3)\n"})
        tables, _ = await do("explore", {"code": "def explore(data):\n    return {'one': pd.DataFrame({'n': [1]}, index=['a']), "
                                                 "'two': pd.DataFrame({'n': [2, 3]}, index=['b', 'b'])}\n"})
        picture, picture_result = await do("chart", CHART)
        await do("chart", {"code": "def chart(data):\n    return {'ratio': data.series('AAA') / data.series('BBB')}\n",
                           "title": "ratio"})
        tested, _ = await do("test_signal", {"code": SPREAD, "outcome": PAIR_OUTCOME, "note": "stretched ratio"})
        registered, _ = await do("register_signal", {
            "trial_id": tested["trial_id"], "title": "Stretched ratio of AAA to BBB",
            "predicts": "relative return of AAA against BBB over 5 bars", "reason": "the two share one path",
            "notes": f"found while working in {secret_path} of the-instance-name"})
        ledger, _ = await do("search_ledger", {"id": registered["result"]["signal_id"]})
        # the ways a call can go wrong
        await do("explore", {"code": "def explore(data):\n    raise ValueError('went wrong on purpose')\n"})
        await do("explore", {"code": "import os\ndef explore(data):\n    return {'cwd': os.getcwd()}\n"})
        await do("explore", {"code": "def explore(data):\n    return {'f': str(pd.__file__)[:40], 'g': str(pd.__file__)[40:80]}\n"})
        await do("test_signal", {"code": "def signal(data):\n    return data.series('AAA').shift(-1)\n", "outcome": PAIR_OUTCOME})
        await do("test_signal", {"code": SPREAD, "outcome": {"kind": "forward_return", "symbol": "ZZZ", "horizon": 5}})
        await do("register_signal", {"trial_id": "run-nothing-t0001", "title": "t", "predicts": "p", "reason": "r"})
        await do("chart", {"series": [{"symbol": "AAA"}], "code": "x"})
        await do("explore", {})
        await do("no_such_tool", {})
        closed, _ = await do("report_nothing_found", {"summary": "closing", "reasons": "to call every tool", "tried": "all"})
        await do("explore", {"code": "def explore(data):\n    return {'a': 1}\n"})          # after closing
        return replies, universe, table, tables, picture, picture_result, tested, registered, ledger, closed

    replies, universe, table, tables, picture, picture_result, tested, registered, ledger, closed = with_client(inst, run_id, work)

    # each tool did its job
    assert universe["status"] == "ok" and universe["result"]["store_kind"] == "disguised"
    assert [s["symbol"] for s in universe["result"]["symbols"]] == ["AAA", "BBB", "CCC"]
    assert table["status"] == "ok" and table["result"]["table"]["columns"] == ["row", "AAA", "BBB", "CCC"] and table["trials"] == 1
    assert [r[0] for r in table["result"]["table"]["rows"]] == ["AAA", "BBB", "CCC"]
    assert all(row[1 + i] == 1.0 for i, row in enumerate(table["result"]["table"]["rows"])) and "index" not in table["result"]["table"]
    assert {name: t["rows"] for name, t in tables["result"]["tables"].items()} == {"one": [["a", 1]], "two": [["b", 2], ["b", 3]]}
    assert picture["status"] == "ok" and picture["result"]["picture"] == "attached" and "path" not in picture["result"]
    assert [b.type for b in picture_result.content] == ["text", "image"]
    image = picture_result.content[1]
    assert image.mime_type == "image/png" and base64.b64decode(image.data)[:8] == b"\x89PNG\r\n\x1a\n"
    assert tested["status"] == "ok" and tested["trials"] == 1 and tested["result"]["measurements"]["rank_correlation"] > 0.05
    assert registered["status"] == "ok" and registered["result"]["status"] == "registered"
    assert ledger["result"]["item"]["signal_id"] == registered["result"]["signal_id"]
    assert closed["status"] == "ok" and closed["result"]["assignment"] == "closed"
    statuses = [(name, doc["status"], (doc.get("rejection") or doc.get("error") or {}).get("check")
                 or (doc.get("error") or {}).get("type")) for name, doc, _ in replies[9:]]
    assert statuses == [
        ("explore", "error", "ValueError"), ("explore", "rejected", "static"), ("explore", "rejected", "static"),
        ("test_signal", "rejected", "look_ahead"), ("test_signal", "rejected", "input"),
        ("register_signal", "rejected", "trial"), ("chart", "rejected", "input"), ("explore", "rejected", "input"),
        ("no_such_tool", "error", "EngineFailure"), ("report_nothing_found", "ok", None), ("explore", "rejected", "closed")]
    assert replies[17][2].is_error is True and all(not r.is_error for i, (_, _, r) in enumerate(replies) if i != 17)

    # the fields the test_signal description explains exist under those names
    m = tested["result"]["measurements"]
    for field in ("rank_correlation", "rank_correlation_range_90", "usable_bars", "independent_observations", "baseline",
                  "quintiles", "turnover", "stability", "registered", "coverage"):
        assert field in m and f"`{field}`" in TOOL_SPECS["test_signal"]["description"]
    for field in ("difference", "abs_difference", "partial_rank_correlation", "partial_rank_correlation_range_90"):
        assert field in m["baseline"] and f"`{field}`" in TOOL_SPECS["test_signal"]["description"]
    assert "free_form" in tested["result"]

    # every reply says what is left, and none says where the agent is or which store this is
    forbidden = [str(inst.path), inst.path.name, str(tmp_path), record["working_copy"], "workingcopy-", str(REPO_ROOT),
                 sys.prefix, "site-packages", "noise", "curated", "calibration", "control", "secrets", "/cache", "ledger/"]
    for name, doc, result in replies:
        assert set(doc["budget"]) >= {"calls_left", "trials_left"}, name
        for block in result.content:
            text = block.text if block.type == "text" else ""
            for word in forbidden:
                assert word not in text, f"{name}: the reply contains {word!r}"
    notes = ledger["result"]["item"]["notes"]
    assert notes == "found while working in [hidden] of [hidden]"

    # and the engine's own log is whole: every call, budget or not, is in it
    log = Ledger(inst.ledger_dir).trials(run_id)
    assert len(log) == len(replies) - 1                                  # all but the unknown tool
    end_run(inst, run_id)


def test_the_engines_own_failures_reach_the_agent_without_their_text(inst):
    run_id = new_run(inst)
    set_config(inst, "runner", runtime_dir="/nonexistent-runtime-for-this-test")

    async def work(client):
        return await call(client, "explore", {"code": "def explore(data):\n    return {'a': 1}\n"})

    doc, result = with_client(inst, run_id, work)
    assert doc["status"] == "error" and doc["trials"] == 0
    assert doc["error"] == {"type": "EngineFailure", "message": ENGINE_FAILURE_MESSAGE, "line": None}
    assert "nonexistent" not in result.content[0].text and "setup-runner" not in result.content[0].text
    logged = Ledger(inst.ledger_dir).trials(run_id)[-1]                  # the owner still has the real reason
    assert logged["error"]["type"] == "RunnerError"
    end_run(inst, run_id)


def test_the_scrubber_hides_paths_and_the_instance_name(tmp_path):
    inst = make_instance(tmp_path / "my-research-instance")
    scrub = Scrubber(inst)
    doc = {"a": f"see {inst.path}/cache/workingcopy-1/bars", "b": [f"{REPO_ROOT}/engine/tools/common.py", 3, None, True],
           f"{inst.path}": "key", "c": "the folder my-research-instance holds it", "d": "my-research-instances are plural",
           "e": {"f": str(inst.cache_dir / "jobs" / "job-1")},
           "g": f"copy ({inst.path}/a b) and '{inst.path}/c', then {inst.path}.",
           "h": f"the square{Path.home()} of it, but file://{Path.home()}/x and ={Path.home()}"}
    clean = scrub.clean(doc)
    assert clean == {"a": "see [hidden]", "b": ["[hidden]", 3, None, True], "[hidden]": "key",
                     "c": "the folder [hidden] holds it", "d": "my-research-instances are plural", "e": {"f": "[hidden]"},
                     "g": "copy ([hidden] b) and '[hidden]', then [hidden].",
                     "h": f"the square{Path.home()} of it, but file://[hidden] and =[hidden]"}


# ---------- the budget ----------

def test_a_used_up_budget_stops_exploring_and_testing_but_not_closing(inst):
    set_budget(inst, max_trials=2, max_tool_calls=50)
    run_id = new_run(inst)

    async def work(client):
        out = {}
        out["first"], _ = await call(client, "chart", CHART)
        out["second"], _ = await call(client, "chart", CHART)
        out["chart"], out["chart_result"] = await call(client, "chart", CHART)
        out["explore"], _ = await call(client, "explore", {"code": "def explore(data):\n    return {'a': 1}\n"})
        out["test_signal"], _ = await call(client, "test_signal", {"code": SPREAD, "outcome": PAIR_OUTCOME})
        out["list_universe"], _ = await call(client, "list_universe")
        out["search_ledger"], _ = await call(client, "search_ledger")
        out["register_signal"], _ = await call(client, "register_signal", {
            "trial_id": out["second"]["trial_id"], "title": "t", "predicts": "p", "reason": "r"})
        out["report_nothing_found"], _ = await call(client, "report_nothing_found", {
            "summary": "nothing", "reasons": "the budget ran out", "tried": "two charts"})
        return out

    out = with_client(inst, run_id, work)
    assert out["first"]["status"] == "ok" and out["first"]["budget"] == {"calls_left": 49, "trials_left": 1}
    assert out["second"]["status"] == "ok" and out["second"]["budget"]["trials_left"] == 0
    assert out["second"]["budget"]["note"] == BUDGET_MESSAGE.format(what="trials")
    for name in ("chart", "explore", "test_signal"):
        doc = out[name]
        assert doc["status"] == "rejected" and doc["trials"] == 0 and doc["rejection"]["check"] == "budget", name
        assert "register_signal" in doc["rejection"]["message"] and "report_nothing_found" in doc["rejection"]["message"]
        assert doc["budget"]["trials_left"] == 0 and doc["trial_id"].startswith(run_id)
    assert [b.type for b in out["chart_result"].content] == ["text"]             # no picture was drawn
    assert out["list_universe"]["status"] == "ok" and out["search_ledger"]["status"] == "ok"
    assert out["register_signal"]["status"] == "rejected" and out["register_signal"]["rejection"]["check"] == "trial"
    assert out["report_nothing_found"]["status"] == "ok"
    assert out["report_nothing_found"]["budget"]["calls_left"] == 41

    # the rejected calls are in the trial log, with their code, and ran nothing
    log = Ledger(inst.ledger_dir).trials(run_id)
    assert [(t["tool"], t["status"], t["trials"]) for t in log[2:5]] == [
        ("chart", "rejected", 0), ("explore", "rejected", 0), ("test_signal", "rejected", 0)]
    assert all(t["rejection"]["check"] == "budget" and t["code_ran"] is False for t in log[2:5])
    assert log[3]["code_sha256"] and Ledger(inst.ledger_dir).run_totals(run_id)["trials"] == 2
    assert len(list((inst.reports_dir / "runs" / run_id / "charts").glob("*.png"))) == 2
    end_run(inst, run_id)


def test_restarting_the_server_does_not_reset_the_budget(inst):
    set_budget(inst, max_trials=1)
    run_id = new_run(inst)

    async def one_chart(client):
        return (await call(client, "chart", CHART))[0]

    assert with_client(inst, run_id, one_chart)["status"] == "ok"
    again = with_client(inst, run_id, one_chart)                         # a new server process for the same run
    assert again["status"] == "rejected" and again["rejection"]["check"] == "budget"
    assert again["run_totals"] == {"calls": 2, "trials": 1}
    end_run(inst, run_id)


def test_the_limit_on_tool_calls_counts_every_call(inst):
    set_budget(inst, max_tool_calls=3)
    run_id = new_run(inst)

    async def work(client):
        docs = [(await call(client, "list_universe"))[0] for _ in range(3)]
        docs.append((await call(client, "chart", CHART))[0])
        docs.append((await call(client, "list_universe"))[0])
        return docs

    docs = with_client(inst, run_id, work)
    assert [d["status"] for d in docs] == ["ok", "ok", "ok", "rejected", "ok"]
    assert docs[2]["budget"]["calls_left"] == 0 and "tool calls" in docs[2]["budget"]["note"]
    assert docs[3]["rejection"]["check"] == "budget" and "(tool calls)" in docs[3]["rejection"]["message"]
    end_run(inst, run_id)


def test_calls_sent_at_once_cannot_slip_under_the_limit_together(inst):
    set_budget(inst, max_trials=1)
    run_id = new_run(inst)

    async def work(client):
        docs = []

        async def one():
            docs.append((await call(client, "chart", CHART))[0])

        async with anyio.create_task_group() as group:
            for _ in range(4):
                group.start_soon(one)
        return docs

    docs = with_client(inst, run_id, work)
    assert sorted(d["status"] for d in docs) == ["ok", "rejected", "rejected", "rejected"]
    assert Ledger(inst.ledger_dir).run_totals(run_id) == {
        "run": run_id, "calls": 4, "trials": 1, "by_tool": {"chart": {"calls": 4, "trials": 1}},
        "by_status": {"ok": 1, "rejected": 3, "error": 0}}
    end_run(inst, run_id)


# ---------- one run only ----------

def test_a_server_started_for_a_run_cannot_be_made_to_act_on_another(inst):
    mine, other = new_run(inst), new_run(inst)
    theirs = tools.chart(inst, other, CHART)                             # the other run's one call
    assert theirs["status"] == "ok"

    async def work(client):
        docs = []
        for name, args in (("list_universe", {"run": other}), ("search_ledger", {"run": other}),
                           ("chart", dict(CHART, run=other)), ("chart", dict(CHART, run_id=other, instance="/elsewhere")),
                           ("explore", {"code": "def explore(data):\n    return {'a': 1}\n", "store": "curated"}),
                           ("test_signal", {"code": SPREAD, "outcome": PAIR_OUTCOME, "role": "evaluator"}),
                           ("report_nothing_found", {"summary": "s", "reasons": "r", "tried": "t", "run": other}),
                           ("register_signal", {"trial_id": theirs["trial_id"], "title": "t", "predicts": "p", "reason": "r"})):
            docs.append((await call(client, name, args))[0])
        return docs

    docs = with_client(inst, mine, work)
    assert all(d["status"] == "rejected" and d["run"] == mine for d in docs)
    assert [d["rejection"]["check"] for d in docs] == ["input"] * 7 + ["trial"]
    assert "belongs to another run" in docs[-1]["rejection"]["message"]
    ledger = Ledger(inst.ledger_dir)
    assert len(ledger.trials(other)) == 1 and len(ledger.trials(mine)) == 8
    assert ledger.signals() == [] and ledger.nothing_found() == []
    assert ledger.read_run(other)["assignment_closed"] is None
    end_run(inst, mine)
    end_run(inst, other)


def test_the_server_does_not_start_for_a_run_that_has_ended_or_does_not_exist(inst):
    run_id = new_run(inst)
    end_run(inst, run_id)
    for bad, message in ((run_id, "has ended"), ("run-20200101T000000Z-abcdef", "no such run")):
        done = subprocess.run([sys.executable, "-m", "engine.agents.toolserver", "--run", bad, "--instance", str(inst.path)],
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
        assert done.returncode == 2 and done.stdout == "" and message in done.stderr


def test_nothing_but_the_protocol_is_written_to_standard_output(inst):
    run_id = new_run(inst)
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "chart", "arguments": CHART}},
    ]
    proc = subprocess.Popen([sys.executable, "-m", "engine.agents.toolserver", "--run", run_id, "--instance", str(inst.path)],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        replies = {}
        for request in requests:
            proc.stdin.write(json.dumps(request) + "\n")
            proc.stdin.flush()
            if "id" in request:
                line = proc.stdout.readline()
                message = json.loads(line)                               # every line is one JSON-RPC message
                assert message["jsonrpc"] == "2.0" and message["id"] == request["id"] and "result" in message
                replies[request["id"]] = message["result"]
        proc.stdin.close()
        rest = proc.stdout.read()
        assert proc.wait(timeout=60) == 0 and rest == ""
    finally:
        proc.kill()
    assert replies[1]["serverInfo"]["name"] == "research" and list(replies[1]["capabilities"]) == ["tools"]
    assert [t["name"] for t in replies[2]["tools"]] == FINDER
    assert [b["type"] for b in replies[3]["content"]] == ["text", "image"]
    assert "serving the finder tools" in proc.stderr.read()
    end_run(inst, run_id)
