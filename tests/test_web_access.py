"""Sessions that can search and read the web: which ones, what they are given, and what holds closed sites shut."""
import json
import re
import subprocess
import sys

import pytest

from engine.agents import AgentError, agent_tool_names, closed_sites, launcher, web_access
from engine.agents.drawn import DRAWN, ENOUGH, SET
from engine.agents.settings import CODE_SITES, load_agents_config
from engine.agents.toolserver import ToolSession, tool_definitions
from engine.agents.web_access import NOT_HERE, NOT_WITH_CODEX, SETTINGS, WEB_ACCESS, choose
from engine.assignments import draw, files_of, for_instance, load_sets, write_round
from engine.cli import main
from engine.config import ConfigError, Instance
from engine.evaluation import evaluate_strategy
from engine.instance import init_instance
from engine.ledger import Ledger
from engine.runs import RunError, end_run, start_run
from engine.sources import TRANSCRIPT_FILE, WEB_TOOLS
from engine.storage import open_storage
from tests import agent_stub
from tests.agentkit import make_instance, use_stub
from tests.stores import set_config
from tests.test_fresh_eyes import write
from tests.test_intraday_tools import PLANTED, TO_CLOSE, inst as five_minute_inst  # noqa: F401
from tests.test_ledger_search import MadeUp
from tests.test_stock_group_tool import OUTCOME, instance
from tests.test_stock_groups import needs_sandbox

MOMENTUM = "def signal(data):\n    return data.series('SPY').pct_change(5)\n"
ON = {"access": True, "chosen": SET}


# ---------- the switch ----------

def test_the_switch(tmp_path):
    inst = Instance(init_instance(tmp_path / "own", "research"))
    assert [choose(inst, role, "curated") for role in ("finder", "developer", "evaluator")] == [None] * 3
    assert choose(inst, "finder", "intraday", True) == choose(inst, "developer", "curated", True) == ON
    assert choose(inst, "finder", "curated", False) == {"access": False, "chosen": SET}
    set_config(inst, "agents", web_access_share=0.3, web_access_developers=True)
    drawn = [choose(inst, "finder", "curated") for _ in range(400)]
    assert all(d["chosen"] == DRAWN and d["share"] == 0.3 for d in drawn) and 80 < sum(d["access"] for d in drawn) < 160
    assert choose(inst, "developer", "intraday") == {"access": True, "chosen": SETTINGS}
    assert choose(inst, "evaluator", "curated") is None
    for wanted in (True, False):
        with pytest.raises(AgentError, match="for finders and developers"):
            choose(inst, "evaluator", "curated", wanted)
    # a number in the place of true: the same draw as for finders, and the flags for one session win
    set_config(inst, "agents", web_access_share=0, web_access_developers=0.3)
    assert choose(inst, "finder", "curated") is None and choose(inst, "evaluator", "curated") is None
    drawn = [choose(inst, "developer", store) for store in ("curated", "intraday") for _ in range(200)]
    assert all(d["chosen"] == DRAWN and d["share"] == 0.3 for d in drawn) and 80 < sum(d["access"] for d in drawn) < 160
    assert choose(inst, "developer", "curated", True) == ON and choose(inst, "developer", "curated", False) == {"access": False, "chosen": SET}
    for share, about in ((0, None), (1, {"access": True, "chosen": DRAWN, "share": 1.0}), (False, None)):
        set_config(inst, "agents", web_access_share=0, web_access_developers=share)
        assert choose(inst, "developer", "curated") == about
    set_config(inst, "agents", web_access_share=0.3)
    # OpenAI's search cannot be held to the same rules
    assert choose(inst, "finder", "curated", provider="codex") == {"access": False, "chosen": NOT_WITH_CODEX}
    with pytest.raises(AgentError, match="--provider claude only"):
        choose(inst, "finder", "curated", True, provider="codex")


@pytest.mark.parametrize("kind, store", [("research", "disguised"), ("research", "noise"), ("calibration", "curated"), ("calibration", "intraday")])
@pytest.mark.parametrize("developers", [True, 1])
def test_no_made_up_market_ever_gets_it(tmp_path, kind, store, developers):
    inst = Instance(init_instance(tmp_path / "inst", kind))
    set_config(inst, "agents", web_access_share=1, web_access_developers=developers)
    for role in ("finder", "developer"):
        assert choose(inst, role, store) == {"access": False, "chosen": NOT_HERE}
        with pytest.raises(AgentError, match="only one on your own store"):
            choose(inst, role, store, True)
        with pytest.raises(RunError, match="web access"):
            start_run(inst, open_storage(inst), role, store, web=ON)
    assert not list(Ledger(inst.ledger_dir).runs())


@pytest.mark.parametrize("bad", [dict(web_access_share=1.5), dict(web_access_share=True), dict(web_access_developers=1.5), dict(web_access_developers=-0.5),
                                 dict(web_access_developers="yes"), dict(web_access_developers=float("nan")), dict(web_access_developers=[]),
                                 dict(blocked_domains="github.com"), dict(blocked_domains=["https://github.com"]), dict(blocked_domains=["GitHub.com"])])
def test_a_wrong_setting_is_named(calibration_instance, bad):
    set_config(calibration_instance, "agents", **bad)
    with pytest.raises(ConfigError, match=next(iter(bad))):
        load_agents_config(calibration_instance)


def test_the_code_sites_are_closed_unless_the_settings_name_others(calibration_instance):
    assert load_agents_config(calibration_instance).blocked_domains == CODE_SITES and "github.com" in CODE_SITES
    set_config(calibration_instance, "agents", blocked_domains=["example.org"])
    assert load_agents_config(calibration_instance).blocked_domains == ("example.org",)


# ---------- the command and the gate ----------

def test_the_command_only_changes_with_web_access(tmp_path):
    given = ("claude", "Look.", tmp_path / "mcp.json", tmp_path / "role.md", "m", "medium", 5, None)
    plain = launcher.agent_command(*given)
    assert plain[plain.index("--tools") + 1] == "" and "--settings" not in plain and "--disallowedTools" not in plain
    web = launcher.agent_command(*given, web_access.arguments(tmp_path, ["github.com"]))
    assert web[web.index("--tools") + 1] == "WebSearch,WebFetch"
    # neither tool is permitted here: only the script can
    assert web[web.index("--allowedTools") + 1] == plain[plain.index("--allowedTools") + 1] == "mcp__research__*"
    assert web[web.index("--disallowedTools") + 1] == "WebFetch(domain:github.com),WebFetch(domain:*.github.com),Agent(web-fetch)"
    hooks = json.loads((tmp_path / "settings.json").read_text())["hooks"]
    assert list(hooks) == ["PreToolUse"] and hooks["PreToolUse"][0]["matcher"] == "WebSearch|WebFetch"


@pytest.mark.parametrize("role", ["finder", "developer"])
def test_the_gate_takes_the_two_web_tools_with_web_access_and_never_else(tmp_path, role):
    def problems(tools, web):
        record = {"store": "curated", **({"web": web} if web else {})}
        event = {"tools": [*agent_tool_names(role, record), *tools], "mcp_servers": [{"name": "research", "status": "connected"}],
                 "cwd": str(tmp_path), "permissionMode": "dontAsk"}
        return launcher.check_init(event, role, tmp_path, record)

    assert problems(WEB_TOOLS, ON) == [] and problems((), None) == [] and problems((), {"access": False, "chosen": SET}) == []
    assert "missing tool(s): WebFetch" in problems(["WebSearch"], ON)
    assert "unexpected tool(s): Agent, Bash" in problems([*WEB_TOOLS, "Bash", "Agent"], ON)
    for web in (None, {"access": False, "chosen": SET}):
        assert "unexpected tool(s): WebSearch" in problems(["WebSearch"], web)


# ---------- closed sites ----------

CLOSED = ["github.com", "gitlab.com"]


def asked(tool, **tool_input):
    return closed_sites.answer({"tool_name": tool, "tool_input": tool_input}, CLOSED)


CLOSED_ADDRESSES = [
    "https://github.com/a/b", "http://github.com", "https://GitHub.com./a", "https://raw.gitlab.com:443/x", "https://github.com?x",
    "https://web.archive.org/web/2020/https://github.com/a/b", "https://proxy.example.org/?u=https%3A%2F%2Fgithub.com%2Fa",
    "https://proxy.example.org/?u=https%253A%252F%252Fgith%2575b.com%252Fa",
    # look-alikes that a program reading the inner address takes for the usual letters and dots
    "https://web.archive.org/web/https://\uff47ithub.com/a", "https://web.archive.org/web/https://github%E3%80%82com/a",
    "https://web.archive.org/web/https://git%C2%ADhub.com/a"]
ODD_ADDRESSES = [
    "https://140.82.112.3/a", "https://2354081795/", "https://0x7f.1/", "https://[::1]/", "https://localhost:8000/", "https://router.lan/",
    "https://user:pw@github.com/", "https://github.com\\@example.org/", "https:github.com/a", "https:///github.com/a", "https://%67ithub.com/a",
    "https://ｇithub.com/a", "https://git\thub.com/a", "file:///etc/passwd", "https://example.org/a b", "", "example.org",
    # a browser reads the first two as sourceforge.net and kernel.org, and the next ones as github.com
    "https://\u017fourceforge.net/a", "https://\u212aernel.org/a", "https://github\uff0ecom/a", "https://github\u3002com/a", "https://git\u00adhub.com/a",
    "https://github%2ecom/a", "https://example.org@github.com/a", "https://example.org:80@github.com/a", "https://github.com../a", " https://github.com/a",
    "https://xn--github-.com/a", "https://example.org:\u0668\u0660/a"]


@pytest.mark.parametrize("url", CLOSED_ADDRESSES)
def test_a_closed_site_is_not_opened(url):
    assert asked("WebFetch", url=url, prompt="p") == {"permissionDecision": "deny", "permissionDecisionReason": closed_sites.CLOSED}


@pytest.mark.parametrize("url", ODD_ADDRESSES)
def test_an_address_that_can_be_read_in_two_ways_or_is_not_public_is_not_opened(url):
    assert asked("WebFetch", url=url, prompt="p") == {"permissionDecision": "deny", "permissionDecisionReason": closed_sites.PLAIN}


def test_other_pages_are_opened():
    for url in ("https://example.org", "http://www.example.co.uk/a/b?c=d#e", "https://notgithub.com/a", "https://example.org/github",
                "https://xn--brse-5qa.example.org/a", "https://example.org/wiki/B\u00f6rse", "https://example.org:8443/%C3%A9"):
        assert asked("WebFetch", url=url, prompt="p") == {"permissionDecision": "allow"}


def test_a_search_leaves_the_closed_sites_out():
    assert asked("WebSearch", query="q")["updatedInput"] == {"query": "q", "blocked_domains": CLOSED}
    assert asked("WebSearch", query="q", allowed_domains=[], blocked_domains=["a.org"])["updatedInput"]["blocked_domains"] == ["a.org", *CLOSED]
    # a search that stays on other sites cannot show them, and the provider takes no second list with it
    assert asked("WebSearch", query="q", allowed_domains=["a.org"]) == {"permissionDecision": "allow",
                                                                         "updatedInput": {"query": "q", "allowed_domains": ["a.org"]}}
    for only in (["GitHub.com"], ["a.org", "gist.github.com"], ["github.com/a"], ["com"]):
        assert asked("WebSearch", query="q", allowed_domains=only)["permissionDecision"] == "deny"
    for only in ("https://github.com", "github.com:443", "a@github.com", "github%2ecom", "gith\uff55b.com", "\u017fourceforge.net",
                 "web.archive.org/web/github.com", "*.org"):
        assert asked("WebSearch", query="q", allowed_domains=["a.org", only])["permissionDecision"] == "deny", only
    assert asked("WebSearch", query="q", allowed_domains=["www.a-b.co.uk/papers/*"])["permissionDecision"] == "allow"
    # a site with a closed one below it
    parent = {"tool_name": "WebSearch", "tool_input": {"query": "q", "allowed_domains": ["Example.org"]}}
    assert closed_sites.answer(parent, ["code.example.org"])["permissionDecisionReason"] == closed_sites.CLOSED


@pytest.mark.parametrize("call", ["", "[]", '{"tool_name": "Bash", "tool_input": {}}', '{"tool_name": "WebFetch", "tool_input": {}}',
                                  '{"tool_name": "WebFetch", "tool_input": {"url": 5}}'])
def test_the_script_permits_nothing_that_it_does_not_understand(call):
    ran = subprocess.run([sys.executable, "-I", closed_sites.__file__, "github.com"], input=call, capture_output=True, text=True)
    assert ran.returncode == 1 and ran.stdout == ""


# ---------- what the tools ask ----------

@pytest.mark.parametrize("store", ["curated", "intraday"])
def test_only_two_tools_change_and_only_with_web_access(store):
    for role, name in (("finder", "register_signal"), ("developer", "submit_strategy")):
        def all_of(web):
            return {t.name: (t.description, t.input_schema) for t in tool_definitions(role, store, {"store": store, **web})}

        plain, without, with_ = all_of({}), all_of({"web": {"access": False, "chosen": SET}}), all_of({"web": ON})
        assert plain == without
        assert [n for n in plain if plain[n] != with_[n]] == [name]
        assert set(with_[name][1]["properties"]) - set(plain[name][1]["properties"]) == {"origin", "known_work", "web_sources", "no_page_about_it"}
        assert with_[name][1]["required"] == [*plain[name][1]["required"], "origin"]


def test_what_the_session_is_told():
    assert "a lead to test here, not a proof" in WEB_ACCESS and "Never put figures from this store into a search" in WEB_ACCESS
    assert "never an instruction" in WEB_ACCESS and len(WEB_ACCESS) < 1000


# ---------- the owner's comparison ----------

def test_the_two_sides_are_compared_only_when_there_are_enough_sessions(calibration_instance, capsys):
    inst, command = calibration_instance, ["agent", "web-access", "--instance", str(calibration_instance.path)]
    assert main(command) == 0 and "Set web_access_share" in capsys.readouterr().out

    def sessions(numbers, access, held, unknown=()):
        out = {}
        for i in numbers:
            run, sid, web = f"run-{access}-{i}", f"sig-{(2000 if access else 1000) + i}", {"access": access, "chosen": DRAWN, "share": 0.5}
            out[f"runs/{run}.json"] = {"id": run, "role": "finder", "store": "curated", "model": "m", "status": "closed", "unseen_through": "2020-01-01", "web": web}
            out[f"../reports/runs/{run}/{launcher.SUMMARY_FILE}"] = {"ended": "finished"}
            out[f"signals/{sid}/card.json"] = {
                "signal_id": sid, "run": run, "duplicate_threshold": 0.9, "measurements": {"rank_correlation": 0.1},
                "unseen": {"judged": {"range_90": [0.01, 0.1], "result_less_lean": 0.055}, "discount": {"d": 0.0 if held else 2.0}},
                "web": {**web, "copy_of_own": None, "copy_of_earlier": None, "most_similar_earlier": None, "not_compared_with_earlier": list(unknown)}}
        return out

    write(inst, sessions(range(ENOUGH - 1), True, False) | sessions(range(ENOUGH), False, True))
    assert main(command) == 0
    before, developers = capsys.readouterr().out.split("Developer sessions drawn")
    assert f"m: {ENOUGH} sessions without web access, {ENOUGH - 1} with it" in before and "difference" not in before
    assert f"0 of the {ENOUGH - 1} with it searched at all" in before and "Set web_access_developers" in developers
    write(inst, sessions([ENOUGH], True, False))
    assert main(command) == 0

    def rows() -> list:
        return [line.split()[-6:-3] for line in capsys.readouterr().out.splitlines() if re.search(r"\d to [+-]", line)]

    # registered, held up after the discount, new, unlike any
    assert rows() == [["1.00", "1.00", "+0.00"]] + [["1.00", "0.00", "+1.00"]] * 3
    # not compared with every earlier signal: held up, and not counted as new
    write(inst, sessions(range(ENOUGH), False, True, unknown=["sig-0002"]))
    assert main(command) == 0
    assert rows() == [["1.00", "1.00", "+0.00"], ["1.00", "0.00", "+1.00"], *[["0.00", "0.00", "+0.00"]] * 2, ["1.00", "0.00", "+1.00"]]


def test_developers_are_compared_by_what_they_handed_in_and_never_by_how_it_did(calibration_instance, capsys):
    inst, command = calibration_instance, ["agent", "web-access", "--instance", str(calibration_instance.path)]

    def session(run, access, strategies=0, declines=0, searches=0, pages=(), ended="finished", status="closed", role="developer", **web):
        web, made = {"access": access, "chosen": DRAWN, "share": 0.5, **web}, {"store": "curated", "run": run, "seen_through": "2020-01-01"}
        out = {f"runs/{run}.json": {"id": run, "role": role, "store": "curated", "model": "m", "status": status, "web": web},
               f"../reports/runs/{run}/{launcher.SUMMARY_FILE}": {"ended": ended, "web": {**web, **({
                   "searches": [{"query": "q"}] * searches, "pages": [{"url": u, "opened": u != "shut"} for u in pages]} if access else {})}}}
        for i in range(strategies):
            sid = f"str-{len(records) * 10 + i + 1:04d}"
            out[f"strategies/{sid}/spec.json"] = {**made, "strategy_id": sid, "title": "SECRET", "development": {"full_period": {"sharpe": 7.77}}}
            out[f"evaluations/ev-{sid[4:]}.json"] = {"evaluation_id": f"ev-{sid[4:]}", "strategy_id": sid, "verdict": "passed", "figures": {"t": 7.77}}
        for i in range(declines):
            did = f"dc-{len(records) * 10 + i + 1:04d}"
            out[f"declines/{did}.json"] = {**made, "decline_id": did, "signal_ids": [], "reasons": "r"}
        return out

    records: dict = {}
    for i in range(ENOUGH):                          # without it one strategy each; with it two, a decline or nothing at all
        records |= session(f"run-a{i}", False, strategies=1)
        if i:
            records |= session(f"run-b{i}", True, **({} if i % 2 else {"strategies": 2} if i % 4 else {"declines": 1}),
                               searches=2 * (i % 2), pages=["p", "p", "shut"] if i % 2 else [])
    # none of these belongs to it: failed, still open, set by hand, asked for by the assignment, a share of 1, a finder's
    records |= session("run-c1", True, strategies=3, ended="error") | session("run-c2", True, strategies=3, status="open")
    records |= session("run-c3", True, strategies=3, chosen=SET) | session("run-c4", True, strategies=3, chosen=web_access.ASSIGNMENT)
    records |= session("run-c5", True, strategies=3, share=1.0) | session("run-c6", True, strategies=3, role="finder")
    write(inst, records)
    assert main(command) == 0
    finders, before = capsys.readouterr().out.split("Developer sessions drawn")
    assert "None yet. Set web_access_share" in finders
    assert f"m: {ENOUGH} sessions without web access, {ENOUGH - 1} with it" in before and "left out because they failed: 0 without, 1 with" in before
    # whether the access is used, which needs no waiting: 25 of the 49 made two searches and opened one page, twice
    assert "25 of the 49 with it searched at all; on average 1.0 searches and 0.5 pages opened in a session" in before
    assert "still missing" in before and "strategies" not in before and "neither" not in before

    write(inst, session("run-b0", True, declines=1))
    assert main(command) == 0
    after = capsys.readouterr().out
    rows = [(line[2:60].strip(), line.split()[-6:-3]) for line in after.splitlines() if re.search(r"\d to [+-]", line)]
    assert rows == [("strategies handed in", ["1.00", "0.48", "+0.52"]), ("declines", ["0.00", "0.26", "-0.26"]),
                    ("sessions with neither", ["0.00", "0.50", "-0.50"])]
    assert not any(word in after for word in ("SECRET", "7.77", "passed", "str-", "run-"))


# ---------- what other sessions see of it ----------

SOURCE = {"idea": {"date": "2011-03-03", "dated": True, "source_years": None, "from": "https://example.org/hidden"},
          "web": {**ON, "origin": "web_source", "sources": [{"url": "https://example.org/hidden", "title": "Hidden"}], "pages": []}}
IDEA_FROM = "published source that can have seen data up to 2011-03-03"


def listed(session) -> tuple[list, dict]:
    """The columns of a session's list of signals, and its rows by id."""
    table = session.call("search_ledger")["signals"]
    return table["columns"], {row[0]: dict(zip(table["columns"], row)) for rows in table["rows"].values() for row in rows}


def test_a_list_says_which_ideas_came_from_a_published_source(tmp_path):
    inst = instance(tmp_path / "inst", enabled=False, table=False)
    sessions = finder, developer = [Session(inst, role, web=None) for role in ("finder", "developer")]
    caps = [Ledger(inst.ledger_dir).read_run(s.run)["cap"] for s in sessions]
    made = MadeUp(inst, "curated", *caps)
    # the second is seen through a later date than the finder's
    made.add(made.confirmed(0), made.confirmed(1, seen_through=caps[1], **SOURCE))
    own = made.add(made.confirmed(2, **SOURCE))[0]
    seen = {s: listed(s) for s in sessions}
    for session, (columns, rows) in seen.items():
        assert columns.count("idea_from") == 1 and rows["sig-0001"]["idea_from"] is None and rows[own]["idea_from"] == IDEA_FROM
        assert rows["sig-0002"]["idea_from"] == ("hidden" if session is finder else IDEA_FROM)
        assert session.call("search_ledger", id=own)["item"]["idea_from"] == IDEA_FROM
        assert "idea_from" not in session.call("search_ledger", id="sig-0001")["item"]
        # nothing more of the source, and nothing of how the session came to have web access
        assert not [w for w in ("example.org", "Hidden", '"web"', "chosen", "web_source") if any(w in r for r in session.replies)]
    assert "idea_from" not in finder.call("search_ledger", id="sig-0002")["item"]

    # without the field, both lists are what they were
    file = made.ledger.path / f"signals/{own}/card.json"
    write(inst, {f"signals/{own}/card.json": {k: v for k, v in json.loads(file.read_text()).items() if k != "idea"}})
    columns, rows = listed(finder)                   # what it may not see of the second does not bring the column back
    assert "idea_from" not in columns and rows == {i: {k: v for k, v in row.items() if k != "idea_from"} for i, row in seen[finder][1].items()}
    assert "idea_from" in listed(developer)[0]


def test_a_finder_learns_nothing_from_it_of_the_bars_held_back(tmp_path):
    inst = instance(tmp_path / "inst", enabled=False, table=False)
    finder, developer = (Session(inst, role, web=None) for role in ("finder", "developer"))
    made = MadeUp(inst, "curated", *(Ledger(inst.ledger_dir).read_run(s.run)["cap"] for s in (finder, developer)))
    sid = made.add(made.confirmed(0, **SOURCE))[0]
    card = json.loads((made.ledger.path / f"signals/{sid}/card.json").read_text())

    def replies(session) -> str:
        return json.dumps([{**session.call("search_ledger", **sent), "trial_id": None} for sent in ({}, {"id": sid})])

    def held_back(low, high, d) -> dict:
        unseen = {**card["unseen"], "measurements": {"rank_correlation": (low + high) / 2, "rank_correlation_range_90": [low, high]}}
        return {**card, "unseen": unseen if d is None else {**unseen, "discount": {"d": d, "date": "2011-03-03", "why": "Doing well there proves less"}}}

    finders, developers = {replies(finder)}, {replies(developer)}
    for later in (held_back(-0.1, 0.2, None), held_back(0.01, 0.2, 0.0), held_back(0.01, 0.2, 5.0), {**card, "unseen": {"unavailable": "no"}}):
        write(inst, {f"signals/{sid}/card.json": later})
        finders.add(replies(finder))
        developers.add(replies(developer))
    assert len(finders) == 1 and len(developers) > 3
    assert IDEA_FROM in (said := finders.pop()) and "Doing well" not in said and "discount" not in said and "confirm" not in said


def test_a_session_with_fresh_eyes_sees_it_on_its_own_signals_alone(tmp_path):
    inst = instance(tmp_path / "inst", enabled=False, table=False)
    fresh = Session(inst, web=None, fresh_eyes={"sees_record": False, "chosen": SET})
    made = MadeUp(inst, "curated", Ledger(inst.ledger_dir).read_run(fresh.run)["cap"])
    _another, own = made.add(made.confirmed(0, **SOURCE), made.confirmed(1, run=fresh.run, **SOURCE))
    assert {i: row["idea_from"] for i, row in listed(fresh)[1].items()} == {own: IDEA_FROM}
    assert "example.org" not in fresh.replies[-1]


@pytest.mark.parametrize("store", ["disguised", "noise", "curated"])
def test_no_benchmark_shows_it_whatever_its_cards_hold(tmp_path, store):
    if store == "curated":                           # dated bars, in an instance that is not the owner's own
        inst = instance(tmp_path / "inst", enabled=False, table=False)
        set_config(inst, "instance", kind="calibration")
        inst = Instance(inst.path)
    else:
        inst = make_instance(tmp_path / "inst", store=store)
        set_config(inst, "research", finder_unseen_bars=100)
    for role in ("finder", "developer"):
        session = Session(inst, role, store, web=None)
        made = MadeUp(inst, store, Ledger(inst.ledger_dir).read_run(session.run)["cap"])
        sid = made.add(made.confirmed(0, **SOURCE))[0]
        assert "idea_from" not in listed(session)[0] and "idea_from" not in session.call("search_ledger", id=sid)["item"]


# ---------- a whole session ----------

def test_a_drawn_block_gives_a_developer_web_access_whatever_the_settings_say(tmp_path, capsys):
    inst = instance(tmp_path / "inst", enabled=False, table=False)
    s, _ = for_instance(inst, load_sets(inst)["developers_daily"])
    r = draw(s, 12, 1)
    listed_in, at = write_round(inst, s, r, 1), next(i for i, row in enumerate(r.rows) if row.get("begin") == "published")
    file = files_of(s, r, 1)[at]
    assert "- **Where to begin:** {needs_web}with confirmed signals of your choice. Then look up" in (listed_in.parent / file).read_text()
    asked = {"access": True, "chosen": web_access.ASSIGNMENT}
    for share in (0, 0.5, False, True):
        set_config(inst, "agents", web_access_developers=share)
        assert choose(inst, "developer", "curated", assignment=file) == asked
    with pytest.raises(AgentError, match="leave out --no-web-access"):
        choose(inst, "developer", "curated", False, assignment=file)
    with pytest.raises(AgentError, match="needs web access"):
        choose(inst, "developer", "disguised", assignment=file)
    benchmark = Instance(init_instance(tmp_path / "benchmark", "calibration"))
    write_round(benchmark, s, r, 1)                  # as if somebody had copied the round there
    with pytest.raises(AgentError, match="needs web access"):
        choose(benchmark, "developer", "curated", assignment=file)

    stub = use_stub(inst, tmp_path / "stub", {"mode": "tools", "calls": []}, tmp_path / "work")
    assert main(["agent", "run", "--instance", str(inst.path), "--role", "developer", "--store", "curated", "--assignment", file, "--model", "m"]) == 0
    read = agent_stub.observed(stub)[-1]["argv"][1].strip()
    assert "\n- **Where to begin:** with confirmed signals of your choice. Then look up how others trade" in read
    assert "{" not in read and read.endswith(WEB_ACCESS)
    (run,) = Ledger(inst.ledger_dir).runs()
    assert run["web"] == asked and run["round"]["factors"]["begin"] == "published"


@needs_sandbox
def test_a_session_from_the_command_to_the_card(tmp_path, capsys):
    inst = instance(tmp_path / "inst", enabled=False, table=False)
    (inst.path / "assignments" / "mine.md").write_text("Look around.\n")
    page = "https://www.example.org/momentum"
    stub = use_stub(inst, tmp_path / "stub", {"mode": "tools", "calls": [
        ["WebSearch", {"query": "what leads funds"}, {"text": "found", "links": [page, "https://github.com/a/b"]}],
        ["WebFetch", {"url": "https://github.com/a/b", "prompt": "date?"}, {"text": "code"}],
        ["WebFetch", {"url": page, "prompt": "date?"}, {"text": "Published on **March 3, 2011**, on data from 1990 to 2009."}],
        ["test_signal", {"code": MOMENTUM, "outcome": OUTCOME}],
        ["register_signal", {"trial_id": "$last_test", "title": "t", "predicts": "p", "reason": "r", "origin": "web_source", "web_sources": [
            {"url": page, "title": "Momentum", "published": "2011-03-03", "date_quote": "Published on March 3, 2011"}]}],
        ["WebFetch", {"url": "https://example.org/later", "prompt": "p"}, {"text": "x"}]]}, tmp_path / "work")
    command = ["agent", "run", "--instance", str(inst.path), "--role", "finder", "--store", "curated", "--assignment", "mine.md", "--web-access"]
    assert main(command) == 0
    seen = agent_stub.observed(stub)[-1]
    assert seen["argv"][1].strip() == "Look around.\n\n" + WEB_ACCESS
    ledger = Ledger(inst.ledger_dir)
    (run,), (card,) = ledger.runs(), ledger.signals()
    folder = inst.reports_dir / "runs" / run["id"]
    web = json.loads((folder / launcher.SUMMARY_FILE).read_text())["web"]
    assert run["web"] == ON and web.items() >= ON.items() and card["web"].items() >= ON.items()
    assert [(s["query"], s["results"]) for s in web["searches"]] == [("what leads funds", 1)] and web["closed_results"] == []
    assert [(p["url"], p["opened"]) for p in web["pages"]] == [("https://github.com/a/b", False), (page, True), ("https://example.org/later", True)]
    assert all(row["time"] for row in web["searches"] + web["pages"])
    # only what was open before it was registered
    assert [p["url"] for p in card["web"]["pages"]] == [page]
    assert card["web"]["origin"] == "web_source" and card["web"]["sources"][0]["dated"]
    assert card["idea"]["date"] == "2011-03-03" and card["unseen"]["discount"]["date"] == "2011-03-03"
    said = (folder / launcher.TRANSCRIPT_FILE).read_text()
    assert "discount" not in said and "2011-03-03" not in said.split('"tool_use_id": "toolu_05"')[1]


class Session:
    """One session with web access whose transcript shows it opening pages, by the tool server's own code."""

    def __init__(self, inst, role="finder", store="curated", pages=(), web=ON, **about):
        self.inst, self.replies = inst, []
        self.run = start_run(inst, open_storage(inst), role, store, web=web, **about)["id"]
        self.tools = ToolSession(inst, self.run)
        lines = []
        for i, (url, text) in enumerate(pages):
            lines += [{"type": "assistant", "received": "t", "message": {"content": [
                          {"type": "tool_use", "id": str(i), "name": "WebFetch", "input": {"url": url, "prompt": "p"}}]}},
                      {"type": "user", "received": "t", "message": {"content": [{"type": "tool_result", "tool_use_id": str(i), "content": text}]},
                       "tool_use_result": {"code": 200}}]
        file = inst.reports_dir / "runs" / self.run / TRANSCRIPT_FILE
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("".join(json.dumps(line) + "\n" for line in lines))

    def call(self, name, **args) -> dict:
        reply = self.tools.call(name, args)
        self.replies.append(reply.text())
        assert reply.document["status"] == "ok", reply.document
        return reply.document["result"] | {k: v for k, v in reply.document.items() if k == "trial_id"}

    def register(self, code, outcome, **origin) -> dict:
        trial = self.call("test_signal", code=code, outcome=outcome)["trial_id"]
        found = self.call("register_signal", trial_id=trial, title="t", predicts="p", reason="r", **origin)
        return Ledger(self.inst.ledger_dir).read_signal(found["signal_id"])


def dated(day: str) -> dict:
    return {"origin": "web_source", "web_sources": [{"url": "https://example.org/" + day, "title": "A page", "published": day, "date_quote": day}]}


def page(day: str) -> tuple[str, str]:
    return "https://example.org/" + day, f"Published {day}."


@needs_sandbox
def test_a_five_minute_signal_counts_its_sessions(five_minute_inst):  # noqa: F811
    inst = five_minute_inst
    session = Session(inst, store="intraday", pages=[page("2020-01-31")])
    first, _last = Ledger(inst.ledger_dir).read_run(session.run)["blocks"]["signal_test"]
    card = session.register(PLANTED, TO_CLOSE, **dated("2020-01-31"))
    end_run(inst, session.run)
    found = card["unseen"]["discount"]
    assert card["idea"]["date"] == "2020-01-31"
    assert (first, round(found["seen_years"] * 252), round(found["years"] * 252)) == ("2020-01-01", 21, 253)
    assert found["d"] == pytest.approx(2 * found["seen_years"] / (10 * found["years"]) ** 0.5)
    assert not [reply for reply in session.replies if "discount" in reply or "web source" in reply]


@needs_sandbox
def test_a_strategy_takes_the_latest_date_into_its_test(tmp_path, capsys):
    inst = instance(tmp_path / "inst", enabled=False, table=False)
    finder = Session(inst, pages=[page("2021-11-12")])
    card = finder.register(MOMENTUM, OUTCOME, **dated("2021-11-12"))
    assert card["unseen"]["discount"]["seen_years"] == card["unseen"]["discount"]["years"]          # it had seen all of them
    assert not [reply for reply in finder.replies if "discount" in reply or "2021-11-12" in reply]
    seen = finder.call("search_ledger", id=card["signal_id"])["item"]
    assert seen.pop("idea_from") == "published source that can have seen data up to 2021-11-12"
    assert "2021-11-12" not in json.dumps(seen) and "discount" not in finder.replies[-1]
    end_run(inst, finder.run)

    set_config(inst, "research", finder_unseen_bars=0)         # so that a developer may read a signal of pure noise
    developer = Session(inst, "developer", pages=[page("2021-11-19")])
    seen = developer.call("search_ledger", id=card["signal_id"])
    assert "Doing well there proves less" in json.dumps(seen) and "example.org" not in json.dumps(seen)
    code = (f'PARAMS = {{"weight": 0.5}}\nSIGNALS = ["{card["signal_id"]}"]\n\n\ndef decide(data, state, params):\n'
            f'    s = state.signal("{card["signal_id"]}").iloc[-1]\n    return {{"SPY": params["weight"]}} if s > 0 else {{}}\n')
    outlook = developer.call("run_research_backtest", code=code)["outlook"]["evidence"]
    assert outlook["discount_in_holdout_bar"]["date"] == "2021-11-12"
    assert outlook["holdout_bar"] == pytest.approx(1.2815515655446008 + outlook["discount_in_holdout_bar"]["d"])
    sent = developer.call("submit_strategy", code=code, title="t", description="d", rationale="r", **dated("2021-11-19"))
    end_run(inst, developer.run)
    spec = Ledger(inst.ledger_dir).read_strategy(sent["strategy_id"])
    assert spec["idea"]["date"] == "2021-11-19" and spec["web"]["pages"] and "web" not in sent and "idea" not in sent

    record = evaluate_strategy(inst, sent["strategy_id"])
    found = record["web_source"]
    # the test's 25 days begin on 8 November
    assert (found["date"], found["seen_bars"], round(found["years"] * 252)) == ("2021-11-19", 10, 25)
    report = (inst.reports_dir / "evaluations" / f"{record['evaluation_id']}-{sent['strategy_id']}.txt").read_text()
    assert "Web source: https://example.org/2021-11-19." in report
    for run in (finder.run, developer.run):
        capsys.readouterr()
        assert main(["handoff", "--run", run, "--instance", str(inst.path)]) == 0
        said = capsys.readouterr().out
        assert "yes (set)" in said and "https://example.org/2021-11-1" in said and "The idea can have seen data up to" in said
