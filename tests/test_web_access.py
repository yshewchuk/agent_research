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
from engine.cli import main
from engine.config import ConfigError, Instance
from engine.evaluation import evaluate_strategy
from engine.instance import init_instance
from engine.ledger import Ledger
from engine.runs import RunError, end_run, start_run
from engine.sources import TRANSCRIPT_FILE, WEB_TOOLS
from engine.storage import open_storage
from tests import agent_stub
from tests.agentkit import use_stub
from tests.stores import set_config
from tests.test_fresh_eyes import write
from tests.test_intraday_tools import PLANTED, TO_CLOSE, inst as five_minute_inst  # noqa: F401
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
    # OpenAI's search cannot be held to the same rules
    assert choose(inst, "finder", "curated", provider="codex") == {"access": False, "chosen": NOT_WITH_CODEX}
    with pytest.raises(AgentError, match="--provider claude only"):
        choose(inst, "finder", "curated", True, provider="codex")


@pytest.mark.parametrize("kind, store", [("research", "disguised"), ("calibration", "curated"), ("calibration", "intraday")])
def test_no_made_up_market_ever_gets_it(tmp_path, kind, store):
    inst = Instance(init_instance(tmp_path / "inst", kind))
    set_config(inst, "agents", web_access_share=1, web_access_developers=True)
    for role in ("finder", "developer"):
        assert choose(inst, role, store) == {"access": False, "chosen": NOT_HERE}
        with pytest.raises(AgentError, match="only one on your own store"):
            choose(inst, role, store, True)
        with pytest.raises(RunError, match="web access"):
            start_run(inst, open_storage(inst), role, store, web=ON)
    assert not list(Ledger(inst.ledger_dir).runs())


@pytest.mark.parametrize("bad", [dict(web_access_share=1.5), dict(web_access_share=True), dict(web_access_developers=1), dict(web_access_developers="yes"),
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
    before = capsys.readouterr().out
    assert f"m: {ENOUGH} sessions without web access, {ENOUGH - 1} with it" in before and "difference" not in before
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


# ---------- a whole session ----------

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

    def __init__(self, inst, role="finder", store="curated", pages=(), web=ON):
        self.inst, self.replies = inst, []
        self.run = start_run(inst, open_storage(inst), role, store, web=web)["id"]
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
    finder.call("search_ledger", id=card["signal_id"])
    assert not [reply for reply in finder.replies if "discount" in reply or "2021-11-12" in reply]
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
