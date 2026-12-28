"""`research agent survey-sessions`: what gets in the agents' way, over many sessions.

Every transcript, summary, scorecard and ledger here is made up, with counts known beforehand. No model
is called and no submitted code runs."""
import json
import re
import stat
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from engine.agents import AgentError, agent_tool_names
from engine.agents.bench import RESERVED_START
from engine.agents.session_digest import Call
from engine.agents.session_reasons import MAX_GROUPS, numbered, read_groups
from engine.agents.session_review import BadAnswer
from engine.agents.session_survey import NOTHING as NOTHING_HANDED_IN
from engine.agents.session_survey import (ANY_USE, ELSEWHERE, GONE, IN_CODE, NOWHERE, PARTLY, bench_jobs, blanked, blanked_prose, instance_jobs,
                                          place_of_name, read_all, shape, survey_bench, survey_sessions, uses_of)
from engine.agents.session_wishes import LARGE, alike, likeness, most_different, wishes_of, words
from engine.cli import main
from engine.config import Instance
from engine.instance import REPO_ROOT, init_instance
from engine.ledger import Ledger
from tests import agent_stub
from tests.stores import set_config

PLAIN = "def explore(data):\n    return {{'x': data.series('{0}').rolling({1}).mean()}}\n"
BY_REF = "def explore(data):\n    return {{'x': data.ref('SG.{0}').rolling({1}).mean()}}\n"
NOT_GIVEN = ("\"series 'SG.{0}' was not given to this code (given: none); write the name of an offered series out in full in the code, "
             "as list_universe gives it\"")
OUTCOME = {"kind": "forward_return", "symbol": "AAA", "horizon": 5}


def ok(tool: str, given: dict | None = None, **result) -> tuple:
    return tool, given or {}, {"tool": tool, "status": "ok", "result": result}


def refused(tool: str, message: str, given: dict | None = None, check: str = "input", **more) -> tuple:
    return tool, given or {}, {"tool": tool, "status": "rejected", "rejection": {"check": check, "message": message, **more}}


def failed(tool: str, message: str, given: dict | None = None, kind: str = "ValueError") -> tuple:
    return tool, given or {}, {"tool": tool, "status": "error", "error": {"type": kind, "message": message, "line": 2}}


def by_ref(n: int) -> tuple:
    ref = f"{n:020X}"
    return failed("explore", NOT_GIVEN.format(ref), {"code": BY_REF.format(ref, n + 5)}, "KeyError")


def plain(n: int) -> tuple:
    return ok("explore", {"code": PLAIN.format("AAA" if n % 2 else "BBB", n + 5)}, rows=[[0.123456]])


UNIVERSE = ok("list_universe", symbols=[{"symbol": "AAA"}, {"symbol": "BBB"}])
SIGNAL = ok("register_signal", {"trial_id": "run-20260101T000000Z-abcdef-t0002", "title": "Calm"}, signal_id="sig-0001", status="registered")
NOTHING = ok("report_nothing_found", {"summary": "Nothing"})
SUBMIT = ok("submit_strategy", {"code": "PARAMS = {}\n"}, strategy_id="str-0001")
DECLINE = ok("decline", {"signal_ids": ["sig-0001"], "reasons": "It fades."})


def write_session(folder: Path, calls: list, role: str = "finder", ended: str = "finished", together: bool = False, minutes: float = 9.0,
                  **summary) -> None:
    """The records of one session. `together`: all calls are sent before the first reply comes."""
    events: list[dict] = [{"type": "system", "subtype": "init", "tools": agent_tool_names(role)}]
    asked, answered = [], []
    for n, (tool, given, reply) in enumerate(calls):
        text = reply if isinstance(reply, str) else json.dumps(reply)
        if reply is None:                                   # the session ended before the reply came
            text = None
        asked.append({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": f"u{n}", "name": f"mcp__research__{tool}", "input": given}]}})
        answered.append({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": f"u{n}", "is_error": isinstance(reply, str),
                                                                  "content": [{"type": "text", "text": text}]}]}})
    events += [*asked, *answered] if together else [e for pair in zip(asked, answered) for e in pair]
    events = [e for e in events if '"text": null' not in json.dumps(e)]
    folder.mkdir(parents=True)
    (folder / "transcript.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events) + '{"type": "assis')
    doc = {"role": role, "ended": ended, "session": {"tools": agent_tool_names(role)}, "tool_calls": {"total": len(calls)}, "trials": len(calls),
           "turns": len(calls) + 1, "max_turns": 100, "wall_seconds": 60 * minutes,
           "budget": {"max_tool_calls": 40, "max_trials": 20, "max_minutes": 90.0}, "final_text": "The rank correlation was 0.0777.", **summary}
    (folder / "agent_summary.json").write_text(json.dumps({k: v for k, v in doc.items() if v is not None}))


def write_bench(out: Path, sessions: list[dict], suite: str = "graded", **about) -> Path:
    """What a finished benchmark leaves of its sessions: a scorecard and each session's records."""
    rows = []
    for n, session in enumerate(sessions, 1):
        write_session(out / "trials" / "mine" / "planted" / "runs" / f"{n:02d}", role="developer" if suite == "developer" else "finder", **session)
        rows.append({"label": f"{n:02d}", "run": f"run-20260101T0000{n:02d}Z-abcdef", "ended": session.get("ended", "finished")})
    card = {"bench": {"suite": suite, "seed": 0, "reserved": False, "finished": "2026-01-01T01:00:00Z", "stopped": None, "out": str(out), **about},
            "setups": [{"name": "mine"}], "markets": {"planted": {}}, "cells": {"mine": {"planted": {"runs": rows}}}, "missing": []}
    (out / "scorecard.json").write_text(json.dumps(card))
    return out


def write_instance(path: Path, sessions: list[dict]) -> Path:
    """An instance with a ledger record and the session's records for each run; `day` says when."""
    inst = Instance(init_instance(path, "research"))
    book = Ledger(inst.ledger_dir)
    for n, session in enumerate(sessions):
        session = dict(session)
        day, run = session.pop("day", "2026-01-01"), f"run-{session.get('day', '2026-01-01').replace('-', '')}T0000{n:02d}Z-abcdef"
        book.write_run({"id": run, "role": session.get("role", "finder"), "store": "curated", "started": f"{day}T10:{n:02d}:00Z", "status": "ended"})
        write_session(inst.reports_dir / "runs" / run, **session)
    return inst.path


def contents(folder: Path) -> dict:
    return {str(f.relative_to(folder)): f.read_bytes() for f in sorted(folder.rglob("*")) if f.is_file()}


def surveyed(tmp_path: Path, instance: Path | None = None, benches: list = (), **more) -> tuple[dict, str]:
    folder, text = survey_sessions(instance, benches, out=tmp_path / "page", **more)
    assert (folder / "survey.txt").read_text() == text
    return json.loads((folder / "survey.json").read_text()), text


# ---------- what always fails ----------

def test_one_use_of_a_tool_that_always_fails_comes_first_while_its_other_uses_work(tmp_path):
    refusal = refused("test_signal", "the horizon is missing", {"outcome": {"kind": "forward_return"}})
    bench = write_bench(tmp_path / "bench", [{"calls": [UNIVERSE, *map(plain, range(6)), by_ref(n), by_ref(n + 100), refusal, SIGNAL]} for n in range(4)])
    inst = write_instance(tmp_path / "inst", [{"calls": [UNIVERSE, plain(1), refusal, *([by_ref(n)] if n < 2 else []), NOTHING]} for n in range(6)])
    doc, text = surveyed(tmp_path, inst, [bench])
    finder = doc["roles"]["finder"]
    first = next(x for x in finder["always_failing"] if x["tool"] == "explore")
    assert "SG" not in first["use"] and first["use"] == "code with data.ref('[name].[id]')"
    assert "code with data.ref()" in first["also"]
    # the two kinds stand side by side, each with its own counts
    assert {k: first["benchmarks"][k] for k in ("calls", "failed", "sessions", "others", "others_failed")} == {
        "calls": 8, "failed": 8, "sessions": 4, "others": 24, "others_failed": 0}
    assert (first["real"]["calls"], first["real"]["failed"], first["real"]["sessions"]) == (2, 2, 2)
    assert first["benchmarks"]["told"] == {"what": "error: KeyError", "calls": 8, "names": {IN_CODE: 8}, "message": "series [name] was not given to this code (given: none); "
                                           "write the name of an offered series out in full in the code, as list_universe gives it"}
    assert first["benchmarks"]["example"] == {"session": "bench/mine/planted/01", "line": 16}
    # a tool that fails whatever it is sent is said as such, and no single use of it is blamed
    whole = next(x for x in finder["always_failing"] if x["tool"] == "test_signal")
    assert whole["use"] == ANY_USE and whole["benchmarks"]["failed"] == 4 and whole["real"]["sessions"] == 6
    assert len(finder["always_failing"]) == 2
    assert text.index("1. Fails every time") < text.index("explore, code with data.ref('[name].[id]')") < text.index("2. Calls refused")
    assert "benchmarks: 8 of 8 calls failed, in 4 of 4 sessions; 0 of the tool's 24 other calls failed" in text


def test_a_use_that_failed_by_luck_or_in_one_session_only_is_not_blamed(tmp_path):
    # half of all calls fail, whatever they hold; three of them hold data.frame() and happen to fail
    wide = failed("explore", "out of memory", {"code": "def explore(data):\n    return data.frame('close')\n"})
    mixed = [plain(1), failed("explore", "out of memory", {"code": PLAIN.format("AAA", 7)})] * 5
    lucky = write_bench(tmp_path / "lucky", [{"calls": [*mixed, wide, wide]}, {"calls": [*mixed, wide]}])
    # one session repeats what fails twelve times, and nobody else tries it
    alone = write_bench(tmp_path / "alone", [{"calls": [*map(plain, range(9)), *map(by_ref, range(12))]}, {"calls": [*map(plain, range(9))]}])
    for bench in (lucky, alone):
        doc, _ = surveyed(tmp_path / f"{bench.name}-page", None, [bench])
        assert doc["roles"]["finder"]["always_failing"] == [], bench.name


def test_names_an_agent_gave_never_name_a_use(tmp_path):
    own = ("import gold_model\ndef helper(gold_ret):\n    return gold_ret.rolling(5)\ndef explore(data):\n    x = data.gold_leads_0777()\n    y = silver_lags(x)\n"
           "    return data.series('AAA').rolling(window=5).agg(gold=1)\n")
    uses = uses_of(Call(1, "explore", {"code": own}, ""))
    assert {"code with data.[name]()", "code with [name]()", "code with import [name]", "code with .rolling(window=)", "code with .agg([name]=)"} <= uses
    assert not [u for u in uses if re.search("gold|silver|helper|0777", u)]
    bench = write_bench(tmp_path / "bench", [{"calls": [*map(plain, range(10)), *[failed("explore", "no such method", {"code": own}, "AttributeError")] * 5]}] * 2)
    doc, text = surveyed(tmp_path, None, [bench])
    assert doc["roles"]["finder"]["always_failing"][0]["benchmarks"]["failed"] == 10 and not re.search("gold|silver|0777", text)


def test_a_field_and_a_kind_of_value_count_as_a_use_and_what_an_agent_called_its_own_does_not_show():
    call = Call(1, "test_signal", {"code": "import scipy\nHELD = ['gold_lead', 'SPY']\ndef signal(data):\n    def mine(x):\n        return x\n"
                                           "    a = mine(data.series('SPY', 'close'))\n    return a.rolling(5).corr(a, method='spearman')\n",
                                   "outcome": {"kind": "forward_volume", "symbols": ["SPY", "QQQ"]}, "claim": "payoff", "title": "Gold leads"}, "")
    uses = uses_of(call)
    assert {"outcome.kind = 'forward_volume'", "outcome.symbols = '[name]'", "claim = 'payoff'", "title given", "code with import scipy",
            "code with data.series('[name]')", "code with .corr(method='spearman')"} <= uses
    assert not [u for u in uses if re.search("gold|SPY|QQQ|mine|Gold", u)]
    assert uses_of(Call(1, "explore", {"code": "def explore(:"}, "")) == {"code that does not parse"}


# ---------- failures by reason, and again ----------

def test_reasons_that_differ_only_in_names_ids_and_numbers_are_one(tmp_path):
    calls = [refused("test_signal", f"{fund!r} has {n} bars and sig-000{n} needs {n * 10}.5 of them; send another symbol")
             for n, fund in ((3, "SPY"), (4, "XLF"), (5, "my_fund"))]
    several = refused("explore", "rejected by the static check: line 3: a; line 9: b", check="static", problems=[
        {"line": 3, "rule": "restricted", "message": "line 3: 'open' may not be used in submitted code"},
        {"line": 9, "rule": "restricted", "message": "line 9: 'eval' may not be used in submitted code"}])
    doc, _ = surveyed(tmp_path, None, [write_bench(tmp_path / "bench", [{"calls": [calls[0], plain(1), several]}, {"calls": calls[1:]}, {"calls": [NOTHING]}])])
    rows = {r["tool"]: r for r in doc["roles"]["finder"]["failures"]}
    assert len(rows) == len(doc["roles"]["finder"]["failures"]) == 2
    assert rows["test_signal"]["message"] == "[name] has [n] bars and [id] needs [n] of them; send another symbol"
    at = rows["test_signal"]["benchmarks"]
    assert (at["calls"], at["share_of_the_tools_calls"], at["sessions"], at["again"]) == (3, 1.0, 2, 1)
    # one call with two problems of the same kind is one call
    assert rows["explore"]["message"] == "[name] may not be used in submitted code" and rows["explore"]["benchmarks"]["calls"] == 1
    assert rows["explore"]["benchmarks"]["share_of_the_tools_calls"] == 0.5 and rows["test_signal"]["real"] is None


def test_failures_are_ranked_by_the_share_of_sessions_they_touch_and_not_by_calls(tmp_path):
    often, wide = refused("chart", "the picture is too large"), refused("chart", "the title is missing")
    doc, _ = surveyed(tmp_path, None, [write_bench(tmp_path / "bench", [{"calls": [often] * 9}, {"calls": [wide]}, {"calls": [wide, plain(1)]}])])
    assert [(r["message"], r["benchmarks"]["sessions"], r["benchmarks"]["calls"]) for r in doc["roles"]["finder"]["failures"]] == [
        ("the title is missing", 2, 2), ("the picture is too large", 1, 9)]


def test_a_repeat_is_a_failure_after_the_message_was_read(tmp_path):
    late = refused("chart", "the title is missing")
    doc, text = surveyed(tmp_path, None, [write_bench(tmp_path / "bench", [
        {"calls": [late, plain(1), late, late]}, {"calls": [late, late, late], "together": True}, {"calls": [late, plain(1)]}])])
    (row,) = doc["roles"]["finder"]["failures"]
    assert row["benchmarks"] == {"calls": 7, "share_of_the_tools_calls": 1.0, "sessions": 3, "again": 2, "again_sessions": 1, "names": {},
                                 "example": {"session": "bench/mine/planted/01", "line": 2}}
    part = text.split("3. The same failure again")[1].split("4. What is left")[0]
    assert re.search(r"3 +1 \(33%\) +2 +chart +rejected: input\. the title is missing", part)


def test_a_reply_that_did_not_arrive_whole_counts_as_a_failure(tmp_path):
    cut = ("search_ledger", {}, "Error: result (71,234 characters) exceeds maximum allowed tokens. Output has been saved to /root/x/y.txt.")
    doc, text = surveyed(tmp_path, None, [write_bench(tmp_path / "bench", [{"calls": [cut, NOTHING]}])])
    (row,) = doc["roles"]["finder"]["failures"]
    assert (row["what"], row["message"]) == ("no reply: not delivered whole", "Error: result ([n] characters) exceeds maximum allowed tokens. "
                                             "Output has been saved to [name].") and "/root/x" not in text


# ---------- what is left unused, how sessions end, what is asked for ----------

def test_unused_budget_and_tools_and_the_place_of_the_first_call(tmp_path):
    doc, text = surveyed(tmp_path, None, [write_bench(tmp_path / "bench", [
        {"calls": [UNIVERSE, plain(1), plain(2), plain(3), SIGNAL], "minutes": 9.0}, {"calls": [UNIVERSE, *map(plain, range(17)), SIGNAL], "minutes": 45.0},
        {"calls": [NOTHING], "minutes": 90.0}])])
    r = doc["roles"]["finder"]
    assert r["budget"]["benchmarks"]["trials"] == {"sessions": 3, "used": 5, "limits": [20], "share": 0.25, "under_a_quarter": 1, "over_nine_tenths": 1}
    assert r["budget"]["benchmarks"]["minutes"]["share"] == 0.5 and r["budget"]["real"] == {}
    tools = r["tools"]["benchmarks"]
    assert (tools["chart"]["offered"], tools["chart"]["never_called"], tools["chart"]["first_call"]) == (3, 3, None)
    assert (tools["explore"]["never_called"], tools["explore"]["first_call"]) == (1, 2)
    assert tools["register_signal"]["first_place"] == 1.0 and tools["list_universe"]["first_place"] == 0.0
    assert re.search(r"chart +3 of 3 offered it", text) and "5" in text


def test_how_sessions_end(tmp_path):
    spent = refused("chart", "all tool calls are used up", check="budget")
    finders = write_bench(tmp_path / "f", [{"calls": [SIGNAL, SIGNAL]}, {"calls": [NOTHING]}, {"calls": [plain(1)], "ended": "turn_limit"},
                                           {"calls": [plain(1), spent, spent, SIGNAL], "ended": "time_limit"}, {"calls": [plain(1), spent]}])
    developers = write_bench(tmp_path / "d", [{"calls": [SUBMIT]}, {"calls": [DECLINE]}, {"calls": [DECLINE]},
                                              {"calls": [refused("decline", "reasons is required")], "ended": "error"}], "developer")
    doc, text = surveyed(tmp_path, None, [finders, developers])
    f, d = (doc["roles"][role]["ends"]["benchmarks"] for role in ("finder", "developer"))
    assert list(f["ends"].values()) == [2, 1, 2] and f["cut_off"] == {"turn_limit": 1, "time_limit": 1}
    assert (f["cut_off_with_nothing"], f["used_up_calls_or_trials"], f["handed_in_each"], f["other_endings"]) == (1, 2, 1.5, {})
    assert d["ends"] == {"submitted a strategy": 1, "declined": 2, "handed in nothing and did not close": 1} and d["other_endings"] == {"error": 1}
    assert "FINDERS: 5 benchmark session(s)" in text and "DEVELOPERS: 4 benchmark session(s)" in text
    # a call refused because the budget is spent blames no use of the tool
    assert doc["roles"]["finder"]["always_failing"] == []


def test_a_call_the_session_never_got_a_reply_to_is_not_done(tmp_path):
    bench = write_bench(tmp_path / "bench", [{"calls": [plain(1), ("register_signal", {}, None)], "ended": "time_limit"}] * 3)
    doc, _ = surveyed(tmp_path, None, [bench])
    r = doc["roles"]["finder"]
    assert list(r["ends"]["benchmarks"]["ends"].values()) == [0, 0, 3] and r["ends"]["benchmarks"]["cut_off_with_nothing"] == 3
    (row,) = r["failures"]
    assert (row["tool"], row["what"], row["benchmarks"]["calls"]) == ("register_signal", "no reply: the session ended before one came", 3)
    assert r["always_failing"] == [], "it says nothing of how the tool was used"


def ask(title, need):
    return ok("request_tool", {"title": title, "need": need, "why": "It would help."})


def test_requests_in_nearly_the_same_words_are_one_and_the_two_kinds_stay_apart(tmp_path):
    bench = write_bench(tmp_path / "bench", [{"calls": [ask("Longer charts", "Charts with more than 300 bars")]}, {"calls": [ask("Lagged regression", "A regression over lags")]},
                                             {"calls": [refused("request_tool", "too many", {"title": "Longer charts", "need": "Charts with more bars"})]}])
    inst = write_instance(tmp_path / "inst", [{"calls": [ask("Longer chart", "A chart with more bars of GLD"), ask("Longer charts", "Charts with more bars")]}])
    doc, text = surveyed(tmp_path, inst, [bench])
    asked = {x["title"].rstrip("s"): x for x in doc["roles"]["finder"]["asked_for"]["groups"]}
    assert set(asked) == {"Longer chart", "Lagged regression"}
    assert asked["Longer chart"]["real"] == {"requests": 2, "sessions": 1} and asked["Longer chart"]["benchmarks"] == {"requests": 1, "sessions": 1}
    assert "real: 2 in 1 session(s), benchmarks: 1 in 1 session(s): Longer chart" in text and "GLD" not in text
    assert "real: 2 request(s) with 2 wish(es); benchmarks: 2 request(s) with 2 wish(es); 2 group(s), of which 1 hold one wish" in text
    assert "A group is by wording only" in text


# what most requests say in the same words, whatever they ask for
THE_REST = (" Input: the formula as in test_signal and an outcome with kind, symbol and horizon. Output: the rank correlation with its range and the number of "
            "independent windows, for GLD and my_fund. It should follow the rules on later data and count as one trial.")
DIFFERENT = [("Pooled tests for volatility", "Let test_signal take several symbols for a volatility outcome."),
             ("Partial correlation by period", "Show the partial correlation of each sub-period."),
             ("Luck threshold for screens", "Say what the best of many screened candidates would reach by luck."),
             ("Page through the ledger listing", "search_ledger should give its listing in pages."),
             ("Entry delay", "Start the outcome a day after the signal."), ("Let a strategy limit its funds", "A strategy names the funds it may hold.")]
ALSO_POOLED = [("Volatility tests pooled over symbols", "Pool the later volatility of a list of symbols."),
               ("Pool volatility outcomes", "I want volatility measured over all funds of a group at once.")]


def test_requests_that_share_only_how_they_are_put_stay_apart_and_one_wish_in_different_words_is_one_group(tmp_path):
    sessions = [{"calls": [ask(title, need + THE_REST)]} for title, need in [*DIFFERENT, *ALSO_POOLED]]
    doc, text = surveyed(tmp_path, None, [write_bench(tmp_path / "bench", sessions)])
    first, *others = doc["roles"]["finder"]["asked_for"]["groups"]
    assert first["benchmarks"] == {"requests": 3, "sessions": 3} and "olatility" in first["title"] and first["most_different"] == []
    assert sorted(x["title"] for x in others) == sorted(title for title, _ in DIFFERENT[1:])


def test_a_wish_must_be_like_the_whole_group_and_not_like_one_of_it():
    # each is like the next one, and the ends have nothing in common
    names = ["gold", "copper", "silver", "oil", "wheat", "sugar", "coffee", "cotton"]
    chain = [{"title": f"{a} {b} {c}", "need": ""} for a, b, c in zip(names, names[1:], names[2:])]
    like = likeness(chain)
    assert min(like[i, i + 1] for i in range(len(chain) - 1)) > 0.5 and like[0, -1] == 0
    assert max(map(len, alike(like))) <= 3


def test_the_title_says_most_and_what_is_masked_or_stands_far_down_says_nothing():
    pages, delay = "Return the ledger listing in pages.", "Start the outcome a day after the signal."
    a, same_title, same_text = {"title": "Turnover estimate", "need": pages}, {"title": "Turnover estimates", "need": delay}, {"title": "Quantile table", "need": pages}
    like = likeness([a, same_title, same_text])
    assert like[0, 1] > 2 * like[0, 2] > 0
    assert words("Breadth of [name], [id] and [left out] over [n] days") == words("breadths over a day")
    far = [dict(w, need=w["need"].ljust(300) + " Copper beside silver.") for w in (a, same_title, same_text)]
    assert (likeness(far) == like).all()


def test_a_request_with_several_wishes_is_split_and_a_list_of_what_one_thing_returns_is_not(tmp_path):
    for need in ("Two additions would help: (1) pooled volatility tests; (2) pages in the ledger listing.", "1. pooled volatility tests\n2. pages in the ledger listing",
                 "First, pooled volatility tests; and second, pages in the ledger listing.", "I need\n- pooled volatility tests\n- pages in the ledger listing."):
        assert [re.sub(r"\W+$", "", text) for _, text in wishes_of("Two wishes", need)] == ["pooled volatility tests", "pages in the ledger listing"], need
    assert wishes_of("", "(a) Entry delay: start the outcome later. (b) Longer charts: show more bars.") == [
        ("Entry delay", "start the outcome later."), ("Longer charts", "show more bars.")]
    for need in ("A table that returns for each fifth: (1) the count of days there, (2) the mean outcome with its range.", "Allow lag 1. A lag of 2. is also fine",
                 "A volume chart at lag 3) with a longer history and at lag 1) with a shorter history", "Allow lag 0: show current values. 9. More of them"):
        assert wishes_of("One", need) == [("One", need)]
    bench = write_bench(tmp_path / "bench", [{"calls": [ask("Three things", "(1) Entry delay: start the outcome a day later. (2) Pool the volatility tests of all funds. (3) Entry delay of the outcome by a day.")]},
                                             {"calls": [ask("Entry delay", "Start the outcome a day later."), ask("GLD 0.5", "It was confirmed.")]}])
    doc, text = surveyed(tmp_path, None, [bench])
    asked = doc["roles"]["finder"]["asked_for"]
    assert asked["benchmarks"] == {"requests": 3, "wishes": 5, "blanked_whole": 1}
    # two wishes for one thing in a request are one request for it
    assert [(x["title"], x["wishes"], x["benchmarks"]["requests"]) for x in asked["groups"]] == [("Entry delay", 3, 2), ("Pool the volatility tests of all funds.", 1, 1)]
    assert "1 wish(es) stand in no group: nothing was left of them" in text
    _, text = surveyed(tmp_path / "blank", None, [write_bench(tmp_path / "all-blank", [{"calls": [ask("GLD 0.5", "It was confirmed.")]}])])
    assert "benchmarks: 1 request(s) with 1 wish(es); 0 group(s)" in text and "1 wish(es) stand in no group" in text


def test_a_large_group_that_may_be_mixed_shows_its_most_different_titles(tmp_path):
    several = [("Breakdown table by sector", ""), *[("Breakdown table by weekday", "")] * LARGE, ("Breakdown table by month", "")]
    one = [("Longer charts", "Charts with more bars."), *[("Longer chart", "A chart with more bars.")] * LARGE]
    doc, text = surveyed(tmp_path, None, [write_bench(tmp_path / "bench", [{"calls": [ask(title, need or f"A {title}")]} for title, need in [*several, *one, *DIFFERENT]])])
    groups = {x["title"]: x for x in doc["roles"]["finder"]["asked_for"]["groups"]}
    assert set(groups["Breakdown table by weekday"]["most_different"]) == {"Breakdown table by sector", "Breakdown table by weekday", "Breakdown table by month"}
    alone = next(x for title, x in groups.items() if title.startswith("Longer chart"))
    assert alone["wishes"] == LARGE + 1 and alone["most_different"] == []
    assert text.count("may be about several things. The most different: Breakdown table by ") == 1
    like, titles = likeness([{"title": title, "need": ""} for title, _ in [*several, *DIFFERENT]]), [title for title, _ in several]
    assert len(most_different(like, list(range(LARGE)), titles)) == 2 and most_different(like, list(range(LARGE - 1)), titles) == []


# ---------- where a call holds the name a message gives ----------

def test_a_name_that_was_written_out_is_told_from_one_the_code_built(tmp_path):
    whole = [failed("explore", NOT_GIVEN.format("GOLD"), {"code": BY_REF.format("GOLD", n)}, "KeyError") for n in (5, 6)]
    built = failed("explore", NOT_GIVEN.format("GOLD"), {"code": "def explore(data):\n    return {'x': data.ref('SG.' + 'GO' + 'LD')}\n"}, "KeyError")
    doc, text = surveyed(tmp_path, write_instance(tmp_path / "inst", [{"calls": [built, plain(1)]}, {"calls": [built, plain(1)]}]), [write_bench(tmp_path / "bench", [{"calls": whole}, {"calls": [built]}])])
    (row,) = doc["roles"]["finder"]["failures"]
    assert row["real"]["names"] == {NOWHERE: 2} and row["benchmarks"]["names"] == {IN_CODE: 2, NOWHERE: 1}
    assert "<its name: real nowhere in the call in 2; benchmarks written out in the code in 2, nowhere in the call in 1>" in text
    assert "told in 2 of them: error: KeyError. series [name] was not given" in text and "<its name: nowhere in the call in 2>" in text and "GOLD" not in text


@pytest.mark.parametrize("message, code, more, place", [
    ("name 'pdx' is not defined", "x = pdx.Series()", {}, IN_CODE), ("'open' may not be used in submitted code", "open('x')", {}, IN_CODE),
    ("'DataView' object has no attribute 'prices'", "data.prices('AAA')", {}, IN_CODE), ('"gold_lead"', "x['gold_' + 'lead']", {}, NOWHERE),
    ("signal 'gold_lead' must be one of 'close', 'open'", "data.series('AAA', 'close')", {}, NOWHERE), ("'GLD' is unknown", "x = 1", {"outcome": {"symbols": ["GLD"]}}, ELSEWHERE),
    ("no pair of 'GLD' and 'XLF'", "x = 'GLD'", {}, PARTLY), ("signal sig-0042 was not given", "data.signal('sig-0042')", {}, IN_CODE), ("signal sig-0042 was not given", "data.signal('sig-' + '0042')", {}, NOWHERE),
    (f"series {'SG.' + 'A' * 37!r} was not given", f"data.ref({'SG.' + 'A' * 50!r})", {}, IN_CODE), ("series 'SG.A' was not given", "data.ref('SG.A.B')", {}, NOWHERE),
    ("unsupported operand type(s) for +: 'int' and 'str'", "1 + 'x'", {}, None), ("out of memory", "x = 1", {}, None), ("'(' was never closed", "f(", {}, None),
    ("name 'x1' is not known", None, {}, None), ("name 'x1' is not known  ", "# x1\ny = 1", {}, NOWHERE)])
def test_where_a_call_holds_what_the_message_names(message, code, more, place):
    assert place_of_name(message, {"code": code, **more}) == place


# ---------- a real instance ----------

def test_the_same_figures_by_day_show_what_grows(tmp_path):
    def listing(size):
        return ok("search_ledger", items="x" * size)
    late = refused("search_ledger", "the listing is too long", check="limit")
    inst = write_instance(tmp_path / "inst", [
        {"day": "2026-01-01", "calls": [listing(100), SIGNAL]}, {"day": "2026-01-02", "calls": [listing(1000), NOTHING]},
        {"day": "2026-01-02", "calls": [late, NOTHING]}, {"day": "2026-01-03", "calls": [late, late, plain(1)], "ended": "turn_limit"}])
    doc, text = surveyed(tmp_path, inst)
    days = doc["roles"]["finder"]["days"]
    assert [(d["day"], d["sessions"], d["calls"], d["failed"], d["cut_off"], d["touched_by_reason"]) for d in days] == [
        ("2026-01-01", 1, 2, 0, 0, [0]), ("2026-01-02", 2, 4, 1, 0, [1]), ("2026-01-03", 1, 3, 2, 1, [1])]
    assert days[1]["tools"]["search_ledger"]["longest_reply"] > 1000 > days[0]["tools"]["search_ledger"]["longest_reply"]
    assert "7. Real sessions by the day they began" in text
    doc, _ = surveyed(tmp_path / "later", inst, since="2026-01-02")
    assert doc["roles"]["finder"]["sessions"] == {"real": 3, "benchmarks": 0} and [d["day"] for d in doc["roles"]["finder"]["days"]] == ["2026-01-02", "2026-01-03"]


def test_what_no_session_met_lately_is_dated_and_stands_apart(tmp_path):
    def session(*calls, day="2026-01-01"):
        return {"day": day, "calls": [plain(1), *calls, NOTHING]}
    late, large = refused("chart", "the title is missing"), refused("chart", "the picture is too large")
    drawn = ok("chart", {"title": "Calm"})
    # by_ref fails in the first sessions and works later, `late` met three sessions twice, `large` stays
    works = ok("explore", {"code": BY_REF.format("0" * 20, 5)})
    old = [session(*[by_ref(n)] * 4, late, late) for n in range(3)]
    new = [session(*([works] if n == 5 else []), *([drawn] if n in (2, 7) else []), *([large, large] if n == GONE - 1 else []), day="2026-01-02") for n in range(GONE)]
    bench = write_bench(tmp_path / "bench", [session(late)])
    doc, text = surveyed(tmp_path, write_instance(tmp_path / "inst", [*old, *new]), [bench])
    r = doc["roles"]["finder"]
    rows = {x["message"][:12]: x for x in r["failures"]}
    assert [x["gone"] for x in r["failures"]] == [False, True, True] and r["failures"][0] is rows["the picture "]
    title = rows["the title is"]
    assert title["real"]["seen"] == {"last_seen": "2026-01-01T10:02:00Z", "sessions_since": GONE, "tried_since": 3} and title["again_gone"]
    assert rows["the picture "]["real"]["again_seen"] == {"last_seen": f"2026-01-02T10:{GONE + 2}:00Z", "sessions_since": 0, "tried_since": 0}
    (use,) = r["always_failing"]
    assert use["gone"] and use["real"]["seen"] == {"last_seen": "2026-01-01T10:02:00Z", "sessions_since": GONE, "tried_since": 1}
    # what still happens comes first, though it touched fewer sessions
    for part, until in (("1. Fails every time", "2. Calls refused"), ("2. Calls refused", "3. The same failure"), ("3. The same failure", "4. What is left")):
        here = text.split(part)[1].split(until)[0]
        assert f"Probably gone: met by none of the {GONE} newest real sessions of this role" in here
        if not part.startswith("1"):
            assert here.index("the picture is too large") < here.index("Probably gone") < here.index("the title is missing")
            assert re.search(rf"2026-01-01 10:02 +{GONE} +3 .*chart +rejected: input\. the title is missing", here)
    assert f"last seen 2026-01-01 10:02; {GONE} session(s) began after that, and 1 of them used it so without failing" in text
    assert "Sessions that met the commonest failures of part 2" in text and r["followed_by_day"][0]["message"] == "the picture is too large"

    # one session fewer since, and it is not set apart; a benchmark alone has no such dates
    doc, text = surveyed(tmp_path / "fewer", write_instance(tmp_path / "fewer-inst", [*old, *new[1:]]))
    assert not any(x["gone"] or x["again_gone"] for x in doc["roles"]["finder"]["failures"]) and "Probably gone" not in text
    # met again lately, but nobody ran into it a second time: only part 3 sets it apart
    doc, _ = surveyed(tmp_path / "once", write_instance(tmp_path / "once-inst", [*old, *new[:-1], session(late, day="2026-01-02")]))
    row = next(x for x in doc["roles"]["finder"]["failures"] if x["message"] == "the title is missing")
    assert (row["gone"], row["again_gone"], row["real"]["seen"]["sessions_since"], row["real"]["again_seen"]["sessions_since"]) == (False, True, 0, GONE)
    doc, text = surveyed(tmp_path / "untried", write_instance(tmp_path / "untried-inst", [*old, *[session()] * GONE]))
    assert "none of them used it so: whether it still fails is not known" in text
    doc, text = surveyed(tmp_path / "alone", None, [bench])
    assert "last seen" not in text.split("2. Calls refused")[1] and "seen" not in doc["roles"]["finder"]["failures"][0]["benchmarks"]


# what a real instance's records hold and the survey may not show
SECRETS = ("0.0777", "0777", "4.321", "GLD", "gld", "XLF", "sig-0042", "str-0007", "ev-0003", "confirmed", "parked", "holdout", "survived", "Sharpe",
           "gold leads", "Gold leads", "my_gold", "stands at")


def test_nothing_of_what_was_found_reaches_the_page(tmp_path, capsys):
    results = {"rank_correlation": 0.0777, "confirmation": "confirmed", "strategies": [{"strategy_id": "str-0007", "verdict": "parked", "sharpe": 4.321}]}
    code = "def explore(data):\n    my_gold = data.series('GLD')\n    if my_gold.mean() > 0:\n        raise ValueError(f'gold leads by {my_gold.mean()}')\n    return {}\n"
    calls = [ok("list_universe", symbols=[{"symbol": "GLD"}, {"symbol": "XLF"}]), ok("search_ledger", {"id": "sig-0042"}, **results),
             failed("explore", "gold leads by 0.0777", {"code": code}),
             refused("run_research_backtest", "signal sig-0042 is unconfirmed: its range includes 0.0777. Name a confirmed signal", check="signals"),
             refused("run_research_backtest", "the strategy holds GLD and gld at 4.321 percent of the account", check="constraints"),
             failed("chart", "\"my_gold_series\"", {"code": "def chart(data):\n    return {'gold leads': data.series('GLD')}\n"}, "KeyError"),
             refused("submit_strategy", "str-0007 was evaluated as ev-0003: it survived the holdout with 4.321", check="submit"),
             ok("request_tool", {"title": "Gold leads 0.0777 after sig-0042", "need": "A chart of GLD beside XLF. The signal was confirmed. Its Sharpe stands at 4.321.",
                                 "why": "It survived the holdout."}),
             ok("decline", {"signal_ids": ["sig-0042"], "reasons": "The correlation was 0.0777, so gold leads."})]
    secret = {"role": "developer", "calls": calls, "final_text": "Gold leads: 0.0777, confirmed, parked. I stopped because few turns were left for GLD.",
              "strategies_submitted": [{"title": "Gold leads", "headline": {"sharpe": 4.321}}]}
    inst = write_instance(tmp_path / "inst", [secret, secret])
    book = Ledger(inst / "ledger")
    book.write_signal({"title": "Gold leads", "measurements": {"rank_correlation": 0.0777}, "confirmation": "confirmed", "store": "curated"}, "x = 1\n")
    sorter(tmp_path / "stub", inst, [{"name": "Out of turns", "what": "Few turns were left.", "numbers": [1, 2]}])
    before = contents(inst)
    assert main(["agent", "survey-sessions", "--instance", str(inst), "--reasons", "--model", "sorter-1"]) == 0
    after, shown = contents(inst), capsys.readouterr()
    new = sorted(set(after) - set(before), key=lambda f: ("survey.json" not in f, f))
    assert {Path(f).name for f in new} == {"survey.json", "survey.txt", "message.md", "answer.txt", "session.json", "transcript.jsonl"}
    assert all(f.startswith("reports/session-survey/") for f in new)
    assert "I stopped because few turns were left for [name]." in after[next(f for f in new if f.endswith("message.md"))].decode()
    assert {f: after[f] for f in before} == before, "reading changes nothing"
    for secret_text in SECRETS:
        for page in (shown.out, *(after[f].decode() for f in new)):
            page = page.replace("may tell a result", "")
            assert secret_text not in page, secret_text
    folder = (inst / new[0]).parent
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700 and all(stat.S_IMODE((inst / f).stat().st_mode) == 0o600 for f in new)
    # and still it says what went wrong
    rows = {(r["tool"], r["what"]): r["message"] for r in json.loads(after[new[0]])["roles"]["developer"]["failures"]}
    assert rows == {("explore", "error: ValueError"): "[written by the agent's own code]", ("run_research_backtest", "rejected: signals"): "[left out]",
                    ("run_research_backtest", "rejected: constraints"): "[left out]", ("chart", "error: KeyError"): "[name]",
                    ("submit_strategy", "rejected: submit"): "[left out]"}


@pytest.mark.parametrize("raised, hidden", [
    ("raise ValueError('silver leads')", True), ("problem = ValueError\n    raise problem('silver leads')", True), ("raise (ValueError)('silver leads')", True),
    ("raise [ValueError][0]('silver leads')", True), ("raise KeyError('x')", False), ("try:\n        pass\n    except KeyError:\n        raise", False)])
def test_a_message_the_code_may_have_written_is_not_shown(tmp_path, raised, hidden):
    code = f"def explore(data):\n    {raised}\n"
    doc, text = surveyed(tmp_path, None, [write_bench(tmp_path / "bench", [{"calls": [failed("explore", "silver leads", {"code": code})]}])])
    (row,) = doc["roles"]["finder"]["failures"]
    assert row["message"] == ("[written by the agent's own code]" if hidden else "silver leads") and ("silver" in text) != hidden


def test_a_tool_the_agent_made_up_is_not_named(tmp_path):
    doc, text = surveyed(tmp_path, None, [write_bench(tmp_path / "bench", [{"calls": [("gold_leads_0777", {}, "No such tool available"), plain(1)]}])])
    assert "gold" not in text + json.dumps(doc["roles"]) and [r["tool"] for r in doc["roles"]["finder"]["failures"]] == ["[name]"]


def test_blanking_by_hand():
    assert blanked("'gold_lead'") == "[name]" and blanked("float64 of AAA/BBB at -1.5e-3") == "float[n] of [name] at [n]"
    assert blanked("line 12: the number 5021 lies inside this store's range; it's late") == "the number [n] lies inside this store's range; it's late"
    # quotes round the whole message are Python's; two names in quotes at its ends are not such
    assert blanked("'DataView' object has no attribute 'goldlead'") == "[name] object has no attribute [name]"
    message = "no 'goldlead' here\nor \"there\""
    assert blanked(repr(message)) == blanked(message) == "no [name] here or [name]" and repr(message).count("\\'") == 2
    assert blanked("signal sig-0012 is not confirmed. Name another signal.") == "[left out] Name another signal."
    assert blanked_prose("A chart of GLD and spy since 2020-01-05. The return was 3. It held up. Its confirmation was weak. No form passed the gates.", frozenset({"SPY"})) == "A chart of [name] since [n]."
    assert (shape("SG.0123456789ABCDEF0123"), shape("close"), shape("sig-0001:AAA"), shape("gold_lead"), shape("two words")) == (
        "[name].[id]", "close", "[id]:[name]", None, None)


# ---------- what is counted, named or refused ----------

def test_sessions_that_cannot_be_read_are_named_and_older_ones_read_as_far_as_they_go(tmp_path):
    good = {"calls": [plain(1), NOTHING]}
    inst = write_instance(tmp_path / "inst", [good, good, good, good, dict(good, session=None, budget=None, tool_calls=None, wall_seconds=None), dict(good, role="evaluator")])
    runs = sorted((inst / "reports" / "runs").iterdir())
    (runs[0] / "agent_summary.json").unlink()
    (runs[1] / "transcript.jsonl").unlink()
    (runs[2] / "agent_summary.json").write_text('{"role": "fin')
    doc, text = surveyed(tmp_path, inst)
    assert [(x["session"], x["why"].split(":")[0]) for x in doc["left_out"]] == [
        (runs[0].name, "unfinished"), (runs[1].name, "it has no transcript"), (runs[2].name, "it cannot be read (JSONDecodeError)")]
    r = doc["roles"]["finder"]
    assert r["sessions"]["real"] == 2 and doc["other_roles"] == {"evaluator": 1}
    # the older one has no list of tools in its summary, so its first event is used, and no limits
    assert r["tools"]["real"]["chart"]["offered"] == 2 and r["budget"]["real"]["trials"]["sessions"] == 1
    assert "Left out of every figure: 3 session(s)" in text and runs[1].name in text and "1 session(s) of the role evaluator" in text


def test_a_session_that_never_began_is_named(tmp_path):
    doc, _ = surveyed(tmp_path, None, [write_bench(tmp_path / "bench", [{"calls": [], "ended": "gate_failure"}, {"calls": [NOTHING]}])])
    assert doc["left_out"] == [{"kind": "benchmarks", "session": "bench/mine/planted/01", "why": "it made no call (ended: gate_failure)"}]
    assert doc["sources"][0]["finder"] == 1 and doc["sources"][0]["left_out"] == 1


STOPPED = {"finished": None, "stopped": "KeyboardInterrupt: "}


@pytest.mark.parametrize("about", [{"reserved": True}, {"seed": RESERVED_START}, {"reserved": True, **STOPPED}])
def test_reserved_benchmarks_are_refused(tmp_path, about):
    good, bad = write_bench(tmp_path / "good", [{"calls": [NOTHING]}]), write_bench(tmp_path / "bad", [{"calls": [NOTHING]}], **about)
    with pytest.raises(AgentError, match="bad: this benchmark ran on reserved markets"):
        survey_sessions(None, [good, bad], out=tmp_path / "page")
    assert not (tmp_path / "page").exists()


def test_an_unfinished_benchmark_is_left_out_and_named(tmp_path):
    good, bad = write_bench(tmp_path / "good", [{"calls": [NOTHING]}]), write_bench(tmp_path / "bad", [{"calls": [refused("chart", "the title is missing")]}], **STOPPED)
    said = []
    doc, text = surveyed(tmp_path, None, [bad, good], say=said.append)
    assert doc["left_out_benchmarks"] == [{"benchmark": str(bad), "why": "this benchmark is not finished (it stopped early: KeyboardInterrupt: )"}]
    assert f"Left out: {bad}: this benchmark is not finished" in text and any(str(bad) in s for s in said)
    assert [s["name"] for s in doc["sources"]] == [str(good)] and doc["roles"]["finder"]["sessions"]["benchmarks"] == 1 and doc["roles"]["finder"]["failures"] == []
    with pytest.raises(AgentError, match="nothing to survey: .*bad: this benchmark is not finished"):
        survey_sessions(None, [bad], out=tmp_path / "other")
    assert not (tmp_path / "other").exists()


def test_the_survey_a_benchmark_writes_of_itself_is_the_one_the_command_gives(tmp_path, monkeypatch):
    monkeypatch.setattr("engine.agents.session_survey.now_utc", lambda: "2026-01-02T03:04:05Z")     # both are written at one moment
    bench = write_bench(tmp_path / "bench", [{"calls": [refused("chart", "the title is missing"), NOTHING]}, {"calls": [SUBMIT]}], suite="earlier-work")
    before = contents(bench)
    for _ in range(2):                                      # a second one takes the place of the first
        page = survey_bench(bench)
    doc, text = surveyed(tmp_path, None, [bench])
    assert page == bench / "survey" / "survey.txt" and page.read_text() == text
    assert json.loads(page.with_name("survey.json").read_text()) == doc and doc["sources"][0]["developer"] == 2
    assert stat.S_IMODE(page.stat().st_mode) == 0o600 and stat.S_IMODE(page.parent.stat().st_mode) == 0o700
    assert {k: v for k, v in contents(bench).items() if not k.startswith("survey/")} == before


@pytest.mark.parametrize("about, message", [({}, None), ({"reserved": True}, "reserved markets"), (STOPPED, "not finished"), (None, "holds no benchmark")])
def test_a_benchmark_surveys_itself_and_keeps_its_result_when_that_fails(tmp_path, capsys, monkeypatch, about, message):
    out, card = tmp_path / "bench", {"evaluator": None, "totals": {"planted": {"mine": {"finished": 1, "sessions": 1}}}}
    if about is not None:
        write_bench(out, [{"calls": [NOTHING]}], **about)
    monkeypatch.setattr("engine.agents.bench.run_bench", lambda *a, **k: card)
    monkeypatch.setattr("engine.agents.bench.format_bench", lambda c: "THE SCORECARD\n")
    assert main(["agent", "bench", "--suite", "graded", "--out", str(out)]) == 0
    said, page = capsys.readouterr(), out / "survey" / "survey.txt"
    assert "THE SCORECARD" in said.out and page.is_file() == (message is None)
    assert str(page) in said.out if message is None else message in said.err and "no survey of the sessions" in said.err


def test_two_benchmarks_in_folders_of_one_name_stay_two(tmp_path):
    late = refused("chart", "the title is missing")
    benches = [write_bench(tmp_path / x / "out", [{"calls": [late, late]}]) for x in "ab"]
    doc, _ = surveyed(tmp_path, None, benches)
    r = doc["roles"]["finder"]
    assert r["failures"][0]["benchmarks"]["sessions"] == 2 and r["always_failing"][0]["benchmarks"]["sessions"] == 2


def test_the_page_never_replaces_the_records_of_a_session(tmp_path):
    inst = write_instance(tmp_path / "inst", [{"calls": [plain(1), NOTHING], "final_text": ""}])
    other = write_instance(tmp_path / "other", [{"calls": [NOTHING]}])
    (run,), (elsewhere,) = ((i / "reports" / "runs").iterdir() for i in (inst, other))
    before = contents(tmp_path)
    for out, message in ((run, "must not be inside"), (elsewhere, "something other than a survey"), (run / "transcript.jsonl", "must not be inside"),
                         (elsewhere / "transcript.jsonl", "something other than a survey")):
        with pytest.raises(AgentError, match=message):
            survey_sessions(inst, reasons=True, model="sorter-1", out=out)
    assert contents(tmp_path) == before
    for _ in range(2):                                      # an earlier survey is replaced
        assert (survey_sessions(inst, out=tmp_path / "page")[0] / "survey.txt").is_file()


def test_what_else_is_refused(tmp_path, capsys):
    bench, inst = write_bench(tmp_path / "bench", [{"calls": [NOTHING]}]), write_instance(tmp_path / "inst", [])
    for more, message in (({}, "name what to survey"), ({"benches": [bench]}, "needs --out"), ({"benches": [bench], "since": "2026-01-01", "out": tmp_path / "p"}, "--since is for"),
                          ({"instance": inst, "since": "yesterday"}, "needs a date"), ({"benches": [bench], "out": bench / "page"}, "must not be inside"),
                          ({"instance": inst, "out": inst / "ledger" / "page"}, "must not be inside"), ({"benches": [bench], "out": REPO_ROOT / "page"}, "outside the repository"),
                          ({"benches": [inst], "out": tmp_path / "p"}, "holds no benchmark")):
        with pytest.raises(AgentError, match=message):
            survey_sessions(**more)
    mark = inst / "config" / "instance.yaml"
    mark.write_text(yaml.safe_dump({"kind": "research", "trial_copy_of": "/somewhere"}))
    with pytest.raises(AgentError, match="throwaway copy"):
        survey_sessions(inst)
    assert main(["agent", "survey-sessions", "--bench", str(bench)]) != 0 and "needs --out" in capsys.readouterr().err


def test_one_role_and_several_processes_give_the_same_page(tmp_path):
    late = refused("chart", "the title is missing")
    finders = write_bench(tmp_path / "f", [{"calls": [UNIVERSE, plain(n), by_ref(n), late, SIGNAL]} for n in range(45)])
    developers, before = write_bench(tmp_path / "d", [{"calls": [DECLINE]}], "developer"), contents(tmp_path / "f")
    one, _ = surveyed(tmp_path / "one", None, [finders, developers], parallel=1)
    two, text = surveyed(tmp_path / "two", None, [finders, developers], parallel=2)
    assert one["roles"] == two["roles"] and set(one["roles"]) == {"finder", "developer"} and contents(tmp_path / "f") == before
    only, text = surveyed(tmp_path / "only", None, [finders, developers], role="developer")
    assert set(only["roles"]) == {"developer"} and only["roles"]["developer"] == one["roles"]["developer"] and "FINDERS" not in text


# ---------- why sessions stop: one model session that sorts, with a stand-in for the model ----------

def sorter(folder: Path, config_of: Path, groups, **scenario) -> Path:
    """Let the sorting session be played by a stub without tools that gives this answer."""
    answer = groups if isinstance(groups, str) else json.dumps({"groups": groups})
    stub = agent_stub.install(folder, {"mode": "fake", "final_text": answer, "init": {"mcp_servers": []}, **scenario})
    set_config(Instance(config_of), "agents", command=str(stub), work_dir=str(folder / "work"))
    return folder


def test_reasons_are_sorted_by_a_model_and_counted_by_the_engine(tmp_path, capsys):
    def stops(why, day):
        return {"day": day, "calls": [plain(1), ok("report_nothing_found", {"summary": "Nothing", "reasons": why, "tried": "Much."})]}
    spent = {"calls": [plain(1)], "final_text": "# Report\n- I looked at **calm** weeks\n- I stopped because no trials were left.\nThe correlation was 0.0777 on GLD."}
    inst = write_instance(tmp_path / "inst", [stops("Costs were larger than the effect on GLD. It was confirmed.", "2026-01-01"), stops("Costs ate it.", "2026-01-02"), spent,
                                              {"calls": [plain(1)], "final_text": "The Sharpe was 4.321."}])
    bench = write_bench(tmp_path / "bench", [spent])
    jobs = [*instance_jobs(Instance(inst), None), *bench_jobs(bench)]
    assert not any(f.stopping for f in read_all(jobs)), "what agents write on stopping is read only when asked for"
    texts = numbered(read_all([replace(j, reasons=True) for j in jobs]))
    assert sorted(f.stopping for f in texts.values()) == ["I stopped because no trials were left."] * 2 + [
        "Nothing Costs ate it.", "Nothing Costs were larger than the effect on [name]."]
    costs = [n for n, f in texts.items() if "Costs" in f.stopping]
    stub = sorter(tmp_path / "stub", inst, [{"name": "Costs ate the effect", "what": "Trading cost more than it brought.", "numbers": costs},
                                            {"name": "No trials left", "what": "The budget was used up.", "numbers": [n for n in texts if n not in costs]}])
    before = contents(inst / "ledger")
    page = tmp_path / "page"
    assert main(["agent", "survey-sessions", "--instance", str(inst), "--bench", str(bench), "--out", str(page), "--reasons", "--model", "sorter-1"]) == 0
    text, doc = capsys.readouterr().out, json.loads((page / "survey.json").read_text())["reasons"]
    first, second = doc["groups"]
    assert first["roles"]["finder"] == {"kinds": {"real": 2}, "sources": {str(inst): 2}, "days": {"2026-01-01": 1, "2026-01-02": 1}}
    assert second["roles"]["finder"]["kinds"] == {"real": 1, "benchmarks": 1} and second["roles"]["finder"]["days"] == {"2026-01-01": 1}
    assert doc["without_a_text"] == 1 and doc["texts"] == {"finder": {"real": 3, "benchmarks": 1}}
    assert re.search(r"1 \(33%\) +1 \(100%\) +No trials left +The budget was used up\.", text) and "7. Real sessions by the day" in text

    # the session has no tools and is told neither which session a text is from nor any result
    (seen,) = agent_stub.observed(stub)
    message = seen["stdin"]
    assert seen["argv"][:3] == ["-p", "--tools", ""] and seen["mcp_config"] == {"mcpServers": {}} and seen["system_prompt"].startswith("You sort short texts")
    assert message == (page / "message.md").read_text() and "4 texts follow" in message and "(finder, reported that nothing was found) Nothing Costs" in message
    assert not re.search(r"0777|4\.321|GLD|run-|2026|bench|confirmed|Sharpe|real", message)
    assert contents(inst / "ledger") == before and all(stat.S_IMODE(f.stat().st_mode) == 0o600 for f in page.iterdir())


def test_a_report_sent_twice_is_read_once_and_the_closing_tools_have_their_names(tmp_path):
    """Where a finder is shown an overview before its session closes, its first report does not close it."""
    report = {"summary": "Nothing", "reasons": "Costs ate it.", "tried": "Much."}
    calls = [ok("close_session", {"dead_ends": []}, assignment="open"), ok("report_nothing_found", report, assignment="open"), plain(1),
             ok("report_nothing_found", dict(report, reasons="Costs ate it all."), assignment="closed")]
    inst = write_instance(tmp_path / "inst", [{"calls": calls}])
    (facts,) = read_all([replace(j, reasons=True) for j in instance_jobs(Instance(inst), None)])
    assert facts.stopping == "Nothing Costs ate it all." and facts.end == "reported that nothing was found"
    assert [c.tool for c in facts.calls] == [tool for tool, _, _ in calls]
    # a session that only asked to close, with nothing to hand in, did not close
    (facts,) = read_all(instance_jobs(Instance(write_instance(tmp_path / "two", [{"calls": calls[:1]}])), None))
    assert facts.end == NOTHING_HANDED_IN


@pytest.mark.parametrize("groups, message", [
    ("I would rather not.", "not one JSON object"), ('{"groups": []}', "needs `groups`"), ([{"name": "a", "what": "b", "numbers": [1, 2]}], "1 of 3 texts stand in no group"),
    ([{"name": "a", "what": "b", "numbers": [1, 2, 3]}, {"name": "c", "what": "d", "numbers": [3]}], "1 of 3 texts stand in no group or in more"),
    ([{"name": "a", "what": "b", "numbers": [1, 2, 3, 4]}], "not the number of a text"), ([{"name": "a", "what": "b", "numbers": [1, 2, True]}], "not the number of a text"),
    ([{"name": "a", "numbers": [1, 2, 3]}], "needs `what`"), ([{"name": "a", "what": "b", "numbers": [1]}] * (MAX_GROUPS + 1), "more than 8 groups")])
def test_an_answer_that_does_not_put_every_text_in_one_group_is_refused_and_the_survey_stays(tmp_path, groups, message):
    inst = write_instance(tmp_path / "inst", [{"calls": [plain(1)], "final_text": "I stopped here."}] * 3)
    sorter(tmp_path / "stub", inst, groups)
    with pytest.raises(AgentError, match=f"the answer cannot be used: .*{message}"):
        survey_sessions(inst, reasons=True, model="sorter-1", out=tmp_path / "page")
    assert "5. How sessions end" in (tmp_path / "page" / "survey.txt").read_text() and (tmp_path / "page" / "answer.txt").is_file()


def test_a_few_texts_the_model_lost_are_counted_apart():
    groups, stray = read_groups(json.dumps({"groups": [{"name": "a", "what": "b", "numbers": list(range(1, 60))}, {"name": "c", "what": "d", "numbers": [59, *range(61, 101)]}]}), 100)
    assert stray == [59, 60] and [len(g["numbers"]) for g in groups] == [58, 40]
    with pytest.raises(BadAnswer, match="4 of 100"):
        read_groups(json.dumps({"groups": [{"name": "a", "what": "b", "numbers": list(range(1, 97))}]}), 100)


def test_the_sorting_needs_a_model_and_says_so_before_it_reads(tmp_path, capsys):
    inst = write_instance(tmp_path / "inst", [{"calls": [NOTHING]}])
    with pytest.raises(AgentError, match="set models.session_reviewer in .* or pass --model"):
        survey_sessions(inst, reasons=True, out=tmp_path / "page")
    assert not (tmp_path / "page").exists()
    assert main(["agent", "survey-sessions", "--instance", str(inst), "--model", "x"]) != 0 and "are for --reasons" in capsys.readouterr().err
