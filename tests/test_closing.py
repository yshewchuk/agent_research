"""How a finder's session ends (engine/tools/closing.py): the overview it is shown once before it
closes, the dead ends it hands over, and the short receipt of a registration.

Two made-up stores. `inst` holds three funds and a planted relationship (tests/agentkit.py), and the
code runs in the sandbox. What the overview says of a large store is tested on a made-up trial log."""
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from engine import tools
from engine.agents import agent_tool_names
from engine.agents.toolserver import ToolSession, tool_definitions
from engine.config import ConfigError
from engine.handoff import handoff
from engine.ledger import Ledger
from engine.outcomes import GROUP_KIND, OUTCOME_KINDS
from engine.runner import _BadOutput, _check_looked_at
from engine.runs import check_settings, end_run, open_run, start_run
from engine.sandbox import lockdown
from engine.storage import open_storage
from engine.tools import closing
from tests.agentkit import make_instance, set_budget
from tests.stores import set_config
from tests.synth import FIRST_DAY_NUMBER

SUPPORT = lockdown.support()
pytestmark = pytest.mark.skipif(
    not SUPPORT["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(SUPPORT["missing"]))

SPREAD = "def signal(data):\n    r = np.log(data.series('AAA') / data.series('BBB'))\n    return r - r.rolling(20).mean()\n"
PAIR = {"kind": "forward_relative_return", "symbol": "AAA", "symbol_b": "BBB", "horizon": 5}
CARD = {"title": "Spread", "predicts": "the pair", "reason": "made up"}
REPORT = {"summary": "nothing held up", "reasons": "one look", "tried": "one table"}
TRIED = {"tried": "Its own change over 5 bars", "funds": ["AAA"], "outcome_kind": "forward_return", "horizon": "5",
         "seen": "No order in either half."}
CHART = {"series": [{"symbol": "AAA"}]}
OFF = {"closing_step": False, "dead_ends": False}
BOTH, STEP, ENDS = {"closing_step": True, "dead_ends": True}, {"closing_step": True}, {"dead_ends": True}


@pytest.fixture(scope="module")
def shared(tmp_path_factory):
    return make_instance(tmp_path_factory.mktemp("closing") / "inst")


@pytest.fixture
def inst(shared, tmp_path):
    """The shared store, with a ledger and settings of the test's own."""
    set_config(shared, "research", **OFF, lookahead_bands=1, lookahead_bands_at_registration=1, finder_unseen_bars=60,
               min_independent_windows=0, bootstrap_samples=50)
    set_budget(shared, max_tool_calls=400, max_trials=300)
    shared.ledger_dir.rename(tmp_path / "ledger-before")
    shared.ledger_dir.mkdir()
    return shared


def start(inst, role="finder", **settings) -> str:
    set_config(inst, "research", **{**OFF, **settings})
    return start_run(inst, open_storage(inst), role, "disguised")["id"]


def record(inst, rid) -> dict:
    return Ledger(inst.ledger_dir).read_run(rid)


def test_trial(inst, rid) -> dict:
    doc = tools.test_signal(inst, rid, {"code": SPREAD, "outcome": PAIR})
    assert doc["status"] == "ok", doc
    return doc


test_trial.__test__ = False


def registered(inst, rid) -> dict:
    doc = tools.register_signal(inst, rid, {"trial_id": test_trial(inst, rid)["trial_id"], **CARD})
    assert doc["status"] == "ok", doc
    return doc


def ok(doc) -> dict:
    assert doc["status"] == "ok" and doc["trials"] == 0, doc
    return doc["result"]


def refused(doc, check) -> str:
    assert doc["status"] == "rejected" and doc["rejection"]["check"] == check and doc["trials"] == 0, doc
    return doc["rejection"]["message"]


# ---------- the settings ----------

@pytest.mark.parametrize("store", ["curated", "disguised", "intraday"])
def test_with_both_off_a_finder_has_the_tools_and_texts_it_had(store):
    record = {"store": store, "measured_with": {"settings": check_settings({}, "test")}}
    assert tool_definitions("finder", store, record) == tool_definitions("finder", store)
    assert agent_tool_names("finder", record) == agent_tool_names("finder")
    assert not any("close_session" in t.description or "dead_ends" in str(t.input_schema) for t in tool_definitions("finder", store))
    for role in ("developer", "evaluator"):
        on = {"store": store, "measured_with": {"settings": BOTH}}
        assert tool_definitions(role, store, on) == tool_definitions(role, store)


def test_with_both_off_the_replies_are_as_they_were(inst):
    rid = start(inst)
    done = registered(inst, rid)
    assert "closing" not in done["result"] and "dead_ends" not in tools.list_universe(inst, rid)["result"]["limits"]
    with pytest.raises(tools.ToolError, match="unknown tool 'close_session'"):
        tools.close_session(inst, rid)
    listed = ok(tools.search_ledger(inst, rid))
    assert "dead_ends" not in json.dumps(listed)
    assert "group must be one of: signals, nothing_found, strategies, declines" == refused(
        tools.search_ledger(inst, rid, {"group": "dead_ends"}), "input")
    assert "unknown input field(s): dead_ends" in refused(tools.report_nothing_found(inst, rid, {**REPORT, "dead_ends": []}), "input")
    assert set(ok(tools.report_nothing_found(inst, rid, REPORT))) == {"report_id", "assignment", "trials"}
    assert record(inst, rid)["assignment_closed"]["by"] == "report_nothing_found" and "closing" not in record(inst, rid)
    end_run(inst, rid)


def test_the_settings_are_true_or_false_and_frozen_with_the_run(inst):
    assert check_settings({}, "test")["closing_step"] is check_settings({}, "test")["dead_ends"] is False
    for name in closing.SWITCHES:
        with pytest.raises(ConfigError):
            check_settings({name: 1}, "test")
    rid = start(inst, **BOTH)
    set_config(inst, "research", **OFF)
    assert "close_session" in ToolSession(inst, rid).tool_names
    assert ok(tools.close_session(inst, rid, {"dead_ends": []}))["assignment"] == "open"
    end_run(inst, rid)
    assert closing.switches(None) == closing.switches({"measured_with": None}) == OFF


@pytest.mark.parametrize("settings", [BOTH, STEP, ENDS])
def test_the_texts_name_only_what_is_on(settings):
    definitions = {t.name: t for t in tool_definitions("finder", "curated", {"store": "curated", "measured_with": {"settings": settings}})}
    for name in ("close_session", "report_nothing_found"):
        tool = definitions[name]
        assert ("overview" in tool.description) == ("closing_step" in settings), name
        assert ("dead_ends" in tool.description) == ("dead_ends" in tool.input_schema["properties"]) == ("dead_ends" in settings), name
        assert len(tool.description) < 1400
    assert ("dead_ends" in definitions["search_ledger"].input_schema["properties"]["group"]["enum"]) == ("dead_ends" in settings)


# ---------- the overview ----------

def test_the_overview_comes_once_and_the_next_call_closes(inst):
    rid = start(inst, **STEP)
    assert ok(registered(inst, rid))["closing"] == closing.CLOSE_FIRST
    before = Ledger(inst.ledger_dir).run_totals(rid)["trials"]
    shown = ok(tools.close_session(inst, rid))
    assert shown["assignment"] == "open" and "call close_session to close it" in shown["note"]
    assert shown["overview"] == Ledger(inst.ledger_dir).trials(rid)[-1]["overview"]
    assert record(inst, rid)["assignment_closed"] is None and record(inst, rid)["closing"]["by"] == "close_session"
    assert tools.chart(inst, rid, CHART)["status"] == "ok"                                  # and the finder carries on
    done = ok(tools.close_session(inst, rid))
    assert done == {"assignment": "closed", "signals": ["sig-0001"]}
    assert record(inst, rid)["assignment_closed"]["by"] == "close_session"
    message = refused(tools.chart(inst, rid, CHART), "closed")
    assert "closed by close_session" in message and refused(tools.close_session(inst, rid), "closed") == message
    assert Ledger(inst.ledger_dir).run_totals(rid)["trials"] == before + 1                  # the chart alone
    assert end_run(inst, rid)["status"] == "closed"


def test_of_calls_sent_together_one_gets_the_overview(inst):
    rid = start(inst, **STEP)
    registered(inst, rid)
    with ThreadPoolExecutor(3) as pool:
        docs = list(pool.map(lambda _: tools.close_session(inst, rid), range(3)))
    assert sum("overview" in (d.get("result") or {}) for d in docs) == 1
    assert record(inst, rid)["assignment_closed"]["by"] == "close_session"
    end_run(inst, rid)


def test_a_session_without_a_signal_closes_with_its_report(inst):
    rid = start(inst, **STEP)
    assert "call report_nothing_found to close it" in ok(tools.close_session(inst, rid))["note"]
    assert closing.NOTHING_REGISTERED == refused(tools.close_session(inst, rid), "nothing_registered")
    done = ok(tools.report_nothing_found(inst, rid, REPORT))                                # one overview a session, whoever asks
    assert done["assignment"] == "closed" and done["report_id"] == "nf-0001"
    end_run(inst, rid)


def test_a_report_goes_through_the_same_overview_once(inst):
    rid = start(inst, **STEP)
    assert tools.chart(inst, rid, CHART)["status"] == "ok"
    shown = ok(tools.report_nothing_found(inst, rid, REPORT))
    assert shown["assignment"] == "open" and shown["overview"]["trials"] == "1 used, 299 left"
    assert Ledger(inst.ledger_dir).nothing_found() == []
    done = ok(tools.report_nothing_found(inst, rid, {**REPORT, "summary": "nothing after all"}))
    assert done == {"report_id": "nf-0001", "assignment": "closed", "trials": 1}
    end_run(inst, rid)
    assert [r["summary"] for r in Ledger(inst.ledger_dir).nothing_found()] == ["nothing after all"]


@pytest.mark.parametrize("limits,calls", [({"max_trials": 1}, 1), ({"max_tool_calls": 3}, 1), ({"max_trials": 20}, 19)])
def test_with_the_budget_used_up_or_nearly_so_the_first_call_closes(inst, limits, calls):
    set_budget(inst, **limits)
    rid = start(inst, **STEP)
    session = ToolSession(inst, rid)
    for _ in range(calls):
        assert session.call("chart", CHART).document["status"] == "ok"
    if limits == {"max_trials": 1}:
        note = session.call("explore", {"code": "def explore(data):\n    return {'a': 1}\n"}).document["rejection"]["message"]
        assert "close_session" in note and "report_nothing_found" in note
    if limits == {"max_tool_calls": 3}:
        session.call("list_universe", {})
    assert session.call("report_nothing_found", REPORT).document["result"]["assignment"] == "closed"
    end_run(inst, rid)


def test_a_session_that_never_closes_is_a_session_like_any_other(inst):
    rid = start(inst, **BOTH)
    registered(inst, rid)
    done = end_run(inst, rid)
    assert done["status"] == "closed" and done["assignment_closed"] is None
    ledger = Ledger(inst.ledger_dir)
    assert ledger.dead_ends() == ledger.nothing_found() == [] and not (inst.ledger_dir / "dead_ends").exists()

    # a report that was answered with the overview, and nothing after it: the report stands
    rid = start(inst, **STEP)
    ok(tools.report_nothing_found(inst, rid, {k: v for k, v in REPORT.items() if k != "tried"}))
    assert tools.chart(inst, rid, CHART)["status"] == "ok"
    done = end_run(inst, rid)
    assert done["assignment_closed"]["report_id"] == "nf-0001" and done["assignment_closed"]["by"] == "report_nothing_found"
    kept = ledger.nothing_found()[0]
    assert (kept["summary"], kept["trials"]) == ("nothing held up", 1) and "chart 1" in kept["tried"]
    end_run(inst, rid)
    assert len(ledger.nothing_found()) == 1

    # and one that registered something after all has no such report
    rid = start(inst, **STEP)
    ok(tools.report_nothing_found(inst, rid, REPORT))
    tools.register_signal(inst, rid, {"trial_id": test_trial(inst, rid)["trial_id"], **CARD})
    assert end_run(inst, rid)["assignment_closed"] is None and len(ledger.nothing_found()) == 1


def test_the_overview_says_what_the_session_really_looked_at(inst):
    rid = start(inst, **STEP)
    first = ok(tools.close_session(inst, rid))["overview"]
    assert first == {"tool_calls": "1 used, 399 left", "trials": "0 used, 300 left", "horizons_measured": "none",
                     "outcomes_never_measured": "all 6", "funds_read_but_never_an_outcome": "none", "funds_never_read": "all 3",
                     "how_counted": closing.OVERVIEW_NOTE}
    ctx = lambda: open_run(inst, rid)
    # code that fails, or is refused, looked at nothing
    assert tools.explore(inst, rid, {"code": "def explore(data):\n    data.series('CCC')\n    return 1 / 0\n"})["status"] == "error"
    assert closing.overview(ctx())["funds_never_read"] == "all 3"
    # a name written in the code is not a fund read; one put together is, and the outcome is the one study worked out
    code = ("def explore(data):\n    unused = 'BBB'\n    x = data.series('CC' + 'C')\n"
            "    return study.screen(data, {'x': x}, {'kind': 'forward_volatility', 'symbol': 'CCC', 'horizon': [2, 10]})\n")
    assert tools.explore(inst, rid, {"code": code})["status"] == "ok"
    now = closing.overview(ctx())
    assert now["horizons_measured"] == {"forward_volatility": "2, 10"} and now["funds_never_read"] == "AAA, BBB"
    # a chart reads and measures nothing; a pool counts for each of its funds
    assert tools.chart(inst, rid, CHART)["status"] == "ok"
    now = closing.overview(ctx())
    assert (now["funds_read_but_never_an_outcome"], now["funds_never_read"]) == ("AAA", "BBB")
    pool = ("def explore(data):\n    x = data.frame('close', ['AAA', 'BBB']).pct_change(3)\n"
            "    return study.screen(data, x, {'kind': 'forward_return', 'symbol': ['AAA', 'BBB'], 'horizon': 3}, pool='only')\n")
    doc = tools.explore(inst, rid, {"code": pool})
    assert doc["status"] == "ok", doc
    test_trial(inst, rid)
    now = closing.overview(ctx())
    assert now["horizons_measured"] == {"forward_return": "3", "forward_relative_return": "5", "forward_volatility": "2, 10"}
    assert now["outcomes_never_measured"] == "forward_downside_volatility, forward_group_return, forward_volume"
    assert now["funds_read_but_never_an_outcome"] == now["funds_never_read"] == "none"
    logged = Ledger(inst.ledger_dir).trials(rid)
    assert "looked_at" not in logged[1] and logged[-1]["looked_at"] == {"funds": ["AAA", "BBB"], "outcomes": {}}
    assert "looked_at" not in json.dumps(doc)                                                # the log's own, never in a reply
    end_run(inst, rid)


def made_up(symbols, series, calls=(), interval="1d", **record) -> SimpleNamespace:
    """A run's context with a trial log of its own making."""
    ledger = SimpleNamespace(trials=lambda _rid: list(calls), run_totals=lambda _rid: {"calls": len(calls), "trials": len(calls)})
    return SimpleNamespace(run_id="r", ledger=ledger, interval=interval, series_names=list(series), record=record,
                           market=SimpleNamespace(symbols=list(symbols)), inst=None)


def test_the_overview_stays_short_and_in_alphabetical_order(monkeypatch):
    monkeypatch.setattr("engine.agents.settings.load_budget", lambda _inst: SimpleNamespace(max_tool_calls=400, max_trials=300))
    funds, series = [f"FUND{i:03d}" for i in range(80, 0, -1)], [f"A_SERIES_OF_DATA_{i}" for i in range(60)]
    looked = {"funds": funds[:40], "outcomes": {k: {"funds": funds[:2], "over": list(range(1, 21))} for k in OUTCOME_KINDS}}
    calls = [{"tool": "explore", "status": "ok", "looked_at": looked, "series": series[:1]},
             {"tool": "test_signal", "status": "ok", "outcome": {"kind": GROUP_KIND, "symbols": funds[2:7], "horizon": 5}},
             {"tool": "test_signal", "status": "rejected", "outcome": {"kind": GROUP_KIND, "symbols": funds[7:12], "horizon": 9}}]
    shown = closing.overview(made_up(funds, series, calls, stock_groups=True))
    assert len(json.dumps(shown)) < 2000
    assert shown["funds_never_read"].startswith("FUND001, FUND002, ") and shown["funds_never_read"].endswith(" and 7 more")
    assert shown["funds_read_but_never_an_outcome"].startswith("FUND041, FUND042, ")
    assert shown["series_never_read"].startswith("A_SERIES_OF_DATA_1, A_SERIES_OF_DATA_10, ")
    assert shown["horizons_measured"][GROUP_KIND] == "5" and shown["outcomes_never_measured"] == "none"
    assert shown["stock_group"] == "never used"
    calls.append({"tool": "stock_group", "status": "ok"})
    assert "stock_group" not in closing.overview(made_up(funds, series, calls, stock_groups=True))

    # five-minute bars: windows beside horizons, and no groups
    calls = [{"tool": "test_signal", "status": "ok", "outcome": {"kind": "forward_return", "symbol": "FUND001", "window": "to_close"}},
             {"tool": "explore", "status": "ok", "looked_at": {"funds": [], "outcomes": {
                 "forward_return": {"funds": ["FUND002"], "over": [6, 12, "overnight"]}}}}]
    shown = closing.overview(made_up(funds, [], calls, interval="5m"))
    assert shown["horizons_measured"] == {"forward_return": "6, 12, overnight, to_close"}
    assert GROUP_KIND not in json.dumps(shown) and "series_never_read" not in shown


@pytest.mark.parametrize("given", [
    None, {"funds": []}, {"funds": [3], "outcomes": {}}, {"funds": ["x" * 41], "outcomes": {}}, {"funds": [], "outcomes": []},
    {"funds": [], "outcomes": {"buy": {"funds": [], "over": []}}}, {"funds": [], "outcomes": {"forward_return": {"funds": []}}},
    {"funds": [], "outcomes": {"forward_return": {"funds": [], "over": ["any text"]}}},
    {"funds": [], "outcomes": {"forward_return": {"funds": [], "over": [True]}}}])
def test_a_malformed_record_of_what_code_looked_at_is_refused(given):
    with pytest.raises(_BadOutput):
        _check_looked_at(given)


# ---------- dead ends ----------

def test_dead_ends_are_handed_over_and_found_by_a_later_run(inst):
    rid = start(inst, **ENDS)
    registered(inst, rid)
    more = {"tried": "Every fund against its own mean", "funds": ["all"], "outcome_kind": "other", "horizon": 10, "seen": "Nothing."}
    # without the closing step the first call closes
    done = ok(tools.close_session(inst, rid, {"dead_ends": [TRIED, more, TRIED]}))
    assert done == {"assignment": "closed", "signals": ["sig-0001"], "dead_ends_recorded": ["de-0001", "de-0002"]}
    end_run(inst, rid)
    stored = Ledger(inst.ledger_dir).dead_ends()
    assert {k: stored[0][k] for k in TRIED} == TRIED and stored[0]["run"] == rid and stored[1]["horizon"] == "10"

    later = start(inst, **ENDS)
    listed = ok(tools.search_ledger(inst, later))
    assert listed["counts"]["dead_ends"] == 2 and listed["dead_ends"].endswith("send group dead_ends to read them")
    assert set(listed["counts"]) == {"signals", "nothing_found", "strategies", "declines", "dead_ends"} and listed["left"] == 0

    def found(**filters):
        result = ok(tools.search_ledger(inst, later, {"group": "dead_ends", **filters}))
        assert result["dead_ends"]["columns"] == ["id", "about", "tried", "seen"] and result["dead_ends"]["note"] == closing.DEAD_ENDS_NOTE
        assert not result["signals"]["rows"]
        return result["dead_ends"]["rows"]

    first, second = ["de-0001", "forward_return AAA 5", TRIED["tried"], TRIED["seen"]], ["de-0002", "other all 10", more["tried"], "Nothing."]
    assert found() == [second, first]                                                        # the newest first
    assert found(fund="AAA") == [second, first] and found(fund="CCC") == [second]
    assert found(outcome_kind="forward_return") == [first] and found(outcome_kind="forward_volume") == []
    assert found(query="either HALF") == [first] and found(query="other all") == [second] and found(after="de-0002") == [first]
    item = ok(tools.search_ledger(inst, later, {"id": "de-0001"}))["item"]
    assert item["seen"] == TRIED["seen"] and item["note"] == closing.DEAD_ENDS_NOTE
    end_run(inst, later)

    # a finder of a run without them, and a developer, are told nothing of them
    for role, settings in (("finder", OFF), ("developer", ENDS)):
        other = start(inst, role, **settings)
        assert "dead_end" not in json.dumps(tools.search_ledger(inst, other))
        refused(tools.search_ledger(inst, other, {"id": "de-0001"}), "id")
        end_run(inst, other)


def test_what_was_seen_past_a_runs_cap_is_hidden(inst):
    ledger, cap = Ledger(inst.ledger_dir), FIRST_DAY_NUMBER + 399 - 60
    entry = {**TRIED, "run": "r", "role": "finder", "store": "disguised", "store_kind": "disguised"}
    ledger.write_dead_ends("r", [{**entry, "seen_through": cap}, {**entry, "seen_through": cap + 1},
                                 {**entry, "store": "noise", "seen_through": cap}], 9)
    rid = start(inst, **ENDS)
    result = ok(tools.search_ledger(inst, rid, {"group": "dead_ends"}))
    assert [row[0] for row in result["dead_ends"]["rows"]] == ["de-0002", "de-0001"] and "later date" in result["hidden"]
    assert result["dead_ends"]["rows"][0] == ["de-0002", "forward_return AAA 5", TRIED["tried"], "hidden"]
    item = ok(tools.search_ledger(inst, rid, {"id": "de-0002"}))["item"]
    assert "seen" not in item and "hidden" in item
    # and a search in its words finds only the one it is shown
    assert ok(tools.search_ledger(inst, rid, {"group": "dead_ends", "query": "either half"}))["counts"]["dead_ends"] == 1
    end_run(inst, rid)


def test_dead_ends_are_checked_and_limited(inst):
    rid = start(inst, **BOTH)
    bad = [{**TRIED, "funds": ["SPY"]}, {**TRIED, "outcome_kind": "up"}, {**TRIED, "seen": "x" * 301}, "text", {**TRIED, "why": "w"}]
    message = refused(tools.close_session(inst, rid, {"dead_ends": bad}), "input")
    for said in ("entry 1: funds must be", "entry 2: outcome_kind must be", "entry 3: seen is longer than 300", "entry 4: it must be an object",
                 "entry 5: unknown input field(s): why"):
        assert said in message
    assert "send [] when there is nothing" in refused(tools.close_session(inst, rid), "input")
    many = [{**TRIED, "horizon": str(i)} for i in range(1, 25)]
    refused(tools.close_session(inst, rid, {"dead_ends": many[:11]}), "input")
    assert Ledger(inst.ledger_dir).run_totals(rid)["calls"] == 0                             # refused for their form: nothing used up
    # what the first call hands over is recorded at once, and is not recorded twice
    shown = ok(tools.close_session(inst, rid, {"dead_ends": many[:10]}))
    assert shown["assignment"] == "open" and len(shown["dead_ends_recorded"]) == 10
    done = ok(tools.report_nothing_found(inst, rid, {**REPORT, "dead_ends": many[5:15]}))
    assert done["assignment"] == "closed" and done["dead_ends_recorded"] == [f"de-{i:04d}" for i in range(11, 16)]
    end_run(inst, rid)
    assert [d["horizon"] for d in Ledger(inst.ledger_dir).dead_ends()] == [str(i) for i in range(1, 16)]

    # past the number a session keeps, closing goes on without the rest
    rid = start(inst, **BOTH)
    ok(tools.close_session(inst, rid, {"dead_ends": many[:10]}))
    ledger = Ledger(inst.ledger_dir)
    ledger.write_dead_ends(rid, [{k: v for k, v in d.items() if k not in ("dead_end_id", "time")} | {"horizon": f"h{i}"}
                                 for i, d in enumerate(d for d in ledger.dead_ends() if d["run"] == rid)][:8], 20)
    done = ok(tools.report_nothing_found(inst, rid, {**REPORT, "dead_ends": many[10:14]}))
    assert len(done["dead_ends_recorded"]) == 2 and done["dead_ends_not_recorded"].startswith("2: ")
    end_run(inst, rid)
    # a report may leave them out: it is the more important of the two
    rid = start(inst, **ENDS)
    assert ok(tools.report_nothing_found(inst, rid, REPORT))["dead_ends_recorded"] == []
    end_run(inst, rid)


def test_a_masked_store_stays_masked(inst):
    """Agents' words and the overview leave through the tool server like every other reply."""
    rid = start(inst, **BOTH)
    session = ToolSession(inst, rid)
    entry = {**TRIED, "tried": f"A file at {inst.path}/config", "seen": "Nothing in inst."}
    text = json.dumps(session.call("close_session", {"dead_ends": [entry]}).document)
    assert "CCC" not in text and "all 3" in text                                             # nothing read yet
    session.call("chart", CHART)
    session.call("report_nothing_found", {**REPORT, "dead_ends": []})
    end_run(inst, rid)
    later = ToolSession(inst, start(inst, **ENDS))
    sent = later.call("search_ledger", {"group": "dead_ends"}).document
    assert sent["result"]["dead_ends"]["rows"][0][2:] == ["A file at [hidden]", "Nothing in [hidden]."]
    for real in ("SPY", "QQQ", "BIL", str(inst.path)):
        assert real not in text and real not in json.dumps(sent)
    end_run(inst, later.run_id)


# ---------- the receipt ----------

def test_the_receipt_of_a_registration_loses_nothing(inst):
    rid = start(inst)
    test = test_trial(inst, rid)
    reply = tools.register_signal(inst, rid, {"trial_id": test["trial_id"], **CARD})
    told = ok(reply)
    assert len(json.dumps(told)) < 1000
    # what is new since the test
    assert (told["signal_id"], told["status"], told["duplicate_of"], told["most_similar"]) == ("sig-0001", "registered", None, None)
    assert told["not_compared_with"] == [] and told["trials_behind"] == {"trial_ids": 1, "trials": 1} and told["unseen"]["bars"] == 60
    # what it leaves out is in the reply to that test, and on the card
    card = ok(tools.search_ledger(inst, rid, {"id": "sig-0001"}))["item"]
    assert test["trial_id"] in told["card"] and "sig-0001" in told["card"]
    assert card["measurements"] == test["result"]["measurements"] and card["outcome"] == test["result"]["outcome"]
    # and a copy says which signal it is a copy of
    second = ok(registered(inst, rid))
    assert second["status"] == "duplicate" and second["duplicate_of"] == second["most_similar"]["signal_id"] == "sig-0001"
    end_run(inst, rid)


# ---------- those who read how a session ended ----------

def test_the_owners_page_shows_what_was_dropped(inst, capsys):
    rid = start(inst, **BOTH)
    registered(inst, rid)
    tools.close_session(inst, rid, {"dead_ends": [TRIED]})
    tools.close_session(inst, rid, {"dead_ends": []})
    end_run(inst, rid)
    capsys.readouterr()
    assert handoff(inst, rid, None) == 0
    page = capsys.readouterr().out
    assert "Assignment closed by**  close_session" in page and "- `de-0001` (forward_return AAA 5): Its own change over 5 bars" in page
