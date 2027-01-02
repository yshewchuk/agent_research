"""rank_stocks from the assignment to the card, on made-up stocks: who is offered it, what comes back, and who never meets its signals."""
import json

import numpy as np
import pytest
import yaml

from engine import evaluation, lookahead, tools
from engine import stock_ranking
from engine.agents import agent_tool_names
from engine.agents.launcher import _ledger_view, signals_registered
from engine.agents.settings import Budget
from engine.agents.toolserver import ToolSession, tool_definitions
from engine.assignments import draw_for, drawn_from, for_instance, load_sets, write_sessions
from engine.config import ConfigError, Instance
from engine.curated import load_index
from engine.handoff import handoff
from engine.instance import init_instance
from engine.ledger import Ledger, LedgerError
from engine.runs import check_settings, end_run, open_run, start_run
from engine.stock_groups import GroupError
from engine.stock_ranking import RULES, available
from engine.storage import open_storage
from engine.tools.signals import values_of
from engine.util import pretty_json
from tests.stock_panels import made_up
from tests.stores import set_config, write_store
from tests.synth import bars_frame, dividends_frame, random_walk, splits_frame, trading_days
from tests.test_stock_groups import needs_sandbox

DAYS = trading_days(620)
CAP, HELD = 600, 160
DRAWN = {"set": "finders_daily", "list": "round.csv", "seed": 1, "factors": {"funds": "single_stocks", "predict": "return"}}
CODE = """def select(s): return s.close > 0
def score(s): return mean(log(s.volume), 3) - mean(log(s.volume), 40)"""
WHEN = "def when(data):\n    c = data.series('SPY', 'close')\n    return c > c.rolling(20).mean()\n"
TEXTS = {"title": "Busy stocks go on rising", "predicts": "The order of returns", "reason": "Made up"}
RUNS = {"fresh_eyes": {"sees_record": False, "share": 0.5}}


def instance(path, **rules):
    inst = Instance(init_instance(path, "research"))
    bars = bars_frame({"SPY": random_walk(len(DAYS), 42), "BIL": random_walk(len(DAYS), 43)})
    storage = write_store(inst, "curated", bars, splits_frame(), dividends_frame(), DAYS[CAP - 1], finder_unseen_bars=HELD)
    storage.put("raw/manifests/market_days.json", pretty_json({"days": {str(d): {"status": "ok"} for d in DAYS}}))
    set_config(inst, "research", bootstrap_samples=100, lookahead_bands=1, lookahead_bands_at_registration=2, min_independent_windows=10,
               stock_ranking={"least_stocks": 40, **rules})
    set_config(inst, "runner", parallel_simulations=1)
    set_config(inst, "universe", tradeable=["SPY"], non_traded=["BIL"], benchmark_fund="SPY")
    made_up(storage, np.array(DAYS, "datetime64[D]"), 60, 8, edge=0.002)
    return inst


def start(inst, role="finder", drawn=DRAWN, **more):
    return start_run(inst, open_storage(inst), role, "curated", drawn=drawn, **more)


def test_only_a_session_whose_assignment_is_about_stocks_is_offered_it_and_another_reads_what_it_always_did(tmp_path):
    inst = instance(tmp_path / "inst")
    with_it, other, developer = start(inst), start(inst, drawn={**DRAWN, "factors": {"funds": "us"}}), start(inst, "developer")
    assert with_it["stock_ranking"] == {**RULES, "least_stocks": 40}
    assert "rank_stocks" in ToolSession(inst, with_it["id"]).tool_names and "mcp__research__rank_stocks" in agent_tool_names("finder", with_it)
    given = {t.name: t for t in tool_definitions("finder", "curated", with_it)}
    assert "outcome" in given["register_signal"].input_schema["properties"] and "rank_stocks" in given["register_signal"].description
    about = tools.list_universe(inst, with_it["id"])["result"]
    assert "dividend" in about["rank_stocks"]["columns"] and "at least $5 and a traded value of at least $2,000,000" in about["rank_stocks"]["takes_part"]
    for record in (other, developer):
        assert "stock_ranking" not in record and "rank_stocks" not in ToolSession(inst, record["id"]).tool_names
        said = [(t.name, t.description, t.input_schema) for t in tool_definitions(record["role"], "curated", record)]
        before = {k: v for k, v in record.items() if k != "round"}
        assert said == [(t.name, t.description, t.input_schema) for t in tool_definitions(record["role"], "curated", before)]
        assert "rank_stocks" not in json.dumps([said, tools.list_universe(inst, record["id"])])
        with pytest.raises(tools.ToolError):
            tools.call_tool(inst, record["id"], "rank_stocks", {})
    assert "rank_stocks" not in tools.tools_for("finder", {"store": "intraday", "stock_ranking": RULES})


def test_single_stocks_are_drawn_where_the_setting_is_on_and_there_is_a_stock_table_with_dividends(tmp_path, monkeypatch):
    def offered():
        return "single_stocks" in for_instance(inst, load_sets(inst)["finders_daily"])[0].factors["funds"]

    inst = instance(tmp_path / "inst")
    assert offered()
    storage = open_storage(inst)
    assert available(storage, load_index(storage), "2022-01-01") and not available(storage, load_index(storage), "2020-01-01")
    f = inst.config_dir / "assignment_sets.yaml"
    sets = yaml.safe_load(f.read_text())
    sets["sets"]["finders_daily"]["factors"]["funds"]["blocks"]["single_stocks"]["share"] = 0.5
    f.write_text(yaml.safe_dump(sets, sort_keys=False))
    whole = draw_for(inst, "finder", 8, 1)
    files = list(write_sessions(inst, whole.name, whole.order, 1).parent.glob("*_1_*.md"))
    given = [("stock_ranking" in start(inst, drawn=drawn_from(f, f.read_text())), "`rank_stocks`" in f.read_text()) for f in files]
    assert sorted(given) == [(False, False)] * 4 + [(True, True)] * 4
    set_config(inst, "research", stock_ranking=False)
    assert not offered() and "stock_ranking" not in start(inst)
    set_config(inst, "research", stock_ranking=True)
    assert offered() and start(inst)["stock_ranking"] == RULES
    monkeypatch.setattr(stock_ranking, "available", lambda *args: False)
    assert not offered() and "stock_ranking" not in start(inst)


def test_settings():
    for off in ({}, {"stock_ranking": False}, {"stock_ranking": None}):
        assert "stock_ranking" not in check_settings(off, "test")
    assert check_settings({"stock_ranking": True}, "test")["stock_ranking"] == RULES
    assert check_settings({"stock_ranking": {"least_close": 3}}, "test")["stock_ranking"] == {**RULES, "least_close": 3.0}
    with pytest.raises(ConfigError, match="least_stocks"):
        check_settings({"stock_ranking": {"least_stocks": 3}}, "test")


@needs_sandbox
def test_from_a_test_to_a_card_that_only_sessions_with_the_tool_meet(tmp_path, monkeypatch):
    monkeypatch.setattr(lookahead, "MAX_PARALLEL", 2)
    inst = instance(tmp_path / "inst")
    ledger, run = Ledger(inst.ledger_dir), start(inst)["id"]

    def call(name, args, run=run):
        return tools.call_tool(inst, run, name, args)

    # nothing runs, and nothing counts, for what is not in the language
    for bad in ({"code": CODE.replace("s.volume", "s.stock_id")}, {"code": CODE.replace("score", "value")}, {"outcomes": ["return_7"]},
                {"when": "def signal(data):\n    return data.series('SPY', 'close')"}, {"when": WHEN + "\nimport os\n"}):
        doc = call("rank_stocks", {"code": CODE, "outcomes": ["return_5"], **bad})
        assert doc["status"] == "rejected" and doc["trials"] == 0, doc

    doc = call("rank_stocks", {"code": CODE, "when": WHEN, "outcomes": ["return_5", "volume_10"]})
    assert doc["status"] == "ok" and doc["trials"] == 2, json.dumps(doc)
    told = doc["result"]["outcomes"]["return_5"]
    assert told["rank_correlation"] > 0.1 and set(told["best"]) == {"5", "10", "20", "30"} and told["other_days"]["usable_bars"] > 50
    assert doc["result"]["registration"]["enough"]["return_5"] is True
    assert len(json.dumps(doc)) < 9000                                                    # figures, and no row of a stock
    later = call("rank_stocks", {"code": CODE, "when": "def when(data):\n    return data.series('SPY', 'close').rank() > 100\n", "outcomes": ["return_5", "return_3"]})
    assert later["rejection"]["check"] == "look_ahead" and later["trials"] == 2
    strange = call("rank_stocks", {"code": CODE, "when": "def when(data):\n    return data.series('SPY', 'close')\n", "outcomes": ["return_5"]})
    assert strange["rejection"]["check"] == "when"
    broken = call("rank_stocks", {"code": CODE.replace("s.close > 0", "s.sample_part > 0"), "outcomes": ["return_5"]})
    assert broken["status"] == "error" and "most_traded" not in str(broken) and broken["trials"] == 1

    given = {"trial_id": doc["trial_id"], **TEXTS}
    assert "outcome must name one" in call("register_signal", given)["rejection"]["message"]
    made = call("register_signal", {**given, "outcome": "return_5"})
    assert made["status"] == "ok" and made["trials"] == 0, made
    assert made["result"]["signal_id"] == "stk-0001" and made["result"]["status"] == "registered" and set(made["result"]["unseen"]) == {"bars", "note"}
    assert "already registered as stk-0001" in call("register_signal", {**given, "outcome": "return_5"})["rejection"]["message"]
    card = ledger.read_stock_signal("stk-0001")
    assert ledger.read_code(card["code_sha256"]) == CODE and card["when"].strip() == WHEN.strip()
    assert card["rules"] == {**RULES, "least_stocks": 40} and card["outcome"] == {"kind": "stock_return", "horizon": 5}
    assert card["measurements"] == ledger.find_trial(doc["trial_id"])["figures"]["return_5"]
    unseen = card["unseen"]
    assert (unseen["first_day"], unseen["last_day"], unseen["bars"]) == (str(DAYS[CAP - HELD]), str(DAYS[CAP - 1]), HELD)
    assert unseen["measurements"]["rank_correlation"] > 0.1 and card["confirmation"]["status"] == "confirmed"
    assert unseen["measurements"]["usable_bars"] + unseen["measurements"]["other_days"]["usable_bars"] == HELD - 6
    assert call("correct_signal", {"signal_id": "stk-0001", "correction": "One thing more"})["status"] == "ok"

    # the same score on every day, in a later session: a copy for the same outcome, and not for another
    second = start(inst)["id"]
    again = call("rank_stocks", {"code": CODE.replace("mean(log(s.volume), 3)", "1 + mean(log(s.volume), 3)"), "outcomes": ["return_5", "return_20"]}, second)
    assert again["status"] == "ok", again
    copy, new = (call("register_signal", {"trial_id": again["trial_id"], **TEXTS, "outcome": o}, second)["result"] for o in ("return_5", "return_20"))
    assert copy["status"] == "duplicate" and copy["duplicate_of"] == "stk-0001" and new["status"] == "registered"
    assert new["most_similar"]["signal_id"] == "stk-0001" and new["most_similar"]["share_of_other"] == 1
    item = call("search_ledger", {"id": "stk-0001"}, second)["result"]["item"]
    assert item["corrections"] == ["One thing more"] and "measurements" not in item["unseen"] and "confirmation" not in item
    assert "stk-0003" in json.dumps(call("search_ledger", {}, second))

    # one with fresh eyes is told of its own work alone, and its card of all
    fresh = start(inst, fresh_eyes=RUNS["fresh_eyes"])["id"]
    test = call("rank_stocks", {"code": CODE, "outcomes": ["return_5"]}, fresh)
    told = call("register_signal", {"trial_id": test["trial_id"], **TEXTS}, fresh)
    assert told["status"] == "ok", told
    assert told["result"]["status"] == "registered" and told["result"]["most_similar"] is None
    card = ledger.read_stock_signal(told["result"]["signal_id"])
    assert card["status"] == "duplicate" and card["told"]["status"] == "registered"
    assert "stk-0001" not in json.dumps(call("search_ledger", {}, fresh))

    # everyone else passes over them
    assert ledger.signals() == [] and len(ledger.stock_signals()) == 4
    with pytest.raises(LedgerError):
        ledger.read_signal("stk-0001")
    for role, drawn in (("finder", None), ("developer", None)):
        other = start(inst, role, drawn)["id"]
        assert "stk-" not in json.dumps(call("search_ledger", {}, other))
        assert call("search_ledger", {"id": "stk-0001"}, other)["status"] == "rejected"
    for name in (run, second, fresh):
        end_run(inst, name)

    # what the owner reads of the session has them
    view = _ledger_view(inst, run, Budget(10, 10))
    assert view["signals_registered"] == [] and [s["signal_id"] for s in view["stock_signals_registered"]] == ["stk-0001"]
    assert signals_registered(view) == 1
    handoff(inst, run, None)
    page = "".join(f.read_text() for f in inst.reports_dir.rglob("*") if f.is_file())
    assert "stock_signals/stk-0001/card.json" in page and "def when(data)" in page and "def score(s)" in page


@needs_sandbox
def test_what_the_best_stocks_returned_is_read_by_reference_from_the_first_look_to_a_strategy(tmp_path, monkeypatch):
    monkeypatch.setattr(lookahead, "MAX_PARALLEL", 2)
    inst = instance(tmp_path / "inst")
    ledger, run = Ledger(inst.ledger_dir), start(inst)["id"]
    ranked = tools.call_tool(inst, run, "rank_stocks", {"code": CODE, "when": WHEN, "outcomes": ["return_5", "volume_5", "return_3"]})
    refs = ranked["result"]["daily_returns"]
    assert list(refs) == ["held 3 sessions", "held 5 sessions"] and [len(of) for of in refs.values()] == [5, 5]
    best, everyone = refs["held 5 sessions"][0], refs["held 5 sessions"][-1]
    score = best.removesuffix(".5.best_5")
    assert everyone == f"{score}.5.all" and ledger.find_trial(ranked["trial_id"])["ref"] == score
    about = tools.list_universe(inst, run)["result"]
    assert about["rank_stocks"]["saved_refs"] == {score: [3, 5]} and "stock_group" not in about

    def told(name, **args):
        doc = tools.call_tool(inst, run, name, args)
        assert doc["status"] == "ok", doc
        return doc["result"]

    look = f"""def explore(data):
    best, everyone = data.ref("{best}"), data.ref("{everyone}")
    return {{"days": int(best.count()), "first": float(best.dropna().iloc[0]), "more": float((best - everyone).mean())}}
"""
    table = told("explore", code=look)["table"]
    shown = {row: cells[0] for row, cells in zip(table["index"], table["rows"])}
    assert shown["days"] > 300 and shown["more"] > 0.0005                       # `when` leaves no day out
    assert told("chart", series=[{"ref": best}, {"ref": everyone}])["series"][0]["points"] == shown["days"]
    files = list((inst.cache_dir / "stock_group_series").iterdir())
    assert len(files) == 10
    for f in files:
        f.unlink()                                                              # and worked out again it is the same
    again = told("explore", code=look)["table"]["rows"]
    assert np.allclose([row[0] for row in again], [row[0] for row in table["rows"]], rtol=1e-6)

    # on which days the next order counts
    strong = f"def when(data):\n    return data.ref('{best}').rolling(20).sum() > data.ref('{everyone}').rolling(20).sum()\n"
    later = told("rank_stocks", code=CODE, when=strong, outcomes=["return_5"])
    assert sorted(later["series_read"]) == sorted([best, everyone]) and later["outcomes"]["return_5"]["days_chosen"] > 50
    trial = ledger.trials(run)[-1]

    def fails(*args):
        raise GroupError()

    with monkeypatch.context() as longer:                                       # on these years it is kept, on later ones it is not
        longer.setattr(stock_ranking, "daily_return", fails)
        refused = tools.call_tool(inst, run, "register_signal", {"trial_id": trial["id"], **TEXTS})
    assert refused["rejection"]["check"] == "later_years" and ledger.stock_signals() == []
    made = told("register_signal", trial_id=trial["id"], **TEXTS)
    card = ledger.read_stock_signal(made["signal_id"])
    assert card["stock_groups"][best] == {"code": CODE, "rules": {**RULES, "least_stocks": 40}, "sessions_held": 5, "stocks": "best_5"}
    assert card["unseen"]["measurements"]["days_chosen"] > 20
    for wrong in (f"{score}.10.best_5", "SG." + "0" * 20, f"{score}.5.best_7"):
        doc = tools.call_tool(inst, run, "explore", {"code": f"def explore(data): return {{'n': int(data.ref('{wrong}').count())}}"})
        assert doc["status"] == "rejected" and "no rank_stocks call of this run returned" in doc["rejection"]["message"], doc

    # a signal on a fund that reads it is an ordinary one, and is worked out again wherever it is used
    code = f'def signal(data): return data.ref("{best}").rolling(5).sum()'
    test = tools.call_tool(inst, run, "test_signal", {"code": code, "outcome": {"kind": "forward_return", "symbol": "SPY", "horizon": 3}})
    assert test["status"] == "ok" and test["result"]["series_read"] == [best], test
    sid = told("register_signal", trial_id=test["trial_id"], **TEXTS)["signal_id"]
    assert sid.startswith("sig-") and "unavailable" not in ledger.read_signal(sid)["unseen"]
    end_run(inst, run)

    dev = open_run(inst, start(inst, "developer")["id"])
    before = values_of(dev, [sid])[sid]
    assert len(before) == CAP and np.isfinite(before[60:]).all()
    storage = open_storage(inst)
    loaded = evaluation._load(inst, storage, "curated", DAYS[-1])
    prepared, last = evaluation.signal_data(ledger, {sid: code}, loaded, storage, dev.runner, "later")
    assert last == prepared.market().keys[-1]
    after = evaluation._signal_values(dev.runner, {sid: code}, prepared, "later")[sid]
    assert np.allclose(before, after[:CAP], rtol=0, atol=1e-12, equal_nan=True) and np.isfinite(after[CAP:]).all()


@needs_sandbox
def test_values_that_change_on_the_longer_history_are_refused(tmp_path, monkeypatch):
    from engine.tools import rank_stocks as tool

    inst = instance(tmp_path / "inst")
    run = start(inst)["id"]
    test = tools.call_tool(inst, run, "rank_stocks", {"code": CODE, "outcomes": ["return_3"]})
    plain = tool._scores

    def leaky(ctx, runner, code, keys, edges):
        scores, screen = plain(ctx, runner, code, keys, edges)
        if len(ctx.market) not in (len(keys),):
            scores.values[len(scores.values) - HELD - 1, 0] += 1e-3
        return scores, screen

    def failing(ctx, runner, code, keys, edges):
        if len(ctx.market) != len(keys):
            raise GroupError()
        return plain(ctx, runner, code, keys, edges)

    def too_long(ctx, runner, code, keys, edges):
        if len(ctx.market) != len(keys):
            raise GroupError("OutputLimit: on so many years", too_long=True)
        return plain(ctx, runner, code, keys, edges)

    # the sandbox does not say whether a job failed or its values changed, so neither may leave a card
    for broken, check in ((leaky, "read_later_data"), (failing, "later_years")):
        monkeypatch.setattr(tool, "_scores", broken)
        doc = tools.call_tool(inst, run, "register_signal", {"trial_id": test["trial_id"], **TEXTS})
        assert doc["rejection"]["check"] == check and doc["trials"] == 1, doc
        assert Ledger(inst.ledger_dir).stock_signals() == []
    assert "send the same registration again" in doc["rejection"]["message"]
    # scores that do not fit there are the machine's limit: no card either, and the reply and the log say why
    monkeypatch.setattr(tool, "_scores", too_long)
    doc = tools.call_tool(inst, run, "register_signal", {"trial_id": test["trial_id"], **TEXTS})
    assert doc["rejection"] == {"check": "later_years", "message": tool.TOO_LONG_MESSAGE} and "nothing against the signal" in tool.TOO_LONG_MESSAGE.replace("\n", " ")
    ledger = Ledger(inst.ledger_dir)
    assert ledger.stock_signals() == [] and ledger.trials(run)[-1]["stopped"] == "OutputLimit: on so many years"

    def never_fit(*_):
        raise GroupError("OutputLimit: on so many years", too_long=True)

    monkeypatch.setattr(tool, "_scores", never_fit)
    doc = tools.call_tool(inst, run, "rank_stocks", {"code": CODE, "outcomes": ["return_3"]})
    assert doc["status"] == "error" and "The formulas may be right: the history is too long" in doc["error"]["message"]
    assert ledger.trials(run)[-1]["stopped"] == "OutputLimit: on so many years"
    monkeypatch.setattr(tool, "_scores", plain)
    assert tools.call_tool(inst, run, "register_signal", {"trial_id": test["trial_id"], **TEXTS})["result"]["signal_id"] == "stk-0001"
