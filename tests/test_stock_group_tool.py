"""A made-up daily relationship, from stock_group to a later strategy decision."""
import json

import numpy as np
import pytest

from engine import evaluation, lookahead, tools
from engine.agents import agent_tool_names
from engine.agents.toolserver import ToolSession, tool_definitions
from engine.config import ConfigError, Instance
from engine.instance import init_instance
from engine.ledger import Ledger
from engine.runs import check_settings, end_run, open_run, start_run
from engine.storage import open_storage
from engine.tools.signals import values_of
from engine.util import pretty_json
from tests.stores import set_config, write_store
from tests.synth import bars_frame, dividends_frame, random_walk, splits_frame, trading_days
from tests.test_stock_groups import definition, needs_sandbox, observations, write_year

DAYS = trading_days(245)
CAP, HELD = 220, 80
OUTCOME = {"kind": "forward_return", "symbol": "SPY", "horizon": 1}
CODE = definition("s.close_return", "s.volume > 25")["code"]
RANKED = definition("s.close_return", "(rank(s.volume) > 0.5) & ~(lag(rank(s.volume), 1) < 0.5)")["code"]      # the same stocks


def instance(path, enabled=True, table=True):
    inst = Instance(init_instance(path, "research"))
    close = random_walk(len(DAYS), 42)
    bars = bars_frame({"SPY": close, "BIL": random_walk(len(DAYS), 43)})
    storage = write_store(inst, "curated", bars, splits_frame(), dividends_frame(), DAYS[CAP-1],
                          finder_unseen_bars=HELD)
    storage.put("raw/manifests/market_days.json", pretty_json({"days": {str(d): {"status": "ok"} for d in DAYS}}))
    set_config(inst, "research", bootstrap_samples=60, lookahead_bands=1, lookahead_bands_at_registration=1,
               walk_forward_train_bars=100, walk_forward_gap=2, walk_forward_test_bars=100,
               **({"stock_groups": True} if enabled else {}))
    set_config(inst, "runner", parallel_simulations=1)
    set_config(inst, "universe", tradeable=["SPY"], non_traded=["BIL"], benchmark_fund="SPY")
    if table:
        # Only the selected stocks have an average that predicts the fund's next move.
        rows = observations(np.array(DAYS, "datetime64[D]"), 50)
        rows["volume"][:, 25:] = 1
        lead = np.r_[np.diff(close) / close[:-1], 0.]
        rows["close_return"][:, :25] = lead[:, None]
        rows["close_return"][:, 25:] = -lead[:, None]
        rows["reason"][:30, 2] = 2
        rows["reason"][CAP-HELD:, 2] = 2
        rows["close_return"][:30, 2] = 123456
        write_year(storage, rows.ravel())
    return inst


def start(inst, role="finder"):
    return start_run(inst, open_storage(inst), role, "curated")


@pytest.mark.parametrize("enabled,table,role", [(False, True, "finder"), (True, False, "finder"),
                                                 (True, True, "developer")])
def test_absent_without_both_and_only_for_daily_finders(tmp_path, enabled, table, role):
    inst = instance(tmp_path / "inst", enabled, table)
    record = start(inst, role)
    assert "stock_group" not in ToolSession(inst, record["id"]).tool_names
    assert not any("stock_group" in t.description for t in tool_definitions(role, "curated", record))
    assert "stock_group" not in json.dumps(tools.list_universe(inst, record["id"]))
    assert "stock_group" not in tools.tools_for("finder", {"store": "intraday", "stock_groups": True})
    with pytest.raises(tools.ToolError):
        tools.call_tool(inst, record["id"], "stock_group", {})


def test_config():
    assert check_settings({}, "test")["stock_groups"] is False
    for settings in ({"stock_groups": 1}, {"stock_group_minimum": 1}, {"stock_group_minimum": True}):
        with pytest.raises(ConfigError):
            check_settings(settings, "test")


@needs_sandbox
def test_budget_versions_and_safe_errors(tmp_path):
    inst = instance(tmp_path / "inst")
    set_config(inst, "budgets", per_run={"max_trials": 3})
    record = start_run(inst, open_storage(inst), "finder", "curated", model="test-model", effort="high")
    assert record["model"] == "test-model" and record["effort"] == "high" and record["stock_groups"]
    rid = record["id"]
    session = ToolSession(inst, rid)
    assert "stock_group" in session.tool_names
    assert "mcp__research__stock_group" in agent_tool_names("finder", record)
    assert tool_definitions("finder", "curated", record)[-1].name == "stock_group"
    assert not (open_run(inst, rid).workdir / "stocks_daily").exists()

    def call(code, combine="mean"):
        return session.call("stock_group", {"code": code, "combine": combine}).document

    for bad in ("s.stock_id", "s.close[:, 0]", "s.close[::-1]", "s.close, s.open", "str(s.close)", "rank(s.close, 5)"):
        doc = call(definition(bad)["code"])
        assert doc["status"] == "rejected" and doc["trials"] == 0
    doc = call(definition("s.sample_part")["code"])
    assert doc["status"] == "error" and doc["trials"] == 1
    assert "most_traded" not in str(doc) and "123456" not in str(doc)
    small = call(definition(select="s.close < 15")["code"])
    assert small["result"]["summary"] == {"days": 0, "missing_days": CAP - HELD, "mean": None, "std": None}
    other = call(CODE, "median")
    assert other["result"]["ref"] != small["result"]["ref"]
    assert other["result"]["flagged_rows_masked"] == 30
    assert call(CODE)["rejection"]["check"] == "budget"
    assert Ledger(inst.ledger_dir).run_totals(rid)["trials"] == 3


@needs_sandbox
@pytest.mark.parametrize("stocks", [CODE, RANKED], ids=["by a threshold", "by a rank"])
def test_saved_series_confirmation_developer_and_later_days(tmp_path, monkeypatch, stocks):
    monkeypatch.setattr(lookahead, "MAX_PARALLEL", 2)
    inst = instance(tmp_path / "inst")
    rid = start(inst)["id"]
    ledger = Ledger(inst.ledger_dir)
    group = tools.call_tool(inst, rid, "stock_group", {"code": stocks, "combine": "mean"})
    assert group["status"] == "ok" and group["trials"] == 1, group
    ref = group["result"]["ref"]
    assert group["result"]["summary"]["days"] == CAP - HELD
    assert group["result"]["flagged_rows_masked"] == 30
    trial = ledger.find_trial(group["trial_id"])
    assert ledger.read_code(trial["code_sha256"]) == stocks
    about = tools.list_universe(inst, rid)["result"]["stock_group"]
    assert about["saved_refs"] == [ref] and "rank(x)" in about["expressions"]
    chart = tools.chart(inst, rid, {"series": [{"ref": ref}]})
    assert chart["status"] == "ok" and chart["result"]["series"][0]["points"] == CAP - HELD, chart
    # explore and charts by code read the same number, with a fund's prices beside it
    look = f'''def explore(data):
    x, close = data.ref("{ref}"), data.frame("close")["SPY"]
    return {{"days": int(x.count()), "rank": float(x.rank().corr((close.shift(-1) / close - 1).rank()))}}
'''
    explored = tools.explore(inst, rid, {"code": look})
    assert explored["status"] == "ok", explored
    values = {row: cells[0] for row, cells in zip(explored["result"]["table"]["index"], explored["result"]["table"]["rows"])}
    assert values["days"] == CAP - HELD and values["rank"] > .99, explored
    assert ledger.find_trial(explored["trial_id"])["series"] == [ref]
    drawn = tools.chart(inst, rid, {"code": f'def chart(data): return {{"number": data.ref("{ref}")}}'})
    assert drawn["status"] == "ok" and drawn["result"]["series"][0]["points"] == CAP - HELD, drawn
    assert ledger.find_trial(drawn["trial_id"])["series"] == [ref]
    # a ref this run did not make is named as such, before the code runs
    other = "SG." + "0" * 20
    for tool, text, more in ((tools.explore, "def explore(data): return {'n': int(data.ref('%s').count())}", {}),
                             (tools.chart, "def chart(data): return {'n': data.ref('%s')}", {}),
                             (tools.test_signal, "def signal(data): return data.ref('%s')", {"outcome": OUTCOME})):
        refused = tool(inst, rid, {"code": text % other, **more})
        assert refused["status"] == "rejected" and refused["trials"] == 0, refused
        assert other in refused["rejection"]["message"] and "saved_refs" in refused["rejection"]["message"]
    code = f'def signal(data): return data.ref("{ref}")'
    tested = tools.test_signal(inst, rid, {"code": code, "outcome": OUTCOME})
    assert tested["status"] == "ok", tested
    assert tested["result"]["series_read"] == [ref]
    measured = ledger.find_trial(tested["trial_id"])["measurements"]
    assert measured["rank_correlation"] > .99
    registered = tools.register_signal(inst, rid, {"trial_id": tested["trial_id"], "title": "Made up",
                                                 "predicts": "the next move", "reason": "made up"})
    assert registered["status"] == "ok", registered
    sid = registered["result"]["signal_id"]
    card = ledger.read_signal(sid)
    assert card["stock_groups"][ref] == {"code": stocks, "combine": "mean", "minimum": 20}
    assert card["unseen"]["measurements"]["rank_correlation"] > .99
    assert card["confirmation"]["status"] == "confirmed"
    assert "rank_correlation" not in str(registered["result"]["unseen"])
    assert group["trial_id"] in card["ancestry"]
    end_run(inst, rid)

    set_config(inst, "research", stock_groups=False, stock_group_minimum=90)
    dev = open_run(inst, start(inst, "developer")["id"])
    before = values_of(dev, [sid])[sid]
    assert len(before) == CAP and np.isfinite(before).all()
    strategy = f'''PARAMS = {{"weight": 0.5}}
SIGNALS = ["{sid}"]
def decide(data, state, params):
    return {{"SPY": params["weight"]}} if state.signal("{sid}").iloc[-1] > 0 else {{}}
'''
    backtest = tools.run_research_backtest(inst, dev.run_id, {"code": strategy})
    assert backtest["status"] == "ok", backtest

    storage = open_storage(inst)
    loaded = evaluation._load(inst, storage, "curated", DAYS[-1])
    prepared, last = evaluation.signal_data(ledger, {sid: code}, loaded, storage, dev.runner, "later")
    assert last == prepared.market().keys[-1]
    assert np.array_equal(prepared.series["known_date"], prepared.series["date"])
    later = evaluation._signal_values(dev.runner, {sid: code}, prepared, "later")[sid]
    assert np.array_equal(before, later[:CAP])
    assert np.isfinite(later[CAP:]).all()
    assert len(prepared.truncated(int(prepared.market().keys[9])).series["value"]) == 10
