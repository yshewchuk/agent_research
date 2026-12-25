"""The strategy developer's tools, end to end on a made-up disguised store.

Strategy code runs in the runner's locked-down child, one bar at a time, so these tests need
Landlock and seccomp; elsewhere they are skipped with the reason shown. The tests share one
instance: a finder run registers a signal first, and developer runs build on it.
"""
import json
import os

import numpy as np
import pytest
import yaml

from engine import tools
from engine.agents import agent_tool_names
from engine.agents.launcher import check_init
from engine.agents.toolserver import TOOL_SPECS, ToolSession
from engine.config import ConfigError, Instance
from engine.gates import claim_of
from engine.instance import init_instance
from engine.ledger import Ledger
from engine.runs import end_run, open_run, start_run
from engine.sandbox import lockdown
from engine.sim.benchmarks import benchmark_report
from engine.sim.decisions import trusted_factory
from engine.sim.walkforward import nearby_parameters, walk_forward
from engine.storage import open_storage
from engine.tools import ROLE_TOOLS, ToolError
from engine.tools.common import json_safe
from engine.tools.signals import values_of
from engine.tools.strategies import account, cash_returns, code_checksum
from tests.agentkit import ledger_rows, make_instance
from tests.stores import set_config

SUPPORT = lockdown.support()
pytestmark = pytest.mark.skipif(
    not SUPPORT["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(SUPPORT["missing"]))

MAPPING = {"SPY": "AAA", "QQQ": "BBB", "BIL": "CCC"}       # made up: the instance's real names, the store's names
REAL_NAMES = ("SPY", "QQQ", "BIL")

SIGNAL = "def signal(data):\n    return ta.zscore(np.log(data.series('AAA') / data.series('BBB')), 20)\n"
OUTCOME = {"kind": "forward_relative_return", "symbol": "AAA", "symbol_b": "BBB", "horizon": 5}

STRATEGY = '''PARAMS = {"entry": 1.0, "weight": 0.9}
SIGNALS = ["sig-0001"]


def decide(data, state, params):
    z = state.signal("sig-0001").iloc[-1]
    if not math.isfinite(z):
        return None
    if z < -params["entry"]:
        return {"AAA": params["weight"]}
    if z > params["entry"]:
        return {"BBB": params["weight"]}
    return None
'''
TREND = '''PARAMS = {"window": 20, "weight": 0.8}


def decide(data, state, params):
    s = data.series("AAA", bars=params["window"])
    if len(s) < params["window"]:
        return None
    return {"AAA": params["weight"]} if s.iloc[-1] > s.mean() else {}
'''
UNDECLARED = TREND.replace('s.iloc[-1] > s.mean()', 's.iloc[-1] > 1.01 * s.mean()')
MARGIN = '''PARAMS = {"weight": 0.7}


def decide(data, state, params):
    return {"AAA": params["weight"], "BBB": params["weight"]}
'''
HANGS = '''PARAMS = {"weight": 0.5}


def decide(data, state, params):
    if len(data.days) > 30:
        while True:
            pass
    return {"AAA": params["weight"]}
'''


@pytest.fixture(scope="module")
def inst(tmp_path_factory) -> Instance:
    inst = make_instance(tmp_path_factory.mktemp("developer") / "inst")
    set_config(inst, "research", walk_forward_train_bars=200, walk_forward_test_bars=100, walk_forward_gap=2)
    set_config(inst, "costs", spread_bps_by_fund={"QQQ": 7.0}, cash_rate_source="BIL", cash_rate_flat_annual=0.02)
    set_config(inst, "constraints", starting_cash=50_000)
    runner = yaml.safe_load((inst.config_dir / "runner.yaml").read_text())
    runner["limits"].update(decision_seconds=2, simulation_seconds=60)
    runner["jobs_dir"] = str(inst.path / "jobs")
    (inst.config_dir / "runner.yaml").write_text(yaml.safe_dump(runner))
    finder = start_run(inst, open_storage(inst), "finder", "disguised")["id"]
    tested = tools.test_signal(inst, finder, {"code": SIGNAL, "outcome": OUTCOME})
    assert tested["status"] == "ok", tested
    card = tools.register_signal(inst, finder, {"trial_id": tested["trial_id"], "title": "Stretched ratio",
                                                "predicts": "AAA against BBB over five bars", "reason": "reverts"})
    assert card["result"]["signal_id"] == "sig-0001"
    end_run(inst, finder)
    return inst


def new_run(inst) -> str:
    return start_run(inst, open_storage(inst), "developer", "disguised")["id"]


def left_behind(inst) -> list:
    mark, found = str(inst.path / "jobs").encode(), []
    for pid in os.listdir("/proc"):
        if pid.isdigit():
            try:
                if mark in open(f"/proc/{pid}/cmdline", "rb").read():
                    found.append(pid)
            except OSError:
                pass
    jobs = inst.path / "jobs"
    return found + (sorted(p.name for p in jobs.iterdir()) if jobs.is_dir() else [])


# ---------- names from configuration ----------

def test_every_fund_named_in_configuration_resolves_to_the_store_name(inst):
    rid = new_run(inst)
    doc = tools.list_universe(inst, rid)
    universe = doc["result"]
    assert [(s["symbol"], s["tradeable"]) for s in universe["symbols"]] == [("AAA", True), ("BBB", True), ("CCC", False)]
    acct = universe["account"]
    assert acct["benchmark_fund"] == "AAA" and acct["starting_cash"] == 50_000
    assert acct["costs"]["spread_bps_by_fund"] == {"BBB": 7.0}
    assert "CCC" in acct["idle_cash"] and universe["research"]["walk_forward_train_bars"] == 200
    text = json.dumps(doc)
    assert not any(name in text for name in REAL_NAMES)                 # no real ticker reaches the reply

    ctx = open_run(inst, rid)
    inputs, local = account(ctx)
    assert inputs.tradeable == ("AAA", "BBB") and local["benchmark_fund"] == "AAA" and local["cash_fund"] == "CCC"
    assert inputs.costs["BBB"].rate == pytest.approx((7.0 + 1.0) / 10_000)
    assert inputs.costs["AAA"].rate == pytest.approx((2.0 + 1.0) / 10_000)
    close = ctx.market.column("CCC", "close")
    assert inputs.cash_returns[0] == 0 and np.allclose(inputs.cash_returns[1:], close[1:] / close[:-1] - 1)
    end_run(inst, rid)


def test_idle_cash_earns_the_flat_rate_when_its_fund_is_not_in_the_store(inst):
    market = open_run(inst, start_run(inst, open_storage(inst), "developer", "disguised")["id"]).market
    rates = cash_returns(market, None, 0.02)
    assert np.allclose(rates, 1.02 ** (1 / 252) - 1)
    assert np.allclose(cash_returns(market, "ZZZ", 0.02), rates)


def test_an_instance_made_before_these_settings_is_told_what_to_add(tmp_path):
    inst = make_instance(tmp_path / "old")
    for name, key in (("costs", "cash_rate_flat_annual"), ("constraints", "starting_cash"), ("universe", "benchmark_fund")):
        f = inst.config_dir / f"{name}.yaml"
        settings = yaml.safe_load(f.read_text())
        settings.pop(key)
        f.write_text(yaml.safe_dump(settings))
    with pytest.raises(ConfigError) as e:
        start_run(inst, open_storage(inst), "developer", "disguised")
    for text in ("config/costs.yaml: add cash_rate_flat_annual", "config/constraints.yaml: add starting_cash",
                 "config/universe.yaml: add benchmark_fund"):
        assert text in str(e.value)
    assert start_run(inst, open_storage(inst), "finder", "disguised")["role"] == "finder"     # the finder is unaffected


# ---------- the role's tools and nothing else ----------

def test_each_role_is_offered_its_own_tools_and_refused_the_others(inst):
    rid = new_run(inst)
    assert ROLE_TOOLS["developer"] == ("list_universe", "search_ledger", "explore", "chart", "check_constraints",
                                       "run_research_backtest", "submit_strategy", "decline", "request_tool")
    session = ToolSession(inst, rid)
    assert session.tool_names == ROLE_TOOLS["developer"] and set(session.tool_names) <= set(TOOL_SPECS)
    with pytest.raises(ToolError, match="test_signal is not a tool of the developer"):
        tools.test_signal(inst, rid, {"code": SIGNAL, "outcome": OUTCOME})
    assert session.call("register_signal", {}).document["status"] == "error"
    finder = start_run(inst, open_storage(inst), "finder", "disguised")["id"]
    with pytest.raises(ToolError, match="run_research_backtest is not a tool of the finder"):
        tools.run_research_backtest(inst, finder, {"code": TREND})
    assert Ledger(inst.ledger_dir).trials(finder) == []                    # refused before anything was logged
    end_run(inst, finder)
    end_run(inst, rid)


def test_the_launcher_gate_refuses_a_developer_session_with_any_other_tool(tmp_path):
    good = {"type": "system", "subtype": "init", "tools": agent_tool_names("developer"), "cwd": str(tmp_path),
            "mcp_servers": [{"name": "research", "status": "connected"}], "permissionMode": "dontAsk"}
    assert check_init(good, "developer", tmp_path) == []
    for extra in ("mcp__research__test_signal", "mcp__research__register_signal", "Bash"):
        problems = check_init(dict(good, tools=good["tools"] + [extra]), "developer", tmp_path)
        assert len(problems) == 1 and f"unexpected tool(s): {extra}" in problems[0]
    problems = check_init(dict(good, tools=good["tools"][:-1]), "developer", tmp_path)
    assert len(problems) == 1 and "missing tool(s): mcp__research__request_tool" in problems[0]


# ---------- explore and chart read registered signals ----------

@pytest.mark.parametrize("role", ["finder", "developer"])
def test_explore_reads_a_registered_signal_by_its_id(inst, role):
    rid = start_run(inst, open_storage(inst), role, "disguised")["id"]
    code = ("def explore(data):\n    s = data.signal('sig-0001')\n"
            "    return {'bars': len(s), 'last_is_now': bool(s.index[-1] == data.now), 'mean': round(float(s.mean()), 6)}\n")
    doc = tools.explore(inst, rid, {"code": code})
    assert doc["status"] == "ok", doc
    rows = doc["result"]["table"]["rows"]
    ctx = open_run(inst, rid)
    values = values_of(ctx, ["sig-0001"])["sig-0001"]
    assert rows == [[len(ctx.market)], [True], [round(float(np.nanmean(values)), 6)]]
    unknown = tools.explore(inst, rid, {"code": "def explore(data):\n    return {'x': len(data.signal('sig-0099'))}\n"})
    assert unknown["status"] == "rejected" and unknown["rejection"]["check"] == "signals" and unknown["trials"] == 0
    assert "no registered signal sig-0099" in unknown["rejection"]["message"]
    unnamed = tools.explore(inst, rid, {"code": "def explore(data):\n    return {'x': len(data.signal('sig-' + '0001'))}\n"})
    assert unnamed["status"] == "error" and "sig-0001" in unnamed["error"]["message"]   # only ids written out are given
    end_run(inst, rid)


# ---------- check_constraints ----------

def test_check_constraints_permits_a_strategy_that_keeps_the_rules(inst):
    rid = new_run(inst)
    doc = tools.check_constraints(inst, rid, {"code": STRATEGY})
    assert doc["status"] == "ok" and doc["trials"] == 1, doc
    assert doc["result"]["permitted"] is True and doc["result"]["breach"] is None
    assert doc["result"]["bars"] == 400 and left_behind(inst) == []
    end_run(inst, rid)


def test_a_rule_breaking_strategy_is_refused_by_check_constraints_and_by_submit(inst):
    rid = new_run(inst)
    doc = tools.check_constraints(inst, rid, {"code": MARGIN})
    assert doc["status"] == "ok" and doc["result"]["permitted"] is False
    breach = doc["result"]["breach"]
    assert breach["rule"] == "no_margin" and isinstance(breach["day"], int) and "more than 1" in breach["detail"]
    tradeable = tools.check_constraints(inst, rid, {"code": MARGIN.replace('"BBB": params["weight"]', '"CCC": 0.1 * 0')})
    assert tradeable["result"]["breach"]["rule"] in ("tradeable", "no_margin")
    backtest = tools.run_research_backtest(inst, rid, {"code": MARGIN})
    assert backtest["status"] == "rejected" and backtest["rejection"]["check"] == "constraints" and backtest["trials"] == 1
    submit = tools.submit_strategy(inst, rid, {"code": MARGIN, "title": "t", "description": "d", "rationale": "r"})
    assert submit["status"] == "rejected" and "no successful run_research_backtest" in submit["rejection"]["message"]
    assert Ledger(inst.ledger_dir).strategies() == []
    end_run(inst, rid)


def test_a_hung_or_crashing_strategy_is_a_clean_error_with_nothing_left_behind(inst):
    rid = new_run(inst)
    hung = tools.check_constraints(inst, rid, {"code": HANGS})
    assert hung["status"] == "error" and hung["error"]["type"] == "TimeLimit" and hung["trials"] == 1
    crash = tools.run_research_backtest(inst, rid, {"code": HANGS.replace("while True:\n            pass", "raise ValueError('no')")})
    assert crash["status"] == "error" and crash["error"]["type"] == "ValueError" and crash["trials"] == 1
    gridded = tools.run_research_backtest(inst, rid, {"code": HANGS.replace("while True:\n            pass", "raise ValueError('no')"),
                                                      "grid": {"weight": [0.2, 0.4, 0.6]}})
    assert gridded["status"] == "error" and gridded["trials"] == 3          # every setting asked for counts
    assert left_behind(inst) == []
    end_run(inst, rid)


def test_code_refused_before_it_runs_counts_nothing(inst):
    rid = new_run(inst)
    for code, check in (("import os\n" + TREND, "static"), (TREND.replace("PARAMS = {", "PARAMS = {'x': y, "), "declarations"),
                        (STRATEGY.replace("sig-0001", "sig-0042"), "signals")):
        doc = tools.check_constraints(inst, rid, {"code": code})
        assert doc["status"] == "rejected" and doc["rejection"]["check"] == check and doc["trials"] == 0, doc
    assert left_behind(inst) == []
    end_run(inst, rid)


# ---------- run_research_backtest ----------

def test_the_backtest_reports_benchmarks_walk_forward_and_nearby_values_as_the_trusted_simulator_does(inst):
    rid = new_run(inst)
    grid = {"entry": [0.5, 1.0, 1.5]}
    doc = tools.run_research_backtest(inst, rid, {"code": STRATEGY, "grid": grid})
    assert doc["status"] == "ok", doc
    r = doc["result"]
    assert doc["trials"] == 3 and r["trials_counted"] == 3 and r["grid_points"] == 3
    assert set(r["benchmarks"]) == {"buy_and_hold", "fixed_mix", "moving_average", "volatility_target"}
    assert r["benchmark_fund"] == "AAA" and r["parameters"] == {"entry": 1.0, "weight": 0.9}
    assert r["walk_forward"]["train_bars"] == 200 and r["walk_forward"]["gap"] == 2
    assert len(r["walk_forward"]["blocks"]) == 2 and r["walk_forward"]["blocks"][0]["params"]["entry"] in (0.5, 1.0, 1.5)
    assert r["undeclared_numbers"] == [] and "by_year" in r["full_period"]
    assert {row["parameter"] for row in r["nearby_parameters"]} == {"entry", "weight"}

    # the same numbers from the trusted simulator running the same text in process
    ctx = open_run(inst, rid)
    inputs, local = account(ctx)
    make_source, declared = trusted_factory(inputs.market, STRATEGY, values_of(ctx, ["sig-0001"]))
    options = dict(starting_cash=50_000, max_orders_per_week=local["max_orders_per_week"])
    # from the first day the signal, a z-score over 20 bars, has a value (tests/test_measured.py)
    start = r["measured_from"]["bar"]
    assert start == 19 and r["measured_from"]["last_to_start"] == ["sig-0001"]
    options["start"] = start
    report = benchmark_report(inputs, make_source(declared), benchmark_fund="AAA", **options)
    wf = walk_forward(inputs, make_source, declared, train_bars=200, test_bars=100, gap=2, grid=grid, **options)
    near = nearby_parameters(inputs, make_source, declared, **options)

    def same(a):
        return json.loads(json.dumps(json_safe(a)))
    assert r["full_period"] == same(report["strategy"])
    assert r["walk_forward"]["chained"] == same(wf.stats)
    assert [b["params"] for b in r["walk_forward"]["blocks"]] == [b.params for b in wf.blocks]
    assert r["simulations"] == 1 + wf.simulations + near.simulations and r["grid_points_tried"] == wf.grid_points_tried
    assert r["benchmarks"]["fixed_mix"]["sharpe"] == same(report["fixed_mix"])["sharpe"]

    (entry,) = [t for t in Ledger(inst.ledger_dir).trials(rid) if t["tool"] == "run_research_backtest"]
    assert entry["trials"] == 3 and entry["simulations"] == r["simulations"] and entry["grid_points"] == 3
    assert entry["grid_points_tried"] == wf.grid_points_tried
    text = json.dumps(doc)
    assert not any(name in text for name in REAL_NAMES) and str(inst.path) not in text
    assert left_behind(inst) == []
    end_run(inst, rid)


@pytest.mark.parametrize("grid, message", [
    ({"nope": [1, 2]}, "does not declare: nope"),
    ({"entry": "1"}, "lists of 1 to"),
    ({"entry": [1, 2, 3, 4, 5], "weight": [0.1, 0.2, 0.3, 0.4, 0.5]}, "25 combinations"),
])
def test_a_bad_grid_is_refused_before_anything_runs(inst, grid, message):
    rid = new_run(inst)
    doc = tools.run_research_backtest(inst, rid, {"code": STRATEGY, "grid": grid})
    assert doc["status"] == "rejected" and doc["trials"] == 0 and message in doc["rejection"]["message"]
    end_run(inst, rid)


# ---------- submit_strategy ----------

def test_submit_needs_a_backtest_of_this_exact_code_and_no_undeclared_numbers(inst):
    rid = new_run(inst)
    form = {"title": "Trend in AAA", "description": "holds AAA above its mean", "rationale": "trends persist"}
    first = tools.submit_strategy(inst, rid, dict(form, code=TREND))
    assert first["status"] == "rejected" and first["trials"] == 0
    assert first["rejection"]["problems"] == [{"missing": "backtest"}]

    assert tools.run_research_backtest(inst, rid, {"code": UNDECLARED})["status"] == "ok"
    undeclared = tools.submit_strategy(inst, rid, dict(form, code=UNDECLARED))
    assert undeclared["rejection"]["problems"] == [{"missing": "undeclared"}]
    assert "1.01 on line" in undeclared["rejection"]["message"]

    backtest = tools.run_research_backtest(inst, rid, {"code": TREND})
    assert backtest["status"] == "ok" and backtest["trials"] == 1
    changed = tools.submit_strategy(inst, rid, dict(form, code=TREND + "\n"))     # not the code that was run
    assert changed["rejection"]["problems"] == [{"missing": "backtest"}]

    done = tools.submit_strategy(inst, rid, dict(form, code=TREND))
    assert done["status"] == "ok" and done["trials"] == 0, done
    sid = done["result"]["strategy_id"]
    ledger = Ledger(inst.ledger_dir)
    spec = ledger.read_strategy(sid)
    assert spec["params"] == {"window": 20, "weight": 0.8} and spec["signals"] == []
    assert spec["development"] == backtest["result"] and spec["seen_through"] == open_run(inst, rid).cap
    assert spec["backtest_trial_id"] == backtest["trial_id"] and spec["trials"]["run"]["backtests"] == 2
    assert spec["trials"]["run"]["trials"] == ledger.run_totals(rid)["trials"]
    assert (ledger.path / "strategies" / sid / "code.py").read_text() == TREND
    assert ledger.read_code(spec["code_sha256"]) == TREND and len(spec["checksum"]) == 64
    end_run(inst, rid)


def test_the_claim_is_stated_before_submission_and_a_strategy_makes_only_one(inst):
    code, ledger = TREND.replace("0.8", "0.6"), Ledger(inst.ledger_dir)
    form = {"title": "Trend, for its falls", "description": "steps aside below the mean", "rationale": "falls cluster"}
    rid = new_run(inst)
    unknown = tools.run_research_backtest(inst, rid, {"code": code, "claim": "both"})
    assert unknown["status"] == "rejected" and "return, lower_risk" in json.dumps(unknown["rejection"])
    calmer = tools.run_research_backtest(inst, rid, {"code": code, "claim": "lower_risk"})
    assert calmer["result"]["outlook"]["claim"] == "lower_risk"
    # the backtest behind a submission is one that made the same claim
    other = tools.submit_strategy(inst, rid, dict(form, code=code))
    assert other["rejection"]["problems"] == [{"missing": "backtest"}]
    done = tools.submit_strategy(inst, rid, dict(form, code=code, claim="lower_risk"))
    assert done["status"] == "ok" and done["result"]["claim"] == "lower_risk", done
    sid = done["result"]["strategy_id"]
    spec = ledger.read_strategy(sid)
    assert spec["claim"] == "lower_risk"
    # the checksum, which the holdout is spent on, is the same whatever is claimed
    assert spec["checksum"] == code_checksum(code, spec["params"], spec["signals"])

    before = ledger.strategies()
    for again in (code, code + "# as before\n"):             # the same trades, however the code is written
        assert tools.run_research_backtest(inst, rid, {"code": again})["result"]["outlook"]["claim"] == "return"
        refused = tools.submit_strategy(inst, rid, dict(form, code=again))
        assert refused["rejection"]["check"] == "claim" and sid in refused["rejection"]["message"]
    assert ledger.strategies() == before
    same = tools.submit_strategy(inst, rid, dict(form, code=code, claim="lower_risk"))
    assert same["result"]["strategy_id"] == sid and "already_submitted" in same["result"]
    # a submission that states no claim makes the return claim, and says so
    plain = TREND.replace("0.8", "0.55")
    assert tools.run_research_backtest(inst, rid, {"code": plain})["status"] == "ok"
    stated = tools.submit_strategy(inst, rid, dict(form, code=plain))
    assert stated["result"]["claim"] == claim_of(ledger.read_strategy(stated["result"]["strategy_id"])) == "return"
    item = tools.search_ledger(inst, rid, {"id": sid})["result"]["item"]
    assert item["claim"] == "lower_risk"
    end_run(inst, rid)


def test_the_declared_risk_is_frozen_with_the_strategy(inst):
    code, ledger = TREND.replace("0.8", "0.45"), Ledger(inst.ledger_dir)
    form = {"title": "Trend, with a limit", "description": "steps aside below the mean", "rationale": "falls cluster"}
    rid = new_run(inst)
    for bad in (0, 1.2, "0.2", True):
        refused = tools.run_research_backtest(inst, rid, {"code": code, "max_risk": bad})
        assert refused["status"] == "rejected" and refused["trials"] == 0 and "max_risk" in json.dumps(refused["rejection"])
    tested = tools.run_research_backtest(inst, rid, {"code": code, "max_risk": 0.5})
    assert tested["result"]["max_risk"] == 0.5
    # the backtest behind a submission declared the same
    refused = tools.submit_strategy(inst, rid, dict(form, code=code))
    assert refused["rejection"]["problems"] == [{"missing": "backtest"}] and "no max_risk" in refused["rejection"]["message"]
    done = tools.submit_strategy(inst, rid, dict(form, code=code, max_risk=0.5))
    assert done["status"] == "ok", done
    spec = ledger.read_strategy(done["result"]["strategy_id"])
    assert spec["max_risk"] == 0.5 and spec["checksum"] == code_checksum(code, spec["params"], spec["signals"])
    # the same trades cannot be submitted again with another limit, or none, however the code is written
    before = ledger.strategies()
    for again, more in ((code, {"max_risk": 0.9}), (code + "# again\n", {}), (code + "# again\n", {"max_risk": 0.9})):
        assert tools.run_research_backtest(inst, rid, {"code": again, **more})["status"] == "ok"
        refused = tools.submit_strategy(inst, rid, dict(form, code=again, **more))
        assert refused["rejection"]["check"] == "max_risk", refused
    assert ledger.strategies() == before
    end_run(inst, rid)


def test_a_strategy_on_a_signal_records_the_trials_behind_it_and_is_listed(inst):
    rid = new_run(inst)
    assert tools.run_research_backtest(inst, rid, {"code": STRATEGY})["status"] == "ok"
    done = tools.submit_strategy(inst, rid, {"code": STRATEGY, "title": "Ratio reversion", "description": "d",
                                             "rationale": "r"})
    assert done["status"] == "ok", done
    behind = done["result"]["trials_behind"]["signals"]["sig-0001"]
    assert behind["trials"] >= 1
    listing = tools.search_ledger(inst, rid)["result"]
    entry = ledger_rows(listing, "strategies")[done["result"]["strategy_id"]]
    spec = Ledger(inst.ledger_dir).read_strategy(done["result"]["strategy_id"])
    assert entry["signals"] == ["sig-0001"]
    assert entry["sharpe"] == round(spec["development"]["full_period"]["sharpe"], 3)
    card = tools.search_ledger(inst, rid, {"id": done["result"]["strategy_id"]})["result"]["item"]
    assert card["rationale"] == "r" and card["params"] == {"entry": 1.0, "weight": 0.9} and "development" in card
    row = ledger_rows(listing)["sig-0001"]
    assert done["result"]["strategy_id"] in row["strategies"] and "measurements" not in row
    full = tools.search_ledger(inst, rid, {"id": "sig-0001"})["result"]["item"]
    assert "measurements" in full and full["trials_behind"] >= 1
    end_run(inst, rid)


def test_the_limit_on_strategies_per_signal_is_applied_when_configured(inst):
    first = new_run(inst)                                   # started with no limit: its submission goes through
    assert tools.run_research_backtest(inst, first, {"code": STRATEGY})["status"] == "ok"
    assert tools.submit_strategy(inst, first, {"code": STRATEGY, "title": "t", "description": "d",
                                               "rationale": "r"})["status"] == "ok"
    end_run(inst, first)
    set_config(inst, "research", max_strategies_per_signal=1)
    other = STRATEGY.replace('"weight": 0.9', '"weight": 0.85')      # a different strategy on the same signal
    try:
        rid = new_run(inst)
        assert tools.run_research_backtest(inst, rid, {"code": other})["status"] == "ok"
        before = Ledger(inst.ledger_dir).strategies()
        doc = tools.submit_strategy(inst, rid, {"code": other, "title": "t", "description": "d", "rationale": "r"})
        assert doc["status"] == "rejected" and doc["rejection"]["check"] == "limit" and doc["trials"] == 0
        assert "sig-0001 already has that many" in doc["rejection"]["message"]
        assert Ledger(inst.ledger_dir).strategies() == before
        # the identical strategy adds nothing, so the limit does not refuse it: the existing spec stands
        assert tools.run_research_backtest(inst, rid, {"code": STRATEGY})["status"] == "ok"
        same = tools.submit_strategy(inst, rid, {"code": STRATEGY, "title": "t", "description": "d", "rationale": "r"})
        assert same["status"] == "ok" and "already_submitted" in same["result"]
        assert Ledger(inst.ledger_dir).strategies() == before
        end_run(inst, rid)
    finally:
        set_config(inst, "research", max_strategies_per_signal=None)


# ---------- decline ----------

def test_decline_closes_the_assignment(inst):
    rid = new_run(inst)
    bad = tools.decline(inst, rid, {"signal_ids": ["sig-0077"], "reasons": "r", "tried": "t"})
    assert bad["status"] == "rejected" and "no registered signal sig-0077" in bad["rejection"]["message"]
    doc = tools.decline(inst, rid, {"signal_ids": ["sig-0001"], "reasons": "too few trades", "tried": "two grids"})
    assert doc["status"] == "ok" and doc["result"]["assignment"] == "closed" and doc["trials"] == 0
    after = tools.run_research_backtest(inst, rid, {"code": TREND})
    assert after["status"] == "rejected" and after["rejection"]["check"] == "closed"
    assert "closed by decline" in after["rejection"]["message"]
    assert tools.search_ledger(inst, rid)["status"] == "ok"
    (dec,) = [d for d in Ledger(inst.ledger_dir).declines() if d["run"] == rid]
    assert dec["signal_ids"] == ["sig-0001"] and dec["reasons"] == "too few trades"
    end_run(inst, rid)


def test_a_fresh_instance_gets_the_new_settings_from_its_templates(tmp_path):
    inst = Instance(init_instance(tmp_path / "fresh", "research"))
    assert inst.load_config("constraints")["starting_cash"] > 0
    assert inst.load_config("universe")["benchmark_fund"] in inst.universe["tradeable"]
    assert "cash_rate_flat_annual" in inst.load_config("costs")
    research = yaml.safe_load((inst.config_dir / "research.yaml").read_text())
    assert research["walk_forward_train_bars"] == 756 and research["max_strategies_per_signal"] is None


def test_a_submission_cannot_land_after_the_assignment_was_closed(inst):
    rid = new_run(inst)
    assert tools.run_research_backtest(inst, rid, {"code": TREND})["status"] == "ok"
    ctx = open_run(inst, rid)                               # opened before the decline, as a call already under way
    assert tools.decline(inst, rid, {"signal_ids": ["sig-0001"], "reasons": "r", "tried": "t"})["status"] == "ok"
    from engine.tools.strategies import submit_strategy
    from engine.tools.common import Rejected
    before = Ledger(inst.ledger_dir).strategies()
    with pytest.raises(Rejected, match="closed by decline"):
        submit_strategy(ctx, {"code": TREND, "title": "t", "description": "d", "rationale": "r"})
    assert Ledger(inst.ledger_dir).strategies() == before
    from engine.tools.strategies import decline
    with pytest.raises(Rejected, match="closed by decline"):
        decline(ctx, {"signal_ids": ["sig-0001"], "reasons": "r", "tried": "t"})
    assert len([d for d in Ledger(inst.ledger_dir).declines() if d["run"] == rid]) == 1
    end_run(inst, rid)


def test_a_grid_of_repeated_values_counts_each_value_once(inst):
    rid = new_run(inst)
    doc = tools.run_research_backtest(inst, rid, {"code": TREND, "grid": {"window": [20] * 10, "weight": [0.8] * 10}})
    assert doc["status"] == "ok" and doc["trials"] == 1 and doc["result"]["walk_forward"]["grid"] == {
        "window": [20], "weight": [0.8]}
    end_run(inst, rid)


@pytest.mark.parametrize("name, values, message", [
    ("costs", {"spread_bps_by_fund": {"ZZZ": "wide"}}, "spread_bps_by_fund must map fund names"),
    ("costs", {"spread_bps": int("9" * 401)}, "spread_bps must be a finite number"),
    ("costs", {"cash_rate_flat_annual": int("9" * 401)}, "cash_rate_flat_annual must be a number"),
    ("constraints", {"starting_cash": int("9" * 401)}, "starting_cash must be a positive number"),
    ("constraints", {"max_orders_per_week": -1}, "max_orders_per_week must be a whole number"),
    ("universe", {"benchmark_fund": "BIL"}, "benchmark_fund must be one of the tradeable funds"),
])
def test_bad_account_settings_are_named_when_a_developer_run_starts(tmp_path, name, values, message):
    inst = make_instance(tmp_path / "bad")
    set_config(inst, name, **values)
    with pytest.raises(ConfigError, match=message):
        start_run(inst, open_storage(inst), "developer", "disguised")
