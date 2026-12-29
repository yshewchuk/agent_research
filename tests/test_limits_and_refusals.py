"""What a session may use is said where it reads first, and a call refused for its form uses nothing
up and tells nothing about the data."""
from types import SimpleNamespace

import numpy as np
import pytest

from engine import tools
from engine.agents.toolserver import tool_definitions
from engine.ledger import Ledger
from engine.runs import end_run, start_run
from engine.sandbox import lockdown
from engine.sandbox.market import FIELDS, MarketData
from engine.storage import open_storage
from engine.tools.universe import _fields
from tests.stores import set_config
from tests.synth import FIRST_DAY_NUMBER
from tests.test_claim_once import BARS, HELD, ORDER, SIGNAL, inst  # noqa: F401

needs_sandbox = pytest.mark.skipif(not lockdown.support()["ok"], reason="runner isolation is not available here")
CAP = FIRST_DAY_NUMBER + BARS - 1 - HELD          # the finder's last day


def used(inst, rid) -> int:  # noqa: F811
    return Ledger(inst.ledger_dir).run_totals(rid)["calls"]


def test_a_field_without_values_says_so_and_for_which_funds():
    n = 200
    full = {f: np.ones((n, 2)) for f in FIELDS}
    ctx = lambda arrays: SimpleNamespace(cache={}, market=MarketData(np.arange(n), False, ["AAA", "BBB"], arrays, "disguised"))
    assert all(set(f) == {"field", "what"} for f in _fields(ctx(full)))
    full["raw_close"][:50, 1] = np.nan                                 # BBB starts late: its fields are not thin for it
    full["vwap"] = np.full((n, 2), np.nan)
    full["volume"] = np.column_stack([np.full(n, np.nan), np.ones(n)])
    full["high"] = np.ones((n, 2))
    full["high"][100:150, 1] = np.nan
    full["low"][:50, 1] = np.nan
    found = {f.pop("field"): f for f in _fields(ctx(full))}
    assert "no fund in this store has a value" in found["vwap"]["empty"]
    assert found["volume"]["empty_for"] == ["AAA"] and "empty" not in found["volume"]
    assert found["high"]["share_of_bars_with_a_value"] == {"BBB": pytest.approx(2 / 3, abs=1e-3)}
    assert set(found["low"]) == {"what"}


@needs_sandbox
def test_a_call_refused_for_its_form_uses_nothing_up(inst):  # noqa: F811
    rid = start_run(inst, open_storage(inst), "finder", "disguised", max_turns=77)["id"]
    try:
        listed = tools.list_universe(inst, rid)["result"]
        assert listed["limits"]["session"]["turns"] == 77 and used(inst, rid) == 1
        assert "usd" not in listed["limits"]["session"]            # no cost limit is set
        date = "def signal(data):\n    return data.series('AAA') * (data.days[-1] > '2020-03-16')\n"
        for name, args, check in (("test_signal", {"code": SIGNAL, "outcome": dict(ORDER, horizon=99)}, "input"),
                                  ("test_signal", {"code": date, "outcome": ORDER}, "static"),
                                  ("explore", {}, "input"),
                                  ("chart", {"series": [{"symbol": "ZZZ"}]}, "input"),
                                  ("explore", {"code": f"def explore(data):\n    return data.series('AAA')[{CAP}]\n"}, "static")):
            doc = tools.call_tool(inst, rid, name, args)
            assert (doc["status"], doc["rejection"]["check"], doc["trials"]) == ("rejected", check, 0), doc
            assert used(inst, rid) == doc["run_totals"]["calls"] == 1
        # still in the log, every one
        assert len(Ledger(inst.ledger_dir).trials(rid)) == 6

        # what a refusal says beyond the call's own text costs a call: which ids exist, and which days
        for name, args, check in (("explore", {"code": "def explore(data):\n    return data.signal('sig-0009')\n"}, "signals"),
                                  ("search_ledger", {"id": "sig-0009"}, "id"),
                                  ("register_signal", {"trial_id": "x", "title": "t", "predicts": "p", "reason": "r"}, "trial"),
                                  ("explore", {"code": f"def explore(data):\n    return data.series('AAA')[{CAP + 9}]\n"}, "static")):
            before = used(inst, rid)
            doc = tools.call_tool(inst, rid, name, args)
            assert (doc["status"], doc["rejection"]["check"], doc["trials"]) == ("rejected", check, 0), doc
            assert used(inst, rid) == before + 1, name
        # code that ran and failed: a call and a trial
        before = used(inst, rid)
        doc = tools.explore(inst, rid, {"code": "def explore(data):\n    return 1 / 0\n"})
        assert doc["trials"] == 1 and used(inst, rid) == before + 1
    finally:
        end_run(inst, rid)


@needs_sandbox
def test_the_limits_a_reader_is_told_are_the_ones_enforced(inst):  # noqa: F811
    (inst.config_dir / "budgets.yaml").write_text("per_run:\n  max_tool_calls: 9\n  max_trials: 7\n  max_usd: 2.5\n")
    set_config(inst, "research", max_horizon=12)
    rid = start_run(inst, open_storage(inst), "finder", "disguised")["id"]
    try:
        limits = tools.list_universe(inst, rid)["result"]["limits"]
        assert (limits["session"]["tool_calls"], limits["session"]["trials"]) == (9, 7)
        assert limits["session"]["usd"] == 2.5
        assert limits["test_signal"]["max_horizon"] == 12 and limits["test_signal"]["funds_in_a_group"] == [5, 30]
        most = limits["register_signal"]["max_sources"]
        doc = tools.register_signal(inst, rid, {"trial_id": "x", "title": "t", "predicts": "p", "reason": "r",
                                                "sources": ["s"] * (most + 1)})
        assert doc["rejection"]["check"] == "input" and str(most) in doc["rejection"]["message"]
    finally:
        end_run(inst, rid)


@pytest.mark.parametrize("store", ["curated", "intraday"])
def test_a_finders_tools_say_nothing_about_costs(store):
    from engine.instance import TEMPLATES
    texts = {t.name: t.description + str(t.input_schema) for t in tool_definitions("finder", store)}
    texts["role"] = (TEMPLATES / "roles" / ("finder_intraday.md" if store == "intraday" else "finder.md")).read_text()
    for name, text in texts.items():
        for word in ("round_trip", "size_and_cost", "trading_cost", "slippage", "commission", "spread and"):
            assert word not in text, (name, word)
    assert "move_size" in texts["test_signal"] and "move_size" in texts["role"]
    for name in ("explore", "chart", "test_signal"):
        assert "uses up no trial and no tool call" in texts[name]
    assert ("next_open" in texts["test_signal"]) == (store == "intraday")


@pytest.mark.parametrize("role", ["finder", "developer", "evaluator"])
@pytest.mark.parametrize("store", ["curated", "disguised", "intraday"])
def test_a_long_reply_reaches_the_session_whole(role, store):
    """Claude Code otherwise shows only the start of a reply longer than 50,000 characters, as `list_universe` can be."""
    given = [t.model_dump(by_alias=True)["_meta"] for t in tool_definitions(role, store)]
    assert given and all(meta == {"anthropic/maxResultSizeChars": 500_000} for meta in given)
