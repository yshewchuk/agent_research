"""The trial log says which funds, fields and outcomes each call's code read, and nobody but the owner is told."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from engine import cli, looked, tools
from engine.config import Instance
from engine.instance import init_instance
from engine.ledger import Ledger
from engine.runner import MAX_OUTCOMES, JobData, Limits, Runner, RunnerConfig, _looked
from engine.runs import start_run
from engine.sandbox import child, lockdown
from engine.sandbox.market import FIELDS
from engine.storage import open_storage
from tests.stores import set_config, write_store
from tests.synth import bars_frame, dividends_frame, random_walk, splits_frame

DAYS, FIRST = 160, 5000
FUNDS = ("AAA", "BBB", "CCC")
sandboxed = pytest.mark.skipif(not lockdown.support()["ok"], reason="needs Landlock and seccomp")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    inst = Instance(init_instance(tmp_path_factory.mktemp("looked") / "inst", "calibration"))
    bars = bars_frame({f: random_walk(DAYS, seed, vol=0.01) for seed, f in enumerate(FUNDS)}, calendar=False)
    write_store(inst, "disguised", bars, splits_frame(), dividends_frame(), cap=FIRST + DAYS - 1,
                mapping={"SPY": "AAA", "BIL": "BBB", "GLD": "CCC"})
    set_config(inst, "research", bootstrap_samples=50)
    return inst, start_run(inst, open_storage(inst), "finder", "disguised")["id"]


def call(run, name, **args):
    inst, run_id = run
    doc = getattr(tools, name)(inst, run_id, args)
    line = next(t for t in Ledger(inst.ledger_dir).trials(run_id) if t["id"] == doc["trial_id"])
    assert "looked" not in json.dumps(doc)                    # the agent's reply does not mention it
    return doc, line.get("looked")


@sandboxed
def test_each_call_logs_what_its_code_really_read(run, capsys):
    doc, seen = call(run, "explore", code='''def explore(data):
    # names CCC in a comment and in "CCC", and reads it nowhere
    funds = [s for s in data.symbols if s.startswith("B")]
    x = data.series(funds[0], "volume")
    y = data.price("AAA", "open", back=3)
    t = study.screen(data, data.series("AAA").pct_change(5), {"kind": "forward_return", "symbol": ["AAA", "BBB"], "horizon": 5})
    return t
''')
    assert doc["status"] == "ok", doc["error"]
    assert seen == {"funds": {"AAA": ["close", "open"], "BBB": ["volume"]}, "all_funds": [],
                    "outcomes": ["forward_return of AAA, h5", "forward_return of BBB, h5"]}

    doc, seen = call(run, "test_signal", code="def signal(data):\n    return data.frame('close')['CCC'].pct_change(3)\n",
                     outcome={"kind": "forward_return", "symbol": "BBB", "horizon": 2})
    assert doc["status"] == "ok" and seen == {"funds": {}, "all_funds": ["close"], "outcomes": []}

    doc, seen = call(run, "explore", code="def explore(data):\n    data.frame('high', ['CCC'])\n    raise ValueError('no')\n")
    assert doc["status"] == "error" and seen["funds"] == {"CCC": ["high"]}                    # it read before it failed

    doc, seen = call(run, "explore", code="def explore(data)\n    pass\n")
    assert doc["status"] != "ok" and seen is None              # refused before it ran

    assert cli.main(["run", "looked", run[1], "--instance", str(run[0].path)]) == 0
    out = capsys.readouterr().out
    assert "3 calls ran code on data." in out and "AAA         1   close, open" in out and "CCC         1   high" in out
    assert "Read of every fund at once: close (1 calls)" in out
    assert "   1   forward_return of BBB, h2" in out and "   1   forward_return of BBB, h5" in out


@sandboxed
def test_an_outcome_counts_once_it_was_worked_out(run):
    code = """def explore(data):
    study.outcome(data, {"kind": "forward_return", "symbol": "AAA", "horizon": 3})
    study.outcome(data, {"kind": "forward_return", "symbol": ["AAA", "BBB", "CCC"], "horizon": list(range(1, 201))} | MORE)
"""
    more = '{"kind": ["forward_return", "forward_volatility", "forward_downside_volatility", "forward_volume"]}'
    doc, seen = call(run, "explore", code=code.replace("MORE", more))
    assert doc["status"] == "error" and "at most" in doc["error"]["message"] and seen["outcomes"] == ["forward_return of AAA, h3"]


@sandboxed
def test_reading_very_much_costs_no_result_and_the_account_says_that_it_was_cut(tmp_path):
    funds = [f"FUND{n:04d}" for n in range(1000)]
    prices = random_walk(60, 1, vol=0.01)
    data = JobData.from_frames(bars_frame({f: prices for f in funds}, calendar=False), splits_frame(), dividends_frame(), "real")
    code = f"""def signal(data):
    for f in data.symbols:
        for name in {FIELDS!r}:
            data.series(f, name)
    return data.series("FUND0000")
"""
    got = Runner(RunnerConfig(jobs_dir=tmp_path / "jobs", limits=Limits(wall_seconds=60))).run("signal", code, data)
    assert got.ok, got.error
    assert got.looked["cut"] is True and 100 < len(got.looked["funds"]) < 1000 and got.looked["funds"]["FUND0000"] == list(FIELDS)


def test_the_result_comes_first_and_the_account_takes_what_is_left():
    account = {"funds": {f"F{n}": ["close"] for n in range(5000)}, "all_funds": ["low"], "outcomes": [f"o{n}" for n in range(9000)]}
    for size in (0, 40_000, child.MAX_RESULT_BYTES - 40):
        result = {"ok": True, "text": "x" * size}
        text = child._written(result, account)
        doc = json.loads(text)
        assert len(text) <= child.MAX_RESULT_BYTES and {k: doc[k] for k in result} == result
        assert "looked" not in doc if size > 60_000 else doc["looked"]["cut"] and doc["looked"]["funds"] and doc["looked"]["outcomes"]
    small = {"funds": {"AAA": ["close"]}, "all_funds": [], "outcomes": []}
    assert json.loads(child._written({"ok": True}, small)) == {"ok": True, "looked": small} and child._written({"ok": True}, None) == '{"ok": true}'


def test_a_call_with_no_account_logs_the_funds_its_code_writes_out():
    class Context:
        cache = {}
        market = type("M", (), {"symbols": list(FUNDS)})
    code = "def decide(data, state, params):\n    return {'BBB': 1.0, 'AA' 'A': 0.5}   # CCC\n"
    assert looked.of_call(Context, code) == {"named": ["AAA", "BBB"]}
    assert looked.of_call(Context, "not python (") == {"named": []} == looked.of_call(Context, None)


def test_jobs_of_one_call_are_joined():
    cache = {}
    looked.add(cache, {"funds": {"AAA": ["open"]}, "all_funds": [], "outcomes": ["a"]})
    looked.add(cache, None)
    looked.add(cache, {"funds": {"AAA": ["close"], "BBB": ["high"]}, "all_funds": ["low"], "outcomes": ["a", "b"]})
    assert cache["looked"] == {"funds": {"AAA": ["close", "open"], "BBB": ["high"]}, "all_funds": ["low"], "outcomes": ["a", "b"]}


@pytest.mark.parametrize("given", [None, 3, [], {"funds": 3, "all_funds": {"x": 1}, "outcomes": "abc"},
                                   {"funds": {"ZZZ": ["close"], "AAA": "close"}, "all_funds": [["close"], "nonsense"],
                                    "outcomes": [3, None, "x" * 5000]}])
def test_an_account_that_code_has_spoiled_fails_no_job_and_brings_nothing_in(given):
    out = _looked(given, list(FUNDS))
    assert out is None or {**out, "cut": None} == {"funds": {"AAA": []} if isinstance(given.get("funds"), dict) else {}, "all_funds": [],
                                                   "outcomes": [], "cut": None}


def test_what_was_cut_is_said_in_the_record_and_on_the_page():
    names = [f"o{n}" for n in range(MAX_OUTCOMES + 1)]
    assert "cut" not in _looked({"outcomes": names[1:]}, []) and _looked({"outcomes": names}, [])["cut"] is True
    assert _looked({"cut": True}, [])["cut"] is True and _looked({"outcomes": ["x" * 5000]}, [])["cut"] is True
    cache = {}
    for account in (_looked({"cut": True}, []), _looked({}, [])):
        looked.add(cache, account)
    assert cache["looked"]["cut"] is True
    ledger = SimpleNamespace(read_run=lambda run_id: None, trials=lambda run_id: [{"code_ran": True, "looked": cache["looked"]}])
    assert "1 of them read more than is kept of one call" in "\n".join(looked.report(ledger, "run-1"))


def test_reading_costs_next_to_nothing():
    """Not a timing: the account holds one entry for a fund and field, however often they are read."""
    from engine.sandbox.market import MarketData
    market = MarketData(np.arange(50), False, list(FUNDS), {f: np.ones((50, 3)) for f in FIELDS})
    for n in range(1000):
        market.view(n % 50).price("AAA", "close")
    assert market.account() == {"funds": {"AAA": ["close"]}, "all_funds": [], "outcomes": []}
