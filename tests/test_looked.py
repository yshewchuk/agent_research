"""The trial log says which funds, fields and outcomes each call's code read, and nobody but the owner is told."""
import json

import numpy as np
import pytest

from engine import cli, looked, tools
from engine.config import Instance
from engine.instance import init_instance
from engine.ledger import Ledger
from engine.runner import _looked
from engine.runs import start_run
from engine.sandbox import lockdown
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
    assert out is None or out == {"funds": {"AAA": []} if isinstance(given.get("funds"), dict) else {}, "all_funds": [], "outcomes": []}


def test_reading_costs_next_to_nothing():
    """Not a timing: the account holds one entry for a fund and field, however often they are read."""
    from engine.sandbox.market import FIELDS, MarketData
    market = MarketData(np.arange(50), False, list(FUNDS), {f: np.ones((50, 3)) for f in FIELDS})
    for n in range(1000):
        market.view(n % 50).price("AAA", "close")
    assert market.account() == {"funds": {"AAA": ["close"]}, "all_funds": [], "outcomes": []}
