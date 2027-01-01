"""When the line to a remote lake is down, every tool says so and not that the code is wrong, no trial is counted, and the
same call works once the line is back. Everything here is made up."""
import json
import shutil

import numpy as np
import pytest

from engine import evaluation, tools
from engine.cache import STOCK_FILES
from engine.ledger import Ledger
from engine.runs import end_run, open_run
from engine.storage import Unreachable, s3
from engine.tools.common import NOT_LOADED, NOT_LOADED_PART
from engine.tools.kept_values import FOLDER as VALUES, GROUPS_FOLDER, ORDERS_FOLDER
from tests import test_review as reviews
from tests import test_stock_group_tool as groups
from tests import test_stock_ranking_tool as ranking
from tests.remote_lake import BUCKET, FOLDER, Clock, remote, room_on_the_disk  # noqa: F401 - a fixture
from tests.test_stock_groups import needs_sandbox

TEXTS = {"title": "Made up", "predicts": "the next move", "reason": "made up"}


def forget(inst):
    """As on a machine that has kept nothing."""
    for name in (STOCK_FILES, GROUPS_FOLDER, ORDERS_FOLDER, VALUES):
        shutil.rmtree(inst.cache_dir / name, ignore_errors=True)


def not_loaded(inst, run, doc):
    """The call says what every such call says, counts nothing, and no log line names the storage."""
    assert doc["status"] == "error" and doc["error"] == NOT_LOADED and doc["trials"] == 0, doc
    line = Ledger(inst.ledger_dir).trials(run)[-1]
    assert line["trials"] == 0 and line["not_loaded"] == "the data storage could not be reached (EndpointConnectionError)"
    told = json.dumps([doc, line])
    assert not [name for name in (BUCKET, FOLDER, "https", "stocks_daily", "Traceback", str(inst.path)) if name in told]
    return True


@pytest.fixture
def waits(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(s3, "time", clock)
    return clock


@needs_sandbox
def test_group_tests_and_what_reads_them(tmp_path, monkeypatch, waits):
    inst = groups.instance(tmp_path / "inst")
    line = remote(inst, monkeypatch)
    first = groups.start(inst)["id"]

    def call(run, tool, args, down=False):
        forget(inst)
        line.down = down
        doc = tools.call_tool(inst, run, tool, args)
        line.down = False
        return doc

    group = {"code": groups.CODE, "combine": "mean"}
    assert not_loaded(inst, first, call(first, "stock_group", group, down=True))
    ref = call(first, "stock_group", group)["result"]["ref"]
    signal = {"code": f"def signal(data): return data.ref('{ref}')", "outcome": groups.OUTCOME}
    for tool, args in (("explore", {"code": f"def explore(data): return {{'n': int(data.ref('{ref}').count())}}"}),
                       ("chart", {"series": [{"ref": ref}]}), ("test_signal", signal)):
        assert not_loaded(inst, first, call(first, tool, args, down=True))
    tested = call(first, "test_signal", signal)
    register = {"trial_id": tested["trial_id"], **TEXTS}
    ledger = Ledger(inst.ledger_dir)
    tries, left = 0, 0
    while True:                                               # the line goes down after one request more each time
        forget(inst)
        shutil.rmtree(open_run(inst, first).workdir / "unseen", ignore_errors=True)
        line.left, line.down = left, False
        doc = tools.call_tool(inst, first, "register_signal", register)
        line.left, line.down = None, False
        if doc["status"] == "ok":
            break
        assert not_loaded(inst, first, doc) and not ledger.signals()
        tries, left = tries + 1, left + 1
    assert tries > 2 and [c["signal_id"] for c in ledger.signals()] == ["sig-0001"]
    assert "unavailable" not in ledger.signals()[0]["unseen"] and ledger.signals()[0]["status"] == "registered"
    end_run(inst, first)

    # a recorded signal whose data do not come is not left out of the comparison: the call ends, and the next one has it
    second = groups.start(inst)["id"]
    other = {"code": "def signal(data): return data.series('SPY', 'close').diff()", "outcome": groups.OUTCOME}
    assert not_loaded(inst, second, call(second, "test_signal", other, down=True))
    assert not list(open_run(inst, second).workdir.rglob("*.failed"))
    found = call(second, "test_signal", other)["result"]["measurements"]["registered"]
    assert found["compared"] == 1 and not found["could_not_recompute"], found


@needs_sandbox
def test_rankings_and_their_registration(tmp_path, monkeypatch, waits):
    inst = ranking.instance(tmp_path / "inst")
    line = remote(inst, monkeypatch)
    run = ranking.start(inst)["id"]
    forget(inst)
    line.stocks()
    rank = {"code": ranking.CODE, "outcomes": ["return_5"]}
    for left in (0, 2):                                       # before the first file, and between two of them
        forget(inst)
        line.left = left
        assert not_loaded(inst, run, tools.call_tool(inst, run, "rank_stocks", rank))
        line.left, line.down = None, False
    tested = tools.call_tool(inst, run, "rank_stocks", rank)
    assert tested["status"] == "ok" and tested["run_totals"]["trials"] == 1
    line.down = True                                          # every file is here by now
    assert tools.call_tool(inst, run, "rank_stocks", rank)["result"] == tested["result"]
    register, ledger = {"trial_id": tested["trial_id"], **TEXTS}, Ledger(inst.ledger_dir)
    tries, left = 0, 0
    while True:
        forget(inst)
        shutil.rmtree(open_run(inst, run).workdir / "unseen", ignore_errors=True)
        line.left, line.down = left, False
        doc = tools.call_tool(inst, run, "register_signal", register)
        line.left, line.down = None, False
        if doc["status"] == "ok":
            break
        assert not_loaded(inst, run, doc) and not ledger.stock_signals()
        tries, left = tries + 1, left + 3
    card, = ledger.stock_signals()
    assert tries > 2 and card["status"] == "registered" and "unavailable" not in card["unseen"]


@pytest.mark.parametrize("released", [False, True])
def test_an_evaluation_gives_the_attempt_back_unless_the_holdout_was_released(tmp_path, monkeypatch, released):
    inst = reviews.make_instance(tmp_path / "inst", n=40, cap_bars=20)
    ledger = Ledger(inst.ledger_dir)
    ledger.write_signal(dict(store="disguised", seen_through=5019, title="Activity", predicts="Activity tomorrow", reason="Demand persists",
                             status="registered"), reviews.SIGNAL)
    reviews.submit(ledger)
    reviews.set_config(inst, "evaluation", agent_may_release_holdout=True)
    run, args, real = reviews.start(inst), {"strategy_id": "str-0001"}, evaluation._load
    whole = {name: getattr(evaluation, name) for name in ("_load", "_signal_values", "evaluate")}
    assert tools.call_tool(inst, run, "review_code", dict(args, finding="clean"))["status"] == "ok"

    def load(*given, symbols=None):
        if (symbols is not None) == released:                 # what is loaded after the release names the funds
            raise Unreachable("the data storage could not be reached (ReadTimeoutError)")
        return real(*given, symbols=symbols)

    monkeypatch.setattr(evaluation, "_load", load)
    monkeypatch.setattr(evaluation, "_signal_values", lambda *_, **__: {"sig-0001": np.zeros(20)})
    monkeypatch.setattr(evaluation, "evaluate", lambda *_, release_holdout, **__: release_holdout())
    doc, after = tools.call_tool(inst, run, "evaluate", args), ledger.read_run(run)["evaluations_started"]
    if released:
        assert doc["rejection"]["check"] == "not_finished" and "cannot be repeated" in doc["rejection"]["message"]
        kept, = ledger.evaluations()
        assert after == ["str-0001"] and kept["verdict"] == "error" and "could not be reached" in kept["stopped"]
    else:
        assert doc["error"] == NOT_LOADED and after == [] and not ledger.evaluations() and not ledger.holdout_releases()
        for name, its in whole.items():                          # the line is back, and the same call gives an evaluation
            monkeypatch.setattr(evaluation, name, its)
        again, (record,) = tools.call_tool(inst, run, "evaluate", args), ledger.evaluations()
        assert again["status"] == "ok" and again["result"]["verdict"] == record["verdict"] != "error", again
        assert ledger.read_run(run)["evaluations_started"] == ["str-0001"]


def test_the_parts_of_a_backtest_that_stand_apart_say_it_in_the_same_words(tmp_path):
    from engine.tools import outlook, overlap

    def broken(*_, **__):
        raise Unreachable("the data storage could not be reached (ReadTimeoutError)")

    assert outlook._reason(Unreachable("x"), None, "the store's calendar could not be read") == NOT_LOADED_PART
    with pytest.MonkeyPatch.context() as m:
        m.setattr(overlap, "_overlap", broken)
        assert overlap.overlap(None, None, None, None, object()) == ({"unavailable": NOT_LOADED_PART}, 0)
