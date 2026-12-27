"""A signal is registered under one claim only (register_signal, check `claim`): each claim is
another chance to be confirmed on the bars a finder never sees.

A made-up store of two random walks: 240 bars for the finder and 60 held back. Submitted code runs
in the sandbox, so these tests need Landlock and seccomp. Each test has its own ledger."""
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from types import SimpleNamespace

import numpy as np
import pytest

from engine import tools
from engine.config import Instance
from engine.instance import init_instance
from engine.ledger import Ledger
from engine.runs import end_run, start_run
from engine.sandbox import lockdown
from engine.storage import open_storage
from engine.tools import signals as signals_module
from tests.stores import set_config, write_store
from tests.synth import FIRST_DAY_NUMBER, two_fund_market

SUPPORT = lockdown.support()
pytestmark = pytest.mark.skipif(
    not SUPPORT["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(SUPPORT["missing"]))

BARS, HELD = 300, 60
SIGNAL = "def signal(data):\n    return ta.roc(data.series('AAA'), 10)\n"
NEAR = "def signal(data):\n    return -ta.roc(data.series('AAA'), 10) + 0.001 * ta.roc(data.series('BBB'), 3)\n"
OTHER = "def signal(data):\n    return ta.roc(data.series('BBB'), 7)\n"
ORDER = {"kind": "forward_return", "symbol": "AAA", "horizon": 1}
PAYOFF = dict(ORDER, claim="payoff")


@pytest.fixture
def inst(tmp_path) -> Instance:
    inst = Instance(init_instance(tmp_path / "inst", "calibration"))
    write_store(inst, "disguised", *two_fund_market(BARS, calendar=False), cap=FIRST_DAY_NUMBER + BARS - 1,
                finder_unseen_bars=HELD)
    set_config(inst, "research", bootstrap_samples=50, lookahead_bands=1, lookahead_bands_at_registration=1)
    return inst


@pytest.fixture
def measured(monkeypatch) -> list:
    """The outcome of every signal measured on the held-back bars."""
    seen, measure = [], signals_module.measure_unseen

    def noted(ctx, code, trial, values):
        seen.append(trial["outcome"])
        return measure(ctx, code, trial, values)
    monkeypatch.setattr(signals_module, "measure_unseen", noted)
    return seen


def start(inst) -> str:
    return start_run(inst, open_storage(inst), "finder", "disguised")["id"]


def trial_of(inst, rid, code, outcome) -> str:
    doc = tools.test_signal(inst, rid, {"code": code, "outcome": outcome})
    assert doc["status"] == "ok" and doc["trials"] == 1, doc
    return doc["trial_id"]


def register(inst, rid, trial_id) -> dict:
    return tools.register_signal(inst, rid, {"trial_id": trial_id, "title": "t", "predicts": "p", "reason": "r"})


def refused(doc, first="sig-0001") -> None:
    assert doc["status"] == "rejected" and doc["trials"] == 1 and doc["rejection"]["check"] == "claim", doc
    message = doc["rejection"]["message"]
    assert first in message and "already registered" in message and "chosen once" in message
    assert "confirm" not in json.dumps(doc) and "held" not in message and "unseen" not in json.dumps(doc)


@pytest.mark.parametrize("first, second", [(ORDER, PAYOFF), (PAYOFF, ORDER)], ids=["order first", "payoff first"])
def test_the_second_claim_is_refused_before_the_held_back_bars_are_measured(inst, measured, first, second):
    rid = start(inst)
    trials = [trial_of(inst, rid, SIGNAL, o) for o in (first, second)]          # testing under both stays allowed
    assert register(inst, rid, trials[0])["result"]["status"] == "registered"
    assert measured == [first]
    doc = register(inst, rid, trials[1])
    refused(doc)
    assert measured == [first]
    ledger = Ledger(inst.ledger_dir)
    assert [c["outcome"] for c in ledger.signals()] == [first]
    entry = ledger.trials(rid)[-1]
    assert entry["rejection"]["check"] == "claim" and entry["outcome"] == second and entry["code_ran"]
    assert "unseen" not in entry and entry["registered_from"] == trials[1]
    # the same reply whatever became of the first
    card_file = inst.ledger_dir / "signals" / "sig-0001" / "card.json"
    card = json.loads(card_file.read_text())
    for status in ("confirmed", "unconfirmed"):
        card_file.write_text(json.dumps(dict(card, confirmation={"status": status, "reason": None})))
        assert register(inst, rid, trials[1])["rejection"] == doc["rejection"]


def test_a_near_copy_from_an_earlier_run_is_refused_and_another_signal_is_not(inst, measured):
    earlier = start(inst)
    assert register(inst, earlier, trial_of(inst, earlier, SIGNAL, ORDER))["status"] == "ok"
    end_run(inst, earlier)
    rid = start(inst)
    refused(register(inst, rid, trial_of(inst, rid, NEAR, PAYOFF)))
    assert measured == [ORDER]
    different = register(inst, rid, trial_of(inst, rid, OTHER, PAYOFF))
    assert different["result"]["status"] == "registered" and measured == [ORDER, PAYOFF]
    # the same claim again is a duplicate, as it always was
    again = register(inst, rid, trial_of(inst, rid, NEAR, ORDER))
    assert (again["result"]["status"], again["result"]["duplicate_of"]) == ("duplicate", "sig-0001")


def test_another_target_is_another_prediction_and_no_duplicate(inst):
    rid = start(inst)
    assert register(inst, rid, trial_of(inst, rid, SIGNAL, ORDER))["status"] == "ok"
    for n, change in enumerate(({"horizon": 2}, {"symbol": "BBB"}), 2):
        done = register(inst, rid, trial_of(inst, rid, SIGNAL, dict(PAYOFF, **change)))
        assert (done["result"]["status"], done["result"]["duplicate_of"]) == ("registered", None)
        # the closest signal of all is named whatever it predicts: near-copies share their final tests by it
        assert abs(done["result"]["most_similar"]["rank_correlation"]) == pytest.approx(1)
        refused(register(inst, rid, trial_of(inst, rid, SIGNAL, dict(ORDER, **change))), f"sig-000{n}")
    again = register(inst, rid, trial_of(inst, rid, NEAR, dict(PAYOFF, symbol="BBB")))["result"]
    assert (again["status"], again["duplicate_of"]) == ("duplicate", "sig-0003")      # the one that predicts BBB
    assert again["most_similar"]["signal_id"] in ("sig-0001", "sig-0002", "sig-0003")


def test_a_card_marked_a_duplicate_of_another_target_still_has_its_own_copies(inst):
    """Before, a signal could be marked a duplicate of one that predicts something else."""
    rid = start(inst)
    first = register(inst, rid, trial_of(inst, rid, SIGNAL, ORDER))["result"]["signal_id"]
    ledger = Ledger(inst.ledger_dir)
    card = {k: v for k, v in ledger.read_signal(first).items() if k not in ("signal_id", "registered", "code_sha256", "trial_id")}
    ledger.write_signal(dict(card, status="duplicate", duplicate_of=first, outcome=dict(ORDER, symbol="BBB"),
                             outcome_key='["forward_return","BBB",1]'), SIGNAL)
    done = register(inst, rid, trial_of(inst, rid, SIGNAL, dict(ORDER, symbol="BBB")))["result"]
    assert (done["status"], done["duplicate_of"], done["most_similar"]["signal_id"]) == ("duplicate", "sig-0002", "sig-0001")


def test_an_earlier_signal_that_cannot_be_recomputed_is_named_and_not_passed_off_as_compared(inst):
    rid = start(inst)
    first = register(inst, rid, trial_of(inst, rid, SIGNAL, ORDER))["result"]["signal_id"]
    ledger = Ledger(inst.ledger_dir)
    card = {k: v for k, v in ledger.read_signal(first).items() if k not in ("signal_id", "registered", "code_sha256", "trial_id")}
    ledger.write_signal(dict(card, status="duplicate", duplicate_of=first, outcome=dict(ORDER, horizon=3),
                             outcome_key='["forward_return","AAA",3]'), "def signal(data):\n    return 1 / 0\n")
    done = register(inst, rid, trial_of(inst, rid, OTHER, dict(PAYOFF, horizon=3)))["result"]
    assert done["status"] == "registered_unchecked" and done["not_compared_with"] == ["sig-0002"]


def test_two_claims_registered_at_the_same_moment_leave_one_card(inst, monkeypatch):
    rid = start(inst)
    trials = [trial_of(inst, rid, SIGNAL, o) for o in (ORDER, PAYOFF)]
    both, measure = Barrier(2, timeout=60), signals_module.measure_unseen

    def together(*args):
        both.wait()                                    # each has passed the first check, and neither has a card
        return measure(*args)
    monkeypatch.setattr(signals_module, "measure_unseen", together)
    with ThreadPoolExecutor(2) as pool:
        docs = list(pool.map(lambda t: register(inst, rid, t), trials))
    assert sorted(d["status"] for d in docs) == ["ok", "rejected"]
    refused(next(d for d in docs if d["status"] == "rejected"))
    ledger = Ledger(inst.ledger_dir)
    assert len(ledger.signals()) == len(ledger.index()) == 1


def test_signal_cache_write_is_never_seen_half_written(tmp_path, monkeypatch):
    ctx = SimpleNamespace(registered_dir=tmp_path / "_registered")
    values = np.arange(240, dtype=np.float64)
    started, resume = Event(), Event()
    real_save = np.save

    def slow_save(fh, arr, *args, **kwargs):
        started.set()
        assert resume.wait(timeout=5)
        return real_save(fh, arr, *args, **kwargs)

    monkeypatch.setattr(signals_module.np, "save", slow_save)
    with ThreadPoolExecutor(1) as pool:
        writer = pool.submit(signals_module._cache, ctx, "sig-0001", values)
        assert started.wait(timeout=5)
        # before the atomic replace, a concurrent reader sees nothing rather than a partial .npy file
        assert signals_module._cached(ctx, "sig-0001", (240,)) is None
        resume.set()
        writer.result(timeout=5)
    assert np.array_equal(signals_module._cached(ctx, "sig-0001", (240,)), values)
