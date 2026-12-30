"""What test_signal and register_signal reply beside the full measurements: the receipt of a registration and the
short reply of a test. On the made-up market of tests/agentkit.py; the code runs in the sandbox."""
import json

import numpy as np
import pytest

from engine import tools
from engine.ledger import Ledger
from engine.outcomes import OutcomeSpec
from engine.payoff import in_short
from engine.runs import end_run, start_run
from engine.sandbox import lockdown
from engine.storage import open_storage
from tests.agentkit import make_instance
from tests.stores import set_config
from tests.test_payoff import market_of, reply

SUPPORT = lockdown.support()
needs_sandbox = pytest.mark.skipif(
    not SUPPORT["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(SUPPORT["missing"]))
HELD = 60
CARD = {"title": "Stretched ratio", "predicts": "the pair's next five bars", "reason": "made up"}
PAIR = {"kind": "forward_relative_return", "symbol": "AAA", "symbol_b": "BBB", "horizon": 5}
RATIO = "def signal(data):\n    return ta.zscore(np.log(data.series('AAA') / data.series('BBB')), %d)\n"


@pytest.fixture(scope="module")
def inst(tmp_path_factory):
    made = make_instance(tmp_path_factory.mktemp("replies") / "inst")
    set_config(made, "research", finder_unseen_bars=HELD, min_independent_windows=30, lookahead_bands=1, lookahead_bands_at_registration=1)
    return made


@pytest.fixture
def run(inst):
    rid = start_run(inst, open_storage(inst), "finder", "disguised")["id"]
    yield rid
    end_run(inst, rid)


def ok(doc: dict) -> dict:
    assert doc["status"] == "ok", doc
    return doc["result"]


def sent(inst, rid, code=RATIO % 20, outcome=PAIR, **more) -> dict:
    return tools.test_signal(inst, rid, {"code": code, "outcome": outcome, **more})


# ---------- the receipt of a registration ----------

@needs_sandbox
def test_the_receipt_of_a_registration_says_what_is_new_and_loses_nothing(inst, run):
    test = sent(inst, run)
    told = ok(tools.register_signal(inst, run, {"trial_id": test["trial_id"], **CARD}))
    assert len(json.dumps(told)) < 1000 and not {"outcome", "measurements"} & set(told)
    assert (told["signal_id"], told["status"], told["duplicate_of"], told["most_similar"]) == ("sig-0001", "registered", None, None)
    assert told["not_compared_with"] == [] and told["trials_behind"] == {"trial_ids": 1, "trials": 1} and told["unseen"]["bars"] == HELD
    # what it leaves out is in the reply to that test, and on the card
    assert test["trial_id"] in told["card"] and "sig-0001" in told["card"]
    card = ok(tools.search_ledger(inst, run, {"id": "sig-0001"}))["item"]
    assert card["measurements"] == test["result"]["measurements"] and card["outcome"] == test["result"]["outcome"]
    # and a copy says which signal it is a copy of
    copy = ok(tools.register_signal(inst, run, {"trial_id": sent(inst, run)["trial_id"], **CARD}))
    assert copy["status"] == "duplicate" and copy["duplicate_of"] == copy["most_similar"]["signal_id"] == "sig-0001"


# ---------- the short reply of a test ----------

def subset(short, full) -> None:
    """Every figure of the short reply is that of the full one, under the same name, to four significant figures."""
    if isinstance(short, dict):
        for name, value in short.items():
            subset(value, full[name])
    elif isinstance(short, list):
        assert len(short) <= len(full)
        for value, whole in zip(short, full):
            subset(value, whole)
    elif isinstance(short, float):
        assert short == pytest.approx(full, rel=1e-3)
    else:
        assert short == full


@needs_sandbox
def test_a_short_reply_has_the_figures_of_the_full_one_and_the_record_keeps_everything(inst, run):
    full, short = sent(inst, run), sent(inst, run, short=True)
    a, b = ok(full), ok(short)
    subset(b, a)
    assert len(json.dumps(b)) < 0.45 * len(json.dumps(a))
    m = b["measurements"]
    assert len(m["rank_correlation_range_90"]) == len(m["baseline"]["partial_rank_correlation_range_90"]) == 2
    assert m["stability"]["periods_measured"] == 2 and m["high_low"]["mean_difference_range_90"] and len(m["delay"]["entered"]) == 4
    assert b["registration"] == a["registration"] and b["trials_counted"] == 1
    logged = [Ledger(inst.ledger_dir).find_trial(d["trial_id"]) for d in (full, short)]
    assert logged[0]["measurements"] == logged[1]["measurements"] and logged[1]["measurements"]["quintiles"]
    # a card registered from it is as whole as any other
    told = ok(tools.register_signal(inst, run, {"trial_id": short["trial_id"], **CARD}))
    assert Ledger(inst.ledger_dir).read_signal(told["signal_id"])["measurements"] == logged[0]["measurements"]
    refused = sent(inst, run, short="yes")
    assert refused["rejection"]["check"] == "input" and "short must be true or false" in refused["rejection"]["message"]


@needs_sandbox
def test_a_short_reply_says_when_there_are_too_few_windows_to_register(inst, run):
    now_and_then = "def signal(data):\n    s = data.series('AAA')\n    return s.where(np.arange(len(s)) % 40 == 0)\n"
    got = ok(sent(inst, run, now_and_then, short=True))
    assert got["registration"]["enough"] is False and got["registration"]["independent_windows"] < 30
    assert got["measurements"]["rank_correlation_range_90"] is None                 # too few bars for a range, and it says so


def standard(m: dict) -> dict:
    """The parts of the standard set that the short reply reads, beside the fuller reply."""
    return {"bars": 300, "usable_bars": 280, "independent_observations": 56.0, "rank_correlation": 0.123456, "rank_correlation_range_90": None,
            "baseline": {"partial_rank_correlation": 0.1, "partial_rank_correlation_range_90": [0.01, 0.2], "difference": 0.3},
            "stability": {"periods": [], "periods_measured": 4, "periods_same_sign": 3, "partial_periods_measured": 4,
                          "partial_periods_same_sign": 2},
            "registered": {"compared": 9, "partial_rank_correlation": 0.05, "could_not_recompute": ["sig-0007"],
                           "rank_correlations": [{"signal_id": f"sig-{i:04d}"} for i in range(9)]},
            "coverage": {"signal_non_finite": 0}, **m}


def test_the_short_reply_goes_by_the_claim_and_keeps_every_warning():
    rng = np.random.default_rng(4)
    prices, signal = market_of({f: 50 * np.exp(np.cumsum(rng.normal(0, 0.01, 300))) for f in ("AAA", "BBB")}), rng.normal(size=300)
    order, payoff = (reply(prices, signal, OutcomeSpec("forward_return", "AAA", 2, claim=c)) for c in ("order", "payoff"))
    short = in_short(standard(order))
    assert short["rank_correlation"] == 0.1235 and short["rank_correlation_range_90"] is None
    assert [set(r) for r in short["delay"]["entered"]] == [{"opens_waited", "rank_correlation"}] * 4
    assert short["registered"]["could_not_recompute"] == ["sig-0007"] and len(short["registered"]["rank_correlations"]) == 3
    assert "coverage" not in short and "smallest_effect" not in short
    paid = in_short(standard(payoff))
    assert paid["claim"] == "payoff" and "rank_correlation" not in paid and paid["high_low"]["mean_difference"]
    assert [set(r) for r in paid["delay"]["entered"]] == [{"opens_waited", "mean_difference"}] * 4
    # each of the warnings
    broken = in_short(standard({**order, "coverage": {"signal_non_finite": 2, "signal_missing": 5}}))
    assert broken["coverage"] == {"signal_non_finite": 2}
    fast = in_short(standard({**order, "delay": {**order["delay"], "needs_fast_action": True}}))
    assert fast["delay"]["needs_fast_action"] is True
    group = {k: v for k, v in standard({"delay": {"days": 9, "entered": []}, "without_largest_contributor":
                                        {"symbol": "AAA", "rank_correlation": 0.0, "rank_correlation_range_90": [-0.1, 0.1]}}).items()}
    assert in_short(group)["without_largest_contributor"]["symbol"] == "AAA" and "high_low" not in in_short(group)
    # a signal with one value has no sides, and no figures made from them
    flat = in_short(standard(reply(prices, np.ones(300), OutcomeSpec("forward_return", "AAA", 2))))
    assert flat["high_low"] is None and "delay" not in flat
