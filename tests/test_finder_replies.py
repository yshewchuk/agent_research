"""What test_signal and register_signal reply beside the full measurements: the receipt of a registration, the short
reply of a test, and what a signal adds beyond something named. On the made-up market of tests/agentkit.py, with one
made-up series beside it; the code runs in the sandbox."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from engine import tools
from engine.config import Instance
from engine.instance import init_instance
from engine.ledger import Ledger
from engine.outcomes import GroupSpec, OutcomeSpec
from engine.payoff import in_short
from engine.runs import end_run, start_run
from engine.sandbox import lockdown
from engine.storage import open_storage
from engine.tools import beyond
from engine.tools.common import Rejected
from tests.agentkit import planted_market
from tests.stores import set_config, write_store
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
    made = Instance(init_instance(tmp_path_factory.mktemp("replies") / "inst", "calibration"))
    bars, splits, dividends = planted_market()
    days = np.sort(bars["date"].unique())
    fear = pd.DataFrame({"ticker": "FEAR", "date": days, "known_date": days, "value": np.random.default_rng(3).normal(size=len(days))})
    write_store(made, "disguised", bars, splits, dividends, cap=int(days[399]), mapping={"SPY": "AAA", "QQQ": "BBB", "BIL": "CCC"},
                series=fear, finder_unseen_bars=None)
    set_config(made, "research", bootstrap_samples=100)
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
    assert copy["most_similar"]["shared_bars"] > 300 and copy["most_similar"]["share_of_this"] == copy["most_similar"]["share_of_other"] == 1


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
            "registered": {"compared": 9, "closest_same_outcome": {"signal_id": "sig-0008", "shared_bars": 4},
                           "partial_rank_correlation": 0.05, "partial_usable_bars": 4, "could_not_recompute": ["sig-0007"],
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
    assert short["registered"]["closest_same_outcome"] == {"signal_id": "sig-0008", "shared_bars": 4}
    assert short["registered"]["partial_usable_bars"] == 4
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


# ---------- what a signal adds beyond something named ----------

@needs_sandbox
def test_beyond_takes_out_what_is_named_beside_the_baseline_and_decides_nothing(inst, run):
    known = ok(tools.register_signal(inst, run, {"trial_id": sent(inst, run, RATIO % 60)["trial_id"], **CARD}))["signal_id"]
    formula = RATIO % 5
    plain, doc = sent(inst, run), sent(inst, run, beyond=["baseline", known, "FEAR", formula])
    a, b = ok(plain), ok(doc)
    block = b["measurements"].pop("beyond")
    assert b == a and doc["trials"] == 1                                     # one trial, and nothing else moved
    assert block["taken_out"] == ["baseline", known, "FEAR", "formula"] and "formula" not in block
    assert (block["periods_measured"], len(block["periods"])) == (2, 2) and len(block["partial_rank_correlation_range_90"]) == 2
    whole = a["measurements"]["baseline"]["partial_rank_correlation"]
    assert abs(block["partial_rank_correlation"]) < abs(whole) and block["usable_bars"] == a["measurements"]["usable_bars"] - 40
    # the figure is that of the values themselves: recomputed here from the same made-up prices
    trial = Ledger(inst.ledger_dir).find_trial(doc["trial_id"])
    assert trial["beyond"]["taken_out"] == block["taken_out"] and trial["beyond"]["formula"] == formula.strip()
    assert trial["beyond"]["lookahead"]["bars_differing"] == 0 and trial["lookahead"]["cutoffs"] and trial["trials"] == 1
    explored = ok(tools.explore(inst, run, {"code":
        "def explore(data):\n    r = np.log(data.series('AAA') / data.series('BBB'))\n"
        f"    return study.screen(data, ta.zscore(r, 20), {PAIR}, beyond={{'e': 'baseline', 'a': ta.zscore(r, 60), "
        "'b': ta.zscore(r, 5), 'c': data.ref('FEAR')})\n"}))["table"]
    row = dict(zip(explored["columns"], explored["rows"][0]))
    assert row["partial_rank_correlation"] == pytest.approx(trial["measurements"]["beyond"]["partial_rank_correlation"], abs=1e-9)
    assert row["bars"] == block["usable_bars"]
    # the short reply has it without the periods, and the card has it with the formula
    short = ok(sent(inst, run, beyond=[known], short=True))["measurements"]["beyond"]
    assert short["taken_out"] == ["baseline", known] and "periods" not in short and short["periods_measured"] == 2
    told = ok(tools.register_signal(inst, run, {"trial_id": doc["trial_id"], **CARD}))
    assert "beyond" not in json.dumps(told)
    assert Ledger(inst.ledger_dir).read_signal(told["signal_id"])["measurements"]["beyond"]["formula"] == formula.strip()


@needs_sandbox
def test_beyond_a_signal_that_says_the_same_leaves_nothing(inst, run):
    doc = ok(sent(inst, run, beyond=["def signal(data):\n    return 3 - ta.zscore(np.log(data.series('AAA') / data.series('BBB')), 20)\n"]))
    block = doc["measurements"]["beyond"]
    assert block["partial_rank_correlation"] is block["partial_rank_correlation_range_90"] is None and block["usable_bars"] > 300


@needs_sandbox
def test_the_second_formula_goes_through_the_checks_of_the_first(inst, run):
    peeks = sent(inst, run, beyond=["def signal(data):\n    return data.series('AAA').shift(-1)\n"])
    assert (peeks["status"], peeks["trials"], peeks["rejection"]["check"]) == ("rejected", 1, "look_ahead")
    assert peeks["rejection"]["message"].startswith("in the formula of beyond: look-ahead")
    logged = Ledger(inst.ledger_dir).find_trial(peeks["trial_id"])
    assert logged["beyond"]["lookahead"]["bars_differing"] > 0 and logged["lookahead"]["bars_differing"] == 0
    fails = sent(inst, run, beyond=["def signal(data):\n    return data.series('AAA') / nothing\n"])
    assert (fails["status"], fails["trials"]) == ("error", 1) and fails["error"]["message"].startswith("in the formula of beyond: ")
    # what the static check refuses never runs, and costs nothing
    later = sent(inst, run, beyond=[f"def signal(data):\n    return study.outcome(data, {PAIR})\n"])
    assert (later["status"], later["trials"], later["rejection"]["check"]) == ("rejected", 0, "static")
    assert later["rejection"]["message"].startswith("in the formula of beyond: ")


@pytest.mark.parametrize("given, check, said", [
    ([], "input", "a list of 1 to 3 texts"),
    ("FEAR", "input", "a list of 1 to 3 texts"),
    (["baseline"], "input", "names only the baseline"),
    (["VIX"], "input", "'VIX' is not a signal's id, a series list_universe offers"),
    ([RATIO % 5, RATIO % 9], "input", "beyond may hold one formula"),
    (["FEAR", "sig-0001", "sig-0002", "sig-0003"], "input", "at most 3"),
    (["sig-0999"], "signals", "there is no registered signal sig-0999")])
def test_what_beyond_refuses_before_anything_runs(inst, run, given, check, said):
    doc = sent(inst, run, beyond=given)
    assert (doc["status"], doc["trials"], doc["rejection"]["check"]) == ("rejected", 0, check) and said in doc["rejection"]["message"]


def test_what_a_group_can_be_taken_beyond():
    """Something with an order of the funds each day: not a series, nor a signal that ranks too few of them."""
    spec = GroupSpec(("AAA", "BBB", "CCC", "DDD", "EEE"), 5)
    ctx = SimpleNamespace(series_names=["FEAR"], record={})
    assert beyond.named(ctx, ["FEAR"], OutcomeSpec("forward_return", "AAA", 5)).record() == {"taken_out": ["baseline", "FEAR"]}
    with pytest.raises(ValueError, match="FEAR has one value a day for all funds, which ranks nothing"):
        beyond.named(ctx, ["FEAR"], spec)
    ranks = {fund: np.arange(3.0) for fund in ("ZZZ", "DDD", "CCC", "BBB", "AAA")}
    values = beyond._of_signal(ranks, "sig-0001", "sig-0001", None, spec)
    assert np.isfinite(values).all(axis=0).tolist() == [True, True, True, True, False]
    del ranks["DDD"]
    with pytest.raises(Rejected, match="ranks fewer than 4 of the outcome's funds"):
        beyond._of_signal(ranks, "sig-0001", "sig-0001", None, spec)
