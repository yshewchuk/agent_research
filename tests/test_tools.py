"""Runs, the finder's tools, the trial log and the ledger, end to end on synthetic stores.

The submitted code in these tests runs through the real runner, so they need Landlock and
seccomp; elsewhere they are skipped with the reason shown.

The tests that use the `run` fixture share one run and one ledger and build on each other in
file order (a signal is tested, then registered, then compared with), as a finder's run does.
"""
import json
import math
import random
import subprocess
from datetime import date

import numpy as np
import pandas as pd
import pytest

from engine import tools
from engine.config import Instance
from engine.instance import init_instance
from engine.ledger import Ledger
from engine.lookahead import choose_cutoffs, registration_bands, test_bands
from engine.payoff import ADDED
from engine.runner import JobResult, Runner, RunnerError
from engine.runs import RunError, end_run, list_runs, open_run, start_run
from engine.sandbox import lockdown
from engine.storage import open_storage
from engine.tools import ToolError
from engine.tools import exploring as exploring_module
from engine.tools import signals as signals_module
from engine.tools.common import Inputs, trials_counted
from engine.tools.kept_values import FOLDER
from tests import handcalc
from tests.agentkit import ledger_rows
from tests.stores import set_config, write_store
from tests.synth import bars_frame, dividends_frame, splits_frame, trading_days

SUPPORT = lockdown.support()
pytestmark = pytest.mark.skipif(
    not SUPPORT["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(SUPPORT["missing"]))

NAN = float("nan")
FIRST_DAY = 5000
STORED, CAPPED = 90, 70                 # bars in the store, and bars at or before the cap
CAP_DAY = FIRST_DAY + CAPPED - 1
DIVIDEND_BAR, DIVIDEND = 30, 0.6
BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED = 200, 20240229


def _prices():
    """Two funds' closes, opens and volumes as plain lists, from the standard library's generator."""
    rng = random.Random(7)
    out = {}
    for name, start in (("AAA", 40.0), ("BBB", 25.0)):
        close, opens, volume = [start], [start * 0.999], [1_000_000.0]
        for _ in range(STORED - 1):
            opens.append(close[-1] * (1 + rng.gauss(0, 0.004)))
            close.append(close[-1] * (1 + rng.gauss(0.0005, 0.012)))
            volume.append(1_000_000.0 * (1 + abs(rng.gauss(0, 0.3))))
        out[name] = {"close": close, "open": opens, "volume": volume}
    return out


PRICES = _prices()


def _frames(calendar: bool):
    bars = bars_frame({s: np.array(p["close"]) for s, p in PRICES.items()}, calendar=calendar,
                      opens={s: np.array(p["open"]) for s, p in PRICES.items()},
                      volumes={s: np.array(p["volume"]) for s, p in PRICES.items()})
    days = trading_days(STORED) if calendar else list(range(FIRST_DAY, FIRST_DAY + STORED))
    return bars, splits_frame(), dividends_frame([("AAA", days[DIVIDEND_BAR], DIVIDEND)]), days


@pytest.fixture(scope="module")
def cal(tmp_path_factory) -> Instance:
    """A calibration instance with a disguised store of 90 bars, capped at bar 70."""
    inst = Instance(init_instance(tmp_path_factory.mktemp("calibration") / "inst", "calibration"))
    bars, splits, dividends, _days = _frames(calendar=False)
    write_store(inst, "disguised", bars, splits, dividends, cap=CAP_DAY, mapping={"SPY": "AAA", "BIL": "BBB"})
    set_config(inst, "research", bootstrap_samples=BOOTSTRAP_SAMPLES, bootstrap_seed=BOOTSTRAP_SEED)
    return inst


@pytest.fixture(scope="module")
def run(cal) -> str:
    return start_run(cal, open_storage(cal), "finder", "disguised")["id"]


def log(inst, run_id):
    return Ledger(inst.ledger_dir).trials(run_id)


def commits(inst) -> int:
    return Ledger(inst.ledger_dir).commit_count()


OUTCOME = {"kind": "forward_return", "symbol": "AAA", "horizon": 3}

SOUND = """\
def signal(data):
    a = data.series('AAA')
    b = data.series('BBB')
    s = (a / a.shift(5) - 1) - (b / b.shift(5) - 1)
    return s, {'mean': float(s.mean()), 'last': float(s.iloc[-1])}
"""


# ---------- the run and what it may see ----------

def test_run_start_takes_the_cap_from_the_store_and_materialises_one_capped_working_copy(cal, run):
    record = Ledger(cal.ledger_dir).read_run(run)
    assert record["cap"] == CAP_DAY and record["store"] == "disguised" and record["store_kind"] == "disguised"
    assert record["status"] == "open" and record["role"] == "finder" and record["day_range"] == [FIRST_DAY, FIRST_DAY + STORED - 1]
    assert record["rows"] == {"bars_daily": 2 * CAPPED, "splits": 0, "dividends": 1}
    copies = [p for p in cal.cache_dir.iterdir() if p.name.startswith("workingcopy-")]
    assert [p.name for p in copies] == [record["working_copy"]]
    assert [r["id"] for r in list_runs(cal)] == [run]
    with pytest.raises(RunError, match="role must be one of: finder, developer, evaluator"):
        start_run(cal, open_storage(cal), "unknown", "disguised")
    with pytest.raises(RunError, match="store.json"):
        start_run(cal, open_storage(cal), "finder", "noise")          # no such store was built


def test_list_universe_says_what_the_store_is_and_what_is_allowed(cal, run):
    doc = tools.list_universe(cal, run)
    assert doc["status"] == "ok" and doc["trials"] == 0 and doc["tool"] == "list_universe" and doc["run"] == run
    r = doc["result"]
    assert r["store_kind"] == "disguised" and "disguised" in r["store_note"] and "made-up names" in r["store_note"]
    assert r["cap"] == CAP_DAY
    assert r["symbols"] == [
        {"symbol": "AAA", "tradeable": True, "first_day": FIRST_DAY, "last_day": CAP_DAY, "bars": CAPPED},
        {"symbol": "BBB", "tradeable": False, "first_day": FIRST_DAY, "last_day": CAP_DAY, "bars": CAPPED}]
    assert r["days"] == {"first": FIRST_DAY, "last": CAP_DAY, "count": CAPPED, "labels": "day numbers"}
    assert not any(set(f) - {"field", "what"} for f in r["fields"])                # every field has values here
    assert [f["field"] for f in r["fields"]] == ["open", "high", "low", "close", "vwap", "volume", "raw_open",
                                                 "raw_high", "raw_low", "raw_close", "raw_volume", "dividend"]
    assert [k["kind"] for k in r["outcome_menu"]["kinds"]] == ["forward_return", "forward_relative_return",
                                                               "forward_volatility", "forward_downside_volatility", "forward_volume",
                                                               "forward_group_return"]
    assert r["outcome_menu"]["horizon"] == {"min": 1, "max": 20, "unit": "bars"}
    assert r["limits"]["explore"] == {"max_cells": 400, "max_text_length": 40}
    assert r["limits"]["session"] == {"tool_calls": 400, "trials": 300, "minutes": 90.0, "turns": 150,
                                      "note": r["limits"]["session"]["note"]}
    assert r["limits"]["study"]["comparisons_per_call"] == 2000 and r["limits"]["signals_per_code"] == 10
    assert r["limits"]["register_signal"]["max_sources"] == 20 and "uses up no tool call" in r["counting"]
    assert r["limits"]["chart"] == {"max_series": 6} and r["limits"]["test_signal"]["max_free_form_values"] == 20 and r["limits"]["test_signal"]["max_beyond"] == 3
    assert "sma(s, n)" in r["interface"]["ta"]["averages and lines"] and r["interface"]["imports_allowed"][0] == "numpy"
    # nothing real leaks: no real ticker from the instance's universe, no mapping
    text = json.dumps(doc)
    assert "SPY" not in text and "BIL" not in text and "mapping" not in text


def test_submitted_code_sees_nothing_after_the_cap(cal, run):
    code = ("def explore(data):\n"
            "    return {'bars': len(data.days), 'last_day': int(data.days[-1]), 'now': int(data.now),\n"
            "            'kind': data.store_kind, 'last_close': data.price('AAA')}\n")
    doc = tools.explore(cal, run, {"code": code})
    assert doc["status"] == "ok" and doc["trials"] == 1
    table = doc["result"]["table"]
    got = dict(zip(table["index"], [row[0] for row in table["rows"]]))
    assert got["bars"] == CAPPED and got["last_day"] == CAP_DAY and got["now"] == CAP_DAY and got["kind"] == "disguised"
    assert got["last_close"] != pytest.approx(PRICES["AAA"]["close"][-1])       # the store's last bar is past the cap


# ---------- test_signal: a sound signal against a hand calculation ----------

def total_return_index(close: list[float], dividend: list[float]) -> list[float]:
    """Adjusted close by hand: starts at the first close; each bar multiplies by
    (close + dividend) / previous close."""
    adjusted = [close[0]]
    for t in range(1, len(close)):
        adjusted.append(adjusted[-1] * (close[t] + dividend[t]) / close[t - 1])
    return adjusted


def hand_series():
    """Signal, outcome and baseline for SOUND and OUTCOME, bar by bar, from the capped prices."""
    n = CAPPED
    close_a, open_a = PRICES["AAA"]["close"][:n], PRICES["AAA"]["open"][:n]
    close_b = PRICES["BBB"]["close"][:n]                       # BBB pays nothing: adjusted = as traded
    dividend = [DIVIDEND if t == DIVIDEND_BAR else 0.0 for t in range(n)]
    adj_close = total_return_index(close_a, dividend)
    # an open is carried over from the previous close, with the dividend a holder at that open
    # has also received; the bar's own close is not in it
    adj_open = [open_a[0]] + [(open_a[t] + dividend[t]) * adj_close[t - 1] / close_a[t - 1] for t in range(1, n)]
    signal = [NAN if t < 5 else (adj_close[t] / adj_close[t - 5] - 1) - (close_b[t] / close_b[t - 5] - 1)
              for t in range(n)]
    # forward return over 3 bars: open of bar t+1 to open of bar t+4; none once t+4 passes the cap
    outcome = [adj_open[t + 4] / adj_open[t + 1] - 1 if t + 4 <= n - 1 else NAN for t in range(n)]
    # baseline for a return outcome: the trailing return over the same 3 bars
    baseline = [NAN if t < 3 else adj_close[t] / adj_close[t - 3] - 1 for t in range(n)]
    return signal, outcome, baseline


def test_sound_signal_passes_and_every_measurement_matches_the_hand_calculation(cal, run):
    before = commits(cal)
    doc = tools.test_signal(cal, run, {"code": SOUND, "outcome": OUTCOME, "note": "relative five-bar momentum"})
    assert doc["status"] == "ok", doc
    assert doc["trials"] == 3 and doc["result"]["trials_counted"] == 3          # 1 + two free-form values
    assert doc["result"]["outcome"] == OUTCOME and doc["result"]["bars"] == CAPPED
    assert doc["result"]["baseline"] == "trailing return over the horizon"

    signal, outcome, baseline = hand_series()
    labels = list(range(FIRST_DAY, FIRST_DAY + CAPPED))
    want = handcalc.expected_measurements(signal, outcome, baseline, labels, False, 3, BOOTSTRAP_SEED, BOOTSTRAP_SAMPLES)
    want["registered"]["could_not_recompute"] = []
    got = doc["result"]["measurements"]
    assert set(got) - set(want) == {*ADDED, "move_size"}                        # the fuller reply (tests/test_payoff.py)
    handcalc.assert_same({k: got[k] for k in want}, want)

    # a few of them spelled out: 5 bars have no signal yet, the last 4 have no outcome
    assert got["usable_bars"] == CAPPED - 5 - 4 == 61 and got["independent_observations"] == pytest.approx(61 / 3)
    assert got["coverage"] == {"first_usable_bar": FIRST_DAY + 5, "signal_missing": 5, "signal_non_finite": 0,
                               "outcome_missing": 4}
    assert got["bootstrap"] == {"samples": BOOTSTRAP_SAMPLES, "block_length": 10}
    assert got["quintiles"]["counts"] == [13, 12, 12, 12, 12] and got["stability"]["period"] == "250-bar block"
    assert got["baseline"]["usable_bars"] == 61
    low, high = got["rank_correlation_range_90"]
    assert low < got["rank_correlation"] < high

    # the free-form result is the function's own, and matches the same hand numbers
    finite = [v for v in signal if not math.isnan(v)]
    assert doc["result"]["free_form"] == {"mean": pytest.approx(sum(finite) / len(finite), rel=1e-9),
                                          "last": pytest.approx(signal[-1], rel=1e-9)}

    # signal values never come back: no list in the reply is anywhere near one value per bar
    def longest(obj):
        if isinstance(obj, list):
            return max([len(obj)] + [longest(v) for v in obj])
        if isinstance(obj, dict):
            return max([0] + [longest(v) for v in obj.values()])
        return 0
    assert longest(doc) <= 5
    assert commits(cal) == before + 1

    entry = log(cal, run)[-1]
    assert entry["id"] == doc["trial_id"] and entry["tool"] == "test_signal" and entry["status"] == "ok"
    assert entry["trials"] == 3 and entry["outcome"] == OUTCOME and entry["role"] == "finder"
    assert entry["store"] == "disguised" and entry["cap"] == CAP_DAY and entry["signal_id"] is None
    handcalc.assert_same({k: entry["measurements"][k] for k in want}, want)
    assert Ledger(cal.ledger_dir).read_code(entry["code_sha256"]) == SOUND
    # the look-ahead seed is recorded in the log and never shown to the caller
    seed = entry["lookahead"]["seed"]
    assert isinstance(seed, int) and entry["lookahead"]["cutoffs"] == choose_cutoffs(CAPPED, seed)
    assert len(entry["lookahead"]["cutoffs"]) == 6               # one per band of the history, and bar 68
    assert str(seed) not in json.dumps(doc) and "cutoffs" not in json.dumps(doc)


# ---------- test_signal: planted flaws ----------

PLANTED = {
    "next day's close": ("look_ahead", "def signal(data):\n    s = data.series('AAA')\n    return s.shift(-1) / s - 1\n"),
    "whole-sample standardising": ("look_ahead", "def signal(data):\n    s = data.series('AAA')\n    return (s - s.mean()) / s.std()\n"),
    "next bar by position": ("look_ahead", "def signal(data):\n    s = data.series('AAA')\n    v = s.to_numpy()\n"
                                           "    return pd.Series([v[min(i + 1, len(v) - 1)] for i in range(len(v))], index=s.index)\n"),
    "non-deterministic": ("look_ahead", "def signal(data):\n    s = data.series('AAA')\n"
                                        "    return s + pd.Series(np.random.default_rng().normal(size=len(s)), index=s.index)\n"),
    "a calendar date": ("static", "def signal(data):\n    s = data.series('AAA')\n    return s.where(s.index > pd.Timestamp('2020-03-16'))\n"),
    "a year": ("static", "def signal(data):\n    s = data.series('AAA')\n\n    return s * (s.index.year == 2020)\n"),
    "a day number of this store": ("static", f"def signal(data):\n    s = data.series('AAA')\n    return s.where(s.index > {FIRST_DAY + 40})\n"),
    "an import outside the allow-list": ("static", "import os\n\ndef signal(data):\n    return data.series('AAA')\n"),
}


@pytest.mark.parametrize("name", list(PLANTED))
def test_planted_signals_are_rejected_logged_and_counted_only_if_the_code_ran(cal, run, name):
    check, code = PLANTED[name]
    # the static check refuses before anything runs; the look-ahead test has to run the code to refuse it
    counted = 1 if check == "look_ahead" else 0
    totals = Ledger(cal.ledger_dir).run_totals(run)
    doc = tools.test_signal(cal, run, {"code": code, "outcome": OUTCOME})
    assert doc["status"] == "rejected" and doc["trials"] == counted and "result" not in doc, doc
    assert doc["rejection"]["check"] == check
    message = doc["rejection"]["message"]
    if check == "look_ahead":
        assert message.startswith("look-ahead or non-determinism detected: the output for ")
        assert "measurements" not in doc and "correlation" not in message
    else:
        assert message.startswith("rejected by the static check: line ")
        assert doc["rejection"]["problems"][0]["line"] in (1, 3, 4)
    entry = log(cal, run)[-1]
    assert entry["id"] == doc["trial_id"] and entry["status"] == "rejected" and entry["trials"] == counted
    assert entry["code_ran"] is (check == "look_ahead")
    assert entry["rejection"]["check"] == check and entry["measurements"] is None
    assert Ledger(cal.ledger_dir).read_code(entry["code_sha256"]) == code          # rejected code is kept too
    after = Ledger(cal.ledger_dir).run_totals(run)
    # refused before anything ran, for how it was written: no tool call used up. Rejected after a run: one
    assert after["calls"] == totals["calls"] + (check == "look_ahead")
    assert entry.get("uses_call", True) is (check == "look_ahead") and after["trials"] == totals["trials"] + counted
    assert doc["run_totals"] == {"calls": after["calls"], "trials": after["trials"]}


def test_calendar_date_rejection_names_the_line(cal, run):
    doc = tools.test_signal(cal, run, {"code": PLANTED["a calendar date"][1], "outcome": OUTCOME})
    problem = doc["rejection"]["problems"][0]
    assert problem["line"] == 3 and problem["rule"] == "fixed_date" and "line 3" in doc["rejection"]["message"]


def test_more_than_twenty_free_form_values_is_refused_and_twenty_counts_twenty_one(cal, run):
    def code(k):
        return f"def signal(data):\n    return ta.sma(data.series('AAA'), 4), {{'v%d' % i: i for i in range({k})}}\n"
    doc = tools.test_signal(cal, run, {"code": code(21), "outcome": OUTCOME})
    # refused, but the code ran (and chose how many values to send back), so it counts one trial
    assert doc["status"] == "rejected" and doc["trials"] == 1 and doc["rejection"]["check"] == "free_form"
    assert "21 values" in doc["rejection"]["message"] and "at most 20" in doc["rejection"]["message"]
    assert log(cal, run)[-1]["status"] == "rejected" and log(cal, run)[-1]["trials"] == 1
    assert "free_form" not in log(cal, run)[-1] and "result" not in doc            # none of the values is kept
    doc = tools.test_signal(cal, run, {"code": code(20), "outcome": OUTCOME})
    assert doc["status"] == "ok" and doc["trials"] == 21 and len(doc["result"]["free_form"]) == 20
    assert log(cal, run)[-1]["trials"] == 21


def test_failed_calls_count_a_trial_and_malformed_calls_are_logged_with_none(cal, run):
    ledger = Ledger(cal.ledger_dir)
    start = ledger.run_totals(run)
    failing = "def signal(data):\n    s = data.series('AAA')\n    return s / (1 // 0)\n"
    doc = tools.test_signal(cal, run, {"code": failing, "outcome": OUTCOME})
    assert doc["status"] == "error" and doc["trials"] == 1                 # the code ran, so the failure is not free
    assert doc["error"] == {"type": "ZeroDivisionError", "message": doc["error"]["message"], "line": 3}
    assert log(cal, run)[-1]["status"] == "error" and log(cal, run)[-1]["error"]["line"] == 3
    assert log(cal, run)[-1]["trials"] == 1 and log(cal, run)[-1]["code_ran"] is True

    fits = tools.explore(cal, run, {"code": "def explore(data):\n    return data.frame(bars=41).T\n"})     # 2 x 41 cells
    assert fits["status"] == "ok" and fits["trials"] == 1 and len(fits["result"]["table"]["columns"]) == 41
    too_big = tools.explore(cal, run, {"code": "def explore(data):\n    return pd.DataFrame(np.zeros((41, 20)))\n"})
    assert too_big["status"] == "error" and "820 cells" in too_big["error"]["message"] and too_big["trials"] == 1

    bad = [
        ("test_signal", {"code": SOUND}),                                                  # no outcome
        ("test_signal", {"code": SOUND, "outcome": {"kind": "forward_return", "symbol": "AAA", "horizon": 21}}),
        ("test_signal", {"code": SOUND, "outcome": {"kind": "next_close", "symbol": "AAA", "horizon": 2}}),
        ("test_signal", {"outcome": OUTCOME}),                                             # no code
        ("test_signal", {"code": SOUND, "outcome": OUTCOME, "measurements": {"rank_correlation": 0.9}}),
        ("explore", {"code": 5}),
        ("explore", ["not", "an", "object"]),
        ("chart", {"series": [{"symbol": "AAA"}], "code": "def chart(data):\n    return {}\n"}),
        ("chart", {"series": [{"symbol": "ZZZ"}]}),
        ("chart", {"series": [{"symbol": "AAA"}] * 7}),
        ("register_signal", {"trial_id": "nope", "title": "t", "predicts": "p", "reason": "r"}),
        ("report_nothing_found", {"summary": "s"}),
        ("list_universe", {"extra": 1}),
    ]
    for name, args in bad:
        doc = tools.call_tool(cal, run, name, args)
        assert doc["status"] == "rejected" and doc["trials"] == 0, (name, args, doc)
        entry = log(cal, run)[-1]
        assert entry["tool"] == name and entry["status"] == "rejected" and entry["trials"] == 0
        assert entry["code_ran"] is False and entry["rejection"]["check"] in ("input", "trial")
    end = ledger.run_totals(run)
    # 1 failing signal + 2 explores (one fine, one too big), one trial each; the malformed calls count nothing, but
    # the one that names no trial of the ledger uses up a call
    assert end["calls"] == start["calls"] + 3 + 1 and end["trials"] == start["trials"] + 3
    with pytest.raises(ToolError):
        tools.call_tool(cal, run, "run_holdout", {})
    with pytest.raises(RunError):
        tools.call_tool(cal, "run-19990101T000000Z-ffffff", "list_universe", {})


def test_one_rejection_names_every_missing_or_invalid_field(cal, run):
    def problems(name, args):
        doc = tools.call_tool(cal, run, name, args)
        assert doc["status"] == "rejected" and doc["rejection"]["check"] == "input" and doc["trials"] == 0, doc
        listed = [p["message"] for p in doc["rejection"]["problems"]]
        message = doc["rejection"]["message"]
        if len(listed) == 1:
            assert message == listed[0]
        else:
            assert message.startswith(f"{len(listed)} problems with the input: (1) ")
            assert all(f"({i}) {m}" in message for i, m in enumerate(listed, 1))
        assert log(cal, run)[-1]["rejection"] == doc["rejection"]
        return listed

    # everything missing at once, not one field per call
    assert problems("report_nothing_found", {}) == [
        "summary is required and must be text", "reasons is required and must be text"]
    assert problems("report_nothing_found", {"summary": "s", "tried": ["a", "list"], "extra": 1}) == [
        "unknown input field(s): extra; this tool takes: summary, reasons, tried",
        "reasons is required and must be text", "tried is optional, and must be text when given"]
    assert problems("report_nothing_found", {"summary": "s" * 121, "reasons": "r", "tried": "t"}) == [
        "summary is longer than 120 characters"]
    assert problems("register_signal", {"title": 5, "sources": "one text", "notes": 7}) == [
        "trial_id is required and must be text", "title is required and must be text",
        "predicts is required and must be text", "reason is required and must be text",
        "notes is optional, and must be text when given",
        "sources must be a list of at most 20 texts of at most 300 characters"]
    # test_signal: the code and every part of the outcome
    assert problems("test_signal", {}) == [
        'outcome is required: an object such as {"kind": "forward_return", "symbol": "...", "horizon": 5}',
        "code is required: the text of a Python function named signal(data)"]
    listed = problems("test_signal", {"code": "", "note": 3, "outcome": {"kind": "next_close", "symbol": "ZZZ",
                                                                        "horizon": 99, "when": "soon"}})
    assert listed[0] == "note is optional, and must be text when given" and listed[2].startswith("code is required")
    for part in ("outcome.kind must be one of: forward_return", "outcome.horizon must be a whole number of bars from 1 to 20",
                 "outcome.symbol must be one of the symbols from list_universe", "outcome has unknown field(s): when"):
        assert part in listed[1]
    assert problems("test_signal", {"code": SOUND, "outcome": {"kind": "forward_relative_return", "symbol": "AAA",
                                                               "horizon": 0, "symbol_b": "AAA"}}) == [
        "outcome.horizon must be a whole number of bars from 1 to 20; "
        "forward_relative_return needs outcome.symbol_b: a second, different symbol"]
    # chart: the options and the series together
    assert problems("chart", {"series": [{"symbol": "ZZZ"}], "rebase": "yes", "log": 1, "bars": 1, "title": "t" * 81,
                              "ratio": [0, 0]}) == [
        "rebase must be true or false", "log must be true or false", "title is longer than 80 characters",
        "bars must be a whole number of at least 2",
        "ratio must be true (first series over second) or the positions of two different series, counted from 0, "
        "such as [0, 1]",
        "unknown symbol 'ZZZ'; list_universe gives the symbols"]
    assert problems("chart", {"series": [{"symbol": "low"}]}) == [
        'low is a field, not a fund; send {"symbol": "<fund>", "field": "low"}']
    assert problems("chart", {"series": [{"symbol": "AAA"}], "ratio": True}) == [
        "ratio must be true (first series over second) or the positions of two different series, counted from 0, "
        "such as [0, 1]; there is 1 series"]
    assert problems("chart", {"rebase": True}) == [
        "give either series (symbol and field pairs) or code (a chart(data) function), not both"]
    assert problems("explore", {"code": "x" * 50_001, "more": 1, "other": 2}) == [
        "unknown input field(s): more, other; this tool takes: code", "code is longer than 50000 bytes"]
    assert problems("list_universe", {"a": 1}) == ["unknown input field(s): a; this tool takes: no input"]
    assert problems("search_ledger", {"query": 5, "limit": 3}) == [
        "unknown input field(s): limit; this tool takes: group, fund, outcome_kind, query, after, id",
        "query is optional, and must be text when given"]


def test_a_field_asked_for_as_a_fund_is_answered_with_the_right_call(cal, run):
    code = "def signal(data):\n    return ta.atr(data.series('high'), data.series('low'), data.series('close'), 5)\n"
    said = "high is one of data.fields, not a fund; write data.series({}, \"high\")"
    for outcome, fund in ((OUTCOME, '"AAA"'), ({"kind": "forward_relative_return", "symbol": "AAA", "symbol_b": "BBB", "horizon": 3}, '"<fund>"')):
        doc = tools.test_signal(cal, run, {"code": code, "outcome": outcome})
        assert doc["status"] == "error" and said.format(fund) in doc["error"]["message"] and doc["error"]["line"] == 2
    doc = tools.explore(cal, run, {"code": "def explore(data):\n    return data.price('close')\n"})
    assert 'write data.price("<fund>", "close")' in doc["error"]["message"]


def test_a_blank_optional_text_field_is_the_same_as_leaving_it_out():
    """An optional text that is empty or only spaces is absent, not an error; a required one
    that is blank is still a problem, and so is an optional one that is not text."""
    for blank in ("", "   ", "\n\t ", None):
        inp = Inputs({"note": blank, "title": blank}, "note", "title")
        assert inp.text("note", 500, required=False) is None and inp.problems == []
        assert inp.text("title", 80) is None and inp.problems == ["title is required and must be text"]
    absent = Inputs({}, "note")
    assert absent.text("note", 500, required=False) is None and absent.problems == []
    for wrong in (0, False, ["text"], {"a": 1}, 1.5):
        inp = Inputs({"note": wrong}, "note")
        assert inp.text("note", 500, required=False) is None
        assert inp.problems == ["note is optional, and must be text when given"]
    kept = Inputs({"note": "  kept  ", "long": " " + "x" * 11}, "note", "long")
    assert kept.text("note", 500, required=False) == "kept" and kept.text("long", 10, required=False) is None
    assert kept.problems == ["long is longer than 10 characters"]


# ---------- chart ----------

def read_png(path):
    from matplotlib.image import imread
    return imread(path)


def pixels_near(image, colour: str) -> int:
    rgb = np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0
    return int((np.abs(image[:, :, :3] - rgb).max(axis=2) < 0.02).sum())


def test_chart_of_two_named_series_is_a_real_picture(cal, run):
    doc = tools.chart(cal, run, {"series": [{"symbol": "AAA"}, {"symbol": "BBB", "field": "raw_close"}],
                                 "rebase": True, "title": "Two funds"})
    assert doc["status"] == "ok" and doc["trials"] == 1, doc
    r = doc["result"]
    path = cal.reports_dir / "runs" / run / "charts" / "chart-0001.png"
    assert r["path"] == str(path) and path.is_file()
    assert [s["name"] for s in r["series"]] == ["AAA close", "BBB raw_close"]
    assert all(s == {"name": s["name"], "points": CAPPED, "first_day": FIRST_DAY, "last_day": CAP_DAY} for s in r["series"])
    image = read_png(path)
    assert image.shape[:2] == (r["height"], r["width"]) and 900 <= r["width"] <= 2000 and 500 <= r["height"] <= 1400
    ink = (image[:, :, :3].min(axis=2) < 0.97).mean()
    assert 0.005 < ink < 0.5                                         # neither blank nor a filled block
    assert len(np.unique(image.reshape(-1, image.shape[2]), axis=0)) > 50
    assert pixels_near(image, "#257de0") > 300 and pixels_near(image, "#f47230") > 300     # both lines are drawn
    assert log(cal, run)[-1]["chart"] == f"runs/{run}/charts/chart-0001.png" and log(cal, run)[-1]["trials"] == 1


def test_chart_from_submitted_code_with_log_axis_and_ratio_panel(cal, run):
    code = ("def chart(data):\n"
            "    a, b = data.series('AAA'), data.series('BBB')\n"
            "    return {'fund A': a, 'fund B': b, 'A 10-bar mean': ta.sma(a, 10)}\n")
    plain = tools.chart(cal, run, {"code": code})
    both = tools.chart(cal, run, {"code": code, "log": True, "ratio": [0, 1], "bars": 40})
    assert plain["status"] == "ok" and both["status"] == "ok", (plain, both)
    assert [s["name"] for s in both["result"]["series"]] == ["fund A", "fund B", "A 10-bar mean"]
    assert both["result"]["series"][0]["points"] == 40 and both["result"]["series"][0]["first_day"] == CAP_DAY - 39
    assert plain["result"]["series"][2]["points"] == CAPPED - 9
    assert both["result"]["height"] > plain["result"]["height"]                  # the ratio panel adds height
    assert both["result"]["path"] != plain["result"]["path"]
    for doc in (plain, both):
        image = read_png(doc["result"]["path"])
        assert pixels_near(image, "#00b894") > 100                               # the third series
    bad = tools.chart(cal, run, {"code": "def chart(data):\n    return {'x': data.series('AAA')[::-1].reset_index(drop=True)}\n"})
    assert bad["status"] == "error" and bad["trials"] == 1                           # the code ran
    static = tools.chart(cal, run, {"code": "def chart(data):\n    return {'x': data.series('AAA')['2021-01-01':]}\n"})
    assert static["status"] == "rejected" and static["rejection"]["check"] == "static" and static["trials"] == 0


# ---------- register_signal, duplicates, the two counts ----------

def test_register_signal_copies_the_trial_and_refuses_anything_else(cal, run):
    ledger = Ledger(cal.ledger_dir)
    passing = next(t for t in log(cal, run) if t["tool"] == "test_signal" and t["status"] == "ok" and t["trials"] == 3)
    rejected = next(t for t in log(cal, run) if t["tool"] == "test_signal" and t["status"] == "rejected")
    card_input = {"title": "Relative five-bar momentum", "predicts": "AAA's return over the next three bars",
                  "reason": "slow diffusion of information between related funds", "sources": ["a textbook"],
                  "notes": "weak"}

    # a rejected trial, an explore trial and a trial of another run are all refused, and logged
    refused = tools.register_signal(cal, run, dict(card_input, trial_id=rejected["id"]))
    assert refused["status"] == "rejected" and "did not pass" in refused["rejection"]["message"]
    an_explore = next(t for t in log(cal, run) if t["tool"] == "explore" and t["status"] == "ok")
    assert tools.register_signal(cal, run, dict(card_input, trial_id=an_explore["id"]))["status"] == "rejected"
    other = start_run(cal, open_storage(cal), "finder", "disguised")["id"]
    try:
        from_other = tools.register_signal(cal, other, dict(card_input, trial_id=passing["id"]))
        assert from_other["status"] == "rejected" and "another run" in from_other["rejection"]["message"]
        assert log(cal, other)[-1]["tool"] == "register_signal" and log(cal, other)[-1]["status"] == "rejected"
        # the caller cannot supply measurements
        cheat = tools.register_signal(cal, run, dict(card_input, trial_id=passing["id"], measurements={"rank_correlation": 0.9}))
        assert cheat["status"] == "rejected" and "unknown input" in cheat["rejection"]["message"]
        assert ledger.signals() == []

        ancestry_expected = [t["id"] for t in log(cal, run)]
        before = commits(cal)
        doc = tools.register_signal(cal, run, dict(card_input, trial_id=passing["id"]))
        assert doc["status"] == "ok" and doc["trials"] == 0, doc
        assert commits(cal) == before + 2                                       # the card, then the log line
        r = doc["result"]
        assert r["signal_id"] == "sig-0001" and r["status"] == "registered" and r["duplicate_of"] is None
        assert r["seen_through"] == CAP_DAY and "measurements" not in r and passing["id"] in r["card"]
        card = ledger.read_signal("sig-0001")
        assert card["measurements"] == passing["measurements"] and card["outcome"] == OUTCOME
        assert card["free_form"] == passing["free_form"] and card["seen_through"] == CAP_DAY
        assert card["ancestry"] == ancestry_expected and card["trial_id"] == passing["id"] and card["run"] == run
        assert card["title"] == card_input["title"] and card["sources"] == ["a textbook"] and card["store"] == "disguised"
        assert (cal.ledger_dir / "signals" / "sig-0001" / "code.py").read_text() == SOUND
        entry = log(cal, run)[-1]
        assert entry["signal_id"] == "sig-0001" and entry["tool"] == "register_signal"
        # the look-ahead test was repeated with the denser cut-offs: logged, never shown
        again_test = entry["lookahead"]
        assert again_test["cutoffs"] == choose_cutoffs(CAPPED, again_test["seed"], registration_bands())
        assert len(again_test["cutoffs"]) >= 16 and again_test["bars_differing"] == 0
        assert again_test["seed"] != passing["lookahead"]["seed"]              # a fresh seed
        assert str(again_test["seed"]) not in json.dumps(doc) and "cutoffs" not in json.dumps(doc)
        assert entry["code_sha256"] == passing["code_sha256"] and entry["registered_from"] == passing["id"]

        # trials behind the signal: the counted trials of its ancestry
        behind = ledger.trials_behind_signal("sig-0001")
        assert behind["trial_ids"] == ancestry_expected and behind["missing"] == []
        assert behind["trials"] == sum(t["trials"] for t in log(cal, run) if t["id"] in ancestry_expected) > 3
        assert r["trials_behind"] == {"trial_ids": len(ancestry_expected), "trials": behind["trials"]}

        again = tools.register_signal(cal, run, dict(card_input, trial_id=passing["id"]))
        assert again["status"] == "rejected" and "already registered as sig-0001" in again["rejection"]["message"]

        # the index has one line per signal
        assert ledger.index() == [{"signal_id": "sig-0001", "status": "registered", "title": card_input["title"],
                                   "store": "disguised", "outcome": OUTCOME, "seen_through": CAP_DAY, "run": run,
                                   "duplicate_of": None}]
    finally:
        end_run(cal, other)


def test_a_finder_corrects_its_own_card_and_nothing_measured_changes(cal, run):
    ledger, folder = Ledger(cal.ledger_dir), cal.ledger_dir / "signals" / "sig-0001"
    before, text = ledger.read_signal("sig-0001"), (folder / "card.json").read_bytes()
    doc = tools.correct_signal(cal, run, {"signal_id": "sig-0001", "correction": "It is about three bars, not five."})
    assert doc["status"] == "ok" and doc["trials"] == 0 and doc["result"] == {"signal_id": "sig-0001", "corrections": 1}, doc
    assert log(cal, run)[-1]["tool"] == "correct_signal" and log(cal, run)[-1]["signal_id"] is None
    card = ledger.read_signal("sig-0001")
    assert [c["text"] for c in card.pop("corrections")] == ["It is about three bars, not five."] and card == before
    assert (folder / "card.json").read_bytes() == text

    other = start_run(cal, open_storage(cal), "finder", "disguised")["id"]
    try:
        # whoever reads the card sees the first text and the correction; only the run that wrote it may add one
        shown = tools.search_ledger(cal, other, {"id": "sig-0001"})["result"]
        assert "It is about three bars, not five." in json.dumps(shown) and before["title"] in json.dumps(shown)
        foreign = tools.correct_signal(cal, other, {"signal_id": "sig-0001", "correction": "x"})
        assert foreign["status"] == "rejected" and "did not register 'sig-0001'" in foreign["rejection"]["message"]
    finally:
        end_run(cal, other)
    for given, said in (({"signal_id": "sig-0099", "correction": "x"}, "it can correct sig-0001"),
                        ({"signal_id": "sig-0001", "correction": "x" * 1001}, "longer than 1000 characters"),
                        ({"signal_id": "sig-0001", "correction": "x", "measurements": {}}, "unknown input field")):
        refused = tools.correct_signal(cal, run, given)
        assert refused["status"] == "rejected" and said in refused["rejection"]["message"], refused
    for n in range(2, 6):
        assert tools.correct_signal(cal, run, {"signal_id": "sig-0001", "correction": str(n)})["result"]["corrections"] == n
    full = tools.correct_signal(cal, run, {"signal_id": "sig-0001", "correction": "6"})
    assert full["status"] == "rejected" and "has 5 corrections" in full["rejection"]["message"]
    assert len(ledger.read_signal("sig-0001")["corrections"]) == 5


def test_later_signals_are_compared_with_the_registered_one_and_duplicates_are_marked(cal, run):
    ledger = Ledger(cal.ledger_dir)
    assert [c["signal_id"] for c in ledger.signals()] == ["sig-0001"]            # from the test above
    signal, outcome, _baseline = hand_series()

    # almost the same signal, upside down: the same information
    mirror = SOUND.replace("return s, {'mean': float(s.mean()), 'last': float(s.iloc[-1])}", "return -s * 2")
    doc = tools.test_signal(cal, run, {"code": mirror, "outcome": OUTCOME})
    assert doc["status"] == "ok"
    reg = doc["result"]["measurements"]["registered"]
    assert reg["compared"] == 1 and reg["same_outcome_signals"] == ["sig-0001"] and reg["could_not_recompute"] == []
    bars = sum(1 for v in signal if not math.isnan(v))
    assert reg["most_similar"] == {"signal_id": "sig-0001", "title": "Relative five-bar momentum",
                                   "rank_correlation": pytest.approx(-1.0), "shared_bars": bars, "share_of_this": 1.0,
                                   "share_of_other": 1.0} == reg["closest_same_outcome"]
    assert reg["rank_correlations"] == [{**reg["most_similar"], "same_outcome": True}]
    assert reg["partial_rank_correlation"] is None                 # nothing is left once sig-0001 is removed
    dup = tools.register_signal(cal, run, {"trial_id": doc["trial_id"], "title": "Mirror", "predicts": "p", "reason": "r"})
    assert dup["status"] == "ok" and dup["result"]["status"] == "duplicate" and dup["result"]["duplicate_of"] == "sig-0001"
    assert ledger.read_signal("sig-0002")["status"] == "duplicate" and dup["result"]["most_similar"] == reg["most_similar"]

    # a different signal for another outcome: compared, not a duplicate, no same-outcome partial
    other_code = "def signal(data):\n    return ta.rsi(data.series('BBB'), 6)\n"
    other_outcome = {"kind": "forward_volatility", "symbol": "BBB", "horizon": 2}
    doc = tools.test_signal(cal, run, {"code": other_code, "outcome": other_outcome})
    reg = doc["result"]["measurements"]["registered"]
    assert reg["compared"] == 1 and reg["same_outcome_signals"] == [] and reg["partial_rank_correlation"] is None
    # hand check of the similarity: RSI by Wilder's smoothing, written out. The averages start as
    # the plain means of the first six changes, then move a sixth of the way to each new one.
    close_b = PRICES["BBB"]["close"][:CAPPED]
    gains = [max(close_b[t] - close_b[t - 1], 0.0) for t in range(1, CAPPED)]
    losses = [max(close_b[t - 1] - close_b[t], 0.0) for t in range(1, CAPPED)]
    rsi = [NAN] * CAPPED
    avg_gain, avg_loss = sum(gains[:6]) / 6, sum(losses[:6]) / 6
    for k in range(5, len(gains)):                                 # k is the change into bar k + 1
        if k > 5:
            avg_gain, avg_loss = avg_gain + (gains[k] - avg_gain) / 6, avg_loss + (losses[k] - avg_loss) / 6
        rsi[k + 1] = 100.0 if avg_loss == 0 else 100 - 100 / (1 + avg_gain / avg_loss)
    both = [t for t in range(CAPPED) if not math.isnan(signal[t]) and not math.isnan(rsi[t])]
    expected = handcalc.rank_correlation([signal[t] for t in both], [rsi[t] for t in both])
    assert reg["most_similar"]["signal_id"] == "sig-0001"
    assert reg["most_similar"]["rank_correlation"] == pytest.approx(expected, rel=1e-6)
    assert reg["rank_correlations"] == [{**reg["most_similar"], "same_outcome": False}] and reg["closest_same_outcome"] is None
    assert reg["most_similar"]["shared_bars"] == len(both)
    third = tools.register_signal(cal, run, {"trial_id": doc["trial_id"], "title": "BBB RSI", "predicts": "p", "reason": "r"})
    assert third["result"]["status"] == "registered" and third["result"]["signal_id"] == "sig-0003"
    assert [e["signal_id"] for e in ledger.index()] == ["sig-0001", "sig-0002", "sig-0003"]
    assert [e["status"] for e in ledger.index()] == ["registered", "duplicate", "registered"]


# bars 30 to 45 of the 70 take the next bar's value; every other bar is sound
NARROW = ("def signal(data):\n    c = data.series('BBB')\n    r = c.pct_change()\n    out = r.copy()\n"
          "    out.iloc[30:46] = r.shift(-1).iloc[30:46]\n    return out\n")


def test_registration_repeats_the_look_ahead_test_with_denser_cutoffs(cal, run, monkeypatch):
    """A look-ahead in a narrow stretch gets through test_signal when no cut-off falls inside it
    (here the cut-offs are put either side of it, so nothing is left to luck). At registration
    the test runs again with sixteen bands; each is about four bars wide, so a sixteen-bar
    stretch always holds one, and the registration is refused whatever the seed."""
    ledger = Ledger(cal.ledger_dir)
    for seed in range(50):
        assert any(30 <= c <= 45 for c in choose_cutoffs(CAPPED, seed, registration_bands()))
    real_test = signals_module.run_lookahead_test
    monkeypatch.setattr(signals_module, "run_lookahead_test",
                        lambda *a, **kw: real_test(*a, **dict(kw, cutoffs=[10, 20, 29, 46, 60, 68])))
    trial = tools.test_signal(cal, run, {"code": NARROW, "outcome": OUTCOME})
    assert trial["status"] == "ok" and log(cal, run)[-1]["lookahead"]["cutoffs"] == [10, 20, 29, 46, 60, 68]
    monkeypatch.undo()

    signals_before, commits_before = ledger.signals(), commits(cal)
    doc = tools.register_signal(cal, run, {"trial_id": trial["trial_id"], "title": "Narrow", "predicts": "p", "reason": "r"})
    assert doc["status"] == "rejected" and doc["rejection"]["check"] == "look_ahead" and "result" not in doc, doc
    assert doc["rejection"]["message"].startswith("look-ahead or non-determinism detected: the output for ")
    assert doc["trials"] == 1 and log(cal, run)[-1]["trials"] == 1          # the code ran, so the rejection counts
    assert ledger.signals() == signals_before and commits(cal) == commits_before + 1          # the log line only
    assert not (cal.ledger_dir / "signals" / f"sig-{len(signals_before) + 1:04d}").exists()
    entry = log(cal, run)[-1]
    assert entry["tool"] == "register_signal" and entry["status"] == "rejected" and entry["signal_id"] is None
    assert entry["rejection"]["check"] == "look_ahead" and entry["registered_from"] == trial["trial_id"]
    assert entry["lookahead"]["cutoffs"] == choose_cutoffs(CAPPED, entry["lookahead"]["seed"], registration_bands())
    assert entry["lookahead"]["bars_differing"] >= 1 and ledger.read_code(entry["code_sha256"]) == NARROW
    assert str(entry["lookahead"]["seed"]) not in json.dumps(doc) and "cutoffs" not in json.dumps(doc)
    # the trial itself is still there, unregistered, and can be tried again (and refused again)
    assert tools.register_signal(cal, run, {"trial_id": trial["trial_id"], "title": "Narrow", "predicts": "p",
                                            "reason": "r"})["rejection"]["check"] == "look_ahead"


def test_the_numbers_of_look_ahead_bands_come_from_the_research_config(tmp_path):
    inst = Instance(init_instance(tmp_path / "inst", "calibration"))
    bars, splits, dividends, _days = _frames(calendar=False)
    write_store(inst, "disguised", bars, splits, dividends, cap=CAP_DAY)
    set_config(inst, "research", bootstrap_samples=50, lookahead_bands=3, lookahead_bands_at_registration=8)
    rid = start_run(inst, open_storage(inst), "finder", "disguised")["id"]
    try:
        trial = tools.test_signal(inst, rid, {"code": "def signal(data):\n    return ta.sma(data.series('AAA'), 4)\n",
                                              "outcome": OUTCOME})
        assert trial["status"] == "ok", trial
        first = log(inst, rid)[-1]["lookahead"]
        assert first["cutoffs"] == choose_cutoffs(CAPPED, first["seed"], test_bands(3)) and len(first["cutoffs"]) == 4
        reg = tools.register_signal(inst, rid, {"trial_id": trial["trial_id"], "title": "t", "predicts": "p", "reason": "r"})
        assert reg["status"] == "ok", reg
        second = log(inst, rid)[-1]["lookahead"]
        assert second["cutoffs"] == choose_cutoffs(CAPPED, second["seed"], registration_bands(8))
        assert 8 <= len(second["cutoffs"]) <= 9
    finally:
        end_run(inst, rid)


def test_two_calls_registering_the_same_trial_at_once_make_one_card(tmp_path, monkeypatch):
    """Both calls pass the first look at the ledger, since neither card exists yet. The ledger
    decides when the card is written, with its lock held: one call registers, the other is told."""
    inst = Instance(init_instance(tmp_path / "inst", "calibration"))
    bars, splits, dividends, _days = _frames(calendar=False)
    write_store(inst, "disguised", bars, splits, dividends, cap=CAP_DAY)
    set_config(inst, "research", bootstrap_samples=50, lookahead_bands_at_registration=2)
    rid = start_run(inst, open_storage(inst), "finder", "disguised")["id"]
    try:
        trial = tools.test_signal(inst, rid, {"code": "def signal(data):\n    return ta.sma(data.series('AAA'), 4)\n",
                                              "outcome": OUTCOME})
        assert trial["status"] == "ok", trial
        request = {"trial_id": trial["trial_id"], "title": "t", "predicts": "p", "reason": "r"}
        real_test, other = signals_module.run_lookahead_test, []

        def while_the_other_call_gets_there_first(*args, **kwargs):
            result = real_test(*args, **kwargs)
            if not other:                                    # the outer call: it has looked, and not yet written
                other.append("started")
                other.append(tools.register_signal(inst, rid, dict(request, title="the other caller")))
            return result

        monkeypatch.setattr(signals_module, "run_lookahead_test", while_the_other_call_gets_there_first)
        late = tools.register_signal(inst, rid, request)
        first = other[1]
        assert first["status"] == "ok" and first["result"]["signal_id"] == "sig-0001"
        assert late["status"] == "rejected" and late["rejection"]["check"] == "trial"
        assert late["rejection"]["message"] == "that trial is already registered as sig-0001"
        assert late["trials"] == 1                           # its code had run by then
        ledger = Ledger(inst.ledger_dir)
        assert [(c["signal_id"], c["title"]) for c in ledger.signals()] == [("sig-0001", "the other caller")]
        assert [e["signal_id"] for e in ledger.index()] == ["sig-0001"]
        assert subprocess.run(["git", "-C", str(inst.ledger_dir), "status", "--porcelain"], capture_output=True,
                              text=True).stdout == ""
        monkeypatch.undo()
        # asked again afterwards, the call is refused before any code runs
        again = tools.register_signal(inst, rid, request)
        assert again["status"] == "rejected" and again["trials"] == 0 and log(inst, rid)[-1]["code_ran"] is False
        assert again["rejection"]["message"] == "that trial is already registered as sig-0001"
    finally:
        end_run(inst, rid)


def test_a_signal_that_could_not_be_compared_with_everything_is_not_stored_as_registered(tmp_path):
    """sig-0001's code refuses to run on more than 70 bars. A later run, on a store whose cap
    has moved on, cannot recompute it: what that run registers was not compared with sig-0001,
    and its card and reply say so in place of a plain "registered"."""
    inst = Instance(init_instance(tmp_path / "inst", "calibration"))
    bars, splits, dividends, _days = _frames(calendar=False)
    write_store(inst, "disguised", bars, splits, dividends, cap=CAP_DAY)
    set_config(inst, "research", bootstrap_samples=50, lookahead_bands=2, lookahead_bands_at_registration=2)
    storage = open_storage(inst)

    def register(rid, code, title):
        trial = tools.test_signal(inst, rid, {"code": code, "outcome": OUTCOME})
        assert trial["status"] == "ok", trial
        done = tools.register_signal(inst, rid, {"trial_id": trial["trial_id"], "title": title, "predicts": "p", "reason": "r"})
        assert done["status"] == "ok", done
        return trial["result"]["measurements"]["registered"], done["result"]

    fragile = ("def signal(data):\n    if len(data.days) > %d:\n        raise ValueError('written for a shorter history')\n"
               "    return ta.roc(data.series('AAA'), 3)\n" % CAPPED)
    first = start_run(inst, storage, "finder", "disguised")["id"]
    _seen, card = register(first, fragile, "Fragile")
    assert (card["signal_id"], card["status"], card["not_compared_with"]) == ("sig-0001", "registered", [])
    end_run(inst, first)

    write_store(inst, "disguised", bars, splits, dividends, cap=CAP_DAY + 10)         # the store's cap moves on
    rid = start_run(inst, storage, "finder", "disguised")["id"]
    ledger = Ledger(inst.ledger_dir)
    try:
        momentum = "def signal(data):\n    return ta.roc(data.series('BBB'), 5)\n"
        seen, card = register(rid, momentum, "Momentum")
        assert seen["compared"] == 0 and seen["could_not_recompute"] == ["sig-0001"]
        assert (card["signal_id"], card["status"], card["duplicate_of"]) == ("sig-0002", "registered_unchecked", None)
        assert card["not_compared_with"] == ["sig-0001"] and card["most_similar"] is None
        stored = ledger.read_signal("sig-0002")
        assert stored["status"] == "registered_unchecked" and stored["not_compared_with"] == ["sig-0001"]

        # later work is compared with an unchecked signal as with any registered one: its mirror is a duplicate
        seen, card = register(rid, "def signal(data):\n    return -3 * ta.roc(data.series('BBB'), 5)\n", "Mirror")
        assert seen["compared"] == 1 and seen["most_similar"]["signal_id"] == "sig-0002"
        assert seen["could_not_recompute"] == ["sig-0001"]
        assert (card["status"], card["duplicate_of"], card["not_compared_with"]) == ("duplicate", "sig-0002", ["sig-0001"])
        assert ledger.read_signal("sig-0003")["not_compared_with"] == ["sig-0001"]

        # something else again: new against sig-0002, still unchecked against sig-0001
        seen, card = register(rid, "def signal(data):\n    return ta.realized_vol(data.series('AAA'), 6)\n", "Volatility")
        assert seen["compared"] == 1 and abs(seen["most_similar"]["rank_correlation"]) < 0.9
        assert (card["status"], card["duplicate_of"], card["not_compared_with"]) == ("registered_unchecked", None, ["sig-0001"])
        assert card["most_similar"]["signal_id"] == "sig-0002"

        assert [(e["signal_id"], e["status"]) for e in ledger.index()] == [
            ("sig-0001", "registered"), ("sig-0002", "registered_unchecked"), ("sig-0003", "duplicate"),
            ("sig-0004", "registered_unchecked")]
        shown = ledger_rows(tools.search_ledger(inst, rid)["result"])
        assert {sid: s["status"] for sid, s in shown.items()} == {
            "sig-0001": "registered", "sig-0002": "registered_unchecked", "sig-0003": "duplicate",
            "sig-0004": "registered_unchecked"}
    finally:
        end_run(inst, rid)


def test_a_sound_signal_that_uses_a_fund_with_a_later_first_bar_passes_test_signal(tmp_path):
    """BBB starts 30% of the way into the history. The look-ahead test re-runs the code on
    history that ends before BBB's first bar; there BBB is still a symbol, with no values yet."""
    inst = Instance(init_instance(tmp_path / "inst", "calibration"))
    bars, splits, dividends, days = _frames(calendar=False)
    starts = days[int(0.3 * CAPPED)]
    bars = bars[(bars["ticker"] == "AAA") | (bars["date"] >= starts)]
    write_store(inst, "disguised", bars, splits, dividends, cap=CAP_DAY)
    set_config(inst, "research", bootstrap_samples=50)
    rid = start_run(inst, open_storage(inst), "finder", "disguised")["id"]
    try:
        universe = tools.list_universe(inst, rid)["result"]["symbols"]
        assert [(u["symbol"], u["first_day"], u["bars"]) for u in universe] == [
            ("AAA", FIRST_DAY, CAPPED), ("BBB", starts, CAPPED - int(0.3 * CAPPED))]
        code = "def signal(data):\n    return ta.roc(data.series('BBB'), 3) - ta.roc(data.series('AAA'), 3)\n"
        doc = tools.test_signal(inst, rid, {"code": code, "outcome": {"kind": "forward_return", "symbol": "BBB", "horizon": 2}})
        assert doc["status"] == "ok", doc
        entry = log(inst, rid)[-1]
        assert min(entry["lookahead"]["cutoffs"]) < int(0.3 * CAPPED)          # a run with no bar of BBB at all
        assert doc["result"]["measurements"]["coverage"]["first_usable_bar"] == starts + 3
        reg = tools.register_signal(inst, rid, {"trial_id": doc["trial_id"], "title": "t", "predicts": "p", "reason": "r"})
        assert reg["status"] == "ok", reg
        # look-ahead on the late fund is still rejected
        planted = "def signal(data):\n    return data.series('BBB').shift(-1) / data.series('BBB')\n"
        bad = tools.test_signal(inst, rid, {"code": planted, "outcome": {"kind": "forward_return", "symbol": "BBB", "horizon": 2}})
        assert bad["status"] == "rejected" and bad["rejection"]["check"] == "look_ahead"
    finally:
        end_run(inst, rid)


# ---------- what counts as a trial ----------

def test_the_counting_rule():
    assert trials_counted("ok", 3, True) == 3 and trials_counted("ok", 0, True) == 0      # ok: what the tool says
    for status in ("error", "rejected"):
        assert trials_counted(status, 5, True) == 1                    # the code ran: one, whatever the tool said
        assert trials_counted(status, 5, False) == 0                   # nothing ran: none


# an error message is a way out for data: this one carries two numbers computed from the prices
CARRIES_DATA = ("def explore(data):\n    c = data.series('AAA')\n"
                "    raise ValueError('mean %.8f last %.4f' % (c.pct_change().mean(), c.iloc[-1]))\n")
BUSY = "def explore(data):\n    while True:\n        pass\n"
FINE = "def signal(data):\n    return ta.sma(data.series('AAA'), 4)\n"


def test_a_call_counts_a_trial_once_its_code_has_run_whatever_its_fate(tmp_path, monkeypatch):
    inst = Instance(init_instance(tmp_path / "inst", "calibration"))
    bars, splits, dividends, _days = _frames(calendar=False)
    write_store(inst, "disguised", bars, splits, dividends, cap=CAP_DAY)
    set_config(inst, "research", bootstrap_samples=50)
    ledger = Ledger(inst.ledger_dir)
    rid = start_run(inst, open_storage(inst), "finder", "disguised")["id"]
    expected, free = [], []                                             # (status, trials) of every call, in order

    def check(doc, status, trials, kind=None):
        """The reply, the log line and the running totals all agree."""
        expected.append((status, trials))
        assert (doc["status"], doc["trials"]) == (status, trials), doc
        if kind:
            assert kind in (doc.get("error", {}).get("type"), doc.get("rejection", {}).get("check")), doc
        entry = log(inst, rid)[-1]
        assert (entry["status"], entry["trials"]) == (status, trials) and entry["id"] == doc["trial_id"]
        if status != "ok":
            assert entry["code_ran"] is (trials > 0)          # an unsuccessful call counts exactly when its code ran
        if status == "rejected" and trials == 0 and doc["rejection"]["check"] in ("input", "static"):
            free.append(entry["id"])                          # refused for how it was written: no tool call used up
        assert doc["run_totals"] == {"calls": len(expected) - len(free), "trials": sum(t for _s, t in expected)}
        return doc

    try:
        # --- the code ran, and failed in a way of its own choosing: one trial each ---
        leak = check(tools.explore(inst, rid, {"code": CARRIES_DATA}), "error", 1, "ValueError")
        assert leak["error"]["message"].startswith("mean ") and " last " in leak["error"]["message"]
        check(tools.explore(inst, rid, {"code": "def explore(data):\n    return np.ones(400_000_000).sum()\n"}),
              "error", 1, "MemoryError")
        check(tools.explore(inst, rid, {"code": "def explore(data):\n    raise SystemExit(0)\n"}), "error", 1, "SystemExit")
        check(tools.chart(inst, rid, {"code": "def chart(data):\n    return {'a': data.series('AAA') / 0}\n", "log": True}),
              "error", 1, "NothingToPlot")
        check(tools.chart(inst, rid, {"code": "def chart(data):\n    return {'a': data.series('AAA')}\n", "ratio": [0, 1]}),
              "rejected", 1, "input")                         # refused for its input, but only after the code had run
        check(tools.test_signal(inst, rid, {"code": "def signal(data):\n    return data.series('AAA').shift(-1)\n",
                                            "outcome": OUTCOME}), "rejected", 1, "look_ahead")
        check(tools.test_signal(inst, rid, {"code": "def signal(data):\n    return 1 / 0\n", "outcome": OUTCOME}),
              "error", 1, "ZeroDivisionError")

        # --- the limits: time, then processor time ---
        set_config(inst, "runner", limits={"wall_seconds": 2, "cpu_seconds": 30})
        check(tools.explore(inst, rid, {"code": BUSY}), "error", 1, "TimeLimit")
        set_config(inst, "runner", limits={"wall_seconds": 30, "cpu_seconds": 1})
        stopped = check(tools.explore(inst, rid, {"code": BUSY}), "error", 1)
        assert stopped["error"]["type"] in ("CpuLimit", "Killed")
        # ... and the limit on what a job may write in total: eight files of 1 MB against 4 MB
        set_config(inst, "runner", limits={"output_total_mb": 4})
        wrote = check(tools.explore(inst, rid, {"code": "def explore(data):\n    for i in range(8):\n"
                                                        "        np.zeros(131072).tofile('part-%d.bin' % i)\n"
                                                        "    return {}\n"}), "error", 1, "OutputLimit")
        assert "more than 4 MB" in wrote["error"]["message"]
        set_config(inst, "runner", limits={})

        # --- whatever the runner reports about a job that ran: one trial ---
        for kind in ("BadOutput", "Crashed", "Killed", "Exited", "OutputLimit"):
            with monkeypatch.context() as m:
                m.setattr(Runner, "run", lambda self, *a, _k=kind, **kw: JobResult(
                    ok=False, error={"type": _k, "message": "stand-in", "line": None}))
                check(tools.explore(inst, rid, {"code": "def explore(data):\n    return {}\n"}), "error", 1, kind)
                check(tools.test_signal(inst, rid, {"code": FINE, "outcome": OUTCOME}), "error", 1, kind)

        # --- no submitted code ran: nothing counted ---
        check(tools.explore(inst, rid, {"code": "import os\n\ndef explore(data):\n    return {}\n"}), "rejected", 0, "static")
        check(tools.explore(inst, rid, {"code": 7}), "rejected", 0, "input")
        check(tools.test_signal(inst, rid, {"code": FINE}), "rejected", 0, "input")
        check(tools.chart(inst, rid, {"series": [{"symbol": "ZZZ"}]}), "rejected", 0, "input")
        check(tools.register_signal(inst, rid, {"trial_id": "nope", "title": "t", "predicts": "p", "reason": "r"}),
              "rejected", 0, "trial")
        check(tools.register_signal(inst, rid, {"trial_id": leak["trial_id"], "title": "t", "predicts": "p", "reason": "r"}),
              "rejected", 0, "trial")
        with monkeypatch.context() as m:                      # the sandbox does not start: the code never ran
            def no_sandbox(self, *a, **kw):
                raise RunnerError("the sandbox did not start (no status from the child process)")
            m.setattr(Runner, "run", no_sandbox)
            check(tools.explore(inst, rid, {"code": "def explore(data):\n    return {}\n"}), "error", 0, "RunnerError")
            check(tools.test_signal(inst, rid, {"code": FINE, "outcome": OUTCOME}), "error", 0, "RunnerError")
        with monkeypatch.context() as m:                      # the engine fails before anything runs
            def broken(*a, **kw):
                raise RuntimeError("a fault in the engine")
            m.setattr(exploring_module, "static_check", broken)
            check(tools.explore(inst, rid, {"code": "def explore(data):\n    return {}\n"}), "error", 0, "EngineError")
        # ... and after the code has run: counted, since the code did run on the data
        with monkeypatch.context() as m:
            m.setattr(signals_module, "measure_signal", broken)
            check(tools.test_signal(inst, rid, {"code": FINE, "outcome": OUTCOME}), "error", 1, "EngineError")

        # --- the totals and the trials behind a signal include every one of them ---
        passing = check(tools.test_signal(inst, rid, {"code": FINE, "outcome": OUTCOME}), "ok", 1)
        before = ledger.run_totals(rid)
        assert before["trials"] == sum(t for _s, t in expected) and before["calls"] == len(expected) - len(free)
        assert before["by_status"]["error"] == sum(1 for st, _t in expected if st == "error")
        assert sum(t for st, t in expected if st != "ok") == before["trials"] - 1 >= 20
        registered = check(tools.register_signal(inst, rid, {"trial_id": passing["trial_id"], "title": "t", "predicts": "p",
                                                              "reason": "r"}), "ok", 0)
        behind = ledger.trials_behind_signal(registered["result"]["signal_id"])
        assert behind["trials"] == before["trials"] and len(behind["trial_ids"]) == len(expected) - 1
        assert registered["result"]["trials_behind"] == {"trial_ids": len(expected) - 1, "trials": before["trials"]}

        # --- a closed assignment: refused before anything runs ---
        check(tools.report_nothing_found(inst, rid, {"summary": "s", "reasons": "r", "tried": "t"}), "ok", 0)
        check(tools.explore(inst, rid, {"code": CARRIES_DATA}), "rejected", 0, "closed")
        check(tools.test_signal(inst, rid, {"code": FINE, "outcome": OUTCOME}), "rejected", 0, "closed")
    finally:
        end_run(inst, rid)


# ---------- the trial log as a whole ----------

def test_every_call_is_in_the_trial_log_and_every_write_is_a_commit(cal, run):
    ledger = Ledger(cal.ledger_dir)
    entries = log(cal, run)
    assert [e["id"] for e in entries] == [f"{run}-t{i:04d}" for i in range(1, len(entries) + 1)]
    for e in entries:
        assert set(e) >= {"id", "time", "run", "role", "tool", "store", "cap", "code_sha256", "outcome", "status",
                          "trials", "signal_id", "measurements"}
        assert e["run"] == run and e["role"] == "finder" and e["status"] in ("ok", "rejected", "error")
        if e["status"] != "ok":
            assert e["trials"] == (1 if e["code_ran"] else 0)
        elif e["tool"] in ("explore", "chart"):
            assert e["trials"] == 1
        elif e["tool"] == "test_signal":
            assert e["trials"] == 1 + len(e["free_form"]) and e["measurements"]["bars"] == CAPPED
        else:
            assert e["trials"] == 0
        if e["tool"] != "test_signal" or e["status"] != "ok":
            assert e["measurements"] is None
    assert {e["status"] for e in entries} == {"ok", "rejected", "error"}
    # both kinds of unsuccessful call are in this run: counted (the code ran) and not counted (it did not)
    assert {(e["status"], e["trials"]) for e in entries if e["status"] != "ok"} == {
        ("rejected", 0), ("rejected", 1), ("error", 1)}
    totals = ledger.run_totals(run)
    used = sum(e.get("uses_call", True) for e in entries)
    assert totals["calls"] == used < len(entries) and totals["trials"] == sum(e["trials"] for e in entries)
    assert totals["by_status"] == {s: sum(1 for e in entries if e["status"] == s) for s in ("ok", "rejected", "error")}
    assert totals["by_tool"]["explore"]["trials"] == sum(1 for e in entries if e["tool"] == "explore" and e["code_ran"])

    # one more call: exactly one more line and one more commit, by the engine's fixed identity, nothing left unstaged
    before = commits(cal)
    doc = tools.search_ledger(cal, run)
    assert len(log(cal, run)) == len(entries) + 1 and commits(cal) == before + 1
    assert doc["run_totals"] == {"calls": used + 1, "trials": totals["trials"]}
    git = ["git", "-C", str(cal.ledger_dir)]
    assert subprocess.run(git + ["status", "--porcelain"], capture_output=True, text=True).stdout == ""
    authors = set(subprocess.run(git + ["log", "--format=%an <%ae> / %cn <%ce>"], capture_output=True, text=True).stdout.splitlines())
    assert authors == {"research-engine <research-engine@localhost> / research-engine <research-engine@localhost>"}
    assert ledger.commit_messages()[0] == f"trial: search_ledger (ok) in {run}"
    # code is stored once by content hash: the same text twice gives one file
    stored = {e["code_sha256"] for e in entries if e["code_sha256"]}
    assert {p.stem for p in (cal.ledger_dir / "code").glob("*.py")} == stored
    assert sum(1 for e in entries if e["code_sha256"]) > len(stored)


# ---------- report_nothing_found and run end ----------

def test_report_nothing_found_closes_the_assignment_and_run_end_leaves_nothing_behind(cal):
    ledger = Ledger(cal.ledger_dir)
    assignment = cal.path / "assignment.txt"
    assignment.write_text("Look for a volume signal in fund AAA.\n")
    record = start_run(cal, open_storage(cal), "finder", "disguised", assignment)
    rid = record["id"]
    assert record["assignment"]["text"].startswith("Look for a volume signal") and record["assignment"]["file"] == "assignment.txt"
    assert tools.explore(cal, rid, {"code": "def explore(data):\n    return data.frame('volume').describe()\n"})["status"] == "ok"
    assert tools.test_signal(cal, rid, {"code": "def signal(data):\n    return ta.sma(data.series('AAA', 'volume'), 3)\n",
                                        "outcome": {"kind": "forward_volume", "symbol": "AAA", "horizon": 2}})["status"] == "ok"
    before = commits(cal)
    doc = tools.report_nothing_found(cal, rid, {"summary": "No volume signal in AAA", "reasons": "nothing beat the baseline",
                                                "tried": "three moving averages"})
    assert doc["status"] == "ok" and doc["trials"] == 0 and doc["result"] == {"report_id": "nf-0001", "assignment": "closed", "trials": 2}
    assert commits(cal) == before + 3                                # the report, the run record, the log line
    report = ledger.nothing_found()[0]
    assert report["summary"] == "No volume signal in AAA" and report["run"] == rid and report["seen_through"] == CAP_DAY
    assert report["trials"] == 2 and len(report["ancestry"]) == 2
    assert ledger.read_run(rid)["assignment_closed"]["report_id"] == "nf-0001"
    for name, args in (("explore", {"code": "def explore(data):\n    return 1\n"}),
                       ("report_nothing_found", {"summary": "s", "reasons": "r", "tried": "t"})):
        closed = tools.call_tool(cal, rid, name, args)
        assert closed["status"] == "rejected" and closed["rejection"]["check"] == "closed"
    assert tools.search_ledger(cal, rid)["status"] == "ok"            # reading still answers

    workdir = cal.cache_dir / record["working_copy"]
    assert workdir.is_dir()
    ended = end_run(cal, rid)
    assert ended["status"] == "closed" and ended["ended"] and ended["totals"]["trials"] == 2
    assert not workdir.exists()
    assert not [p for p in cal.cache_dir.rglob("job-*")]
    assert not [p for p in cal.cache_dir.iterdir() if p.name == record["working_copy"]]
    with pytest.raises(RunError, match="has ended"):
        tools.list_universe(cal, rid)
    with pytest.raises(RunError):
        open_run(cal, rid)
    assert end_run(cal, rid)["status"] == "closed"                    # ending twice is harmless
    assert [r["status"] for r in list_runs(cal) if r["id"] == rid] == ["closed"]


def test_run_end_of_the_main_run_leaves_the_cache_empty(cal, run):
    end_run(cal, run)
    # no working copy, no jobs folder; the kept values are there only if an earlier test compared a signal
    assert {p.name for p in cal.cache_dir.iterdir()} <= {FOLDER}
    with pytest.raises(RunError):
        end_run(cal, "run-19990101T000000Z-ffffff")


def test_a_report_without_tried_holds_the_engine_s_count(cal):
    """And whoever reads such a record gets it like any other; one of an older engine may have no `tried` at all."""
    ledger = Ledger(cal.ledger_dir)
    for work, counted in ((False, "none"), (True, "explore 1, test_signal 3")):
        rid = start_run(cal, open_storage(cal), "finder", "disguised")["id"]
        tools.list_universe(cal, rid)
        if work:
            assert tools.explore(cal, rid, {"code": "def explore(data):\n    return 1\n"})["status"] == "ok"
            assert tools.test_signal(cal, rid, {"code": SOUND, "outcome": OUTCOME})["status"] == "ok"
        done = tools.report_nothing_found(cal, rid, {"summary": "Nothing held up", "reasons": "too thin", "tried": " "})
        assert done["status"] == "ok" and done["result"]["assignment"] == "closed"
        report = ledger.nothing_found()[-1]
        assert report["tried"] == f"Not described by the agent. The engine's count of its trials, by tool: {counted}."
        assert tools.search_ledger(cal, rid, {"id": report["report_id"]})["result"]["item"]["tried"] == report["tried"]
        end_run(cal, rid)
    old = ledger.write_nothing_found({"run": rid, "store": "disguised", "seen_through": CAP_DAY, "summary": "Old", "reasons": "r"})
    rid = start_run(cal, open_storage(cal), "finder", "disguised")["id"]
    assert tools.search_ledger(cal, rid, {"id": old["report_id"]})["result"]["item"]["tried"] is None
    assert tools.search_ledger(cal, rid, {"fund": "AAA", "group": "nothing_found"})["status"] == "ok"
    end_run(cal, rid)


# ---------- search_ledger: visibility follows the cap ----------

@pytest.fixture(scope="module")
def real(tmp_path_factory) -> Instance:
    """A research instance whose real store runs past the caps used below."""
    inst = Instance(init_instance(tmp_path_factory.mktemp("research") / "inst", "research"))
    bars, splits, dividends, days = _frames(calendar=True)
    bars["ticker"] = bars["ticker"].map({"AAA": "SPY", "BBB": "BIL"})
    dividends["ticker"] = "SPY"
    # a fund downloaded for the calibration stores, which is not in this instance's universe
    extra = bars[bars["ticker"] == "BIL"].assign(ticker="GLD")
    bars = pd.concat([bars, extra], ignore_index=True)
    write_store(inst, "curated", bars, splits, dividends, cap=days[CAPPED - 1])
    set_config(inst, "research", bootstrap_samples=50)
    return inst


def set_cap(inst, day: date) -> None:
    set_config(inst, "data", cap_date=day.isoformat())


def test_search_ledger_hides_measurements_of_work_seen_through_a_later_date(real):
    days = trading_days(STORED)
    late, early = days[CAPPED - 1], days[49]
    storage = open_storage(real)
    code = "def signal(data):\n    return ta.roc(data.series('SPY'), 5)\n"
    outcome = {"kind": "forward_return", "symbol": "SPY", "horizon": 2}

    late_run = start_run(real, storage, "finder", "curated")["id"]
    assert Ledger(real.ledger_dir).read_run(late_run)["cap"] == late.isoformat()
    universe = tools.list_universe(real, late_run)["result"]
    assert universe["store_kind"] == "real" and universe["cap"] == late.isoformat()
    assert universe["days"] == {"first": days[0].isoformat(), "last": late.isoformat(), "count": CAPPED,
                                "labels": "calendar dates (YYYY-MM-DD)"}
    # only the instance's own universe: the store's third fund (GLD) is not offered
    assert [(s["symbol"], s["tradeable"]) for s in universe["symbols"]] == [("BIL", False), ("SPY", True)]
    assert Ledger(real.ledger_dir).read_run(late_run)["rows"]["bars_daily"] == 2 * CAPPED
    trial = tools.test_signal(real, late_run, {"code": code, "outcome": outcome})
    assert trial["status"] == "ok", trial
    assert trial["result"]["measurements"]["stability"]["period"] == "calendar year"
    assert trial["result"]["measurements"]["coverage"]["first_usable_bar"] == days[5].isoformat()
    # a calendar date is refused in the real store too, and the year check names its line
    dated = tools.test_signal(real, late_run, {"code": "def signal(data):\n    s = data.series('SPY')\n    return s[s.index >= '2021-03-01']\n",
                                               "outcome": outcome})
    assert dated["status"] == "rejected" and dated["rejection"]["problems"][0]["line"] == 3
    card = tools.register_signal(real, late_run, {"trial_id": trial["trial_id"], "title": "Five-bar rate of change",
                                                  "predicts": "SPY over two bars", "reason": "momentum", "notes": "private notes"})
    assert card["result"]["seen_through"] == late.isoformat()
    tools.report_nothing_found(real, late_run, {"summary": "Nothing else in SPY", "reasons": "secret reasons", "tried": "t"})
    end_run(real, late_run)

    # a run capped earlier sees the title, outcome and status, and nothing measured
    set_cap(real, early)
    early_run = start_run(real, storage, "finder", "curated")["id"]
    seen = tools.search_ledger(real, early_run)["result"]
    assert seen["cap"] == early.isoformat()
    assert seen["hidden"] == "seen through a later date than this run's cap"
    assert ledger_rows(seen) == {"sig-0001": {
        "id": "sig-0001", "predicts": "SPY 2", "title": "Five-bar rate of change", "status": "registered",
        **dict.fromkeys(("rank_correlation", "partial_rank_correlation", "usable_bars", "mean_difference", "duplicate_of"),
                        "hidden")}}
    assert list(seen["signals"]["rows"]) == ["forward_return"]
    assert seen["nothing_found"]["rows"] == [["nf-0001", "Nothing else in SPY"]]
    cards = [tools.search_ledger(real, early_run, {"id": i})["result"]["item"] for i in ("sig-0001", "nf-0001")]
    assert cards == [{"signal_id": "sig-0001", "title": "Five-bar rate of change", "outcome": outcome, "status": "registered",
                      "duplicate_of": None, "headline": None, "hidden": seen["hidden"]},
                     {"report_id": "nf-0001", "title": "Nothing else in SPY", "status": "nothing_found",
                      "hidden": seen["hidden"]}]
    text = json.dumps([seen, cards]).replace('"rank_correlation", "partial_rank_correlation"', "")
    assert "rank_correlation" not in text and "private notes" not in text and "secret reasons" not in text
    # the same rule holds for the comparison with registered signals: this run is not compared with
    # work seen through a later date, so the very same code is neither "similar" nor a duplicate here
    again = tools.test_signal(real, early_run, {"code": code, "outcome": outcome})
    assert again["result"]["bars"] == 50
    compared = again["result"]["measurements"]["registered"]
    assert compared["compared"] == 0 and compared["most_similar"] is None and compared["same_outcome_signals"] == []
    assert compared["partial_rank_correlation"] is None and compared["could_not_recompute"] == []
    assert not (open_run(real, early_run).registered_dir / "sig-0001.npy").exists()          # it was not even run
    early_card = tools.register_signal(real, early_run, {"trial_id": again["trial_id"], "title": "The same, seen earlier",
                                                         "predicts": "SPY over two bars", "reason": "momentum"})["result"]
    assert early_card["signal_id"] == "sig-0002" and early_card["status"] == "registered"
    assert early_card["duplicate_of"] is None and early_card["most_similar"] is None
    assert early_card["seen_through"] == early.isoformat()
    assert list(ledger_rows(tools.search_ledger(real, early_run, {"query": "rate of change"})["result"])) == ["sig-0001"]
    assert ledger_rows(tools.search_ledger(real, early_run, {"query": "volatility"})["result"]) == {}
    for blank in ("", "   "):                                  # a blank query is no query
        assert tools.search_ledger(real, early_run, {"query": blank})["result"] == tools.search_ledger(real, early_run)["result"]
    end_run(real, early_run)

    # a run with the same cap, or a later one, sees the measurements, and is compared with both signals
    for cap in (late, days[STORED - 1]):
        set_cap(real, cap)
        rid = start_run(real, storage, "finder", "curated")["id"]
        seen = tools.search_ledger(real, rid)["result"]
        short = ledger_rows(seen)["sig-0001"]
        assert short["rank_correlation"] == round(trial["result"]["measurements"]["rank_correlation"], 3)
        assert "hidden" not in seen and "measurements" not in short and "notes" not in short
        item = tools.search_ledger(real, rid, {"id": "sig-0001"})["result"]["item"]
        assert item["measurements"]["rank_correlation"] == trial["result"]["measurements"]["rank_correlation"]
        assert item["seen_through"] == late.isoformat() and item["notes"] == "private notes" and "hidden" not in item
        assert item["trials_behind"] == 1
        second = tools.search_ledger(real, rid, {"id": "sig-0002"})["result"]["item"]
        assert "sig-0002" in ledger_rows(seen) and second["seen_through"] == early.isoformat()
        report = tools.search_ledger(real, rid, {"id": "nf-0001"})["result"]["item"]
        assert report["reasons"] == "secret reasons" and report["trials"] == 1
        missing = tools.search_ledger(real, rid, {"id": "sig-0099"})
        assert missing["status"] == "rejected" and missing["rejection"]["check"] == "id"
        later = tools.test_signal(real, rid, {"code": code, "outcome": outcome})["result"]["measurements"]["registered"]
        assert later["compared"] == 2 and later["same_outcome_signals"] == ["sig-0001", "sig-0002"]
        assert later["most_similar"]["rank_correlation"] == pytest.approx(1.0)
        end_run(real, rid)
    assert [p.name for p in real.cache_dir.iterdir()] == [FOLDER]


def test_a_noise_store_is_never_named_as_such_to_the_caller(tmp_path):
    inst = Instance(init_instance(tmp_path / "inst", "calibration"))
    bars, splits, dividends, _days = _frames(calendar=False)
    write_store(inst, "noise", bars, splits_frame(), dividends_frame(), cap=CAP_DAY)
    rid = start_run(inst, open_storage(inst), "finder", "noise")["id"]
    docs = [tools.list_universe(inst, rid), tools.search_ledger(inst, rid),
            tools.explore(inst, rid, {"code": "def explore(data):\n    return {'kind': data.store_kind}\n"})]
    assert docs[0]["result"]["store_kind"] == "disguised"
    assert docs[0]["result"]["symbols"][0]["tradeable"] is None          # no mapping in this instance: not known
    assert docs[2]["result"]["table"]["rows"] == [["disguised"]]
    assert "noise" not in json.dumps(docs).replace(rid, "")
    assert Ledger(inst.ledger_dir).read_run(rid)["store"] == "noise"      # the engine's own record does say
    end_run(inst, rid)
