"""The first measured bar and stand-ins through the developer's tools, the submission, the
evaluation, its report and the owner's page (the rule itself is in tests/test_measured.py).

The store is a made-up market of three funds. AAA falls steadily over its first 100 bars. CCC is
listed at bar 100, when the fall is over, and is BBB's inverse fund. Signals with fixed held-back
measurements are written to the ledger beside one registered through the tools. Submitted code
runs in the sandbox, so these tests need Landlock and seccomp. They share one instance and run
in order.
"""
import copy
import json

import numpy as np
import pytest

from engine import evaluation, tools
from engine.cli import main
from engine.config import Instance
from engine.evaluation import evaluate_strategy
from engine.instance import init_instance
from engine.ledger import Ledger
from engine.runs import end_run, start_run
from engine.sandbox import lockdown
from engine.storage import open_storage
from tests.stores import set_config, write_store
from tests.synth import FIRST_DAY_NUMBER as FIRST
from tests.synth import bars_frame, dividends_frame, random_walk, splits_frame

SUPPORT = lockdown.support()
pytestmark = [pytest.mark.heavy, pytest.mark.skipif(
    not SUPPORT["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp: "
    + "; ".join(SUPPORT["missing"]))]

N, CAP, LATE, HELD = 420, 400, 100, 100
MAPPING = {"SPY": "AAA", "QQQ": "BBB", "GLD": "CCC"}       # made up: the instance's real names, the store's names
EVERY_BAR = "def signal(data):\n    return data.series('BBB') / data.series('BBB').expanding().mean() - 1\n"
READS_LATE_FUND = "def signal(data):\n    return data.series('CCC')\n"
NEVER = "def signal(data):\n    return data.series('AAA') * np.nan\n"
VERY_LATE = "def signal(data):\n    s = data.series('AAA')\n    return s.where(np.arange(len(s)) >= 250)\n"
# sig-0001 is the card registered through the tools; no strategy reads it
EARLY, LATE_SIGNAL, UNCONFIRMED, NO_VALUE, TOO_LATE, ON_BBB = (f"sig-000{i}" for i in range(2, 8))


def strategy(signals, stand_ins=None, fund="AAA") -> str:
    """Holds the fund whenever the first signal, or its stand-in where that has no value, has a
    value and the day number is not a multiple of `rest`."""
    declared = f"SIGNALS = {json.dumps(signals)}\n" + (f"STAND_INS = {json.dumps(stand_ins)}\n" if stand_ins else "")
    other = "".join(f'    if not math.isfinite(value):\n        value = state.signal("{s}").iloc[-1]\n'
                    for s in (stand_ins or {}).values())
    return (f'PARAMS = {{"weight": 0.8, "rest": 7}}\n{declared}\n\ndef decide(data, state, params):\n'
            f'    value = state.signal("{signals[0]}").iloc[-1]\n{other}'
            '    if not math.isfinite(value):\n        return None\n'
            f'    return {{"{fund}": params["weight"]}} if len(data.days) % params["rest"] else {{}}\n')


@pytest.fixture(scope="module")
def inst(tmp_path_factory) -> Instance:
    inst = Instance(init_instance(tmp_path_factory.mktemp("measured") / "inst", "calibration"))
    fall = 0.5 ** (np.minimum(np.arange(N), LATE) / LATE)
    bars = bars_frame({"AAA": random_walk(N, 3) * fall, "BBB": random_walk(N, 4), "CCC": random_walk(N, 5)},
                      calendar=False)
    bars = bars[(bars.ticker != "CCC") | (bars.date >= FIRST + LATE)].reset_index(drop=True)
    write_store(inst, "disguised", bars, splits_frame(), dividends_frame(), cap=FIRST + CAP - 1, mapping=MAPPING,
                finder_unseen_bars=HELD, strategy_funds_from_signals=True)
    set_config(inst, "research", bootstrap_samples=100, walk_forward_train_bars=200, walk_forward_test_bars=60,
               walk_forward_gap=2)
    set_config(inst, "universe", inverse_of={"GLD": "QQQ"})
    set_config(inst, "costs", cash_rate_source=None, cash_rate_flat_annual=0.0)
    config = inst.load_config("evaluation")
    config["stress"].update(missed_order_seeds=2, resampling_samples=50)
    config["evidence"].update(samples=200)
    set_config(inst, "evaluation", **config)
    finder = start_run(inst, open_storage(inst), "finder", "disguised")["id"]
    outcome = {"kind": "forward_return", "symbol": "AAA", "horizon": 5}
    tested = tools.test_signal(inst, finder, {"code": EVERY_BAR, "outcome": outcome})
    assert tested["status"] == "ok", tested
    reply = tools.register_signal(inst, finder, dict(trial_id=tested["trial_id"], title="First", predicts="AAA",
                                                     reason="made up"))
    assert reply["status"] == "ok", reply
    end_run(inst, finder)
    ledger = Ledger(inst.ledger_dir)
    first = ledger.read_signal("sig-0001")
    confirmed, unconfirmed = [0.05, 0.3], [-0.1, 0.3]
    for code, span, fund in ((EVERY_BAR, confirmed, "AAA"), (READS_LATE_FUND, confirmed, "AAA"),
                             (EVERY_BAR, unconfirmed, "AAA"), (NEVER, confirmed, "AAA"),
                             (VERY_LATE, confirmed, "AAA"), (EVERY_BAR, confirmed, "BBB")):
        card = {k: v for k, v in copy.deepcopy(first).items()
                if k not in ("signal_id", "registered", "code_sha256", "trial_id", "confirmation")}
        title = f"Card {len(ledger.signals())}"
        card["measurements"]["rank_correlation"] = 0.2
        card["unseen"] = {**{k: v for k, v in card["unseen"].items() if k != "judged"},
                          "measurements": {"rank_correlation": 0.1, "rank_correlation_range_90": span}}
        card.update(title=title, outcome=dict(outcome, symbol=fund), outcome_key=f"forward_return:{fund}:5:{title}")
        ledger.write_signal(card, code)
    return inst


@pytest.fixture
def run(inst):
    rid = start_run(inst, open_storage(inst), "developer", "disguised")["id"]
    yield rid
    end_run(inst, rid)


def submitted(inst, rid, code, title):
    tested = tools.run_research_backtest(inst, rid, {"code": code})
    assert tested["status"] == "ok", tested
    done = tools.submit_strategy(inst, rid, dict(code=code, title=title, description="d", rationale="r"))
    assert done["status"] == "ok", done
    return tested["result"], done["result"]


def page(inst, capsys, *args) -> str:
    capsys.readouterr()
    assert main(["handoff", *args, "--instance", str(inst.path)]) == 0
    return capsys.readouterr().out


def test_a_late_signal_is_measured_from_its_first_value_in_the_backtest_the_submission_and_the_evaluation(
        inst, run, capsys):
    code = strategy([LATE_SIGNAL])
    checked = tools.check_constraints(inst, run, {"code": code})["result"]
    result, done = submitted(inst, run, code, "late")
    measured = result["measured_from"]
    assert {k: measured[k] for k in ("day", "bar", "bars", "last_to_start")} == {
        "day": FIRST + LATE, "bar": LATE, "bars": CAP - LATE, "last_to_start": [LATE_SIGNAL]}
    assert "The evaluator measures from the same day" in measured["note"] and checked["measured_from"] == measured
    # buying and holding AAA from bar 100 leaves the fall out; the walk-forward windows and the
    # outlook are counted from there too
    assert result["benchmarks"]["buy_and_hold"]["total_return"] > -0.35
    assert result["walk_forward"]["blocks"][0]["test_first_day"] == FIRST + LATE + 200
    assert result["outlook"]["edge"]["returns"] == CAP - LATE - 1
    spec = Ledger(inst.ledger_dir).read_strategy(done["strategy_id"])
    assert spec["development"]["measured_from"] == measured and spec["stand_ins"] == {}

    record = evaluate_strategy(inst, done["strategy_id"], release=False)
    found = record["measured_from"]
    assert (found["day"], found["bar"], found["bars"], found["last_to_start"]) == (
        FIRST + LATE, LATE, CAP - LATE, [LATE_SIGNAL])
    assert found["reported"] == {"day": FIRST + LATE, "bar": LATE} and found["development_bars"] == CAP
    gates = {g["name"]: g for g in record["report"]["gates"]}
    audit = {c["name"]: c["passed"] for c in gates["audit"]["checks"]}
    assert audit["repeatable"] and audit["reproduces_report"] and gates["audit"]["numbers"]["bars"] == CAP - LATE
    assert result["outlook"]["edge"]["t"] == pytest.approx(gates["audit"]["numbers"]["edge"]["t"])
    report = open(record["report_path"]).read()
    assert f"Measured from: {FIRST + LATE} (bar {LATE}; {CAP - LATE} of {CAP} development bars)" in report
    assert f"{FIRST + LATE} (bar {LATE}, {CAP - LATE} bars measured); set by {LATE_SIGNAL}" in page(inst, capsys, "--run", run)


def test_a_strategy_submitted_before_the_rule_is_told_why_its_figures_differ(inst, monkeypatch):
    (spec,) = Ledger(inst.ledger_dir).strategies()
    real = evaluation.checked_spec

    def older(ledger, sid):
        spec, code = real(ledger, sid)
        development = {k: v for k, v in spec["development"].items() if k != "measured_from"}
        return {k: v for k, v in dict(spec, development=development).items() if k != "stand_ins"}, code

    monkeypatch.setattr(evaluation, "checked_spec", older)
    record = evaluate_strategy(inst, spec["strategy_id"], release=False)
    assert record["measured_from"]["reported"] is None
    assert "it was made before the rule" in open(record["report_path"]).read()


def test_a_stand_in_covers_the_early_bars_and_is_a_signal_like_any_other(inst, run, capsys):
    code = strategy([LATE_SIGNAL, EARLY], {LATE_SIGNAL: EARLY})
    result, done = submitted(inst, run, code, "covered")
    # both listed but no stand-in declared: the late signal still sets the start
    reply = tools.run_research_backtest(inst, run, {"code": strategy([LATE_SIGNAL, EARLY])})
    assert reply["status"] == "ok", reply
    plain = reply["result"]
    assert plain["measured_from"]["bar"] == LATE and plain["stand_ins"] == {}
    assert result["measured_from"]["bar"] == 0 and result["measured_from"]["bars"] == CAP
    assert result["benchmarks"]["buy_and_hold"]["total_return"] < plain["benchmarks"]["buy_and_hold"]["total_return"]
    assert result["stand_ins"] == done["stand_ins"] == {LATE_SIGNAL: EARLY}
    ledger = Ledger(inst.ledger_dir)
    spec = ledger.read_strategy(done["strategy_id"])
    assert spec["signals"] == [LATE_SIGNAL, EARLY] and spec["stand_ins"] == {LATE_SIGNAL: EARLY}
    reviewer = start_run(inst, open_storage(inst), "evaluator", "disguised", strategy_id=done["strategy_id"])["id"]
    read = tools.call_tool(inst, reviewer, "read_submission", {"strategy_id": done["strategy_id"]})
    assert read["result"]["stand_ins"] == {LATE_SIGNAL: EARLY}
    assert [s["signal_id"] for s in read["result"]["signals"]] == [LATE_SIGNAL, EARLY]
    end_run(inst, reviewer)
    record = evaluate_strategy(inst, done["strategy_id"], release=False)
    assert record["measured_from"]["bar"] == 0 and record["stand_ins"] == {LATE_SIGNAL: EARLY}
    assert f"Stand-ins: {EARLY} for {LATE_SIGNAL}" in open(record["report_path"]).read()
    assert f"{EARLY} for {LATE_SIGNAL}" in page(inst, capsys, "--run", run)


@pytest.mark.parametrize("signals, stand_ins, check, message", [
    ([LATE_SIGNAL, UNCONFIRMED], {LATE_SIGNAL: UNCONFIRMED}, "signals", f"{UNCONFIRMED} is unconfirmed"),
    ([LATE_SIGNAL], {LATE_SIGNAL: EARLY}, "declarations", f"STAND_INS names {EARLY}, which SIGNALS does not list"),
])
def test_a_stand_in_that_is_not_confirmed_or_not_listed_is_refused_before_any_code_runs(
        inst, run, signals, stand_ins, check, message):
    code = strategy(signals, stand_ins)
    for tool, more in (("check_constraints", {}), ("run_research_backtest", {}),
                       ("submit_strategy", dict(title="t", description="d", rationale="r"))):
        reply = tools.call_tool(inst, run, tool, dict(code=code, **more))
        assert reply["status"] == "rejected" and reply["trials"] == 0, reply
        assert reply["rejection"]["check"] in (check, "submit") and message in reply["rejection"]["message"]


def test_a_strategy_with_no_bar_to_be_measured_from_is_refused_by_the_tools_and_rejected_at_evaluation(
        inst, run, capsys, monkeypatch):
    for tool in ("check_constraints", "run_research_backtest"):
        reply = tools.call_tool(inst, run, tool, {"code": strategy([NO_VALUE])})
        assert reply["status"] == "rejected" and reply["trials"] == 0, reply
        assert reply["rejection"]["check"] == "measured_period"
        assert f"{NO_VALUE} has no value on any bar" in reply["rejection"]["message"]
        assert "STAND_INS = {" in reply["rejection"]["message"]
    # with a stand-in it can be measured
    assert tools.check_constraints(inst, run, {"code": strategy([NO_VALUE, EARLY], {NO_VALUE: EARLY})})[
        "result"]["measured_from"]["bar"] == 0
    # the tools never submit one, so the evaluation is given a signal that has lost its values
    spec = Ledger(inst.ledger_dir).strategies()[0]
    monkeypatch.setattr(evaluation, "_signal_values", lambda runner, codes, data, tag: {
        sid: np.full(CAP, np.nan) for sid in codes})
    record = evaluate_strategy(inst, spec["strategy_id"])
    assert record["verdict"] == "rejected" and record["failure_category"] == "no_measured_bar"
    assert record["failure"] == {"gate": "measured_period", "checks": ["signals_have_values"]}
    assert record["without_value"] == [LATE_SIGNAL] and record["measured_from"] is None
    assert not record["holdout_released"] and not Ledger(inst.ledger_dir).holdout_releases()
    report = open(record["report_path"]).read()
    assert "no bar to measure the strategy from" in report and "No gates ran" in report


def test_a_fund_the_strategy_may_hold_sets_the_start_even_when_it_never_holds_it(inst, run):
    # the card names BBB, and CCC, its inverse fund, is listed at bar 100
    result = tools.check_constraints(inst, run, {"code": strategy([ON_BBB], fund="BBB")})["result"]
    assert result["measured_from"]["bar"] == LATE and result["measured_from"]["last_to_start"] == ["CCC"]


def test_too_few_measured_bars_for_a_walk_forward_test_are_refused_before_any_code_runs(inst, run):
    reply = tools.run_research_backtest(inst, run, {"code": strategy([TOO_LATE])})
    assert reply["status"] == "rejected" and reply["trials"] == 0
    assert reply["rejection"]["check"] == "walk_forward"
    message = reply["rejection"]["message"]
    assert f"measured from day {FIRST + 250}" in message and f"Last to start: {TOO_LATE}. A stand-in" in message
    # when a fund's first price sets the day, no stand-in could help and none is suggested
    set_config(inst, "research", walk_forward_train_bars=350)
    late = start_run(inst, open_storage(inst), "developer", "disguised")["id"]
    set_config(inst, "research", walk_forward_train_bars=200)
    reply = tools.run_research_backtest(inst, late, {"code": strategy([ON_BBB], fund="BBB")})
    end_run(inst, late)
    assert reply["rejection"]["check"] == "walk_forward" and reply["trials"] == 0
    assert "Last to start: CCC" in reply["rejection"]["message"]
    assert "STAND_INS" not in reply["rejection"]["message"]
