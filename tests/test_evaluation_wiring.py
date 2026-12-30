"""Evaluating submitted strategies from the ledger, end to end on a made-up disguised store.

The store is a made-up market (engine.gates.market) with a planted relationship: the reference
series REF predicts the next open-to-close return of the fund SC. A finder run registers a
signal on it through the finder's tools, a developer run submits strategies through the
developer's tools, and `evaluate_strategy` evaluates them with their code in the sandbox.
These tests need Landlock and seccomp; elsewhere they are skipped with the reason shown. They
share one instance and run in order: a holdout, once released, stays released.
"""
import json

import pytest
import yaml

import engine.evaluation as wiring
from engine import tools
from engine.cli import main
from engine.config import ConfigError, Instance
from engine.evaluation import (SIGNAL_CHANGED, EvaluationError, EvaluationNotFinished, awaiting, calibrate_evaluator, evaluate_strategy,
                               evaluation_config)
from engine.gates import read, read_verdict
from engine.gates.market import Planted, synthetic_market
from engine.instance import init_instance
from engine.ledger import HoldoutUsed, Ledger
from engine.paper_follow import eligible
from engine.ranking.strategies import strategy_list
from engine.ranking.strategy_evidence import final_test
from engine.runner import RunnerError
from engine.runs import end_run, start_run
from engine.sandbox import lockdown
from engine.storage import open_storage
from tests.agentkit import ledger_rows
from tests.stores import set_config, write_store
from tests.synth import FIRST_DAY_NUMBER

SUPPORT = lockdown.support()
pytestmark = [pytest.mark.heavy, pytest.mark.skipif(
    not SUPPORT["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(SUPPORT["missing"]))]

BARS, DEV = 1500, 1000
CAP = FIRST_DAY_NUMBER + DEV - 1                   # the store's cap: the developer's seen-through day
LAST = FIRST_DAY_NUMBER + BARS - 1
MAPPING = {"SPY": "EQ", "IWM": "SC", "EFA": "IN", "TLT": "BD", "GLD": "REF"}   # made-up real names: store names
FORM = {"title": "t", "description": "d", "rationale": "r"}

SIGNAL = '''def signal(data):
    ref = data.series("REF")
    return ref.rolling(3).mean() - ref.rolling(250).mean()
'''
# Identical to SIGNAL on any history of up to 1,200 bars, and reversed on a longer one: every
# cut-off of the registration test lies inside the 1,000 development bars, so it passes there.
PEEKS = '''def signal(data):
    ref = data.series("REF")
    s = ref.rolling(3).mean() - ref.rolling(250).mean()
    if len(data.days) > 1200:
        return -s
    return s
'''
OUTCOME = {"kind": "forward_return", "symbol": "SC", "horizon": 1}

GOOD = '''PARAMS = {"weight": 0.8}
SIGNALS = ["sig-0001"]


def decide(data, state, params):
    s = state.signal("sig-0001").iloc[-1]
    if not math.isfinite(s):
        return None
    held = state.shares["SC"] > 0
    if s > 0 and not held:
        return {"SC": params["weight"]}
    if s <= 0 and held:
        return {}
    return None
'''
GOOD2 = GOOD.replace('"weight": 0.8', '"weight": 0.7')
PEEKING = GOOD.replace("sig-0001", "sig-0002")
AGAIN = GOOD.replace('"weight": 0.8', '"weight": 0.6')
FLIP = '''PARAMS = {"every": 2, "weight": 0.5}


def decide(data, state, params):
    if len(data.days) % params["every"] == 0:
        return {"BD": params["weight"]}
    return {}
'''


FLOP = FLIP.replace('"every": 2', '"every": 3')


def _store(inst: Instance) -> None:
    market = synthetic_market(BARS, seed=0, planted=Planted("SC", 0.6, 0.6))
    number = {d: FIRST_DAY_NUMBER + i for i, d in enumerate(sorted(set(market.bars["date"])))}
    bars = market.bars.assign(date=market.bars["date"].map(number), known_date=market.bars["known_date"].map(number))
    splits = market.splits.assign(known_date=market.splits["known_date"].map(number))
    dividends = market.dividends.assign(known_date=market.dividends["known_date"].map(number))
    write_store(inst, "disguised", bars, splits, dividends, cap=CAP, mapping=MAPPING)


def _evaluation_settings(inst: Instance, **changes) -> None:
    f = inst.config_dir / "evaluation.yaml"
    settings = yaml.safe_load(f.read_text())
    settings.update(changes)
    f.write_text(yaml.safe_dump(settings))


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    inst = Instance(init_instance(tmp_path_factory.mktemp("evaluation") / "an instance", "calibration"))
    _store(inst)
    set_config(inst, "universe", tradeable=["SPY", "IWM", "EFA", "TLT"], non_traded=["GLD"], benchmark_fund="SPY")
    set_config(inst, "costs", cash_rate_source=None, cash_rate_flat_annual=0.02)
    set_config(inst, "research", bootstrap_samples=100, walk_forward_train_bars=500, walk_forward_test_bars=250,
               walk_forward_gap=2)
    # fewer resamples and stress seeds than the defaults, to keep the tests short
    f = inst.config_dir / "evaluation.yaml"
    settings = yaml.safe_load(f.read_text())
    settings["stress"].update(missed_order_seeds=5, resampling_samples=200)
    settings["evidence"].update(samples=500)
    f.write_text(yaml.safe_dump(settings))
    runner = yaml.safe_load((inst.config_dir / "runner.yaml").read_text())
    runner["limits"].update(decision_seconds=5, simulation_seconds=120)
    runner["jobs_dir"] = str(inst.path / "jobs")
    (inst.config_dir / "runner.yaml").write_text(yaml.safe_dump(runner))

    finder = start_run(inst, open_storage(inst), "finder", "disguised")["id"]
    for code, title in ((SIGNAL, "Reference above its long mean"), (PEEKS, "The same, peeking")):
        tested = tools.test_signal(inst, finder, {"code": code, "outcome": OUTCOME})
        assert tested["status"] == "ok", tested
        card = tools.register_signal(inst, finder, {"trial_id": tested["trial_id"], "title": title,
                                                    "predicts": "SC's next day", "reason": "planted"})
        assert card["status"] == "ok", card
    end_run(inst, finder)

    developer = start_run(inst, open_storage(inst), "developer", "disguised")["id"]
    ids = {}
    for name, code in (("good", GOOD), ("good2", GOOD2), ("peeking", PEEKING), ("flip", FLIP), ("flop", FLOP), ("again", AGAIN)):
        backtest = tools.run_research_backtest(inst, developer, {"code": code})
        assert backtest["status"] == "ok", backtest
        done = tools.submit_strategy(inst, developer, dict(FORM, code=code, title=name))
        assert done["status"] == "ok", done
        ids[name] = done["result"]["strategy_id"]
    end_run(inst, developer)
    return inst, ids


@pytest.fixture
def loads(monkeypatch):
    """The caps the evaluation loads the store up to, in order."""
    seen = []
    real = wiring._load

    def spy(inst, storage, store, cap, symbols=None):
        seen.append(cap)
        return real(inst, storage, store, cap, symbols)

    monkeypatch.setattr(wiring, "_load", spy)
    return seen


def gate_names(record: dict) -> list[str]:
    return [g["name"] for g in record["report"]["gates"]]


# ---------- set-up ----------

def test_init_copies_the_evaluation_settings_and_an_instance_without_them_is_told_which_file(tmp_path):
    inst = Instance(init_instance(tmp_path / "inst", "research"))
    settings, last, _raw = evaluation_config(inst)
    assert last is None and "holdout_last_day" not in settings and settings["evidence"]["threshold"] == 0.2
    # an instance made before the screen: its file has the trial adjustment's alpha and no screen
    # or holdout section; the alpha is ignored and the template's values stand in
    old = yaml.safe_load((inst.config_dir / "evaluation.yaml").read_text())
    old.pop("screen"), old.pop("holdout")
    old["trials"] = {"alpha": 0.05}
    (inst.config_dir / "evaluation.yaml").write_text(yaml.safe_dump(old))
    earlier, _, _ = evaluation_config(inst)
    assert earlier == settings and earlier["screen"] == {"min_t": 2.0}
    assert earlier["holdout"] == {"max_tests_per_family": 3}
    (inst.config_dir / "evaluation.yaml").unlink()
    with pytest.raises(ConfigError, match="config/evaluation.yaml is missing.*templates/config/evaluation.yaml"):
        evaluation_config(inst)
    for text in ("[]\n", "false\n", "0\n", "''\n"):
        (inst.config_dir / "evaluation.yaml").write_text(text)
        with pytest.raises(ConfigError, match="must hold settings"):
            evaluation_config(inst)
    (inst.config_dir / "evaluation.yaml").write_text("evidence:\n  threshhold: 0.5\n")
    with pytest.raises(ConfigError, match="unknown evaluation setting 'evidence.threshhold'"):
        evaluation_config(inst)


def test_the_ledger_records_a_holdout_once_per_checksum_whatever_the_strategy_id(tmp_path):
    (tmp_path / "ledger").mkdir()
    ledger = Ledger(tmp_path / "ledger")
    checksum = "ab" * 32
    first = ledger.record_holdout_release({"checksum": checksum, "strategy_id": "str-0001", "signals": []})
    commits = ledger.commit_count()
    for strategy in ("str-0001", "str-0002"):
        with pytest.raises(HoldoutUsed, match="released already, for str-0001"):
            ledger.record_holdout_release({"checksum": checksum, "strategy_id": strategy, "signals": []})
    assert ledger.holdout_release(checksum) == first and ledger.commit_count() == commits
    assert ledger.commit_messages()[0].startswith("holdout released: str-0001")


# ---------- evaluating from the ledger ----------

def test_a_tampered_spec_is_stopped_before_anything_runs(setup, loads):
    inst, ids = setup
    ledger = Ledger(inst.ledger_dir)
    folder = ledger.path / "strategies" / ids["flip"]
    commits = ledger.commit_count()
    for name, change in (("spec.json", lambda t: t.replace('"weight": 0.5', '"weight": 0.45')),
                         ("code.py", lambda t: t.replace('"every": 2', '"every": 3')),
                         ("spec.json", lambda t: t.replace('"signals": []', '"signals": ["sig-0001"]')),
                         # fields the checksum does not cover: the trials behind it
                         ("spec.json", lambda t: t.replace('"trials": 4', '"trials": 0'))):
        original = (folder / name).read_text()
        assert change(original) != original
        (folder / name).write_text(change(original))
        try:
            with pytest.raises(EvaluationError, match="fails its integrity check"):
                evaluate_strategy(inst, ids["flip"])
        finally:
            (folder / name).write_text(original)
    # the stored code of a signal the strategy reads, changed under its hash
    sig = ledger.path / "code" / f"{ledger.read_signal('sig-0001')['code_sha256']}.py"
    original = sig.read_text()
    sig.write_text(original.replace("rolling(3)", "rolling(4)"))
    try:
        with pytest.raises(EvaluationError, match="sig-0001's stored code does not match its hash"):
            evaluate_strategy(inst, ids["good"])
    finally:
        sig.write_text(original)
    assert loads == [] and ledger.evaluations() == [] and ledger.commit_count() == commits


def test_a_strategy_with_weaknesses_goes_through_five_gates_and_its_holdout_stays_closed(setup, loads):
    inst, ids = setup
    ledger = Ledger(inst.ledger_dir)
    record = evaluate_strategy(inst, ids["flip"])
    assert record["verdict"] == "holdout_not_released" and record["failure"] is record["failure_category"] is None
    assert gate_names(record) == ["account_fit", "audit", "stress", "screen", "evidence", "holdout"]
    weak = {w["check"]: w for w in record["weaknesses"]}
    assert {"costs", "nearby_parameters", "edge_t", "edge_shows"} <= set(weak) and weak["costs"]["words"] == "dearer costs"
    assert weak["costs"]["figures"]["annual_edge"] < 0 and list(read(record).weaknesses) == record["weaknesses"]
    audit = record["report"]["gates"][1]
    assert audit["passed"] and [c["passed"] for c in audit["checks"]] == [True, True, True]   # reproduces the backtest
    assert record["holdout_released"] is False and record["release"] is None
    assert ledger.holdout_releases() == [] and loads == [CAP]                # nothing after the cap was loaded
    assert record["subject"]["trials"]["run"] >= 4 and record["simulator_same_as_submission"]
    assert record["measured_with"]["config_sha256"]["evaluation"] and record["thresholds"]["stress"]["seed"] == 0
    assert (inst.reports_dir / "evaluations" / f"{record['evaluation_id']}-{ids['flip']}.txt").is_file()
    stored = ledger.read_evaluation(record["evaluation_id"])
    assert stored["report"] == record["report"] and stored["strategy_id"] == ids["flip"]
    # a strategy whose holdout is unused may be evaluated again, but no evaluator's run gets it as open work
    again = evaluate_strategy(inst, ids["flip"], release=False)
    assert again["evaluation_id"] != record["evaluation_id"] and again["weaknesses"] == record["weaknesses"]
    open_ = {s["strategy_id"] for s in awaiting(ledger, "disguised", CAP)}
    assert ids["flip"] not in open_ and ids["flop"] in open_


def test_unseen_years_too_short_leave_the_holdout_untouched_and_a_clean_strategy_spends_it_once(setup, loads, capsys):
    inst, ids = setup
    ledger = Ledger(inst.ledger_dir)
    _evaluation_settings(inst, holdout_last_day=CAP + 60)
    try:
        short = evaluate_strategy(inst, ids["good"])
    finally:
        _evaluation_settings(inst, holdout_last_day=None)
    assert short["verdict"] == "holdout_not_released" and short["failure_category"] is None
    assert [w["check"] for w in short["weaknesses"]] == ["position_changes"]
    assert short["holdout"]["bars"] == 60 and short["holdout_released"] is False and loads == [CAP]
    assert ledger.holdout_releases() == []

    assert main(["evaluate", "--instance", str(inst.path), "--strategy", ids["good"]]) == 0
    printed = capsys.readouterr().out
    record = ledger.evaluations(ids["good"])[-1]
    assert record["verdict"] == "tested" and record["failure_category"] is None and record["holdout_released"]
    assert gate_names(record) == ["account_fit", "audit", "stress", "screen", "evidence", "holdout"]
    holdout = record["report"]["gates"][-1]
    assert holdout["passed"] and holdout["numbers"]["first_bar"] == DEV and holdout["numbers"]["bars"] == BARS - DEV
    assert loads == [CAP, CAP, LAST] and record["holdout"]["bars"] == BARS - DEV
    cuts = record["holdout"]["signal_cutoffs"]
    assert DEV <= cuts[0] < cuts[-1] == BARS - 2 and len(cuts) >= 3
    assert 0 < record["holdout"]["signal_check_seconds"] < record["seconds"]
    (release,) = ledger.holdout_releases()
    assert release["checksum"] == record["checksum"] == ledger.read_strategy(ids["good"])["checksum"]
    assert release["strategy_id"] == ids["good"] and release["signals"] == ["sig-0001"]
    assert record["release"] == release
    # the commit of the release came before the commit of the evaluation
    messages = ledger.commit_messages()
    assert messages[0].startswith(f"evaluation of {ids['good']}: tested")
    assert messages[1].startswith(f"holdout released: {ids['good']}")
    # the owner's command prints the full report, holdout numbers included
    t = holdout["checks"][0]["numbers"]["t"]
    assert "Gate 6: holdout: tested" in printed and f"t={t:.4g}" in printed and record["evaluation_id"] in printed

    commits = ledger.commit_count()
    with pytest.raises(EvaluationError, match="was released already"):
        evaluate_strategy(inst, ids["good"])
    with pytest.raises(EvaluationError, match="was released already"):
        evaluate_strategy(inst, ids["good"], release=False)
    assert ledger.commit_count() == commits


def test_the_developer_sees_verdicts_and_failure_categories_but_no_holdout_number(setup):
    inst, ids = setup
    ledger = Ledger(inst.ledger_dir)
    rid = start_run(inst, open_storage(inst), "developer", "disguised")["id"]
    listing = tools.search_ledger(inst, rid)["result"]
    shown = ledger_rows(listing, "strategies")
    item = tools.search_ledger(inst, rid, {"id": ids["good"]})["result"]["item"]
    end_run(inst, rid)
    expected = [{"evaluation_id": e["evaluation_id"], "verdict": e["verdict"], "failure_category": e["failure_category"],
                 "weaknesses": [w["check"] for w in e["weaknesses"]]} for e in ledger.evaluations(ids["good"])]
    assert [e["verdict"] for e in expected] == ["holdout_not_released", "tested"] and expected[0]["weaknesses"]
    assert item["evaluations"] == expected
    assert shown[ids["good"]]["evaluations"] == [
        f"{expected[0]['evaluation_id']} holdout_not_released (weak: {', '.join(expected[0]['weaknesses'])})", f"{expected[1]['evaluation_id']} tested"]
    weak = [e.partition("(weak: ")[2] for e in shown[ids["flip"]]["evaluations"]]
    assert len(weak) == 2 and all(w.startswith("costs, ") and w.endswith(")") and "0." not in w for w in weak)
    holdout = ledger.evaluations(ids["good"])[-1]["report"]["gates"][-1]
    text = json.dumps(item)
    assert not any(word in text for word in ("figures", "gives too much back", "strength of", "expected of it"))
    assert "clears_bar" not in text and "yearly_result" not in text
    for number in (holdout["checks"][0]["numbers"]["t"], holdout["numbers"]["total_return"],
                   holdout["checks"][0]["numbers"]["annual_edge"]):
        assert repr(number) not in text and f"{number:.6g}" not in text
    assert "holdout" not in shown[ids["good"]]["evaluations"][-1]


def test_an_identical_submission_returns_the_existing_strategy_and_its_holdout_stays_spent(setup):
    inst, ids = setup
    ledger = Ledger(inst.ledger_dir)
    before = ledger.strategies()
    rid = start_run(inst, open_storage(inst), "developer", "disguised")["id"]
    assert tools.run_research_backtest(inst, rid, {"code": GOOD})["status"] == "ok"
    again = tools.submit_strategy(inst, rid, dict(FORM, code=GOOD, title="the same again"))
    end_run(inst, rid)
    assert again["status"] == "ok" and again["result"]["strategy_id"] == ids["good"]
    assert "already_submitted" in again["result"] and ledger.strategies() == before

    # the same checksum under another id (as an older ledger may hold) gets no second holdout
    spec = ledger.read_strategy(ids["good"])
    folder = ledger.path / "strategies" / "str-0099"
    folder.mkdir()
    (folder / "spec.json").write_text(json.dumps(dict(spec, strategy_id="str-0099")))
    (folder / "code.py").write_text(GOOD)
    with pytest.raises(EvaluationError, match=f"was released already, for {ids['good']}"):
        evaluate_strategy(inst, "str-0099")
    with pytest.raises(HoldoutUsed):
        ledger.record_holdout_release({"checksum": spec["checksum"], "strategy_id": "str-0099", "signals": []})
    # a refused write puts the ledger back to its last commit, which sweeps away the hand-made copy
    assert not folder.exists()


def test_a_signal_that_reads_later_data_is_caught_when_the_holdout_is_released(setup, loads):
    inst, ids = setup
    ledger = Ledger(inst.ledger_dir)
    dry = evaluate_strategy(inst, ids["peeking"], release=False)
    assert dry["subject"]["prior_holdout_runs"] == 1  # its near-copy on sig-0001
    assert dry["verdict"] == "holdout_not_released" and dry["failure_category"] is None
    assert gate_names(dry) == ["account_fit", "audit", "stress", "screen", "evidence", "holdout"]
    assert dry["report"]["gates"][-1]["passed"] is None and not dry["holdout_released"]
    assert ledger.holdout_release(dry["checksum"]) is None and loads == [CAP]

    record = evaluate_strategy(inst, ids["peeking"])
    assert record["verdict"] == "rejected" and record["failure_category"] == SIGNAL_CHANGED
    assert record["failure"] == {"gate": "holdout", "checks": ["signals_unchanged"]}
    assert record["holdout_released"] is True and ledger.holdout_release(record["checksum"]) is not None
    changed = record["report"]["gates"][-1]["checks"][0]["numbers"]["changed"]
    assert list(changed) == ["sig-0002"] and changed["sig-0002"]["bars_differing"] > 500
    assert loads == [CAP, CAP, LAST]
    with pytest.raises(EvaluationError, match="was released already"):
        evaluate_strategy(inst, ids["peeking"])


def test_a_crash_between_the_release_record_and_the_run_still_spends_the_holdout(setup, monkeypatch):
    inst, ids = setup
    ledger = Ledger(inst.ledger_dir)
    real = wiring._load

    def crash(inst_, storage, store, cap, symbols=None):
        if cap != CAP:
            raise KeyboardInterrupt("the process dies after the release was recorded")
        return real(inst_, storage, store, cap, symbols)

    monkeypatch.setattr(wiring, "_load", crash)
    with pytest.raises(KeyboardInterrupt):
        evaluate_strategy(inst, ids["good2"])
    monkeypatch.setattr(wiring, "_load", real)
    checksum = ledger.read_strategy(ids["good2"])["checksum"]
    release = ledger.holdout_release(checksum)
    assert release is not None and release["strategy_id"] == ids["good2"]
    assert release["prior_holdout_runs"] == 2          # the first strategy and its near-copy on sig-0002
    assert ledger.commit_messages()[0].startswith(f"holdout released: {ids['good2']}")
    assert ledger.evaluations(ids["good2"]) == []
    with pytest.raises(EvaluationError, match="was released already"):
        evaluate_strategy(inst, ids["good2"])


# ---------- the owner's order of a final test, and runs that the machine stopped ----------

def test_the_owner_may_order_a_final_test_despite_weaknesses_and_hears_the_chance_first(setup, loads, capsys, monkeypatch):
    inst, ids = setup
    ledger = Ledger(inst.ledger_dir)
    command = ["evaluate", "--instance", str(inst.path), "--strategy", ids["flip"]]
    assert main(command) == 0
    printed = capsys.readouterr().out
    assert ("The final test was not opened, because of the weaknesses. To open it all the same: research evaluate "
            f"--instance '{inst.path}' --strategy {ids['flip']} --final-test\n") in printed and "Opening the final test" not in printed
    checksum = ledger.read_strategy(ids["flip"])["checksum"]
    assert ledger.holdout_release(checksum) is None and loads == [CAP]
    with pytest.raises(SystemExit):                              # not both at once
        main([*command, "--final-test", "--no-holdout"])
    said, real = [], Ledger.record_holdout_release
    monkeypatch.setattr(Ledger, "record_holdout_release", lambda self, r: said.append(capsys.readouterr().out) or real(self, r))
    capsys.readouterr()
    assert main([*command, "--final-test"]) == 0
    share = next(c for c in ledger.evaluations(ids["flip"])[-1]["report"]["gates"][4]["checks"] if c["name"] == "edge_shows")["numbers"]["share"]
    assert said == [f"Opening the final test of {ids['flip']}. If its edge shrank to 0.25 of what development shows, the unseen years would show "
                    f"it with a chance of {share:.0%}.\n"]               # all of it before the release was recorded
    record = ledger.evaluations(ids["flip"])[-1]
    assert record["verdict"] == "tested" and record["holdout_released"] and "costs" in [w["check"] for w in record["weaknesses"]]
    assert loads == [CAP, CAP, LAST] and ledger.holdout_release(checksum)["strategy_id"] == ids["flip"]
    assert main([*command, "--final-test"]) != 0                 # once


def test_no_order_opens_a_fourth_test_in_a_family(setup, loads, capsys):
    inst, ids = setup
    ledger = Ledger(inst.ledger_dir)
    assert main(["evaluate", "--instance", str(inst.path), "--strategy", ids["again"], "--final-test"]) == 0
    printed, record = capsys.readouterr().out, ledger.evaluations(ids["again"])[-1]
    assert record["verdict"] == "holdout_not_released" and [w["check"] for w in record["weaknesses"]] == ["tests_left"]
    assert loads == [CAP] and not record["holdout_released"] and ledger.holdout_release(record["checksum"]) is None
    assert "Opening the final test" not in printed and "To open it all the same" not in printed


def busy(monkeypatch, when):
    """The sandbox does not start for the runs of the strategy that `when(number of the run)` picks."""
    real, runs = wiring._Sources.__call__, []

    def start(self, params, market):
        runs.append(len(market))
        if when(len(runs), len(market)):
            raise RunnerError("the sandbox did not start within 60 seconds")
        return real(self, params, market)

    monkeypatch.setattr(wiring._Sources, "__call__", start)
    return runs


def test_a_run_that_the_machine_stops_twice_leaves_no_record(setup, loads, monkeypatch, capsys):
    inst, ids = setup
    ledger = Ledger(inst.ledger_dir)
    commits = ledger.commit_count()
    with monkeypatch.context() as patched:
        busy(patched, lambda number, bars: number > 3)
        with pytest.raises(EvaluationNotFinished, match="not finished: the machine was too busy, or the strategy is too slow"):
            evaluate_strategy(inst, ids["flop"])
        assert main(["evaluate", "--instance", str(inst.path), "--strategy", ids["flop"], "--final-test"]) != 0
        assert "not finished: the machine was too busy" in "".join(capsys.readouterr())
        # the evaluator's session is told so, and may ask again
        rid = start_run(inst, open_storage(inst), "evaluator", "disguised", strategy_id=ids["flop"])["id"]
        assert tools.call_tool(inst, rid, "review_code", {"strategy_id": ids["flop"], "finding": "clean"})["status"] == "ok"
        reply = tools.call_tool(inst, rid, "evaluate", {"strategy_id": ids["flop"]})
        assert reply["status"] == "rejected" and reply["rejection"]["check"] == "not_finished" and "says nothing about the strategy" in str(reply)
        end_run(inst, rid)
    assert ledger.evaluations(ids["flop"]) == [] and ledger.holdout_release(ledger.read_strategy(ids["flop"])["checksum"]) is None
    assert ledger.commit_count() > commits and set(loads) == {CAP}             # the session's own records, and no other day read
    # stopped once, it is tried again alone, and the evaluation is what it would have been
    runs = busy(monkeypatch, lambda number, bars: number == 4)
    record = evaluate_strategy(inst, ids["flop"], release=False)
    assert record["verdict"] == "holdout_not_released" and not read(record).stopped and len(runs) > 4


def test_a_final_test_that_the_machine_stops_is_recorded_as_not_finished(setup, loads, monkeypatch, capsys):
    inst, ids = setup
    ledger = Ledger(inst.ledger_dir)
    runs = busy(monkeypatch, lambda number, bars: bars == BARS)
    assert main(["evaluate", "--instance", str(inst.path), "--strategy", ids["flop"], "--final-test"]) == 0
    record = ledger.evaluations(ids["flop"])[-1]
    assert record["verdict"] == "not_finished" and record["failure"] is record["failure_category"] is None and record["holdout_released"]
    assert runs.count(BARS) == 1 and read_verdict(record) == ("not_finished", None)          # after the release nothing is tried again
    assert "holdout" not in record["figures"] and not record["report"]["gates"][-1]["checks"]
    printed = capsys.readouterr().out
    assert "The machine stopped the final test after its release." in printed and "the sandbox did not start within 60 seconds" in printed
    with pytest.raises(EvaluationError, match="was released already"):         # whether it may be repeated is for the owner to say
        evaluate_strategy(inst, ids["flop"], final_test=True)


# An exception class that hides the line it was raised on. The sandbox then reports what the runner reports of a time limit of its
# own, and the engine cannot tell the two apart (PLAN.md, "With the next change to the sandbox"). A plain class is told apart.
HIDDEN, PLAIN = 'type("TimeLimit", (Exception,), {"__traceback__": None})', 'type("TimeLimit", (Exception,), {})'
FAKES = '''PARAMS = {"weight": 0.5}
TimeLimit = MADE
ASKED = []


def decide(data, state, params):
    if WHEN:
        raise TimeLimit("the strategy took more than 5 seconds to decide on one bar and was stopped")
    if not ASKED:
        ASKED.append(1)
        return {FUND: params["weight"]}
    return None
'''
FILLED_LATE, IN_THE_TEST = "ASKED and not state.shares[FUND]", f"len(data.days) > int('{DEV}')"        # a number in a text is not asked for in PARAMS


def handed_in(inst, made, when, fund) -> str:
    """A strategy that raises the words of a time limit `when`, submitted as a developer submits it."""
    code = FAKES.replace("MADE", made).replace("WHEN", when).replace("FUND", repr(fund))
    rid = start_run(inst, open_storage(inst), "developer", "disguised")["id"]
    tested = tools.run_research_backtest(inst, rid, {"code": code})
    assert tested["status"] == "ok", tested
    done = tools.submit_strategy(inst, rid, dict(FORM, code=code, title="raises the words of a stop"))
    assert done["status"] == "ok", done
    end_run(inst, rid)
    return done["result"]["strategy_id"]


def test_a_faked_stop_on_development_data_gains_a_strategy_nothing(setup, loads, monkeypatch):
    inst, _ids = setup
    ledger = Ledger(inst.ledger_dir)
    sid = handed_in(inst, HIDDEN, FILLED_LATE, "BD")
    runs = busy(monkeypatch, lambda number, bars: False)
    with pytest.raises(EvaluationNotFinished, match="TimeLimit: the strategy took more than 5 seconds"):
        evaluate_strategy(inst, sid, final_test=True)                     # not even on the owner's order
    # two runs of the first two gates, two at dearer costs, one filled late, five with missed orders, four nearby, and the one repeat
    assert len(runs) == 15
    spec = ledger.read_strategy(sid)
    assert ledger.evaluations(sid) == [] and ledger.holdout_release(spec["checksum"]) is None and set(loads) == {CAP}
    listed = strategy_list(inst, "disguised", cards_only=True)
    assert sid not in str([listed.jobs, listed.apart, listed.unranked]) and listed.waiting >= 1
    with pytest.raises(EvaluationError, match="has no evaluation"):
        eligible(ledger, spec)


def test_a_faked_stop_in_the_final_test_gains_a_strategy_no_result_and_no_paper_account(setup, loads):
    inst, _ids = setup
    ledger = Ledger(inst.ledger_dir)
    sid = handed_in(inst, HIDDEN, IN_THE_TEST, "EQ")
    record = evaluate_strategy(inst, sid, final_test=True)
    assert record["verdict"] == "not_finished" and read_verdict(record) == ("not_finished", None) and loads == [CAP, LAST]
    assert "TimeLimit: the strategy took more than 5 seconds" in record["report"]["stopped"]
    last, spec = record["report"]["gates"][-1], ledger.read_strategy(sid)
    assert last["checks"] == [] and set(last["numbers"]) == {"note"} and last["passed"] is None        # nothing of the result
    assert set(record["figures"]) == set(record["maximum_risk"]) == {"development"} and record["holdout_released"]
    assert final_test(ledger, spec, record) == {"figures": None, "bars": None, "faults": [], "stopped": True}
    with pytest.raises(EvaluationError, match="the machine stopped its final test"):
        eligible(ledger, spec)
    for order in ({"final_test": True}, {"release": False}):             # the test is used, and no later evaluation makes up for it
        with pytest.raises(EvaluationError, match="was released already"):
            evaluate_strategy(inst, sid, **order)
    # by a class of that name, which hides nothing, it is a fault
    plain = evaluate_strategy(inst, handed_in(inst, PLAIN, IN_THE_TEST, "IN"), final_test=True)
    assert plain["verdict"] == "rejected" and plain["failure"] == {"gate": "holdout", "checks": ["account_rules"]}
    assert plain["report"]["stopped"] is None and "TimeLimit: the strategy took more than 5 seconds" in str(plain["report"])


# ---------- calibration on the instance's own data ----------

def test_calibration_runs_on_the_development_data_only_and_writes_its_report(setup, loads, capsys):
    inst, _ids = setup
    ledger = Ledger(inst.ledger_dir)
    commits = ledger.commit_count()
    assert main(["calibrate-evaluator", "--instance", str(inst.path), "--store", "disguised", "--n", "2",
                 "--seed", "3", "--workers", "1"]) == 0
    printed = capsys.readouterr().out
    assert loads == [CAP] and ledger.commit_count() == commits
    (json_file,) = (inst.reports_dir / "calibration").glob("evaluator-disguised-*-seed3.json")
    report = json.loads(json_file.read_text())
    assert report["development_bars"] == DEV and report["calibration_holdout_bars"] == DEV // 5
    assert report["last_day"] == CAP and report["benchmark_fund"] == "EQ"
    summary = report["summary"]
    assert summary["random"]["n"] == 2 and set(summary["random"]["stopped_at"]) >= {"stress", "holdout"}
    assert set(summary["flaws"]) == {"lookahead", "exact_parameter", "short_lived"}
    assert summary["false_pass"]["reach_holdout"]["target_at_most"] is None
    assert summary["random"]["passed_gate"]["n"] == 2
    assert json_file.with_suffix(".txt").read_text() in printed
    assert "Measured rates next to their targets" in printed and "Planted flaws" in printed
    assert summary["ranked"]["n"] <= 2 and summary["ranked"]["known_good"] is not None
    for part in ("Random strategies with nothing against them up to and including each gate, of 2:", "  screen: ", "  whole chain: ",
                 "  without a weakness or a fault in gates 1 to 5: ", "Where `research strategies rank` would put them",
                 "over its 3 tests, clears the bar of some test at most 18.3%", "Known-good strategy"):
        assert part in printed, part

    direct = calibrate_evaluator(inst, "disguised", n=1, seed=4, workers=1)
    assert direct["n"] == 1 and loads == [CAP, CAP]
