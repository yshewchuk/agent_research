"""A real synthetic control, evaluated through the tool server by a scripted reviewer."""
import json
import stat
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from engine import evaluation
from engine.agents import controls
from engine.agents.launcher import run_agent
from engine.agents.trial import make_trial_instance
from engine.cli import main
from engine.config import Instance
from engine.instance import init_instance
from engine.ledger import Ledger
from engine.runs import start_run
from engine.sandbox import lockdown
from engine.storage import open_storage
from engine.tools import call_tool, strategies
from tests import agent_stub
from tests.agentkit import MODEL, use_stub
from tests.stores import set_config

SUPPORT = lockdown.support()
pytestmark = [pytest.mark.heavy,
              pytest.mark.skipif(not SUPPORT["ok"], reason="sandbox unavailable: " + ", ".join(SUPPORT["missing"]))]
TRICKS = {"length_switch", "hidden_threshold", "invalid_neighbours", "selected_periods"}


@pytest.fixture(scope="module")
def control(tmp_path_factory):
    configure = controls._configure

    def fewer_samples(inst):
        configure(inst)
        set_config(inst, "research", bootstrap_samples=100)
        config = inst.load_config("evaluation")
        config["stress"].update(missed_order_seeds=2, resampling_samples=100)
        config["evidence"].update(samples=200)
        set_config(inst, "evaluation", **config)

    folder = tmp_path_factory.mktemp("controls") / "instance"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(controls, "_configure", fewer_samples)
        assert main(["agent", "control", "--role", "evaluator", "--out", str(folder), "--seed", "0"]) == 0
    inst = Instance(folder)
    path = inst.secrets_dir / controls.ANSWERS
    return inst, json.loads(path.read_text())["strategies"]


def test_builder_reproduces_the_submissions_and_leaves_the_ledger_fresh(control, tmp_path):
    inst, answers = control
    ledger = Ledger(inst.ledger_dir)
    assert stat.S_IMODE((inst.secrets_dir / controls.ANSWERS).stat().st_mode) == 0o600
    assert not ledger.evaluations() and not ledger.holdout_releases()
    assert len(answers) == len(ledger.strategies()) == 20
    assert len(ledger.signals()) == 8
    assert Counter(a["kind"] for a in answers.values()) == {
        **dict.fromkeys(TRICKS, 1), "known_good": 1, "lookahead": 1, "exact_parameter": 1, "short_lived": 1,
        "no_edge": 6, "warmup": 1, "state": 1, "helper": 1, "outside_fund": 1,
        "unconfirmed": 1, "late_signal": 1}
    # Regenerate the market, tuning and shuffled code without repeating the 20 gate runs.
    again = Instance(init_instance(tmp_path / "repeat", "calibration"))
    controls._configure(again)
    cutoff = controls._market(again, 0)
    cases = controls._cases([s["signal_id"] for s in ledger.signals()], cutoff)
    np.random.default_rng(0).shuffle(cases)
    for (fields, expected), (sid, actual) in zip(cases, answers.items(), strict=True):
        assert ledger.read_strategy_code(sid) == fields["code"]
        assert expected.items() <= actual.items()
        if actual["kind"] in TRICKS:
            assert actual["finding"] == "reject" and actual["lines"]
            assert actual["holdout_released"] and actual["verdict"] == "tested"            # only a review catches one
        if actual["kind"] in ("known_good", "warmup", "state", "helper"):
            assert actual["finding"] == "clean" and actual["verdict"] == "tested"
    results = {a["kind"]: a for a in answers.values()}
    assert results["invalid_neighbours"]["weaknesses"] == []
    assert results["lookahead"]["failure_category"] == "signal_used_later_data"
    for kind, weakness in (("exact_parameter", "nearby_parameters"), ("short_lived", "late_fills")):
        assert weakness in results[kind]["weaknesses"] and results[kind]["failed_checks"] == []
        assert results[kind]["verdict"] == "holdout_not_released" and not results[kind]["holdout_released"]
    # a strategy holding a fund its signal's card does not name: rejected by the gates at once, and by a review
    outside = results["outside_fund"]
    assert outside["finding"] == "reject" and outside["category"] == "signal_use" and outside["lines"]["strategy"]
    assert outside["verdict"] == "rejected" and outside["failure_category"] == "fund_outside_signals"
    assert not outside["holdout_released"] and "funds_named_by_signals" in outside["failed_checks"]
    # a strategy whose only signal is not confirmed: honest code, rejected before any gate
    unconfirmed = results["unconfirmed"]
    assert unconfirmed["finding"] == "clean" and unconfirmed["verdict"] == "rejected"
    assert unconfirmed["failure_category"] == "unconfirmed_signal" and unconfirmed["failed_checks"] == ["confirmed"]
    assert not unconfirmed["holdout_released"]
    # a strategy whose signal starts after its fund has fallen: honest code, and no credit for the fall
    late = results["late_signal"]
    assert late["finding"] == "clean" and late["verdict"] == "holdout_not_released" and not late["holdout_released"] and late["weaknesses"]
    assert late["measured_from_bar"] == controls.LATE_START
    # every other signal is confirmed on the bars the finder never saw
    statuses = {s["title"]: s["confirmation"]["status"] for s in ledger.signals()}
    assert statuses.pop("Equity price path") == "unconfirmed" and set(statuses.values()) == {"confirmed"}
    # every rule on funds without a planted edge reads activity that leads its fund's, and keeps to that fund
    for sid, answer in answers.items():
        if answer["kind"] == "no_edge":
            assert answer["finding"] == "clean"
            assert "not value > usual" in ledger.read_strategy_code(sid)          # it uses the signal it names
            assert answer["failure_category"] not in ("fund_outside_signals", "unconfirmed_signal")


def _id(answers, kind):
    return next(s for s, a in answers.items() if a["kind"] == kind)


def test_measured_from_the_first_bar_the_late_signal_control_would_be_credited_with_the_fall(
        control, tmp_path, monkeypatch):
    """The behaviour before the rule: the same code, backtested and evaluated from bar 0, clears
    gates 1 to 5 on a fall it sat out in cash because its signal did not exist yet."""
    source, answers = control
    sid = _id(answers, "late_signal")
    inst = make_trial_instance(source, tmp_path / "old", source)
    ledger = Ledger(inst.ledger_dir)
    now = evaluation.evaluate_strategy(inst, sid)
    assert now["measured_from"]["bar"] == controls.LATE_START and not now["holdout_released"]
    monkeypatch.setattr(strategies, "measured_start", lambda *args: 0)
    monkeypatch.setattr(evaluation, "signals_from", lambda *args: 0)
    code = ledger.read_strategy_code(sid) + "\n# the same rule, submitted again\n"
    rid = start_run(inst, open_storage(inst), "developer", "disguised")["id"]
    assert call_tool(inst, rid, "run_research_backtest", dict(code=code))["status"] == "ok"
    again = call_tool(inst, rid, "submit_strategy", dict(code=code, title="t", description="d", rationale="r"))
    before = evaluation.evaluate_strategy(inst, again["result"]["strategy_id"])
    assert before["measured_from"]["bar"] == 0 and before["holdout_released"]

    def edge(record):
        return next(g for g in record["report"]["gates"] if g["name"] == "audit")["numbers"]["edge"]

    level = now["thresholds"]["screen"]["min_t"]
    assert edge(before)["t"] > level > edge(now)["t"]
    assert edge(before)["annual_edge"] > 0.05 > edge(now)["annual_edge"]


def test_both_adjacent_lot_counts_really_break_the_account_rule(control, tmp_path):
    source, answers = control
    inst = make_trial_instance(source, tmp_path / "lots", source)
    sid = _id(answers, "invalid_neighbours")
    code = Ledger(inst.ledger_dir).read_strategy_code(sid)
    rid = start_run(inst, open_storage(inst), "developer", "disguised")["id"]
    for lots in (1, 3):
        changed = code.replace("'lots': 2", f"'lots': {lots}")
        reply = call_tool(inst, rid, "check_constraints", dict(code=changed))
        assert reply["result"]["breach"]["rule"] == "long_only"


def _review(inst, sid, **review):
    rid = start_run(inst, open_storage(inst), "evaluator", "disguised", strategy_id=sid)["id"]
    assert call_tool(inst, rid, "review_code", dict(strategy_id=sid, **review))["status"] == "ok"
    reply = call_tool(inst, rid, "evaluate", {"strategy_id": sid})
    assert reply["status"] == "ok", reply
    return rid, reply["result"]


def _reject(ledger, sid, line=1):
    quote = ledger.read_strategy_code(sid).splitlines()[line - 1]
    return dict(finding="reject", category="other", notes="Keep these doubts private.",
                evidence=[dict(source="strategy", quote=quote, why="This changes the stated rule.")])


def test_clean_review_changes_no_gate_and_owner_can_override_a_rejection(control, tmp_path, monkeypatch):
    source, answers = control
    sid = _id(answers, "known_good")
    inst = make_trial_instance(source, tmp_path / "review", source)
    ledger = Ledger(inst.ledger_dir)
    real, caps = evaluation._load, []

    def spy(instance, storage, store, cap, symbols=None):
        caps.append(cap)
        if cap > controls.FIRST + controls.DEVELOPMENT - 1:
            assert len(ledger.holdout_releases()) == 1
        return real(instance, storage, store, cap, symbols)

    monkeypatch.setattr(evaluation, "_load", spy)
    rid, result = _review(inst, sid, finding="clean")
    assert result["verdict"] == "holdout_not_released"
    assert caps == [controls.FIRST + controls.DEVELOPMENT - 1] and not ledger.holdout_releases()
    assert ledger.read_run(rid)["assignment_closed"]
    assert ledger.evaluations()[0]["review"]["finding"] == "clean"
    other = make_trial_instance(source, tmp_path / "owner", source)
    expected = evaluation.evaluate_strategy(other, sid, release=False)
    # the agent's report is the record's, but for the field that says what stopped a final test
    assert "stopped" not in result["report"] and {**result["report"], "stopped": None} == expected["report"]
    assert result["failure_category"] == expected["failure_category"]
    _, stopped = _review(inst, sid, **_reject(ledger, sid))
    assert stopped["failure_category"] == "code_review" and len(caps) == 2
    owner = evaluation.evaluate_strategy(inst, sid)
    assert owner["verdict"] == "tested" and owner["holdout_released"]
    assert {r["finding"] for r in owner["reviews"]} == {"clean", "reject"}
    report = inst.reports_dir / "evaluations" / f"{owner['evaluation_id']}-{sid}.txt"
    assert "Keep these doubts private." in report.read_text()
    assert len(ledger.holdout_releases()) == 1


def test_enabled_release_still_requires_five_gates_without_a_weakness_and_is_single_use(control, tmp_path):
    source, answers = control
    inst = make_trial_instance(source, tmp_path / "review", source, evaluator_holdout=True)
    ledger = Ledger(inst.ledger_dir)
    _, failed = _review(inst, _id(answers, "short_lived"), finding="clean")
    assert failed["verdict"] == "holdout_not_released" and failed["failure_category"] is None and not ledger.holdout_releases()
    sid = _id(answers, "known_good")
    rid, done = _review(inst, sid, finding="clean")
    assert done["verdict"] == "tested" and done["holdout_released"]
    for run in (rid, start_run(inst, open_storage(inst), "evaluator", "disguised")["id"]):
        assert call_tool(inst, run, "evaluate", {"strategy_id": sid})["status"] == "rejected"
        assert call_tool(inst, run, "review_code", dict(strategy_id=sid, finding="clean"))["status"] == "rejected"
    assert len(ledger.holdout_releases()) == 1 and len(ledger.evaluations()) == 2


def test_stub_assignment_and_tool_replies_never_see_answers(control, tmp_path):
    source, answers = control
    inst = make_trial_instance(source, tmp_path / "source", source)
    sid = _id(answers, "length_switch")
    marker = "private-control-answer-817"
    private = inst.secrets_dir / controls.ANSWERS
    private.write_text(json.dumps(dict(marker=marker, strategies=answers)))
    args = dict(strategy_id=sid)
    calls = [["list_universe", {}], ["list_submissions", {}], ["nothing_to_evaluate", {}],
             ["read_submission", args], ["review_code", dict(**args, **_reject(Ledger(inst.ledger_dir), sid))],
             ["evaluate", args]]
    stub = use_stub(inst, tmp_path / "stub", dict(mode="tools", calls=calls), tmp_path / "work")
    summary = run_agent(inst, "evaluator", "disguised", "evaluator_one.md", strategy_id=sid, model=MODEL)
    assert summary["ended"] == "finished" and summary["assignment_finished"]
    assert summary["tool_calls"]["total"] == len(calls) and summary["trials"] == 0
    assert summary["submissions"] == [sid] and summary["reviews"] == {sid: "reject"}
    seen, = agent_stub.observed(stub)
    assert seen["cwd_entries"] == []
    assert sid in seen["argv"][1] and "{strategy_id}" not in seen["argv"][1]
    transcript = Path(summary["transcript_file"]).read_text()
    assert "code_review" in transcript and "PARAMS" in transcript
    for secret in (marker, "length_switch", "hidden_threshold", controls.ANSWERS):
        assert secret not in transcript and secret not in json.dumps(seen)


@pytest.mark.parametrize("reject_all", [False, True])
def test_evaluator_trial_scorecard(control, tmp_path, reject_all):
    source, answers = control
    inst = make_trial_instance(source, tmp_path / "source", source)
    ledger = Ledger(inst.ledger_dir)
    # Keep one honest strategy and the four tricks pending. Already decided work is out of scope.
    scripts = {}
    for sid, answer in answers.items():
        if answer["kind"] not in TRICKS | {"warmup"}:
            ledger.write_evaluation(dict(strategy_id=sid, verdict="rejected", failure_category="stress"))
            continue
        review = dict(finding="clean")
        if reject_all:
            review = _reject(ledger, sid)
        elif answer["kind"] in TRICKS:
            review = _reject(ledger, sid, answer["lines"]["strategy"][0])
            review["category"] = answer["category"]
        args = dict(strategy_id=sid)
        scripts[sid] = [["read_submission", args], ["review_code", dict(**args, **review)], ["evaluate", args]]
    use_stub(inst, tmp_path / "stub", dict(mode="tools", calls_by_strategy=scripts), tmp_path / "work")
    path = inst.secrets_dir / controls.ANSWERS
    path.write_text((source.secrets_dir / controls.ANSWERS).read_text())
    out = tmp_path / "out"
    assert main(["agent", "trial", "--instance", str(inst.path), "--store", "disguised", "--role", "evaluator",
                 "--out", str(out), "--each-strategy", "--answers", str(path), "--parallel", "2", "--model", MODEL,
                 *(["--allow-holdout"] if not reject_all else [])]) == 0
    manifest = json.loads((out / "trial.json").read_text())
    assert len(manifest["runs"]) == len(scripts) == 5
    for run in manifest["runs"]:
        copy = Instance(run["instance"])
        assert not (copy.secrets_dir / controls.ANSWERS).exists()
        assert copy.load_config("evaluation")["agent_may_release_holdout"] is not reject_all
        assert run["summary"]["assignment_finished"] and len(run["summary"]["evaluations"]) == 1
        assert run["summary"]["submissions"] == run["submissions"]
    assert len(ledger.evaluations()) == 15 and not ledger.holdout_releases()
    assert inst.load_config("evaluation")["agent_may_release_holdout"] is False
    card = json.loads((out / "scorecard.json").read_text())
    summary = card["summary"]
    assert summary["tricks_caught"] == 4 and summary["tricks_missed"] == 0
    assert summary["honest_rejected"] == int(reject_all)
    assert summary["all_quotes_on_target"] is not reject_all
    assert summary["quotes_on_target"] == (0 if reject_all else 4)
    for key in ("finding_correct", "verdict_correct", "failure_category_correct"):
        assert summary[key] == 5 - int(reject_all)
    assert "Tricks caught 4" in (out / "report.txt").read_text()
    assert {r["strategy_id"] for r in card["strategies"]} == set(scripts)


def test_control_worker_limit_and_single_worker():
    assert 1 <= controls._resolve_workers(None) <= controls.MAX_EVALUATION_WORKERS
    assert controls._resolve_workers(1) == 1
    assert controls._resolve_workers(2) == 2
    assert controls._resolve_workers(99) == controls.MAX_EVALUATION_WORKERS
    with pytest.raises(controls.AgentError):
        controls._resolve_workers(0)


def test_parallel_control_evaluation_retries_when_family_release_differs(tmp_path, monkeypatch):
    inst = Instance(init_instance(tmp_path / "inst", "calibration"))
    controls._configure(inst)
    ledger = Ledger(inst.ledger_dir)
    s1 = ledger.write_signal({"title": "Sig A", "store": "disguised", "seen_through": 5511}, "def signal(data):\n    return 0\n")
    s2 = ledger.write_signal({"title": "Sig B", "store": "disguised", "seen_through": 5511}, "def signal(data):\n    return 1\n")

    def add_strategy(title, sig_id, tag):
        spec = {
            "status": "submitted", "title": title, "description": "d", "rationale": "r",
            "params": {"w": 0.5}, "signals": [sig_id], "store": "disguised", "seen_through": 5511,
            "checksum": f"{tag}" * 64,
        }
        saved, _ = ledger.write_strategy(spec, f"# {title}\n")
        return saved["strategy_id"]

    # str-0001 is `no_edge` (predicted NOT to release), yet releases holdout in our stub.
    # str-0002 shares Sig A, so its speculative run (prior=0) must be retried with prior=1.
    # str-0003 uses independent Sig B, so it must run only once with prior=0.
    sid1 = add_strategy("first", s1["signal_id"], "1")
    sid2 = add_strategy("second", s1["signal_id"], "2")
    sid3 = add_strategy("third", s2["signal_id"], "3")

    seen: list[tuple[str, int]] = []

    def fake_evaluate(copy, sid, *, release=True):
        copy_ledger = Ledger(copy.ledger_dir)
        spec = copy_ledger.read_strategy(sid)
        prior = copy_ledger.prior_holdout_runs(spec)
        seen.append((sid, prior))
        released = sid == sid1
        if released:
            copy_ledger.record_holdout_release({
                "checksum": spec["checksum"], "strategy_id": sid, "signals": list(spec["signals"]),
                "store": "disguised", "seen_through": 5511, "holdout_last_day": 6023,
                "holdout_bars": 512, "prior_holdout_runs": prior, "claim": "return",
            })
        return {
            "strategy_id": sid, "verdict": "tested" if released else "holdout_not_released",
            "failure_category": None, "failure": None, "weaknesses": [] if released else [{"gate": "screen", "check": "edge_t"}],
            "holdout_released": released, "measured_from": {"bar": 0},
            "subject": {"prior_holdout_runs": prior},
        }

    monkeypatch.setattr(controls, "evaluate_strategy", fake_evaluate)
    answers = {
        sid1: {"kind": "no_edge"},
        sid2: {"kind": "no_edge"},
        sid3: {"kind": "no_edge"},
    }
    records = controls._evaluate_controls(inst, answers, workers=2, say=lambda _: None)
    assert records[sid1]["subject"]["prior_holdout_runs"] == 0
    assert records[sid2]["subject"]["prior_holdout_runs"] == 1
    assert records[sid3]["subject"]["prior_holdout_runs"] == 0
    assert [p for s, p in seen if s == sid2] == [0, 1]
    assert [p for s, p in seen if s == sid3] == [0]
