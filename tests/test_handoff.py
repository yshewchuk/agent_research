"""Owner handoffs built from small ledgers, without a store."""
import json
import shlex

import pytest

from engine.agents.toolserver import TOOL_SPECS
from engine.cli import main
from engine.ledger import Ledger
from engine.tools import ROLE_TOOLS, TOOLS


def run(ledger, rid, role="finder", **extra):
    record = dict(id=rid, role=role, status="open", store="disguised", cap=2500,
                  started="2000-01-01T00:00:00Z", assignment={"file": "job.md", "text": "Look here.\nAnd here.\n"})
    ledger.write_run({**record, **extra})


def page(inst, capsys, rid, *args):
    assert main(["handoff", "--instance", str(inst.path), *(args or ["--run", rid])]) == 0
    path = inst.reports_dir / "handoffs" / f"{rid}.md"
    text = path.read_text()
    assert capsys.readouterr().out == f"{path}\n{text}"
    assert text.index("## The run") < text.index("## What comes next")
    return text


def test_open_run_and_latest_by_role(calibration_instance, capsys):
    inst = calibration_instance
    ledger = Ledger(inst.ledger_dir)
    run(ledger, "z")
    run(ledger, "a")
    run(ledger, "dev", "developer", assignment=None)
    text = page(inst, capsys, "a", "--latest", "--role", "finder")
    for part in ("runs/a.json", "job.md", "Look here.\nAnd here.", "open", "2500", "disguised",
                 "**Ended**  not recorded", "**Model**  not recorded", "No signals registered.", "developer_open.md"):
        assert part in text
    assert "--signal" not in text
    assert "**Assignment**  not recorded" in page(inst, capsys, "dev", "--latest")
    for args in (["--latest", "--role", "evaluator"], ["--run", "a", "--role", "finder"]):
        assert main(["handoff", "--instance", str(inst.path), *args]) == 2


def test_handoff_while_the_session_summary_is_being_written(calibration_instance, capsys):
    inst = calibration_instance
    run(Ledger(inst.ledger_dir), "f", status="closed", ended="later")
    folder = inst.reports_dir / "runs/f"
    folder.mkdir(parents=True)
    (folder / "agent_summary.json").write_text('{"model": ')
    text = page(inst, capsys, "f")
    assert "summary is incomplete or invalid" in text
    assert "**Model**  not recorded" in text and "developer_open.md" in text


def test_finder_cards_summary_and_commands(calibration_instance, capsys):
    inst = calibration_instance
    ledger = Ledger(inst.ledger_dir)
    run(ledger, "f", unseen_through=3004, status="closed", ended="later")
    folder = inst.reports_dir / "runs/f"
    folder.mkdir(parents=True)
    (folder / "agent_summary.json").write_text(json.dumps(dict(model="test-model", cost_usd=0.123456, turns=17)))
    code = "def signal(data):\n    return data.series('QAX')\n"
    trial = ledger.append_trial("f", dict(tool="test_signal", status="ok", trials=3), code)
    fields = dict(run="f", title="Pressure", predicts="A rise", reason="Slow reaction", notes="Thin history",
                  outcome={"horizon": 3}, ancestry=[trial["id"]], measurements={
                      "bars": 1234, "rank_correlation": 0.456789, "usable_bars": 1200,
                      "baseline": {"partial_rank_correlation": 0.25}, "turnover": {"turnover": 0.3}})
    ledger.write_signal(dict(fields, trial_id=trial["id"], status="registered",
                             unseen={"bars": 504, "measurements": {"rank_correlation": -0.123456}}), code)
    ledger.write_signal(dict(fields, status="duplicate", duplicate_of="sig-0001",
                             most_similar={"signal_id": "sig-0001", "rank_correlation": 0.987654},
                             unseen={"unavailable": "Short history"}), code)
    ledger.append_trial("f", dict(tool="register_signal", status="rejected", rejection={"check": "read_later_data"},
                                  trials=1))
    text = page(inst, capsys, "f")
    for part in ("signals/sig-0001/card.json", "signals/sig-0002/code.py", "Pressure", "A rise", "Slow reaction",
                 "Thin history", "horizon", code, "Trials behind it**  3", "f-t0001", "Trials counted**  4",
                 "duplicate", "0.9877", "0.4568", "-0.1235", "Short history", "read_later_data",
                 "test-model", "0.1235", "17", "unseen_through", "3004", "closed", "later", "trials/f.jsonl"):
        assert part in text
    assert "0.987654" not in text
    rows = [line for line in text.splitlines() if line.startswith("| `") and " | " in line]
    first = rows.index("| `rank_correlation` | 0.4568 | -0.1235 |")
    assert [row.split("`")[1] for row in rows[first:first + 4]] == [
        "rank_correlation", "baseline.partial_rank_correlation", "usable_bars", "bars"]
    assert text.index("0.4568") < text.index("| `bars` |") < text.index("| `turnover.turnover` |")
    assert "--signal sig-0001" in text and "--signal sig-0002" not in text
    assert f"--instance {shlex.quote(str(inst.path))} --store disguised" in text


def test_nothing_found(calibration_instance, capsys):
    inst = calibration_instance
    ledger = Ledger(inst.ledger_dir)
    run(ledger, "f", assignment_closed={"by": "report_nothing_found"})
    ledger.write_nothing_found(dict(run="f", summary="No lead", reasons="It faded", tried="Longer windows"))
    text = page(inst, capsys, "f")
    for part in ("Assignment closed by**  report_nothing_found", "nothing_found/nf-0001.json", "No lead",
                 "It faded", "Longer windows", "developer_open.md"):
        assert part in text


def test_submission_and_decline(calibration_instance, capsys):
    inst = calibration_instance
    ledger = Ledger(inst.ledger_dir)
    run(ledger, "d", "developer")
    ledger.append_trial("d", dict(tool="run_research_backtest", status="ok", trials=2))
    ledger.write_strategy(dict(run="d", title="Switch", description="Change exposure", rationale="Persistence",
                               signals=["sig-0001"], params={"size": 0.7}, development={
                                   "full_period": {"orders": 45}, "outlook": {"expected_result": {"result": "park"}}}),
                          "def decide(data, state, params):\n    return None\n")
    ledger.write_decline(dict(run="d", signal_ids=["sig-0002"], reasons="Too costly", tried="Weekly"))
    text = page(inst, capsys, "d")
    for part in ("strategies/str-0001/spec.json", "Switch", "Change exposure", "Persistence", "sig-0001",
                 "size", "return None", "orders", "45", "Expected result**  park", "declines/dc-0001.json",
                 "Too costly", "sig-0002", "Backtests run**  1", "evaluator_one.md --strategy str-0001",
                 "agent_may_release_holdout**  false", "holdout_not_released"):
        assert part in text


def test_developer_shows_the_current_release_setting_and_flags_invalid_config(calibration_instance, capsys):
    inst = calibration_instance
    run(Ledger(inst.ledger_dir), "d", "developer")
    path = inst.config_dir / "evaluation.yaml"
    path.write_text("agent_may_release_holdout: true\n")
    text = page(inst, capsys, "d")
    assert "Current setting" in text and "agent_may_release_holdout**  true" in text
    assert "one-use holdout" in text
    path.write_text("agent_may_release_holdout: 'false'\n")
    assert "agent_may_release_holdout**  unavailable" in page(inst, capsys, "d")
    path.write_text("{}\n")
    assert "agent_may_release_holdout**  false" in page(inst, capsys, "d")


def test_review_rejection_unfinished_and_gates(calibration_instance, capsys):
    inst = calibration_instance
    ledger = Ledger(inst.ledger_dir)
    review = dict(finding="reject", category="history", notes="Uses the future",
                  evidence=[dict(source="strategy", quote="one\ntwo", start_lines=[2, 6], why="Reads ahead")])
    run(ledger, "r", "evaluator", submissions=["a", "b", "c"], reviews={"a": review, "b": {"finding": "clean"}})
    ledger.write_evaluation(dict(run="r", strategy_id="a", verdict="rejected", failure_category="code_review",
                                 holdout_released=False, report={"gates": []}))
    gate = dict(gate=1, name="account_fit", passed=False, numbers={"count": 45},
                checks=[dict(name="rule", numbers={"size": 1.23456})])
    ledger.write_evaluation(dict(run="r", strategy_id="b", verdict="rejected", holdout_released=False,
                                 failure_category="account_fit", report={"gates": [gate]}))
    text = page(inst, capsys, "r")
    for part in ("history", "Uses the future", "one\ntwo", "2–3, 6–7", "Reads ahead", "code_review",
                 "Holdout released**  no", "evaluations/ev-0001.json", "reports/evaluations/ev-0001-a.txt",
                 "account_fit · fail", "1.235", "45", "clean", "Evaluation**  not recorded",
                 "--evaluation ev-0001", "--evaluation ev-0002"):
        assert part in text


@pytest.mark.parametrize("name", ["handoff", "trace"])
def test_only_the_owner_can_use_the_commands(name):
    assert name not in TOOLS and name not in TOOL_SPECS
    for tools in ROLE_TOOLS.values():
        assert name not in tools
