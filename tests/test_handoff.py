"""Owner handoffs built from small ledgers, without a store."""
import json
import shlex

import pytest

from engine.agents.toolserver import TOOL_SPECS
from engine.cli import main
from engine.confirmation import ADDED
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


def test_the_store_cap_comes_from_the_run_the_ledger_recorded_last_when_start_times_tie(calibration_instance):
    from engine.handoff import _store_cap
    ledger = Ledger(calibration_instance.ledger_dir)
    run(ledger, "z", cap=2400)          # "z" sorts after "b" but was recorded first
    run(ledger, "b", cap=2500)
    run(ledger, "other", cap=9999, store="noise")
    assert _store_cap(ledger, "disguised") == 2500
    assert _store_cap(ledger, "real") is None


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
    fields = dict(run="f", store="disguised", title="Pressure", predicts="A rise", reason="Slow reaction",
                  notes="Thin history",
                  outcome={"horizon": 3}, ancestry=[trial["id"]], measurements={
                      "bars": 1234, "rank_correlation": 0.456789, "usable_bars": 1200,
                      "baseline": {"partial_rank_correlation": 0.25}, "turnover": {"turnover": 0.3}})
    ledger.write_signal(dict(fields, trial_id=trial["id"], status="registered",
                             unseen={"bars": 504, "measurements": {"rank_correlation": -0.123456,
                                                                   "rank_correlation_range_90": [-0.2, -0.05]}}), code)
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
    assert [row.split("`")[1] for row in rows[first:first + 5]] == [
        "rank_correlation", "baseline.partial_rank_correlation", "usable_bars", "rank_correlation_range_90", "bars"]
    assert text.index("0.4568") < text.index("| `bars` |") < text.index("| `turnover.turnover` |")
    # the instance holds bars back from finders (the template's 504), so only a confirmed signal is offered: this
    # one's range on the held-back bars lies on the other side of zero
    assert "--signal sig-0001" not in text and "--signal sig-0002" not in text
    assert "`sig-0001` (unconfirmed (opposite sign))" in text and "**Confirmation**  unconfirmed (opposite sign)" in text
    # the duplicate has no usable measurement on the held-back bars, so it is counted apart from the measured
    assert "1 signal measured on held-back bars, 0 confirmed" in text and "about 0.1 (10% of those measured)" in text
    assert "1 more was registered with no usable measurement on held-back bars" in text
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
    ledger.write_nothing_found(dict(run="f", summary="No lead", reasons="It faded"))        # a record without `tried`
    assert "nothing_found/nf-0002.json" in page(inst, capsys, "f")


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
                 "account_fit · fault", "1.235", "45", "clean", "Evaluation**  not recorded",
                 "--evaluation ev-0001", "--evaluation ev-0002"):
        assert part in text


def test_an_evaluation_names_its_weaknesses_and_tells_them_from_a_fault(calibration_instance, capsys):
    inst = calibration_instance
    ledger = Ledger(inst.ledger_dir)
    run(ledger, "r", "evaluator", submissions=["a"], reviews={"a": {"finding": "clean"}})
    held, weak = (dict(gate=n, name=name, passed=ok, numbers={}, checks=[dict(name=check, passed=ok, numbers={})])
                  for n, name, check, ok in ((1, "account_fit", "account_rules", True), (3, "stress", "missed_orders", False)))
    account = dict.fromkeys(("yearly_return", "downside_swings", "worst_fall", "worst_months", "most_invested"), 0.1)
    beside = {"yearly_return_range_90": None, **dict.fromkeys(
        ("annual_edge", "edge_t", "yearly_return", "return_may_be_given_up", "downside_swings", "downside_t", "over_holding_less"), 0.01)}
    ledger.write_evaluation(dict(run="r", strategy_id="a", verdict="holdout_not_released", holdout_released=False,
                                 failure_category=None, report={"gates": [held, weak]},
                                 figures={"development": {"strategy": account, "fixed_mix": account, "difference": beside}}))
    text = page(inst, capsys, "r")
    for part in ("Weaknesses**  missed orders", "account_fit · every check held", "stress · weaknesses"):
        assert part in text
    assert " · fault" not in text


def test_top_summary_before_the_run(calibration_instance, capsys):
    inst = calibration_instance
    ledger = Ledger(inst.ledger_dir)
    code = "def signal(data):\n    return data.series('QAX')\n"

    # Finder with registered signal and duplicate
    run(ledger, "f1", status="closed")
    trial = ledger.append_trial("f1", dict(tool="test_signal", status="ok", trials=1), code)
    ledger.write_signal(dict(run="f1", title="Pressure", trial_id=trial["id"], status="registered",
                             ancestry=[trial["id"]], measurements={"rank_correlation": 0.456789},
                             unseen={"bars": 504, "measurements": {"rank_correlation": -0.123456,
                                                                   "rank_correlation_range_90": [-0.2, -0.05]}}), code)
    ledger.write_signal(dict(run="f1", title="Copy", status="duplicate", duplicate_of="sig-0001",
                             measurements={"rank_correlation": 0.45}, unseen={"unavailable": "Short history"}), code)
    # judged on what it adds to the baseline, where nothing is left to judge: the reason, not an empty result
    ledger.write_signal(dict(run="f1", title="Restated", status="registered", outcome={"kind": "forward_volatility", "horizon": 5},
                             measurements={"rank_correlation": 0.5},
                             unseen={"bars": 504, "measurements": {"rank_correlation": 0.4, "rank_correlation_range_90": [0.3, 0.5]},
                                     "judged": {"rule": 3, "statistic": ADDED, "unavailable": "Nothing left"}}), code)
    top = page(inst, capsys, "f1").split("## The run", 1)[0]
    assert "rank correlation beyond the baseline not recorded on finder bars, held-back unavailable (Nothing left)" in top
    for part in ("2 signals registered, 1 duplicate", "`sig-0001` (Pressure): rank correlation 0.4568 on finder bars, "
                 "-0.1235 on held-back bars", "`sig-0002` (Copy, duplicate of `sig-0001`)",
                 "held-back unavailable (Short history)"):
        assert part in top

    # Finder with nothing registered and nothing-found report
    run(ledger, "f2", status="closed", assignment_closed={"by": "report_nothing_found"})
    ledger.write_nothing_found(dict(run="f2", summary="Nothing held up", reasons="Noise", tried="Windows"))
    top = page(inst, capsys, "f2").split("## The run", 1)[0]
    assert "nothing registered" in top and "Nothing held up" in top

    # Developer with submitted strategy (outlook expected result + edge t vs bar) and a decline-only run
    run(ledger, "d1", "developer", status="closed")
    ledger.write_strategy(dict(run="d1", title="Switch", signals=["sig-0001"], params={}, checksum="a" * 64,
                               development={
        "outlook": {"edge": {"t": 3.4567}, "screen": {"t": 3.4567, "level": 2.0, "passes": True},
                    "expected_result": {"result": "holdout"}}}),
        "def decide(data, state, params):\n    return None\n")
    # a strategy frozen before the screen holds the trial adjustment's bar in its outlook
    ledger.write_strategy(dict(run="d1", title="Older", signals=["sig-0001"], params={"w": 1}, checksum="b" * 64,
                               development={
        "outlook": {"edge": {"t": 3.4567}, "trial_adjustment": {"t": 3.4567, "bar": 2.3263},
                    "expected_result": {"result": "holdout"}}}),
        "def decide(data, state, params):\n    return {}\n")
    top = page(inst, capsys, "d1").split("## The run", 1)[0]
    for part in ("2 strategies submitted", "`str-0001` (Switch): expected holdout, edge t 3.457 vs screen 2",
                 "`str-0002` (Older): expected holdout, edge t 3.457 vs bar 2.326"):
        assert part in top, top

    run(ledger, "d2", "developer", status="closed")
    ledger.write_decline(dict(run="d2", signal_ids=["sig-0001"], reasons="Too costly", tried="Weekly"))
    top = page(inst, capsys, "d2").split("## The run", 1)[0]
    assert "1 decline" in top and "`sig-0001`" in top and "Too costly" in top

    # Evaluator with passed+released, rejected+not released, and unfinished strategies
    run(ledger, "e1", "evaluator", status="closed", submissions=["str-0001", "str-0002", "str-0003"],
        reviews={"str-0001": {"finding": "clean"}, "str-0002": {"finding": "reject", "category": "history"}})
    ledger.write_evaluation(dict(run="e1", strategy_id="str-0001", verdict="passed", holdout_released=True))
    ledger.write_evaluation(dict(run="e1", strategy_id="str-0002", verdict="rejected",
                                 failure_category="code_review", holdout_released=False))
    top = page(inst, capsys, "e1").split("## The run", 1)[0]
    for part in ("`str-0001`: review clean, verdict tested, holdout released",
                 "`str-0002`: review reject (history), verdict rejected (code_review), holdout not released",
                 "`str-0003`: review not recorded, verdict not recorded, holdout release not recorded"):
        assert part in top


def test_measurements_fold_long_tail_into_details(calibration_instance, capsys):
    inst = calibration_instance
    ledger = Ledger(inst.ledger_dir)
    code = "def signal(data):\n    return data.series('QAX')\n"
    run(ledger, "f", status="closed")
    measurements = {
        "bars": 1234,
        "usable_bars": 1200,
        "independent_observations": 400.0,
        "rank_correlation": 0.4567,
        "rank_correlation_range_90": [0.3, 0.6],
        "bootstrap": {"samples": 200, "block_length": 5},
        "baseline": {"usable_bars": 1190, "partial_rank_correlation": 0.25},
        "turnover": {"turnover": 0.3},
        "stability": {"period": "year", "periods": [{"period": "2001", "rank_correlation": 0.4}],
                      "periods_same_sign": 3, "periods_measured": 4},
        "registered": {"compared": 1, "most_similar": None, "rank_correlations": []},
        "coverage": {"first_usable_bar": 10, "signal_missing": 2},
    }
    ledger.write_signal(dict(run="f", title="Full", status="registered", measurements=measurements,
                             unseen={"bars": 504, "measurements": {
                                 "rank_correlation": 0.22, "usable_bars": 500,
                                 "bootstrap": {"samples": 200, "block_length": 5},
                                 "turnover": {"turnover": 0.28}}}), code)
    ledger.write_signal(dict(run="f", title="Headline only", status="registered",
                             measurements={"rank_correlation": 0.1, "usable_bars": 100}), code)
    text = page(inst, capsys, "f")
    sig1, sig2 = text.split("### sig-0001", 1)[1].split("### sig-0002", 1)
    visible, folded = sig1.split("<details><summary>More measurements</summary>", 1)
    folded = folded.split("</details>", 1)[0]
    for key in ("rank_correlation", "baseline.partial_rank_correlation", "usable_bars",
                "rank_correlation_range_90", "independent_observations",
                "stability.periods_same_sign", "stability.periods_measured"):
        assert f"| `{key}` |" in visible and f"| `{key}` |" not in folded
    for key in ("bars", "bootstrap.samples", "bootstrap.block_length", "coverage.first_usable_bar",
                "coverage.signal_missing", "stability.periods", "registered.compared", "turnover.turnover"):
        assert f"| `{key}` |" in folded and f"| `{key}` |" not in visible
    assert "| `turnover.turnover` | 0.3 | 0.28 |" in folded
    assert "<details>" not in sig2


def test_assignment_closed_by_only_when_applicable(calibration_instance, capsys):
    inst = calibration_instance
    ledger = Ledger(inst.ledger_dir)
    run(ledger, "f_open", "finder", status="closed")
    run(ledger, "d_open", "developer", status="closed")
    run(ledger, "d_declined", "developer", status="closed")
    ledger.write_decline(dict(run="d_declined", signal_ids=["sig-0001"], reasons="Weak", tried="Daily"))
    run(ledger, "e_open", "evaluator", status="open")
    run(ledger, "e_closed", "evaluator", status="closed", assignment_closed={"by": "evaluate"})

    assert "Assignment closed by" not in page(inst, capsys, "f_open")
    assert "Assignment closed by" not in page(inst, capsys, "d_open")
    assert "**Assignment closed by**  decline" in page(inst, capsys, "d_declined")
    assert "**Assignment closed by**  not recorded" in page(inst, capsys, "e_open")
    assert "**Assignment closed by**  evaluate" in page(inst, capsys, "e_closed")


def test_signal_trial_ids_show_tool_and_counted_trials(calibration_instance, capsys):
    inst = calibration_instance
    ledger = Ledger(inst.ledger_dir)
    code = "def signal(data):\n    return data.series('QAX')\n"
    run(ledger, "f", status="closed")
    t1 = ledger.append_trial("f", dict(tool="list_universe", status="ok", trials=0))
    t2 = ledger.append_trial("f", dict(tool="search_ledger", status="ok", trials=0))
    t3 = ledger.append_trial("f", dict(tool="explore", status="ok", trials=1), code)
    t4 = ledger.append_trial("f", dict(tool="test_signal", status="ok", trials=3), code)
    t5 = ledger.append_trial("f", dict(tool="test_signal", status="ok", trials=1), code)
    ancestry = [t["id"] for t in (t1, t2, t3, t4, t5)]
    ledger.write_signal(dict(run="f", title="Five from seven", trial_id=t5["id"], status="registered",
                             ancestry=ancestry, measurements={"rank_correlation": 0.2}), code)
    ledger.write_signal(dict(run="f", title="Missing id", status="registered",
                             ancestry=[t1["id"], "f-t0099"], measurements={"rank_correlation": 0.1}), code)
    text = page(inst, capsys, "f")
    for part in ("**Trials behind it**  5",
                 "`f-t0001` (`list_universe`, 0 trials)",
                 "`f-t0002` (`search_ledger`, 0 trials)",
                 "`f-t0003` (`explore`, 1 trial)",
                 "`f-t0004` (`test_signal`, 3 trials)",
                 "`f-t0005` (`test_signal`, 1 trial)",
                 "`f-t0099` (missing)",
                 "**Missing trials**  [\"f-t0099\"]"):
        assert part in text


@pytest.mark.parametrize("name", ["handoff", "trace"])
def test_only_the_owner_can_use_the_commands(name):
    assert name not in TOOLS and name not in TOOL_SPECS
    for tools in ROLE_TOOLS.values():
        assert name not in tools
