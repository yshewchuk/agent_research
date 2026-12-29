"""A strategy on an unconfirmed signal with enough expected strength, from the developer's tools through the evaluation to the
owner's pages (`strategy_signals: strength`). The market and the cards are those of tests/test_boundaries.py.

Submitted code runs in the sandbox, so these tests need Landlock and seccomp. They share one instance and run in order.
"""
import copy
import json

import pytest

from engine import confirmation, evaluation, tools
from engine.cli import main
from engine.evaluation import EvaluationError, evaluate_strategy
from engine.ledger import Ledger
from engine.runs import end_run, start_run
from engine.storage import open_storage
from tests.agentkit import ledger_rows
from tests.stores import set_config
from tests.test_boundaries import ON_AAA, SIGNAL, developer, needs_sandbox, strategy
from tests.test_boundaries import inst as boundaries  # noqa: F401  (a fixture)

pytestmark = pytest.mark.heavy
STRONG, WEAK, LEAST = "sig-0003", "sig-0004", 0.1           # both unconfirmed


@pytest.fixture(scope="module")
def inst(boundaries):  # noqa: F811
    ledger = Ledger(boundaries.ledger_dir)
    file = ledger.path / f"signals/{STRONG}/card.json"
    with ledger._writing("made up"):                # with the count of held-back bars that a card of the engine has
        card = json.loads(file.read_text())
        card["unseen"]["measurements"]["usable_bars"] = 95
        file.write_text(json.dumps(card))
    card = {k: v for k, v in copy.deepcopy(ledger.read_signal(STRONG)).items()
            if k not in ("signal_id", "registered", "code_sha256", "trial_id", "confirmation")}
    card["measurements"].update(rank_correlation=0.02, rank_correlation_range_90=[-0.1, 0.14])
    card["unseen"]["measurements"] = {**card["unseen"]["measurements"], "rank_correlation": -0.2, "rank_correlation_range_90": [-0.3, -0.1]}
    card.update(title="Weak", outcome_key="forward_return:AAA:5:Weak")
    assert ledger.write_signal(card, SIGNAL)["signal_id"] == WEAK
    set_config(boundaries, "research", strategy_signals="strength", least_strength=LEAST)
    return boundaries


def rule_of(inst, rid) -> dict:
    return Ledger(inst.ledger_dir).read_run(rid)["signal_rule"]


def page(inst, *args) -> str:
    folder, ident = ("traces", args[-1]) if args[0] == "trace" else ("handoffs", args[-1])
    assert main([args[0], "--instance", str(inst.path), *args[1:]]) == 0
    return (inst.reports_dir / folder / f"{ident}.md").read_text()


@needs_sandbox
def test_the_strong_one_goes_all_the_way_and_the_weak_one_is_refused_everywhere(inst):
    rid = developer(inst)
    ledger, rule = Ledger(inst.ledger_dir), rule_of(inst, rid)
    assert rule["signals"][WEAK]["strength"] < LEAST <= rule["signals"][STRONG]["strength"]
    listed = ledger_rows(tools.search_ledger(inst, rid, {"order": "strength"})["result"])
    assert listed[STRONG]["strength"] == rule["signals"][STRONG]["strength"] and listed[STRONG]["confirmation"].startswith("unconfirmed")
    said = dict(title="t", description="d", rationale="r")
    for tool, args in (("check_constraints", {}), ("run_research_backtest", {}), ("submit_strategy", said)):
        reply = tools.call_tool(inst, rid, tool, dict(code=strategy(WEAK, ON_AAA), **args))
        assert reply["status"] == "rejected" and reply["rejection"]["check"] == "signals" and reply["trials"] == 0, reply
        assert f"{WEAK} is unconfirmed (opposite sign), with expected strength" in reply["rejection"]["message"]
    for tool, args in (("check_constraints", {}), ("run_research_backtest", {}), ("submit_strategy", said)):
        reply = tools.call_tool(inst, rid, tool, dict(code=strategy(STRONG, ON_AAA), **args))
        assert reply["status"] == "ok", reply
    end_run(inst, rid)
    spec = ledger.read_strategy(reply["result"]["strategy_id"])
    status = confirmation.confirmation(ledger.read_signal(STRONG))
    assert spec["signal_rule"] == {**rule, "signals": {STRONG: {**rule["signals"][STRONG], "confirmation": status}}}
    text = page(inst, "handoff", "--run", rid)
    assert "Its session chose signals by strength" in text and f"`{STRONG}` when submitted: unconfirmed (range includes zero)" in text
    assert "The same now." in text and "The strategy stands" not in text


@needs_sandbox
def test_what_changes_later_does_not_undo_it_and_the_owners_pages_say_so(inst, monkeypatch):
    ledger = Ledger(inst.ledger_dir)
    spec, = ledger.strategies()
    file = ledger.path / f"signals/{STRONG}/card.json"
    with ledger._writing("made up"):
        card = json.loads(file.read_text())
        card["unseen"]["measurements"]["rank_correlation_range_90"] = [-0.5, -0.3]
        card["unseen"]["measurements"]["rank_correlation"] = -0.4
        file.write_text(json.dumps(card))
    set_config(inst, "research", strategy_signals="confirmed")                       # and the setting is off again
    text = page(inst, "handoff", "--run", spec["run"])
    assert "Now: unconfirmed (opposite sign), expected strength" in text and "By that rule it could not be read today. The strategy stands" in text
    # the evaluator is shown the status, as ever, and nothing of the strengths
    reviewer = start_run(inst, open_storage(inst), "evaluator", "disguised", strategy_id=spec["strategy_id"])["id"]
    shown = tools.call_tool(inst, reviewer, "read_submission", {"strategy_id": spec["strategy_id"]})
    assert shown["result"]["signals"][0]["confirmation"]["status"] == "unconfirmed" and "strength" not in json.dumps(shown["result"])
    end_run(inst, reviewer)
    record = evaluate_strategy(inst, spec["strategy_id"], release=False)
    assert record["failure_category"] != confirmation.UNCONFIRMED_SIGNAL and record["report"]["gates"], record.get("failure")
    text = page(inst, "trace", "--strategy", spec["strategy_id"])
    assert "What allowed its signals" in text and "The strategy stands" in text
    # the rule kept with it cannot be edited afterwards
    path = ledger.path / f"strategies/{spec['strategy_id']}/spec.json"
    kept, other = path.read_text(), {**spec, "signal_rule": {**spec["signal_rule"], "least_strength": 99.0}}
    path.write_text(json.dumps(other))
    with pytest.raises(EvaluationError, match="integrity check"):
        evaluate_strategy(inst, spec["strategy_id"], release=False)
    path.write_text(kept)
    # one that its own rule did not allow is still refused, and the report names that rule
    monkeypatch.setattr(evaluation, "checked_spec", lambda ledger, sid: (other, ledger.read_strategy_code(sid)))
    record = evaluate_strategy(inst, spec["strategy_id"], release=False)
    assert record["failure_category"] == confirmation.UNCONFIRMED_SIGNAL and record["report"] == {"gates": []}
    report = open(record["report_path"]).read()
    assert "expected strength of at least 99 t a year" in report and "No gates ran" in report


@needs_sandbox
def test_the_finders_page_offers_what_the_rule_allows(inst):
    ledger = Ledger(inst.ledger_dir)
    finder = ledger.read_signal(WEAK)["run"]
    off = page(inst, "handoff", "--run", finder)
    assert "a strategy may read confirmed signals only: " in off and "--signal sig-0002" in off and "expected strength" not in off
    set_config(inst, "research", strategy_signals="strength", least_strength=0.0)
    on = page(inst, "handoff", "--run", finder)
    line, = [text for text in on.splitlines() if text.startswith("Not offered to a developer")]
    assert "only signals that are confirmed or have an expected strength of at least 0 t a year" in line and f"`{WEAK}` (unconfirmed" in line
    assert "--signal sig-0002" in on and f"--signal {WEAK}" not in on
