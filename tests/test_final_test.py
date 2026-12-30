"""The final test is evidence, not a pass or a fail: how records of either form are read, what an agent may learn of
them, and which strategies can be followed. Every record and figure here is made up. The gates themselves are in
tests/test_evaluator_verdicts.py."""
import copy
import json
from datetime import date
from pathlib import Path

import pytest

from engine import evaluation, paper, tools
from engine.agents import earlier_market
from engine.agents.review_scoring import load_review_answers
from engine.evaluation import EvaluationError
from engine.gates import (GATES, NOT_FINISHED, NOT_RELEASED, REJECTED, TESTED, clears_bar, for_agents, read, read_verdict, render, report_for_agents,
                          stopping_at_the_first)
from engine.gates.findings import WEAKNESSES
from engine.gates.settings import default_settings
from engine.gates.tested import STRENGTH, faults, labels
from engine.ledger import Ledger
from engine.runs import end_run, start_run
from engine.sessions import next_session
from engine.storage import open_storage
from tests.paperkit import HOLDOUT, START, World
from tests.test_handoff import page as handoff_page, run as handoff_run
from tests.test_review import inst  # noqa: F401 - the fixture: one submission, not yet evaluated
from tests.test_trace import chain, trace as traced  # noqa: F401 - the fixture: a strategy with its whole history

SECRETS = (0.0612345, 1.2345678, 0.0598765, -0.0245678)               # the edge, its t, and figures only `figures` holds


def record(verdict, checks, *, figures=True, released=True, category=None) -> dict:
    """An evaluation with a final test, as the engine writes it. `checks`: {name: passed or not} of the older form, or
    {name: numbers} of today's."""
    edge = {"annual_edge": SECRETS[0], "t": SECRETS[1], "bar": 1.2816}
    last = [{"name": n, "passed": found, "rule": "a rule", "numbers": dict(edge)} if isinstance(found, bool) else
            {"name": n, "passed": None, "rule": "a rule", "numbers": {**found, **edge}} for n, found in checks.items()]
    failed = [n for n, found in checks.items() if found is False]
    gates = [{"gate": i + 1, "name": name, "passed": True, "checks": [], "numbers": {}} for i, name in enumerate(GATES)]
    gates[-1].update(passed=not failed, checks=last, numbers={"total_return": SECRETS[2]})
    failure = {"gate": "holdout", "checks": failed} if failed else None
    out = {"verdict": verdict, "failure_category": category or ("holdout" if failed else None), "holdout_released": released,
           "failure": failure, "claim": "return", "signals": ["sig-0001"],
           "report": {"verdict": verdict, "failure": failure, "holdout_released": released, "gates": gates, "settings": {}}}
    if figures:
        out["figures"] = {"development": {}, "holdout": {"difference": {"annual_edge": SECRETS[0], "x": SECRETS[3]}}}
        out["maximum_risk"] = {"development": {"highest": 0.1}, "holdout": {"highest": SECRETS[3]}}
    return out


CLEAR, SHORT = {"clears_bar": True}, {"clears_bar": False}
# a final test without a fault, in every form: (the record, whether its result clears the bar)
WITHOUT_FAULT = {
    "today, clear": (record("tested", {"edge_t": CLEAR}), True),
    "today, short": (record("tested", {"edge_t": SHORT}), False),
    "today, short of one of several": (record("tested", {"beats_cash": CLEAR, "steadier_t": SHORT, "costs": CLEAR}), False),
    "older, passed": (record("passed", {"edge_t": True}), True),
    "older, passed, only edge_t": (record("passed", {"edge_t": True}, figures=False), True),
    "older, short": (record("rejected", {"edge_t": False}), False),
    "older, short, only edge_t": (record("rejected", {"edge_t": False}, figures=False), False),
    "older, short, another job": (record("rejected", {"downside_size": False, "worst_fall": True, "costs": False}), False),
}
broke_off = record("rejected", {"downside_t": True, "costs": False})
broke_off["report"]["gates"][-1]["checks"][-1]["numbers"] = {"error": "ValueError"}
FAULTS = {
    "maximum risk": record("rejected", {"edge_t": False, "maximum_risk": False}),
    "a fund outside its signals": record("rejected", {"funds_named_by_signals": False}),
    "account rules": record("rejected", {"account_rules": False}),
    "later data": record("rejected", {"signals_unchanged": False}, category="signal_used_later_data"),
    "dearer costs broke off": broke_off,
    "a check nobody knows": record("rejected", {"edge_t": False, "something_new": False}),
    "no failed check": record("rejected", {}, category="holdout"),
}


# ---------- one function reads every record ----------

@pytest.mark.parametrize("name", WITHOUT_FAULT)
def test_a_final_test_without_a_fault_counts_as_tested_whatever_its_result(name):
    found, clear = WITHOUT_FAULT[name]
    before = copy.deepcopy(found)
    assert read_verdict(found) == (TESTED, None) and clears_bar(found) is clear
    assert found == before                                                          # it is read, and never rewritten


@pytest.mark.parametrize("name", FAULTS)
def test_a_fault_stays_rejected(name):
    found = FAULTS[name]
    assert read_verdict(found) == (REJECTED, found["failure_category"]) and clears_bar(found) is None


def stopped_at(gate, checks, verdict="rejected", category=None) -> dict:
    """An evaluation of the engine before 30 December 2026, which stopped at the first gate that failed. `checks`: {name: the
    numbers of a check that failed}."""
    names = GATES[:GATES.index(gate) + 1]
    gates = [{"gate": i + 1, "name": name, "passed": True, "checks": [], "numbers": {}} for i, name in enumerate(names)]
    gates[-1].update(passed=False, checks=[{"name": n, "passed": False, "rule": "a rule", "numbers": numbers} for n, numbers in checks.items()])
    failure = {"gate": gate, "checks": list(checks)}
    return {"verdict": verdict, "failure_category": category or gate, "failure": failure, "holdout_released": False,
            "report": {"verdict": verdict, "failure": failure, "holdout_released": False, "gates": gates}}


SLOW = "StrategyError: TimeLimit: the strategy took more than 10 seconds to decide on one bar and was stopped"
NO_START, CODE = "RunnerError: the sandbox did not start", "KeyError: 'x'"
AT_2 = {"runs": [{"multiple": 1, "annual_edge": 0.02}, {"multiple": 2, "annual_edge": -0.01}, {"multiple": 3, "error": CODE}]}


def costs(**at_2) -> dict:
    return {"runs": [{"multiple": 1, "annual_edge": 0.02}, {"multiple": 2, **at_2}, {"multiple": 3, "annual_edge": -0.01}]}


def missed_orders(error, times, other) -> dict:
    """`error` in so many of the twenty runs, and `other` in one more. Five that broke off are too many."""
    return stopped_at("stress", {"missed_orders": {"runs_missed": [{"error": error}] * times + [{"error": other}] + [{}] * (19 - times)}})


def newer(found) -> dict:
    """The same record as today's engine writes it: where a stop came from is a field, and here there was none."""
    return {**found, "report": {**found["report"], "stopped": None}}


def neighbour(**numbers) -> dict:
    return {"neighbours": [{"parameter": "a", "value": 1, "steps": [0.1], "permitted": True, "positive_required": True, **numbers}]}


# older records with nothing but weaknesses: (the record, the checks, the gates it never reached)
NO_FAULT = {
    "costs": (stopped_at("stress", {"costs": AT_2, "late_fills": {"annual_edge": -0.02}}), ["costs", "late_fills"], ("screen", "evidence")),
    "late fills on five-minute bars": (
        stopped_at("stress", {"late_fills": {"delays": [{"bars_late": 1, "positive": True}, {"bars_late": 2, "positive": False}]}}),
        ["late_fills"], ("screen", "evidence")),
    "a neighbour whose code fails": (stopped_at("stress", {"nearby_parameters": neighbour(error=CODE)}), ["nearby_parameters"], ("screen", "evidence")),
    "some missed orders broke off": (
        stopped_at("stress", {"missed_orders": {"errors": [{"error": CODE}] * 4, "annual_edges": [0.1] * 15 + [-0.1] + [None] * 4}}),
        ["missed_orders"], ("screen", "evidence")),
    "screen": (stopped_at("screen", {"edge_t": {"t": 1.2, "level": 2.0}}), ["edge_t"], ("evidence",)),
    "evidence": (stopped_at("evidence", {"edge_shows": {"share": 0.1}}, "insufficient_evidence"), ["edge_shows"], ()),
    "no tests left": (stopped_at("holdout", {"tests_left": {"used": 3}}, "insufficient_evidence", "no_tests_left"), ["tests_left"], ()),
}
STILL_FAULTS = {
    "its code fails": stopped_at("account_fit", {"account_rules": {"error": CODE}}),
    "an account rule": stopped_at("account_fit", {"account_rules": {"breach": "no_margin"}}),
    "numbers it does not declare": stopped_at("audit", {"declared_numbers": {"undeclared": []}}),
    "its code fails at dearer costs": stopped_at("stress", {"costs": costs(error=CODE), "nearby_parameters": neighbour(annual_edge=-1)}),
    "a rule broken with late fills": stopped_at("stress", {"late_fills": {"breach": {"rule": "no_margin"}}}),
    "too many missed orders broke off": stopped_at("stress", {"missed_orders": {"runs_missed": [{"error": CODE}] * 5}}),
    "its maximum risk": stopped_at("stress", {"maximum_risk": {}, "costs": AT_2}, category="over_declared_risk"),
    "a fault beside a stop by the machine": stopped_at("stress", {"costs": costs(error=SLOW), "maximum_risk": {}}),
    "its code fails in five runs of a check and the machine stopped a sixth": missed_orders(CODE, 5, SLOW),
    "its code fails with one late fill and the machine stopped the other": stopped_at("stress", {"late_fills": {"delays": [
        {"bars_late": 1, "positive": False, "error": NO_START}, {"bars_late": 2, "positive": False, "error": CODE}]}}),
    "its code fails at dearer costs in the words of a stop": newer(stopped_at("stress", {"costs": costs(error=SLOW)})),
    "its signal fails in the words of a stop": newer(stopped_at("audit", {"development_signals_recomputed": {
        "error": "sig-0001 could not be recomputed: the code ran past the time limit of 60 seconds and was stopped"}})),
    "two faults and a weakness in one gate": stopped_at("stress", {
        "late_fills": {"annual_edge": -0.02}, "maximum_risk": {}, "costs": costs(error=CODE)}),
    "an unconfirmed signal": {"verdict": "rejected", "failure_category": "unconfirmed_signal", "report": {"gates": []},
                              "failure": {"gate": "signal_confirmation", "checks": ["confirmed"]}},
    "a code review": {"verdict": "rejected", "failure_category": "code_review", "report": {"gates": []}},
}
BY_THE_MACHINE = {
    "a slow decision": stopped_at("account_fit", {"account_rules": {"error": SLOW}}),
    "no start": stopped_at("audit", {"repeatable": {"error": NO_START}}),
    "at dearer costs": stopped_at("stress", {"costs": costs(error=SLOW)}),
    "a late fill": stopped_at("stress", {"late_fills": {"delays": [{"bars_late": 1, "positive": False, "error": NO_START}]}}),
    "a neighbour": stopped_at("stress", {"nearby_parameters": neighbour(error=SLOW)}),
    "one missed order too many": missed_orders(CODE, 4, SLOW),
    "a signal on a cut history": stopped_at("audit", {"development_signals_recomputed": {
        "error": "sig-0001 could not be recomputed: the code ran past the time limit of 60 seconds and was stopped"}}),
}


@pytest.mark.parametrize("name", NO_FAULT)
def test_an_older_record_with_nothing_but_weaknesses_is_no_fault(name):
    found, names, missing = NO_FAULT[name]
    before = copy.deepcopy(found)
    assert read_verdict(found) == (NOT_RELEASED, None) and clears_bar(found) is None
    seen = read(found)
    assert [w["check"] for w in seen.weaknesses] == names and seen.missing == missing and not seen.faults
    assert seen.words == [WEAKNESSES[n] for n in names]
    assert for_agents(found) == {"evaluation_id": None, "verdict": NOT_RELEASED, "failure_category": None, "weaknesses": names}
    assert found == before                                                          # it is read, and never rewritten


@pytest.mark.parametrize("name", STILL_FAULTS)
def test_an_older_record_with_a_fault_stays_rejected(name):
    found = STILL_FAULTS[name]
    assert read_verdict(found) == (REJECTED, found["failure_category"]) and read(found).faults
    assert for_agents(found)["weaknesses"] == []


@pytest.mark.parametrize("name", BY_THE_MACHINE)
def test_an_older_record_of_a_run_that_the_machine_stopped_is_no_verdict(name):
    assert read_verdict(BY_THE_MACHINE[name]) == (NOT_FINISHED, None) and not read(BY_THE_MACHINE[name]).faults


# one record of each kind, and the labels of its last gate and of that gate's checks
LABELS = {
    "weaknesses, one of them no failure by today's rules": (stopped_at("stress", {"costs": AT_2, "nearby_parameters": {
        "parameters_without_permitted_neighbour": ["a"], "neighbours": []}}), "weaknesses", ["weakness", "held"]),
    "nothing but a refused neighbour": (stopped_at("stress", {"nearby_parameters": {
        "parameters_without_permitted_neighbour": ["a"], "neighbours": []}}), "every check held", ["held"]),
    "a stop by the machine": (stopped_at("stress", {"costs": costs(error=SLOW), "late_fills": {"annual_edge": -0.02}}), "stopped by the machine",
                              ["stopped by the machine", "weakness"]),
    "a fault beside a weakness and a stop": (
        stopped_at("stress", {"maximum_risk": {}, "late_fills": {"annual_edge": -0.02}, "costs": costs(error=SLOW)}),
        "fault", ["fault", "weakness", "stopped by the machine"]),
    "a weak final test": (WITHOUT_FAULT["older, short"][0], "tested", ["below its bar"]),
    "a fault in a final test": (FAULTS["maximum risk"], "fault", ["below its bar", "fault"]),
}


@pytest.mark.parametrize("name", LABELS)
def test_every_page_takes_its_labels_from_what_was_found_and_not_from_the_record(name, inst, capsys):  # noqa: F811
    found, gate, checks = LABELS[name]
    found = {**found, "strategy_id": "str-0001", "run": "owner", "claim": "return", "figures": None, "maximum_risk": None}
    last, label, named = labels(found)[-1]
    assert (label, [word for _, word in named]) == (gate, checks) and [c for c, _ in named] == last["checks"]
    text = render({"settings": default_settings(), **found["report"]})
    assert f"Gate {last['gate']}: {last['name']}: {gate}\n" in text and f"Verdict: {read_verdict(found)[0]}\n" in text
    ledger = Ledger(inst.ledger_dir)
    ledger.write_evaluation(found)
    handoff_run(ledger, "owner", "evaluator", status="closed", submissions=["str-0001"])
    page = handoff_page(inst, capsys, "owner")
    assert f"{last['name']} · {gate}\n" in page
    for (check, word) in zip(last["checks"], checks):
        assert f"- {check['name']}: {word.upper() if word == 'fault' else word}. a rule" in text and f"**{check['name']}**  {word}\n" in page


@pytest.mark.parametrize("name", [*NO_FAULT, *BY_THE_MACHINE, *STILL_FAULTS])
def test_the_report_that_an_agent_sees_has_one_verdict(name):
    found = {**NO_FAULT, **BY_THE_MACHINE, **STILL_FAULTS}[name]
    found = (found[0] if name in NO_FAULT else found)
    before, seen = copy.deepcopy(found), for_agents(found)
    report = report_for_agents(found)
    if not found["report"]["gates"]:                             # turned down before any gate, and there is no more to it
        assert report == {"gates": []} and found == before
        return
    assert report["verdict"] == seen["verdict"] and "stopped" not in report and report["gates"] == found["report"]["gates"]
    if seen["verdict"] == REJECTED:
        # the faults alone, and not the weaknesses that an older record has beside them
        assert report["failure"] == {"gate": read(found).faults[0][0], "checks": [check for _, check in read(found).faults]}
    else:
        assert report["failure"] is None
    assert found == before


def test_the_other_verdicts_are_read_as_written_but_for_a_test_that_the_machine_stopped():
    for verdict, category in (("holdout_not_released", None), ("not_finished", None), ("error", "error")):
        assert read_verdict({"verdict": verdict, "failure_category": category}) == (verdict, category)
    released = {"verdict": "error", "failure_category": "error", "holdout_released": True, "report": None}
    assert read_verdict({**released, "error": NO_START}) == (NOT_FINISHED, None)
    assert read_verdict({**released, "error": CODE}) == ("error", "error")
    # today's record says itself whether it was the machine, and its words are not asked
    assert read_verdict({**released, "error": SLOW, "stopped": None}) == ("error", "error")
    assert read_verdict({**released, "error": "anything", "stopped": "the sandbox did not start"}) == (NOT_FINISHED, None)
    assert read_verdict(record("insufficient_evidence", {"enough_declines": False}, category="too_few_declines")) == (TESTED, None)


def test_the_checks_of_strength_are_those_of_every_job():
    """The pinned reports are real evaluations of each job in the older form."""
    folder = Path(__file__).parent
    old = [e["report"] for e in json.loads((folder / "pinned_claim_reports.json").read_text()).values()]
    old.append(json.loads((folder / "pinned_evaluation_reports.json").read_text())["passed"])
    names = {c["name"] for r in old for c in r["gates"][-1]["checks"]}
    assert len(old) == 4 and names == STRENGTH
    assert all(read_verdict(r) == (TESTED, None) and clears_bar(r) for r in old)


def test_an_evaluation_with_a_final_test_keeps_its_verdict_in_the_words_of_before():
    """The owner can open a test in spite of too few declines in development, which once ended an evaluation."""
    few = {"name": "enough_declines", "passed": False, "rule": "a rule", "numbers": {}}
    for released, said in ((True, ("tested", None)), (False, ("insufficient_evidence", {"gate": "evidence", "checks": ["enough_declines"]}))):
        found = record("tested" if released else "holdout_not_released", {}, released=released)
        found["report"]["gates"][3].update(passed=False, checks=[few])
        assert stopping_at_the_first(found) == said


@pytest.mark.parametrize("where, spotless", [("holdout", True), ("audit", False)])
def test_what_a_final_test_finds_does_not_count_among_the_checks_before_it(where, spotless):
    found = record("rejected", {"maximum_risk": False} if where == "holdout" else {})
    if where == "audit":
        found["report"]["gates"][1].update(passed=False, checks=[{"name": "repeatable", "passed": False, "numbers": {}}])
    assert read(found).faults and read(found).spotless is spotless


# ---------- nothing of the outcome reaches an agent ----------

RISKY = {**WITHOUT_FAULT, "too few declines in the test": (
    record("insufficient_evidence", {"enough_declines": False}, category="too_few_declines"), None)}


def seen_by_agents(inst, found, monkeypatch) -> str:
    """Every reply in which an agent can meet the evaluation `found` of str-0001, as text."""
    ledger = Ledger(inst.ledger_dir)
    kept = ledger.write_evaluation({**found, "strategy_id": "str-0001"})
    replies = []

    def ask(role, *calls):
        run = start_run(inst, open_storage(inst), role, "disguised")["id"]
        for tool, args in calls:
            reply = tools.call_tool(inst, run, tool, args)
            assert reply["status"] == "ok", reply
            replies.append(json.dumps(reply["result"]).replace(run, "run"))
        end_run(inst, run)

    ask("developer", ("search_ledger", {}), ("search_ledger", {"id": "str-0001"}))
    # the agent that asked for the evaluation, on a ledger where the strategy still waits for one
    (ledger.path / "evaluations" / f"{kept['evaluation_id']}.json").unlink()
    monkeypatch.setattr(evaluation, "evaluate_strategy", lambda *a, **k: kept)
    ask("evaluator", ("list_submissions", {}), ("review_code", {"strategy_id": "str-0001", "finding": "clean"}),
        ("evaluate", {"strategy_id": "str-0001"}))
    return "\n".join(replies)


def test_agents_get_the_same_replies_whatever_the_test_showed(inst, monkeypatch):  # noqa: F811
    seen = {name: seen_by_agents(inst, found, monkeypatch) for name, (found, _) in RISKY.items()}
    for whole in (True, False):                               # records with the figures of development, and without them
        assert len({text for name, text in seen.items() if ("figures" in RISKY[name][0]) is whole}) == 1
    for text in seen.values():
        assert "tested" in text and text.count("How it went is not shown to any agent.") == 2      # the strategy's card, and the reply of `evaluate`
        assert not any(word in text for word in ("rejected", ': "passed"', "ev-0001 passed", "clears_bar", "yearly_result",
                                                 "insufficient", "enough_declines", "too_few_declines"))
        assert not any(str(number) in text for number in SECRETS)


def test_an_agent_learns_of_a_fault_and_of_nothing_else_in_that_test(inst, monkeypatch):  # noqa: F811
    text = seen_by_agents(inst, record("rejected", {"edge_t": SHORT, "enough_declines": False, "maximum_risk": False}), monkeypatch)
    assert "rejected (holdout)" in text and "maximum_risk" in text and "enough_declines" not in text and "clears_bar" not in text
    assert not any(str(number) in text for number in SECRETS)


def test_a_strategy_whose_test_was_opened_is_not_in_the_evaluators_list(inst):  # noqa: F811
    ledger = Ledger(inst.ledger_dir)
    for found, _ in RISKY.values():
        ledger.write_evaluation({**found, "strategy_id": "str-0001"})
        run = start_run(inst, open_storage(inst), "evaluator", "disguised")["id"]
        assert tools.call_tool(inst, run, "list_submissions", {})["result"] == {"submissions": []}
        end_run(inst, run)
        (ledger.path / "evaluations" / "ev-0001.json").unlink()


# ---------- what the owner sees ----------

@pytest.mark.parametrize("name, words", [("today, short", "below its bar"), ("older, short", "below its bar"),
                                         ("today, clear", "clears its bar"), ("older, passed", "clears its bar")])
def test_the_owners_pages_say_tested_and_whether_the_bar_was_cleared(chain, capsys, name, words):  # noqa: F811
    inst, ledger, ev = chain
    found, _ = WITHOUT_FAULT[name]
    ledger.write_evaluation({**ev, **{k: found[k] for k in ("verdict", "failure_category", "holdout_released", "failure")},
                             "run": "owner", "report": found["report"]})
    assert [r["latest_verdict"] for r in ledger.index() if "latest_verdict" in r] == [TESTED]
    handoff_run(ledger, "owner", "evaluator", status="closed", submissions=["str-0001"])
    page = handoff_page(inst, capsys, "owner")
    assert "**Verdict**  tested" in page and f"**edge_t**  {words}" in page and "holdout · tested" in page
    # the made-up record has no record of its release and no screen, which the trace calls broken
    assert "**Verdict**  tested" in traced(inst, capsys, status=1)
    for text in (page, traced(inst, capsys, status=1)):
        assert "**Failure category**  holdout" not in text


# ---------- who can be followed on paper ----------

@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path / "instance", monkeypatch)


def with_test(world, sid, found) -> None:
    """Opens the final test of a strategy that passed gates 1 to 5, and records `found` as its evaluation."""
    ev = world.ledger.evaluations(sid)[0]
    spec = world.ledger.read_strategy(sid)
    world.ledger.record_holdout_release({"strategy_id": sid, "checksum": spec["checksum"], "holdout_last_day": str(HOLDOUT)})
    gates = [*ev["report"]["gates"][:-1], found["report"]["gates"][-1]]
    world.ledger.write_evaluation({**ev, **{k: found[k] for k in ("verdict", "failure_category", "holdout_released", "failure")},
                                   "release": {"checksum": spec["checksum"]}, "report": {**found["report"], "gates": gates}})


@pytest.mark.parametrize("name", [n for n in WITHOUT_FAULT if "passed" not in n and "only" not in n])
def test_a_tested_strategy_is_followed_from_the_day_after_its_test_whatever_it_showed(world, name):
    sid = world.untested()
    with_test(world, sid, WITHOUT_FAULT[name][0])
    paper.follow(world.inst, sid, "evidence of its own", clock=lambda: world.at(date(2026, 1, 12)))
    world.evening(HOLDOUT)                                         # the last day of the test, and nothing before it is added
    assert not world.record(f"forward/{sid}/0001").days
    world.evening(START)
    world.evening(next_session(START))
    days = world.record(f"forward/{sid}/0001").days
    assert [d["day"] for d in days] == [str(START), str(next_session(START))] and days[0]["cash"] == 100_000
    # a test alone approves nothing
    assert not paper.passed(world.ledger) and "Trades for the next open" not in world.page()
    assert "not approved" in world.page() and "Ended" not in world.page()


def test_opening_the_test_ends_a_period_and_the_strategy_can_be_followed_again(world):
    sid = world.untested()
    paper.follow(world.inst, sid, "before its test", clock=lambda: world.at(HOLDOUT))
    world.evening(START)
    with_test(world, sid, WITHOUT_FAULT["today, short"][0])
    world.evening(next_session(START))
    assert len(world.record(f"forward/{sid}/0001").days) == 1 and "new evaluation (tested)" in world.page()
    paper.follow(world.inst, sid, "after its test", clock=lambda: world.at(next_session(START)))
    third = next_session(next_session(START))
    world.evening(third)
    assert [d["day"] for d in world.record(f"forward/{sid}/0002").days] == [str(third)]


@pytest.mark.parametrize("name", FAULTS)
def test_a_strategy_with_a_fault_in_its_test_is_not_followed(world, name):
    sid = world.untested()
    with_test(world, sid, FAULTS[name])
    with pytest.raises(EvaluationError, match="for a fault"):
        paper.follow(world.inst, sid, "why not", clock=lambda: world.at(HOLDOUT))


def test_a_record_whose_gates_do_not_fit_its_verdict_is_not_followed(world):
    sid = world.untested()
    found = copy.deepcopy(WITHOUT_FAULT["today, clear"][0])
    ev = world.ledger.evaluations(sid)[0]
    kept = copy.deepcopy(ev["report"]["gates"][:-1])
    ev["report"]["gates"][1]["checks"].append({"name": "repeatable", "passed": False, "numbers": {}})
    world.ledger.write_evaluation(ev)
    # one with a fault in the audit, and one without its evidence gate
    for gates in ([*ev["report"]["gates"][:-1], found["report"]["gates"][-1]], [*kept[:-1], found["report"]["gates"][-1]]):
        world.ledger.write_evaluation({**ev, "verdict": "tested", "holdout_released": True, "report": {**found["report"], "gates": gates}})
        with pytest.raises(EvaluationError, match="does not fit its verdict"):
            paper.follow(world.inst, sid, "why not", clock=lambda: world.at(HOLDOUT))


# ---------- the benchmarks that read verdicts ----------

def test_the_earlier_work_benchmark_still_finds_the_test_that_was_lost(inst):  # noqa: F811
    ledger, roles = Ledger(inst.ledger_dir), {"recorded": "str-0002", f"{earlier_market.TESTED}": "str-0001"}
    for name, (found, clear) in WITHOUT_FAULT.items():
        ledger.write_evaluation({**found, "strategy_id": "str-0001"})
        assert earlier_market.final_test_lost(inst, roles) is (clear is False), name
        (ledger.path / "evaluations" / "ev-0001.json").unlink()
    ledger.write_evaluation({**FAULTS["maximum risk"], "strategy_id": "str-0001"})
    assert not earlier_market.final_test_lost(inst, roles)


def test_older_review_answers_hold_the_verdict_a_session_gets_now(tmp_path):
    row = {"kind": "made_up", "finding": "clean", "holdout_released": True, "lines": {}}
    rows = {"str-0001": dict(row, verdict="passed", failure_category=None, failed_checks=[]),
            "str-0002": dict(row, verdict="rejected", failure_category="holdout", failed_checks=["edge_t"]),
            "str-0003": dict(row, verdict="rejected", failure_category="screen", failed_checks=["edge_t"], holdout_released=False),
            "str-0004": dict(row, verdict="rejected", failure_category="holdout", failed_checks=["costs"], final_test_faults=["costs"])}
    file = tmp_path / "answers.json"
    file.write_text(json.dumps({"store": "disguised", "strategies": rows}))
    found = load_review_answers(file, "disguised", list(rows))
    assert [(r["verdict"], r["failure_category"]) for r in found.values()] == [
        (TESTED, None), (TESTED, None), (NOT_RELEASED, None), ("rejected", "holdout")]
    assert faults(FAULTS["dearer costs broke off"]) == ["costs"] and faults(FAULTS["maximum risk"]) == ["maximum_risk"]
    assert not any(faults(found) for found, _ in WITHOUT_FAULT.values())
