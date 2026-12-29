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
from engine.gates import GATES, REJECTED, TESTED, clears_bar, read_verdict
from engine.gates.tested import STRENGTH, faults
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


def test_verdicts_from_before_the_final_test_are_read_as_written():
    screen = record("rejected", {"edge_t": False}, released=False, category="screen")
    for found in (screen, {"verdict": "insufficient_evidence", "failure_category": "evidence"}, {"verdict": "error"},
                  {"verdict": "holdout_not_released"}):
        assert read_verdict(found) == (found["verdict"], found.get("failure_category")) and clears_bar(found) is None


def test_the_checks_of_strength_are_those_of_every_job():
    """The pinned reports are real evaluations of each job in the older form."""
    folder = Path(__file__).parent
    old = [e["report"] for e in json.loads((folder / "pinned_claim_reports.json").read_text()).values()]
    old.append(json.loads((folder / "pinned_evaluation_reports.json").read_text())["passed"])
    names = {c["name"] for r in old for c in r["gates"][-1]["checks"]}
    assert len(old) == 4 and names - {"enough_declines"} == STRENGTH
    assert all(read_verdict(r) == (TESTED, None) and clears_bar(r) for r in old)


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


def test_a_tested_strategy_still_needs_the_five_gates_before(world):
    sid = world.untested()
    found = copy.deepcopy(WITHOUT_FAULT["today, clear"][0])
    ev = world.ledger.evaluations(sid)[0]
    ev["report"]["gates"][4]["passed"] = False
    world.ledger.write_evaluation(ev)
    gates = [*ev["report"]["gates"][:-1], found["report"]["gates"][-1]]
    world.ledger.write_evaluation({**ev, "verdict": "tested", "holdout_released": True, "report": {**found["report"], "gates": gates}})
    with pytest.raises(EvaluationError, match="all five gates"):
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
        (TESTED, None), (TESTED, None), ("rejected", "screen"), ("rejected", "holdout")]
    assert faults(FAULTS["dearer costs broke off"]) == ["costs"] and faults(FAULTS["maximum risk"]) == ["maximum_risk"]
    assert not any(faults(found) for found, _ in WITHOUT_FAULT.values())
