"""How a recorded final test (gate 6, the holdout) is read: as evidence, and never as a pass or a fail.

An edge can fade for some years and come back, so one stretch of unseen years settles nothing. A final test that was
read to its end without a fault has the verdict `tested`, whatever its figures; they move the strategy's place in
`research strategies rank`. Records written before 29 December 2026 say `passed` or `rejected` instead. They are never
rewritten: `read_verdict` says what they mean today, and everything that reads a verdict asks it. `for_agents` says what an
agent may learn of an evaluation. docs/evaluation.md, "The final test is evidence", explains both.
"""
from __future__ import annotations

from collections.abc import Mapping

from .core import GATES, INSUFFICIENT, PASSED, REJECTED, TESTED, TOO_FEW_DECLINES

# the checks of a final test that say how strong its result was, by job; whatever else fails in one is a fault
STRENGTH = frozenset({
    "edge_t",                                                                               # return
    "downside_size", "downside_t", "yearly_return", "worst_fall", "holding_less",           # lower risk
    "beats_cash", "steadier", "steadier_t", "worst_stretch",                                # steady growth
    "above_cash_t", "own_choice", "beyond_mix_t", "given_back",                             # falling markets, with beats_cash
    "costs"})                                                                               # every job but return
UNSEEN_NOTE = "Tested on the unseen years. How it went is not shown to any agent."


def _last_gate(evaluation: Mapping) -> Mapping:
    return next((g for g in (evaluation.get("report") or {}).get("gates") or [] if g["name"] == GATES[-1]), {})


def _of_strength(check: Mapping) -> bool:
    """Whether a failed check says that the result was weak. `costs` also fails where the run at dearer costs broke off,
    which is a fault."""
    return check["name"] in STRENGTH and not {"error", "breach"} & (check.get("numbers") or {}).keys()


def faults(evaluation: Mapping) -> list[str]:
    """The names of the failed checks of a final test that found a fault, and not a weak result."""
    return [c["name"] for c in _last_gate(evaluation).get("checks") or [] if c.get("passed") is False and not _of_strength(c)]


def read_verdict(evaluation: Mapping) -> tuple[str | None, str | None]:
    """(the verdict, the failure category) of a recorded evaluation as they are read today. An older `passed` is `tested`,
    and so is an older `rejected` at the final test where nothing but the strength of the result fell short."""
    verdict, category = evaluation.get("verdict"), evaluation.get("failure_category")
    if verdict == REJECTED and evaluation.get("holdout_released"):
        if any(c.get("passed") is False for c in _last_gate(evaluation).get("checks") or []) and not faults(evaluation):
            verdict = TESTED
    return (TESTED, None) if verdict in (PASSED, TESTED) else (verdict, category)


def cleared(check: Mapping) -> bool | None:
    """Whether a check of a final test that says how strong the result was clears its bar, in a record of either form;
    None for any other check."""
    return (check.get("numbers") or {}).get("clears_bar", check.get("passed")) if check["name"] in STRENGTH else None


def state(check: Mapping) -> str | None:
    """`cleared` in words, for the owner's pages."""
    found = cleared(check)
    return None if found is None else "clears its bar" if found else "below its bar"


def clears_bar(evaluation: Mapping) -> bool | None:
    """Whether the result of a final test clears the bar that luck alone seldom reaches. For the reader and for
    measurements of the evaluator; it decides nothing. None for an evaluation that is not `tested`."""
    if read_verdict(evaluation)[0] != TESTED:
        return None
    return all(cleared(c) is not False for c in _last_gate(evaluation).get("checks") or [])


def for_agents(evaluation: Mapping) -> dict:
    """All that an agent may learn of an evaluation: {"evaluation_id", "verdict", "failure_category"}, never a figure. Of a
    final test it learns that there was one, or the fault that was found. A test with too few declines counts as tested here:
    that the market seldom fell is itself news of the unseen years."""
    verdict, category = read_verdict(evaluation)
    if evaluation.get("holdout_released") and verdict == INSUFFICIENT:
        verdict, category = TESTED, None
    return {"evaluation_id": evaluation.get("evaluation_id"), "verdict": verdict, "failure_category": category}


def report_for_agents(evaluation: Mapping) -> dict:
    """The report of the gates for the agent that asked for the evaluation, without anything of the unseen years. A
    fault keeps the names of the checks that found it."""
    report, seen = evaluation["report"], for_agents(evaluation)
    if not evaluation.get("holdout_released"):
        return report
    tested, failure = seen["verdict"] == TESTED, report.get("failure")
    if failure:
        failure = {**failure, "checks": [name for name in failure["checks"] if name != TOO_FEW_DECLINES]}
    last = {"gate": len(GATES), "name": GATES[-1], "passed": None if tested else False, "checks": [],
            "numbers": {"note": UNSEEN_NOTE if tested else "The final test found a fault. Nothing else of it is shown to any agent."}}
    return {**report, "verdict": seen["verdict"], "failure": None if tested else failure,
            "gates": [*(g for g in report["gates"] if g["name"] != GATES[-1]), last]}
