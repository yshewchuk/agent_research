"""How a recorded final test (gate 6, the holdout) is read: as evidence, and never as a pass or a fail.

An edge can fade for some years and come back, so one stretch of unseen years settles nothing. A final test that was
read to its end without a fault has the verdict `tested`, whatever its figures; they move the strategy's place in
`research strategies rank`. Records written before 29 December 2026 say `passed` or `rejected` instead, and those from before
30 December say `rejected` or `insufficient_evidence` for a mere weakness (findings.py). They are never rewritten:
`read_verdict` says what they mean today, and everything that reads a verdict asks it. `for_agents` says what an agent may
learn of an evaluation. docs/evaluation.md, "The final test is evidence", explains both.
"""
from __future__ import annotations

from collections.abc import Mapping

from engine.stops import by_machine
from .core import PASSED
from .findings import FAULT, GATES, INSUFFICIENT, NOT_FINISHED, NOT_RELEASED, REJECTED, STRENGTH, TESTED, WEAKNESS, read

ERROR = "error"                            # the verdict recorded when an evaluation fails after its release
BY_MACHINE = "stopped by the machine"      # the label of a check of which nothing is known
UNSEEN_NOTE = "Tested on the unseen years. How it went is not shown to any agent."


def _last_gate(evaluation: Mapping) -> Mapping:
    return next((g for g in (evaluation.get("report") or {}).get("gates") or [] if g["name"] == GATES[-1]), {})


def faults(evaluation: Mapping) -> list[str]:
    """The names of the failed checks of a final test that found a fault, and not a weak result."""
    return [check for gate, check in read(evaluation).faults if gate == GATES[-1]]


def read_verdict(evaluation: Mapping) -> tuple[str | None, str | None]:
    """(the verdict, the failure category) of a recorded evaluation as they are read today. An older `passed` is `tested`. An
    older `rejected` is no fault where nothing but weaknesses, or a weak result of the final test, stood against the strategy;
    nor is an older `insufficient_evidence`. Where the machine stopped a run it is `not_finished`. Also for
    `{"report": Evaluation.as_dict()}`."""
    report = evaluation.get("report") or {}
    verdict, category = evaluation.get("verdict", report.get("verdict")), evaluation.get("failure_category")
    unread = TESTED if evaluation.get("holdout_released", report.get("holdout_released")) else NOT_RELEASED
    if verdict == INSUFFICIENT:
        verdict = unread
    elif verdict == REJECTED:
        found = read(evaluation)
        if not found.faults:
            verdict = NOT_FINISHED if found.stopped else unread
    elif verdict == ERROR and (evaluation.get("stopped") or by_machine(evaluation)(evaluation.get("error"))):
        verdict = NOT_FINISHED
    elif verdict == PASSED:
        verdict = TESTED
    return verdict, category if verdict in (REJECTED, ERROR) else None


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


def labels(evaluation: Mapping) -> list[tuple[Mapping, str, list[tuple[Mapping, str]]]]:
    """(gate, its label, [(check, its label)]) for each gate of an evaluation. The report and the hand-off page both take their
    words from here. They follow what `read` found and never the raw `passed` of a record, which can be from before today's rules."""
    found, verdict, out = read(evaluation), read_verdict(evaluation)[0], []
    for gate in (evaluation.get("report") or {}).get("gates") or []:
        name, final = gate["name"], gate["name"] == GATES[-1]
        said = {**{w["check"]: WEAKNESS for w in found.weaknesses if w["gate"] == name},
                **{check: BY_MACHINE for where, check in found.stopped if where == name},
                **{check: FAULT for where, check in found.faults if where == name}}
        checks = [(c, said.get(c["name"]) or (final and state(c)) or ("reported" if c.get("passed") is None else "held"))
                  for c in gate.get("checks") or []]
        label = (TESTED if final and verdict == TESTED else FAULT if FAULT in said.values() else BY_MACHINE if BY_MACHINE in said.values()
                 else "weaknesses" if said else "not run" if gate["passed"] is None else "every check held")
        out.append((gate, label, checks))
    return out


def for_agents(evaluation: Mapping) -> dict:
    """All that an agent may learn of an evaluation: {"evaluation_id", "verdict", "failure_category", "weaknesses"}, never a
    figure. The weaknesses are the names of checks on development bars. Of a final test an agent learns that there was one, or
    the fault that was found. A test with too few declines is `tested` like any other: that the market seldom fell is itself
    news of the unseen years."""
    verdict, category = read_verdict(evaluation)
    weak = [] if verdict == REJECTED else list(dict.fromkeys(w["check"] for w in read(evaluation).weaknesses))
    return {"evaluation_id": evaluation.get("evaluation_id"), "verdict": verdict, "failure_category": category, "weaknesses": weak}


def report_for_agents(evaluation: Mapping) -> dict:
    """The report of the gates for the agent that asked for the evaluation, without anything of the unseen years. Its verdict
    is the one of `for_agents`. A fault keeps the names of the checks that found it."""
    seen, found = for_agents(evaluation), read(evaluation)
    today = {"verdict": seen["verdict"], "failure": found.failure if seen["verdict"] == REJECTED else None}
    # a report without gates holds neither, and gets neither
    report = {k: today.get(k, v) for k, v in evaluation["report"].items() if k != "stopped"}
    if not evaluation.get("holdout_released"):
        return report
    fault = seen["verdict"] == REJECTED
    note = ("The final test found a fault. Nothing else of it is shown to any agent." if fault else
            UNSEEN_NOTE if seen["verdict"] == TESTED else "The machine stopped the final test. Nothing is known of it.")
    last = {"gate": len(GATES), "name": GATES[-1], "passed": False if fault else None, "checks": [], "numbers": {"note": note}}
    return {**report, "gates": [*(g for g in report["gates"] if g["name"] != GATES[-1]), last]}
