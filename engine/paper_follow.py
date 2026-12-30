"""Owner decisions to follow a frozen strategy in which no fault was found, whatever its weaknesses and whether or not its
final test was opened. No evaluation or simulation runs here."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime
from zoneinfo import ZoneInfo

from .evaluation import EvaluationError
from .gates import GATES, NO_TESTS_LEFT, NOT_FINISHED, NOT_RELEASED, PASSED, REJECTED, TESTED, read, read_verdict
from .ledger import Ledger
from .sessions import EXCHANGE_TZ, next_session
from .util import parse_date

FORWARD = "forward"


def local_day(written: str) -> date:
    moment = datetime.fromisoformat(written)
    if moment.tzinfo is None:
        raise ValueError("missing time zone")
    return moment.astimezone(ZoneInfo(EXCHANGE_TZ)).date()


def development_weights(evaluation: dict) -> dict:
    """The mix fixed by the audit, before any holdout decision."""
    audit = next(g for g in evaluation["report"]["gates"] if g["name"] == "audit")
    weights = audit["numbers"].get("average_weights")
    if not isinstance(weights, dict) or not weights:
        raise EvaluationError("the evaluation lacks the development weights for the comparison mix")
    return weights


def check_evaluation(ledger: Ledger, spec: dict, evaluation: dict) -> None:
    """Accept every evaluation that found no fault (engine/gates/findings.py), with the final test not run or read to its end
    whatever its figures. Not one that the machine stopped, before the final test or in it: nobody knows what it would have found,
    and a strategy can bring such a stop about. An older record may end at the first gate that found a weakness."""
    original = ledger.first_committed(f"evaluations/{evaluation['evaluation_id']}.json")
    if original is None or json.loads(original) != evaluation:
        raise EvaluationError("the evaluation changed after it was recorded")
    verdict, (found, _) = evaluation.get("verdict"), read_verdict(evaluation)
    if verdict == PASSED:
        raise EvaluationError("it already passed by the older rule and belongs on the approved page")
    if found == REJECTED:
        if evaluation.get("holdout_released") or (evaluation.get("failure") or {}).get("gate") == "holdout":
            raise EvaluationError("it was rejected at the holdout test, for a fault")
        raise EvaluationError("its latest evaluation rejected it before the holdout test")
    released = evaluation.get("holdout_released") is True and found == TESTED
    if found == NOT_FINISHED:
        raise EvaluationError("the machine stopped its final test, so nobody knows whether that would have found a fault"
                              if evaluation.get("holdout_released") else "the machine stopped its latest evaluation, which a new one can repeat")
    if not released and (evaluation.get("holdout_released") is not False or evaluation.get("release") is not None):
        raise EvaluationError("the evaluation does not show an unused holdout")
    if found not in (TESTED, NOT_RELEASED):
        raise EvaluationError("its latest evaluation ended without a verdict")
    if evaluation.get("checksum") != spec["checksum"] or evaluation.get("strategy_id") != spec["strategy_id"]:
        raise EvaluationError("the evaluation does not match the frozen strategy and checksum")
    report = evaluation.get("report") or {}
    gates = {g["name"]: g for g in report.get("gates") or []}
    if (tuple(gates) != GATES[:len(gates)] or report.get("holdout_released") is not released or report.get("verdict") != verdict
            or read(evaluation).faults):
        raise EvaluationError("the report of the latest evaluation does not fit its verdict")
    if not released and any(c["name"] != NO_TESTS_LEFT for c in gates.get(GATES[-1], {"checks": []})["checks"]):
        raise EvaluationError("the latest evaluation shows results of a holdout that was not released")
    if parse_date(evaluation["holdout"]["last_day"]) <= parse_date(spec["seen_through"]):
        raise EvaluationError("the evaluation has no valid holdout end")
    development_weights(evaluation)


def eligible(ledger: Ledger, spec: dict) -> dict:
    evaluations = ledger.evaluations(spec["strategy_id"])
    if not evaluations:
        raise EvaluationError("this strategy has no evaluation")
    latest = evaluations[-1]
    try:
        check_evaluation(ledger, spec, latest)
    except (KeyError, TypeError, ValueError, AttributeError, StopIteration):
        raise EvaluationError("the evaluation is incomplete or has an invalid holdout end") from None
    if ledger.holdout_release(spec["checksum"]) is not None and not latest.get("holdout_released"):
        raise EvaluationError("the holdout was already released for this checksum")
    return latest


@dataclass(frozen=True)
class Period:
    folder: str
    began: date
    evaluation: dict
    start: date
    ended: str | None
    overlaps: bool


def periods(ledger: Ledger, root: str, spec: dict) -> list[Period]:
    """Read each decision with its original evaluation. A later evaluation or release retires it
    even without an explicit stop. Never move an existing account to a new test boundary: one that is followed
    again after its final test starts after that test's last day."""
    sid = spec["strategy_id"]
    base = ledger.path / root / FORWARD / sid
    if not base.exists():
        return []
    evaluations = ledger.evaluations(sid)
    latest = evaluations[-1]
    release = ledger.holdout_release(spec["checksum"])
    by_id = {e["evaluation_id"]: e for e in evaluations}
    # A later evaluation or release can extend the sealed period. Even a subsequent
    # shorter evaluation must not make those days visible again.
    boundaries = {}
    sealed_through = date.min
    for evaluation in evaluations:
        if end := (evaluation.get("holdout") or {}).get("last_day"):
            sealed_through = max(sealed_through, parse_date(end))
        boundaries[evaluation["evaluation_id"]] = sealed_through
    if release and release.get("holdout_last_day"):
        sealed_through = max(sealed_through, parse_date(release["holdout_last_day"]))
    out = []

    def event(path, action):
        doc = json.loads(path.read_text())
        if (doc["action"] != action or doc["strategy_id"] != sid or doc["checksum"] != spec["checksum"]
                or not doc["reason"].strip()):
            raise ValueError("invalid owner decision")
        return doc

    for i, folder in enumerate(sorted(base.iterdir()), 1):
        if folder.name != f"{i:04d}" or (out and not out[-1].ended):
            raise ValueError("invalid sequence of owner decisions")
        began = event(folder / "follow.json", "follow")
        evaluation = by_id[began["evaluation_id"]]
        check_evaluation(ledger, spec, evaluation)
        day = local_day(began["written"])
        start = next_session(max(day, boundaries[began["evaluation_id"]]))
        ended = None
        stop = folder / "unfollow.json"
        if stop.exists():
            ended = f"Stopped on {local_day(event(stop, 'unfollow')['written'])}."
        elif latest != evaluation:
            ended = f"Ended after a new evaluation ({read_verdict(latest)[0]})."
        elif release is not None and not evaluation.get("holdout_released"):
            ended = "Ended when the holdout was released."
        out.append(Period(str(folder.relative_to(ledger.path / root)), day, evaluation, start, ended,
                          start <= sealed_through))
    return out
