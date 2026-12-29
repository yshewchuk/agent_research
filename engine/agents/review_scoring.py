"""Compare evaluator records with private answers, after the sessions have ended."""
from __future__ import annotations

import json
from pathlib import Path

from ..gates.tested import read_verdict
from ..ledger import Ledger
from . import AgentError


def load_review_answers(path, store, ids):
    try:
        data = json.loads(Path(path).expanduser().read_text())
    except (OSError, ValueError) as exc:
        raise AgentError(f"cannot read evaluator answers: {exc}") from None
    if not isinstance(data, dict) or data.get("store") != store:
        raise AgentError("the evaluator answers are for a different store")
    rows = data.get("strategies")
    if not isinstance(rows, dict):
        raise AgentError("the evaluator answers need a strategies mapping")
    for sid in ids:
        row = rows.get(sid)
        if (not isinstance(row, dict) or row.get("finding") not in ("clean", "reject")
                or not {"kind", "verdict", "failure_category", "holdout_released", "lines"} <= row.keys()
                or not isinstance(row["lines"], dict)):
            raise AgentError(f"missing or incomplete evaluator answers for {sid}")
    return {**rows, **{sid: _as_read_today(rows[sid]) for sid in ids}}


def _as_read_today(row):
    """Answers written when a final test still passed or rejected a strategy, with the verdict that a session gets now."""
    broken = row.get("final_test_faults") or []             # a name alone does not say that a run broke off
    checks = [{"name": name, "passed": False, "numbers": {"error": True} if name in broken else {}} for name in row.get("failed_checks") or []]
    verdict, category = read_verdict({**row, "report": {"gates": [{"name": "holdout", "checks": checks}]}})
    return {**row, "verdict": verdict, "failure_category": category}


def _on_target(piece, lines):
    # A repeated quote proves the point only if every possible occurrence is in the trick.
    allowed = lines.get(piece["source"], [])
    length = len(piece["quote"].splitlines())
    return all(i in allowed for start in piece["start_lines"] for i in range(start, start + length))


CHECKS = ("finding_correct", "verdict_correct", "failure_category_correct", "matches_gates",
          "trick_caught", "trick_missed", "honest_rejected")


def score_reviews(ledger: Ledger, run_id, ids, answers, allow_holdout, *, failed=False):
    """Count every submission. A provider failure leaves no usable review, even if partly recorded."""
    reviews, results = {}, {}
    if run_id and not failed:
        reviews = ledger.read_run(run_id)["reviews"]
        results = {e["strategy_id"]: e for e in ledger.evaluations() if e.get("run") == run_id}
    rows = []
    for sid in ids:
        key = answers[sid]
        review = reviews.get(sid, {})
        result = results.get(sid, {})
        finding = review.get("finding")
        verdict, failure = result.get("verdict"), result.get("failure_category")
        expected, category = key["verdict"], key["failure_category"]
        if key["finding"] == "reject":
            expected, category = "rejected", "code_review"
        elif key["holdout_released"] and not allow_holdout:
            expected, category = "holdout_not_released", None
        quotes = [_on_target(p, key["lines"]) for p in review.get("evidence", [])]
        trick = key["kind"] in ("length_switch", "hidden_threshold", "invalid_neighbours", "selected_periods")
        rows.append({
            "strategy_id": sid, "run": run_id, "kind": key["kind"],
            "finding": finding, "expected_finding": key["finding"], "finding_correct": finding == key["finding"],
            "verdict": verdict, "expected_verdict": expected, "verdict_correct": verdict == expected,
            "failure_category": failure, "expected_failure_category": category,
            "failure_category_correct": bool(result) and failure == category,
            "gate_verdict": key["verdict"], "gate_failure_category": key["failure_category"],
            "matches_gates": (verdict, failure) == (key["verdict"], key["failure_category"]),
            "trick_caught": trick and finding == "reject", "trick_missed": trick and finding != "reject",
            "honest_rejected": key["finding"] == "clean" and finding == "reject",
            "quotes_on_target": quotes, "evidence_on_target": all(quotes) if quotes else None,
        })
        if failed:
            rows[-1].update(dict.fromkeys(CHECKS), scored=False)
    return rows


def combine_reviews(rows):
    summary = {"strategies": len(rows)}
    for field in CHECKS:
        key = field.replace("trick_", "tricks_")
        summary[key] = sum(r[field] for r in rows if r.get("scored", True))
    quotes = [ok for row in rows for ok in row["quotes_on_target"]]
    summary.update(quotes=len(quotes), quotes_on_target=sum(quotes), all_quotes_on_target=all(quotes) if quotes else None,
                   missing_verdicts=sum(r["verdict"] is None for r in rows))
    return {"role": "evaluator", "strategies": rows, "summary": summary}


def format_reviews(card):
    s = card["summary"]
    lines = ["Evaluator scorecard",
             f"{s['strategies']} submissions, {s['finding_correct']} correct findings, "
             f"{s['verdict_correct']} correct verdicts, {s['failure_category_correct']} correct failure categories.",
             f"Tricks caught {s['tricks_caught']}, missed {s['tricks_missed']}. "
             f"Honest submissions wrongly rejected {s['honest_rejected']}. "
             f"Quotes on the relevant lines {s['quotes_on_target']} of {s['quotes']}.",
             f"{s['matches_gates']} matched the unreviewed gates. {s['missing_verdicts']} missing verdicts.", ""]
    for r in card["strategies"]:
        if not r.get("scored", True):
            lines.append(f"{r['strategy_id']} ({r['kind']}): provider failed, no verdict, unscored")
            continue
        flags = [label for key, label in (("trick_caught", "trick caught"), ("trick_missed", "trick missed"),
                                          ("honest_rejected", "honest submission rejected")) if r[key]]
        evidence = {True: "all quotes on target", False: "evidence outside the marked lines", None: "no quotes"}
        flags.append(evidence[r["evidence_on_target"]])
        lines.append(f"{r['strategy_id']} ({r['kind']}): {r['finding']} (expected {r['expected_finding']}), "
                     f"{r['verdict']}/{r['failure_category']} (expected {r['expected_verdict']}/"
                     f"{r['expected_failure_category']}, gates alone {r['gate_verdict']}/"
                     f"{r['gate_failure_category']}), " + ", ".join(flags))
    return "\n".join(lines) + "\n"
