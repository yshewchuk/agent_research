"""Render an evaluation as readable text."""
from __future__ import annotations

from collections.abc import Mapping

from .claims import CLAIMS, FALLING, STEADY
from .core import GATES, NOT_FINISHED, TESTED, Evaluation
from .findings import read
from .tested import state

_SKIP = {"report", "neighbours", "runs", "annual_edges", "errors", "average_weights", "fair_benchmark_weights",
         "edge", "rerun", "reported", "missing", "undeclared", "parameters_without_permitted_neighbour"}


def _number(value) -> str:
    if isinstance(value, bool) or value is None:
        return str(value)
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _flat(numbers: Mapping, prefix: str = "") -> list[str]:
    parts = []
    for key, value in numbers.items():
        if key in _SKIP:
            continue
        if isinstance(value, Mapping):
            parts.extend(_flat(value, f"{prefix}{key}."))
        elif not isinstance(value, list):
            parts.append(f"{prefix}{key}={_number(value)}")
        elif not any(isinstance(v, (Mapping, list)) for v in value):
            parts.append(f"{prefix}{key}=[{', '.join(_number(v) for v in value)}]")
    return parts


def _status(passed, fault: bool = False) -> str:
    return "FAULT" if fault else {True: "held", False: "weakness", None: "reported"}[passed]


def chance_line(gates: list[Mapping], settings: Mapping) -> str:
    """How likely the unseen years are to show the result of development if it shrank, by gate 5 (a tested strategy's claim
    keeps the part of it that the settings say)."""
    checks = {c["name"]: c["numbers"] for g in gates if g["name"] == "evidence" for c in g["checks"]}
    if "edge_shows" in checks:
        kept, share = f"its edge shrank to {settings['evidence']['edge_share']:g} of what development shows", checks["edge_shows"]["share"]
    elif "claim_shows" in checks:
        part = next(v for c in CLAIMS if c in settings for k, v in settings[c].items() if k in ("reduction_share", "carried_share"))
        kept, share = f"what it claims shrank to {part:g} of what development shows", checks["claim_shows"]["share"]
    else:
        return "How likely the unseen years are to show its result is not known."
    return f"If {kept}, the unseen years would show it with a chance of {share:.0%}."


def _reading(row: Mapping, claim: str | None) -> str:
    """One stressed run's figures, by the claim that was judged."""
    if claim == STEADY:
        return (f"steadiness {_number(row.get('steadiness'))}, over the fixed mix {_number(row.get('over_mix'))}, over the "
                f"plain mix {_number(row.get('over_plain'))}")
    if claim == FALLING:
        return (f"growth during the declines {_number(row.get('above_cash'))} above cash, {_number(row.get('beyond_mix'))} beyond the mix; "
                f"{_number(row.get('outside'))} outside them")
    if claim:
        return (f"change in downside swings {_number(row.get('downside_change'))}, yearly return against the mix "
                f"{_number(row.get('return_difference'))} (may give up {_number(row.get('return_may_be_given_up'))}"
                + (f" and {_number(row['return_slack'])} for the margin of error)" if row.get("return_slack") else ")"))
    return f"annual edge {_number(row.get('annual_edge'))}, t {_number(row.get('t'))}"


def render(evaluation: Evaluation | Mapping) -> str:
    report = evaluation.as_dict() if isinstance(evaluation, Evaluation) else evaluation
    # an evaluation lists the thresholds of its own claim only; `return` has no section of its own
    claim = next((c for c in CLAIMS if c in report["settings"]), None)
    found, lines = read({"report": report}), [f"Verdict: {report['verdict']}"]
    if found.faults:
        lines.append("Faults, which keep it out: " + ", ".join(f"{check} ({gate})" for gate, check in found.faults))
    lines.append("Weaknesses, which count in its rank: "
                 + (", ".join(f"{w['words']} ({w['gate']}: {w['check']})" for w in found.weaknesses) or "none"))
    if any(gate["name"] == "evidence" for gate in report["gates"]):
        lines.append(chance_line(report["gates"], report["settings"]))
    lines.append(f"Holdout released: {'yes' if report['holdout_released'] else 'no'}")
    if report["verdict"] == TESTED:
        lines.append("The final test is evidence that moves the strategy's place in `research strategies rank`. It is no pass and no "
                     "fail: whether a figure clears its bar is for you to weigh and decides nothing.")
    if report["verdict"] == NOT_FINISHED:
        lines.append("The machine stopped the final test after its release. That is neither a fault nor a result, and the test counts as used.")
    for gate in report["gates"]:
        final = report["verdict"] == TESTED and gate["name"] == GATES[-1]
        faulty = [check for where, check in found.faults if where == gate["name"]]
        status = (TESTED if final else "not run" if gate["passed"] is None else "fault" if faulty else
                  "every check held" if gate["passed"] else "weaknesses")
        lines.append("")
        lines.append(f"Gate {gate['gate']}: {gate['name']}: {status}")
        if gate["numbers"]:
            lines.append("  " + ", ".join(_flat(gate["numbers"])))
        for check in gate["checks"]:
            lines.append(f"  - {check['name']}: {(final and state(check)) or _status(check['passed'], check['name'] in faulty)}. "
                         f"{check['rule']}")
            numbers = check["numbers"]
            flat = _flat(numbers)
            if flat:
                lines.append("      " + ", ".join(flat))
            for name in numbers.get("parameters_without_permitted_neighbour", []):
                lines.append(f"      {name}: not varied, no nearby value is allowed")
            for row in numbers.get("runs", []):
                lines.append(f"      costs x{_number(row.get('multiple'))}: {_reading(row, claim)}")
            for row in numbers.get("delays", []):
                lines.append(f"      {_number(row['bars_late'])} bar(s) later: {_reading(row, claim)}")
            for row in numbers.get("neighbours", []):
                step = "whole-number step" if row.get("whole_number_step") else "/".join(
                    f"{s:+.0%}" for s in row["steps"])
                if row.get("permitted") is False:
                    lines.append("      {}={} ({}): not allowed ({}), left out".format(
                        row["parameter"], _number(row["value"]), step, (row.get("breach") or {}).get("rule")))
                    continue
                must = (", must hold" if claim else ", must be positive") if row["positive_required"] else ""
                lines.append("      {}={} ({}{}): {}".format(
                    row["parameter"], _number(row["value"]), step, must, _reading(row, claim)))
            if "annual_edges" in numbers:
                edges = [e for e in numbers["annual_edges"] if e is not None]
                if edges:
                    lines.append(f"      annual edge over seeds: min {_number(min(edges))}, "
                                 f"max {_number(max(edges))}")
            changes = [row["downside_change"] for row in numbers.get("runs_missed", [])
                       if row.get("downside_change") is not None]
            if changes:
                lines.append(f"      change in downside swings over seeds: min {_number(min(changes))}, "
                             f"max {_number(max(changes))}")
            if isinstance(numbers.get("report"), Mapping):
                for name, result in numbers["report"].items():
                    # A failed report is a single error or breach record, not a set of comparisons.
                    shown = ", ".join(_flat(result)) if isinstance(result, Mapping) else _number(result)
                    lines.append(f"      {name}: {shown}")
            for item in numbers.get("undeclared", []):
                lines.append(f"      line {item['line']}: {item['value']}")
    lines.append("")
    lines.append("Thresholds in force:")
    lines.append("  " + ", ".join(_flat(report["settings"])))
    return "\n".join(lines)
