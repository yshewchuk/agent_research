"""Render an evaluation as readable text."""
from __future__ import annotations

from collections.abc import Mapping

from .core import Evaluation

_SKIP = {"report", "neighbours", "runs", "annual_edges", "errors", "average_weights", "fair_benchmark_weights",
         "edge", "rerun", "reported", "missing", "undeclared"}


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


def _status(passed) -> str:
    return {True: "passed", False: "FAILED", None: "reported"}[passed]


def render(evaluation: Evaluation | Mapping) -> str:
    report = evaluation.as_dict() if isinstance(evaluation, Evaluation) else evaluation
    lines = [f"Verdict: {report['verdict']}"]
    if report["failure"]:
        lines.append(f"Stopped at: {report['failure']['gate']} ({', '.join(report['failure']['checks']) or '-'})")
    lines.append(f"Holdout released: {'yes' if report['holdout_released'] else 'no'}")
    for gate in report["gates"]:
        state = "not run" if gate["passed"] is None else _status(gate["passed"])
        lines.append("")
        lines.append(f"Gate {gate['gate']}: {gate['name']}: {state}")
        if gate["numbers"]:
            lines.append("  " + ", ".join(_flat(gate["numbers"])))
        for check in gate["checks"]:
            lines.append(f"  - {check['name']}: {_status(check['passed'])}. {check['rule']}")
            numbers = check["numbers"]
            flat = _flat(numbers)
            if flat:
                lines.append("      " + ", ".join(flat))
            for row in numbers.get("runs", []):
                lines.append("      costs x{}: annual edge {}, t {}".format(
                    _number(row.get("multiple")), _number(row.get("annual_edge")), _number(row.get("t"))))
            for row in numbers.get("neighbours", []):
                if row.get("permitted") is False:
                    lines.append("      {}={} ({}): not permitted by the account ({}), left out".format(
                        row["parameter"], _number(row["value"]), "/".join(f"{s:+.0%}" for s in row["steps"]),
                        (row.get("breach") or {}).get("rule")))
                    continue
                lines.append("      {}={} ({}{}): annual edge {}, t {}".format(
                    row["parameter"], _number(row["value"]), "/".join(f"{s:+.0%}" for s in row["steps"]),
                    ", must be positive" if row["positive_required"] else "", _number(row.get("annual_edge")),
                    _number(row.get("t"))))
            if "annual_edges" in numbers:
                edges = [e for e in numbers["annual_edges"] if e is not None]
                if edges:
                    lines.append(f"      annual edge over seeds: min {_number(min(edges))}, "
                                 f"max {_number(max(edges))}")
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
