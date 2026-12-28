"""How a benchmark counts sessions by the way they ended.

A session stopped by its limit of turns, time or cost is a result of the agent: it is scored on what it
did, and the scorecard says how many there were. A session lost to the machine or the provider says
nothing of the agent. It has no score, whichever provider it ran on, and never counts as a zero.
"""
from __future__ import annotations

from collections.abc import Iterable

from .trial import FAILED_ENDS

LIMIT_ENDS = ("turn_limit", "time_limit", "budget")
LIMITED = "stopped_by_limit"
COUNTS = ("finished", LIMITED, "started", "scored")
# What a row says of a session whatever became of it. The rest is what it was given for its work.
_FACTS = {"label", "run", "ended", "variant", "row", "place", "instance", "records", "situation", "trials", "tests", "tool_calls",
          "refused_calls", "backtests", "turns", "cost_usd", "wall_seconds", "minutes"}


def count_endings(rows: Iterable[dict]) -> dict[str, int]:
    rows = list(rows)
    return {"finished": sum(r.get("ended") == "finished" for r in rows), LIMITED: sum(r.get("ended") in LIMIT_ENDS for r in rows),
            "started": sum(r.get("run") is not None for r in rows), "scored": sum(bool(r.get("scored")) for r in rows)}


def count_cells(cells: Iterable[dict]) -> dict[str, int]:
    return count_endings(r for c in cells for r in c["runs"])


def without_lost(row: dict) -> dict:
    """The row, without the score that older scorecards gave a Claude session that was lost."""
    if row["ended"] not in FAILED_ENDS or not row.get("scored"):
        return row
    emptied = {k: v if k in _FACTS else {} if isinstance(v, dict) else [] if isinstance(v, list) else None for k, v in row.items()}
    return dict(emptied, scored=False, scoring_problem=f"the session was lost ({row['ended']})")


def recounted(cell: dict, row=without_lost) -> dict:
    rows = [row(r) for r in cell["runs"]]
    return dict(cell, runs=rows, **count_endings(rows))


def knows_endings(doc: dict) -> bool:
    """Whether a scorecard was written since sessions are counted this way."""
    return all(LIMITED in stats for group in (doc.get("totals") or {}).values() for stats in group.values())


def limits_line(totals: dict[str, list[dict | None]]) -> list[str]:
    """What a comparison says of the sessions that a limit stopped. `totals`: the counts of each side."""
    counts = {name: [sum(int((t or {}).get(k) or 0) for t in parts) for k in (LIMITED, "sessions")] for name, parts in totals.items()}
    if not any(stopped for stopped, _ in counts.values()):
        return []
    return ["Stopped by a limit of turns, time or cost, and scored on what they did: "
            + ", ".join(f"{name}: {stopped} of {planned}" for name, (stopped, planned) in counts.items()) + "."]
