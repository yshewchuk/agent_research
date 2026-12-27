"""Calls that failed or were refused, on the scorecard of every benchmark.

A side figure. It is in no score: it may break a tie between two versions the main score cannot tell
apart, and it never decides alone. The figures are shares and not counts, so that trying less does
not look better.

`CallWatch` reads each finder or developer session as it ends, before anything of it is cleared, with
the survey's own reading of a transcript (session_survey.py). From that come

- the share of sessions with such a call and the share of a session's calls that failed, in all and
  by tool, for each set-up, and the difference between two (`compare_calls`);
- for each tool the calls that worked beside the calls made, and the sessions in which one worked
  beside those that called it, so that a tool that was only tried does not pass for one that was used;
- a warning when a tool, or one way of using it, fails every time or nearly so. It stands at the top
  of the scorecard and of `agent compare`, and is looked for while the benchmark runs.

Texts are masked as in the survey. A reserved scorecard keeps totals only: a warning there names the
tool and not the way it was used, and the markets stand in a mixed order.

A fault in here never stops a benchmark. The scorecard is then written without these figures.
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from ..config import Instance

KEY = "failed_calls"                         # of a scorecard and of a comparison
CHECKED_AT = (8, 16, 32)                     # sessions of a set-up after which a running benchmark is looked at
ONE_USE = "one way of using it"              # what a reserved scorecard says instead of the use
NO_FAILURE = "no such failure, or used too little to judge"
WHOLE_TOOL = "every way of using it failed there, see the tool's own entry"
STOPPING = "The benchmark goes on; Ctrl-C stops it and keeps what has finished"


# ---------- while the benchmark runs ----------

class CallWatch:
    """The sessions of a benchmark, read as they end."""

    def __init__(self, reserved: bool = False, say=print) -> None:
        self.reserved, self.say, self.lock = reserved, say, threading.Lock()
        self.read: dict[str, dict[str, list]] = {}               # set-up -> market -> the facts of its sessions

    def ended(self, setup: str, market: str, role: str, entry: dict) -> None:
        """Read a session that has ended (an entry of the trial's manifest); called from the trial's threads."""
        from .session_survey import Job, read_session
        try:
            folder = Path(entry.get("records") or Instance(entry["instance"]).reports_dir / "runs" / str(entry["run"]))
            facts = read_session(Job("benchmarks", setup, f"trials/{setup}/{market}/runs/{entry['label']}", folder, role))
            with self.lock:
                mine = self.read.setdefault(setup, {})
                mine.setdefault(market, []).append(facts)
                count = sum(not f.left_out for facts in mine.values() for f in facts)
                if count in CHECKED_AT and not facts.left_out:
                    self.say(f"{setup}: {self._looked(setup, count)}")
        except Exception as e:  # noqa: BLE001 - a side figure must not take a benchmark down
            self.say(f"the tool calls of a session of {setup} could not be looked at: {type(e).__name__}")

    def _looked(self, setup: str, count: int) -> str:
        rows = always_failing(self.read[setup], self.reserved)
        if not rows:
            return f"no tool fails every time in its first {count} sessions"
        return f"WARNING after {count} sessions: " + "; ".join(
            f"{x['tool']}, {x['use']}: {x['failed']} of {x['calls']} calls failed, in {x['sessions']} sessions" for x in rows) + f". {STOPPING}."

    def figures(self, card: dict) -> dict | None:
        """What the scorecard holds: the figures of each set-up, and the comparison of two."""
        try:
            with self.lock:
                markets, digest = list(card["markets"]), card["bench"].get("seeds_sha256")
                if self.reserved:                                # in no order that tells which market is which
                    markets = [markets[i] for i in np.random.default_rng(int((digest or "0")[:16], 16)).permutation(len(markets))]
                setups = {s["name"]: _figures(self.read.get(s["name"], {}), markets, self.reserved) for s in card["setups"]}
            doc = {"setups": setups, "comparison": compare_calls(*setups.values()) if len(setups) == 2 else None}
            if self.reserved and not digest:                     # such scorecards are never compared, so nobody needs them
                for x in setups.values():
                    del x["shares"]
            return doc
        except Exception as e:  # noqa: BLE001 - as above
            self.say(f"the scorecard is written without the figures on failed calls: {type(e).__name__}")
            return None


# ---------- the figures ----------

def always_failing(read: dict[str, list], reserved: bool) -> list[dict]:
    """The survey's list of what fails every time or nearly so, for one set-up."""
    from .session_survey import ANY_USE, failing_uses
    facts = [f for market in sorted(read) for f in sorted(read[market], key=lambda f: f.id)]
    rows = []
    for x in failing_uses({"real": [], "benchmarks": facts}):
        at = x["benchmarks"]
        if reserved:
            at = {**at, "told": None, "example": None}
            x = {**x, "use": x["use"] if x["use"] == ANY_USE else ONE_USE, "also": []}
        rows.append({"tool": x["tool"], "use": x["use"], "also": x["also"], **at})
    return rows


def _figures(read: dict[str, list], markets: list[str], reserved: bool) -> dict:
    """One set-up. `shares` holds for each market a value for each session, as a comparison needs them;
    a session that never called a tool has None there."""
    order = [sorted((f for f in read.get(m, []) if not f.left_out), key=lambda f: f.id) for m in markets]
    sessions = [f for facts in order for f in facts]

    def share(facts, tool: str | None) -> float | None:
        calls = [bool(c.reasons) for c in facts.calls if tool is None or c.tool == tool]
        return round(sum(calls) / len(calls), 6) if calls else None

    def worked(tool: str | None) -> list[int]:
        calls = [not c.reasons for f in sessions for c in f.calls if tool is None or c.tool == tool]
        return [sum(calls), len(calls)]

    def worked_in(tool: str) -> list[int]:
        called = [any(not c.reasons for c in f.calls if c.tool == tool) for f in sessions if any(c.tool == tool for c in f.calls)]
        return [sum(called), len(called)]

    tools = sorted({c.tool for f in sessions for c in f.calls})
    shares = {"sessions": [[float(any(c.reasons for c in f.calls)) for f in facts] for facts in order],
              "calls": [[share(f, None) for f in facts] for facts in order],
              "tools": {t: [[share(f, t) for f in facts] for facts in order] for t in tools}}
    return {"sessions": len(sessions), "left_out": sum(len(facts) for facts in read.values()) - len(sessions),
            "touched": int(sum(map(sum, shares["sessions"]))),
            "worked_of_made": {"calls": worked(None), "tools": {t: worked(t) for t in tools}},
            "worked_in_of_called_in": {t: worked_in(t) for t in tools},
            "mean_share": {"sessions": _mean(shares["sessions"]), "calls": _mean(shares["calls"]), "tools": {t: _mean(shares["tools"][t]) for t in tools}},
            "always_failing": always_failing(read, reserved), "shares": shares}


def _mean(shares: list[list]) -> float | None:
    """The mean over the markets of the mean over their sessions, as in the main score."""
    means = [sum(have) / len(have) for market in shares if (have := [v for v in market if v is not None])]
    return sum(means) / len(means) if means else None


def compare_calls(a: dict | None, b: dict | None, **how) -> dict | None:
    """The difference between two set-ups in each share, second minus first, dealt within the markets as
    the scores are. None when one of them has no such figures."""
    from .graded_scorecard import compare_graded
    if not (a and b and a.get("shares") and b.get("shares")):
        return None

    def apart(x: list[list], y: list[list]) -> dict:
        return compare_graded(list(zip(x, y)), directional=False, **how)

    x, y = a["shares"], b["shares"]
    return {"sessions": apart(x["sessions"], y["sessions"]), "calls": apart(x["calls"], y["calls"]),
            "tools": {t: apart(x["tools"][t], y["tools"][t]) for t in sorted(x["tools"].keys() & y["tools"].keys())}}


def compare_docs(doc_a: dict, setup_a: str, doc_b: dict, setup_b: str, **how) -> dict:
    """The part of `agent compare`. A side whose scorecard is from before these figures is None."""
    a, b = (((doc.get(KEY) or {}).get("setups") or {}).get(name) for doc, name in ((doc_a, setup_a), (doc_b, setup_b)))
    without = [{k: v for k, v in x.items() if k != "shares"} if x else None for x in (a, b)]
    return {"first": without[0], "second": without[1], "comparison": compare_calls(a, b, **how)}


# ---------- as text ----------

def warning_lines(sides: dict[str, dict | None]) -> list[str]:
    """What fails every time on any side, or nothing."""
    from .session_survey import ANY_USE, _use_text
    rows: list[dict] = []
    for name, side in sides.items():
        for x in (side or {}).get("always_failing", []):
            uses = {x["use"], *x["also"]}
            same = next((r for r in rows if r["tool"] == x["tool"] and name not in r["at"] and uses & {r["use"], *r["also"]}), None)
            if same is None:
                rows.append(same := {"tool": x["tool"], "use": x["use"], "also": x["also"], "at": {}})
            same["at"][name] = x
    if not rows:
        return []
    lines = ["WARNING: a tool, or one way of using it, failed every time or nearly so. Do not rely on this result before",
             "someone has looked at why. No score was changed."]
    count = {name: side["sessions"] if side else 0 for name, side in sides.items()}
    for r in rows:
        whole = {name for name, side in sides.items() if side and any((x["tool"], x["use"]) == (r["tool"], ANY_USE) for x in side["always_failing"])}
        missing = {name: "not recorded" if side is None else WHOLE_TOOL if name in whole else NO_FAILURE for name, side in sides.items()}
        row_count = {
            name: r["at"][name]["listed_sessions"]
            if (r["at"].get(name) and r["at"][name].get("listed_sessions") is not None)
            else count[name]
            for name in sides
        }
        lines += _use_text(r, row_count, list(sides), {**dict.fromkeys(sides), **r["at"]}, missing)[1:]
        for name in sides:
            at = r["at"].get(name)
            if at and at.get("blocks_listed") is not None:
                listed_s = at.get("listed_sessions")
                sess_part = f" ({listed_s} of {count[name]} sessions)" if listed_s is not None else ""
                lines.append(
                    f"      {name}: figures cover only the {at['blocks_listed']} of {at['blocks_total']} "
                    f"pooled runs{sess_part} that listed this use"
                )
    if any(x["use"] == ONE_USE for x in rows):
        lines.append("  An ordinary benchmark, not a reserved one, shows which way of using it, and whether two set-ups fail in the same one.")
    return lines


def _cell(side: dict | None, part: str, tool: str | None = None) -> str:
    if side is None:
        return "not recorded"
    if not side["sessions"]:
        return "no session"
    mean = side["mean_share"][part]
    if part == "sessions":
        return f"{mean:.1%} ({side['touched']} of {side['sessions']})"
    if part == "calls":
        return "{:.1%} ({} of {} worked)".format(mean, *side["worked_of_made"]["calls"])
    if tool not in mean:
        return "not called"
    return "{:.1%} ({} of {} worked, in {} of {} sessions)".format(mean[tool], *side["worked_of_made"]["tools"][tool], *side["worked_in_of_called_in"][tool])


def _difference(c: dict | None) -> str:
    """As the other rows show it, in percentage points."""
    if not c or c["difference"] is None:
        return "nothing to compare"
    parts = [f"{100 * c['difference']:+.1f} points"]
    if c.get("se") is not None:
        parts.append(f"±{100 * c['se']:.1f} SE")
    if c.get("range_90") is not None:
        parts.append("90% [{:+.1f}, {:+.1f}]".format(*(100 * x for x in c["range_90"])))
    return ", ".join([*parts, c["verdict"]])


def part_lines(sides: dict[str, dict | None], comparison: dict | None) -> list[str]:
    from .bench import _table
    lines = ["Failed calls (a side figure, in no score)",
             "  It may break a tie between versions the main score cannot tell apart, and never decides alone. The share of a session's calls",
             "  that failed or were refused, as a mean over sessions with every market weighing the same. In brackets the calls that worked of",
             "  all calls made, and for a tool the sessions in which one worked of those that called it."]
    two = len(sides) == 2
    if not any(sides.values()):
        return [*lines, "  not recorded"]
    rows = [["", *sides, *(["difference (second - first)"] if two else [])]]

    def add(label: str, part: str, tool: str | None = None) -> None:
        found = (comparison or {}).get(part)
        rows.append([label, *(_cell(side, part, tool) for side in sides.values()),
                     *([_difference(found.get(tool) if found and tool else found)] if two else [])])

    add("sessions with such a call", "sessions")
    add("calls, all tools", "calls")
    worst: dict[str, float] = {}
    for side in filter(None, sides.values()):
        for tool, mean in side["mean_share"]["tools"].items():
            worst[tool] = max(worst.get(tool, 0.0), mean)
    for tool in sorted(worst, key=lambda t: (-worst[t], t)):
        add(f"  {tool}", "tools", tool)
    lines += _table(rows)
    for name, side in sides.items():
        if side and side["left_out"]:
            lines.append(f"  {name}: {side['left_out']} session(s) are in none of these figures: they made no call, or cannot be read")
    return lines


def with_failed_calls(text: str, sides: dict[str, dict | None], comparison: dict | None) -> str:
    """A scorecard's or a comparison's text with the warning under its first line and the part at its end."""
    first, _, rest = text.partition("\n")
    try:
        warning, part = warning_lines(sides), part_lines(sides, comparison)
    except Exception as e:  # noqa: BLE001 - the scores must be shown whatever happens here
        warning, part = [], [f"Failed calls: these figures cannot be shown ({type(e).__name__})"]
    top = "\n".join([first, "", *warning, *([] if rest.startswith("\n") else [""])]) + "\n" if warning else first + "\n"
    return top + rest.rstrip("\n") + "\n\n" + "\n".join(part) + "\n"
