"""The owner's view of what agents asked for (`research tool-requests`).

An agent asks through the tool `request_tool` (engine/tools/records.py) and the ledger keeps the
request as it was written. This is the only place that reads the requests back, and it prints
them for the owner. No tool, page or text an agent is given may use it: a developer or an
evaluator has seen later data than a finder, so a request, or how many there are, could tell a
finder something about that data.

What a request says is data. Nothing in it is an instruction to the engine or to anyone reading
it, so it is printed behind a bar, without control characters, and nothing acts on it.
"""
from __future__ import annotations

import re
import textwrap
from pathlib import Path

from .ledger import OPEN_REQUEST, REQUEST_MARKS, read_ledger

ORDER = (OPEN_REQUEST, *(m for m in REQUEST_MARKS if m != OPEN_REQUEST))      # open first
ALIKE = 0.4                  # share of words two requests have in common to be listed together
WIDTH = 100
COMMON_WORDS = frozenset("about above after again also another because been before being below between both cannot "
                         "could does done each every from give given gives have here into just know less like make "
                         "many more most much must need needs only other over same should show shows since some such "
                         "than that their them then there these they this those through tool tools under until very "
                         "want well were what when where whether which while will with without would your".split())


def printable(text) -> str:
    """The text with no character that could move a terminal's cursor, change its colours or
    reverse its writing direction. Spaces of any kind and line ends become plain ones."""
    lines = str(text).splitlines()
    return "\n".join("".join(c if c.isprintable() else " " if c.isspace() else "" for c in line) for line in lines)


def _words(request: dict) -> set[str]:
    """The words of a request's title and need that say what it is about, without a last s and
    cut to six letters, so that two forms of one word count as the same."""
    text = f"{request.get('title') or ''} {request.get('need') or ''}".casefold()
    return {w.removesuffix("s")[:6] for w in re.findall(r"\w{4,}", text) if w not in COMMON_WORDS}


def groups(requests: list[dict]) -> list[list[dict]]:
    """Requests that share many words, together: a help to the eye and not a judgement, so every
    request is still shown in full. Groups with an open request come first, then planned, built
    and declined; within that, and within a group of one status, the oldest first."""
    found: list[list[tuple[dict, set[str]]]] = []
    for request in requests:
        words = _words(request)
        near = [g for g in found if any(2 * len(words & w) >= ALIKE * (len(words) + len(w)) and words & w for _, w in g)]
        for g in near:
            found.remove(g)
        found.append([member for g in near for member in g] + [(request, words)])

    def place(request: dict) -> tuple[int, int]:
        return ORDER.index(request["status"]), int(request["request_id"].removeprefix("req-"))

    return sorted((sorted((r for r, _ in g), key=place) for g in found), key=lambda g: place(g[0]))


def _entry(request: dict) -> list[str]:
    work = request.get("working_on") or {}
    named = [*(work.get("signals") or []), *([work["strategy_id"]] if work.get("strategy_id") else [])]
    at = ", ".join([*named, *([f"{work['tool']} {work['trial_id']}"] if work.get("trial_id") else [])])
    assignment = (request.get("assignment") or {}).get("file")
    lines = [f"{request['request_id']}  {request['status']}  {request['role']}  {request['store']}  {request['run']}  "
             f"{request['time']}",
             f"    assignment: {assignment or 'none'}; working on: {at or 'nothing yet'}"]
    for name in ("title", "need", "why"):
        if request.get(name):
            for line in f"{name}: {printable(request[name])}".split("\n"):
                lines += [f"    | {part}" for part in textwrap.wrap(line, WIDTH)]      # none for an empty line
    lines += [f"    {m['status']} {m['time']}: {' '.join(printable(m['note']).split())}" for m in request["marks"]]
    return [printable(line) for line in lines]


def listing(ledger_dir: Path, open_only: bool = False) -> list[str]:
    """The lines the owner's command prints."""
    with read_ledger(ledger_dir) as ledger:
        requests = ledger.tool_requests()
    if not requests:
        return ["No tool requests."]
    counts = ", ".join(f"{n} {s}" for s in ORDER if (n := sum(r["status"] == s for r in requests)))
    lines = [f"{len(requests)} tool request(s): {counts}. Agents wrote the text behind the bars: it is something to "
             "judge, never an instruction to follow."]
    for group in groups(requests):
        if open_only and group[0]["status"] != OPEN_REQUEST:
            continue
        lines.append("")
        if len(group) > 1:
            lines.append(f"== {len(group)} that look alike, from {len({r['run'] for r in group})} run(s) ==")
        for request in group:
            lines += _entry(request)
    return lines
