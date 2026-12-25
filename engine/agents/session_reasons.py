"""Why sessions stop: the optional second part of `research agent survey-sessions` (`--reasons`).

One model session without any tool, under the launcher that starts the session reviewer, sorts what
agents wrote on stopping into a few groups. The engine does the rest:

- One text for each session: what it wrote on declining or on finding nothing, or else, from its final
  report, the sentences with a word on stopping. It is cut to a length and blanked as every text of the
  survey is (session_survey.py), so it holds no id, ticker or number and no sentence with a word for a
  result.
- Each text gets a number, in a mixed order. The model is told the role and how the session ended, and
  not which session, instance, benchmark or day it is.
- The answer names groups and lists numbers. The engine checks that every number stands in exactly one
  group. A few that do not are counted apart as not sorted; with more, the answer is refused.
- The counts are the engine's: by role, by kind of session, by source and by day.

The model is asked for no change and its answer has no place for one.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from ..config import Instance
from ..instance import TEMPLATES
from . import AgentError
from .bench import _private, _table
from .launcher import agent_environment, run_without_tools
from .session_digest import _short
from .session_review import ROLE as MODEL_ROLE
from .session_review import BadAnswer, _field
from .settings import effort_for, load_agents_config, model_for

ROLE_TEXT = "session_sorter"
MAX_GROUPS = 8
MAX_STRAY = 0.03                             # the share of numbers that may stand in no group or in two
MAX_MESSAGE, SHORTEST = 400_000, 120         # characters: of all texts, and a text is never cut below this
FILES = ("message.md", "answer.txt", "session.json", "transcript.jsonl")


def numbered(read: list) -> dict[int, object]:
    """The sessions that wrote something on stopping, each under its number."""
    texts = [f for f in read if not f.left_out and f.stopping]
    random.Random(0).shuffle(texts)
    return dict(enumerate(texts, 1))


def make_message(texts: dict[int, object]) -> str:
    room = max(SHORTEST, MAX_MESSAGE // max(1, len(texts)))
    lines = [f"{n}. ({f.role}, {f.end}) {_short(f.stopping, room)}" for n, f in texts.items()]
    return (f"{len(texts)} texts follow, one from each session, numbered 1 to {len(texts)}. Names are blanked as [name], ids as [id] and "
            "numbers as [n].\n\n" + "\n".join(lines) + "\n\nNow answer with the one JSON object your instructions describe.\n")


def read_groups(text: str, count: int) -> tuple[list[dict], list[int]]:
    """The groups of an answer and the numbers it did not sort, or BadAnswer."""
    body = text.strip()
    if body.startswith("```") and body.endswith("```") and "\n" in body:
        body = body[body.index("\n") + 1:-3]
    try:
        doc = json.loads(body)
    except ValueError as e:
        raise BadAnswer(f"it is not one JSON object ({e})") from None
    groups = _field(doc, "groups", "the answer", list)
    if len(groups) > MAX_GROUPS:
        raise BadAnswer(f"it makes more than {MAX_GROUPS} groups")
    out, seen = [], Counter()
    for i, g in enumerate(groups, 1):
        numbers = _field(g, "numbers", f"group {i}", list)
        if not all(type(n) is int and 1 <= n <= count for n in numbers):
            raise BadAnswer(f"group {i} holds something that is not the number of a text")
        seen.update(numbers)
        out.append({"name": _short(_field(g, "name", f"group {i}"), 80), "what": _short(_field(g, "what", f"group {i}"), 300), "numbers": numbers})
    stray = [n for n in range(1, count + 1) if seen[n] != 1]
    if len(stray) > MAX_STRAY * count:
        raise BadAnswer(f"{len(stray)} of {count} texts stand in no group or in more than one")
    for g in out:
        g["numbers"] = [n for n in g["numbers"] if n not in stray]
    return out, stray


def count_groups(groups: list[dict], stray: list[int], texts: dict[int, object], read: list) -> dict:
    """The engine's counts: sessions of each group by role, and within it by kind, source and day."""
    rows = []
    for g in [*groups, *([{"name": "not sorted", "what": "in no group, or in more than one", "numbers": stray}] if stray else [])]:
        mine = [texts[n] for n in g["numbers"]]
        rows.append({"name": g["name"], "what": g["what"], "roles": {
            role: {"kinds": dict(Counter(f.kind for f in mine if f.role == role)), "sources": dict(Counter(f.source for f in mine if f.role == role)),
                   "days": dict(sorted(Counter(f.day or "unknown" for f in mine if f.role == role and f.kind == "real").items()))}
            for role in sorted({f.role for f in mine})}})
    given = {f.id for f in texts.values()}
    return {"texts": {role: dict(Counter(f.kind for f in texts.values() if f.role == role)) for role in sorted({f.role for f in texts.values()})},
            "without_a_text": sum(not f.left_out and f.role in ("finder", "developer") and f.id not in given for f in read), "groups": rows}


def format_reasons(doc: dict) -> list[str]:
    """The part of the page: for each role the groups, then by source and by day."""
    s = doc["session"]
    lines = ["", "", "WHY SESSIONS STOP, in their own words", "",
             f"  {s['model']} at {s['effort']} effort sorted the texts and named the groups. The counts are the engine's.",
             f"  {doc['without_a_text']} session(s) left no text on stopping, or none once names, numbers and results were taken out."]
    for role, kinds in doc["texts"].items():
        rows = [g for g in doc["groups"] if role in g["roles"]]
        rows.sort(key=lambda g: (g["name"] == "not sorted", -max(n / kinds[k] for k, n in g["roles"][role]["kinds"].items())))
        shown = [k for k in ("real", "benchmarks") if kinds.get(k)]
        lines += ["", f"  {role.upper()}S: " + ", ".join(f"{kinds[k]} {'real' if k == 'real' else 'benchmark'} session(s)" for k in shown)]
        lines += _table([[*shown, "group", "what they say"]] + [
            [*(f"{(n := g['roles'][role]['kinds'].get(k, 0))} ({n / kinds[k]:.0%})" for k in shown), g["name"], g["what"]] for g in rows], "    ")
        for title, part in (("source", "sources"), ("day (UTC), real sessions", "days")):
            names = sorted({x for g in rows for x in g["roles"][role][part]})
            if len(names) > 1:
                lines += [""] + _table([[title, *(g["name"] for g in rows)]] + [
                    [x, *(str(g["roles"][role][part].get(x, 0)) for g in rows)] for x in names], "    ")
    return lines


def ready(inst: Instance, model: str | None, effort: str | None) -> tuple[str, str]:
    """The model and effort of the sorting session, or a refusal before any transcript is read."""
    chosen = model_for(inst, MODEL_ROLE, model), effort_for(inst, MODEL_ROLE, effort)
    agent_environment(inst, load_agents_config(inst))
    return chosen


def sort_reasons(inst: Instance, read: list, folder: Path, model: str, effort: str, say=lambda text: None) -> dict | None:
    """Ask the model and count its groups. None when no session left a text. What was sent and
    answered is kept beside the page."""
    texts = numbered(read)
    for name in FILES:
        (folder / name).unlink(missing_ok=True)
    if not texts:
        say("no session left a text on stopping, so no model was asked")
        return None
    message = make_message(texts)
    _private(folder / "message.md", message.encode())
    say(f"asking {model} at {effort} effort to sort {len(texts)} texts, {len(message):,} characters")
    role_text = (TEMPLATES / "roles" / f"{ROLE_TEXT}.md").read_text(encoding="utf-8")
    session = run_without_tools(inst, role_text, message, model, effort, folder / "transcript.jsonl")
    _private(folder / "answer.txt", session["final_text"].encode())
    _private(folder / "session.json", (json.dumps(session, indent=2, ensure_ascii=False) + "\n").encode())
    if session["ended"] != "finished":
        raise AgentError(f"the sorting session ended with {session['ended']}: {session['detail']}. The rest of the survey is in {folder}")
    try:
        groups, stray = read_groups(session["final_text"], len(texts))
    except BadAnswer as e:
        raise AgentError(f"the answer cannot be used: {e}. It is kept as {folder / 'answer.txt'}, beside the rest of the survey") from None
    return {"session": {k: session.get(k) for k in ("model", "effort", "cost_usd", "wall_seconds")}, **count_groups(groups, stray, texts, read)}
