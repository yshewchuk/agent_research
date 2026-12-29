"""Finder sessions that do not see earlier work: which ones, what they are told, and how they do beside the others.

Every finder sees the record of the store it works on. That avoids repeats, and it may also narrow what a session looks
for. So a share of the sessions (`fresh_eyes_share` in config/agents.yaml) works without it, drawn as each one starts.
They see their own work alone (engine/own_work.py), and what they register goes through the same checks into the same
record. `report` sets the two side by side (drawn.py).
"""
from __future__ import annotations

import random
from collections.abc import Iterator

from ..config import Instance
from ..ledger import Ledger
from ..own_work import sees_record
from . import AgentError
from .drawn import DRAWN, SET, Sides, compared, drawn_sessions
from .launcher import NEEDS_RECORD, resolve_assignment, without_marks
from .settings import load_agents_config

ASSIGNMENT, NOTHING_EARLIER = "the assignment needs the record", "no earlier session"


def choose(inst: Instance, role: str, store: str, assignment, wanted: bool | None = None) -> dict | None:
    """What the run record, the summary and the cards of the session about to start say of it: {"sees_record", "chosen",
    and "share" when it was drawn}. None, and they say nothing, when no share is set and nothing was asked. `wanted`:
    set for this one session, True for one that does not see earlier work. Raises AgentError before anything starts."""
    if role != "finder":
        if wanted is not None:
            raise AgentError("--fresh-eyes and --no-fresh-eyes are for finders")
        return None
    share = load_agents_config(inst).fresh_eyes_share
    if wanted is None and not share:
        return None
    needs_record = NEEDS_RECORD in without_marks(resolve_assignment(inst, assignment)[1])[1]
    nothing = not any(r.get("store") == store for r in Ledger(inst.ledger_dir).runs())
    if wanted and needs_record:
        raise AgentError("this assignment builds on what earlier sessions registered ({needs_record}), so its session must see "
                         "the record: leave out --fresh-eyes, or give another assignment")
    if wanted and nothing:
        raise AgentError(f"no session has worked on the {store} store yet, so there is no earlier work to leave out")
    if wanted is not None:
        return {"sees_record": not wanted, "chosen": SET}
    if needs_record or nothing:
        return {"sees_record": True, "chosen": ASSIGNMENT if needs_record else NOTHING_EARLIER}
    return {"sees_record": random.SystemRandom().random() >= share, "chosen": DRAWN, "share": share}


def report(inst: Instance, early: bool = False) -> Iterator[str]:
    """The command's output, line by line: group figures only."""
    yield "Finder sessions drawn at random to work with or without the record of earlier work"
    yield from compared(drawn_sessions(inst, "fresh_eyes", sees_record), Sides("without earlier work", "with it"), early,
                        "None yet. Set fresh_eyes_share in config/agents.yaml to draw them (docs/fresh-eyes.md).")
