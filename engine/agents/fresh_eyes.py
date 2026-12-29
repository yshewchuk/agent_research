"""Finder sessions that do not see earlier work: which ones, what they are told, and how they do beside the others.

Every finder sees the record of the store it works on. That avoids repeats, and it may also narrow what a session looks
for. So a share of the sessions (`fresh_eyes_share` in config/agents.yaml) works without it, drawn as each one starts.
They see their own work alone (engine/own_work.py), and what they register goes through the same checks into the same
record. `report` sets the two side by side.
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from collections.abc import Iterator

import numpy as np

from ..config import Instance
from ..confirmation import CONFIRMED, confirmation
from ..ledger import Ledger, read_ledger
from ..own_work import sees_record
from . import AgentError
from .launcher import SUMMARY_FILE, resolve_assignment, without_mark
from .settings import load_agents_config

DRAWN, SET, ASSIGNMENT, NOTHING_EARLIER = "drawn", "set", "the assignment needs the record", "no earlier session"
ENOUGH = 50                   # sessions on each side before results are shown
SAMPLES, SEED = 10_000, 0     # of the 90% range
FAILED = ("error", "gate_failure")        # sessions that say nothing of either side
SIDES = (("without", False), ("with", True))
ROWS = ("signals registered", "of them held up on their unseen years", "of those new: no near-copy of an earlier one",
        "of those unlike any earlier one, whatever it predicts", "held up, unknown if new: some earlier one did not run")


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
    needs_record = without_mark(resolve_assignment(inst, assignment)[1])[1]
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


# ---------- the two sides ----------

def _signals(cards: list[dict]) -> list[int]:
    """One session's counts, in the order of ROWS. A near-copy of another signal of the same session counts once. One that
    could not be compared with every earlier signal, and copies none of the others, is not counted as new."""
    cards = [c for c in cards if c["fresh_eyes"]["copy_of_own"] is None]
    held = [c for c in cards if (confirmation(c) or {}).get("status") == CONFIRMED]
    no_copy = [c for c in held if c["fresh_eyes"]["copy_of_earlier"] is None]
    new = [c for c in no_copy if not c["fresh_eyes"].get("not_compared_with_earlier")]
    nearest = [(c["fresh_eyes"]["most_similar_earlier"] or {}).get("rank_correlation") or 0.0 for c in new]
    return [len(cards), len(held), len(new), sum(abs(r) <= c["duplicate_threshold"] for r, c in zip(nearest, new)),
            len(no_copy) - len(new)]


def _ended(inst: Instance, run_id: str) -> str | None:
    try:
        return json.loads((inst.reports_dir / "runs" / run_id / SUMMARY_FILE).read_text(encoding="utf-8")).get("ended")
    except (OSError, ValueError):
        return None


def drawn_sessions(inst: Instance) -> dict[str, dict]:
    """By model: {"without" and "with": one list of counts for each session, "failed": sessions left out of each side,
    "shares": the shares they were drawn by}. Sessions still open, set by hand, or whose data holds no unseen years
    are not in it."""
    with read_ledger(inst.ledger_dir) as ledger:
        runs, cards = ledger.runs(), defaultdict(list)
        for card in ledger.signals():
            cards[card.get("run")].append(card)
    found: dict[str, dict] = {}
    for run in runs:
        about = run.get("fresh_eyes") or {}
        # by a share of 1 all of them go to one side: nothing was drawn
        if (about.get("chosen") != DRAWN or not 0 < about["share"] < 1 or run["status"] != "closed"
                or run.get("unseen_through") is None):
            continue
        model = found.setdefault(str(run.get("model")), {"without": [], "with": [], "failed": Counter(), "shares": set()})
        side = "with" if sees_record(run) else "without"
        if (_ended(inst, run["id"]) or FAILED[0]) in FAILED:
            model["failed"][side] += 1
            continue
        model["shares"].add(about["share"])
        model[side].append(_signals(cards[run["id"]]))
    return found


def difference(without: list[list[int]], with_: list[list[int]]) -> list[tuple[float, float, float, float, float]]:
    """For each of ROWS: the mean a session without earlier work, the mean with it, the difference, and its 90% range
    from drawing the sessions of each side again."""
    rng = np.random.default_rng(SEED)
    means, again = [], []
    for side in (without, with_):
        counts = np.asarray(side, dtype=float)
        means.append(counts.mean(axis=0))
        again.append(np.stack([counts[rng.integers(len(counts), size=len(counts))].mean(axis=0) for _ in range(SAMPLES)]))
    low, high = np.percentile(again[0] - again[1], [5, 95], axis=0)
    return [tuple(map(float, row)) for row in zip(means[0], means[1], means[0] - means[1], low, high)]


def _count(n: int) -> str:
    return f"{n} session{'' if n == 1 else 's'}"


def report(inst: Instance, early: bool = False) -> Iterator[str]:
    """The command's output, line by line: group figures only."""
    found = drawn_sessions(inst)
    yield "Finder sessions drawn at random to work with or without the record of earlier work"
    if not found:
        yield "None yet. Set fresh_eyes_share in config/agents.yaml to draw them (docs/fresh-eyes.md)."
    for model, sides in sorted(found.items()):
        n = {side: len(sides[side]) for side, _ in SIDES}
        missing = {side: max(0, ENOUGH - n[side]) for side in n}
        yield ""
        yield f"{model}: {_count(n['without'])} without earlier work, {n['with']} with it"
        if failed := sides["failed"]:
            yield f"  left out because they failed: {failed['without']} without, {failed['with']} with"
        if len(sides["shares"]) > 1:
            yield f"  the share changed on the way ({', '.join(f'{s:g}' for s in sorted(sides['shares']))}), so time may explain a difference"
        if any(missing.values()):
            yield f"  still missing for {ENOUGH} on each side: {missing['without']} without, {missing['with']} with"
            if not early:
                yield "  no result is shown before that, so that nobody stops on a lucky start (--early shows it)"
                continue
            if not all(n.values()):
                yield "  one side has no session, so there is nothing to compare"
                continue
            yield "  LOOKED AT EARLY: a lucky start looks just like this. Do not stop or change anything on it."
        yield f"  {'for each session':<58}{'without':>9}{'with':>9}{'difference':>12}   90% range"
        for name, (a, b, gap, low, high) in zip(ROWS, difference(sides["without"], sides["with"])):
            if name == ROWS[-1] and not a and not b:
                continue
            yield f"  {name:<58}{a:>9.2f}{b:>9.2f}{gap:>+12.2f}   {low:+.2f} to {high:+.2f}"
