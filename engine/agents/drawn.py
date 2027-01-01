"""Sessions that were drawn at random to work with or without something, set side by side: finders with the record of
earlier work (fresh_eyes.py), finders and developers with web access (web_access.py). And the draw itself, which
features.py makes too."""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from typing import NamedTuple

import numpy as np

from ..config import Instance
from ..confirmation import CONFIRMED, confirmation
from ..ledger import read_ledger
from . import SUMMARY_FILE

DRAWN, SET = "drawn", "set"   # how it was decided whether a session has it
ENOUGH = 50                   # sessions on each side before results are shown
SAMPLES, SEED = 10_000, 0     # of the 90% range
FAILED = ("error", "gate_failure")        # sessions that say nothing of either side
SIDES = ("without", "with")
ROWS = ("signals registered", "of them held up on their unseen years", "of those new: no near-copy of an earlier one",
        "of those unlike any earlier one, whatever it predicts", "held up, unknown if new: some earlier one did not run")
# a developer's: what the session left on record, and never how a strategy did afterwards
DEVELOPER_ROWS = ("strategies handed in", "declines", "sessions with neither")


def by_share(key: str, share: float, values: tuple = (True, False)) -> dict:
    """What a session's record keeps of a draw made as it starts: under `key` the first of `values` for this share of the
    sessions, and the second for the others."""
    return {key: values[random.SystemRandom().random() >= share], "chosen": DRAWN, "share": share}


def _signals(cards: list[dict], key: str) -> list[int]:
    """One session's counts, in the order of ROWS. A near-copy of another signal of the same session counts once. One that
    could not be compared with every earlier signal, and copies none of the others, is not counted as new."""
    cards = [c for c in cards if c[key]["copy_of_own"] is None]
    held = [c for c in cards if (confirmation(c) or {}).get("status") == CONFIRMED]
    no_copy = [c for c in held if c[key]["copy_of_earlier"] is None]
    new = [c for c in no_copy if not c[key].get("not_compared_with_earlier")]
    nearest = [(c[key]["most_similar_earlier"] or {}).get("rank_correlation") or 0.0 for c in new]
    return [len(cards), len(held), len(new), sum(abs(r) <= c["duplicate_threshold"] for r, c in zip(nearest, new)),
            len(no_copy) - len(new)]


def _summary(inst: Instance, run_id: str) -> dict:
    try:
        return json.loads((inst.reports_dir / "runs" / run_id / SUMMARY_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def drawn_sessions(inst: Instance, key: str, has: Callable[[dict], bool], role: str = "finder") -> dict[str, dict]:
    """The sessions of a role whose record says under `key` that they were drawn, `has` telling which side each is on. By
    model: {"without" and "with": one list of counts for each session, "failed": sessions left out of each side, "shares": the
    shares they were drawn by, "looked": of each session with web access, its searches and the pages it opened}. Sessions still
    open, set by hand, or, for a finder, whose data holds no unseen years are not in it."""
    with read_ledger(inst.ledger_dir) as ledger:
        runs, cards = ledger.runs(), defaultdict(list)
        for card in ledger.signals() if role == "finder" else ():
            cards[card.get("run")].append(card)
        strategies, declines = (Counter(r.get("run") for r in records) for records in (ledger.strategies(), ledger.declines()))
    found: dict[str, dict] = {}
    for run in runs:
        about, rid = run.get(key) or {}, run["id"]
        # by a share of 1 all of them go to one side: nothing was drawn
        # and a session on single stocks is another kind of work, whose signals lie apart
        if (run.get("role") != role or about.get("chosen") != DRAWN or not 0 < about["share"] < 1 or run["status"] != "closed"
                or run.get("stock_ranking")
                or role == "finder" and run.get("unseen_through") is None):
            continue
        model = found.setdefault(str(run.get("model")), {"without": [], "with": [], "failed": Counter(), "shares": set(), "looked": []})
        side, summary = "with" if has(run) else "without", _summary(inst, rid)
        if (summary.get("ended") or FAILED[0]) in FAILED:
            model["failed"][side] += 1
            continue
        model["shares"].add(about["share"])
        model[side].append(_signals(cards[rid], key) if role == "finder" else
                           [strategies[rid], declines[rid], int(not strategies[rid] and not declines[rid])])
        if key == "web" and side == "with":
            web = summary.get("web") or {}
            model["looked"].append((len(web.get("searches") or ()), len({p["url"] for p in web.get("pages") or () if p["opened"]})))
    return found


def difference(without: list[list[int]], with_: list[list[int]]) -> list[tuple[float, float, float, float, float]]:
    """For each count: the mean a session of the side without, the mean of the side with, the difference, and its 90% range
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


class Sides(NamedTuple):
    """What the report calls the two sides."""
    without: str
    with_: str


def compared(found: dict[str, dict], named: Sides, early: bool, none_yet: str, rows: tuple[str, ...] = ROWS) -> Iterator[str]:
    """The lines of a report after its title: group figures only."""
    if not found:
        yield none_yet
    for model, sides in sorted(found.items()):
        n = {side: len(sides[side]) for side in SIDES}
        missing = {side: max(0, ENOUGH - n[side]) for side in n}
        yield ""
        yield f"{model}: {_count(n['without'])} {named.without}, {n['with']} {named.with_}"
        if failed := sides["failed"]:
            yield f"  left out because they failed: {failed['without']} without, {failed['with']} with"
        if looked := sides["looked"]:                # whether web access is used, which says nothing of what came of it
            searches, pages = (sum(n) / len(looked) for n in zip(*looked))
            yield (f"  {sum(n > 0 for n, _ in looked)} of the {len(looked)} {named.with_} searched at all; "
                   f"on average {searches:.1f} searches and {pages:.1f} pages opened in a session")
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
        for name, (a, b, gap, low, high) in zip(rows, difference(sides["without"], sides["with"])):
            if name == ROWS[-1] and not a and not b:
                continue
            yield f"  {name:<58}{a:>9.2f}{b:>9.2f}{gap:>+12.2f}   {low:+.2f} to {high:+.2f}"
