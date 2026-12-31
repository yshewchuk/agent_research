"""What a finder's session may be shown of the signals registered before it: of those on the same kind of outcome and about as strong
as its own on the days it sees, how many held up on the days held back (`held_up_shown` in config/research.yaml,
engine/tools/how_strong.py).

No finder may learn how one signal did there, its own least of all:

- FROZEN. The counts are made once, as the session starts, and stay in its record (`table`). What it registers is not among them.
- BY TENS. The signals of a kind and strength are taken in the order they were registered, TOGETHER at a time, and the last ones wait
  until their ten is full (`_whole`). So what two sessions were told differs by whole tens or not at all: at most a finder that reads
  another's notes learns roughly how ten signals did together, never how one did.
- BANDS. The strengths are cut into bands that do not overlap, each with at least LEAST signals of a kind. A kind with fewer has none,
  and that is all a session is told of it.
- ROUNDED (`line`). The share to the nearest twentieth, with no word on whether it was none or all.
- BY KIND AND STRENGTH ONLY. Never by fund, theme or signal, and of no other kind than the one asked about: returns hold up less
  often than volatility and volume, and a finder is not to be drawn to what is easy.

Tens stay as they are only while the cards do. A re-check of cards on record, or other days held back, makes the counts anew.

Signals count that a developer's session could read. Near-copies are those that the cards name as duplicates, as in the strength at
registration (engine/registered.py). They count once, by the first of them that has a result, so that a later copy moves nothing. The
owner's list also joins signals that share most of their luck: for that it runs every signal again on all days, which takes
far too long for the start of a session. Held up means what that list means by it: the 90% range on the days held back lies
wholly on the claimed side.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from ..config import Instance
from ..ledger import Ledger
from .evidence import _statistic, _t, entry, near_copies
from .for_sessions import known_by
from .model import HELD_UP

TOGETHER = 10                    # signals that begin to count at once
LEAST = 30                       # signals in a band
EDGES = (2, 3, 4, 5, 6)          # where the t may be cut
LOWEST = 0.05                    # the share is told in steps of this, and none as the lowest


def seen_t(outcome: Mapping, measurements: Mapping) -> float | None:
    """How strong a finder saw a signal: the t of the result that its claim is judged by, as its test gave it. None without a range."""
    t = _t(*_statistic({"outcome": outcome}, measurements))
    return None if t is None else abs(t)


def _whole(held: Sequence[bool]) -> Sequence[bool]:
    """Those that are counted, of signals in the order they were registered: whole tens."""
    return held[:len(held) // TOGETHER * TOGETHER]


def _bands(found: Sequence[tuple[float, bool]]) -> list[dict]:
    """The strengths in bands from the lowest up, each as narrow as LEAST signals allow. What is left over joins the last. `found`: (t,
    whether it held up) of each signal, in the order they were registered."""
    bands, start, inside = [], 0, []
    for low, end in zip((0, *EDGES), (*EDGES, None)):
        inside += _whole([held for t, held in found if t >= low and (end is None or t < end)])
        if len(inside) >= LEAST:
            bands.append({"from": start, "below": end, "signals": len(inside), "held_up": sum(inside)})
            start, inside = end, []
    if bands:
        bands[-1].update(below=None, signals=bands[-1]["signals"] + len(inside), held_up=bands[-1]["held_up"] + sum(inside))
    return bands


def _place(card: Mapping) -> tuple[int, str]:
    """Signals are numbered in the order they were registered."""
    return len(card["signal_id"]), card["signal_id"]


def _first_known(group: Sequence[dict]) -> tuple[tuple, str, float, bool] | None:
    """(its place in the order of registration, its kind, its t, whether it held up) of the first near-copy with a result."""
    for card in sorted(group, key=_place):
        e, t = entry([card]), seen_t(card["outcome"], card.get("measurements") or {})
        if e is not None and e.pair.later_t is not None and t is not None:
            return _place(card), e.pair.kind, t, e.pair.later_t >= HELD_UP
    return None


def table(inst: Instance, store: str, through) -> dict[str, list[dict]]:
    """{kind of outcome: its bands}, from the store's signals as they stand. `through`: the last of the days held back."""
    cards = known_by(Ledger(inst.ledger_dir).signals(), store, through)
    found: dict[str, list[tuple[float, bool]]] = {}
    for _, kind, t, held in sorted(known for group in near_copies(cards, {}) if (known := _first_known(group)) is not None):
        found.setdefault(kind, []).append((t, held))
    return {kind: bands for kind, of_kind in sorted(found.items()) if (bands := _bands(of_kind))}


def line(bands: Mapping[str, Sequence[Mapping]], kind: str, t: float) -> dict | None:
    """{"from", "below", "about", "share"} of the band that a t of this kind lies in, rounded, or None where too few are known."""
    band = next((b for b in bands.get(kind) or [] if t >= b["from"] and (b["below"] is None or t < b["below"])), None)
    if band is None:
        return None
    share = round(round(band["held_up"] / band["signals"] / LOWEST) * LOWEST, 2)
    return {"from": band["from"], "below": band["below"], "about": band["signals"], "share": min(max(share, LOWEST), 1 - LOWEST)}
