"""What a finder's session may be shown of the signals registered before it: of those on the same kind of outcome and about as strong
as its own on the days it sees, how many held up on the days held back (`held_up_shown` in config/research.yaml,
engine/tools/how_strong.py).

No finder may learn how one signal did there, its own least of all:

- FROZEN. The counts are made once, as the session starts, and stay in its record (`table`). What it registers is not among them.
- BANDS. The strengths are cut once into bands that do not overlap, each with at least LEAST signals of a kind. So no two counts can be
  taken from each other. A kind with fewer signals has none, and that is all a session is told of it.
- ROUNDED (`line`). The number to the ten below and the share to the nearest twentieth, with no word on whether it was none or all.
  So the same line from two sessions, one of which wrote it down where the other can read it, does not tell what came in between.
- BY KIND AND STRENGTH ONLY. Never by fund, theme or signal, and of no other kind than the one asked about: returns hold up less
  often than volatility and volume, and a finder is not to be drawn to what is easy.

Signals count that a developer's session could read. Near-copies count once, by the average of what they showed. Held up means what
the owner's list means by it: the 90% range on the days held back lies wholly on the claimed side.
"""
from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence

from ..config import Instance
from ..ledger import Ledger
from .evidence import _statistic, _t, entry, near_copies
from .for_sessions import known_by
from .model import HELD_UP

LEAST = 30                       # signals in a band
EDGES = (2, 3, 4, 5, 6)          # where the t may be cut
LOWEST = 0.05                    # the share is told in steps of this, and none as the lowest


def seen_t(outcome: Mapping, measurements: Mapping) -> float | None:
    """How strong a finder saw a signal: the t of the result that its claim is judged by, as its test gave it. None without a range."""
    t = _t(*_statistic({"outcome": outcome}, measurements))
    return None if t is None else abs(t)


def _bands(found: Sequence[tuple[float, bool]]) -> list[dict]:
    """The strengths in bands from the lowest up, each as narrow as LEAST signals allow. What is left over joins the last."""
    bands, start = [], 0
    for end in (*EDGES, None):
        inside = [held for t, held in found if t >= start and (end is None or t < end)]
        if len(inside) >= LEAST:
            bands.append({"from": start, "below": end, "signals": len(inside), "held_up": sum(inside)})
            start = end
        elif end is None and inside and bands:
            bands[-1].update(below=None, signals=bands[-1]["signals"] + len(inside), held_up=bands[-1]["held_up"] + sum(inside))
    if bands:
        bands[-1]["below"] = None
    return bands


def table(inst: Instance, store: str, through) -> dict[str, list[dict]]:
    """{kind of outcome: its bands}, from the store's signals as they stand. `through`: the last of the days held back."""
    cards = known_by(Ledger(inst.ledger_dir).signals(), store, through)
    found: dict[str, list[tuple[float, bool]]] = {}
    for group in near_copies(cards, {}):
        e, seen = entry(group), [t for c in group if (t := seen_t(c["outcome"], c.get("measurements") or {})) is not None]
        if e is not None and e.pair.later_t is not None and seen:
            found.setdefault(e.pair.kind, []).append((statistics.fmean(seen), e.pair.later_t >= HELD_UP))
    return {kind: bands for kind, of_kind in sorted(found.items()) if (bands := _bands(of_kind))}


def line(bands: Mapping[str, Sequence[Mapping]], kind: str, t: float) -> dict | None:
    """{"from", "below", "about", "share"} of the band that a t of this kind lies in, rounded, or None where too few are known."""
    band = next((b for b in bands.get(kind) or [] if t >= b["from"] and (b["below"] is None or t < b["below"])), None)
    if band is None:
        return None
    share = round(round(band["held_up"] / band["signals"] / LOWEST) * LOWEST, 2)
    return {"from": band["from"], "below": band["below"], "about": band["signals"] // 10 * 10, "share": min(max(share, LOWEST), 1 - LOWEST)}
