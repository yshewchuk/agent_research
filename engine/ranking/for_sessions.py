"""The expected strengths by which a developer's session chooses signals: `strategy_signals: strength` in
config/research.yaml (docs/ranking.md, "Choosing signals by strength").

They are the strengths of the owner's list (strength.py), with two differences. They are read from the cards alone, as with
`--cards-only`: no signal's code runs and no price is read, so every place that asks gets the same answer at once. And
they know no more than the session may: a card counts only when everything on it was measured by the session's last day.
A later one is left out of the whole calculation, so it moves neither its own strength nor what the ranking learns from the
store. Results on new days, paper accounts, final tests and evaluations are not on the cards and are never read.

The years of its test that the web source of an idea can have seen count as searched years, as in the list (evidence.py, `split`).

The list's check of its own figures is not made here. It takes most of a minute and changes no strength.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping

from ..config import Instance
from ..confirmation import STRENGTH, by_strength, may_read, measured_after, required, status_text, strength_text, usable
from ..ledger import Ledger, LedgerError
from ..tools.common import no_later
from .evidence import entry, near_copies, not_beyond, results
from .listing import believed
from .strength import Forecast, Settings

DECIMALS = 3          # of the strengths as they are kept, shown and held against the least that is asked


def known_by(cards: Iterable[Mapping], store: str, cap) -> list[dict]:
    """The store's cards on which nothing was measured after the day `cap`."""
    return [c for c in cards if c.get("store") == store and no_later(c.get("seen_through"), cap) and not measured_after(c, cap, no_later)]


def strengths(cards: Iterable[dict], settings: Settings = Settings()) -> dict[str, dict]:
    """{signal id: {"strength", "range_90"}} in t a year, for each card that has a result with a range. Near-copies share
    one figure, as in the owner's list."""
    entries = [entry(group) for group in near_copies([c for c in cards if not not_beyond(c) and results(c) is not None], {})]
    forecast = Forecast([e.pair for e in entries], settings)
    out = {}
    for i, e in enumerate(entries):
        s = forecast.strength(i)
        middle, low, high = (round(v, DECIMALS) + 0.0 for v in (s.expected, s.low, s.high))
        out.update({c["signal_id"]: {"strength": middle, "range_90": [low, high]} for c in e.cards})
    return dict(sorted(out.items()))


def signal_rule(inst: Instance, ledger: Ledger, store: str, cap, research: Mapping) -> dict | None:
    """The rule a developer's session on this store works under, as its record keeps it, or None where strategies read
    confirmed signals only. `cap`: the session's last day. `research`: the research settings it starts with."""
    if not by_strength(research):
        return None
    return {"rule": STRENGTH, "least_strength": research["least_strength"],
            "signals": strengths(known_by(ledger.signals(), store, cap), believed(inst)[1])}


def since_submitted(inst: Instance, ledger: Ledger, spec: Mapping, cap) -> Iterator[str]:
    """For the owner's pages, of a strategy that holds a `signal_rule`: what allowed each of its signals when it was
    submitted, and what the same rule finds today. A signal whose card is gone is named, and the rest go on. `cap`: the last day a session of today would have, or None where that
    is not known, when the strategy's own is used."""
    rule, cap = spec["signal_rule"], spec["seen_through"] if cap is None else cap
    today = {**rule, "signals": strengths(known_by(ledger.signals(), spec["store"], cap), believed(inst)[1])}
    yield f"Its session chose signals by strength: a strategy could read {may_read(rule)}."
    for sid in spec["signals"]:
        try:
            card = ledger.read_signal(sid)
        except LedgerError:
            yield f"`{sid}`: its card could not be read."
            continue
        first = required(card, {}, always=True, rule=rule)
        held_back = first is not None                       # else every signal could be read, whatever it had shown
        how = {"always": held_back, "after_cap": measured_after(card, cap, no_later)}
        now = required(card, {}, **how)
        then, since = (f"{status_text(found) or 'nothing was held back'}, {strength_text(of, sid)}"
                       for found, of in ((first, rule), (now, today)))
        text = f"`{sid}` when submitted: {then}. " + ("The same now." if since == then else f"Now: {since}.")
        if not usable(card, {}, rule=today, **how):
            text += " By that rule it could not be read today. The strategy stands: it is judged by what held when it was submitted."
        yield text
