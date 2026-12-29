"""`research signals rank`: the owner's list, most likely real first, with the reasons and the check of its chances.

Owner only and read-only: no agent tool shows it, and it decides nothing. Costs, turnover, the size of a profit,
backtests and strategy verdicts are not read.
"""
from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from ..config import ConfigError, Instance
from ..confirmation import CONFIRMED, confirmation, status_text
from ..intraday import TRACK
from ..ledger import Ledger
from ..runs import store_cap
from ..storage import open_storage
from ..toolrequests import printable
from .evidence import (Entry, Result, Values, add_to_those_above, beyond_baseline, development_values, entry, near_copies,
                       new_results, not_beyond, results, target)
from .model import HELD_UP, Belief, Fit
from .proof import LEAST_IN_BAND, band_line, on_made_up, on_the_store, why_not
from .strength import Forecast, Settings

NAMES = {"forward_return": "return", "forward_relative_return": "relative return", "forward_volatility": "volatility",
         "forward_downside_volatility": "downside volatility", "forward_volume": "volume",
         "forward_group_return": "group return"}
FEW = 10                         # pairs of a kind, below which it mostly leans on the other kinds
SETTING = "ranking"              # in config/data.yaml
THREE_LOOKS = 2.4                # standard errors to each end of a range, so that three hold together about 95 times in 100


@dataclass
class Ranking:
    store: str
    entries: list[Entry]         # most likely real first
    fit: Fit
    own: list                    # the check on the store's own pairs
    made: dict                   # and the one on made-up records
    against: list[str]           # why the numbers may not be called chances; empty when they may
    unranked: list[dict]         # cards whose own result has no range
    not_beyond: list[dict]       # of volatility or volume, without a result beyond the baseline
    failed: dict[str, str]       # signals that could not be recomputed, and why
    values: dict[str, Values]
    belief: Belief = Belief()    # about the shuffle, before this store's signals are read


def ranking(inst: Instance, store: str, cards_only: bool = False, parallel: int = 1, new_days: bool = True) -> Ranking:
    """new_days: count what `research signals new-days` has kept of them as well."""
    ledger = Ledger(inst.ledger_dir)
    cards = [c for c in ledger.signals() if c.get("store") == store]
    values, failed = {}, {}
    if cards and not cards_only and store != TRACK:
        cap, _ = store_cap(inst, open_storage(inst), store)
        values, filled, failed = development_values(inst, ledger, cards, cap, parallel)
        cards = [filled.get(c["signal_id"], c) for c in cards]
    new = new_results(ledger.new_days()) if new_days else {}
    return ranked(store, cards, values, failed, belief=believed(inst), new=new)


@dataclass(frozen=True)
class Expected:
    """What is expected of one signal, in t a year the way it claims, with the ends of a 90% range, and the chance that its
    effect is real: None where this store's numbers may not be called chances."""
    expected: float
    low: float
    high: float
    chance: float | None


def expected_strengths(inst: Instance, signal_ids: Sequence[str], store: str = "curated", cards_only: bool = False,
                       parallel: int = 1) -> dict[str, Expected | None]:
    """{signal id: its Expected, or None where there is nothing to go by}, in the order asked for. All of the store's
    signals are read, since they say what each kind of evidence has been worth. Near-copies share one figure. For the
    owner's reports only: no agent may see it."""
    r = ranking(inst, store, cards_only, parallel)
    found = {c["signal_id"]: Expected(e.strength.expected, e.strength.low, e.strength.high, None if r.against else e.chance)
             for e in r.entries for c in e.cards}
    return {sid: found.get(sid) for sid in signal_ids}


def believed(inst: Instance) -> Belief:
    """What the instance believes of the shuffle before its own signals are read."""
    raw = inst.data_settings.get(SETTING) or {}
    try:
        found = Belief(**{name.removeprefix("shuffle_"): float(value) for name, value in raw.items()})
    except (TypeError, ValueError, AttributeError):
        found = Belief(math.nan)
    if not (math.isfinite(found.adds) and 0 <= found.spread < math.inf):
        raise ConfigError(f"{SETTING} in config/data.yaml takes shuffle_adds, a number, and shuffle_spread, one of 0 or more")
    return found


def ranked(store: str, cards: Sequence[dict], values: dict[str, Values], failed: dict[str, str], seed: int = 0,
           belief: Belief = Belief(), settings: Settings = Settings(), new: dict[str, Result] | None = None) -> Ranking:
    apart = [c for c in cards if not_beyond(c)]
    rest = [c for c in cards if not not_beyond(c)]
    have = [c for c in rest if results(c) is not None]
    entries = [entry(group, values, new) for group in near_copies(have, values)]
    fit = Fit([e.pair for e in entries], belief)
    forecast = Forecast([e.pair for e in entries], settings)
    for i, e in enumerate(entries):
        e.chance, e.strength = fit.chance(i), forecast.strength(i)
    own = on_the_store(fit)
    made = on_made_up(fit.pairs, seed, belief=belief) if entries else {"bands": [], "records": 0, "corners": []}
    against = why_not(fit, on_the_store(fit, THREE_LOOKS), made)
    order = sorted(entries, key=lambda e: (-e.strength.expected, e.signal_id))
    add_to_those_above(order, values)
    return Ranking(store, order, fit, own, made, against, [c for c in rest if results(c) is None], apart, failed, values, belief)


# ---------- the page ----------

def _line(text) -> str:
    return " ".join(printable(text or "").split())


def about(card: dict) -> str:
    kind, *funds = target(card)
    o = card["outcome"]
    funds = " less ".join(funds) if kind == "forward_relative_return" else ", ".join(funds)
    length = f"{o['horizon']} {'bars' if o.get('window') else 'days'}" if o.get("horizon") else str(o.get("window")).replace("_", " ")
    return f"{NAMES.get(kind, kind)} of {funds}, {length}"


def _status(card: dict) -> str:
    return status_text(confirmation(card)) or "nothing was held back"


def _past(e: Entry) -> str:
    return " beyond the baseline" if beyond_baseline(e.cards[0]) else ""


def _why(r: Ranking, e: Entry) -> str:
    """The way from the kind's start to the chance, in one sentence."""
    i = r.fit.pairs.index(e.pair)
    text = (f"signals of this kind start at {r.fit.start(e.pair.kind):.0%}; the finder's t of {e.finder.t:.1f}{_past(e)} "
            f"on {e.finder.years:.1f} years makes it {r.fit.chance(i, later=False, shuffle=False):.0%}")
    if e.pair.shuffle is not None:
        text += f"; {_shuffle(r, e)}" + (f" makes it {r.fit.chance(i, later=False):.0%}" if r.fit.shuffled else "")
    if e.later is None:
        return text + "; there is no unseen result"
    return text + f"; the unseen t of {e.later.t:+.1f} on {e.later.years:.1f} years makes it {e.chance:.0%}"


def _shuffle(r: Ranking, e: Entry) -> str:
    """The signal's own shuffle, and how it lies beside what the finder's t foretells."""
    step = r.fit.steps[r.fit.pairs.index(e.pair)]
    beside = f" ({abs(step):.1f} steps {'above' if step > 0 else 'below'} what that t foretells)" if r.fit.shuffled else ""
    return f"the shuffle of {e.pair.shuffle:+.1f}{beside}"


def _times(log_odds: float) -> str:
    return f"{math.exp(log_odds):.1f}"


def _shuffled(r: Ranking) -> str:
    """What the shuffle has been found to add, so that "nothing" can be read as an answer."""
    text = "The shuffle (does the result stand out from those with the signal's values moved in time, on the finder's own days?): "
    if not r.values:
        return text + "there are no values to shuffle, so the signals are ranked without it."
    have = sum(e.pair.shuffle is not None for e in r.entries)
    if not r.fit.shuffled:
        return text + ("the setting leaves it out of the chances." if r.belief == Belief(0.0, 0.0) else
                       f"{have} signals have one, too few to set against their finder's t, so it does not count.")
    adds, low, high = r.fit.adds()
    found = "it adds" if low > 0 else "it speaks against a signal" if high < 0 else "nothing that can be told from luck"
    half = HELD_UP * r.belief.spread
    return (f"{text}{have} signals have one. It says much the same as the finder's t, so it counts only by how far it lies from "
            f"what that t foretells. After this store's unseen results, a usual step above it multiplies the odds {_times(adds)} "
            f"times (90% range {_times(low)} to {_times(high)}): {found}. Before them it was believed to be {_times(r.belief.adds)} "
            f"times ({_times(r.belief.adds - half)} to {_times(r.belief.adds + half)}).")


def _adds(e: Entry) -> str:
    a = e.adds
    if not a:
        return "not recomputed, so what it adds is not known"
    if a["alone"] is None:
        return "its overlap with others is not defined"
    if not a["above"]:
        return f"first on its target (correlation {a['alone']:+.3f}{_past(e)}, the way it was claimed)"
    new = f"; {a['new']:.0%} of its movement is its own" if "new" in a else ""
    left = "nothing" if a["beside"] is None else f"{a['beside']:+.3f}"
    return f"beside the {a['above']} above it on this target {left} is left of its correlation of {a['alone']:+.3f}{_past(e)}{new}"


def _check(r: Ranking) -> Iterator[str]:
    yield "Are these chances honest? Each signal was judged with its whole session left out."
    yield "  On this store's own signals the truth is unknown. Forecast from the finder's side alone: did it hold up on the unseen years?"
    yield from map(band_line, r.own) if r.own else ["    too few signals to say"]
    yield (f"  On {r.made['records']} made-up records laid out like this one, where the truth is known (few or most signals real, "
           "weak or strong, with a finder's t that tells or does not): real?")
    yield from map(band_line, r.made["bands"])
    for name, bands in r.made["corners"]:
        told = ", ".join(f"{b.said:.0%} came true {b.came:.0%}" for b in bands if b.count >= LEAST_IN_BAND)
        if told:
            yield f"    Of these, where {name}: {told}."


def report(r: Ranking, top: int | None = None, kind: str | None = None) -> Iterator[str]:
    """`kind`: list the signals on this kind of outcome only. The fit and its check are still those of all of them, and
    a signal keeps its place among all."""
    if not r.entries and not r.unranked and not r.not_beyond:
        yield f"The {r.store} store has no registered signals."
        return

    def shown(card):
        return kind is None or card["outcome"]["kind"] == kind

    entries = [(place, e) for place, e in enumerate(r.entries, 1) if shown(e.cards[0])]
    unranked, apart = ([c for c in cards if shown(c)] for cards in (r.unranked, r.not_beyond))
    signals = sum(len(e.cards) for e in r.entries)
    yield (f"Signals of the {r.store} store by the chance that their effect is real, as claimed: {signals} signals, "
           f"{len(r.entries)} with near-copies counted once.")
    yield ("It asks only whether the effect is there. A weak signal is not marked down: no cost, turnover, profit or "
           "strategy result is read.")
    if apart or any(beyond_baseline(e.cards[0]) for _, e in entries):
        yield ("For volatility, downside volatility and volume \"held up\" means beyond the baseline, which is what the outcome's own "
               "recent past forecasts. It can differ from the card's status, which reads the plain correlation and stands beside each.")
    if r.entries and not r.against:
        yield ("A chance is right on average over what may lie behind such a record. If in truth few of these signals are real "
               "and those weakly, the high ones are too high: the check below says by how much.")
    if r.against:
        yield ""
        yield "THE NUMBERS ARE NOT SHOWN AS CHANCES, only the order, because " + "; and ".join(r.against) + "."
        yield ("The order still rests on how much evidence each signal has, on what this store has shown so far and, for the rest, "
               "on a starting assumption: about one registered signal in three is real, with a modest effect.")
    if entries:
        yield ""
        yield "What this store's signals have shown, by kind (near-copies once)"
    for k in dict.fromkeys(e.pair.kind for _, e in sorted(entries, key=lambda one: one[1].pair.kind)):
        pairs = [e for e in r.entries if e.pair.kind == k and e.later]
        confirmed = sum(any((confirmation(c) or {}).get("status") == CONFIRMED for c in e.cards) for e in pairs)
        held = f"{confirmed} confirmed"
        if pairs and beyond_baseline(pairs[0].cards[0]):
            held = f"{sum(e.later.t >= HELD_UP for e in pairs)} held up beyond the baseline ({confirmed} confirmed on their cards)"
        slope, nothing = r.fit.slope(k)
        tells = ("the finder's t has told next to nothing" if nothing > 0.5 else
                 "whether the finder's t tells anything is not known yet" if nothing > 0.3 else
                 f"each point more of the finder's t has raised the odds about {math.exp(slope):.1f} times")
        few = " Few of this kind: it leans on the others and on the starting assumption." if len(pairs) < FEW else ""
        start = "" if r.against else f"start {r.fit.start(k):.0%}; "
        yield f"  {NAMES.get(k, k)}: {len(pairs)} with an unseen result, {held}; {start}{tells}.{few}"
    if r.entries:
        yield f"  {_shuffled(r)}"
    yield ""
    yield from _check(r)
    yield ""
    if kind is None and r.entries:
        half = {id(e) for e in r.entries[:math.ceil(len(r.entries) / 2)]}
        yield "Of each kind, how many stand in the top half of this list (one kind alone: --kind)"
        for k in r.fit.kinds:
            some = [e for e in r.entries if e.pair.kind == k]
            yield f"  {NAMES.get(k, k)}: {len(some)} signals, {sum(id(e) in half for e in some)} in the top half"
        yield ""
    for place, e in entries[:top]:
        card = e.cards[0]
        chance = "" if r.against else f"{e.chance:4.0%}  "
        yield f"{place:4d}.  {chance}{e.signal_id}  {about(card)}  | {_line(card.get('title'))}"
        why = (f"finder's t {e.finder.t:.1f}{_past(e)} on {e.finder.years:.1f} years, "
               + (f"{_shuffle(r, e)}, " if e.pair.shuffle is not None else "")
               + (f"unseen t {e.later.t:+.1f} on {e.later.years:.1f} years" if e.later else "no unseen result")) if r.against else _why(r, e)
        yield f"         {why[:1].upper()}{why[1:]}." + (f" Its card: {_status(card)}." if _past(e) else "")
        yield f"         Adds: {_adds(e)}."
        if len(e.cards) > 1:
            yield (f"         Counted once with its near-copies, by the average of their results: "
                   f"{', '.join(c['signal_id'] + (f' (its card: {_status(c)})' if _past(e) else '') for c in e.cards[1:])}.")
    if top is not None and len(entries) > top:
        yield f"  ... and {len(entries) - top} more."
    if apart:
        yield "Not measured beyond the baseline, so not ranked" + (" (without --cards-only it is worked out):" if not r.values else ":")
        yield from (f"  {c['signal_id']}  {about(c)}  | {_line(c.get('title'))}. Its card: {_status(c)}." for c in apart)
    if unranked:
        yield f"Not ranked, for want of a range on the finder's years: {', '.join(c['signal_id'] for c in unranked)}."
    if r.failed:
        yield "Not recomputed, so near-copies among them may be missed:"
        yield from (f"  {sid}: {_line(why)}" for sid, why in sorted(r.failed.items()))
    elif not r.values and r.entries:
        yield ("Nothing was recomputed: near-copies are only those the cards name as duplicates, and what a signal adds is "
               "not known.")
