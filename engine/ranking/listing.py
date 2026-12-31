"""`research signals rank`: the owner's list by expected strength, with the chance that each is real, the reasons, and
the check of both figures.

Owner only and read-only: no agent tool shows it, and it decides nothing. Costs, turnover, the size of a profit,
backtests and strategy verdicts are not read.
"""
from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field

from ..config import ConfigError, Instance
from ..confirmation import CONFIRMED, confirmation, status_text
from ..intraday import TRACK
from ..ledger import Ledger
from ..runs import store_cap
from ..storage import open_storage
from ..toolrequests import printable
from .evidence import (Entry, Result, Values, _day, _last_day, add_to_those_above, beyond_baseline, development_values, entry, kinder,
                       near_copies, new_results, not_beyond, results, target)
from .model import HELD_UP, Belief, Fit
from .proof import LEAST_IN_BAND, about_as_strong, band_line, on_made_up, on_the_store, strengths_on_the_store, why_not, why_off
from .strength import PIECES, Forecast, Found, Settings, Start

NAMES = {"forward_return": "return", "forward_relative_return": "relative return", "forward_volatility": "volatility",
         "forward_downside_volatility": "downside volatility", "forward_volume": "volume",
         "forward_group_return": "group return"}
SAID = {"finder_t": "the finder's t", "shuffle": "the shuffle"}
FEW = 10                         # pairs of a kind, below which it mostly leans on the other kinds
SETTING = "ranking"              # in config/data.yaml
THREE_LOOKS = 2.4                # standard errors to each end of a range, so that three hold together about 95 times in 100


@dataclass
class Ranking:
    store: str
    entries: list[Entry]         # the strongest expected first
    fit: Fit
    forecast: Forecast
    off: list[str]               # why the strengths of the store may not be read as sizes; empty when they may
    own: list                    # the check on the store's own pairs
    made: dict                   # and the one on made-up records
    against: list[str]           # why the numbers may not be called chances; empty when they may
    unranked: list[dict]         # cards whose own result has no range
    not_beyond: list[dict]       # of volatility or volume, without a result beyond the baseline
    failed: dict[str, str]       # signals that could not be recomputed, and why
    values: dict[str, Values]
    belief: Belief = Belief()    # about the shuffle's part in a chance, before this store's signals are read
    settings: Settings = Settings()                      # and of the expected strength
    off_by_kind: dict[str, list[str]] = field(default_factory=dict)          # the kinds whose strengths may not, and why


def ranking(inst: Instance, store: str, cards_only: bool = False, parallel: int = 1, new_days: bool = True, through=None) -> Ranking:
    """new_days: count what `research signals new-days` has kept of them as well. through: leave out signals that were
    measured on a later day than this one."""
    cards, values, failed, new = _read(inst, store, cards_only, parallel, new_days, through)
    belief, settings = believed(inst)
    return ranked(store, cards, values, failed, belief=belief, settings=settings, new=new)


def _read(inst: Instance, store: str, cards_only: bool, parallel: int, new_days: bool, through) -> tuple[list[dict], dict, dict, dict]:
    """(the store's cards, their values, why some could not be recomputed, what new days have shown of them)."""
    ledger = Ledger(inst.ledger_dir)
    cards = [c for c in ledger.signals() if c.get("store") == store and (through is None or _day(_last_day(c)) <= _day(through))]
    values, failed = {}, {}
    if cards and not cards_only and store != TRACK:
        cap, _ = store_cap(inst, open_storage(inst), store)
        values, filled, failed = development_values(inst, ledger, cards, cap, parallel)
        cards = [filled.get(c["signal_id"], c) for c in cards]
    return cards, values, failed, new_results(ledger.new_days()) if new_days else {}


def with_strengths(cards: Sequence[dict], settings: Settings, values: Mapping[str, Values] | None = None,
                   new: Mapping[str, Result] | None = None) -> tuple[list[Entry], Forecast]:
    """The signals that have a result with a range, near-copies as one, each with its expected strength."""
    have = [c for c in cards if not not_beyond(c) and results(c) is not None]
    entries = [entry(group, values, new) for group in near_copies(have, values or {})]
    forecast = Forecast([e.pair for e in entries], settings)
    for i, e in enumerate(entries):
        e.strength = forecast.strength(i)
    return entries, forecast


def strengths_alone(inst: Instance, store: str, cards_only: bool = False, parallel: int = 1, new_days: bool = True, through=None) -> list[Entry]:
    """The entries of `ranking` with the same strengths, in no order. The chances and the check of the figures are not worked
    out: that takes most of a minute and changes no strength."""
    cards, values, _, new = _read(inst, store, cards_only, parallel, new_days, through)
    return with_strengths(cards, believed(inst)[1], values, new)[0]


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
    signals are read, since they say what each kind of evidence has been worth. Near-copies share one figure. Those on
    volatility and volume may read too high where the card has no judgment by the rule in force (docs/ranking.md, "What is
    read"). For the owner's reports only: no agent may see it."""
    r = ranking(inst, store, cards_only, parallel)
    found = {c["signal_id"]: Expected(e.strength.expected, e.strength.low, e.strength.high, None if r.against else e.chance)
             for e in r.entries for c in e.cards}
    return {sid: found.get(sid) for sid in signal_ids}


def _start(name: str, raw, least: float = -math.inf, most: float = math.inf) -> Start:
    try:
        value, unsure = map(float, raw)
    except (TypeError, ValueError):
        value = math.nan
    if not (math.isfinite(value) and least < value <= most and 0 <= unsure < math.inf):
        limits = "" if least == -math.inf else f" above {least:g}" + ("" if most == math.inf else f" and at most {most:g}")
        raise ConfigError(f"{SETTING}: {name} in config/data.yaml takes [a number{limits}, how unsure it is: 0 or more]")
    return Start(value, unsure)


def believed(inst: Instance) -> tuple[Belief, Settings]:
    """What the instance believes before its own signals are read: of the shuffle's part in a chance, and of the settings
    of the expected strength. Each one left out keeps its default."""
    raw, kinds = inst.data_settings.get(SETTING) or {}, {name: kind for kind, name in NAMES.items()}
    known = ("shuffle_adds", "shuffle_spread", "searched_year", "caution", "caution_by_kind", "picked", "picked_by_kind", "weights")
    if not isinstance(raw, dict) or set(raw) - set(known):
        raise ConfigError(f"{SETTING} in config/data.yaml takes {', '.join(known)}")
    try:
        belief = Belief(*(float(raw.get(name, default)) for name, default in (("shuffle_adds", Belief.adds), ("shuffle_spread", Belief.spread))))
    except (TypeError, ValueError):
        belief = Belief(math.nan)
    if not (math.isfinite(belief.adds) and 0 <= belief.spread < math.inf):
        raise ConfigError(f"{SETTING} in config/data.yaml: shuffle_adds must be a number, and shuffle_spread one of 0 or more")
    more = {name: raw.get(name) or {} for name in ("picked_by_kind", "caution_by_kind", "weights")}
    for name, allowed in (("picked_by_kind", kinds), ("caution_by_kind", kinds), ("weights", PIECES)):
        if not isinstance(more[name], dict) or set(more[name]) - set(allowed):
            raise ConfigError(f"{SETTING}: {name} in config/data.yaml takes a line for any of {', '.join(allowed)}")
    start = Settings()
    return belief, Settings(
        searched_year=_start("searched_year", raw["searched_year"], 0, 1) if "searched_year" in raw else start.searched_year,
        caution=_start("caution", raw["caution"], 0) if "caution" in raw else start.caution,
        picked=_start("picked", raw["picked"]) if "picked" in raw else start.picked,
        caution_by_kind={kinds[k]: _start(f"caution_by_kind, {k}", v, 0) for k, v in more["caution_by_kind"].items()},
        picked_by_kind={kinds[k]: _start(f"picked_by_kind, {k}", v) for k, v in more["picked_by_kind"].items()},
        weights={**start.weights, **{k: _start(f"weights, {k}", v) for k, v in more["weights"].items()}})


def ranked(store: str, cards: Sequence[dict], values: dict[str, Values], failed: dict[str, str], seed: int = 0,
           belief: Belief = Belief(), settings: Settings = Settings(), new: dict[str, Result] | None = None) -> Ranking:
    apart = [c for c in cards if not_beyond(c)]
    rest = [c for c in cards if not not_beyond(c)]
    entries, forecast = with_strengths(rest, settings, values, new)
    fit = Fit([e.pair for e in entries], belief)
    for i, e in enumerate(entries):
        e.chance = fit.chance(i)
    own = on_the_store(fit)
    made = on_made_up(fit.pairs, seed, belief=belief, settings=settings) if entries else {
        "bands": [], "records": 0, "corners": [], "strengths": [], "strength_corners": [], "by_kind": {}, "apart": []}
    against = why_not(fit, on_the_store(fit, THREE_LOOKS), made)
    order = sorted(entries, key=lambda e: (-e.strength.expected, e.signal_id))
    add_to_those_above(order, values)
    off = why_off(strengths_on_the_store(forecast, THREE_LOOKS), made["strengths"])
    by_kind = {k: why_off(strengths_on_the_store(forecast, THREE_LOOKS, k), made["by_kind"][k],
                          about_as_strong(made, [e.strength.expected for e in entries if e.pair.kind == k])) for k in forecast.kinds}
    return Ranking(store, order, fit, forecast, off, own, made, against, [c for c in rest if results(c) is None], apart, failed, values, belief, settings,
                   {k: why for k, why in by_kind.items() if why})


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


def _new_days_count(e: Entry) -> bool:
    return beyond_baseline(e.cards[0]) and e.new_years > 0


def _may_read_high(e: Entry) -> bool:
    return any(map(kinder, e.cards)) or _new_days_count(e)


def _too_high(entries: list[Entry]) -> Iterator[str]:
    """The warning for signals of volatility and volume that are read, in part or whole, by a figure kinder than the judgment."""
    without, new, both = (sum(map(some, entries)) for some in (lambda e: any(map(kinder, e.cards)), _new_days_count, _may_read_high))
    if both:
        why = [f"{without} have no judgment by the rule in force and are read by a kinder figure (`research recheck-signals` judges them)"] if without else []
        why += [f"{new} count new days, which are measured against an easier baseline"] if new else []
        yield ""
        yield (f"SIGNALS ON VOLATILITY OR VOLUME THAT MAY READ TOO HIGH: {both}, marked below. {'; '.join(why)}. There a signal that only "
               "restates the past can still seem to add a little, and the checks below cannot see it.")


def _why(r: Ranking, e: Entry) -> str:
    """The way from the kind's start to the chance, in one sentence."""
    i = r.fit.pairs.index(e.pair)
    text = (f"signals of this kind start at {r.fit.start(e.pair.kind):.0%}; the finder's t makes it "
            f"{r.fit.chance(i, later=False, shuffle=False):.0%}")
    if r.fit.shuffled and e.pair.shuffle is not None:
        text += f", the shuffle {r.fit.chance(i, later=False):.0%}"
    return text + (f", the unseen t {e.chance:.0%}" if e.later else "")


def _shown(r: Ranking, e: Entry) -> str:
    """What the signal has shown, and what that led one to expect before the unseen years."""
    text = f"searched {e.finder.years:.1f} years: finder's t {e.finder.t:.1f}{_past(e)}"
    if e.pair.shuffle is not None:
        text += f", {_shuffle(r, e)}"
    text += f", so {r.forecast.strength(r.fit.pairs.index(e.pair), later=False).expected:+.2f} a year was to be expected"
    if e.later is None:
        return text + "; no unseen years"
    new = f", {e.new_years:.1f} of them new days" if e.new_years else ""
    return text + f"; unseen {e.later.years:.1f} years{new}: t {e.later.t:+.1f}, which is {e.later.t / math.sqrt(e.later.years):+.2f} a year"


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


def _found(f: Found, begun: Start, most: float = math.inf) -> str:
    """Where a setting started and where the store's signals have moved it. An edge of what was tried is not a range."""
    if begun.unsure == 0:
        return f"{begun.value:g} (set, not learned)"
    text = f"{begun.value:g} -> {f.expected:.2f}"
    if f.edge:
        return text + (f" (NOT KNOWN: the {'lowest' if f.edge < 0 else 'highest'} value tried still counts, so it may lie "
                       f"{'below' if f.edge < 0 else 'above'} {f.low if f.edge < 0 else f.high:.2f})")
    return text + f" ({f.low:.2f} to {f.high:.2f}{', the most it can be' if f.high >= most else ''})"


def _settings(r: Ranking) -> Iterator[str]:
    """What the store's unseen results have made of the settings, each with where it started."""
    start, found, kinds = r.settings, r.forecast.settings_found(), r.forecast.kinds
    yield ("What the strengths rest on: where each setting started, and what this store's unseen years have made of it "
           "(90% ranges; docs/ranking.md)")
    yield f"  a year the finder searched, beside an unseen one: {_found(found['searched year'], start.searched_year, 1.0)}"
    yield "  caution, in years without any strength. A kind with few signals stays near the start and the other kinds"
    for k in kinds:
        yield f"    {NAMES.get(k, k)}: {_found(found[f'caution, {k}'], start.caution_by_kind.get(k, start.caution))}"
    yield "  weights of the readings of the finder's days, and what is taken off for having been picked"
    for k in kinds:
        parts = [f"{SAID.get(name, name)} {_found(found[f'{name}, {k}'], start.weights[name])}" for name in PIECES if r.values or name == "finder_t"]
        yield f"    {NAMES.get(k, k)}: {'; '.join(parts)}; taken off {_found(found[f'picked, {k}'], start.picked_by_kind.get(k, start.picked))}"
    if not r.values:
        yield "    There is no shuffle here: the finder's t stands in for it, with its weight."


def _strength_line(b) -> str:
    return f"    expected {b.said:+.2f}  came {b.came:+.2f} a year  (90% range {b.low:+.2f} to {b.high:+.2f}, {b.count} signals)"


def _parts(bands, ranges: bool = False) -> str:
    return ", ".join(f"{b.said:+.2f} came {b.came:+.2f}" + (f" ({b.low:+.2f} to {b.high:+.2f})" if ranges else "") for b in bands)


def _orders(strength: float, chance: float) -> str:
    said = "a little worse than" if strength < chance - 0.005 else "better than" if strength > chance + 0.02 else "no better than"
    return f"{said} the chance does (rank correlation with the truth {strength:.2f}, for the chance {chance:.2f})"


def _strength_check(r: Ranking) -> Iterator[str]:
    yield "Are the strengths honest? Each signal was judged with its whole session left out. Expected, then what came, in t a year."
    yield "  On this store's own signals, in thirds: the unseen years, forecast from the finder's side alone."
    own = strengths_on_the_store(r.forecast)
    yield from map(_strength_line, own) if own else ["    too few signals to say"]
    if own:
        yield ("  The same by kind, in halves where a kind has few. Only a large error shows here, one well beyond the range, since a kind's "
               "settings were found from these same signals. The made-up kinds below say more.")
    for k in r.forecast.kinds if own else []:
        parts, count = strengths_on_the_store(r.forecast, kind=k), sum(e.pair.kind == k and e.later is not None and e.pair.teaches for e in r.entries)
        yield f"    {NAMES.get(k, k)}, {count} signals: {_parts(parts, True) or 'too few to say'}"
    if not r.made["strengths"]:
        return
    yield (f"  On {r.made['records']} made-up records, in thirds: the figure against the true strength. The 90% range of a signal held its "
           f"truth {r.made['inside']:.0%} of the time.")
    yield from map(_strength_line, r.made["strengths"])
    for name, parts in r.made["strength_corners"]:
        yield f"    Of these, where {name}: {_parts(parts)}."
    yield "  The same by kind"
    yield from (f"    {NAMES.get(k, k)}: {_parts(parts)}" for k, parts in r.made["by_kind"].items())
    if math.isfinite(r.made["order"][0]):
        yield f"  Within a kind the strength puts these made-up signals in order {_orders(*r.made['order'])}."
    if r.made["apart"]:
        yield "  In every other made-up record the kinds lie several-fold apart. By the mean true strength of a kind:"
    for mean, parts, inside, orders in r.made["apart"]:
        order = f"; it orders them {_orders(*orders)}" if math.isfinite(orders[0]) else ""
        yield f"    {mean:g} a year: {_parts(parts)}; the range held {inside:.0%}{order}"


def _check(r: Ranking) -> Iterator[str]:
    yield "Are the chances honest? Each signal was judged with its whole session left out."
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
    yield (f"Signals of the {r.store} store by the strength expected of them from here on, as claimed: {signals} signals, "
           f"{len(r.entries)} with near-copies counted once.")
    yield ("Strength is evidence in t a year: at +0.50, four more years are expected to show a t of 1. Figures of different kinds "
           "compare as evidence, not as money: +1.00 on volatility need not earn more than +0.20 on returns.")
    yield ("No cost, turnover, profit or strategy result is read, and a signal too weak to trade alone is not marked down for it. "
           "A signal that fades loses its strength as its new years come in.")
    if apart or any(beyond_baseline(e.cards[0]) for _, e in entries):
        yield ("For volatility, downside volatility and volume \"held up\" means beyond what the outcome's own recent past forecasts. "
               "The status of a card judged by a rule before the third rests on its plain correlation, so it can differ.")
    yield from _too_high([e for _, e in entries])
    if r.off:
        yield ""
        yield "DO NOT READ THE STRENGTHS AS SIZES, only the order, because " + "; and ".join(r.off) + "."
    doubted = {k: why for k, why in r.off_by_kind.items() if kind in (None, k)}
    if doubted:
        yield ""
    for k, why in doubted.items():
        yield f"DO NOT READ THE STRENGTHS ON {NAMES.get(k, k).upper()} AS SIZES, only their order, because {'; and '.join(why)}."
    if r.entries and not r.against:
        yield ("A chance is right on average over what may lie behind such a record. If in truth few of these signals are real "
               "and those weakly, the high ones are too high: the check below says by how much.")
    if r.against:
        yield ""
        yield "THE CHANCES ARE NOT SHOWN, because " + "; and ".join(r.against) + "."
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
        yield from _settings(r)
        yield ""
        yield from _strength_check(r)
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
        chance = "" if r.against else f"  chance {e.chance:.0%}"
        s, shown = e.strength, _shown(r, e)
        doubt = " (size in doubt)" if r.off or e.pair.kind in r.off_by_kind else ""
        doubt += " (may read too high)" if _may_read_high(e) else ""
        yield (f"{place:4d}.  {s.expected:+.2f} a year ({s.low:+.2f} to {s.high:+.2f}){doubt}{chance}  {e.signal_id}  {about(card)}  "
               f"| {_line(card.get('title'))}")
        yield f"         {shown[:1].upper()}{shown[1:]}. Its card: {_status(card)}."
        if e.seen_by_source:
            yield f"         The web source of its idea can have seen {e.seen_by_source:.1f} years of the test, and these count as searched."
        if not r.against:
            yield f"         Chance: {_why(r, e)}."
        yield f"         Adds: {_adds(e)}."
        if len(e.cards) > 1:
            copies = ", ".join(f"{c['signal_id']} (its card: {_status(c)})" for c in e.cards[1:])
            yield f"         Counted once with its near-copies, by the average of their results: {copies}."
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
