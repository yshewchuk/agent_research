"""`research signals new-days`: did the registered signals hold on days that came after them?

Owner only. Every daily signal of the real store, not only the best ones, is computed again from its stored code and
measured on the days from its own start on. The start is the later of the day it was registered and `new_days_from` in
config/data.yaml. The years between a run's cap and that date are held back for the final tests, so:

    without the setting, or with one inside a period that is held back, nothing runs;
    the market is cut at a signal's start BEFORE any outcome is worked out (`since`), so there is no earlier outcome
    to use by mistake. Earlier prices and volumes reach the signal's own formula and the baseline below, nothing else;
    where something fails, the output says that it failed and never what the code or the engine said about it.

The measurement is the card's (engine/heldback.py) but for one thing. For a return on one fund, the card sets each
outcome against those of the finder's years. Those are outcomes of earlier days, so here an outcome is set against
zero instead: its sign times the place of its size among the new ones. The signal's value still has its place among
the values the finder saw, which are no outcomes. Setting a value against the average of the new days themselves
would not do: a signal made of past prices then leans below zero with nothing behind it.

A few weeks say next to nothing about one signal. What can be read is a group: whether the signals ranked high did
better than those ranked low, and which kinds of outcome held up. Near-copies count once in it.

One summary row a signal is kept for each time the command is run (`new_days/` in the ledger), and no daily values.
No tool reads them, and no confirmation or card changes. The owner's ranked list counts the last of them as unseen years
from then on. The groups here are ranked without it: a place earned on the new days would say nothing about them.

Volatility, downside volatility and volume are judged beyond a baseline, as in the ranking: a signal gets nothing for
repeating the recent past. The card's baseline learns the weights of its averages from all earlier outcomes
(engine/sandbox/yardstick.py), the held-back ones among them, so it may not be used here. `recent_past` gives the same
averages equal weights that never change. It reads earlier prices or volumes and has no outcome to read. It is easier
to beat than the card's: a copy of it gets nothing, but a better average of the same past still gets something.
"""
from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np

from .. import groups
from ..config import ConfigError, Instance
from ..confirmation import claim_of
from ..evaluation import evaluation_config
from ..heldback import _places, _variance, _weights
from ..ledger import Ledger
from ..outcomes import RETURN_KINDS, GroupSpec, outcome_values
from ..paper_follow import local_day
from ..payoff import MIN_BLOCK
from ..runs import store_cap
from ..sandbox.market import MarketData
from ..sandbox.yardstick import _log_returns
from ..storage import open_storage
from ..util import parse_date
from ..yardstick import daily_volatility, daily_volume
from .evidence import YEAR, Entry, claimed, direction, near_copies, recomputed, spec_of
from .listing import NAMES, about, ranking
from .model import RETURN, SIZE_MIDDLE, family

STORE = "curated"
SETTING = "new_days_from"
LEAST_DAYS = 10                  # with an outcome, before a signal is measured at all
LEAST_BLOCKS = 3                 # for a range
# standard errors to each end of a 90% range, by the number of blocks it rests on (Student's t)
WIDER = ((3, 2.35), (4, 2.13), (5, 2.02), (7, 1.89), (10, 1.81), (20, 1.72), (math.inf, 1.65))
BANDS = ("high", "middle", "low")


class Refused(Exception):
    """Why the command does not run."""


def start_of(inst: Instance, ledger: Ledger, cap: date) -> date:
    """The date set in the instance, once it is known to lie after everything that is held back."""
    raw = inst.data_settings.get(SETTING)
    if raw is None:
        raise Refused(f"{SETTING} is not set in config/data.yaml. Set it to the day from which outcomes may be looked at: today, "
                      "or later. Every day before it stays unread, since the days after the cap are held back for final tests")
    try:
        start = parse_date(raw)
    except (TypeError, ValueError):
        raise ConfigError(f"{SETTING} in config/data.yaml must be a date (YYYY-MM-DD)") from None
    held = [evaluation_config(inst)[1], *(r.get("holdout_last_day") for r in ledger.holdout_releases()),
            *((e.get("holdout") or {}).get("last_day") for e in ledger.evaluations())]
    # a made-up store counts its days, and its tests hold nothing back here
    sealed = [cap, *(parse_date(day) for day in held if day is not None and not isinstance(day, int))]
    if start <= max(sealed):
        raise Refused(f"{SETTING} in config/data.yaml is {start}, inside the days held back for final tests, which run through "
                      f"{max(sealed)} by the settings and the tests on record. Set a later day")
    return start


def since(market: MarketData, start: date) -> tuple[int, MarketData]:
    """(the first bar on or after `start`, a market that begins there and has nothing earlier in it)."""
    first = int(np.searchsorted(market.keys, (start - date(1970, 1, 1)).days))
    return first, MarketData(market.keys[first:], market.calendar, market.symbols,
                             {name: values[first:] for name, values in market.arrays.items()}, market.store_kind)


@dataclass
class Measured:
    """One signal on its new days. `daily` is above 0 on a day that went the way it claimed; it is not kept."""
    first: date
    last: date
    days: np.ndarray             # keys of the days with an outcome
    daily: np.ndarray
    window: int


def recent_past(market: MarketData, spec) -> np.ndarray:
    """The baseline for new days: for each bar the yardstick's averages of the bars up to it, all counting the same. The
    yardstick starts from equal weights and moves them by the outcomes it is given; here it is given none."""
    none, ends = np.full(len(market), np.nan), np.arange(len(market))
    if spec.kind == "forward_volume":
        return daily_volume(market.column(spec.symbol, "volume"), none, ends)
    # downside volatility has the same one, but for a constant factor
    return daily_volatility(_log_returns(market.column(spec.symbol, "close")), none, ends)


def _beyond(x: np.ndarray, base: np.ndarray) -> np.ndarray:
    """What is left of the places of x once those of the baseline, on the same new days, are taken out."""
    x, base = _places(x, x), _places(base, base)
    return x - base * (x @ base) / (base @ base) if (base @ base) > 0 else x


def _signed(outcomes: np.ndarray) -> np.ndarray:
    """Each outcome's sign times the place of its size, 0 to 1."""
    return np.sign(outcomes) * (_places(np.abs(outcomes), np.abs(outcomes)) + 0.5)


def measure(card: Mapping, market: MarketData, values: np.ndarray, start: date) -> Measured | None:
    """The signal on the days from `start` on; None where too few have an outcome yet."""
    first, new = since(market, start)
    if len(new) == 0:
        return None
    spec, now = spec_of(card, new), values[first:]
    if isinstance(spec, GroupSpec):
        outcomes = groups.group_outcomes(new, spec)
        use = groups.usable_days(now, outcomes)
        daily = groups.daily_correlations(now, outcomes)
    else:
        outcomes = outcome_values(new, spec)
        returns = spec.kind in RETURN_KINDS
        base = None if returns else recent_past(market, spec)[first:]
        use = np.flatnonzero(np.isfinite(now) & np.isfinite(outcomes) & (True if base is None else np.isfinite(base)))
        x, y = now[use], outcomes[use]
        seen = values[market.keys <= (parse_date(card["seen_through"]) - date(1970, 1, 1)).days] if returns else x
        seen = seen[np.isfinite(seen)]
        if len(use) < LEAST_DAYS or not len(seen):
            return None
        if returns:
            places = _weights(seen, x) if claim_of(card) == "payoff" else _places(seen, x)
            if places is None:
                return None
            daily = places * _signed(y)
        else:
            daily = _beyond(x, base[use]) * _beyond(y, base[use])
    if len(use) < LEAST_DAYS or not (daily * daily).mean() > 0:
        return None
    day = [date.fromordinal(int(k) + date(1970, 1, 1).toordinal()) for k in (new.keys[0], new.keys[-1])]
    return Measured(day[0], day[1], new.keys[use], direction(card) * daily / math.sqrt((daily * daily).mean()), spec.horizon)


def _error(days: np.ndarray, daily: np.ndarray, window: int, calendar: np.ndarray) -> float | None:
    """Half the 90% range of the mean, from runs of days long enough to hold two outcome windows; None with too few."""
    units = np.searchsorted(calendar, days)
    units, block = units - units[0], max(MIN_BLOCK, 2 * window)
    count = int(units[-1]) + 1
    if count < LEAST_BLOCKS * block:
        return None
    wide = next(w for most, w in WIDER if count // block <= most)
    return wide * math.sqrt(_variance(daily, units, count, block, window)) / len(daily)


def together(members: Sequence[Measured], calendar: np.ndarray) -> tuple[float, float | None]:
    """(the average day of these signals, half its 90% range). Signals move together, so the range comes from the
    days' averages over the signals and not from the number of signals."""
    days = np.unique(np.concatenate([m.days for m in members]))
    total, count = np.zeros(len(days)), np.zeros(len(days))
    for m in members:
        at = np.searchsorted(days, m.days)
        total[at] += m.daily
        count[at] += 1
    # a day counts by the signals it has, so that the first days, with few signals, do not weigh as much as the last
    weighed = total * len(days) / count.sum()
    return float(weighed.mean()), _error(days, weighed, max(m.window for m in members), calendar)


def _one(copies: list[Measured]) -> Measured:
    """Near-copies as one: the average of each day."""
    if len(copies) == 1:
        return copies[0]
    days = np.unique(np.concatenate([m.days for m in copies]))
    daily = np.array([np.mean([m.daily[m.days == d][0] for m in copies if (m.days == d).any()]) for d in days])
    return Measured(min(m.first for m in copies), max(m.last for m in copies), days, daily, max(m.window for m in copies))


@dataclass
class NewDays:
    start: date
    rows: list[dict]             # one a signal, as kept
    groups: list[tuple]          # (name, signals counted once, those on the claimed side, average, half its range)
    failed: dict[str, str]
    waiting: int                 # signals with too few new days
    kept: str = ""


def new_days(inst: Instance, today: date, parallel: int = 1) -> NewDays:
    ledger, storage = Ledger(inst.ledger_dir), open_storage(inst)
    cap, _ = store_cap(inst, storage, STORE)
    start = start_of(inst, ledger, cap)
    cards = [c for c in ledger.signals() if c.get("store") == STORE and c["outcome"].get("horizon") and not c["outcome"].get("window")]
    found: dict[str, Measured] = {}
    failed: dict[str, str] = {}
    calendar = np.empty(0, dtype=np.int64)
    order, computed = [], {}
    if cards and start <= today:
        # on development days only, like the claims it fills in: a place earned on the new days would say nothing about them
        ranked = ranking(inst, STORE, parallel=parallel, new_days=False)
        order, computed = ranked.entries, ranked.values
        whole = [*ranked.unranked, *ranked.not_beyond, *(c for e in ranked.entries for c in e.cards)]
        whole = {c["signal_id"]: c for c in whole}
        cards = [whole.get(c["signal_id"], c) for c in cards]
        for card, market, values, why in recomputed(inst, ledger, cards, today, parallel):
            sid = card["signal_id"]
            if why is not None:
                failed[sid] = "it could not be computed on today's data"       # and never why: the reason may quote a value
                continue
            if not claimed(card):
                failed[sid] = "neither its card nor its own days say which way it goes beyond the baseline"
                continue
            calendar = np.union1d(calendar, market.keys)
            try:
                one = measure(card, market, values, max(start, local_day(card["registered"])))
            except Exception as e:  # noqa: BLE001 - its text may quote a value
                failed[sid] = f"it could not be measured ({type(e).__name__})"
                continue
            if one is not None:
                found[sid] = one
    out = NewDays(start, *_summed(cards, found, order, near_copies(cards, computed), calendar), failed, len(cards) - len(found) - len(failed))
    # a signal without a measurement is kept as such: what an earlier run said of it does not count any more
    without = [{"signal_id": c["signal_id"], "outcome": c["outcome"]["kind"], "days": 0} for c in cards if c["signal_id"] not in found]
    if out.rows or without and ledger.new_days():
        out.kept = ledger.add_new_days([*out.rows, *without])
    return out


def _summed(cards: Sequence[dict], found: dict[str, Measured], order: Sequence[Entry], copies: Sequence[list[dict]], calendar: np.ndarray):
    """`copies`: all cards, near-copies together. Those of `order` are the ranked ones alone."""
    band = {c["signal_id"]: BANDS[min(2, 3 * place // len(order))] for place, e in enumerate(order) for c in e.cards}
    rows = []
    for card in cards:
        if (m := found.get(card["signal_id"])) is not None:
            half, mean = _error(m.days, m.daily, m.window, calendar), float(m.daily.mean())
            rows.append({"signal_id": card["signal_id"], "outcome": card["outcome"]["kind"], "first_day": m.first.isoformat(),
                         "last_day": m.last.isoformat(), "days": len(m.days), "average_day": mean,
                         "range_90": None if half is None else [mean - half, mean + half], "ranked": band.get(card["signal_id"])})

    def once(groups):
        return [(some[0], _one([found[c["signal_id"]] for c in some if c["signal_id"] in found]))
                for some in groups if any(c["signal_id"] in found for c in some)]

    ranks, every = once([e.cards for e in order]), once(copies)
    sets = [(f"ranked {b}", [m for first, m in ranks if band[first["signal_id"]] == b]) for b in BANDS]
    kinds = dict.fromkeys(first["outcome"]["kind"] for first, _ in every)
    sets += [(NAMES.get(k, k), [m for first, m in every if first["outcome"]["kind"] == k]) for k in kinds]
    sets.append(("all", [m for _, m in every]))
    return rows, [(name, len(some), sum(m.daily.mean() > 0 for m in some), *together(some, calendar)) for name, some in sets if some]


# ---------- the page ----------

def _claimed_side(kind: str, days: int) -> float:
    """How often a real signal of the usual strength comes out the way it claims on so many days."""
    return 0.5 * math.erfc(-SIZE_MIDDLE[family(kind)] * math.sqrt(days / YEAR) / math.sqrt(2))


def report(r: NewDays, cards: Mapping[str, dict]) -> Iterator[str]:
    yield (f"Registered signals on new days: from {r.start} on, or from the day a signal was registered if that is later. No "
           "outcome of an earlier day is used.")
    if not r.rows:
        yield (f"No signal has {LEAST_DAYS} days with an outcome yet ({r.waiting} waiting). "
               + (f"Kept as {r.kept}: what earlier runs measured does not count any more." if r.kept else "Nothing was kept."))
    else:
        yield (f"{len(r.rows)} signals measured, {r.waiting} with fewer than {LEAST_DAYS} days so far. An average day is in units of "
               "the signal's own usual day: 0 is luck, above 0 the way it was claimed.")
        yield ""
        yield "By group, near-copies counted once. The ranks are those without any new day"
        for name, count, ahead, mean, half in r.groups:
            said = (f"average day {mean:+.3f}, 90% range {mean - half:+.3f} to {mean + half:+.3f}: "
                    + ("held up" if mean > half else "went the other way" if mean < -half else "cannot be told from luck yet")
                    if half is not None else f"average day {mean:+.3f}, too few days for a range")
            yield f"  {name:<20} {count:4d} signals, {ahead} on the side they claimed (luck: half); {said}"
        if any(family(row["outcome"]) != RETURN for row in r.rows):
            yield ("Volatility, downside volatility and volume are judged beyond a baseline of the recent past with weights that never "
                   "change. The ranking's own baseline learns its weights from earlier outcomes, so it may not be used here. This one "
                   "is easier to beat: a signal that is only another average of the recent past, a shorter one say, can hold up too.")
        yield "A group's range allows for its signals moving together. Many signals over few weeks are still few weeks."
        yield ""
        yield "One by one, for the record only"
        for row in sorted(r.rows, key=lambda row: row["signal_id"]):
            side = "the claimed side" if row["average_day"] > 0 else "the other side"
            yield (f"  {row['signal_id']}  {about(cards[row['signal_id']])}: {row['days']} days, {side}. A real signal of the usual "
                   f"strength is on its side in {_claimed_side(row['outcome'], row['days']):.0%} of such stretches, a lucky one in 50%.")
        yield f"Kept as {r.kept} in the ledger, one row a signal, for the owner only. No confirmation changes; `signals rank` counts it as unseen years."
    if r.failed:
        yield "Not measured:"
        yield from (f"  {sid}: {why}" for sid, why in sorted(r.failed.items()))
