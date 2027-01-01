"""What each signal's card says, which cards are near-copies, and what a signal adds to others on its target.

The chance rests on two numbers from the card, the result on the finder's years and the one on the unseen years, each
divided by its standard error, and on the shuffle of the finder's years where the signal's values are there (shuffle.py).
Dividing by the standard error weighs a result by the data behind it. All three read the same thing (`_statistic`):

    returns, groups        what decides the card's confirmation (engine/confirmation.py)
    volatility, volume     what is left beyond the baseline. The plain correlation is mostly that things go on as they
                           were: a copy of the baseline has a very high one

A card of the second sort is read from the judgment in force (`judgment`: rule 3 of engine/heldback.py, at registration or
at the latest re-check): the finder's result beyond today's baseline, and on the unseen years what is left with the whole
recent past taken out. A card without one is read by its measurements beyond the baseline, on both sides. That is a kinder
figure (`kinder`): a signal that only restates the past can still add a little to it. A card without even that is never
read by its plain correlation. The figure is worked out from the stored code on the card's own days (`development_values`),
or the signal is set apart (`not_beyond`).

A signal whose idea came from the web may have been picked with the years of the test in view. The days on or before the date
of its idea (`idea`, engine/sources.py) then count as searched and not as unseen (`split`, and `entry`, where both the owner's
list and a session's strengths get it from). A card has one result for its whole stretch. Where the source had seen part of
that, some of the luck it picked is still in the rest: the rest counts for the signal and teaches the store nothing
(`Pair.teaches`). The deduction that the confirmation makes for such a source is not read here.

Two signals are near-copies when their results share most of their luck. A result is a sum, over the days, of the
signal's place times the outcome's place, so two results move together by about

    (correlation of the two signals) x (correlation of the two outcomes)

Above SAME_LUCK they count as one piece of evidence, with the average of their numbers: the same formula at 5 and at
10 days, or on two funds that move as one. The same formula on two unlike funds is two pieces.
"""
from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .. import groups
from ..config import Instance
from ..confirmation import claim_of, judged_beyond, judged_by
from ..ledger import Ledger, LedgerError
from ..measure import measure_signal, partial_spearman, rank
from ..outcomes import GroupSpec, baseline_values, group_of, outcome_values, stored_outcome
from ..runner import RunnerError
from ..runs import RunError, held_names, rebuilt
from ..sandbox import later
from ..sessions import sessions_between
from ..stock_groups import GroupError
from ..storage import Unreachable
from ..tools.kept_values import KeptValues
from ..util import parse_date
from .model import RETURN, Pair, family
from .shuffle import strength
from .strength import Strength

YEAR = 252
SAME_LUCK = 0.7
LEAST_DAYS = 60                  # in common, before two signals are compared
MOST_ABOVE = 20                  # signals a signal's own part is set against, the highest ranked first
STANDARD_ERRORS = 1.6449         # from the middle of a 90% range to its end
SAME_RESULT = 0.01               # how far a recomputed plain correlation may be from the card's
SAME_T = 0.25                    # and the recomputed result, in its standard errors, for the shuffle to be the card's


@dataclass(frozen=True)
class Result:
    """A card's result on one stretch, above 0 where it goes the way that was claimed. `first` and `last`: the days it runs
    through, where they are known."""
    t: float
    years: float
    first: str | None = field(default=None, compare=False)
    last: str | None = field(default=None, compare=False)


@dataclass
class Values:
    """A signal recomputed on development data: one row a day, and a column a fund where it ranks a group. The day
    labels are the market's; nothing after the card's own last day is kept."""
    labels: list
    x: np.ndarray
    y: np.ndarray
    base: np.ndarray | None = None       # the baseline, for outcomes that are judged beyond it
    shuffle: float | None = None         # how the signal's result on the finder's days stands among moved ones (shuffle.py)


@dataclass
class Entry:
    """One piece of evidence: a signal, or near-copies together. `cards` starts with the first registered."""
    cards: list[dict]
    pair: Pair
    finder: Result
    later: Result | None         # all it has shown on days the finder never saw
    new_years: float = 0.0       # of those, the part on new days
    seen_by_source: float = 0.0  # years of the test that a web source can have seen: they are among the finder's
    strength: Strength | None = None
    chance: float = math.nan
    adds: dict = field(default_factory=dict)

    @property
    def signal_id(self) -> str:
        return self.cards[0]["signal_id"]


def _number(value) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def _t(result, span) -> float | None:
    result = _number(result)
    if result is None or not isinstance(span, (list, tuple)) or len(span) != 2 or None in map(_number, span):
        return None
    error = (span[1] - span[0]) / (2 * STANDARD_ERRORS)
    return result / error if error > 0 else None


def beyond_baseline(card: Mapping) -> bool:
    """Whether this kind of outcome is judged by what is left beyond the baseline."""
    return family(card["outcome"]["kind"]) != RETURN


def _statistic(card: Mapping, measured) -> tuple:
    """(result, its 90% range) of what the card claims, among these measurements."""
    if not isinstance(measured, Mapping):
        return None, None
    if beyond_baseline(card):
        measured, name = measured.get("baseline") or {}, "partial_rank_correlation"
    elif claim_of(card) == "payoff":
        measured, name = measured.get("high_low") or {}, "mean_difference"
    else:
        name = "rank_correlation"
    return measured.get(name), measured.get(f"{name}_range_90")


def judgment(card: Mapping) -> Mapping | None:
    """For volatility and volume: what the card's status in force rests on (rule 3), or None where there is no such
    judgment or it is unavailable."""
    block = judged_by(card) if beyond_baseline(card) and judged_beyond(card) else None
    return block if block and _number(block.get("finder_result")) and _t(block.get("result_less_lean"), block.get("range_90")) is not None else None


def kinder(card: Mapping) -> bool:
    """Whether a signal of volatility or volume is read by the figure that may be too high, for want of a judgment."""
    return beyond_baseline(card) and judgment(card) is None


def _finders(card: Mapping) -> tuple:
    """(the finder's result, a 90% range that gives its error). A judgment holds the result without a range, so the
    error is that of the card's own measurement."""
    result, span = _statistic(card, card.get("measurements"))
    block = judgment(card)
    return (block["finder_result"] if block else result), span


def _years(measured: Mapping) -> float:
    return (measured.get("usable_sessions") or measured.get("usable_bars") or 0) / YEAR


def _unseen(card: Mapping) -> Mapping | None:
    """The measurements on the unseen years."""
    unseen = card.get("unseen")
    measured = unseen.get("measurements") if isinstance(unseen, Mapping) else None
    return measured if isinstance(measured, Mapping) else None


def not_beyond(card: Mapping) -> bool:
    """Whether a card of volatility or volume lacks its result beyond the baseline, on either stretch it was
    measured on."""
    if not beyond_baseline(card):
        return False
    later = _unseen(card) if judgment(card) is None else None
    return _t(*_finders(card)) is None or later is not None and _t(*_statistic(card, later)) is None


def results(card: Mapping) -> tuple[Result, Result | None] | None:
    """(the finder's result, the unseen one or None), or None for a card whose own result has no range."""
    finder = _t(*_finders(card))
    if not finder:
        return None
    measured, after = _unseen(card), None
    if measured is not None:
        judged = judgment(card) if beyond_baseline(card) else judged_by(card)
        t = _t(judged.get("result_less_lean"), judged.get("range_90")) if judged is not None else _t(*_statistic(card, measured))
        if t is not None and _years(measured) > 0:
            after = Result(math.copysign(1.0, finder) * t, _years(measured), *(card["unseen"].get(day) for day in ("first_day", "last_day")))
    return Result(abs(finder), _years(card["measurements"])), after


def new_results(rows: Sequence[Mapping]) -> dict[str, Result]:
    """What `new-days` has kept for each signal, from the last time it was run: each run measures all days from the
    signal's start on, so the earlier ones are in it. A row without a range, or of a signal that could not be measured,
    says nothing, and takes away what an earlier run said: that may rest on days which do not count any more."""
    out = {}
    for row in rows:
        out.pop(row["signal_id"], None)
        t, years = _t(row.get("average_day"), row.get("range_90")), row.get("days", 0) / YEAR
        if t is not None and years > 0:
            out[row["signal_id"]] = Result(t, years, row.get("first_day"), row.get("last_day"))
    return out


def running_total(*parts: Result | None) -> Result | None:
    """Stretches of days as one: what each adds up to (t x root of its years), over all their years."""
    parts = [p for p in parts if p is not None]
    if not parts:
        return None
    years = sum(p.years for p in parts)
    return Result(sum(p.t * math.sqrt(p.years) for p in parts) / math.sqrt(years), years)


def split(card: Mapping, part: Result | None) -> tuple[Result | None, Result | None]:
    """(what the web source of the card's idea can have seen of a stretch, the rest): each with its share of the trading
    days, and so of the years and of what they add up to. A card does not say on which days its result came about. All of
    the stretch is the rest where the idea has no such source, and none of it where its days are not known."""
    idea = card.get("idea")
    if part is None or not idea:
        return None, part
    if not (isinstance(part.first, str) and isinstance(part.last, str)) or idea["date"] >= part.last:
        return part, None
    if idea["date"] < part.first:
        return None, part
    first, date, last = map(parse_date, (part.first, idea["date"], part.last))
    seen = len(sessions_between(first, date)) / max(1, len(sessions_between(first, last)))
    return tuple(Result(part.t * math.sqrt(share), part.years * share) if share > 0 else None for share in (seen, 1 - seen))


def claimed(card: Mapping) -> bool:
    """Whether the card says which way its signal goes, beyond the baseline for volatility and volume."""
    return _number(_finders(card)[0]) is not None


def direction(card: Mapping) -> float:
    """1 where higher values are claimed to come before higher outcomes, else -1: beyond the baseline for volatility
    and volume."""
    return math.copysign(1.0, _finders(card)[0])


# ---------- the signals' values ----------

def _day(label):
    return parse_date(label) if isinstance(label, str) else label


def _last_day(card: Mapping):
    unseen = card.get("unseen")
    return _day((unseen.get("last_day") if isinstance(unseen, Mapping) else None) or card["seen_through"])


def same_data(ledger: Ledger, cards: Sequence[dict]) -> tuple[list[tuple[dict, list[dict]]], dict[str, str]]:
    """The cards in groups whose runs had the same funds, series and look-ahead bands (the days on which a stock group's
    series is cut), each with one such run's record; and the cards whose run has no record."""
    found, missing, records = {}, {}, {}
    for card in cards:
        run = card.get("run")
        if run not in records:
            try:
                records[run] = ledger.read_run(run)
            except LedgerError:
                records[run] = None
        record = records[run]
        if record is None:
            missing[card["signal_id"]] = "the record of the run that registered it is missing"
            continue
        series = tuple(held_names(record))
        bands = ((record.get("measured_with") or {}).get("settings") or {}).get("lookahead_bands")
        key = tuple(record.get("tickers") or ()), series, record["store"], bands
        found.setdefault(key, (record, []))[1].append(card)
    return list(found.values()), missing


def recomputed(inst: Instance, ledger: Ledger, cards: Sequence[dict], cap, parallel: int = 1, kept: bool = False) -> Iterator[tuple]:
    """(card, its market, its values, None) for each card, its stored code run once on the store's days through
    `cap`; or (card, None, None, why not). `kept`: use the values that sessions on the same data have kept
    (engine/tools/kept_values.py). The working copies are deleted as it goes."""
    together, missing = same_data(ledger, cards)
    cap = cap if isinstance(cap, int) else cap.isoformat()              # as a session's record has it
    for card in cards:
        if card["signal_id"] in missing:
            yield card, None, None, missing[card["signal_id"]]
    for record, some in together:
        with rebuilt(inst, dict(record, cap=cap, unseen_through=None), ledger) as ctx:
            market, known = ctx.market, KeptValues(ctx) if kept else None

            def one(card):
                try:
                    code, group = ledger.read_code(card["code_sha256"]), group_of(card.get("outcome"))
                    if known is not None:
                        values = known.known(card, group, code, (len(market), len(group)) if group else (len(market),))
                        if values is not None:
                            return card, market, values, None
                    run = ctx.runner.run("signal", code, ctx.signal_data(card, ctx.whole_data), tag="owner", group=group)
                except (GroupError, LedgerError, RunnerError, RunError, Unreachable) as e:
                    return card, None, None, str(e)
                if not run.ok:
                    return card, None, None, "its stored code does not run to the end on this data"
                return card, market, np.asarray(run.arrays["signal"], dtype=np.float64), None

            with ThreadPoolExecutor(max(1, parallel)) as pool:
                yield from pool.map(one, some)


def spec_of(card: Mapping, market):
    """The card's outcome as it was measured."""
    return stored_outcome(card, market.symbols, card["outcome"].get("horizon") or 1)


def development_values(inst: Instance, ledger: Ledger, cards: Sequence[dict], cap, parallel: int = 1,
                       ) -> tuple[dict[str, Values], dict[str, dict], dict[str, str]]:
    """({signal: its values and outcomes on development data}, {signal: its card with the results beyond the baseline
    that it lacked}, {signal: why it could not be recomputed}). The cards on record stay as they are."""
    found, filled, failed = {}, {}, {}
    for card, market, x, why in recomputed(inst, ledger, cards, cap, parallel, kept=True):
        try:
            if why is None:
                spec = spec_of(card, market)
                y = groups.group_outcomes(market, spec) if isinstance(spec, GroupSpec) else outcome_values(market, spec)
                base = baseline_values(market, spec) if beyond_baseline(card) else None
                labels, ends = market.labels(), _ends(market, spec)
                keep = _through(labels, _last_day(card))
                found[card["signal_id"]] = Values(labels[:keep], x[:keep], np.where(ends < keep, y.T, np.nan).T[:keep],
                                                  None if base is None else base[:keep])
                if not_beyond(card):
                    card = filled[card["signal_id"]] = _filled(card, market, x, y, base, ends, spec.horizon)
                own = _through(labels, _day(card["seen_through"]))
                found[card["signal_id"]].shuffle = shuffled(card, x[:own], np.where(ends < own, y.T, np.nan).T[:own],
                                                            None if base is None else base[:own], spec.horizon)
        except ValueError as e:
            why = str(e)
        if why is not None:
            failed[card["signal_id"]] = why
    return found, filled, failed


def shuffled(card: Mapping, x: np.ndarray, y: np.ndarray, base: np.ndarray | None, horizon: int) -> float | None:
    """The strength of the shuffle on the finder's days, above 0 on the side the card claims. None with too few days, or
    where the card's own result does not come out again."""
    result, span = _statistic(card, card.get("measurements"))
    t, found = _t(result, span), strength(x, y, base, horizon, claim_of(card) == "payoff")
    if not t or found is None or abs(found[0] - result) > SAME_T * abs(result / t):
        return None
    return direction(card) * found[1]


def _through(labels: list, last) -> int:
    """How many of the market's bars there are through this day."""
    return sum(_day(label) <= last for label in labels)


def _filled(card: dict, market, x: np.ndarray, y: np.ndarray, base: np.ndarray, ends: np.ndarray, horizon: int) -> dict:
    """The card with the engine's measurement beyond the baseline on each stretch that lacks it, on the days the card
    was measured on: outcomes end within the stretch. A stretch whose plain result does not come out as the card has
    it is left without."""
    card = deepcopy(card)
    labels = market.labels()
    own = _through(labels, _day(card["seen_through"]))
    for measured, start, stop in ((card["measurements"], 0, own), (_unseen(card), own, _through(labels, _last_day(card)))):
        if measured is None or _t(*_statistic(card, measured)) is not None:
            continue
        days = slice(start, stop)
        again = measure_signal(x[days], np.where(ends < stop, y, np.nan)[days], base[days], labels[days], market.calendar, horizon)
        plain, recorded = again["rank_correlation"], _number(measured.get("rank_correlation"))
        if plain is not None and recorded is not None and abs(plain - recorded) <= SAME_RESULT:
            measured["baseline"] = again["baseline"]
    return card


def _ends(market, spec) -> np.ndarray:
    """The last bar each bar's outcome reads."""
    return np.arange(len(market)) + spec.horizon + (0 if family(spec.kind) == "activity" else 1)


# ---------- near-copies ----------

def _places(rows: list[tuple[list, np.ndarray]]) -> np.ndarray:
    """Each series' ranks, centred and scaled to a mean square of 1, on one common line of days; NaN where missing."""
    days = {label: i for i, label in enumerate(sorted({label for labels, _ in rows for label in labels}))}
    out = np.full((len(rows), len(days)), np.nan)
    for row, (labels, values) in zip(out, rows):
        have = np.isfinite(values)
        if have.sum() < LEAST_DAYS:
            continue
        r = rank(values[have])
        if r.std() > 0:
            row[np.array([days[label] for label in labels])[have]] = (r - r.mean()) / r.std()
    return out


def _together(places: np.ndarray) -> np.ndarray:
    """The correlation of each two rows over the days both have; 0 with too few of them."""
    have = np.isfinite(places).astype(float)
    z, days = np.where(have > 0, places, 0.0), have @ have.T
    sums = z @ have.T                                      # of the first row, over the days it shares with the second
    with np.errstate(invalid="ignore", divide="ignore"):
        squares = (z * z) @ have.T - sums ** 2 / days
        squares = np.where(squares > 1e-9 * days, squares, np.nan)           # a row that stands still on those days
        r = (z @ z.T - sums * sums.T / days) / np.sqrt(squares * squares.T)
    return np.where((days >= LEAST_DAYS) & np.isfinite(r), r, 0.0)


def _beyond(v: Values) -> tuple[np.ndarray, np.ndarray]:
    """The signal and its outcome as their result reads them: for volatility and volume what is left of their ranks
    once the baseline's are taken out."""
    if v.base is None:
        return v.x, v.y
    use, out = np.isfinite(v.x) & np.isfinite(v.y) & np.isfinite(v.base), np.full((2, len(v.x)), np.nan)
    if use.any():
        taken = later.design(int(use.sum()), [v.base[use]])
        for row, whole in zip(out, (v.x, v.y)):
            if (left := later.left_over(rank(whole[use]), taken)) is not None:
                row[use] = left
    return out[0], out[1]


def _shared_luck(cards: list[dict], values: dict[str, Values]) -> np.ndarray:
    """For each two signals of a kind, how much of their results' luck is the same: 0 to 1."""
    if group_of(cards[0].get("outcome")) is None:
        found = [(values[c["signal_id"]].labels, *_beyond(values[c["signal_id"]])) for c in cards]
        signals, outcomes = (_together(_places([(v[0], v[side]) for v in found])) for side in (1, 2))
        return np.abs(signals * outcomes)
    out = np.eye(len(cards))
    for i, a in enumerate(cards):
        for j, b in enumerate(cards[:i]):
            va, vb = values[a["signal_id"]], values[b["signal_id"]]
            n, (ha, hb) = min(len(va.labels), len(vb.labels)), sorted(c["outcome"]["horizon"] for c in (a, b))
            alike = 0.0
            if va.labels[:n] == vb.labels[:n]:
                alike = groups.similarity(va.x[:n], group_of(a["outcome"]), vb.x[:n], group_of(b["outcome"]))[1] or 0.0
            out[i, j] = out[j, i] = abs(alike) * math.sqrt(ha / hb)          # sums over ha and hb days share this much
    return out


def near_copies(cards: Sequence[dict], values: dict[str, Values]) -> list[list[dict]]:
    """The cards in groups that count as one piece of evidence, first registered first. A card that could not be
    recomputed stands with the signal it was registered as a duplicate of, if any."""
    of = {c["signal_id"]: c["signal_id"] for c in cards}

    def head(sid):
        while of[sid] != sid:
            sid = of[sid]
        return sid

    def join(a, b):
        first, second = sorted((head(a), head(b)))
        of[second] = first

    for card in cards:
        if card.get("duplicate_of") in of:
            join(card["signal_id"], card["duplicate_of"])
    by_sort: dict = {}
    for card in cards:
        if card["signal_id"] in values:
            kind = card["outcome"]["kind"]
            by_sort.setdefault((family(kind), group_of(card["outcome"]) is None), []).append(card)
    for some in by_sort.values():
        for i, j in zip(*np.nonzero(np.triu(_shared_luck(some, values) > SAME_LUCK, 1))):
            join(some[i]["signal_id"], some[j]["signal_id"])
    out: dict = {}
    for card in sorted(cards, key=lambda c: c["signal_id"]):
        out.setdefault(head(card["signal_id"]), []).append(card)
    return list(out.values())


def entry(cards: list[dict], values: Mapping[str, Values] | None = None, new: Mapping[str, Result] | None = None) -> Entry | None:
    """Near-copies as one piece of evidence: the average of their results, so that none is picked. None when no card
    has a result with a range. `new`: what they have shown on new days. What a web source can have seen of the unseen and
    the new days goes to the finder's side."""
    finders, after, moved, since, by_source, teaches = [], [], [], [], [], True
    for card in cards:
        if (found := results(card)) is None:
            continue
        own, held = found
        (seen, held), (seen_new, new_days) = split(card, held), split(card, (new or {}).get(card["signal_id"]))
        source, shuffle = running_total(seen, seen_new), getattr((values or {}).get(card["signal_id"]), "shuffle", None)
        finders.append(running_total(own, source) if source else own)
        if shuffle is not None:                     # it was made on the finder's days, so for the others their t stands in
            moved.append(running_total(Result(shuffle, own.years), source).t if source else shuffle)
        teaches = teaches and not (seen and held)              # of new days it can have seen one at most, that of the registration
        if (total := running_total(held, new_days)) is not None:
            after.append(total)
        since.append(new_days.years if new_days else 0.0)
        by_source.append(source.years if source else 0.0)
    if not finders:
        return None
    finder = Result(*(float(np.mean(v)) for v in zip(*((r.t, r.years) for r in finders))))
    unseen = Result(*(float(np.mean(v)) for v in zip(*((r.t, r.years) for r in after)))) if after else None
    session, *others = dict.fromkeys(str(c.get("run")) for c in cards)
    pair = Pair(cards[0]["outcome"]["kind"], session, finder.t, unseen and unseen.t, unseen.years if unseen else 0.0,
                float(np.mean(moved)) if moved else None, finder.years, others=tuple(others), teaches=teaches)
    return Entry(cards, pair, finder, unseen, float(np.mean(since)), float(np.mean(by_source)))


# ---------- what a signal adds ----------

def target(card: Mapping) -> tuple:
    """What a signal is about: the kind of outcome and the funds, at any horizon."""
    o = card["outcome"]
    return o["kind"], *(o.get("symbols") or [s for s in (o.get("symbol"), o.get("symbol_b")) if s])


def add_to_those_above(ranked: Sequence[Entry], values: dict[str, Values]) -> None:
    """Give each entry `adds`: {"above": how many on its target rank higher, "alone": its correlation with its outcome
    the way it was claimed, "beside": what is left of that once those above are taken out, "new": the share of its own
    movement they do not explain}. For volatility and volume the baseline is taken out of all three first. On all
    development days, the finder's and the unseen ones, since this is about how signals overlap and not about whether
    an effect is real."""
    above: dict[tuple, list[str]] = {}
    for e in ranked:
        card, higher = e.cards[0], above.setdefault(target(e.cards[0]), [])
        mine = values.get(e.signal_id)
        if mine is not None:
            others = [values[sid] for sid in higher if sid in values][:MOST_ABOVE]
            e.adds = {"above": len(higher), **_adds(mine, others, direction(card), group_of(card["outcome"]))}
        higher.append(e.signal_id)


def _adds(mine: Values, others: list[Values], way: float, group) -> dict:
    controls = [_on(mine, o) for o in others]
    if group is not None:
        alone = groups.daily_correlations(mine.x, mine.y)
        left = groups.remainder(mine.x, mine.y, controls) if controls else alone          # nothing above to take out
        return {"alone": way * float(alone.mean()) if len(alone) else None,
                "beside": None if left is None or not len(left) else way * float(left.mean())}
    use = np.isfinite(mine.x) & np.isfinite(mine.y) & (True if mine.base is None else np.isfinite(mine.base))
    x, y, given = mine.x[use], mine.y[use], [] if mine.base is None else [mine.base[use]]
    if not len(x):
        return {"alone": None, "beside": None}
    # a day on which a signal above says nothing stands at its middle
    controls = [np.where(np.isfinite(c), c, np.nanmedian(c)) for c in (c[use] for c in controls) if np.isfinite(c).any()]
    alone, beside = partial_spearman(x, y, given), partial_spearman(x, y, given + controls)
    ranks = rank(x)
    own, left = (later.left_over(ranks, later.design(len(x), c)) for c in (given, given + controls))
    return {"alone": None if alone is None else way * alone, "beside": None if beside is None else way * beside,
            "new": 0.0 if own is None or left is None else float(left.var() / own.var())}


def _on(mine: Values, other: Values) -> np.ndarray:
    """The other signal's values on this one's days."""
    days = {label: i for i, label in enumerate(other.labels)}
    out = np.full(mine.x.shape, np.nan)
    at = [(i, days[label]) for i, label in enumerate(mine.labels) if label in days]
    if at:
        here, there = map(list, zip(*at))
        out[here] = other.x[there]
    return out
