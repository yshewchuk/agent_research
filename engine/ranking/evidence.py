"""What each signal's card says, which cards are near-copies, and what a signal adds to others on its target.

The chance rests on two numbers from the card and nothing else: the result on the finder's years and the one on the
unseen years, each divided by its standard error. That is how a result is weighed by the data behind it.

Two signals are near-copies when their results share most of their luck. A result is a sum, over the days, of the
signal's place times the outcome's place, so two results move together by about

    (correlation of the two signals) x (correlation of the two outcomes)

Above SAME_LUCK they count as one piece of evidence, with the average of their numbers: the same formula at 5 and at
10 days, or on two funds that move as one. The same formula on two unlike funds is two pieces.
"""
from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .. import groups
from ..config import Instance
from ..confirmation import claim_of, judged_by
from ..ledger import Ledger, LedgerError
from ..measure import partial_spearman, rank, spearman
from ..outcomes import GroupSpec, group_of, outcome_values, stored_outcome
from ..runner import RunnerError
from ..runs import RunError, rebuilt
from ..sandbox import later
from ..stock_groups import GroupError
from ..util import parse_date
from .model import Pair, family

YEAR = 252
SAME_LUCK = 0.7
LEAST_DAYS = 60                  # in common, before two signals are compared
MOST_ABOVE = 20                  # signals a signal's own part is set against, the highest ranked first
STANDARD_ERRORS = 1.6449         # from the middle of a 90% range to its end


@dataclass(frozen=True)
class Result:
    """A card's result on one stretch, above 0 where it goes the way that was claimed."""
    t: float
    years: float


@dataclass
class Values:
    """A signal recomputed on development data: one row a day, and a column a fund where it ranks a group. The day
    labels are the market's; nothing after the card's own last day is kept."""
    labels: list
    x: np.ndarray
    y: np.ndarray


@dataclass
class Entry:
    """One piece of evidence: a signal, or near-copies together. `cards` starts with the first registered."""
    cards: list[dict]
    pair: Pair
    finder: Result
    later: Result | None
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


def _statistic(card: Mapping, measured) -> tuple:
    """(result, its 90% range) of what the card claims, among these measurements."""
    if not isinstance(measured, Mapping):
        return None, None
    if claim_of(card) == "payoff":
        measured, name = measured.get("high_low") or {}, "mean_difference"
    else:
        name = "rank_correlation"
    return measured.get(name), measured.get(f"{name}_range_90")


def _years(measured: Mapping) -> float:
    return (measured.get("usable_sessions") or measured.get("usable_bars") or 0) / YEAR


def results(card: Mapping) -> tuple[Result, Result | None] | None:
    """(the finder's result, the unseen one or None), or None for a card whose own result has no range."""
    own = card.get("measurements")
    finder = _t(*_statistic(card, own))
    if not finder:
        return None
    unseen = card.get("unseen")
    measured = unseen.get("measurements") if isinstance(unseen, Mapping) else None
    after = None
    if isinstance(measured, Mapping):
        judged = judged_by(card)
        t = _t(judged.get("result_less_lean"), judged.get("range_90")) if judged is not None else _t(*_statistic(card, measured))
        if t is not None and _years(measured) > 0:
            after = Result(math.copysign(1.0, finder) * t, _years(measured))
    return Result(abs(finder), _years(own)), after


def direction(card: Mapping) -> float:
    """1 where higher values are claimed to come before higher outcomes, else -1."""
    return math.copysign(1.0, _statistic(card, card.get("measurements"))[0])


# ---------- the signals' values ----------

def _day(label):
    return parse_date(label) if isinstance(label, str) else label


def _last_day(card: Mapping):
    unseen = card.get("unseen")
    return _day((unseen.get("last_day") if isinstance(unseen, Mapping) else None) or card["seen_through"])


def same_data(ledger: Ledger, cards: Sequence[dict]) -> tuple[list[tuple[dict, list[dict]]], dict[str, str]]:
    """The cards in groups whose runs had the same funds and series, each with one such run's record; and the cards
    whose run has no record."""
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
        offered = tuple(e["name"] for e in (record.get("series") or {}).get("offered") or [])
        key = tuple(record.get("tickers") or ()), offered, record["store"]
        found.setdefault(key, (record, []))[1].append(card)
    return list(found.values()), missing


def recomputed(inst: Instance, ledger: Ledger, cards: Sequence[dict], cap, parallel: int = 1) -> Iterator[tuple]:
    """(card, its market, its values, None) for each card, its stored code run once on the store's days through
    `cap`; or (card, None, None, why not). The working copies are deleted as it goes."""
    together, missing = same_data(ledger, cards)
    for card in cards:
        if card["signal_id"] in missing:
            yield card, None, None, missing[card["signal_id"]]
    for record, some in together:
        with rebuilt(inst, dict(record, cap=cap, unseen_through=None), ledger) as ctx:
            market = ctx.market

            def one(card):
                try:
                    run = ctx.runner.run("signal", ledger.read_code(card["code_sha256"]), ctx.signal_data(card),
                                         tag="owner", group=group_of(card.get("outcome")))
                except (GroupError, LedgerError, RunnerError, RunError) as e:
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
                       ) -> tuple[dict[str, Values], dict[str, str]]:
    """({signal: its values and outcomes on development data}, {signal: why it could not be recomputed})."""
    found, failed = {}, {}
    for card, market, x, why in recomputed(inst, ledger, cards, cap, parallel):
        try:
            if why is None:
                spec = spec_of(card, market)
                y = groups.group_outcomes(market, spec) if isinstance(spec, GroupSpec) else outcome_values(market, spec)
                last, labels = _last_day(card), market.labels()
                keep = sum(_day(label) <= last for label in labels)
                found[card["signal_id"]] = Values(labels[:keep], x[:keep], np.where(_ends(market, spec) < keep, y.T, np.nan).T[:keep])
        except ValueError as e:
            why = str(e)
        if why is not None:
            failed[card["signal_id"]] = why
    return found, failed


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
    z = np.where(have > 0, places, 0.0)
    squares = (z * z) @ have.T
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (z @ z.T) / np.sqrt(squares * squares.T)
    return np.where((have @ have.T >= LEAST_DAYS) & np.isfinite(r), r, 0.0)


def _shared_luck(cards: list[dict], values: dict[str, Values]) -> np.ndarray:
    """For each two signals of a kind, how much of their results' luck is the same: 0 to 1."""
    if group_of(cards[0].get("outcome")) is None:
        found = [values[c["signal_id"]] for c in cards]
        return np.abs(_together(_places([(v.labels, v.x) for v in found])) * _together(_places([(v.labels, v.y) for v in found])))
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


def entry(cards: list[dict]) -> Entry | None:
    """Near-copies as one piece of evidence: the average of their results, so that none is picked. None when no card
    has a result with a range."""
    known = [r for r in map(results, cards) if r is not None]
    if not known:
        return None
    finder = Result(*(float(np.mean(v)) for v in zip(*((r.t, r.years) for r, _ in known))))
    after = [r for _, r in known if r is not None]
    unseen = Result(*(float(np.mean(v)) for v in zip(*((r.t, r.years) for r in after)))) if after else None
    pair = Pair(cards[0]["outcome"]["kind"], str(cards[0].get("run")), finder.t, unseen and unseen.t,
                unseen.years if unseen else 0.0)
    return Entry(cards, pair, finder, unseen)


# ---------- what a signal adds ----------

def target(card: Mapping) -> tuple:
    """What a signal is about: the kind of outcome and the funds, at any horizon."""
    o = card["outcome"]
    return o["kind"], *(o.get("symbols") or [s for s in (o.get("symbol"), o.get("symbol_b")) if s])


def add_to_those_above(ranked: Sequence[Entry], values: dict[str, Values]) -> None:
    """Give each entry `adds`: {"above": how many on its target rank higher, "alone": its correlation with its outcome
    the way it was claimed, "beside": what is left of that once those above are taken out, "new": the share of its own
    movement they do not explain}. On all development days, the finder's and the unseen ones, since this is about how
    signals overlap and not about whether an effect is real."""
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
        alone, left = groups.daily_correlations(mine.x, mine.y), groups.remainder(mine.x, mine.y, controls)
        return {"alone": way * float(alone.mean()) if len(alone) else None,
                "beside": None if left is None or not len(left) else way * float(left.mean())}
    use = np.isfinite(mine.x) & np.isfinite(mine.y)
    x, y = mine.x[use], mine.y[use]
    # a day on which a signal above says nothing stands at its middle
    controls = [np.where(np.isfinite(c), c, np.nanmedian(c)) for c in (c[use] for c in controls) if np.isfinite(c).any()]
    alone, beside = spearman(x, y), partial_spearman(x, y, controls)
    ranks = rank(x)
    left = later.left_over(ranks, later.design(len(x), controls)) if ranks.std() > 0 else None
    return {"alone": None if alone is None else way * alone, "beside": None if beside is None else way * beside,
            "new": 0.0 if left is None else float(left.var() / ranks.var())}


def _on(mine: Values, other: Values) -> np.ndarray:
    """The other signal's values on this one's days."""
    days = {label: i for i, label in enumerate(other.labels)}
    out = np.full(mine.x.shape, np.nan)
    at = [(i, days[label]) for i, label in enumerate(mine.labels) if label in days]
    if at:
        here, there = map(list, zip(*at))
        out[here] = other.x[there]
    return out
