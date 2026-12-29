"""Are the chances and the expected strengths honest? Asked twice, each time with whole sessions left out of the fit.

On the store's own pairs the truth is unknown. What can be checked is the forecast from the finder's side alone:
of the signals given a 30% chance to hold up on the unseen years, did 30%? (`on_the_store`)

On made-up records the truth is known, so the final chance is checked. Each record has the sessions, the kinds, the
numbers of signals and the unseen years of the store's own, and differs in what is behind them: how many are real,
how strong those are, whether their effect halves after the finder's years, whether the finder's t says anything at
all, and whether the shuffle says anything beyond it: in half of the records it says nothing. (`on_made_up`)

The expected strength is checked in the same two places: its forecast of the unseen yearly result from the finder's side
alone against what came, and on the made-up records the final figure against the true strength (`strengths_on_the_store`,
`on_made_up`). There it is also asked which of the two figures puts the signals in the better order. Both are asked of each
kind by itself too, since one kind that reads too high and one that reads too low make a store that looks right. For the
same reason the kinds lie several-fold apart in every other made-up record.

A chance may be shown as one only when both hold (`why_not`).

It is then right on average over what may lie behind a store, and not in each case. Some hundred signals cannot tell
weak effects from none, so where few signals are real and all of those are weak the high chances are too high, and
where many are real and weak the low ones are too low. `on_made_up` gives those two corners apart, and the records in
which the shuffle says nothing or something, and the list prints them.
"""
from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace

import numpy as np

from ..measure import rank
from .model import HELD_UP, LUCKY_SPREAD, RETURN, Belief, Fit, Pair, family, foretold, steps
from .strength import Forecast, Settings

BANDS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
MOST_OFF = 0.10                  # how far a band of made-up signals may be from what was said
MOST_OFF_A_YEAR = 0.1            # how far a third of them may be from their true strength, on average,
MOST_OFF_SHARE = 0.15            # or this share of it, where that is more
THIRDS, HALVES = 24, 12          # signals of one kind, for them to be checked in thirds, or in halves
LEAST_IN_BAND = 40               # made-up signals, for a band to be judged
LEAST_PAIRS, LEAST_SESSIONS = 30, 10
SIGNALS, LEAST_RECORDS, MOST_RECORDS = 15_000, 60, 200        # made-up signals to aim for, and the records they make
# what is drawn for each made-up record, for returns and for activity apart
REAL_SHARES = (0.1, 0.3, 0.5, 0.7)
FEW_REAL = 0.4
STRENGTHS = {RETURN: (0.3, 0.5, 0.8), "activity": (0.5, 1.0, 2.0)}       # t after one year
SHUFFLE_TELLS = (0.0, 0.0, 0.5, 1.0)     # how many steps higher the shuffle of a real signal lies than that of a lucky one
# in every other record the kinds lie several-fold apart: {mean true strength of a kind's signals: (share real, their strength)}
APART = {0.1: (0.3, 0.33), 0.3: (0.5, 0.6), 1.5: (0.9, 1.67)}
KINDS_APART = {RETURN: (0.1, 0.3), "activity": (0.3, 1.5, 1.5)}
SESSION_SPREAD = 0.7             # sessions differ in how much of what they find is real (log-odds)
FINDER_BAR = 2.0


@dataclass(frozen=True)
class Band:
    """Signals given about the same chance: how many, what was said on average, what came true, and its 90% range."""
    count: int
    said: float
    came: float
    low: float
    high: float


def share_range(hits: float, count: int, z: float = 1.6449) -> tuple[float, float]:
    """Wilson's range for a share."""
    if not count:
        return 0.0, 1.0
    share, wide = hits / count, z * z / count
    middle, half = share + wide / 2, z * math.sqrt(share * (1 - share) / count + wide / (4 * count))
    return max(0.0, (middle - half) / (1 + wide)), min(1.0, (middle + half) / (1 + wide))


def _band(said: np.ndarray, came: np.ndarray, groups: np.ndarray, z: float = 1.6449) -> Band:
    """The range allows for signals of one group (a session, a made-up record) coming true together."""
    count = len(said)
    left = np.array([(came - said)[groups == g].sum() for g in np.unique(groups)])
    together = (left ** 2).sum() / max(((came - said) ** 2).sum(), 1e-12)          # 1 when they do not
    worth = max(1, round(count / max(together, 1.0)))
    low, high = share_range(came.mean() * worth, worth, z)
    return Band(count, float(said.mean()), float(came.mean()), low, high)


def _part(said: np.ndarray, came: np.ndarray, years: np.ndarray, groups: np.ndarray, z: float = 1.6449) -> Band:
    """The average strength that was said and that came, each signal counting by its years. The range allows for the
    signals of one group being off together."""
    off = np.array([((came - said) * years)[groups == g].sum() for g in np.unique(groups)])
    middle, half = float((came * years).sum() / years.sum()), z * math.sqrt((off ** 2).sum()) / years.sum()
    return Band(len(said), float((said * years).sum() / years.sum()), middle, middle - half, middle + half)


def thirds(said: np.ndarray, came: np.ndarray, years: np.ndarray, groups: np.ndarray, z: float = 1.6449, parts: int = 3) -> list[Band]:
    """Three equal parts, from those least to those most expected."""
    return [_part(said[part], came[part], years[part], groups[part], z) for part in np.array_split(np.argsort(said, kind="stable"), parts)]


def in_bands(said: np.ndarray, came: np.ndarray, groups: np.ndarray) -> list[Band]:
    """The signals by the chance they were given, a band for each fifth from 0 to 100%."""
    fifth = np.clip(np.digitize(said, BANDS) - 1, 0, len(BANDS) - 2)
    return [_band(said[fifth == k], came[fifth == k], groups[fifth == k]) for k in np.unique(fifth)]


def bands_text(said: np.ndarray, came: np.ndarray, groups: np.ndarray) -> Iterator[str]:
    yield from map(band_line, in_bands(said, came, groups))


def band_line(b: Band) -> str:
    return f"    said {b.said:4.0%}  came true {b.came:4.0%}  (90% range {b.low:.0%} to {b.high:.0%}, {b.count} signals)"


def on_the_store(fit: Fit, z: float = 1.6449) -> list[Band]:
    """The pairs in three equal parts, from those least to those most expected to be confirmed."""
    use = [i for i, p in enumerate(fit.pairs) if p.later_t is not None and p.teaches]
    if len(use) < 6:
        return []
    said = np.array([fit.held_up(i) for i in use])
    came = np.array([float(fit.pairs[i].later_t >= HELD_UP) for i in use])
    sessions = np.array([fit.pairs[i].session for i in use])
    return [_band(said[part], came[part], sessions[part], z) for part in np.array_split(np.argsort(said, kind="stable"), 3)]


def strengths_on_the_store(forecast: Forecast, z: float = 1.6449, kind: str | None = None) -> list[Band]:
    """The unseen yearly result, forecast from the finder's side alone, in thirds. kind: of these signals alone, in halves
    where they are few, and not at all where they are fewer."""
    use = [i for i, p in enumerate(forecast.pairs) if p.later_t is not None and p.teaches and kind in (None, p.kind)]
    if len(use) < (6 if kind is None else HALVES):
        return []
    pairs = [forecast.pairs[i] for i in use]
    said = np.array([forecast.strength(i, left_out=True, later=False).expected for i in use])
    came, years = np.array([p.later_t / math.sqrt(p.later_years) for p in pairs]), np.array([p.later_years for p in pairs])
    return thirds(said, came, years, np.array([p.session for p in pairs]), z, 2 if kind and len(use) < THIRDS else 3)


def _in_order(figure: np.ndarray, true: np.ndarray) -> float | None:
    """How well a figure puts the signals of one kind in the order of their true strength: a rank correlation, where there
    are at least ten and not all of them alike."""
    return float(np.corrcoef(rank(figure), rank(true))[0, 1]) if len(true) >= 10 and np.ptp(true) > 0 else None


@dataclass(frozen=True)
class Truth:
    """What lies behind one made-up record, for one family of outcomes, or for one kind where the kinds lie apart."""
    share: float
    strength: float
    left: float                  # of the effect on the unseen years
    telling: bool                # whether the finder's t is higher for real signals
    shuffle: float = 0.0         # how many steps higher the shuffle of a real signal lies, at the same finder's t


def kinds_apart(rng, kinds: Sequence[str], truths: dict[str, Truth]) -> dict[str, Truth]:
    """For each kind a mean true strength of its own, which may be several-fold that of another; the rest as in `truths`."""
    return {k: replace(truths[family(k)], share=share, strength=strength, left=1.0)
            for k in kinds for share, strength in [APART[rng.choice(KINDS_APART[family(k)])]]}


def made_up(rng, layout: Sequence[Pair], truths: dict[str, Truth] | None = None, apart: bool = False) -> tuple[list[Pair], np.ndarray, dict]:
    """A record laid out like the store's: (its pairs, the true strength of each in t a year from the unseen years on, 0
    for a lucky one, what lies behind each kind). apart: the kinds differ several-fold."""
    lines, beyond = foretold(layout), steps(layout)        # what this store's shuffles say, handed out again at random
    beyond = {f: beyond[[p.shuffle is not None and family(p.kind) == f for p in layout]] for f in STRENGTHS}
    truths = truths or {f: Truth(rng.choice(REAL_SHARES), rng.choice(s), rng.choice((1.0, 0.5)), rng.random() < 0.6,
                                 rng.choice(SHUFFLE_TELLS) if beyond[f].any() else 0.0) for f, s in STRENGTHS.items()}
    kinds = sorted({p.kind for p in layout})
    truths = kinds_apart(rng, kinds, truths) if apart else {k: truths[family(k)] for k in kinds}
    tilt = {s: rng.normal(0, SESSION_SPREAD) for s in dict.fromkeys(p.session for p in layout)}
    pairs, true = [], []
    for p in layout:
        truth = truths[p.kind]
        is_real = rng.random() < 1 / (1 + math.exp(-math.log(truth.share / (1 - truth.share)) - tilt[p.session]))
        strength = truth.strength * rng.uniform(0.5, 1.5)
        middle = strength * math.sqrt(p.finder_years) if is_real or not truth.telling else 0.0
        finder_t, bar = rng.normal(middle), min(FINDER_BAR, p.finder_t)
        while finder_t < bar:                              # only what passes is registered; this one did with less
            finder_t = rng.normal(middle)
        later_t = (rng.normal(truth.left * strength * math.sqrt(p.later_years)) if is_real
                   else rng.normal(0, LUCKY_SPREAD[family(p.kind)]))
        moved = None
        if p.shuffle is not None:
            start, slope, spread = lines.get(family(p.kind), (0.0, 1.0, 0.0))
            moved = start + slope * finder_t + spread * (rng.choice(beyond[family(p.kind)]) + truth.shuffle * is_real)
        pairs.append(Pair(p.kind, p.session, finder_t, None if p.later_t is None else later_t, p.later_years, moved, p.finder_years,
                          others=p.others, teaches=p.teaches))
        true.append(truth.left * strength * is_real)
    return pairs, np.array(true), truths


def on_made_up(layout: Sequence[Pair], seed: int = 0, records: int | None = None, belief: Belief = Belief(),
               settings: Settings = Settings()) -> dict:
    """{"bands": the final chance against the truth, "records": how many, "corners": [(what lay behind these records,
    their bands)]}, the corners being those where a chance is most off, and where the shuffle tells nothing or something.
    Of the expected strength: "strengths", its thirds against the truth, "strength_corners", "by_kind", the thirds of each
    kind, "inside", how often its range holds the truth, and "order", how well the strength and the chance order the
    signals of a kind. In every other record the kinds lie several-fold apart; "apart" has of these [(mean true strength of
    the kind, its thirds, the share inside, the two orders)]."""
    records = records or max(LEAST_RECORDS, min(MOST_RECORDS, SIGNALS // max(1, len(layout))))
    rng, kinds, rows, order = np.random.default_rng(seed), np.array([p.kind for p in layout]), [], []
    for r in range(records):
        apart = r % 2 == 1
        pairs, true, truths = made_up(rng, layout, apart=apart)
        fit, forecast = Fit(pairs, belief), Forecast(pairs, settings)
        chances = np.array([fit.chance(i, left_out=True) for i in range(len(pairs))])
        expected = [forecast.strength(i, left_out=True) for i in range(len(pairs))]
        strengths = np.array([s.expected for s in expected])
        lies = {k: next(m for m, one in APART.items() if one == (t.share, t.strength)) if apart else 0.0 for k, t in truths.items()}
        for i, p in enumerate(pairs):
            truth = truths[p.kind]
            rows.append((r, chances[i], strengths[i], true[i], expected[i].low <= true[i] <= expected[i].high, lies[p.kind],
                         not apart and truth.strength == STRENGTHS[family(p.kind)][0], truth.share < FEW_REAL, truth.shuffle > 0))
        for k, mean in lies.items():
            both = [_in_order(figure[kinds == k], true[kinds == k]) for figure in (strengths, chances)]
            if both[0] is not None:
                order.append((mean, *both))
    record, chance, strength, true, inside, lies, weak, few, tells = np.array(rows, dtype=float).T
    weak, few, tells, order = weak > 0, few > 0, tells > 0, np.array(order).reshape(-1, 3)

    def bands(use):
        return in_bands(chance[use], 1.0 * (true[use] > 0), record[use])

    def parts(use):
        return thirds(strength[use], true[use], np.ones(int(use.sum())), record[use])

    def orders(use):
        return tuple(map(float, order[use, 1:].mean(0))) if use.any() else (math.nan, math.nan)

    every, all_kinds = np.ones(len(true), dtype=bool), np.tile(kinds, records)
    corners = [("few signals are real and those weakly", weak & few), ("many signals are real but weakly", weak & ~few)]
    if tells.any():
        corners += [("the shuffle says nothing beyond the finder's t", ~tells), ("the shuffle says something beyond it", tells)]
    corners = [(name, use) for name, use in corners if use.sum() >= 3]
    return {"bands": bands(every), "records": records, "corners": [(name, bands(use)) for name, use in corners],
            "strengths": parts(every), "inside": float(inside.mean()), "strength_corners": [(name, parts(use)) for name, use in corners],
            "by_kind": {k: parts(all_kinds == k) for k in np.unique(kinds)}, "order": orders(np.ones(len(order), dtype=bool)),
            "apart": [(mean, parts(lies == mean), float(inside[lies == mean].mean()), orders(order[:, 0] == mean))
                      for mean in APART if (lies == mean).sum() >= 3]}


def about_as_strong(made: dict, strengths: Sequence[float]) -> tuple[float, list[Band]] | None:
    """Of the made-up kinds that lie several-fold apart, those nearest to a kind with these expected strengths: (their mean
    true strength, their thirds)."""
    mean = max(float(np.mean(strengths)), min(APART))
    return min(((m, parts) for m, parts, *_ in made["apart"]), key=lambda one: abs(math.log(one[0] / mean)), default=None)


def why_off(own: list[Band], made: list[Band], alike: tuple[float, list[Band]] | None = None) -> list[str]:
    """What speaks against reading the expected strengths as sizes, in plain words: those of the whole store or of one kind.
    `own` as in `why_not`, `made`: the thirds on the made-up records, `alike`: of those kinds about as strong as this one."""
    def off(bands):
        return any(abs(b.said - b.came) > max(MOST_OFF_A_YEAR, MOST_OFF_SHARE * abs(b.came)) for b in bands)

    reasons, by = [], f"by more than {MOST_OFF_A_YEAR:g} a year and {MOST_OFF_SHARE:.0%}"
    if any(not b.low <= b.said <= b.high for b in own):
        reasons.append("on this store's own signals the forecast of the unseen yearly result was off by more than chance explains")
    if off(made):
        reasons.append(f"on made-up records of this size it was off {by}")
    if alike and off(alike[1]):
        reasons.append(f"in made-up kinds about as strong as this one ({alike[0]:g} a year) it was off {by}")
    return reasons


def why_not(fit: Fit, own: list[Band], made: dict) -> list[str]:
    """What speaks against calling the numbers chances, in plain words; empty when nothing does. `own` comes from
    on_the_store with a range wide enough for three looks at once."""
    pairs = [p for p in fit.pairs if p.later_t is not None and p.teaches]
    sessions, reasons = len({p.session for p in pairs}), []
    if len(pairs) < LEAST_PAIRS or sessions < LEAST_SESSIONS:
        reasons.append(f"only {len(pairs)} signals from {sessions} sessions have an unseen result, near-copies counted once; "
                       f"{LEAST_PAIRS} from {LEAST_SESSIONS} are the least")
    if any(not b.low <= b.said <= b.high for b in own):
        reasons.append("on this store's own signals the forecast of the unseen result was wrong by more than chance explains")
    if any(b.count >= LEAST_IN_BAND and abs(b.said - b.came) > MOST_OFF for b in made["bands"]):
        reasons.append(f"on made-up records of this size a chance was off by more than {MOST_OFF:.0%}")
    return reasons
