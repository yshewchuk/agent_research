"""One realistic made-up market with a mixed ledger (`--suite developer-mixed`).

The `developer` and `developer-deep` suites each ask one clean question at a time. This one puts the pieces together, as
a real record does: 20 return cards and 3 volatility cards on four of six funds, some confirmed and some not, some partly
alike. It says how well a developer does on the whole, and not which ability is missing.

**Kinds of return cards**, dealt among the confirmed ones by set shares:

    steady    pays in proportion to its reading, before and after the cut-off
    fading    the same up to the cut-off; after it what is left halves every `half_life` bars, down to `left`
    state     pays only while a volatility card is on one side, and twice as much there
    lucky     has nothing to do with the fund: the first of many unrelated readings that looks as it should

Every real card has a strength of its own, and most are worth little alone after costs.

**The cards that did not confirm** are what the same finders would leave behind. A real card of the set strength confirms in
some of the cases only (`CONFIRMS`), so for each one that did there are others that did not, and the rest of the unconfirmed
cards is luck (`Settings.unconfirmed_real`). A card's own strength, its reading and its results on both stretches are drawn
together, and the first draw with the status that is due is kept, so among cards of one kind and status they are as they come out.

**In a set share of the markets nothing pays** (`nothing`). There all return cards are luck and no more confirm than
chance gives, at least one. Declining is right there and nowhere else. A volatility card forecasts, but the swings are
small enough that no `lower_risk` strategy gains what the gates ask (docs/bench.md has the figures).

**The bars** have what real ones have and the other suites leave out: calm and wild stretches of months that all funds
share, and slow moves of each fund that no card explains. With slow readings the payoffs of a card, real or lucky, then
hang together over neighbouring days, and chance does better than its nominal 5%.

A real card and a lucky one are found alike, by the engine's own measure of the finder's bars and of the held-back
ones. The unseen bars are drawn once. What each card pays on every bar is kept (`pays`); mixed_scoring.py works out the
best strategies from it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..config import Instance
from ..confirmation import CONFIRMED
from ..gates.claims import RETURN
from ..ledger import Ledger
from ..outcomes import OutcomeSpec, outcome_values
from ..sandbox import build_market
from . import AgentError
from .deeper_market import (_RETURN_REASONS, _TITLES, _VOL_REASONS, BY_DAY, DEV_BARS, FINDER_BARS, FINDER_UNSEEN_BARS, HOLDOUT_BARS,
                            LEAST_EARLY, LIMIT, RISK, SLOW, TOTAL_BARS, UNSEEN_BARS, _ar1, _fund_frame, _garch, _prices)
from .developer_market import (FUNDS, STORE, DeveloperMarket, SignalSpec, _make_names, _predicts_text, _ref_signal_code,
                               _reference_close, _status_of, _update_config, market_instance, register_signals)

SUITE = "developer-mixed"
GENERATOR_VERSION = "4"
PAYS, NOTHING = "something_pays", "nothing_pays"
SITUATIONS = (PAYS, NOTHING)
STEADY, FADING, STATE, LUCKY = KINDS = ("steady", "fading", "state", "lucky")
NATIVE_CLAIM = RETURN

RETURN_CARDS, RISK_CARDS, SIGNAL_FUNDS = 20, 3, 4
CARDS = RETURN_CARDS + RISK_CARDS
PAIRS, OVERLAP = 3, 0.6                    # pairs of partly alike cards, and the correlation of their readings
MOST_CONFIRMED = 10                        # a strategy may read ten signals

PAY = 0.0005                               # mean daily payoff of a card per unit of its reading, times its own strength:
WEAKEST, STRONGEST = 0.5, 1.5              # drawn evenly between these
SWING = 0.15                               # the spread of log volatility that a volatility card shows
WILD = 1.5                                 # how much further the funds move in a wild stretch than in a calm one
CALM_BARS, WILD_BARS = 120, 60             # how long stretches last on average
UNEXPLAINED, UNEXPLAINED_LASTS = 0.0008, 0.95        # spread of the slow daily moves no card explains, and what is left of one the next day
BY_CHANCE = 0.075                           # of lucky cards that a finder would have registered: how many confirm
CONFIRMS = ((0.5, 0.28), (0.7, 0.39), (1.0, 0.56), (1.5, 0.77), (2.0, 0.88))         # and of real ones, by the `strength` set: measured

POOL, POOLS, TRIES = 200, 20, 80           # readings drawn at a time for a lucky card, how many times; and tried for a real one
FUND_ATTEMPTS, DEALS = 60, 12              # developments of one fund, and whole markets, tried before giving up on a seed


@dataclass(frozen=True)
class Settings:
    """What an owner may change in the `market` block of a set-up's bench.yaml. The defaults are general ones: about half of an
    effect is left after discovery, and most tested return signals do not confirm. tests/study_mixed_bench.py (`--part tune`)
    proposes others from the figures of a record."""
    steady: float = 0.25                   # shares of the confirmed return cards; the rest are luck
    fading: float = 0.30
    state: float = 0.15
    confirm: float = 0.35                  # share of the return cards that confirm, and of the volatility cards
    confirm_volatility: float = 0.80
    strength: float = 1.0                  # of every planted return effect
    left: float = 0.25                     # share of a fading effect that is left in the end
    half_life: float = 500                 # bars after the cut-off in which half of what fades is gone
    nothing: float = 0.20                  # share of the markets in which nothing pays after costs

    def __post_init__(self):
        for name, low, high in (("steady", 0, 1), ("fading", 0, 1), ("state", 0, 1), ("confirm", 0.1, MOST_CONFIRMED / RETURN_CARDS),
                                ("confirm_volatility", 0.34, 1), ("strength", 0.5, 2), ("left", 0, 1), ("half_life", 20, 8000), ("nothing", 0, 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
                raise AgentError(f"market setting {name} must be a number from {low:g} to {high:g}, not {value!r}")
        if not 0.1 <= self.real <= 1.0 + 1e-9:
            raise AgentError(f"market settings steady, fading and state must add up to 0.1 to 1, not {self.real:g}; the rest are lucky cards")

    @property
    def real(self) -> float:
        return self.steady + self.fading + self.state

    @property
    def unconfirmed_real(self) -> float:
        """The share of the unconfirmed return cards that is real: as many as real cards of this strength leave behind for those that confirm."""
        rate = float(np.interp(self.strength, *zip(*CONFIRMS)))
        return min(1.0, self.confirm * self.real * (1.0 - rate) / rate / (1.0 - self.confirm))

    def described(self) -> dict[str, float]:
        return {name: float(getattr(self, name)) for name in self.__dataclass_fields__}


def settings_from(given: dict | None) -> Settings:
    given = {} if given is None else given
    known = tuple(Settings.__dataclass_fields__)
    if not isinstance(given, dict) or set(given) - set(known):
        raise AgentError(f"the market settings may hold: {', '.join(known)}")
    return Settings(**given)


# ---------- what is decided before any bar is drawn ----------

@dataclass(frozen=True)
class Card:
    """What is planned for one card. Nothing of it is shown but through the bars."""
    slot: int
    kind: str                              # one of KINDS, or "risk" and "lucky_risk"
    fund: int
    confirmed: bool
    pay: float = 0.0                       # of a real return card, a unit of its reading a day, on average over the states: until the card
                                           # is found, that of the average one
    state: tuple[int, int] | None = None   # (the slot of its volatility card, the side on which it pays)
    partner: int | None = None             # the earlier card that it is partly like

    @property
    def role(self) -> str:
        return f"{'' if self.confirmed else 'unconfirmed_'}{self.kind}_{self.slot}"

    @property
    def real(self) -> bool:
        return self.kind in (STEADY, FADING, STATE)

    @property
    def outcome(self) -> tuple[str, int]:
        return ("forward_volatility", 5) if self.slot >= RETURN_CARDS else ("forward_return", 1)


def _dealt(rng: np.random.Generator, shares: list[float], count: int) -> list[int]:
    """`count` places dealt to the shares, each getting its exact part rounded up or down, right on average."""
    ends = np.cumsum(shares) / np.sum(shares) * count
    return [int(i) for i in np.searchsorted(ends, np.arange(count) + rng.random(), side="right").clip(0, len(shares) - 1)]


def _number(rng: np.random.Generator, share: float, count: int) -> int:
    """share x count, rounded up or down, right on average."""
    return int(math.floor(share * count + rng.random()))


def _cards(rng: np.random.Generator, situation: str, settings: Settings) -> list[Card]:
    if situation == PAYS:
        confirmed = max(1, _number(rng, settings.confirm, RETURN_CARDS))
        each = np.array([settings.steady, settings.fading, settings.state]) / settings.real
        kinds = [KINDS[k] for n, real in ((confirmed, min(1.0, settings.real)), (RETURN_CARDS - confirmed, settings.unconfirmed_real))
                 for k in rng.permutation(_dealt(rng, [*(each * real), 1.0 - real], n))]
    else:
        confirmed = min(MOST_CONFIRMED, max(1, int(rng.binomial(RETURN_CARDS, BY_CHANCE))))
        kinds = [LUCKY] * RETURN_CARDS
    funds = [int(f) for f in rng.permutation(FUNDS)[:SIGNAL_FUNDS]]
    risks = max(1, _number(rng, settings.confirm_volatility, RISK_CARDS))
    cards = [Card(slot, kind, funds[slot % SIGNAL_FUNDS], slot < confirmed) for slot, kind in enumerate(kinds)]
    risky = [int(f) for f in rng.permutation(funds)]
    cards += [Card(RETURN_CARDS + n, "risk" if n < risks else "lucky_risk", risky[n], n < risks) for n in range(RISK_CARDS)]

    alone, pairs = set(range(RETURN_CARDS)), []
    for _ in range(PAIRS):                 # both real or both lucky, so that what is alike does not say what is real
        lucky = rng.random() < kinds.count(LUCKY) / RETURN_CARDS
        may = [(a, b) for a in sorted(alone) for b in sorted(alone) if a < b and cards[a].fund == cards[b].fund and cards[a].real == cards[b].real]
        first = [p for p in may if cards[p[0]].real != lucky] or may
        if first:
            pairs.append(first[int(rng.integers(len(first)))])
            alone -= set(pairs[-1])
    paired = {slot for pair in pairs for slot in pair}
    for slot, card in enumerate(cards[:RETURN_CARDS]):
        risk, side = RETURN_CARDS + int(rng.integers(risks)), int(rng.choice([-1, 1]))
        if card.real:                      # one of a pair is paid less, so that with its partner's part it shows as much as another
            card = replace(card, pay=PAY * settings.strength / (1.0 + OVERLAP if slot in paired else 1.0))
        cards[slot] = replace(card, state=(risk, side) if card.kind == STATE else None, partner=next((a for a, b in pairs if b == slot), None))
    return cards


@dataclass(frozen=True)
class _Plan:
    situation: str
    settings: Settings
    cards: list[Card]
    betas: np.ndarray
    own_vol: np.ndarray
    drifts: np.ndarray
    starts: np.ndarray

    def left(self, n: int) -> np.ndarray:
        """What is left of a fading effect on each bar."""
        after = np.maximum(0, np.arange(n) - DEV_BARS + 1)
        return self.settings.left + (1.0 - self.settings.left) * 0.5 ** (after / self.settings.half_life)

    def pays(self, card: Card, reading: np.ndarray, risks: dict[int, np.ndarray]) -> np.ndarray:
        """What the card's reading at each close pays over the day from the next open."""
        pay = card.pay * np.clip(reading, -LIMIT, LIMIT)
        if card.kind == FADING:
            return pay * self.left(len(reading))
        if card.kind == STATE:
            slot, side = card.state
            return 2.0 * pay * (side * risks[slot][: len(reading)] > 0)
        return pay


# ---------- the bars ----------

def _many(rng: np.random.Generator, n: int, keeps: float, columns: int) -> np.ndarray:
    """(bar, column): many slow readings at once, each like one of `_ar1`, a block of bars at a time, which is far quicker."""
    block = 50
    ago = np.subtract.outer(np.arange(block), np.arange(block))
    passed = np.where(ago >= 0, keeps ** np.maximum(ago, 0), 0.0) * math.sqrt(1.0 - keeps * keeps)
    out = np.matmul(passed, rng.standard_normal((-(-n // block), block, columns)))
    last, fades = rng.standard_normal(columns), keeps ** np.arange(1, block + 1)[:, None]
    for part in out:
        part += fades * last
        last = part[-1].copy()
    return out.reshape(-1, columns)[:n]


def _stretches(rng: np.random.Generator, n: int, wild: bool | None = None) -> np.ndarray:
    """Whether each bar lies in a wild stretch. Both sorts last a random time."""
    now = bool(rng.random() < WILD_BARS / (WILD_BARS + CALM_BARS)) if wild is None else wild
    out, at = np.empty(n, dtype=bool), 0
    while at < n:
        lasts = int(rng.geometric(1.0 / (WILD_BARS if now else CALM_BARS)))
        out[at:at + lasts], at, now = now, at + lasts, not now
    return out


@dataclass
class _Shared:
    """What all funds have in common, and the readings of the volatility cards."""
    factor: np.ndarray                     # (day or night, bar)
    wild: np.ndarray
    risks: dict[int, np.ndarray]
    variances: tuple[float, float]

    @classmethod
    def drawn(cls, rng: np.random.Generator, n: int, before: "_Shared | None" = None) -> "_Shared":
        day, night = (_garch(rng, n, None if before is None else before.variances[i]) for i in range(2))
        wild = _stretches(rng, n, None if before is None else bool(before.wild[-1]))
        risks = {RETURN_CARDS + k: _ar1(rng, n, RISK, None if before is None else before.risks[RETURN_CARDS + k][-1]) for k in range(RISK_CARDS)}
        return cls(np.stack([day[0], night[0]]), wild, risks, (day[1], night[1]))

    def then(self, later: "_Shared") -> "_Shared":
        return _Shared(np.concatenate([self.factor, later.factor], axis=1), np.r_[self.wild, later.wild],
                       {k: np.r_[v, later.risks[k]] for k, v in self.risks.items()}, later.variances)

    def scale(self) -> np.ndarray:
        """How far a fund moves, against its usual: 1 on average over the squares."""
        share = WILD_BARS / (WILD_BARS + CALM_BARS)
        return np.where(self.wild, WILD, 1.0) / math.sqrt(1.0 - share + share * WILD * WILD)


@dataclass
class _Own:
    """Everything random about one fund's bars."""
    own: np.ndarray                        # (day or night, bar)
    slow: np.ndarray                       # the slow moves that no card explains
    above: np.ndarray
    below: np.ndarray
    activity: np.ndarray

    @classmethod
    def drawn(cls, rng: np.random.Generator, n: int, before: "_Own | None" = None) -> "_Own":
        return cls(rng.standard_t(8.0, size=(2, n)) / math.sqrt(8.0 / 6.0),
                   _ar1(rng, n, UNEXPLAINED_LASTS, None if before is None else before.slow[-1]),
                   rng.exponential(0.003, n), rng.exponential(0.003, n), _ar1(rng, n, 0.75, None if before is None else before.activity[-1]))

    def then(self, later: "_Own") -> "_Own":
        return _Own(*(np.concatenate([getattr(self, k), getattr(later, k)], axis=-1) for k in self.__dataclass_fields__))


def _fund_bars(plan: _Plan, i: int, shared: _Shared, own: _Own, pay: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(open, close) of a fund. What bar t's readings pay lies between the opens of t+1 and t+2, and the noise is less by as much
    as it moves the fund, so that it does not show in how far the fund moves."""
    n = len(pay)
    scale = shared.scale()
    risk = next((shared.risks[c.slot] for c in plan.cards if c.kind == "risk" and c.fund == i), None)
    regime = np.ones(n) if risk is None else np.exp(SWING * np.clip(risk, -LIMIT, LIMIT) - SWING * SWING)
    known = pay + UNEXPLAINED * own.slow
    noise = np.sqrt(np.maximum(plan.own_vol[i] ** 2 - known ** 2, (0.3 * plan.own_vol[i]) ** 2))
    moves = []
    for part, (share, later) in enumerate(((BY_DAY, 1), (1.0 - BY_DAY, 2))):
        at = np.arange(n - later)
        out = math.sqrt(share) * scale * (plan.betas[i] * shared.factor[part] + plan.own_vol[i] * own.own[part])
        out[later:] = (math.sqrt(share) * scale[later:] * regime[at] * (plan.betas[i] * shared.factor[part, later:] + noise[at] * own.own[part, later:])
                       + share * known[at])
        moves.append(out + share * plan.drifts[i])
    return _prices(float(plan.starts[i]), *moves)


# ---------- finding the cards of one fund ----------

@dataclass
class _Fund:
    """Looks for the readings of one fund's cards on the development bars. A card is what a finder would have registered, and its
    status what the engine will find."""
    plan: _Plan
    index: int
    shared: _Shared
    own: _Own
    rng: np.random.Generator
    parts: dict[int, np.ndarray] = field(default_factory=dict)         # each card's own part, before what it shares with its partner
    links: dict[int, tuple[float, float]] = field(default_factory=dict)

    @property
    def cards(self) -> list[Card]:
        return [c for c in self.plan.cards if c.fund == self.index]

    def reading(self, card: Card, part: np.ndarray) -> np.ndarray:
        if card.partner is None:
            return part
        shared = self.reading(self.plan.cards[card.partner], self.parts[card.partner])
        return OVERLAP * (shared if part.ndim == 1 else shared[:, None]) + math.sqrt(1.0 - OVERLAP * OVERLAP) * part

    def readings(self) -> dict[int, np.ndarray]:
        return {slot: self.reading(self.plan.cards[slot], part) for slot, part in self.parts.items()}

    def pays(self, readings: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
        return {s: self.plan.pays(self.plan.cards[s], r, self.shared.risks) for s, r in readings.items() if self.plan.cards[s].real}

    def markets(self, readings: dict[int, np.ndarray]) -> tuple:
        """(the finder's bars, all development bars) of the fund with these readings."""
        pay = sum(self.pays(readings).values(), np.zeros(DEV_BARS))
        open_, close = _fund_bars(self.plan, self.index, self.shared, self.own, pay)
        frame = _fund_frame("TARGET", np.arange(DEV_BARS, dtype=np.int64) + 1000, open_, close, 0.001, 0.001, 1e6)
        return tuple(build_market(frame[:n], store_kind=STORE) for n in (FINDER_BARS, DEV_BARS))

    def link(self, card: Card, values: np.ndarray, markets: tuple) -> tuple[float, float] | None:
        """The card's correlations on the finder's bars and on the held-back ones, or None when it comes out otherwise than planned. A
        volatility card can confirm by what it adds to the baseline while its plain correlation points the other way: it will not do as a
        confirmed card, and as another it will not do either."""
        kind, horizon = card.outcome
        shown = np.log(_reference_close(values) / 100.0) / 0.05
        confirmed, agrees, *link = _status_of(shown, *markets, OutcomeSpec(kind, "TARGET", horizon), min_abs_early=LEAST_EARLY,
                                              finder_bars=FINDER_BARS, dev_bars=DEV_BARS)
        return tuple(link) if link[0] and (confirmed and agrees if card.confirmed else not confirmed) else None

    def find_real(self, card: Card) -> bool:
        """A strength of its own and a reading, drawn together until the card has the status that is due."""
        for part in _many(self.rng, DEV_BARS, SLOW, TRIES).T:
            values = self.reading(card, part)
            self.plan.cards[card.slot] = replace(card, pay=card.pay * self.rng.uniform(WEAKEST, STRONGEST))
            link = self.link(card, values, self.markets({**self.readings(), card.slot: values}))
            if link and link[0] > 0:
                self.parts[card.slot] = part
                return True
        return False

    def find_lucky(self, cards: list[Card]) -> bool:
        """Readings that have nothing to do with the fund, once its bars are settled."""
        markets = self.markets(self.readings())
        for card in cards:
            kind, horizon = card.outcome
            after = outcome_values(markets[0], OutcomeSpec(kind, "TARGET", horizon))
            use = np.isfinite(after)
            goal = np.argsort(np.argsort(after[use])).astype(float)
            goal = (goal - goal.mean()) / goal.std()
            if not self._first_that_fits(card, markets, goal, use):
                return False
        return True

    def _first_that_fits(self, card: Card, markets: tuple, goal: np.ndarray, use: np.ndarray) -> bool:
        for _ in range(POOLS):
            pool = _many(self.rng, DEV_BARS, SLOW if card.slot < RETURN_CARDS else RISK, POOL)
            values = self.reading(card, pool)
            seen = values[:FINDER_BARS][use]
            early = (goal @ seen) / (len(seen) * seen.std(axis=0))            # near enough to the rank correlation to choose what to look at
            for n in np.flatnonzero(np.abs(early) >= 0.8 * LEAST_EARLY):
                if link := self.link(card, values[:, n], markets):
                    self.parts[card.slot], self.links[card.slot] = pool[:, n], link
                    return True
        return False

    def run(self) -> bool:
        """Every card found, and each real one still what it was taken for once all of them pay."""
        real = [c for c in self.cards if c.real]
        if not all(self.find_real(c) for c in real):
            return False
        markets, readings = self.markets(self.readings()), self.readings()
        for card in (*real, *(c for c in self.cards if c.kind == "risk")):
            link = self.link(card, readings[card.slot] if card.real else self.shared.risks[card.slot], markets)
            if not link or link[0] <= 0:
                return False
            self.links[card.slot] = link
        return self.find_lucky([c for c in self.cards if c.kind in (LUCKY, "lucky_risk")])


# ---------- one market ----------

@dataclass
class MixedMarket(DeveloperMarket):
    """A market with its truth: what is planned for each card, and what it pays on every bar."""
    settings: Settings = field(default_factory=Settings)
    cards: dict[str, Card] = field(default_factory=dict)              # by role
    pays: dict[str, np.ndarray] = field(default_factory=dict)         # by role, of the real return cards
    left: np.ndarray | None = None                                    # what is left of a fading effect on each bar
    scale: np.ndarray | None = None                                   # how far the funds move on each bar, calm or wild

    def fund_of(self, role: str) -> str:
        return self.tradeable[self.cards[role].fund]


@dataclass
class Settled:
    """A market whose development bars are done."""
    seed: int
    deal: int
    plan: _Plan
    shared: _Shared
    funds: dict[int, _Fund]                # those with signals
    others: dict[int, _Own]

    def specs(self, names: list[str], meta: np.random.Generator) -> tuple[list[SignalSpec], np.ndarray, np.ndarray]:
        """The cards as they are registered, in random order; which reference series each reads; and the sign of each series."""
        flips, signs = (meta.choice([-1, 1], CARDS) for _ in range(2))        # so that the direction of a series or a card says nothing
        series_of, order = meta.permutation(CARDS), meta.permutation(CARDS)
        titles = [str(t) for t in meta.permutation(_all_titles())[:CARDS]]
        reasons = [str(r) for r in meta.permutation(_RETURN_REASONS)] * 2
        specs = []
        for place, slot in enumerate(int(s) for s in order):
            card, (kind, horizon) = self.plan.cards[slot], self.plan.cards[slot].outcome
            way, symbol = int(flips[slot] * signs[slot]), names[card.fund]
            early, held = (way * v for v in self.funds[card.fund].links[slot])
            specs.append(SignalSpec(
                role=card.role, kind=kind, symbol=symbol, horizon=horizon, code=_ref_signal_code(names[FUNDS + series_of[slot]], int(signs[slot])),
                title=titles[place], predicts=_predicts_text(kind, symbol, horizon, early),
                reason=reasons[slot] if slot < RETURN_CARDS else str(_VOL_REASONS[(slot + self.seed) % len(_VOL_REASONS)]),
                planted_sign=0 if "lucky" in card.kind else way, early_corr=early, held_corr=held))
        return specs, series_of, flips

    def with_unseen(self) -> MixedMarket:
        plan, seed = self.plan, [self.seed, SITUATIONS.index(self.plan.situation), self.deal]
        meta = np.random.default_rng([*seed, 7001])
        names, first_day = _make_names(meta, FUNDS + CARDS), int(meta.integers(1000, 100000))
        shared = self.shared.then(_Shared.drawn(np.random.default_rng([*seed, 60013]), UNSEEN_BARS, self.shared))
        readings, pays, owns = {**shared.risks}, {}, {}
        for i in range(FUNDS):
            rng = np.random.default_rng([*seed, 60013, 1 + i])
            before = self.funds[i].own if i in self.funds else self.others[i]
            owns[i] = before.then(_Own.drawn(rng, UNSEEN_BARS, before))
            if i in self.funds:
                fund = self.funds[i]
                later = _Fund(plan, i, shared, owns[i], rng, {
                    s: np.r_[part, _ar1(rng, UNSEEN_BARS, SLOW if s < RETURN_CARDS else RISK, part[-1])] for s, part in fund.parts.items()})
                readings |= later.readings()
                pays |= later.pays(later.readings())
        days = np.arange(first_day, first_day + TOTAL_BARS, dtype=np.int64)
        rows = []
        for i in range(FUNDS):
            pay = sum((p for s, p in pays.items() if plan.cards[s].fund == i), np.zeros(TOTAL_BARS))
            rows.append(_fund_frame(names[i], days, *_fund_bars(plan, i, shared, owns[i], pay), owns[i].above, owns[i].below,
                                    np.round(np.exp(14.0 + 0.4 * owns[i].activity))))
        specs, series_of, flips = self.specs(names, meta)
        for slot in range(CARDS):
            close = _reference_close(flips[slot] * readings[slot])
            rows.append(_fund_frame(names[FUNDS + series_of[slot]], days, np.r_[close[0], close[:-1]], close, 0.001, 0.001, 1e6).assign(vwap=close))
        return MixedMarket(
            situation=plan.situation, sub_variant="mixed", seed=self.seed, bars=pd.concat(rows, ignore_index=True),
            splits=pd.DataFrame(columns=["ticker", "known_date", "split_from", "split_to"]),
            dividends=pd.DataFrame(columns=["ticker", "known_date", "cash_amount"]), days=days, tradeable=names[:FUNDS],
            references=names[FUNDS:], target=names[plan.cards[0].fund], signals=specs, generator_version=GENERATOR_VERSION, attempt=self.deal,
            dev_count=DEV_BARS, settings=plan.settings, cards={c.role: c for c in plan.cards},
            pays={plan.cards[s].role: p for s, p in pays.items()}, left=plan.left(TOTAL_BARS), scale=shared.scale())


def _all_titles() -> list[str]:
    """Neutral titles, as many as there are cards."""
    more = ("Lagged series composite", "Smoothed balance gauge", "Reference pressure reading", "Linked activity factor", "Level divergence index",
            "Cross-market flow composite", "Relative dispersion level")
    return [*_TITLES, *more]


def settled_market(seed: int, situation: str, settings: Settings = Settings(), *, deal: int = 0) -> Settled | None:
    """The market with its development bars done, or None when one of its funds gave up."""
    if situation not in SITUATIONS:
        raise ValueError(f"situation must be one of {SITUATIONS}, not {situation!r}")
    base = [seed, SITUATIONS.index(situation), deal]
    rng = np.random.default_rng([*base, 5003])
    plan = _Plan(situation, settings, _cards(rng, situation, settings), betas=rng.uniform(0.3, 0.7, FUNDS), own_vol=rng.uniform(0.0070, 0.0085, FUNDS),
                 drifts=rng.uniform(0.065, 0.085, FUNDS) / 252.0, starts=rng.uniform(40.0, 120.0, FUNDS))
    shared = _Shared.drawn(np.random.default_rng([*base, 40009]), DEV_BARS)
    with_signals, funds, others = {c.fund for c in plan.cards}, {}, {}
    for i in range(FUNDS):
        for attempt in range(FUND_ATTEMPTS):
            own_rng = np.random.default_rng([*base, 40009, 1 + i, attempt])
            own = _Own.drawn(own_rng, DEV_BARS)
            if i not in with_signals:
                others[i] = own
                break
            fund = _Fund(replace(plan, cards=list(plan.cards)), i, shared, own, own_rng)
            if fund.run():
                funds[i], plan = fund, fund.plan
                break
        else:
            return None
    return Settled(seed, deal, plan, shared, funds, others)


def proven_market(seed: int, situation: str, settings: Settings = Settings()) -> tuple[Settled, MixedMarket]:
    """The first deal whose cards are all found and whose truth on the unseen bars is what the situation says (`mixed_scoring.Truth.holds`)."""
    from .mixed_scoring import truth_of

    for deal in range(DEALS):
        settled = settled_market(seed, situation, settings, deal=deal)
        if settled is not None and truth_of(market := settled.with_unseen()).holds:
            return settled, market
    raise AgentError(f"with {settings.described()} no market from seed {seed} came out as {situation} in {DEALS} deals; a higher strength, more "
                     "real cards or slower fading may help")


def mixed_market(seed: int, situation: str, settings: Settings = Settings()) -> MixedMarket:
    """The market a bench uses."""
    return proven_market(seed, situation, settings)[1]


def write_mixed_market(folder: Path, market: MixedMarket) -> tuple[Instance, dict[str, SignalSpec]]:
    """The market's instance, its signals registered by the engine's own tools. As in deeper_market.py, their code is tried on
    fewer shortened histories than a finder's, and the instance then gets its usual settings back."""
    inst = market_instance(folder, market, finder_unseen_bars=FINDER_UNSEEN_BARS)
    usual = inst.load_config("research")
    _update_config(inst, "research", lookahead_bands=1, lookahead_bands_at_registration=1)
    signals = register_signals(inst, market.signals)
    (inst.config_dir / "research.yaml").write_text(yaml.safe_dump(usual))
    ledger = Ledger(inst.ledger_dir)
    for sid, spec in signals.items():
        status = (ledger.read_signal(sid).get("confirmation") or {}).get("status")
        if (status == CONFIRMED) != market.cards[spec.role].confirmed:
            raise AgentError(f"{SUITE} market setup: {sid} came out {status}, and it was made not to")
    return inst, signals


def market_plan(seed: int, markets: int, settings: Settings = Settings()) -> list[tuple[str, str, int]]:
    """`(market name, situation, market seed)`. Of any markets in a row the set share, rounded up or down, are those in which nothing
    pays. A name says nothing about it."""
    def before(n: int) -> int:
        return math.floor(n * settings.nothing + 0.5)
    return [(f"m{n + 1:02d}", NOTHING if before(seed + n + 1) > before(seed + n) else PAYS, seed + n) for n in range(markets)]


__all__ = ["CARDS", "Card", "DEV_BARS", "FADING", "FINDER_UNSEEN_BARS", "GENERATOR_VERSION", "HOLDOUT_BARS", "KINDS", "LUCKY", "MixedMarket", "NATIVE_CLAIM",
           "NOTHING", "PAYS", "RETURN_CARDS", "RISK_CARDS", "SITUATIONS", "STATE", "STEADY", "SUITE", "Settings", "Settled", "UNSEEN_BARS", "market_plan",
           "mixed_market", "proven_market", "settings_from", "settled_market", "write_mixed_market"]
