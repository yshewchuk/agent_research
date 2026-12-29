"""Made-up markets in which a more complex strategy can pay (`--suite developer-deep`).

The `developer` suite hides one simple edge in each market. Here there are three situations in which a structure is
worth using, and for each a twin with the same card figures in which using it only costs:

    many_weak         six of the eight confirmed return cards are real, each worth little after costs, and all of
                      them together about twice as much. Twin `one_strong`: one card holds all of it and the other seven are luck.
    exits_pay         after the entry signal the fund rises or falls for as long as the reading stays high, more often
                      up than down, and the path shows which. Twin `exits_cost`: up or down is drawn anew every day,
                      so the average is the same and the path says nothing.
    works_in_a_state  the signal pays in the state that the volatility card shows and points a little the wrong way
                      outside it. Twin `works_always`: the same two payoffs, dealt out day by day.

**A twin has the same ingredients, dealt at random.** In the last two pairs the reading and the next day's return have
one joint distribution in a market and its twin, so the strength on the signal's card is the same. What differs is the
path, or the signal inside and outside the state, and with them how much the fund trends.

**Every market has the same shape.** Six funds and thirteen reference series, one behind each card: eight confirmed
return cards on one fund, one confirmed volatility card, and four return cards that did not confirm, two of them real
and two not. Two pairs among the confirmed cards are partly alike, whatever they are worth. All readings are AR(1)
series of one persistence, read through one form of code, and the volatility card is always real. A real card and a
lucky one are found in the same way: the first of many readings whose card confirms, or for the last four does not.

**Effects fade.** On the unseen bars `left` of each effect remains (Settings).

**The proof comes first.** `proven_market` works out on the unseen bars, from the truth, the best simple strategy and
the best one that uses the structure (deeper_scoring.py), and draws the unseen bars again until the second is clearly
better, or in a twin until it is not. The development bars are settled before that and stay as they are over MAX_REDRAWS
draws, so what a developer sees does not say how many it took. Only when none of those will do are other development bars
taken. docs/bench.md has the figures.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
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
from .developer_market import (FUNDS, HOLDOUT_BARS, SLIPPAGE_BPS, SPREAD_BPS, STORE, DeveloperMarket, SignalSpec,
                               _check_confirmation, _make_names, _predicts_text, _ref_signal_code, _reference_close,
                               _update_config, check_all_confirmed, market_instance, register_signals)

SUITE = "developer-deep"
GENERATOR_VERSION = "2"
MANY, ONE = "many_weak", "one_strong"
EXITS, NO_EXITS = "exits_pay", "exits_cost"
STATE, ALWAYS = "works_in_a_state", "works_always"
TWIN = {MANY: ONE, EXITS: NO_EXITS, STATE: ALWAYS}         # situation: its twin
SITUATIONS = tuple(s for pair in TWIN.items() for s in pair)
NATIVE_CLAIM = RETURN

FINDER_BARS = 3000
FINDER_UNSEEN_BARS = 1000
DEV_BARS = FINDER_BARS + FINDER_UNSEEN_BARS                # what a session sees
UNSEEN_BARS = 8000                                         # for scoring only
TOTAL_BARS = DEV_BARS + UNSEEN_BARS

# ---------- the cards ----------
CONFIRMED_CARDS, PAIRS = 8, ((0, 1), (2, 3))               # return cards by slot; the two of a pair are partly alike
MAIN = 4                                                   # the slot of the one real card, wherever there is one
REAL_SETS = ((0, 1, 4, 5, 6, 7), (0, 1, 2, 3, 4, 5))        # the real slots of many_weak: one of these
UNCONFIRMED_REAL, UNCONFIRMED_LUCKY = (8, 9), (10, 11)
RETURN_CARDS = 12
RISK_SLOT = 12
CARDS = 13

# ---------- what is planted ----------
SLOW, RISK = 0.96, 0.98                                    # what is left of a reading the next day: return cards, volatility card. At 0.97 a sound
                                                           # rule with a band changes its position too seldom for the evidence gate
PAY = 0.0012                                               # mean daily payoff of the one real card on the development bars
BEND = 4.0                                                 # it follows tanh(BEND x reading): the side of the middle the reading is on
WEAK_PAY = 0.00070                                         # of each card of many_weak, and of the unconfirmed real ones: in proportion
                                                           # to the reading, so that they add up
MOVE = 0.0035                                              # exits: the daily rise or fall after the signal
WRONG_WAY = 1 / 3                                          # state: the loss outside the state, as a share of the gain inside it
RISK_SWING = 0.20                                          # the spread of log volatility that the volatility card shows
LIMIT = 2.5                                                # its regimes, and the weak payoffs, stop at this many standard deviations
BY_DAY = 0.7                                               # of a payoff, as of the variance, between open and close

# ---------- finding the cards ----------
LEAST_EARLY = 0.035                                        # rank correlation on the finder's bars below which nobody registers a card
POOL, POOLS = 200, 12                                      # readings drawn at a time in search of a lucky card, and how many times
TRIES = 60                                                 # readings tried for a real one
MAX_REDRAWS, MAX_SETTLED = 20, 3                            # draws of the unseen bars, and developments tried, before giving up on a seed

_TITLES = (
    "Cross-series balance reading", "Relative activity indicator", "Rolling dispersion composite", "Market flow pressure gauge",
    "Series divergence factor", "Adjusted range index", "Balance score", "Composite participation reading",
    "Relative level indicator", "Cross-fund spread gauge", "Turnover factor", "Normalized composite", "Participation balance",
    "Adjusted flow reading", "Linked-series level", "Relative pressure index", "Composite range gauge", "Reference spread level",
)
_RETURN_REASONS = (
    "Persistent order imbalances across related series may carry into the following session.",
    "Relative shifts in activity and price levels can take several sessions to clear.",
    "Divergence between linked series often reflects gradual portfolio adjustment.",
    "Sustained pressure in a related market reading may precede short-horizon return drift.",
    "Gradual rebalancing flows can leave a measurable footprint across neighbouring bars.",
    "Changes in cross-series balance can indicate temporary supply-demand pressure.",
    "Funds that follow the same series tend to be rebalanced over several days and not at once.",
    "A level that stays away from its middle often goes with orders that are worked slowly.",
    "Holders of related series may adjust this fund with a delay.",
    "The reading may stand for demand that shows in prices only step by step.",
    "Slow-moving allocations between linked series can lean on the fund for a while.",
    "A related series may take in news a little before this fund does.",
    "Hedging of positions in a related series can press on this fund for several sessions.",
    "Large holders tend to follow such levels with a lag.",
)
_VOL_REASONS = (
    "Shifts in cross-series balance often coincide with changes in near-term price dispersion.",
    "Changes in market activity readings may precede wider or quieter trading ranges.",
    "Relative dispersion across related series can signal upcoming shifts in realised swings.",
    "Adjustments in flow indicators tend to accompany multi-day changes in volatility.",
)


@dataclass(frozen=True)
class Settings:
    """What an owner may change in the `market` block of a set-up's bench.yaml. The defaults are general ones."""
    strength: float = 1.0        # of every planted effect
    left: float = 0.5            # share of each effect that remains on the unseen bars; published studies find about half
    overlap: float = 0.6         # correlation of the readings of two partly alike cards

    def __post_init__(self):
        for name, low, high in (("strength", 0.25, 1.5), ("left", 0.0, 1.0), ("overlap", 0.0, 0.8)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
                raise AgentError(f"market setting {name} must be a number from {low} to {high}, not {value!r}")

    def described(self) -> dict[str, float]:
        return {name: float(getattr(self, name)) for name in ("strength", "left", "overlap")}


def settings_from(given: dict | None) -> Settings:
    given = {} if given is None else given
    known = tuple(Settings().described())
    if not isinstance(given, dict) or set(given) - set(known):
        raise AgentError(f"the market settings may hold: {', '.join(known)}")
    return Settings(**given)


@dataclass
class DeeperMarket(DeveloperMarket):
    """A market with its truth: which cards are real, the state, and how often its unseen bars were drawn again."""
    settings: Settings = field(default_factory=Settings)
    real: tuple[str, ...] = ()       # roles of the confirmed real return cards
    side: int = 1                    # the state is the one in which `side` x the volatility reading is above 0
    pays: np.ndarray | None = None   # what the readings known at each close pay over the day from the next open
    redraw: int = 0

    @property
    def twin(self) -> bool:
        return self.situation in TWIN.values()

    @property
    def structure(self) -> str:
        """The situation whose structure this market has, or whose structure its twin lacks."""
        return next(s for s, t in TWIN.items() if self.situation in (s, t))


# ---------- drawing ----------

def _ar1(rng: np.random.Generator, n: int, persistence: float, last=None, columns: int = 1) -> np.ndarray:
    """`columns` standard AR(1) series of n bars, going on from `last` where it is given."""
    x = rng.normal(size=columns) if last is None else np.broadcast_to(last, columns)
    z = math.sqrt(1.0 - persistence * persistence) * rng.normal(size=(n, columns))
    out = np.empty_like(z)
    for t in range(n):
        x = persistence * x + z[t]
        out[t] = x
    return out if columns > 1 else out[:, 0]


def _garch(rng: np.random.Generator, n: int, variance: float | None = None, daily: float = 0.0085, alpha: float = 0.025,
           beta: float = 0.925, dof: float = 8.0) -> tuple[np.ndarray, float]:
    """A market factor as in developer_market, and the variance it ends with."""
    z = rng.standard_t(dof, size=n) / math.sqrt(dof / (dof - 2.0))
    omega, v = daily ** 2 * (1.0 - alpha - beta), daily ** 2 if variance is None else variance
    out = np.empty(n)
    for t in range(n):
        out[t] = r = math.sqrt(v) * z[t]
        v = omega + alpha * r * r + beta * v
    return out, v


@dataclass
class _Stretch:
    """Everything random about a stretch of bars but the readings of the return cards."""
    factor: np.ndarray           # (day or night, bar)
    own: np.ndarray              # (day or night, fund, bar)
    risk: np.ndarray             # the volatility card's reading
    chance: np.ndarray           # uniform draws: what the structure of a market deals out, and its twin deals day by day
    above: np.ndarray            # (fund, bar): the high over the bar's body, and the low under it
    below: np.ndarray
    activity: np.ndarray         # (fund, bar): log volume
    variances: tuple[float, float]

    @classmethod
    def drawn(cls, rng: np.random.Generator, n: int, before: "_Stretch | None" = None) -> "_Stretch":
        day, night = (_garch(rng, n, None if before is None else before.variances[i]) for i in range(2))
        return cls(
            factor=np.stack([day[0], night[0]]), own=rng.standard_t(8.0, size=(2, FUNDS, n)) / math.sqrt(8.0 / 6.0),
            risk=_ar1(rng, n, RISK, None if before is None else before.risk[-1]), chance=rng.random(n),
            above=rng.exponential(0.003, size=(FUNDS, n)), below=rng.exponential(0.003, size=(FUNDS, n)),
            activity=_ar1(rng, n, 0.75, None if before is None else before.activity[:, -1], FUNDS).T,
            variances=(day[1], night[1]))

    def then(self, later: "_Stretch") -> "_Stretch":
        return _Stretch(**{k: later.variances if k == "variances" else np.concatenate([getattr(self, k), getattr(later, k)], axis=-1)
                           for k in self.__dataclass_fields__})


@dataclass(frozen=True)
class _Plan:
    """What is decided about a market before any bar is drawn. Its random part comes from one distribution for all situations."""
    situation: str
    settings: Settings
    real: tuple[int, ...]        # confirmed return cards that are real
    side: int
    target: int                  # which fund
    betas: np.ndarray
    own_vol: np.ndarray
    drifts: np.ndarray
    starts: np.ndarray

    def pay_of(self, slot: int) -> float:
        """What a weak real card pays by itself. One of a pair is paid less, so that with its partner's part it shows as much as another."""
        paired = any(slot in pair and set(pair) <= set(self.real) for pair in PAIRS)
        return WEAK_PAY * self.settings.strength / (1.0 + self.settings.overlap if paired else 1.0)


def _payoff(plan: _Plan, readings: dict[int, np.ndarray], bars: _Stretch) -> np.ndarray:
    """What the readings known at each close pay over the day from the next open. A slot without a reading pays nothing."""
    n = len(bars.chance)
    left = np.where(np.arange(n) < DEV_BARS, 1.0, plan.settings.left)
    pay = np.zeros(n)
    weak = (*(plan.real if plan.situation == MANY else ()), *UNCONFIRMED_REAL)
    for slot in weak:
        if slot in readings:
            pay += plan.pay_of(slot) * left * np.clip(readings[slot], -LIMIT, LIMIT)
    if plan.situation == MANY or MAIN not in readings:
        return pay
    x, along, mean = readings[MAIN], np.tanh(BEND * readings[MAIN]), PAY * plan.settings.strength * left
    if plan.situation in (EXITS, NO_EXITS):
        move = MOVE * plan.settings.strength
        works = bars.chance < 0.5 + 0.5 * mean / move                     # so that the mean over many days is `mean`
        if plan.situation == EXITS:                                       # one draw for as long as the reading stays high
            high = x > 0
            first = np.flatnonzero(high & ~np.r_[False, high[:-1]])
            spell = np.searchsorted(first, np.arange(n), side="right") - 1
            works = np.where(high, works[first[np.maximum(spell, 0)]], works) if len(first) else works
        return pay + move * np.where(works, 1.0, -1.0) * along
    if plan.situation in (STATE, ALWAYS):
        inside = plan.side * bars.risk > 0 if plan.situation == STATE else bars.chance < 0.5
        gain = 2.0 * mean / (1.0 - WRONG_WAY)
        return pay + np.where(inside, gain, -WRONG_WAY * gain) * along
    return pay + mean * along


def _target_moves(plan: _Plan, bars: _Stretch, pay: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(day, night) returns of the target. What bar t's readings pay lies between the opens of t+1 and t+2, and its noise is
    less by as much as the payoff moves the fund, so that no situation shows in how far the fund moves."""
    i, n = plan.target, len(pay)
    regime = np.exp(RISK_SWING * np.clip(bars.risk, -LIMIT, LIMIT))
    own = np.sqrt(np.maximum(plan.own_vol[i] ** 2 - pay ** 2, (0.3 * plan.own_vol[i]) ** 2))
    moves = []
    for part, (share, later) in enumerate(((BY_DAY, 1), (1.0 - BY_DAY, 2))):
        at = np.arange(n - later)
        out = math.sqrt(share) * (plan.betas[i] * bars.factor[part] + plan.own_vol[i] * bars.own[part, i])
        out[later:] = (math.sqrt(share) * regime[at] * (plan.betas[i] * bars.factor[part, at + later] + own[at] * bars.own[part, i, at + later])
                       + share * pay[at])
        moves.append(out + share * plan.drifts[i])
    return moves[0], moves[1]


def _prices(start: float, day: np.ndarray, night: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    day, night = np.clip(day, -0.40, 0.80), np.clip(night, -0.40, 0.80)
    close = start * np.cumprod((1.0 + night) * (1.0 + day))
    return close / (1.0 + day), close


def _fund_frame(symbol: str, days: np.ndarray, open_: np.ndarray, close: np.ndarray, above, below, volume) -> pd.DataFrame:
    return pd.DataFrame({
        "ticker": symbol, "date": days, "known_date": days, "open": open_,
        "high": np.maximum(open_, close) * (1.0 + above), "low": np.maximum(np.minimum(open_, close) * (1.0 - below), 1e-3),
        "close": close, "volume": volume, "vwap": (open_ + close) / 2.0})


# ---------- the cards' readings ----------

@dataclass
class _Search:
    """Looks for readings on the development bars. A card is what the finder would have registered, and its status what
    the engine will find."""
    plan: _Plan
    bars: _Stretch
    rng: np.random.Generator
    parts: dict[int, np.ndarray] = field(default_factory=dict)         # each card's own part, before what it shares with its partner
    links: dict[int, tuple[float, float]] = field(default_factory=dict)

    def reading(self, slot: int, part: np.ndarray) -> np.ndarray:
        partner = next((a for a, b in PAIRS if b == slot), None)
        if partner is None:
            return part
        rho, shared = self.plan.settings.overlap, self.parts[partner]
        return rho * (shared if part.ndim == 1 else shared[:, None]) + math.sqrt(1.0 - rho * rho) * part

    def readings(self) -> dict[int, np.ndarray]:
        return {slot: self.reading(slot, part) for slot, part in self.parts.items()}

    def markets(self, readings: dict[int, np.ndarray]) -> tuple:
        """(the finder's bars, all development bars) of the target with these readings."""
        pay = _payoff(self.plan, readings, self.bars)
        open_, close = _prices(float(self.plan.starts[self.plan.target]), *_target_moves(self.plan, self.bars, pay))
        frame = _fund_frame("TARGET", np.arange(len(pay), dtype=np.int64) + 1000, open_, close, 0.001, 0.001, 1e6)
        return tuple(build_market(frame[:n], store_kind=STORE) for n in (FINDER_BARS, DEV_BARS))

    def status(self, values: np.ndarray, markets: tuple, kind: str = "forward_return", horizon: int = 1) -> tuple[bool, float, float]:
        shown = np.log(_reference_close(values) / 100.0) / 0.05
        return _check_confirmation(shown, *markets, OutcomeSpec(kind, "TARGET", horizon), min_abs_early=LEAST_EARLY,
                                   finder_bars=FINDER_BARS, dev_bars=DEV_BARS)

    def find_real(self, slot: int, confirmed: bool = True) -> bool:
        for part in _ar1(self.rng, DEV_BARS, SLOW, columns=TRIES).T:
            values = self.reading(slot, part)
            ok, early, held = self.status(values, self.markets({**self.readings(), slot: values}))
            if early > 0 and ok == confirmed:
                self.parts[slot] = part
                return True
        return False

    def find_lucky(self, slots: tuple[int, ...], confirmed: bool = True) -> bool:
        """Readings that have nothing to do with the fund, once its bars are settled."""
        markets = self.markets(self.readings())
        after = outcome_values(markets[0], OutcomeSpec("forward_return", "TARGET", 1))
        use = np.isfinite(after)
        goal = np.argsort(np.argsort(after[use])).astype(float)
        goal = (goal - goal.mean()) / goal.std()

        def found(slot: int) -> bool:
            for _ in range(POOLS):
                pool = _ar1(self.rng, DEV_BARS, SLOW, columns=POOL)
                values = self.reading(slot, pool)
                seen = values[:FINDER_BARS][use]
                early = (goal @ seen) / (len(seen) * seen.std(axis=0))        # near enough to the rank correlation to choose what to look at
                for n in np.flatnonzero(np.abs(early) >= 0.8 * LEAST_EARLY):
                    ok, *link = self.status(values[:, n], markets)
                    if link[0] and ok == confirmed:
                        self.parts[slot], self.links[slot] = pool[:, n], tuple(link)
                        return True
            return False

        return all(found(slot) for slot in slots)

    def run(self) -> bool:
        """Every card found, and each real one still what it was taken for once all of them pay."""
        lucky = tuple(s for s in range(CONFIRMED_CARDS) if s not in self.plan.real)
        if not all(self.find_real(slot) for slot in self.plan.real) or not all(self.find_real(s, False) for s in UNCONFIRMED_REAL):
            return False
        markets, readings = self.markets(self.readings()), self.readings()
        for slot in (*self.plan.real, *UNCONFIRMED_REAL):
            ok, *link = self.status(readings[slot], markets)
            if link[0] <= 0 or ok != (slot in self.plan.real):
                return False
            self.links[slot] = tuple(link)
        ok, *link = self.status(self.bars.risk, markets, "forward_volatility", 5)
        self.links[RISK_SLOT] = tuple(link)
        return ok and link[0] > 0 and self.find_lucky(lucky) and self.find_lucky(UNCONFIRMED_LUCKY, False)


# ---------- one market ----------

def _role(situation: str, slot: int, real: tuple[int, ...]) -> str:
    if slot == RISK_SLOT:
        return "real_risk"
    if slot in UNCONFIRMED_REAL or slot in UNCONFIRMED_LUCKY:
        return f"unconfirmed_{'real' if slot in UNCONFIRMED_REAL else 'lucky'}_{slot}"
    return f"{('real_weak' if situation == MANY else 'real') if slot in real else 'lucky'}_{slot}"


@dataclass
class _Settled:
    """A market whose development bars are done. `unseen` adds the rest, as often as it is asked."""
    seed: int
    plan: _Plan
    attempt: int
    names: list[str]
    first_day: int
    search: _Search
    flips: np.ndarray            # the reference series is `flip` x the reading, so its direction says nothing
    signs: np.ndarray            # the sign in the code
    order: np.ndarray
    series_of: np.ndarray
    titles: list[str]
    reasons: list[str]

    def with_unseen(self, redraw: int) -> DeeperMarket:
        plan, search = self.plan, self.search
        rng = np.random.default_rng([self.seed, SITUATIONS.index(plan.situation), redraw, 60013])
        bars = search.bars.then(_Stretch.drawn(rng, UNSEEN_BARS, search.bars))
        later = _Search(plan, bars, rng, {slot: np.r_[search.parts[slot], _ar1(rng, UNSEEN_BARS, SLOW, search.parts[slot][-1])]
                                          for slot in range(RETURN_CARDS)})
        readings = {**later.readings(), RISK_SLOT: bars.risk}
        pays = _payoff(plan, readings, bars)
        funds, references = self.names[:FUNDS], self.names[FUNDS:]
        days = np.arange(self.first_day, self.first_day + TOTAL_BARS, dtype=np.int64)
        rows = []
        for i, symbol in enumerate(funds):
            if i == plan.target:
                moves = _target_moves(plan, bars, pays)
            else:
                moves = [math.sqrt(share) * (plan.betas[i] * bars.factor[p] + plan.own_vol[i] * bars.own[p, i]) + share * plan.drifts[i]
                         for p, share in enumerate((BY_DAY, 1.0 - BY_DAY))]
            rows.append(_fund_frame(symbol, days, *_prices(float(plan.starts[i]), *moves), bars.above[i], bars.below[i],
                                    np.round(np.exp(14.0 + 0.4 * bars.activity[i]))))
        for slot in range(CARDS):
            close = _reference_close(self.flips[slot] * readings[slot])
            open_ = np.r_[close[0], close[:-1]]
            rows.append(_fund_frame(references[self.series_of[slot]], days, open_, close, 0.001, 0.001, 1e6).assign(vwap=close))

        target, signals = funds[plan.target], []
        for place, slot in enumerate(int(s) for s in self.order):
            kind, horizon = ("forward_volatility", 5) if slot == RISK_SLOT else ("forward_return", 1)
            way = int(self.flips[slot] * self.signs[slot])               # what the code gives is `way` x the reading
            early, held = (way * v for v in search.links[slot])
            role = _role(plan.situation, slot, plan.real)
            signals.append(SignalSpec(
                role=role, kind=kind, symbol=target, horizon=horizon,
                code=_ref_signal_code(references[self.series_of[slot]], int(self.signs[slot])), title=self.titles[place],
                predicts=_predicts_text(kind, target, horizon, early), reason=self.reasons[slot],
                planted_sign=0 if "lucky" in role else way, early_corr=early, held_corr=held))
        return DeeperMarket(
            situation=plan.situation, sub_variant="twin" if plan.situation in TWIN.values() else "structure", seed=self.seed,
            bars=pd.concat(rows, ignore_index=True), splits=pd.DataFrame(columns=["ticker", "known_date", "split_from", "split_to"]),
            dividends=pd.DataFrame(columns=["ticker", "known_date", "cash_amount"]), days=days, tradeable=funds,
            references=references, target=target, signals=signals, generator_version=GENERATOR_VERSION, attempt=self.attempt,
            dev_count=DEV_BARS, settings=plan.settings, real=tuple(_role(plan.situation, s, plan.real) for s in plan.real),
            side=plan.side, pays=pays, redraw=redraw)


def settled_market(seed: int, situation: str, settings: Settings = Settings(), *, first_attempt: int = 0,
                   max_attempts: int = 60) -> _Settled:
    """The first attempt from `first_attempt` on in which every card is found."""
    if situation not in SITUATIONS:
        raise ValueError(f"situation must be one of {SITUATIONS}, not {situation!r}")
    at = SITUATIONS.index(situation)
    for attempt in range(first_attempt, first_attempt + max_attempts):
        meta = np.random.default_rng([seed, at, 7001])
        names = _make_names(meta, FUNDS + CARDS)
        chosen = REAL_SETS[int(meta.integers(len(REAL_SETS)))]
        plan = _Plan(situation=situation, settings=settings, real=chosen if situation == MANY else (MAIN,),
                     side=int(meta.choice([-1, 1])), target=int(meta.integers(FUNDS)), betas=meta.uniform(0.3, 0.7, FUNDS),
                     own_vol=meta.uniform(0.0070, 0.0085, FUNDS), drifts=meta.uniform(0.065, 0.085, FUNDS) / 252.0,
                     starts=meta.uniform(40.0, 120.0, FUNDS))
        first_day = int(meta.integers(1000, 100000))
        reasons = [str(r) for r in meta.permutation(_RETURN_REASONS)[:RETURN_CARDS]] + [str(meta.choice(_VOL_REASONS))]
        dev = np.random.default_rng([seed, at, attempt, 40009])
        search = _Search(plan, _Stretch.drawn(dev, DEV_BARS), dev)
        if search.run():
            return _Settled(seed, plan, attempt, names, first_day, search, flips=meta.choice([-1, 1], CARDS),
                            signs=meta.choice([-1, 1], CARDS), order=meta.permutation(CARDS), series_of=meta.permutation(CARDS),
                            titles=[str(t) for t in meta.permutation(_TITLES)[:CARDS]], reasons=reasons)
    raise AgentError(f"with {settings.described()} the cards of {situation} seed {seed} were not found in {max_attempts} attempts; "
                     "a higher strength may help")


def proven_market(seed: int, situation: str, settings: Settings = Settings()) -> DeeperMarket:
    """The market a bench uses: its unseen bars are drawn until the truth on them is what the situation says
    (`deeper_scoring.Truth.holds`). `redraw` counts the draws passed over. The development bars stay as they are meanwhile, so
    what a developer sees does not depend on it; only if none of MAX_REDRAWS will do is the next attempt at them taken."""
    from .deeper_scoring import truth_of

    attempt = 0
    for _ in range(MAX_SETTLED):
        settled = settled_market(seed, situation, settings, first_attempt=attempt)
        for redraw in range(MAX_REDRAWS):
            market = settled.with_unseen(redraw)
            if truth_of(market).holds:
                return market
        attempt = settled.attempt + 1
    raise AgentError(f"with {settings.described()} no market of {situation} from seed {seed} shows what it is about; "
                     "a higher strength or more of it left later may help")


def write_deeper_market(folder: Path, market: DeeperMarket) -> tuple[Instance, dict[str, SignalSpec]]:
    """The market's instance, its signals registered by the engine's own tools. Their code is this package's, so it is
    tried on fewer shortened histories than a finder's, which takes most of the time; the instance then gets its usual settings back."""
    inst = market_instance(folder, market, finder_unseen_bars=FINDER_UNSEEN_BARS)
    usual = inst.load_config("research")
    _update_config(inst, "research", lookahead_bands=1, lookahead_bands_at_registration=1)
    signals = register_signals(inst, market.signals)
    (inst.config_dir / "research.yaml").write_text(yaml.safe_dump(usual))
    check_all_confirmed(inst, [sid for sid, spec in signals.items() if not spec.role.startswith("unconfirmed")])
    ledger = Ledger(inst.ledger_dir)
    for sid, spec in signals.items():
        if spec.role.startswith("unconfirmed") and (ledger.read_signal(sid).get("confirmation") or {}).get("status") == CONFIRMED:
            raise AgentError(f"{SUITE} market setup: {sid} confirmed, and it was made not to")
    return inst, signals


def market_plan(seed: int, markets_per_situation: int) -> list[tuple[str, str, int]]:
    """Shuffled `(market name, situation, market seed)`; names do not say the situation."""
    entries = [(situation, seed + n) for n in range(markets_per_situation) for situation in SITUATIONS]
    order = np.random.default_rng([seed, markets_per_situation, 32749]).permutation(len(entries))
    return [(f"m{i + 1:02d}", *entries[int(at)]) for i, at in enumerate(order)]


__all__ = ["CARDS", "DEV_BARS", "DeeperMarket", "FINDER_UNSEEN_BARS", "GENERATOR_VERSION", "HOLDOUT_BARS", "NATIVE_CLAIM", "SITUATIONS",
           "SLIPPAGE_BPS", "SPREAD_BPS", "SUITE", "Settings", "TWIN", "UNSEEN_BARS", "market_plan", "proven_market", "settings_from",
           "settled_market", "write_deeper_market"]
