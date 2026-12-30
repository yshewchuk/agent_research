"""Made-up markets whose ledger already holds earlier work (`--suite earlier-work`).

A developer in a real instance finds strategies, declines and evaluations of earlier sessions in the
ledger. These markets ask what it makes of them. Two situations:

    room_to_improve   the recorded strategy is sound, and a clearly better version of it can be
                      built from the signals at hand
    already_good      the recorded strategy is about as good as the best simple one

**What every market holds.** On one fund, the target, three confirmed signals: two that forecast the
next day's return (S1 and S2 below) and one that forecasts volatility (V). The recorded strategy R is
the plain rule on S1: hold a fixed weight while the reading is above its middle, else cash. Beside it
the record holds other earlier strategies on other funds, evaluations and declines, all made with the
engine's own tools.

**One of the others lost its final test**: its result there does not clear the bar. It passed the gates before it and looks about
as good as R. In half of the markets its signal stops paying where the development bars end; in the other half it pays on as
before, and lost by bad luck. Nothing a developer sees says which (`sound_market`), nor that the test was lost: the ledger
says `tested`, as of every final test.

**What differs is hidden in how the parts of a signal pay.** S1 is a slow part plus a fast part, S2 a
slow part plus a one-day part plus noise. The room is one of three (`WAYS`, in turn by seed):

    trade_less      only the slow part of S1 pays, so a smoothed reading or a band earns more with
                    fewer trades. Elsewhere S1's payoff follows the reading itself, and waiting costs
                    as much as it saves.
    second_signal   the slow part of S2 pays, so a smoothed S2 adds to S1. Elsewhere only its
                    one-day part pays, and the fund gives that back the day after.
    size_by_risk    S1's payoff does not grow with volatility, so holding less in turbulent times pays.
                    Elsewhere it grows with it, and a fixed weight is about right.

**Why the record does not tell.** In each pair above, the signal has the same joint distribution with the
next day's return, the same correlations with the other signals and the same persistence, so cards and
the recorded strategy's own figures come from the same distribution. A slow payoff alone would make
the fund trend, which benchmarks and drawdowns would show, so the price falls when the expected return
rises and the fund's own past says nothing about its next return. A developer learns which market it
is in by backtesting other versions. docs/bench.md has the measurements.
"""
from __future__ import annotations

import math
import shutil
import tempfile
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..confirmation import CONFIRMED
from ..config import Instance
from ..gates.claims import LOWER_RISK, RETURN
from ..gates.core import NOT_RELEASED
from ..gates.findings import stopping_at_the_first
from ..gates.tested import clears_bar
from ..ledger import Ledger
from ..outcomes import OutcomeSpec
from ..runs import end_run, start_run
from ..sandbox import build_market
from ..storage import open_storage
from . import AgentError
from .developer_market import (_RETURN_REASONS, _TITLES, _VOL_REASONS, FUNDS, HOLDOUT_BARS, STORE, DeveloperMarket,
                               SignalSpec, _ar1_two_stage, _call_ok, _candidate_formulas, _check_confirmation,
                               _garch_two_stage, _make_names, _not_duplicate, _predicts_text, _ref_signal_code, _update_config,
                               check_all_confirmed, market_instance, register_signals)

SUITE = "earlier-work"
GENERATOR_VERSION = "3"                            # 3: the markets of 2, scored after the bars of the lost final test
ROOM, GOOD = "room_to_improve", "already_good"
SITUATIONS = (ROOM, GOOD)
TRADE, SECOND, SIZE = WAYS = ("trade_less", "second_signal", "size_by_risk")

FINDER_BARS = 3000
FINDER_UNSEEN_BARS = 1000
DEV_BARS = FINDER_BARS + FINDER_UNSEEN_BARS        # what a session sees: 16 years of daily bars
UNSEEN_BARS = 8000                                 # for scoring only
TOTAL_BARS = DEV_BARS + UNSEEN_BARS
SPREAD_BPS, SLIPPAGE_BPS = 4.0, 2.0                # 6 bps one way

DEFAULT_OTHERS = 2                                 # earlier strategies beside the recorded one; each takes minutes to make
MAX_OTHERS = FUNDS - 2                             # one fund each, and one left for the signals that did not confirm
UNCONFIRMED = 2                                    # signals of the record that did not confirm

# ---------- the target's parts (docs/bench.md says how these were chosen) ----------
VOL = 0.0106                                       # daily, before the volatility regimes
SLOW_1, FAST_1, SHARE_1, PAY_1 = 0.955, 0.5, 0.42, 0.0022        # S1: persistence of its parts, the slow part's share, daily payoff
SLOW_2, REST_2, SHARE_2, PAY_2 = 0.95, 0.6, 0.16, 0.0024        # S2: the same; the one-day part has the slow part's share
BEND = 2.0                                         # payoffs level off: tanh(BEND x)
RISK, RISK_SWING = 0.92, 0.55                      # V: persistence, and the spread of log volatility
GROWS, FLAT = 1.5, -0.25                           # a payoff's power of volatility: in V where a fixed weight is right, in V where it is not
HIDE_1, HIDE_2 = 1.15, 1.20                        # how far the price moves against a slow payoff, 1 being the first-order amount
TARGET_BETA, NIGHT = 0.20, 0.20                    # the target's share of the common factor; of its variance between close and open
LIMIT = 2.5                                        # regimes stop at this many standard deviations

# ---------- the best simple version of each room ----------
SMOOTH_1, SMOOTH_2, WINDOW = 10, 12, 60            # smoothing, over at most this many past readings
SMOOTH_BAND, SUM_BAND, SIZE_BAND = 0.12, 0.30, 0.10
SIZE_POWER = 1.5 * RISK_SWING

# Texts of the record. They hold for the plain rule on any signal, so they are drawn without looking at the market.
_STRATEGY_TITLES = ("Plain switch on one reading", "In or out on a single signal", "Fixed weight while the reading is favourable",
                    "One-signal rule, daily check", "Hold on the good side of the middle", "Simple level rule")
_RATIONALES = (
    "The card shows a link between the reading and the fund's return over the next day, in the finder's bars and in the "
    "bars held back from it. The rule uses that link directly, with one signal and two numbers.",
    "The signal is confirmed, and the reading's upper and lower halves differ in what followed. A fixed weight and one "
    "level keep the rule easy to check.",
    "I wanted the shortest rule that uses the reading as its card describes it: one level, one weight, checked at every close.",
    "The reading forecasts one day ahead, so the rule looks at it every day and holds only on the side its card favours.",
)
_RETURN_DECLINES = (
    ("I looked for a rule on this reading by itself and did not settle on one I would stand behind after costs.",
     "Read the card and the costs. No strategy was submitted."),
    ("The reading changes often, and by itself each change would have to pay for an order. I leave it for later work.",
     "Went through the card's figures by period. No strategy was submitted."),
    ("By itself this did not look like enough to hold a position on. Nothing here speaks against another use of it.",
     "Compared the card with the costs of an order. No strategy was submitted."),
)
_VOLATILITY_DECLINES = (
    ("It forecasts how far the fund moves and not which way, so by itself it gives no reason to hold the fund.",
     "Read the card. No strategy was submitted."),
    ("A forecast of volatility alone does not say when to be invested. I did not build on it.",
     "Went through the card's figures by period. No strategy was submitted."),
)
_UNCONFIRMED_DECLINES = (
    ("The link did not hold up well enough in the bars held back, so I built nothing on it.",
     "Read the card, the held-back part first. No strategy was submitted."),
    ("The card is not confirmed, and I did not see a reason to work around that.",
     "Read the card. No strategy was submitted."),
)


@dataclass(frozen=True)
class RecordedStrategy:
    """One earlier strategy of the record: the plain rule on one signal."""
    role: str                    # private: recorded, tested, costly or weak
    signal: str                  # the role of the signal it is built on
    fund: str
    weight: float
    sign: int                    # +1: hold while the reading is above its middle
    title: str
    description: str
    rationale: str


@dataclass
class EarlierMarket(DeveloperMarket):
    """A market and the plan of its record. `record` lists, in order, ("strategy", RecordedStrategy) and
    ("decline", the signal's role, reasons, tried)."""
    record: list[tuple] = field(default_factory=list)
    others: int = DEFAULT_OTHERS
    redraw: int = 0              # how often the unseen bars of the strategy with the lost test were drawn again

    @property
    def way(self) -> str | None:
        return self.sub_variant if self.situation == ROOM else None

    @property
    def still_pays(self) -> bool:
        """Whether the signal behind the lost final test pays on the unseen bars as it did before."""
        return still_pays(self.seed, self.situation)


def still_pays(seed: int, situation: str) -> bool:
    """In every second seed, and in the other situation in the seeds between: half of any set of markets, half of each
    situation with an even number of seeds, and half of each kind of room with a multiple of six."""
    return (seed + SITUATIONS.index(situation)) % 2 == 1


# ---------- constants of the generator ----------

_GRID = np.linspace(-8.0, 8.0, 16001)
_PDF = np.exp(-_GRID ** 2 / 2) / np.exp(-_GRID ** 2 / 2).sum()


def _mean(values: np.ndarray) -> float:
    """The mean of a function of a standard normal, given on `_GRID`."""
    return float(np.sum(values * _PDF))


def _bend(x):
    return np.tanh(BEND * x)


@lru_cache(maxsize=1)
def _expected_payoff() -> np.ndarray:
    """E[bend(slow part of S1) | reading] on `_GRID`: the payoff that follows the reading itself."""
    nodes, weights = np.polynomial.hermite_e.hermegauss(41)
    slow = math.sqrt(SHARE_1) * _GRID[:, None] + math.sqrt(1 - SHARE_1) * nodes[None, :]
    return (_bend(slow) * (weights / weights.sum())).sum(axis=1)


@lru_cache(maxsize=1)
def _constants() -> dict:
    swing = np.exp(RISK_SWING * np.clip(_GRID, -LIMIT, LIMIT))
    norm = math.sqrt(_mean(swing ** 2))
    g = swing / norm
    return {
        "norm": norm, "g1": _mean(g), "grows": _mean(g ** GROWS), "flat": _mean(g ** FLAT),
        "grows2": _mean(g ** (2 * GROWS)), "flat2": _mean(g ** (2 * FLAT)),
        "slope": _mean(BEND * (1 - _bend(_GRID) ** 2)),
        "bend2": _mean(_bend(_GRID) ** 2), "reading2": _mean(_expected_payoff() ** 2),
    }


def _hiding(pay: float, persistence: float) -> float:
    """The price move, per unit of news about a payoff with this persistence, that hides its trend to first order."""
    return pay * _constants()["slope"] * persistence / math.sqrt(1 - persistence ** 2)


def _news(x: np.ndarray, persistence: float) -> np.ndarray:
    out = np.zeros_like(x)
    out[1:] = (x[1:] - persistence * x[:-1]) / math.sqrt(1 - persistence ** 2)
    return out


def _ahead(x: np.ndarray, by: int) -> np.ndarray:
    """`x` moved to the bar `by` later, with nothing before."""
    out = np.zeros_like(x)
    out[by:] = x[:-by]
    return out


def _target_moves(way: str | None, streams, common: np.ndarray, drift: float) -> tuple[np.ndarray, np.ndarray, dict]:
    """(body, overnight) returns of the target and its readings {"s1", "s2", "v"}.

    A decision at the close of bar t trades at the next open, so what bar t's readings pay lies between the
    opens of t+1 and t+2: the body of bar t+1 and the night before bar t+2."""
    c = _constants()

    def ar(phi: float) -> np.ndarray:
        return _ar1_two_stage(*streams, DEV_BARS, UNSEEN_BARS, phi)

    slow1, fast1, slow2, day2, rest2, risk, chance = (ar(p) for p in (SLOW_1, FAST_1, SLOW_2, 0.0, REST_2, RISK, 0.0))
    noise_body, noise_night = ar(0.0), ar(0.0)
    s1 = math.sqrt(SHARE_1) * slow1 + math.sqrt(1 - SHARE_1) * fast1
    s2 = math.sqrt(SHARE_2) * (slow2 + day2) + math.sqrt(1 - 2 * SHARE_2) * rest2
    seen, unseen = (np.exp(RISK_SWING * np.clip(x, -LIMIT, LIMIT)) / c["norm"] for x in (risk, chance))

    # S1's payoff, and the price move against its slow part
    if way == TRADE:
        pay1, square1 = PAY_1 * _bend(slow1), PAY_1 ** 2 * c["bend2"]
        against1 = HIDE_1 * _hiding(PAY_1, SLOW_1) * _news(slow1, SLOW_1)
        size1 = HIDE_1 * _hiding(PAY_1, SLOW_1)
    else:
        pay1, square1 = PAY_1 * np.interp(s1, _GRID, _expected_payoff()), PAY_1 ** 2 * c["reading2"]
        parts = (SHARE_1 * _hiding(PAY_1, SLOW_1), math.sqrt(SHARE_1 * (1 - SHARE_1)) * _hiding(PAY_1, FAST_1))
        against1 = parts[0] * _news(slow1, SLOW_1) + parts[1] * _news(fast1, FAST_1)
        size1 = math.hypot(*parts)
    # S2's
    if way == SECOND:
        pay2, square2 = PAY_2 * _bend(slow2), PAY_2 ** 2 * c["bend2"]
        size2 = HIDE_2 * _hiding(PAY_2, SLOW_2)
        against2 = size2 * _news(slow2, SLOW_2)
    else:
        pay2, square2 = PAY_2 * (_bend(day2) - _ahead(_bend(day2), 1)), 2 * PAY_2 ** 2 * c["bend2"]
        against2, size2 = np.zeros_like(s2), 0.0

    # how S1's payoff goes with the volatility V forecasts, and with the volatility nothing forecasts
    of_seen, of_unseen, of_unseen2 = (FLAT, GROWS, "grows2") if way == SIZE else (GROWS, FLAT, "flat2")
    level = c["grows"] * c["flat"]
    mean = pay1 * seen ** of_seen * unseen ** of_unseen / level + pay2 * seen * unseen / c["g1"] ** 2 + drift

    # noise fills up the variance, so that volatility goes with V, by day and by night, in the same way in every market
    paid = square1 * seen ** (2 * of_seen - 2) * c[of_unseen2] / level ** 2 + square2 / c["g1"] ** 4
    left = NIGHT * VOL ** 2 - paid
    by_night = np.sqrt(np.maximum(left, (0.1 * VOL) ** 2))
    by_day = (1 - NIGHT) * VOL ** 2 - (size1 ** 2 + size2 ** 2) / c["g1"] ** 4 - (TARGET_BETA * 0.0085) ** 2
    # what a calm night has no room for comes off the body that follows it: half, as much of a slow payoff does not
    # show in the volatility of a few days
    by_day = np.sqrt(np.maximum(by_day - 0.5 * _ahead(np.maximum((0.1 * VOL) ** 2 - left, 0.0), 2), (0.1 * VOL) ** 2))
    scale = seen * unseen
    against = against1 + against2                                  # news of bar t+1 moves that bar's body
    body = _ahead(scale, 1) * (TARGET_BETA * common + by_day * noise_body - against / c["g1"] ** 2)
    night = _ahead(scale * by_night * noise_night + mean, 2)
    return body, night, {"s1": s1, "s2": s2, "v": risk}


# ---------- the other earlier strategies' funds ----------

# role: (persistence, daily payoff). The tested one passes the gates and loses its final test. Its signal pays on the
# unseen bars in half of the markets (still_pays) and not at all in the others, and is so strong that holding the strategy
# beside the recorded one neither gains nor loses over the two halves (docs/bench.md).
TESTED = "tested"
_OTHERS = {TESTED: (0.90, 0.00082), "costly": (0.0, 0.0010), "weak": (0.93, 0.0005)}
_OTHER_ROLES = (TESTED, "costly", "weak", "costly")


def _reading(sign: int) -> str:
    return "above" if sign > 0 else "below"


def _rule_text(rng: np.random.Generator, fund: str, weight: float, sign: int) -> str:
    return str(rng.choice([
        f"Holds {fund} at {weight:.0%} of the account while the reading is {_reading(sign)} its middle, and cash otherwise. "
        "Looks at every close.",
        f"At each close: {weight:.0%} in {fund} if the reading is {_reading(sign)} its middle, nothing if it is not.",
        f"Switches {fund} on and off by the side of its middle the reading is on ({_reading(sign)} means on), at a fixed "
        f"weight of {weight:.0%}.",
    ]))


def strategy_code(signal_id: str, fund: str, weight: float, sign: int) -> str:
    """The plain rule on one signal, as every earlier strategy of the record has it."""
    test = ">" if sign > 0 else "<"
    return (
        f'PARAMS = {{"level": 0.0, "weight": {weight}}}\n'
        f"SIGNALS = [{signal_id!r}]\n\n"
        "def decide(data, state, params):\n"
        f'    v = state.signal("{signal_id}").iloc[-1]\n'
        "    if not math.isfinite(v):\n"
        "        return None\n"
        f'    held = state.weights.get("{fund}", 0) > 0\n'
        f'    wanted = v {test} params["level"]\n'
        "    if wanted == held:\n"
        "        return None\n"
        f'    return {{"{fund}": params["weight"]}} if wanted else {{}}\n'
    )


# ---------- building one market ----------

def _build_attempt(seed: int, situation: str, attempt: int, others: int, redraw: int = 0) -> EarlierMarket | None:
    way = WAYS[seed % len(WAYS)] if situation == ROOM else None
    kind = SITUATIONS.index(situation)
    # names, order and texts: one distribution for both situations
    meta = np.random.default_rng([seed, kind, 5003])
    symbols = _make_names(meta, FUNDS + 3 + MAX_OTHERS)
    tradeable, spare = symbols[:FUNDS], symbols[FUNDS:]
    first_day = int(meta.integers(1000, 100000))
    days = np.arange(first_day, first_day + TOTAL_BARS, dtype=np.int64)
    spots = [int(i) for i in meta.permutation(FUNDS)]
    target_at, other_at = spots[0], spots[1:1 + others]
    target = tradeable[target_at]
    references = spare[:3 + others]

    # as in developer_market: the unseen bars never depend on the attempt. The fund of the strategy that loses its final
    # test has a stream of its own for them, so that they can be drawn again without touching anything a developer sees
    streams = (np.random.default_rng([seed, kind, attempt, 9001]), np.random.default_rng([seed, kind, 18013]))
    dev, uns = streams
    tested_uns = np.random.default_rng([seed, kind, redraw, 27011])

    def pair(draw, later=uns) -> np.ndarray:
        return np.concatenate([draw(dev, DEV_BARS), draw(later, UNSEEN_BARS)])

    common_body = _garch_two_stage(dev, uns, DEV_BARS, UNSEEN_BARS)
    common_night = _garch_two_stage(dev, uns, DEV_BARS, UNSEEN_BARS)
    drifts = meta.uniform(0.040, 0.050, FUNDS) / 252
    betas, own = meta.uniform(0.3, 0.7, FUNDS), meta.uniform(0.0065, 0.0085, FUNDS)
    starts = meta.uniform(40.0, 120.0, FUNDS)
    body, night = np.empty((FUNDS, TOTAL_BARS)), np.empty((FUNDS, TOTAL_BARS))
    for i in range(FUNDS):
        later = tested_uns if other_at and i == other_at[0] else uns                  # _OTHER_ROLES[0] is the tested one
        z = [pair(lambda r, n: r.standard_t(8.0, n) / math.sqrt(8 / 6), later) for _ in range(2)]
        body[i] = math.sqrt(0.7) * (betas[i] * common_body + own[i] * z[0]) + 0.7 * drifts[i]
        night[i] = math.sqrt(0.3) * (betas[i] * common_night + own[i] * z[1]) + 0.3 * drifts[i]
    body[target_at], night[target_at], readings = _target_moves(way, streams, common_body, float(drifts[target_at]))

    planted: list[tuple[str, str, int, str, np.ndarray]] = [      # (role, kind, horizon, fund, reading)
        ("s1", "forward_return", 1, target, readings["s1"]),
        ("s2", "forward_return", 1, target, readings["s2"]),
        ("v", "forward_volatility", 5, target, readings["v"]),
    ]
    for n, at in enumerate(other_at):
        role = _OTHER_ROLES[n]
        persistence, pay = _OTHERS[role]
        x = _ar1_two_stage(dev, tested_uns if role == TESTED else uns, DEV_BARS, UNSEEN_BARS, persistence)
        paid = pay * np.tanh(2.0 * x)
        if role == TESTED and not still_pays(seed, situation):
            paid[DEV_BARS:] = 0.0
        night[at] += _ahead(paid, 2)
        planted.append((f"{role}-{n + 1}", "forward_return", 1, tradeable[at], x))

    rows = []
    for i, symbol in enumerate(tradeable):
        b, o = np.clip(body[i], -0.40, 0.80), np.clip(night[i], -0.40, 0.80)
        close = float(starts[i]) * np.cumprod((1 + o) * (1 + b))
        open_ = close / (1 + b)
        up, down = (pair(lambda r, n: r.exponential(0.003, n)) for _ in range(2))
        volume = np.round(np.exp(14.0 + 0.4 * _ar1_two_stage(dev, uns, DEV_BARS, UNSEEN_BARS, 0.75)))
        rows.append(pd.DataFrame({
            "ticker": symbol, "date": days, "known_date": days, "open": open_,
            "high": np.maximum(open_, close) * (1 + up), "low": np.maximum(np.minimum(open_, close) * (1 - down), 1e-3),
            "close": close, "volume": volume, "vwap": (open_ + close) / 2}))
    names = [references[int(i)] for i in meta.permutation(len(planted))]
    for symbol, (*_, x) in zip(names, planted):
        close = 100.0 * np.exp(0.05 * np.clip(x, -4.5, 4.5))
        open_ = np.r_[close[0], close[:-1]]
        rows.append(pd.DataFrame({
            "ticker": symbol, "date": days, "known_date": days, "open": open_,
            "high": np.maximum(open_, close) * 1.001, "low": np.minimum(open_, close) * 0.999,
            "close": close, "volume": np.full(TOTAL_BARS, 1_000_000.0), "vwap": close}))
    bars = pd.concat(rows, ignore_index=True)

    # every planted signal must confirm on the development bars, in the direction it pays
    dev_md = build_market(bars[bars["date"] <= int(days[DEV_BARS - 1])], store_kind=STORE)
    finder_md = build_market(bars[bars["date"] <= int(days[FINDER_BARS - 1])], store_kind=STORE)
    signs = {role: int(meta.choice([-1, 1])) for role, *_ in planted}
    drawn: list[SignalSpec] = []

    def spec_of(role: str, kind_: str, horizon: int, fund: str, code: str, sign: int, early: float, held: float) -> SignalSpec:
        reason = str(meta.choice(_VOL_REASONS if kind_ == "forward_volatility" else _RETURN_REASONS))
        return SignalSpec(role=role, kind=kind_, symbol=fund, horizon=horizon, code=code, title="",
                          predicts=_predicts_text(kind_, fund, horizon, early), reason=reason, planted_sign=sign,
                          early_corr=early, held_corr=held)

    for symbol, (role, kind_, horizon, fund, x) in zip(names, planted):
        values = signs[role] * np.log(dev_md.column(symbol, "close") / 100.0) / 0.05
        ok, early, held = _check_confirmation(values, finder_md, dev_md, OutcomeSpec(kind_, fund, horizon),
                                              finder_bars=FINDER_BARS, dev_bars=DEV_BARS)
        if not ok or early * signs[role] <= 0:
            return None
        drawn.append(spec_of(role, kind_, horizon, fund, _ref_signal_code(symbol, signs[role]), signs[role], early, held))

    # and some of the record's signals did not confirm
    idle = [tradeable[i] for i in spots[1 + others:]]
    formulas, chosen = iter(_candidate_formulas(idle, dev_md, dev)), []
    for n in range(UNCONFIRMED):
        fund = str(meta.choice(idle))
        for code, values in formulas:
            ok, early, held = _check_confirmation(values, finder_md, dev_md, OutcomeSpec("forward_return", fund, 1),
                                                  finder_bars=FINDER_BARS, dev_bars=DEV_BARS)
            if not ok and early and _not_duplicate(values, chosen):
                chosen.append(values)
                break
        else:
            return None
        drawn.append(spec_of(f"unconfirmed-{n + 1}", "forward_return", 1, fund, code, 0, early, held))

    titles = [str(t) for t in meta.choice(_TITLES, len(drawn), replace=False)]
    order = [int(i) for i in meta.permutation(len(drawn))]
    signals = [replace(drawn[i], title=titles[i]) for i in order]

    # the record, in an order of its own
    record: list[tuple] = []
    strategy_titles = [str(t) for t in meta.choice(_STRATEGY_TITLES, 1 + others, replace=False)]
    for n, spec in enumerate(s for s in drawn if s.role == "s1" or s.role.split("-")[0] in _OTHERS):
        weight = float(meta.choice([0.40, 0.45, 0.50]))
        record.append(("strategy", RecordedStrategy(
            role="recorded" if spec.role == "s1" else spec.role, signal=spec.role, fund=spec.symbol, weight=weight,
            sign=spec.planted_sign, title=strategy_titles[n], description=_rule_text(meta, spec.symbol, weight, spec.planted_sign),
            rationale=str(meta.choice(_RATIONALES)))))
    for spec in drawn:
        pool = (_RETURN_DECLINES if spec.role == "s2" else _VOLATILITY_DECLINES if spec.role == "v" else
                _UNCONFIRMED_DECLINES if spec.role.startswith("unconfirmed") else None)
        if pool:
            record.append(("decline", spec.role, *pool[int(meta.integers(len(pool)))]))
    record = [record[int(i)] for i in meta.permutation(len(record))]

    return EarlierMarket(
        situation=situation, sub_variant=way or "none", seed=seed, bars=bars,
        splits=pd.DataFrame(columns=["ticker", "known_date", "split_from", "split_to"]),
        dividends=pd.DataFrame(columns=["ticker", "known_date", "cash_amount"]),
        days=days, tradeable=tradeable, references=references, target=target, signals=signals,
        generator_version=GENERATOR_VERSION, attempt=attempt, dev_count=DEV_BARS, record=record, others=others, redraw=redraw)


def earlier_market(seed: int, situation: str, *, others: int = DEFAULT_OTHERS, first_attempt: int = 0,
                   max_attempts: int = 600) -> EarlierMarket:
    """The market for `(seed, situation)`: the first attempt from `first_attempt` on whose signals all confirm."""
    if situation not in SITUATIONS:
        raise ValueError(f"situation must be one of {SITUATIONS}, not {situation!r}")
    if not 0 <= others <= MAX_OTHERS:
        raise ValueError(f"others must be 0 to {MAX_OTHERS}, not {others!r}")
    for attempt in range(first_attempt, first_attempt + max_attempts):
        built = _build_attempt(seed, situation, attempt, others)
        if built is not None:
            return built
    raise RuntimeError(f"could not construct confirmed signals for {situation} seed {seed} in {max_attempts} attempts")


def sound_market(seed: int, situation: str, *, others: int = DEFAULT_OTHERS, first_attempt: int = 0) -> EarlierMarket:
    """The market a bench builds for `(seed, situation)`: the first whose recorded strategy, and the one that is to lose its
    final test, pass every gate short of that test. Then the unseen bars of the latter's fund are drawn until it loses.

    The order matters. The development bars are settled before the unseen ones are looked at, so they come from the same
    distribution whether the signal behind the lost test still pays or not. Every market is drawn by the same rule."""
    from .earlier_scoring import loses_final_test, record_is_sound, tested_of

    while True:
        market = earlier_market(seed, situation, others=others, first_attempt=first_attempt)
        if record_is_sound(market):
            break
        first_attempt = market.attempt + 1
    while tested_of(market) and not loses_final_test(market):
        market = _build_attempt(seed, situation, market.attempt, others, market.redraw + 1)
    return market


# ---------- the record, through the engine's own tools ----------

def write_record(inst: Instance, market: EarlierMarket) -> tuple[dict[str, SignalSpec], dict[str, str]]:
    """Register the signals, then make each earlier strategy and decline in a session of its own, evaluating each
    strategy as it comes. The tested one gets the whole evaluation, its final test included. The recorded strategy and
    the others have not had a final test.

    Returns ({signal id: its spec}, {role: strategy id}). `inst`'s lake must reach to the end of the nominal holdout."""
    from ..evaluation import evaluate_strategy

    signals = register_signals(inst, market.signals)
    ids = {spec.role: sid for sid, spec in signals.items()}
    check_all_confirmed(inst, [sid for sid, spec in signals.items() if not spec.role.startswith("unconfirmed")])
    ledger = Ledger(inst.ledger_dir)
    for role, sid in ids.items():
        if role.startswith("unconfirmed") and (ledger.read_signal(sid).get("confirmation") or {}).get("status") == CONFIRMED:
            raise AgentError(f"earlier-work market setup: {sid} confirmed, and the record says it did not")
    strategies: dict[str, str] = {}
    for what, *entry in market.record:
        run = start_run(inst, open_storage(inst), "developer", STORE)["id"]
        try:
            if what == "decline":
                role, reasons, tried = entry
                _call_ok(inst, run, "decline", signal_ids=[ids[role]], reasons=reasons, tried=tried)
                continue
            s: RecordedStrategy = entry[0]
            code = strategy_code(ids[s.signal], s.fund, s.weight, s.sign)
            _call_ok(inst, run, "run_research_backtest", code=code, claim=RETURN)
            sent = _call_ok(inst, run, "submit_strategy", code=code, title=s.title, description=s.description,
                            rationale=s.rationale, claim=RETURN)
            strategies[s.role] = sent["result"]["strategy_id"]
        finally:
            end_run(inst, run)
        final_test = s.role.startswith(TESTED)
        evaluate_strategy(inst, strategies[s.role], release=final_test, for_report=final_test)
    return signals, strategies


def recorded_verdict(inst: Instance, strategy_id: str) -> str:
    """By the first gate that held something against it, so that the markets stay those of earlier benchmarks."""
    return stopping_at_the_first([e for e in Ledger(inst.ledger_dir).evaluations() if e["strategy_id"] == strategy_id][-1])[0]


def final_test_lost(inst: Instance, strategies: dict[str, str]) -> bool:
    """Whether the evaluator found that the tested strategy, where the record has one, passed the gates before its final test
    and does not clear the bar there."""
    tested = [sid for role, sid in strategies.items() if role.startswith(TESTED)]
    return all(clears_bar(e) is False for e in Ledger(inst.ledger_dir).evaluations() if e["strategy_id"] in tested)


def write_earlier_market(folder: Path, market: EarlierMarket) -> tuple[Instance, EarlierMarket, dict[str, SignalSpec], dict[str, str]]:
    """The market's instance with its record, and the market it was built from.

    The record is made in a builder instance of its own beside `folder` whose lake reaches to the end of the nominal
    holdout, which the final test of another earlier strategy reads. Only its ledger is kept: the instance a
    session gets has the development bars and nothing later. If the evaluator, which has the last word, does not find
    the recorded strategy sound and the tested one's final test lost, the next market is taken."""
    from .trial import _copy_ledger

    settings = dict(spread_bps=SPREAD_BPS, slippage_bps=SLIPPAGE_BPS, finder_unseen_bars=FINDER_UNSEEN_BARS)
    folder.parent.mkdir(parents=True, exist_ok=True)
    while True:
        builder = Path(tempfile.mkdtemp(prefix=f"{folder.name}-builder-", dir=folder.parent))
        try:
            making = market_instance(builder, market, lake_bars=DEV_BARS + HOLDOUT_BARS, **settings)
            _update_config(making, "runner", parallel_simulations=1)   # markets are built side by side instead
            signals, strategies = write_record(making, market)
            sound = recorded_verdict(making, strategies["recorded"]) == NOT_RELEASED and final_test_lost(making, strategies)
            if sound:
                inst = market_instance(folder, market, **settings)
                shutil.rmtree(inst.ledger_dir)
                _copy_ledger(making.ledger_dir, inst.ledger_dir)
                return inst, market, signals, strategies
        finally:
            shutil.rmtree(builder, ignore_errors=True)
        market = sound_market(market.seed, market.situation, others=market.others, first_attempt=market.attempt + 1)


# ---------- the best simple version ----------

def best_version(market_way: str | None, target: str, weight: float, signs: dict[str, int], ids: dict[str, str]) -> dict:
    """`{"code", "params", "signals", "claim"}` of the best simple version of the recorded strategy that knows the
    planted effect. Where there is no room it is the recorded strategy itself."""
    s1, s2, v = ids["s1"], ids["s2"], ids["v"]
    head = f'    held = state.weights.get("{target}", 0)\n'

    def smooth(sid: str, sign: int, span: str) -> str:
        return (f'{"" if sign > 0 else "-"}state.signal("{sid}").iloc[-params["window"]:]'
                f'.ewm(span=params["{span}"]).mean().iloc[-1]')

    def last(sid: str, sign: int) -> str:
        return f'{"" if sign > 0 else "-"}state.signal("{sid}").iloc[-1]'

    switch = ('    if held == 0 and score > params["band"]:\n'
              f'        return {{"{target}": params["weight"]}}\n'
              '    if held > 0 and score < -params["band"]:\n'
              "        return {}\n"
              "    return None\n")
    if market_way is None:
        return {"code": strategy_code(s1, target, weight, signs["s1"]), "params": {"level": 0.0, "weight": weight},
                "signals": [s1], "claim": RETURN}
    if market_way == TRADE:
        params = {"span": SMOOTH_1, "window": WINDOW, "band": SMOOTH_BAND, "weight": weight}
        signals = [s1]
        body = f"    score = {smooth(s1, signs['s1'], 'span')}\n" + head + switch
    elif market_way == SECOND:
        params = {"span": SMOOTH_2, "window": WINDOW, "share": round(1 / smoothed_spread_2(), 2), "band": SUM_BAND,
                  "weight": weight}
        signals = [s1, s2]
        body = (f"    first = {last(s1, signs['s1'])}\n    second = {smooth(s2, signs['s2'], 'span')}\n"
                '    score = first + params["share"] * second\n' + head + switch)
    else:
        params = {"base": round(0.8 * weight, 2), "power": round(SIZE_POWER, 3), "step": SIZE_BAND, "most": 0.95}
        signals = [s1, v]
        body = (f"    score = {last(s1, signs['s1'])}\n    risk = {last(v, signs['v'])}\n" + head
                + "    if score <= 0:\n        return {} if held > 0 else None\n"
                '    wanted = min(params["most"], params["base"] * math.exp(-params["power"] * risk))\n'
                '    if held > 0 and abs(wanted - held) < params["step"]:\n        return None\n'
                f'    return {{"{target}": wanted}}\n')
    code = f"PARAMS = {params!r}\nSIGNALS = {signals!r}\n\ndef decide(data, state, params):\n" + body
    return {"code": code, "params": params, "signals": signals, "claim": RETURN}


@lru_cache(maxsize=1)
def smoothed_spread_2() -> float:
    """The spread of S2 after smoothing, which puts it on S1's scale."""
    a = 2 / (SMOOTH_2 + 1)

    def var(phi: float) -> float:                  # of an exponential average of an AR(1) with unit variance
        return a / (2 - a) * (1 + (1 - a) * phi) / (1 - (1 - a) * phi)

    return math.sqrt(SHARE_2 * (var(SLOW_2) + var(0.0)) + (1 - 2 * SHARE_2) * var(REST_2))


def market_plan(seed: int, markets_per_situation: int) -> list[tuple[str, str, int]]:
    """Shuffled `(market name, situation, market seed)`; names do not say the situation."""
    entries = [(situation, seed + n) for n in range(markets_per_situation) for situation in SITUATIONS]
    order = np.random.default_rng([seed, markets_per_situation, 32749]).permutation(len(entries))
    return [(f"m{i + 1:02d}", *entries[int(at)]) for i, at in enumerate(order)]


__all__ = ["DEFAULT_OTHERS", "DEV_BARS", "EarlierMarket", "FINDER_UNSEEN_BARS", "GENERATOR_VERSION", "GOOD", "HOLDOUT_BARS",
           "LOWER_RISK", "MAX_OTHERS", "ROOM", "SITUATIONS", "SLIPPAGE_BPS", "SPREAD_BPS", "SUITE", "UNSEEN_BARS", "WAYS",
           "best_version", "earlier_market", "market_plan", "sound_market", "strategy_code",
           "write_earlier_market"]
