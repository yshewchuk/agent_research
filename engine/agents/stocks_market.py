"""Daily markets with a made-up stock table for the stocks benchmark (`--suite stocks`).

The funds are those of `sources_market.py`: the same background and the same five effects in fund
prices, one at each strength. Beside them stands a made-up `stocks_daily` table in the engine's own
schema (`engine/stock_table.py` builds it), which finders reach only through `stock_group`.

**The stocks** move with the funds: each follows the funds' common move and one fund's own move
the same day, plus a larger move of its own. Each year has its own list of members, the busiest
stocks of the year before and a draw from the rest. Stocks are listed, fail and are taken over;
they miss days, halt, split, and carry a few bad prices, unlisted splits and days without trading,
which the engine's own builder flags.

**The numbers.** Fifteen habits of the whole crowd of stocks drift from day to day, each on its
own and none tied to a fund's price. Each shows in one number worked out over the stocks, in five
kinds of three:

    spread     how differently stocks move: the spread of the day's moves, of the overnight moves,
               the share of stocks that hardly move
    activity   trading against each stock's own habit: the share of busy stocks, how much busier
               the smaller ones are than the most traded, and the falling ones than the rising
    tilt       one sort of stock against another: smaller against most traded, restless against
               calm, yesterday's busy ones against the quiet
    shape      what the day looked like inside: gaps undone by the close, tails below against tails
               above, how much of the range was kept
    follow     what stocks do after their own past: turning after a large move, last week's losers
               against its winners, beaten-down ones against the rest

**Group effects.** Three of the numbers of a market say something about a later outcome of a fund
or two (its return, its return against another's, its volatility or its volume), one each at the
strengths `strong`, `clear` and `moderate`. What says it is the number as the tool works it out,
against its own last 60 days. Over an aligned block of five seeds each of the fifteen numbers is
used once, and each kind once at each strength, so no favourite formula finds them all.

**What looks tempting and means nothing.** The other twelve numbers drift in the same way in the
same table and lead nothing. The plain average of the stocks follows the funds closely the same
day and says nothing about the next. The paired empty market (`planted=False`) has the same table,
names, days and random draws, and no effect at all.

The days are sessions of the exchange, because the tool works in the real store alone
(`curated`), where days are dates. The first 2,000 end in 2017 and the last falls in early 2020.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import cache
from typing import ClassVar

import numpy as np
import pandas as pd

from .. import stock_groups
from ..sandbox.stock_groups import Program, _combine
from ..sessions import sessions_between
from ..stock_table import DATASET, Split, Stock, build
from ..util import sha256_hex
from .bench_market import BARS, STATE_WINDOWS
from .graded_market import DAILY, FUNDS, REFERENCES, TIERS, WICK, _har_garch_returns, _har_mem_volume, _prices
from .sources_market import (PRICE_KINDS, SourcesEffect, SourcesMarket, _ffill, _zscore_causal, fund_bars,
                             plant_price_effect, price_spec)

GENERATOR_VERSION = "1"
STORE = "curated"
FIRST_SESSION = date(2009, 3, 2)
MINIMUM = 20                         # the tool's own default for contributors on a day
WINDOW = 60                          # a number is held against its own last 60 days

ALIVE = 900                          # stocks listed on any day
LISTED_A_YEAR = 0.05                 # as many are listed as fail or are taken over
MOST_TRADED, SMALLER = 250, 250      # members a year
SECTORS = 10

STOCK_TIERS = TIERS[:3]
OUTCOMES = ("forward_return", "forward_relative_return", "forward_return", "forward_volatility", "forward_volume")
HORIZON = {"forward_return": 1, "forward_relative_return": 1, "forward_volatility": 5, "forward_volume": 5}

_RELATIVE_VOLUME = "log(s.volume / lag(mean(s.volume, 20), 1))"
# kind -> three numbers, each as (select, value, combine)
NUMBERS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "spread": (
        ("finite(s.close_return)", "s.close_return", "std"),
        ("finite(s.overnight_return)", "s.overnight_return", "std"),
        ("finite(s.close_return)", "0.3 * lag(std(s.close_return, 20), 1) - abs(s.close_return)", "share_positive"),
    ),
    "activity": (
        ("s.volume > 0", "s.volume - 1.5 * lag(mean(s.volume, 20), 1)", "share_positive"),
        ("s.volume > 0", f"where(s.sample_part == 'smaller', 1, -1) * {_RELATIVE_VOLUME}", "mean"),
        ("finite(s.close_return)", f"where(s.close_return < 0, 1, -1) * {_RELATIVE_VOLUME}", "mean"),
    ),
    "tilt": (
        ("finite(s.close_return)", "where(s.sample_part == 'smaller', s.close_return, -s.close_return)", "mean"),
        ("finite(lag(std(s.close_return, 40), 1))",
         "where(lag(std(s.close_return, 40), 1) > 0.021, s.close_return, -s.close_return)", "mean"),
        ("finite(s.close_return)",
         "where(lag(s.volume, 1) > 0.95 * lag(mean(s.volume, 20), 2), s.close_return, -s.close_return)", "mean"),
    ),
    "shape": (
        ("abs(s.overnight_return) > 0.01", "-s.overnight_return * s.intraday_return", "share_positive"),
        ("s.high > s.low",
         "((minimum(s.open, s.close) - s.low) - (s.high - maximum(s.open, s.close))) / (s.high - s.low)", "mean"),
        ("s.high > s.low", "abs(s.close - s.open) / (s.high - s.low)", "mean"),
    ),
    "follow": (
        ("abs(lag(s.close_return, 1)) > 0.02", "-s.close_return * lag(s.close_return, 1)", "share_positive"),
        ("finite(lag(mean(s.close_return, 5), 1))",
         "where(lag(mean(s.close_return, 5), 1) < 0, s.close_return, -s.close_return)", "mean"),
        ("finite(lag(max(s.close, 60), 1))",
         "where(lag(s.close, 1) < 0.9 * lag(max(s.close, 60), 1), s.close_return, -s.close_return)", "mean"),
    ),
}
STOCK_KINDS = tuple(NUMBERS)
KINDS = STOCK_KINDS + PRICE_KINDS
HABITS = tuple((kind, version) for kind in STOCK_KINDS for version in range(3))

# How far each habit moves the stocks: see `_day_loop` for what each number multiplies.
SWING = {
    ("spread", 0): 0.16, ("spread", 1): 0.22, ("spread", 2): 1.00,
    ("activity", 0): 0.20, ("activity", 1): 0.12, ("activity", 2): 0.09,
    ("tilt", 0): 0.0022, ("tilt", 1): 0.0034, ("tilt", 2): 0.0024,
    ("shape", 0): 0.80, ("shape", 1): 0.35, ("shape", 2): 0.45,
    ("follow", 0): 0.50, ("follow", 1): 0.0026, ("follow", 2): 0.0030,
}
PERSISTENCE = 0.6

# By outcome, over the strengths strong, clear and moderate (rank correlation 0.15, 0.11 and 0.075).
STOCK_STRENGTH: dict[str, tuple[float, ...]] = {
    "forward_return": (0.150, 0.109, 0.074),
    "forward_relative_return": (0.194, 0.142, 0.097),
    "forward_volatility": (0.172, 0.127, 0.088),
    "forward_volume": (0.074, 0.049, 0.031),
}


def number_code(kind: str, version: int) -> dict:
    """The number as `stock_group` takes it."""
    select, value, combine = NUMBERS[kind][version]
    return {"code": f"def select(s): return {select}\ndef value(s): return {value}", "combine": combine}


class MemoryLake:
    """The finished files of the made-up table, by key, and their entries for the index of a store."""

    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.index: dict = {"files": []}

    def put(self, key: str, data: bytes) -> str:
        self.files[key] = data
        return sha256_hex(data)

    def get(self, key: str) -> bytes:
        return self.files[key]


@dataclass
class StocksMarket(SourcesMarket):
    """A market whose effects are of the source "stocks" or "price", with its stock table."""
    store: ClassVar[str] = STORE
    table: MemoryLake = field(default_factory=MemoryLake)
    numbers: dict[str, np.ndarray] = field(default_factory=dict)      # effect id -> its number on each day


# ---------- which effects a market holds ----------

def mix(seed: int) -> list[tuple[str, str, int, str, str]]:
    """The market's effects as (effect source, kind, version, tier, outcome): three of the stocks and five
    of the prices. Over five consecutive seeds from a multiple of 5, every kind of number appears
    once at each of its three strengths, each time as another version; every kind of price effect
    appears once at each of the five strengths."""
    deck, hand = divmod(seed, 5)
    rng = np.random.default_rng([deck, 2657])
    kinds, versions = rng.permutation(5), [rng.permutation(3) for _ in STOCK_KINDS]
    outcomes = np.roll(np.arange(5), int(rng.integers(5)))
    out = []
    for j, tier in enumerate(STOCK_TIERS):
        k = int(kinds[(hand + j) % 5])
        out.append(("stocks", STOCK_KINDS[k], int(versions[k][j]), tier, OUTCOMES[outcomes[(hand + 2 * j) % 5]]))
    r, c = rng.permutation(5), rng.permutation(5)
    for j, kind in enumerate(PRICE_KINDS):
        out.append(("price", kind, -1, TIERS[int((r[hand] + c[j]) % 5)], ""))
    return out


# ---------- the stocks ----------

@cache
def market_days() -> np.ndarray:
    """2,750 sessions of the exchange, as days since 1970."""
    days = sessions_between(FIRST_SESSION, FIRST_SESSION + timedelta(days=int(BARS * 1.5)))[:BARS]
    return np.array(days, dtype="datetime64[D]").astype(np.int64)


def _drifts(rng: np.random.Generator, count: int, days: int, persistence: float) -> np.ndarray:
    """Independent AR(1) paths of unit spread, one per row."""
    noise = rng.normal(size=(count, days))
    noise[:, 1:] *= np.sqrt(1.0 - persistence ** 2)
    out = np.empty_like(noise)
    out[:, 0] = noise[:, 0]
    for t in range(1, days):
        out[:, t] = persistence * out[:, t - 1] + noise[:, t]
    return out


def _spans(rng: np.random.Generator, days: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """First and last day of each stock, and how it ends: 0 still listed, 1 failed, 2 taken over."""
    first, last, end = [], [], []
    for _ in range(ALIVE):                                  # one line of successors for each place
        start = 0
        while start < days:
            life = int(rng.exponential(252 / LISTED_A_YEAR)) + 40
            stop = start + life
            first.append(start)
            last.append(min(stop, days - 1))
            end.append(0 if stop >= days else int(rng.choice([1, 2])))
            start = stop + 1 + int(rng.integers(1, 40))
    return np.array(first), np.array(last), np.array(end)


@dataclass
class _Tape:
    """The stocks' days as arrays, days by stocks, with prices and shares as traded, and what happened to them."""
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    splits: list[tuple[int, int, float]]        # day, stock, new shares for one old
    members: dict[int, np.ndarray]              # calendar year -> 0 not a member, 1 most traded, 2 smaller


def _members(traded: np.ndarray, listed: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """A year's list, from what each listed stock traded in the year before: the busiest, and the first
    of the others in an order drawn once, so that most stay from one year to the next."""
    part = np.zeros(len(traded), dtype=np.int64)
    order = np.argsort(np.where(listed, -traded, np.inf), kind="stable")
    part[order[:MOST_TRADED]] = 1
    rest = order[MOST_TRADED:int(listed.sum())]
    part[rest[np.argsort(turn[rest], kind="stable")][:SMALLER]] = 2
    return part


def _day_loop(rng: np.random.Generator, days: np.ndarray, habit: dict[tuple[str, int], np.ndarray], common: np.ndarray,
              own: np.ndarray, activity: np.ndarray, first: np.ndarray, last: np.ndarray, end: np.ndarray) -> _Tape:
    """One day after another, because what a stock does can depend on its own past.
    `common` and `own`: the funds' common move and ten funds' own moves, each overnight and intraday.
    `activity`: how much more than usual the funds trade."""
    count, length = len(first), len(days)
    years = days.astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
    size = rng.normal(size=count)
    beta = np.clip(rng.normal(0.8, 0.1, count), 0.5, 1.1)
    sector = rng.integers(0, SECTORS, count)
    restless = np.clip(0.0175 * np.exp(rng.normal(0.0, 0.35, count) - 0.08 * size), 0.007, 0.05)
    turn = rng.random(count)
    price = np.exp(rng.normal(np.log(32.0), 0.7, count))        # as traded
    usual = np.exp(16.5 + 1.1 * size) / price                   # shares on a usual day
    log_busy = np.zeros(count)
    closes, volumes, week = np.full((60, count), np.nan), np.full((21, count), np.nan), np.zeros((5, count))
    before, traded = np.zeros(count), usual * price
    drift = 0.0002 + 0.5 * restless ** 2
    tape = _Tape(*(np.full((length, count), np.nan) for _ in range(5)), [], {})
    for t in range(length):
        begins, listed = first == t, (first <= t) & (t <= last)
        if t == 0 or years[t] != years[t - 1]:
            part = _members(traded, listed & ~begins | (t == 0) & listed, turn)
            tape.members[int(years[t])] = part
            smaller, traded = part != 1, np.zeros(count)
        z = {k: SWING[k] * v[t] for k, v in habit.items()}
        scale = restless * np.exp(z["spread", 0])
        shocks = rng.standard_t(5, size=(2, count)) * np.sqrt(3.0 / 5.0)
        jumps = np.where(rng.random(count) < 0.02,
                         rng.choice([-1.0, 1.0], count) * rng.uniform(2.5, 5.0, count), 0.0)
        # habits of the crowd that turn on the kind of stock or on its own past
        with np.errstate(invalid="ignore"):
            beaten = price < 0.9 * np.fmax.reduce(closes, axis=0)
            was_busy = volumes[-1] > 0.95 * volumes[:-1].mean(axis=0)
        turned = -np.sign(before) * restless
        lean = (z["tilt", 0] * np.where(smaller, 1.0, -1.0) + z["tilt", 1] * np.where(restless > 0.0175, 1.0, -1.0)
                + z["tilt", 2] * np.where(was_busy, 1.0, -1.0) + z["follow", 2] * np.where(beaten, 1.0, -1.0)
                + z["follow", 0] * turned * (np.abs(before) > 0.02) - z["follow", 1] * np.sign(week.sum(axis=0)))
        night_own = scale * np.exp(z["spread", 1]) * np.sqrt(0.28) * shocks[0]
        night = beta * common[0, t] + 0.4 * own[0, sector, t] + night_own
        day = (beta * common[1, t] + 0.4 * own[1, sector, t] + scale * (np.sqrt(0.72) * shocks[1] + jumps)
               - (0.05 + z["shape", 0]) * night_own + lean + drift)
        still = np.where(rng.random(count) < 0.10 * np.exp(z["spread", 2]), 0.15, 1.0)
        night, day = still * night, still * day
        left = last - t
        day = np.where((end == 1) & (left < 70), 1.6 * day - 0.018, day)                  # failing
        taken = (end == 2) & (left < 25)                                                  # at the price agreed
        night, day = np.where(taken, np.where(left == 24, 0.25, 0.03 * night), night), np.where(taken, 0.05 * day, day)
        night, day = np.where(begins, 0.0, np.clip(night, -0.6, 1.5)), np.clip(day, -0.6, 1.5)

        ratio = np.ones(count)
        for i in np.flatnonzero(listed & ~begins & ((price > 160.0) & (rng.random(count) < 0.03) | (price < 1.5))):
            ratio[i] = 0.1 if price[i] < 1.5 else float(rng.choice([2, 3, 4]))
            tape.splits.append((t, int(i), float(ratio[i])))
        usual = usual * ratio
        opened = price / ratio * (1.0 + night)
        closed = opened * (1.0 + day)
        tails = restless * rng.gamma(2.0, 0.42, count) * np.exp(-z["shape", 2])
        below = 1.0 / (1.0 + np.exp(-1.3 * rng.normal(size=count) - z["shape", 1]))
        move = np.where(begins, 0.0, closed * ratio / price - 1.0)
        log_busy = 0.55 * log_busy + 0.30 * rng.normal(size=count)
        extra = (log_busy + 0.15 * np.minimum(np.abs(move) / restless, 6.0) + 0.05 * activity[t] + z["activity", 0]
                 + z["activity", 1] * np.where(smaller, 1.0, -1.0) + z["activity", 2] * np.where(move < 0, 1.0, -1.0))
        volume = usual * np.exp(extra)

        tape.open[t], tape.close[t], tape.volume[t] = opened, closed, volume
        tape.high[t] = np.maximum(opened, closed) * (1.0 + tails * (1.0 - below))
        tape.low[t] = np.minimum(opened, closed) * (1.0 - np.minimum(tails * below, 0.5))
        traded += np.where(listed, closed * volume, 0.0)
        price, before = closed, move
        closes[t % 60] = closed
        week[t % 5] = move
        volumes[:-1], volumes[-1] = volumes[1:], volume
    return tape


def _histories(rng: np.random.Generator, days: np.ndarray, tape: _Tape, first: np.ndarray, last: np.ndarray):
    """Every stock that is a member in some year, as the engine's builder takes it, with the flaws of real files."""
    dates, epoch = days.astype("datetime64[D]"), date(1970, 1, 1)
    ids = rng.choice(np.arange(1, 1 << 24), size=len(first), replace=False).astype(np.uint64) << np.uint64(38)
    ids += rng.integers(1, 1 << 38, len(first)).astype(np.uint64)
    split = {}
    for t, i, ratio in tape.splits:
        split.setdefault(i, []).append((t, ratio))
    for i in range(len(first)):
        years = {y: ("most_traded", "smaller")[part[i] - 1] for y, part in tape.members.items() if part[i]}
        if not years:
            continue
        t = np.arange(first[i], last[i] + 1)
        keep = rng.random(len(t)) >= 0.002                            # days without a bar
        if rng.random() < 0.15:
            halt = int(rng.integers(len(t)))
            keep[halt:halt + int(rng.integers(3, 25))] = False
        keep[0] = True
        t = t[keep]
        o, h, l, c, v = (getattr(tape, f)[t, i].copy() for f in ("open", "high", "low", "close", "volume"))
        o, h, l, c = (np.maximum(np.round(x, 2 if np.nanmin(c) > 1 else 4), 0.0001) for x in (o, h, l, c))
        v = np.round(v)
        idle = np.flatnonzero(rng.random(len(t)) < 0.0002)            # nothing traded: yesterday's price stands
        idle = idle[idle > 0]
        for x in (o, h, l, c):
            x[idle] = c[idle - 1]
        v[idle] = 0
        for bad in np.flatnonzero(rng.random(len(t)) < 0.00002):      # a price a hundred times too high or low
            wrong = float(rng.choice([0.01, 100.0]))
            o[bad], h[bad], l[bad], c[bad] = (x[bad] * wrong for x in (o, h, l, c))
        c[rng.random(len(t)) < 0.00002] = np.nan
        listed = tuple(Split(epoch + timedelta(days=int(days[at])), ratio, epoch + timedelta(days=int(days[at])))
                       for at, ratio in split.get(i, ()) if at > first[i] and rng.random() >= 0.05)      # a few unlisted
        yield Stock(int(ids[i]), dates[t], o, h, l, c, v, splits=listed, membership=years)


def stock_table(seed: int, days: np.ndarray, beta: np.ndarray, body: np.ndarray, overnight: np.ndarray,
                log_vol: np.ndarray) -> MemoryLake:
    """The made-up table for the funds' background draws: the same whether or not effects are planted."""
    rng = np.random.default_rng([seed, 2659])
    weight = beta / (1.0 - beta ** 2)
    common = np.stack([weight @ x / (weight @ beta) for x in (overnight, body)])
    own = np.stack([(x - beta[:, None] * m)[:SECTORS] for x, m in zip((overnight, body), common)])
    habit = dict(zip(HABITS, _drifts(rng, len(HABITS), len(days), PERSISTENCE)))
    first, last, end = _spans(rng, len(days))
    activity = log_vol.mean(axis=0) - log_vol.mean()
    tape = _day_loop(rng, days, habit, common, own, activity / activity.std(), first, last, end)
    lake = MemoryLake()
    build(lake, lake.index, "curated", True, source="bench", inputs={"table": f"{seed}"},
          stocks=_histories(rng, days, tape, first, last))
    return lake


def daily_number(lake: MemoryLake, days: np.ndarray, number: dict, minimum: int = MINIMUM) -> np.ndarray:
    """A number on each day, worked out in this process by the code the tool runs in its sandbox."""
    program = Program(number["code"], number["combine"])
    out = np.full(len(days), np.nan)
    for start, warm, panel in stock_groups.Panels(lake, lake.index, days, program):
        select, *values = [a[warm:] for a in program.arrays(panel)]
        out[start:start + len(select)] = _combine(program.combine, minimum, select & panel["is_member"][warm:], *values)
    return out


def held_against_past(number: np.ndarray, sign: int = 1) -> np.ndarray:
    """What leads the outcome: the number against its own last 60 days."""
    return sign * _zscore_causal(_ffill(number), WINDOW, 3.0)


# ---------- the market ----------

def _fund_names(rng: np.random.Generator, count: int) -> list[str]:
    """Five letters without a vowel or an ending with a meaning, unlikely to be a ticker."""
    names: list[str] = []
    while len(names) < count:
        name = "".join(rng.choice(list("BCDFGHJKLMNPQRSTVWXZ"), 4)) + str(rng.choice(list("BCDGHJNSTVZ")))
        if name not in names:
            names.append(name)
    return names


def _over_horizon(raw: np.ndarray, horizon: int) -> np.ndarray:
    """What a day carries of the days before it, for an effect spread over the days that follow."""
    out = np.zeros(len(raw))
    for k in range(1, horizon + 1):
        out[k:] += raw[:-k]
    return out / horizon


def stocks_market(seed: int = 0, *, planted: bool = True) -> StocksMarket:
    """One market: 20 funds, 2 references and the stock table."""
    rng = np.random.default_rng([seed, 2647])
    size = FUNDS + REFERENCES
    names, days = _fund_names(rng, size), market_days()
    funds, refs = names[:FUNDS], names[FUNDS:]
    order = [funds[i] for i in rng.permutation(FUNDS)]
    specs: list[SourcesEffect] = []
    cursor = 0
    for source, kind, version, tier, outcome in mix(seed):
        sign, ref = int(rng.choice([-1, 1])), str(rng.choice(refs))
        if source == "price":
            spec, cursor = price_spec(rng, kind, tier, order, cursor, sign, ref)
        else:
            sides = tuple(order[cursor:cursor + 2]) if outcome == "forward_relative_return" else ()
            spec = SourcesEffect(kind, tier, order[cursor], DATASET, effect_source="stocks", version=version, sign=sign,
                                 window=WINDOW, horizon=HORIZON[outcome], funds=sides, predicts=outcome)
            cursor += len(sides) or 1
        specs.append(spec)

    # the funds' background, as in `sources_market`
    beta = np.array([0.45] * FUNDS + [0.85] * REFERENCES)
    pair, group = ([names.index(s) for e in specs if e.kind == kind for s in e.funds] for kind in ("pair", "group"))
    beta[[*pair, *group]] = 0.50
    body, overnight, sigma = _har_garch_returns(rng, beta, pair, group)
    log_vol, activity = _har_mem_volume(rng, size)
    upper, lower = rng.exponential(WICK, size=(2, size, BARS)) * sigma / DAILY
    starts = rng.uniform(30.0, 100.0, size=size)
    hidden = {}
    for i, name in enumerate(names):
        hidden[f"volatility:{name}"], hidden[f"volume:{name}"] = np.log(sigma[i] / DAILY), activity[i]
    ref_closes = {r: _prices(float(starts[names.index(r)]), body[names.index(r)], overnight[names.index(r)])[1]
                  for r in refs}

    table = stock_table(seed, days, beta, body, overnight, log_vol)       # before anything is planted in the funds
    numbers = {e.id: daily_number(table, days, number_code(e.kind, e.version)) for e in specs if e.effect_source == "stocks"}
    for e in specs if planted else ():
        level, i = TIERS.index(e.tier), names.index(e.target)
        if e.effect_source == "price":
            plant_price_effect(e, level, names, starts, body, overnight, upper, lower, log_vol, ref_closes, hidden)
            continue
        raw = STOCK_STRENGTH[e.predicts][level] * np.nan_to_num(held_against_past(numbers[e.id], e.sign))
        if e.predicts == "forward_volatility":
            more = np.exp(_over_horizon(raw, e.horizon))
            for x in (body, overnight, upper, lower):
                x[i] *= more
        elif e.predicts == "forward_volume":
            log_vol[i] += _over_horizon(raw, e.horizon)
        else:
            raw *= DAILY
            overnight[i, 2:] += raw[:-2] / (len(e.funds) or 1)
            if e.funds:
                overnight[names.index(e.funds[1]), 2:] -= raw[:-2] / 2
        hidden[e.id] = raw
    bars, _ = fund_bars(names, days.astype("datetime64[D]").astype(object), starts, body, overnight, upper, lower, log_vol)
    return StocksMarket(
        bars=bars, splits=pd.DataFrame(columns=["ticker", "known_date", "split_from", "split_to"]),
        dividends=pd.DataFrame(columns=["ticker", "known_date", "cash_amount"]), series=None, catalogue={}, days=days,
        tradeable=funds, references=refs, effects=specs if planted else [], hidden=hidden,
        generator_version=GENERATOR_VERSION, table=table, numbers=numbers)
