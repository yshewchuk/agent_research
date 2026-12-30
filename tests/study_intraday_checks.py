"""How often the evaluator's checks let a five-minute strategy through, with nothing behind it and with
something real behind it. The thresholds in the `intraday` section of templates/config/evaluation.yaml and the
figures in docs/evaluation.md, "Five-minute strategies", come from here. From the repository root,

    uv run python -m tests.study_intraday_checks worthless|planted|daily|daily-planted --out DIR [--markets A B] [--cheap]
    uv run python -m tests.study_intraday_checks report --out DIR
    uv run python -m tests.study_intraday_checks speed --out DIR

Every market is made up, and no real strategy, price or record is read. Each strategy is one line of a file in
DIR, written as soon as it is done. A run that was broken off goes on where it stopped, and several may share DIR
when they take different markets.

A worthless strategy is the best of many tries, as a developer's is: of 1 to 300 variants of one kind, the one
with the highest t-statistic. Tries are measured with a quick sum over the parts of each session, which a test holds
against the simulator. The chosen one goes through the real gates, with the screen and the evidence check
opened wide, and its line keeps what they measured. So `report` can say what any threshold would have done.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
import yaml

from engine.gates import Subject, Timing, cut_inputs, default_settings, development_edge, evaluate, resolve_settings
from engine.gates.calibration import _expanding_std, _interval, _noise, known_good, random_strategy
from engine.gates.core import days_of
from engine.gates.edge import block_length, daily_returns, edge_of, evidence_share, fair_benchmark, t_statistic
from engine.gates.findings import stopping_at_the_first
from engine.gates.market import FUNDS, GARCH, OVERNIGHT, Planted, synthetic_market
from engine.gates.outlook import holdout_bar, position_changes, z_upper
from engine.gates.settings import for_sessions
from engine.instance import TEMPLATES
from engine.intraday import session_schedule
from engine.sandbox.market import FIELDS, MarketData
from engine.sim.accounting import Inputs, inputs_from_market, simulate
from engine.sim.schedule import parse_schedule
from engine.sim.time_of_day import time_of_day

CASH = 100_000.0
CONSTRAINTS = yaml.safe_load((TEMPLATES / "config" / "constraints.yaml").read_text())
COSTS = {"spread_bps": 2.0, "slippage_bps": 1.0}          # the template's
CHEAP = {"spread_bps": 0.5, "slippage_bps": 0.5}
FIRST, TEST, LAST = date(2017, 1, 1), date(2023, 1, 1), date(2026, 12, 24)      # the track's blocks
NAMES, SLOTS = tuple(FUNDS), 78
KINDS = ("times", "pair", "size", "overnight")
PLANTED_ON = {"times": "SC", "pair": "SC", "size": "SC", "overnight": "SC"}
STRENGTHS = (0.10, 0.15, 0.20, 0.30, 0.40)
DAILY_STRENGTHS = (0.08, 0.12, 0.16, 0.24, 0.32)
EACH = 20                            # strategies on one market
LOOSE = 1.0                          # below this t-statistic no candidate for the screen would let a strategy through
OPEN_WIDE = {"screen": {"min_t": -100.0}, "evidence": {"threshold": 0.0, "min_position_changes": 0}}
REAL = (0, 0.5, 1, 1.5, 2, math.inf)  # the report's groups of planted effects, by their yearly edge over its spread
SHARES = (0.25, 0.5)                 # parts of the development edge assumed to carry into the test


# ---------- a made-up market ----------

@dataclass(frozen=True)
class Made:
    """Funds on one market factor. Volatility comes in spells and is higher near the open and the close; bars
    have fat tails; and what a fund earns over the years, it earns overnight, so the time of day itself pays."""
    inputs: Inputs
    opens: np.ndarray                # sessions x bars x funds: logs, with dividends paid back in and splits undone
    closes: np.ndarray
    length: np.ndarray               # bars in each session
    known: np.ndarray                # the planted reading of each session, known before the session opens
    cap: int                         # the first bar of the final test

    @property
    def ends(self) -> np.ndarray:
        """Each session's last close."""
        return self.closes[np.arange(len(self.length)), self.length - 1]

    @cached_property
    def test_from(self) -> int:
        return days_of(self.inputs.market) - days_of(self.inputs.market, self.cap)


@dataclass(frozen=True)
class Plant:
    """`known` goes with the return of the hours a kind of strategy holds its fund, with this correlation."""
    kind: str
    strength: float
    persistence: float = 0.8


ENTRY, EXIT = "open+6", "close-6"    # when the strategies on planted effects trade


def _spells(rng, sessions: int, yearly: float) -> np.ndarray:
    """A volatility for each session, by the daily market's GARCH(1,1)."""
    alpha, beta = GARCH
    shocks = rng.standard_t(5, sessions) ** 2 * 3 / 5
    out, level = np.empty(sessions), 1.0
    for i in range(sessions):
        out[i] = level
        level = 1 - alpha - beta + alpha * level * shocks[i] + beta * level
    return yearly / math.sqrt(252) * np.sqrt(out)


@lru_cache(maxsize=4)
def _clock(first: date, last: date) -> dict:
    return session_schedule(first, last)


def made(seed: int, plant: Plant | None = None, *, costs=COSTS, first: date = FIRST, test: date = TEST, last: date = LAST,
         funds: int = len(NAMES)) -> Made:
    rng = np.random.default_rng([seed, 505])
    clock = _clock(first, last)
    day, since, to_close = (clock[k] for k in ("session", "since_open", "to_close"))
    sessions, starts, which = np.unique(day, return_index=True, return_inverse=True)
    n, bars, length = len(sessions), len(day), (since + to_close)[starts]
    busy = 1 + 3 * np.exp(-(since - 1) / 6) + np.exp(-to_close / 6)
    busy *= np.where(length < SLOTS, 0.6, 1.0)[which] / np.bincount(which, busy)[which]      # its share of the day's variance
    known = _noise([seed, 9], plant.persistence if plant else 0.8, n)

    def moves(yearly):
        """(the return of each night before a session, of each bar)"""
        level = _spells(rng, n, yearly)
        return (level * math.sqrt(OVERNIGHT) * rng.standard_t(5, n) * math.sqrt(3 / 5),
                level[which] * np.sqrt((1 - OVERNIGHT) * busy) * rng.standard_t(5, bars) * math.sqrt(3 / 5))

    market_night, market_bars = moves(0.16)
    names = [NAMES[i % 4] + (str(i // 4) if i >= 4 else "") for i in range(funds)]
    raw_open, raw_close, paid = (np.zeros((bars, funds)) for _ in range(3))
    opens, closes = (np.full((n, SLOTS, funds), np.nan) for _ in range(2))
    splits = {}
    for j, name in enumerate(names):
        beta, own, drift, dividend, every = FUNDS[NAMES[j % 4]]
        night, inside = moves(own)
        night, inside = beta * market_night + night + drift / 252, beta * market_bars + inside
        if plant and name in ("EQ", "SC"):
            yearly = math.sqrt((beta * 0.16) ** 2 + own ** 2)
            _add(plant, name, known, night, inside, which, since, to_close, busy, yearly / math.sqrt(252))
        gross = np.cumsum(inside + np.where(since == 1, night[which], 0.0)) + math.log(20 + 80 * rng.random())
        opens[which, since - 1, j], closes[which, since - 1, j] = gross - inside, gross
        ex = np.flatnonzero((np.arange(n) + int(rng.integers(0, every))) % every == 0)
        ex = ex[ex > 0]
        part = dividend * every / 252
        kept = np.zeros(n)
        kept[ex] = math.log(1 - part)
        factor = np.exp(np.cumsum(kept))[which]
        if name == "EQ":
            at = int(starts[n // 3])
            factor = factor * np.where(np.arange(bars) >= at, 0.5, 1.0)
            splits[at] = {name: Fraction(2)}
        raw_open[:, j], raw_close[:, j] = np.exp(gross - inside) * factor, np.exp(gross) * factor
        paid[starts[ex], j] = raw_open[starts[ex], j] * part / (1 - part)
    arrays = dict.fromkeys(FIELDS, raw_close) | {"raw_open": raw_open, "open": raw_open, "dividend": paid}
    market = MarketData(clock["key"], True, names, arrays, "disguised", clock={k: clock[k] for k in ("session", "since_open", "to_close")})
    inputs = dataclasses.replace(inputs_from_market(market, costs=costs, cash_returns=1.02 ** (1 / 252) - 1), splits=splits)
    return Made(inputs, opens, closes, length, known, int(np.searchsorted(day, (test - date(1970, 1, 1)).days)))


def _add(plant, name, known, night, inside, which, since, to_close, busy, daily) -> None:
    """Put the planted effect into the hours a strategy of this kind holds the fund."""
    size = plant.strength / math.sqrt(1 - plant.strength ** 2) * daily
    held = (since > 7) & (to_close >= 5)            # from the fill after ENTRY to the one after EXIT
    if plant.kind in ("times", "pair"):
        sign = 1.0 if name == "SC" else -1.0 if plant.kind == "pair" else 0.0
        share = np.bincount(which, np.where(held, busy, 0.0))[which] * (1 - OVERNIGHT)
        inside += np.where(held, sign * size * known[which] * np.sqrt(share) / np.bincount(which, held)[which], 0.0)
    elif name == "SC" and plant.kind == "overnight":
        night[1:] += size * math.sqrt(OVERNIGHT) * known[1:]
    elif name == "SC":                              # held for days, in a size that follows the reading
        night += size * OVERNIGHT * known
        inside += size * (1 - OVERNIGHT) * known[which] * busy


# ---------- strategies ----------

@dataclass(frozen=True)
class Rule:
    """What one try fixes before its parameters are chosen."""
    kind: str
    decisions: tuple[str, ...]
    fund: int
    other: int = 0
    reading: str = "noise"
    seed: int = 0
    persistence: float = 0.5
    days: bool = False               # overnight: held for days and not for nights alone

    @property
    def flat(self) -> bool:
        return self.kind in ("times", "pair")


def _place(m: Made, slot: str) -> np.ndarray:
    """The bar of each session, from 0, at whose end a decision is made."""
    offset = int(slot.split("+" if "+" in slot else "-")[1])
    return np.full(len(m.length), offset - 1) if "+" in slot else m.length - offset - 1


def _at(table: np.ndarray, place: np.ndarray) -> np.ndarray:
    return table[np.arange(len(place)), place]


def _back(x: np.ndarray, sessions: int) -> np.ndarray:
    out = np.full_like(x, np.nan)
    out[sessions:] = x[:-sessions]
    return out


def _rolling(x: np.ndarray, window: int) -> np.ndarray:
    """The mean of the last `window` values, NaN until there are that many."""
    sums = np.cumsum(np.nan_to_num(x))
    out = np.full(len(x), np.nan)
    first = int(np.isnan(x).sum())               # NaN only at the start
    out[first + window - 1:] = (sums[first + window - 1:] - np.r_[0.0, sums][first:len(x) - window + 1]) / window
    return out


def _reading(m: Made, rule: Rule, p: dict, slot: str) -> np.ndarray:
    """What the strategy looks at when it decides, known by then, in units of its own spread so far."""
    price = _at(m.closes, _place(m, slot))
    if rule.kind == "pair":
        price, ends = price[:, rule.fund] - price[:, rule.other], m.ends[:, rule.fund] - m.ends[:, rule.other]
    else:
        price, ends = price[:, rule.fund], m.ends[:, rule.fund]
    if rule.reading == "known":
        return _rolling(m.known if rule.kind != "overnight" or rule.days else np.r_[m.known[1:], 0.0], p["lookback"])
    if rule.reading == "noise":
        x = _rolling(_noise(rule.seed, rule.persistence, len(price)), p["lookback"])
    elif rule.reading in ("trend", "reversal"):
        x = price - _back(ends, p["lookback"])
    else:                                            # the day so far, beside the average day so far
        x = price - _back(ends, 1)
        x = x - _back(_rolling(x, p["lookback"]), 1)
    return (-x if rule.reading == "reversal" else x) / _expanding_std(x)


def targets(m: Made, rule: Rule, p: dict) -> np.ndarray:
    """Weights by session, decision time and fund; NaN where nothing is decided."""
    out = np.zeros((len(m.length), len(rule.decisions), len(m.inputs.tradeable)))
    if rule.kind == "size":
        if rule.reading == "known":
            size = p["weight"] * (1 + p["power"] * np.tanh(_reading(m, rule, p, rule.decisions[0]))) / (1 + p["power"])
        else:
            daily = np.diff(m.ends[:, rule.fund], prepend=np.nan)
            forecast = _back(np.sqrt(_rolling(daily ** 2, p["lookback"])), 1)
            usual = _back(_rolling(forecast, 60), 1)
            size = np.minimum(0.8, p["weight"] * (usual / forecast) ** p["power"])
        out[:, 0, rule.fund] = np.round(size, 2)
        return out
    # overnight: out in the morning, in before the close. The others the other way round
    k = len(rule.decisions) - 1 if rule.kind == "overnight" else 0
    x = _reading(m, rule, p, rule.decisions[k])
    hold = np.where(np.isnan(x), np.nan, np.where(x > p["threshold"], p["weight"], 0.0))
    out[:, k, rule.fund] = hold
    if rule.kind == "pair":
        out[:, k, rule.other] = p["weight"] - hold
    out[np.isnan(x), k] = np.nan
    return out


def quick(m: Made, rule: Rule, weights: np.ndarray, settings: dict) -> tuple[np.ndarray, int]:
    """(each session's return beyond the time-of-day mix, the block), without the simulator: between two fills an
    account earns what its weights earn. The first test of tests/test_intraday_checks_study.py compares the two.
    It measures as many sessions as `weights` has, from the first, and looks at no later one."""
    n, times, funds = weights.shape
    ends, length = m.ends[:n], m.length[:n]
    flat = weights.reshape(-1, funds)
    given = np.maximum.accumulate(np.where(np.isnan(flat).any(axis=1), -1, np.arange(len(flat))))
    held = np.where(given[:, None] >= 0, np.nan_to_num(flat)[np.maximum(given, 0)], 0.0)
    before = np.vstack([np.zeros((1, funds)), held[:-1]]).reshape(weights.shape)
    held = held.reshape(weights.shape)
    fills = [_place(m, slot)[:n] + 2 for slot in rule.decisions]
    prices = [_back(ends, 1), *(_at(m.opens, fill) for fill in fills), ends]
    moves = [np.nan_to_num(np.expm1(b - a)) for a, b in zip(prices, prices[1:])]
    sizes = [before[:, 0], *(held[:, k] for k in range(times))]
    edge = np.zeros(n)
    lengths = [np.r_[length[0], length[:-1]], *[length] * times]         # a night belongs to the session before it
    for size, move, length in zip(sizes, moves, lengths):
        for bars in np.unique(length):
            own = length == bars
            edge[own] += ((size[own] - size[own].mean(axis=0)) * move[own]).sum(axis=1)
    rates = [(c.rate, c.open_rate, c.open_bars) for c in m.inputs.costs.values()]
    traded = np.abs(held - before)
    for k, fill in enumerate(fills):
        rate = np.array([[dear if late < bars else cheap for cheap, dear, bars in rates] for late in (0, SLOTS)])
        edge -= (traded[:, k] * rate[(fill >= rates[0][2]).astype(int)]).sum(axis=1)
    moved = traded.sum(axis=(1, 2)).mean()
    low, high = settings["edge"]["holding_period_bars"]
    holding = min(max(2 * held[:, -1].sum(axis=1).mean() / moved, low), high) if moved > 0 else low
    return edge, block_length(holding, settings["edge"]["min_block_bars"])


class Replay:
    """Send each decision's weights when they change or the holdings do not match, as the daily calibration does."""

    def __init__(self, rows: dict[int, np.ndarray], funds):
        self.rows, self.funds, self.last = rows, funds, None

    def decide(self, bar, holdings):
        row = self.rows[bar]
        if np.isnan(row).any():
            return None
        held = np.array([holdings.shares[f] > 0 for f in self.funds])
        if self.last is not None and np.array_equal(row, self.last) and np.array_equal(held, row > 0):
            return None
        self.last = row
        return {f: float(w) for f, w in zip(self.funds, row) if w > 0}


def subject(m: Made, rule: Rule, p: dict, trials: int = 1) -> Subject:
    schedule = parse_schedule(rule.decisions, flat=rule.flat)
    starts = np.flatnonzero(m.inputs.market.clock["since_open"] == 1)
    places = [starts + _place(m, slot) for slot in rule.decisions]

    @lru_cache(maxsize=None)
    def rows(chosen):
        weights = targets(m, rule, dict(chosen))
        return {int(bar): weights[i, k] for k, place in enumerate(places) for i, bar in enumerate(place)}

    return Subject(lambda params, market: Replay(rows(tuple(sorted(params.items()))), m.inputs.tradeable), p, trials=trials,
                   timing=Timing(schedule, 1))


def a_try(rng: np.random.Generator, kind: str) -> tuple[Rule, dict]:
    """One random variant of a kind, as a developer might try it."""
    def integer(low, high):
        return int(round(math.exp(rng.uniform(math.log(low), math.log(high)))))

    fund = int(rng.integers(0, len(NAMES)))
    other = int((fund + rng.integers(1, len(NAMES))) % len(NAMES))
    morning, evening = f"open+{integer(1, 20)}", f"close-{integer(2, 15)}"
    weight = round(float(rng.uniform(0.3, 0.8)), 3)
    days = kind == "overnight" and rng.random() < 0.5
    decisions = (morning, evening) if kind != "size" and not days else (morning if rng.random() < 0.5 else evening,)
    reading = "forecast" if kind == "size" else str(rng.choice(["noise", "trend", "reversal", "day"]))
    rule = Rule(kind, decisions, fund, other, reading, int(rng.integers(0, 2 ** 31)), float(rng.uniform(0, 0.98)), days)
    if kind == "size":
        return rule, {"lookback": integer(5, 60), "power": round(float(rng.uniform(0.3, 2.0)), 2), "weight": round(weight / 1.2, 3)}
    return rule, {"lookback": integer(2, 60), "threshold": round(float(rng.uniform(-1.0, 1.0)), 3), "weight": weight}


def worthless(m: Made, seed, settings: dict, kind: str, most: int = 300) -> tuple[Subject, dict]:
    """The best of 1 to `most` tries by the t-statistic of the development edge. The sizes of the mix and the blocks
    are those of development too, so nothing of the final test has a part in the choice."""
    rng = np.random.default_rng(seed)
    count = max(1, int(round(math.exp(rng.uniform(0, math.log(most))))))
    best, found = None, []
    for _ in range(count):
        rule, p = a_try(rng, kind)
        t = t_statistic(*quick(m, rule, targets(m, rule, p)[:m.test_from], settings))
        found.append(-math.inf if t is None else t)
        if best is None or found[-1] > best[0]:
            best = found[-1], rule, p
    ts = [t for t in found if math.isfinite(t)]
    tries = {"n": len(ts), "above": sum(t >= z_upper(0.05) for t in ts), "sum": sum(ts), "squares": sum(t * t for t in ts)}
    return subject(m, *best[1:], trials=count), {"trials": count, "quick_t": best[0], "tries": tries, "reading": best[1].reading}


def on_plant(m: Made, kind: str) -> Subject:
    """An honest strategy on a planted effect: it holds the fund while the mean of the last readings is above 0."""
    fund, other = NAMES.index("SC"), NAMES.index("EQ")
    if kind == "size":
        return subject(m, Rule(kind, (ENTRY,), fund, reading="known"), {"lookback": 2, "power": 0.9, "weight": 0.8})
    return subject(m, Rule(kind, (ENTRY, EXIT), fund, other, "known"), {"lookback": 2, "threshold": 0.05, "weight": 0.8})


# ---------- through the gates ----------

def judged(found: Subject, development: Inputs, full: Inputs, settings: dict, always: bool = False) -> dict:
    """What the gates measure, and whether each check up to the stress gate holds. A strategy whose t-statistic no
    threshold would let through is not stressed, unless `always`."""
    five = found.timing is not None
    s, cap = for_sessions(settings) if five else settings, len(development.market)
    options = dict(schedule=found.timing.schedule, placement_bars=found.timing.placement_bars) if five else {}
    days = days_of(full.market, cap)
    base = simulate(development, found.make_source(dict(found.declared), development.market), starting_cash=CASH, **options)
    dev = development_edge(base, development, starting_cash=CASH, settings=s)
    ev, (bar, _) = s["evidence"], holdout_bar(0, s)
    row = {"t": dev.edge.t, "ratio": dev.edge.numbers()["edge_ratio"], "annual_edge": dev.edge.annual_mean, "block": dev.block,
           "changes": position_changes(base, days, s)["expected"], "stressed": False}
    if dev.edge.t is not None and (dev.edge.t >= LOOSE or always):
        row["share"] = {str(part): evidence_share(dev.edge, days - 1, bar, share=part, samples=ev["samples"], seed=ev["seed"])
                        for part in SHARES}
        opened = {**settings, "intraday": {**settings["intraday"], **{k: {**settings["intraday"][k], **v} for k, v in OPEN_WIDE.items()}},
                  **{k: {**settings[k], **v} for k, v in OPEN_WIDE.items()}}
        result = evaluate(found, development, release_holdout=None, settings=opened, constraints=CONSTRAINTS, starting_cash=CASH,
                          holdout_bars=days, for_report=False)
        _, failure = stopping_at_the_first({"report": result.as_dict()})        # the first gate that found something, fault or weakness
        row.update(stressed=True, failed=(failure or {}).get("checks", []), stopped=(failure or {}).get("gate"))
    run = simulate(full, found.make_source(dict(found.declared), full.market), starting_cash=CASH, start=cap, **options)
    mix = time_of_day(full, run, dev.mix.sizes) if five else fair_benchmark(
        full, dev.weights, starting_cash=CASH, start=cap, every=s["edge"]["fixed_mix_every_bars"])
    edge = edge_of(run, mix, dev.block, s["bars_per_year"])
    return {**row, "test_t": edge.t, "test_ratio": edge.numbers()["edge_ratio"], "test_days": days}


def lines(part: str, markets: range, done: set, costs: dict) -> Iterator[dict]:
    """The rows of one part that are not on file yet, one at a time."""
    settings = resolve_settings()
    five = part in ("worthless", "planted")
    for market in markets:
        plan = (range(EACH) if part in ("worthless", "daily") else
                [(kind, s) for s in STRENGTHS for kind in KINDS] if five else DAILY_STRENGTHS)
        cut = None
        for i, item in enumerate(plan):
            key, started = f"{part}-{market}-{i}", time.perf_counter()
            if key in done:
                continue
            row = {"key": key, "part": part, "market": market}
            if part == "worthless":
                m = made(market, costs=costs) if cut is None else m
                cut = cut or cut_inputs(m.inputs, m.cap)
                row["kind"] = KINDS[i % len(KINDS)]
                found, more = worthless(m, [market, i, 77], for_sessions(settings), row["kind"])
                full = m.inputs
            elif part == "planted":
                m = made(market, Plant(*item), costs=costs)
                found, full, more = on_plant(m, item[0]), m.inputs, {"kind": item[0], "strength": item[1]}
                cut = cut_inputs(full, m.cap)
            elif part == "daily":
                if cut is None:
                    source = synthetic_market(seed=market)
                    full = source.inputs(costs)
                    cut = cut_inputs(full, len(full.market) - 504)
                found, info = random_strategy(full, len(cut.market), seed=[market, i], settings=settings, starting_cash=CASH,
                                              reference=source.reference)
                ts = [t for t in info["variant_t"] if t is not None]
                more = {"kind": info["family"], "trials": info["trials"], "tries": {
                    "n": len(ts), "above": sum(t >= z_upper(0.05) for t in ts), "sum": sum(ts), "squares": sum(t * t for t in ts)}}
            else:
                full, found = known_good(seed=market, plant=Planted("SC", item, 0.8), costs=costs)
                cut, more = cut_inputs(full, len(full.market) - 504), {"kind": "reference", "strength": item}
            row.update(more, **judged(found, cut, full, settings, always=part.endswith("planted")))
            yield {**row, "seconds": round(time.perf_counter() - started, 1)}


# ---------- the report ----------

def passes(row: dict, min_t: float, threshold: float, share: float = 0.25, changes: int = 30) -> bool:
    """Whether gates 1 to 5 would let this strategy through with these thresholds."""
    return bool(row["stressed"] and not row["failed"] and row["t"] >= min_t and row["share"][str(share)] >= threshold
                and row["changes"] >= changes)


def share_text(rows: list[dict], holds) -> str:
    k, n = sum(map(holds, rows)), len(rows)
    low, high = _interval(k, n)
    return f"{k} of {n} ({k / n:.1%}, {low:.1%} to {high:.1%})" if n else "-"


def report(folder: Path) -> str:
    rows = [json.loads(line) for f in sorted(folder.glob("*.jsonl")) for line in f.read_text().splitlines()]
    settings = resolve_settings()
    bar, out = z_upper(settings["evidence"]["alpha_holdout"]), []

    def of(part, **more):
        return [r for r in rows if r["part"] == part and all(r.get(k) == v for k, v in more.items())]

    for part in ("daily", "worthless"):
        mine = of(part)
        if not mine:
            continue
        tries = {k: sum(r["tries"][k] for r in mine) for k in ("n", "above", "sum", "squares")}
        mean = tries["sum"] / tries["n"]
        out += ["", f"{part}: strategies with nothing behind them, {len(mine)}",
                f"  single tries: t above {z_upper(0.05):.2f} {tries['above'] / tries['n']:.1%} of {tries['n']}, mean {mean:.2f}, "
                f"spread {math.sqrt(tries['squares'] / tries['n'] - mean ** 2):.2f}",
                f"  final test's t reaches {bar:.2f}: {share_text(mine, lambda r: r['test_t'] is not None and r['test_t'] >= bar)}",
                f"  stressed: {share_text(mine, lambda r: r['stressed'])}; passed the stress gate: "
                f"{share_text(mine, lambda r: r['stressed'] and not r['failed'])}"]
        failed: dict = {}
        for r in mine:
            for name in r.get("failed", []):
                failed[name] = failed.get(name, 0) + 1
        out.append(f"  failed checks: {failed}")
        own = settings if part == "daily" else for_sessions(settings)
        at = own["screen"]["min_t"], own["evidence"]["threshold"]
        for kind in sorted({r["kind"] for r in mine}):
            out.append(f"    {kind}: through gates 1 to 5 at this track's own thresholds, t {at[0]:.2f} and share {at[1]:.2f}, "
                       f"{share_text(of(part, kind=kind), lambda r: passes(r, *at))}")
        out.append("  through gates 1 to 5, and of all through them and over the final bar, by the screen's t and the evidence threshold:")
        for min_t in (1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0):
            for threshold in (0.0, 0.2, 0.25, 0.3):
                through = [r for r in mine if passes(r, min_t, threshold)]
                out.append(f"    t {min_t:.2f}, share {threshold:.2f}: {share_text(mine, lambda r: passes(r, min_t, threshold))}; "
                           f"{share_text(mine, lambda r: r in through and r['test_t'] >= bar)}")
    for part in ("daily-planted", "planted"):
        sized: list = []                      # each row beside its kind's real edge: its mean over the markets, both blocks
        for kind in sorted({r["kind"] for r in of(part)}):
            for strength in sorted({r["strength"] for r in of(part, kind=kind)}):
                mine = of(part, kind=kind, strength=strength)
                ratio = float(np.mean([(r["ratio"] or 0, r["test_ratio"] or 0) for r in mine]))
                sized += [(ratio, r) for r in mine]
                line = f"  {part} {kind} {strength:.2f}: yearly edge over its spread {ratio:.2f};"
                for threshold in (0.0, 0.2, 0.25, 0.3):
                    line += f" share {threshold:.2f}: {sum(passes(r, 2.0, threshold) for r in mine)}/{len(mine)}"
                out.append(line)
        for low, high in zip(REAL, REAL[1:]):
            mine = [r for ratio, r in sized if low <= ratio < high]
            if not mine:
                continue
            out.append(f"  {part}, real edge over its spread {low} to {high}: over the final bar {share_text(mine, lambda r: r['test_t'] >= bar)}")
            for min_t, threshold in ((2.0, 0.2), (2.0, 0.25), (2.0, 0.3), (2.5, 0.2)):
                out.append(f"    t {min_t:.2f}, share {threshold:.2f}: through gates 1 to 5 {share_text(mine, lambda r: passes(r, min_t, threshold))}; "
                           f"and over the final bar {share_text(mine, lambda r: passes(r, min_t, threshold) and r['test_t'] >= bar)}")
    return "\n".join(out)


# ---------- speed ----------

ECHO = '''def signal(data):
    c = data.clock()
    x = data.series("FABLE-01") / data.series("FABLE-01", "open").shift(5) - 1
    return x.where(c.bars_since_open == 6).groupby(c.session).ffill().where(c.bars_to_close == 7)
'''
HOLDS_IT = '''PARAMS = {"size": 0.9, "level": 0.0001, "bars": 2}
SIGNALS = ["sig-0001"]
DECISIONS = ["close-7", "close-2"]
FLAT = True


def decide(data, state, params):
    readings = data.signal("sig-0001", bars=params["bars"])
    return {"FABLE-01": params["size"]} if readings.iloc[-1] > params["level"] else {}
'''


def speed(folder: Path, parallel: int, funds: int = 19) -> str:
    """Gates 1 to 5 of one strategy from the ledger, with its code in the sandbox, on 1,510 sessions, with
    `parallel` replays at once."""
    import resource

    from engine.config import Instance
    from engine.evaluation import evaluate_strategy
    from engine.instance import init_instance
    from engine.intraday_market import Fund, make_market, write_market
    from engine.runs import end_run, start_run
    from engine.storage import open_storage
    from engine.tools import call_tool

    inst = Instance(init_instance(folder / "speed", "calibration"))
    runner = inst.config_dir / "runner.yaml"
    given = yaml.safe_load(runner.read_text())
    # a busy machine must not end the measurement: at the usual 10 seconds for one decision it can
    given.update(parallel_simulations=parallel, limits={**given["limits"], "decision_seconds": 60})
    runner.write_text(yaml.safe_dump(given))
    universe = {f"FABLE-{i:02d}": Fund(planted=2.5 if i == 1 else 0.0) for i in range(1, funds + 1)}
    write_market(inst, *make_market(universe, FIRST, date(2023, 12, 29), 0))

    def use(run, name, **args):
        reply = call_tool(inst, run, name, args)
        if reply["status"] != "ok":
            raise RuntimeError(f"{name}: {reply}")
        return reply

    finder = start_run(inst, open_storage(inst), "finder", "intraday")["id"]
    test = use(finder, "test_signal", code=ECHO, outcome={"kind": "forward_return", "symbol": "FABLE-01", "window": "to_close"})
    use(finder, "register_signal", trial_id=test["trial_id"], title="Echo", predicts="FABLE-01 to the close", reason="planted")
    end_run(inst, finder)
    developer = start_run(inst, open_storage(inst), "developer", "intraday")["id"]
    started = time.perf_counter()
    use(developer, "run_research_backtest", code=HOLDS_IT)
    backtest = time.perf_counter() - started
    strategy = use(developer, "submit_strategy", code=HOLDS_IT, title="Echo", description="d", rationale="r")["result"]["strategy_id"]
    end_run(inst, developer)

    def processors(who) -> float:
        used = resource.getrusage(who)
        return used.ru_utime + used.ru_stime

    started, before = time.perf_counter(), [processors(who) for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    record = evaluate_strategy(inst, strategy, release=False)
    took = time.perf_counter() - started
    own, others = (processors(who) - was for who, was in zip((resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN), before))
    used = [resource.getrusage(who).ru_maxrss / 1024 ** 2 for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    audit = next(g for g in record["report"]["gates"] if g["name"] == "audit")["numbers"]
    return (f"{audit['bars']} sessions, {funds} funds, {parallel} replay(s) at once: {record['verdict']} in {took:.0f} s. Processor time: {own:.0f} s here "
            f"and {others:.0f} s in the processes beside it. The backtest took {backtest:.0f} s. At most {used[0]:.1f} GB here, the market's making "
            f"included, and {used[1]:.1f} GB in the largest sandboxed process")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=("worthless", "planted", "daily", "daily-planted", "report", "speed"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--markets", type=int, nargs=2, default=(0, 10), metavar=("FROM", "TO"))
    parser.add_argument("--cheap", action="store_true", help="with a third of the costs")
    parser.add_argument("--parallel", type=int, default=2, help="for `speed`: replays at once")
    args = parser.parse_args()
    if args.part == "speed":
        print(speed(args.out, args.parallel))
        return
    if args.part == "report":
        print(report(args.out))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    file = args.out / f"{args.part}-{args.markets[0]}-{args.markets[1]}.jsonl"
    done = {json.loads(line)["key"] for f in args.out.glob("*.jsonl") for line in f.read_text().splitlines()}
    with file.open("a") as f:
        for row in lines(args.part, range(*args.markets), done, CHEAP if args.cheap else COSTS):
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(row["key"], row["kind"], row["t"], row.get("failed"), f"{row['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
