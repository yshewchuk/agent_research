"""How often a signal is confirmed on made-up markets: by chance and with a planted effect, by the
present rule (engine/heldback.py) and by the one before it. The figures in docs/measurements.md,
"Confirmation", come from here. From the repository root,

    uv run python -m tests.study_confirmation chance [--claim payoff] [--finder N --held N] [--horizons 20 40 60] [--before]
    uv run python -m tests.study_confirmation trend|reversal|slow|rare|effect|sessions [--entry next_open]
    uv run python -m tests.study_confirmation activity [--drift 0.5] [--planted 0.1]
    uv run python -m tests.study_confirmation activity-sessions [--drift 0.5] [--planted 0.1]
    uv run python -m tests.study_confirmation looks|looks-activity [--claim payoff] --horizons 20 40 60 [--first 0]

--seed names a fresh set of markets. The method was chosen on other markets than those reported.
--before adds the first rule, which resamples and is slow: use fewer --markets. For the two parts on
volatility and volume, "before" is rule 2 on the plain result and is always there. The `looks` parts ask of markets with
nothing in them how often the finder's own test looks strong (its 90% range lies on one side of zero), how often the signal
is held up later, and how often both. --first is the first market, to do a study in pieces: each prints its counts."""
import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial

import numpy as np
import pandas as pd

from engine.confirmation import CONFIRMED, confirmation
from engine.heldback import LEVEL_BLOCKS, STANDARD_ERRORS, _variance, judge, stretch
from engine.measure import bootstrap_range, partial_bootstrap_range, partial_spearman, rank, session_bootstrap_range, spearman
from engine.outcomes import ENTRIES, OutcomeSpec, baseline_values, parse_outcome, time_units
from engine.payoff import MIN_BLOCK, difference_range, high_and_low, smallest_effect
from engine.ranking.evidence import _t
from engine.sandbox.market import FIELDS, MarketData

DAY = 0.01                 # one day's typical move
WARM = 300                 # bars before the finder's first, so that every average exists
HORIZONS = (1, 5, 10, 20)
SESSION = 78


# ---------- signals and markets ----------

def slow(rng, memory: float, n: int) -> np.ndarray:
    """Noise with this correlation from one bar to the next, and a spread of 1."""
    shock = rng.normal(size=n)
    shock[1:] *= math.sqrt(1 - memory ** 2) / (1 - memory)
    return pd.Series(shock).ewm(alpha=1 - memory, adjust=False).mean().to_numpy()


def moves(rng, n: int, drift: float = 0.0) -> np.ndarray:
    """A fund's daily log returns: fat tails, volatility that comes in spells (and with `drift`
    also wanders over years)."""
    level = 0.4 * slow(rng, 0.98, n) + (drift * slow(rng, 0.999, n) if drift else 0.0)
    return rng.standard_t(5, size=n) / math.sqrt(5 / 3) * DAY * np.exp(level)


def average(c: np.ndarray, k: int) -> np.ndarray:
    total, out = np.concatenate(([0.0], np.cumsum(c))), np.full(len(c), np.nan)
    out[k - 1:] = (total[k:] - total[:-k]) / k
    return out


def change(c: np.ndarray, k: int) -> np.ndarray:
    return np.concatenate((np.full(k, np.nan), c[k:] - c[:-k]))


def spells(rng, length: int, n: int) -> np.ndarray:
    return ((np.cumsum(rng.random(n) < 1 / length) + rng.integers(2)) % 2).astype(float)


def market_of(logs: dict[str, np.ndarray], clock=None) -> MarketData:
    """Opens are the closes before them, so the return from bar t at horizon h is the move of
    bars t + 1 to t + h."""
    close = np.exp(np.column_stack(list(logs.values())))
    arrays = {f: np.full(close.shape, np.nan) for f in FIELDS}
    arrays["close"], arrays["open"] = close, np.vstack([close[:1], close[:-1]])
    return MarketData(np.arange(len(close)), False, list(logs), arrays, "disguised", clock=clock)


ONE, PAIR = OutcomeSpec("forward_return", "A", 1), OutcomeSpec("forward_relative_return", "B", 1, "A")


def nothing_there(rng, n: int) -> tuple[MarketData, dict]:
    """A market with nothing to find, and signals of every kind asked about."""
    r = moves(rng, n)
    a = np.cumsum(r)
    b = np.cumsum(0.7 * r + 0.7 * DAY * rng.normal(size=n))
    gap = b - a
    return market_of({"A": a, "B": b}), {
        "new every day": (rng.normal(size=n), ONE), "slow, unrelated (0.98)": (slow(rng, 0.98, n), ONE),
        "very slow, unrelated (0.995)": (slow(rng, 0.995, n), ONE), "own 5-day return": (change(a, 5), ONE),
        "own 20-day return": (change(a, 20), ONE), "distance from own 100-day average": (a - average(a, 100), ONE),
        "distance from own 200-day average": (a - average(a, 200), ONE),
        "a pair's gap from its 60-day average": (gap - average(gap, 60), PAIR),
        "a flag on 5% of days": ((rng.random(n) < 0.05).astype(float), ONE),
        "a state in spells of 120 days": (spells(rng, 120, n), ONE)}


def own_effect(rng, n: int, size: float) -> tuple[MarketData, dict]:
    """A drift that follows (size above 0) or opposes the distance from the 100-day average, up
    to twice `size` of a day's typical move."""
    r, c, level = moves(rng, n), np.zeros(n), 0.0
    for t in range(n):
        if t > 5:
            r[t] += size * DAY * min(2.0, max(-2.0, (c[t - 1] - c[max(0, t - 100):t].mean()) / 0.06))
        level += r[t]
        c[t] = level
    return market_of({"A": c}), {"distance from own 100-day average": (c - average(c, 100), ONE)}


def slow_effect(rng, n: int, size: float) -> tuple[MarketData, dict]:
    x, r = slow(rng, 0.98, n), moves(rng, n)
    r[1:] += size * DAY * x[:-1]
    return market_of({"A": np.cumsum(r)}), {"slow, unrelated to price (0.98)": (x, ONE)}


def rare_gains(rng, n: int) -> tuple[MarketData, dict]:
    """On 10% of days, a gain of four daily moves 15% of the time and a small loss otherwise."""
    r, flag = moves(rng, n), (rng.random(n) < 0.10).astype(float)
    r[1:] += flag[:-1] * DAY * np.where(rng.random(n - 1) < 0.15, 4.0, -0.3)
    return market_of({"A": np.cumsum(r)}), {"a flag before rare large gains": (flag, ONE)}


# ---------- volatility and volume ----------

KINDS = ("forward_volatility", "forward_downside_volatility", "forward_volume")
SPEEDS = (((0.98, 0.4),), ((0.99, 0.4), (0.8, 0.35)))     # (memory, size) of what moves the level; every other market has two


def restated(size: np.ndarray, usual: np.ndarray) -> dict:
    """Formulas that say no more than that things go on as they were. `size`: each bar's own amount
    against what is usual, `usual`: what is usual for the outcome there."""
    s = pd.Series(size)
    spans = (1, 5, 20, 60, 250) if len(size) < 20000 else (3, 26, 78, 390, 1950)      # bars, or five-minute bars
    out = {f"mean of {k}": s.rolling(k, min_periods=1).mean() * usual for k in spans}
    out[f"smooth {spans[2]}"] = s.ewm(span=spans[2]).mean() * usual
    out[f"root of {spans[2]}"] = (s * s).rolling(spans[2], min_periods=1).mean() ** 0.5 * usual
    out[f"mean of {spans[2]} over mean of {spans[4]}"] = out[f"mean of {spans[2]}"] / out[f"mean of {spans[4]}"]
    return {f"restated: {k}": np.asarray(v, dtype=np.float64) for k, v in out.items()}


def activity(rng, i: int, n: int, drift: float, planted: float) -> tuple:
    """A daily market whose volatility and volume move at one or two speeds, with `drift` over years too, and in which
    a value known at each bar raises the next bar's by `planted`. Returns the market, signals that say
    nothing about either, each kind's own amounts, and that value."""
    known = slow(rng, 0.9, n)
    level = sum(size * slow(rng, memory, n) for memory, size in SPEEDS[i % 2]) + drift * slow(rng, 0.999, n)
    level = level + planted * np.r_[0.0, known[:-1]]
    r = rng.standard_t(5, size=n) / math.sqrt(5 / 3) * DAY * np.exp(level)
    a, volume = np.cumsum(r), 1e6 * np.exp(level + 0.3 * rng.normal(size=n))
    market = market_of({"A": a})
    market.arrays["volume"] = volume[:, None]
    nothing = {"new every day": rng.normal(size=n), "slow, unrelated (0.98)": slow(rng, 0.98, n),
               "very slow, unrelated (0.995)": slow(rng, 0.995, n), "a flag on 5% of days": (rng.random(n) < 0.05).astype(float),
               "a state in spells of 120 days": spells(rng, 120, n), "own 20-day return": change(a, 20),
               "distance from own 200-day average": a - average(a, 200)}
    return market, nothing, {k: volume if k == "forward_volume" else np.abs(r) for k in KINDS}, known


def plain_verdict(own, held) -> int:
    """Rule 2 for volatility and volume, as it was: the plain result, with blocks of an eighth of the stretch."""
    found, x, y = spearman(own.values, own.outcomes), rank(held.values), rank(held.outcomes)
    if not found or spearman(held.values, held.outcomes) is None:
        return 0
    x, y, count = x - x.mean(), y - y.mean(), int(held.units[-1]) + 1
    scale = math.sqrt(float((x * x).sum()) * float((y * y).sum()))
    block = max(MIN_BLOCK, 2 * held.window, count // LEVEL_BLOCKS)
    result = float((x * y).sum()) / scale
    margin = STANDARD_ERRORS * math.sqrt(_variance(x * y, held.units, count, block, held.window)) / scale
    return 1 if found > 0 and result > margin else -1 if found < 0 and result < -margin else 0


def beyond(market, signals: dict, spec, start: int, cut: int) -> dict:
    """{signal: [by the present rule, by rule 2, its result beyond the baseline, and that less its lean]}. The bars of a
    specification are worked out once for all its signals."""
    bars, units = np.arange(len(market), dtype=float), time_units(market, spec, start)
    own, held = stretch(market, bars, spec, start), stretch(market, bars, spec, cut)      # each bar's value is its number
    past_end = units[0] + units[1] + (market.clock is None)      # a daily outcome reads bar t + h itself
    own = own.only(past_end[own.values.astype(int) - start] <= units[0][cut - start])      # ending at the finder's cap
    out = {}
    for name, x in signals.items():
        a, b = (replace(s, values=x[s.values.astype(int)]) for s in (own, held))
        a, b = (s.only(np.isfinite(s.values)) for s in (a, b))
        judged = judge(spec, a, b, None)
        out[name] = [verdict(judged.get("finder_result") or 1.0, {"judged": judged}, "order"), plain_verdict(a, b),
                     judged.get("result", 0.0), judged.get("result_less_lean", 0.0)]
    return out


def activity_day(finder, held, drift, planted, seed, i) -> dict:
    rng = np.random.default_rng([seed, i])
    market, nothing, size, known = activity(rng, i, WARM + finder + held, drift, planted)
    out = {}
    for kind in KINDS:
        signals = {"PLANTED": known}
        if not planted:
            base = baseline_values(market, OutcomeSpec(kind, "A", 5))
            signals = {**nothing, "a value without effect": known, **restated(size[kind], np.ones(len(market))),
                       "restated: the baseline, with noise": np.log(base) + 0.3 * rng.normal(size=len(base))}
        for h in (1, 5, 20):
            for name, row in beyond(market, signals, OutcomeSpec(kind, "A", h), WARM, WARM + finder).items():
                out[f"{kind[8:]}: {name}", h] = row
    return out


# ---------- both rules on one market ----------

def ordinary(s, claim: str) -> float | None:
    if claim == "order":
        return spearman(s.values, s.outcomes)
    sides = high_and_low(s.values, np.ones(len(s.values), dtype=bool)) if len(s.values) else None
    return None if sides is None else float(s.outcomes[sides[0]].mean() - s.outcomes[sides[1]].mean())


def earlier_range(s, claim: str, samples: int):
    if ordinary(s, claim) is None:
        return None
    if claim == "payoff":
        sides = high_and_low(s.values, np.ones(len(s.values), dtype=bool))
        return difference_range(s.outcomes, *sides, s.units, max(MIN_BLOCK, 2 * s.window), 1, samples)
    if len(np.unique(s.units)) < len(s.units):           # several bars to a unit: sessions
        return session_bootstrap_range(s.values, s.outcomes, s.units, max(MIN_BLOCK, s.window), 1, samples)
    return bootstrap_range(s.values, s.outcomes, max(MIN_BLOCK, s.window), 1, samples)


def verdict(found, block, claim) -> int:
    """1 or -1 when confirmed, by the finder's direction; else 0."""
    own = {"rank_correlation": found, "high_low": {"mean_difference": found}}
    card = {"outcome": {"claim": claim}, "measurements": own, "unseen": block}
    return (1 if found > 0 else -1) if confirmation(card)["status"] == CONFIRMED else 0


def sides(market, values, spec, start: int, finder: int):
    """(the finder's stretch, the one held back). The finder's bars are `start` to `start + finder`."""
    own = stretch(market, values, spec, start)
    known = own.units + time_units(market, spec, start)[0][np.isfinite(values[start:])][0]
    edge = time_units(market, spec, start)[0][finder]
    inside = known < edge - own.window                    # the finder's outcomes end at its cap
    return own.only(inside), stretch(market, values, spec, start + finder)


def decisions(market, values, spec, start: int, finder: int, before: int = 0) -> list[int]:
    own, held = sides(market, values, spec, start, finder)
    found = ordinary(own, spec.claim)
    if not found:
        return [0, 0]
    judged = judge(spec, own, held, ordinary(held, spec.claim))
    now = verdict(found, {"judged": judged}, spec.claim)
    if not before:
        return [now, 0]
    span = earlier_range(held, spec.claim, before)
    m = {"rank_correlation_range_90": span, "high_low": {"mean_difference_range_90": span}}
    return [now, verdict(found, {"measurements": m}, spec.claim)]


def one(make, claim, horizons, finder, held, before, seed, i) -> dict:
    rng = np.random.default_rng([seed, i])
    market, signals = make(rng, WARM + finder + held)
    out = {}
    for name, (values, spec) in signals.items():
        for h in horizons:
            out[name, h] = decisions(market, values, replace(spec, horizon=h, claim=claim), WARM, finder, before)
    return out


def side(span) -> int:
    return 0 if span is None or span[0] <= 0 <= span[1] else 1 if span[0] > 0 else -1


def looks(claim, horizons, finder, held, samples, seed, i) -> dict:
    """{(signal, horizon): [what the finder's own range says, what the held-back bars say, and the t of each]}: -1, 0 or 1."""
    market, signals = nothing_there(np.random.default_rng([seed, i]), WARM + finder + held)
    out = {}
    for name, (values, spec) in signals.items():
        for h in horizons:
            spec = replace(spec, horizon=h, claim=claim)
            own, later = sides(market, values, spec, WARM, finder)
            found, span = ordinary(own, claim), earlier_range(own, claim, samples)
            judged = judge(spec, own, later, ordinary(later, claim))
            out[name, h] = [side(span), verdict(found, {"judged": judged}, claim), _t(found, span) or 0.0,
                            _t(judged.get("result_less_lean"), judged.get("range_90")) or 0.0]
    return out


def looks_activity(horizons, finder, held, drift, samples, seed, i) -> dict:
    """The same for volatility and volume, beyond the baseline."""
    market, nothing, size, _ = activity(np.random.default_rng([seed, i]), i, WARM + finder + held, drift, 0.0)
    out = {}
    for kind in ("forward_volatility", "forward_volume"):
        for name, values in {**nothing, "restated: mean of 20": restated(size[kind], np.ones(len(market)))["restated: mean of 20"]}.items():
            for h in horizons:
                spec = OutcomeSpec(kind, "A", h)
                own, later = sides(market, values, spec, WARM, finder)
                span = partial_bootstrap_range(own.values, own.outcomes, [own.baseline], max(MIN_BLOCK, h), 1, samples)
                found = partial_spearman(own.values, own.outcomes, [own.baseline])
                judged = judge(spec, own, later, None)
                out[f"{kind[8:]}: {name}", h] = [side(span), verdict(judged.get("finder_result") or found, {"judged": judged}, "order"),
                                                 _t(found, span) or 0.0, _t(judged.get("result_less_lean"), judged.get("range_90")) or 0.0]
    return out


def chances(a, work) -> None:
    """A line for each signal and horizon: looks strong, held up, both, out of the markets, and how widely each t spreads."""
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows = list(pool.map(work, range(a.first, a.first + a.markets), chunksize=2))
    print(f"{a.part}, claim {a.claim}: markets {a.first} to {a.first + a.markets - 1} (seed {a.seed}), {a.finder} finder bars, {a.held} held back")
    each = {key: np.array([r[key] for r in rows]) for key in rows[0]}
    each.update({("ALL", h): np.concatenate([v for k, v in each.items() if k[1] == h]) for h in a.horizons})
    for (name, h), v in each.items():
        strong, later = v[:, 0] != 0, v[:, 1] != 0
        print(f"{name:45} h {h:3} looks strong {strong.sum():5} held up {later.sum():5} both {(strong & later).sum():4} of {len(v):6}; "
              f"mean square of t {np.mean(v[:, 2] ** 2):.2f} {np.mean(v[:, 3] ** 2):.2f}", flush=True)


def summary(a, work) -> None:
    """The two parts on volatility and volume: each signal's shares at each horizon, and the worst of each sort."""
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows = list(pool.map(work, range(a.markets), chunksize=2))
    print(f"{a.part}: {a.markets} markets (seed {a.seed}), {a.finder} finder {'bars' if a.part == 'activity' else 'sessions'}, "
          f"{a.held} held back, drift {a.drift}, planted {a.planted}")
    print("confirmed now (highest in one direction) / by rule 2; result beyond the baseline, and less its lean")
    sorts: dict = {}
    for name in dict.fromkeys(k[0] for k in rows[0]):
        text = f"{name:62}"
        for h in [k[1] for k in rows[0] if k[0] == name]:
            v = np.array([r[name, h] for r in rows], dtype=float)
            now, one, before = np.mean(v[:, 0] != 0), max(np.mean(v[:, 0] > 0), np.mean(v[:, 0] < 0)), np.mean(v[:, 1] != 0)
            text += f"  {h!s:>8} {now:6.1%} ({one:5.1%}) / {before:6.1%} {v[:, 2].mean():+.3f} {v[:, 3].mean():+.3f}"
            sort = "restated" if "restated" in name else "planted" if "PLANTED" in name else "knows nothing"
            sorts.setdefault(sort, []).append((now, one, before))
        print(text)
    for sort, v in sorts.items():
        now, one, before = np.array(v).T
        print(f"{sort}: now mean {now.mean():.1%}, highest {now.max():.1%} ({one.max():.1%} in one direction); "
              f"by rule 2 mean {before.mean():.1%}, highest {before.max():.1%}", flush=True)


def study(make, a, horizons=HORIZONS, work=None) -> None:
    before = 200 if a.before else 0
    work = work or partial(one, make, a.claim, horizons, a.finder, a.held, before, a.seed)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows = list(pool.map(work, range(a.markets), chunksize=5))
    print(f"{a.part}, claim {a.claim}: {a.markets} markets (seed {a.seed}), {a.finder} finder bars, {a.held} held back")
    print("confirmed (with a positive finder result / with a negative one)")
    totals = []
    for key in rows[0]:
        text = f"{key[0]:40} h {key[1]!s:9}"
        each = np.array([r[key] for r in rows])
        for rule in range(2 if before else 1):
            v = each[:, rule]
            text += f"  {'before' if rule else 'now'} {np.mean(v != 0):6.1%} ({np.mean(v > 0):5.1%} / {np.mean(v < 0):5.1%})"
        totals.append((each != 0).mean(axis=0))
        print(text)
    t = np.array(totals)
    print(f"mean {t[:, 0].mean():.1%}, highest {t[:, 0].max():.1%}"
          + (f"; before: mean {t[:, 1].mean():.1%}, highest {t[:, 1].max():.1%}" if before else ""), flush=True)


# ---------- five-minute bars ----------

# through the engine's own check: a specification without its window is measured as another outcome
SESSION_OUTCOMES = {label: parse_outcome({"kind": "forward_return", "symbol": "A", **window}, ["A"], interval="5m")
                    for label, window in {"12 bars": {"window": "bars", "horizon": 12},
                                          "78 bars": {"window": "bars", "horizon": 78},
                                          "to close": {"window": "to_close"}, "overnight": {"window": "overnight"},
                                          # from the very next open: `sessions --entry next_open`
                                          "1, next": {"window": "bars", "horizon": 1, "entry": "next_open"},
                                          "12, next": {"window": "bars", "horizon": 12, "entry": "next_open"},
                                          "close, next": {"window": "to_close", "entry": "next_open"}}.items()}


def sessions(finder, held, before, claim, entry, seed, i) -> dict:
    """Five-minute bars: `finder` and `held` count sessions. Volatility differs by session."""
    rng = np.random.default_rng([seed, i, 5])
    warm = 65
    days = warm + finder + held
    n = days * SESSION
    size = np.repeat(np.exp(0.5 * slow(rng, 0.95, days)), SESSION) * DAY / math.sqrt(2 * SESSION)
    r = rng.standard_t(5, size=n) / math.sqrt(5 / 3) * size
    r[::SESSION] *= math.sqrt(SESSION)                                  # the night's move
    a = np.cumsum(r)
    since = np.tile(np.arange(1, SESSION + 1), days)
    market = market_of({"A": a}, {"session": np.repeat(np.arange(days), SESSION), "since_open": since,
                                  "to_close": SESSION - since})
    # the open of a session is the close before it plus the night's move, not the close itself
    first = np.arange(0, n, SESSION)
    market.arrays["open"][first, 0] = np.exp(a[first])
    signals = {"new every bar": rng.normal(size=n), "new every session": np.repeat(rng.normal(size=days), SESSION),
               "slow over sessions (0.98)": np.repeat(slow(rng, 0.98, days), SESSION),
               "own return over a session": change(a, SESSION), "distance from own 5-session average":
               a - average(a, 5 * SESSION), "distance from own 20-session average": a - average(a, 20 * SESSION),
               "distance from own 60-session average": a - average(a, 60 * SESSION)}
    return {(name, label): decisions(market, values, replace(s, claim=claim), warm * SESSION, finder * SESSION, before)
            for name, values in signals.items() for label, s in SESSION_OUTCOMES.items() if s.entry == entry}


def session_activity(rng, days: int, drift: float, planted: float) -> tuple:
    """A five-minute market, busier near the open and the close. The level of its volatility and volume moves over
    sessions and within them; a value that lasts about ten bars raises the bar after it by `planted`."""
    n, day = days * SESSION, np.repeat(np.arange(days), SESSION)
    since = np.tile(np.arange(1, SESSION + 1), days)
    known = slow(rng, 0.9, n)
    level = (0.4 * slow(rng, 0.95, days) + drift * slow(rng, 0.998, days))[day] + 0.25 * slow(rng, 0.97, n)
    level = level + planted * np.r_[0.0, known[:-1]]
    shape = 1.0 + 1.5 * ((since - 39) / 39.0) ** 2
    r = rng.standard_t(5, size=n) / math.sqrt(5 / 3) * shape * np.exp(level) * DAY / math.sqrt(2 * SESSION)
    r[::SESSION] *= 6.0                                                 # the night's move
    a = np.cumsum(r)
    market = market_of({"A": a}, {"session": day, "since_open": since, "to_close": SESSION - since})
    first = np.arange(0, n, SESSION)
    market.arrays["open"][first, 0] = np.exp(a[first])
    market.arrays["volume"] = (1e4 * shape * np.exp(level + 0.3 * rng.normal(size=n)))[:, None]
    return market, a, shape, known


def activity_sessions(finder, held, drift, planted, seed, i) -> dict:
    """Volatility and volume on five-minute bars."""
    rng = np.random.default_rng([seed, i, 6])
    warm = 40
    days = warm + finder + held
    market, a, shape, known = session_activity(rng, days, drift, planted)
    n, since = len(a), market.clock["since_open"]
    nothing = {"new every bar": rng.normal(size=n), "new every session": np.repeat(rng.normal(size=days), SESSION),
               "slow over sessions (0.98)": np.repeat(slow(rng, 0.98, days), SESSION), "the time of day": since.astype(float),
               "own return over a session": change(a, SESSION),
               "distance from own 20-session average": a - average(a, 20 * SESSION)}
    out = {}
    for kind in ("forward_volatility", "forward_volume"):
        size = (market.arrays["volume"][:, 0] if kind == "forward_volume" else np.abs(np.diff(a, prepend=0.0))) / shape
        plain = {"restated: mean of 12, day's shape left in": size * shape, "restated: mean of 12, day's shape taken out": size}
        plain = {k: pd.Series(v).rolling(12, min_periods=1).mean().to_numpy() for k, v in plain.items()}
        signals = {"PLANTED": known} if planted else {**nothing, "a value without effect": known, **restated(size, shape), **plain}
        for window in ({"horizon": 12}, {"window": "to_close"}, {"window": "overnight"}):
            if (kind, window.get("window")) == ("forward_volume", "overnight"):
                continue
            spec = parse_outcome({"kind": kind, "symbol": "A", **window}, ["A"], interval="5m")
            for name, row in beyond(market, signals, spec, warm * SESSION, (warm + finder) * SESSION).items():
                out[f"{kind[8:]}: {name}", window.get("window", "12 bars")] = row
    return out


# ---------- smallest_effect ----------

def effect(finder, held, claim, seed, i) -> dict:
    """An effect of the size that smallest_effect gives for the held-back bars, planted in a
    signal that is new every day and in a slow one; whether it is confirmed."""
    out = {}
    for name, memory in (("new every day", 0.0), ("slow (0.98)", 0.98)):
        for h in HORIZONS:
            rng = np.random.default_rng([seed, i, h, int(100 * memory)])
            n = finder + held
            x = slow(rng, memory, n)
            r = rng.normal(size=n) * DAY
            windows = held / h
            told = smallest_effect(windows, windows / 5, windows / 5, DAY * math.sqrt(h))
            if claim == "order":
                target = 2 * math.sin(math.pi * told["rank_correlation"] / 6)     # as an ordinary correlation
                b = target * DAY * math.sqrt(h)
            else:
                b = told["mean_difference"] / 2.8                                 # a normal's outer fifths are 2.8 apart
            y = np.convolve(r[::-1], np.ones(h))[:n][::-1]                        # the next h days' return
            keep = math.sqrt(max(0.0, 1 - (b / (DAY * math.sqrt(h))) ** 2))
            outcome = b * x + keep * y
            out[name, h] = [planted(outcome, x, h, finder, claim), 0]
    return out


def planted(outcome, x, h, finder, claim) -> int:
    from engine.heldback import Stretch

    n, spec = len(x), OutcomeSpec("forward_return", "A", h, claim=claim)
    own = Stretch(x[:finder - h], outcome[:finder - h], np.arange(finder - h), h)
    held = Stretch(x[finder:n - h], outcome[finder:n - h], np.arange(n - h - finder), h)
    judged = judge(spec, own, held, ordinary(held, claim))
    return verdict(1.0, {"judged": judged}, claim)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", choices=("chance", "trend", "reversal", "slow", "rare", "effect", "activity", "sessions",
                                    "activity-sessions", "looks", "looks-activity"))
    p.add_argument("--claim", choices=("order", "payoff"), default="order")
    p.add_argument("--entry", choices=ENTRIES, default=ENTRIES[0], help="sessions: where a return starts")
    p.add_argument("--markets", type=int, default=400)
    p.add_argument("--finder", type=int, default=2400)
    p.add_argument("--held", type=int, default=754)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--drift", type=float, default=0.0, help="activity: how far volatility and volume wander over years")
    p.add_argument("--planted", type=float, default=0.0, help="activity: how much a known value moves the next bar's")
    p.add_argument("--before", action="store_true", help="also by the earlier rule")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--horizons", type=int, nargs="+", default=HORIZONS, help="on daily bars, but for effect and activity")
    p.add_argument("--first", type=int, default=0, help="looks: the first market")
    p.add_argument("--samples", type=int, default=200, help="looks: resamples of the finder's range")
    a = p.parse_args()
    if a.part == "effect" and a.before:
        p.error("effect plants what the present rule should confirm; it does not measure the earlier one")
    if "activity" in a.part and a.claim != "order":
        p.error("a volatility outcome can only claim an order")
    if a.part == "sessions":
        study(None, a, work=partial(sessions, a.finder, a.held, 200 if a.before else 0, a.claim, a.entry, a.seed))
    elif a.part == "looks":
        chances(a, partial(looks, a.claim, a.horizons, a.finder, a.held, a.samples, a.seed))
    elif a.part == "looks-activity":
        chances(a, partial(looks_activity, a.horizons, a.finder, a.held, a.drift, a.samples, a.seed))
    elif a.part == "effect":
        study(None, a, work=partial(effect, a.finder, a.held, a.claim, a.seed))
    elif a.part.startswith("activity"):
        make = activity_day if a.part == "activity" else activity_sessions
        summary(a, partial(make, a.finder, a.held, a.drift, a.planted, a.seed))
    else:
        study({"chance": nothing_there, "trend": partial(own_effect, size=0.05), "rare": rare_gains,
               "reversal": partial(own_effect, size=-0.05), "slow": partial(slow_effect, size=0.15)}[a.part], a, a.horizons)


if __name__ == "__main__":
    main()
