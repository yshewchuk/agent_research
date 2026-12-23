"""How often a signal is confirmed on made-up markets: by chance and with a planted effect, by the
present rule (engine/heldback.py) and by the one before it. The figures in docs/measurements.md,
"Confirmation", come from here. From the repository root,

    uv run python -m tests.study_confirmation chance [--claim payoff] [--finder N --held N] [--before]
    uv run python -m tests.study_confirmation trend|reversal|slow|rare|effect|activity|sessions [--entry next_open]

--seed names a fresh set of markets. The method was chosen on other markets than those reported.
--before adds the earlier rule, which resamples and is slow: use fewer --markets."""
import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial

import numpy as np
import pandas as pd

from engine.confirmation import CONFIRMED, confirmation
from engine.heldback import judge, stretch
from engine.measure import bootstrap_range, session_bootstrap_range, spearman
from engine.outcomes import ENTRIES, OutcomeSpec, parse_outcome, time_units
from engine.payoff import MIN_BLOCK, difference_range, high_and_low, smallest_effect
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


def activity(rng, n: int, drift: float) -> tuple[MarketData, dict]:
    """Volatility as the outcome: unrelated signals, and one that does forecast it."""
    r = moves(rng, n, drift)
    a = np.cumsum(r)
    s = OutcomeSpec("forward_volatility", "A", 1)
    return market_of({"A": a}), {
        "new every day": (rng.normal(size=n), s), "slow, unrelated (0.98)": (slow(rng, 0.98, n), s),
        "very slow, unrelated (0.995)": (slow(rng, 0.995, n), s), "own 20-day return": (change(a, 20), s),
        "distance from own 200-day average": (a - average(a, 200), s),
        "a state in spells of 120 days": (spells(rng, 120, n), s),
        "past 20-day volatility (a real effect)": (np.sqrt(average(r * r, 20)), s)}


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


def decisions(market, values, spec, start: int, finder: int, before: int = 0) -> list[int]:
    """The finder's bars are `start` to `start + finder`; those after are held back."""
    cut = start + finder
    own = stretch(market, values, spec, start)
    known = own.units + time_units(market, spec, start)[0][np.isfinite(values[start:])][0]
    edge = time_units(market, spec, start)[0][finder]
    inside = known < edge - own.window                    # the finder's outcomes end at its cap
    own = replace(own, values=own.values[inside], outcomes=own.outcomes[inside], units=own.units[inside])
    held = stretch(market, values, spec, cut)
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
    p.add_argument("part", choices=("chance", "trend", "reversal", "slow", "rare", "effect", "activity", "sessions"))
    p.add_argument("--claim", choices=("order", "payoff"), default="order")
    p.add_argument("--entry", choices=ENTRIES, default=ENTRIES[0], help="sessions: where a return starts")
    p.add_argument("--markets", type=int, default=400)
    p.add_argument("--finder", type=int, default=2400)
    p.add_argument("--held", type=int, default=754)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--drift", type=float, default=0.0, help="activity: how far volatility wanders over years")
    p.add_argument("--before", action="store_true", help="also by the earlier rule")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if a.part == "effect" and a.before:
        p.error("effect plants what the present rule should confirm; it does not measure the earlier one")
    if a.part == "activity" and a.claim != "order":
        p.error("a volatility outcome can only claim an order")
    if a.part == "sessions":
        study(None, a, work=partial(sessions, a.finder, a.held, 200 if a.before else 0, a.claim, a.entry, a.seed))
    elif a.part == "effect":
        study(None, a, work=partial(effect, a.finder, a.held, a.claim, a.seed))
    elif a.part == "activity":
        study(partial(activity, drift=a.drift), a, horizons=(5, 20))
    else:
        study({"chance": nothing_there, "trend": partial(own_effect, size=0.05), "rare": rare_gains,
               "reversal": partial(own_effect, size=-0.05), "slow": partial(slow_effect, size=0.15)}[a.part], a)


if __name__ == "__main__":
    main()
