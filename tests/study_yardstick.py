"""How much is left for a formula that only restates persistence, once the yardstick for volatility
and volume is taken out, and how much of a planted effect. For the figures in docs/measurements.md:

    OMP_NUM_THREADS=1 uv run python -m tests.study_yardstick [markets]

On these made-up markets volatility and volume wander at one or two speeds and nothing else is in
them, except in the planted ones: there a value known at each bar raises the bars after it."""
from __future__ import annotations

import sys
from dataclasses import replace

import numpy as np
import pandas as pd

from engine.measure import partial_spearman, spearman
from engine.outcomes import FIRST_DEFINITION, OutcomeSpec, baseline_values, outcome_values
from engine.sandbox.market import FIELDS, MarketData


def wander(rng, n: int, memory: float, size: float) -> np.ndarray:
    """A first-order autoregression with this standard deviation."""
    x = size * rng.normal(size=n)
    x[1:] *= np.sqrt(1 - memory ** 2)
    for t in range(1, n):
        x[t] += memory * x[t - 1]
    return x


SPEEDS = {"one speed": ((0.98, 0.5),), "two speeds": ((0.99, 0.4), (0.8, 0.35))}


def market(rng, n: int, speeds, planted: float = 0.0) -> tuple[MarketData, np.ndarray]:
    """Daily bars of one fund, and the value that is planted (or has no effect, at 0)."""
    known = wander(rng, n, 0.9, 1.0)
    level = sum(wander(rng, n, m, s) for m, s in speeds) + planted * np.r_[0.0, known[:-1]]
    close = 50.0 * np.exp(np.cumsum(0.01 * np.exp(level) * rng.normal(size=n)))
    volume = 1e6 * np.exp(level + 0.3 * rng.normal(size=n))
    arrays = {f: close[:, None].copy() for f in FIELDS} | {"volume": volume[:, None]}
    return MarketData(np.arange(n), False, ["AAA"], arrays), known


def market_5m(rng, sessions: int, speeds, planted: float = 0.0) -> tuple[MarketData, np.ndarray]:
    """Five-minute bars, busier near the open and the close. The first speed is that of the days."""
    lengths = np.where(np.arange(sessions) % 30 == 29, 42, 78)
    n, day = int(lengths.sum()), np.repeat(np.arange(sessions), lengths)
    place = np.concatenate([np.arange(1, k + 1) for k in lengths])
    clock = {"session": 19000 + day, "since_open": place, "to_close": lengths[day] - place}
    known = wander(rng, n, 0.9, 1.0)
    level = wander(rng, sessions, *speeds[0])[day] + sum(wander(rng, n, m, s) for m, s in speeds[1:])
    level = level + planted * np.r_[0.0, known[:-1]]
    shape = 1.0 + 1.5 * ((place - 39) / 39.0) ** 2
    close = 50.0 * np.exp(np.cumsum(0.0008 * shape * np.exp(level) * rng.normal(size=n)))
    volume = 1e4 * shape * np.exp(level + 0.3 * rng.normal(size=n))
    arrays = {f: close[:, None].copy() for f in FIELDS} | {"volume": volume[:, None], "open": np.r_[50.0, close[:-1]][:, None]}
    return MarketData((19000 + day) * 1440 + 570 + 5 * place, True, ["AAA"], arrays, clock=clock), known


def restated(m: MarketData, spec: OutcomeSpec) -> dict[str, np.ndarray]:
    """Formulas that say no more than that things go on as they were."""
    size = (m.column("AAA", "volume") if spec.kind == "forward_volume"
            else np.abs(np.diff(np.log(m.column("AAA", "close")), prepend=np.nan)))
    s = pd.Series(size)
    if m.clock is None:
        out = {f"mean {k}": s.rolling(k).mean() for k in (5, 10, 20, 60)}
        out |= {f"root {k}": (s * s).rolling(k).mean() ** 0.5 for k in (5, 10, 20)}
        out |= {f"smooth {k}": s.ewm(span=k, min_periods=k).mean() for k in (5, 10, 20, 40)}
        return {k: v.to_numpy() for k, v in out.items()}
    usual = baseline_values(m, replace(spec, definition=FIRST_DEFINITION))
    place = pd.Series(m.clock["since_open"])
    relative = s / s.groupby(place).transform(lambda v: v.shift(1).expanding(10).mean())
    out = {f"mean {k}": relative.rolling(k, min_periods=1).mean() * usual for k in (6, 26, 78, 390)}
    out |= {f"smooth {k}": relative.ewm(span=k).mean() * usual for k in (6, 26, 78)}
    return {k: np.asarray(v) for k, v in out.items()}


def added(x, y, baseline) -> float:
    """What the partial rank correlation gives x once the baseline is taken out."""
    use = np.isfinite(x) & np.isfinite(y) & np.isfinite(baseline)
    return partial_spearman(x[use], y[use], [baseline[use]]) or 0.0      # none left: x is the baseline


def study(make, spec: OutcomeSpec, markets: int, seed: int = 1) -> dict:
    """Averages over markets, for the first yardstick and today's: the most any restated formula
    adds, their mean, the planted value's share, and the yardstick's own rank correlation."""
    seen: dict = {}
    for i in range(markets):
        m, known = make(np.random.default_rng([seed, i]))
        y = outcome_values(m, spec)
        formulas = restated(m, spec)
        for name, s in (("before", replace(spec, definition=FIRST_DEFINITION)), ("now", spec)):
            b = baseline_values(m, s)
            use = np.isfinite(y) & np.isfinite(b)
            row = {**{k: added(x, y, b) for k, x in formulas.items()}, "value": added(known, y, b),
                   "yardstick": spearman(b[use], y[use])}
            seen.setdefault(name, []).append(row)
    out = {}
    for name, rows in seen.items():
        mean = pd.DataFrame(rows).mean()
        rest = mean.drop(["value", "yardstick"])
        out[name] = {"most": float(rest.max()), "mean": float(rest.mean()), "value": float(mean["value"]),
                     "yardstick": float(mean["yardstick"])}
    return out


def cases(bars: int = 2500, sessions: int = 500):
    for speed, speeds in SPEEDS.items():
        for kind in ("forward_volatility", "forward_downside_volatility", "forward_volume"):
            for h in (1, 5, 20):
                yield (f"daily, {speed}, {kind}, {h}", lambda rng, p=0.0, s=speeds: market(rng, bars, s, p),
                       OutcomeSpec(kind, "AAA", h))
    for speed, speeds in SPEEDS.items():
        for kind in ("forward_volatility", "forward_volume"):
            for window, h in (("bars", 12), ("to_close", None)):
                yield (f"5m, {speed}, {kind}, {h or window}", lambda rng, p=0.0, s=speeds: market_5m(rng, sessions, s, p),
                       OutcomeSpec(kind, "AAA", h, None, window))


if __name__ == "__main__":
    markets = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    print(f"{markets} markets each. Restated formulas: most / mean, before -> now. Planted value, before -> now")
    for name, make, spec in cases():
        few = max(3, markets // 4) if spec.window else markets
        plain, planted = study(make, spec, few), study(lambda rng: make(rng, 0.25), spec, few)
        b, a = plain["before"], plain["now"]
        print(f"{name:52s} {b['most']:.2f} / {b['mean']:.2f} -> {a['most']:.2f} / {a['mean']:.2f}   planted "
              f"{planted['before']['value']:.2f} -> {planted['now']['value']:.2f}   (no effect {a['value']:+.2f})   yardstick "
              f"{b['yardstick']:.2f} -> {a['yardstick']:.2f}", flush=True)
