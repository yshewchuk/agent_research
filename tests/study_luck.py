"""How often does the best of a `study` table pass its stated luck when nothing is there?

    uv run python tests/study_luck.py CASE [MARKETS] [BARS] [HORIZON]

Not a test: it takes about a minute a case and prints one line. tests/test_study.py checks a few of the
cases on fewer markets, and docs/measurements.md gives the figures. Every market is made up here:
funds that move together, fat-tailed returns, quiet and wild stretches, and no value that says
anything about what comes later. About 5% should pass."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.sandbox import study, ta  # noqa: E402
from engine.sandbox.market import FIELDS, MarketData  # noqa: E402

FUNDS = ["AAA", "BBB", "CCC", "DDD", "EEE"]


def returns(rng, n: int, funds: int, calm: bool = False) -> np.ndarray:
    """One-bar returns: a shared part and a part of each fund's own, fat tails, and (unless calm) a
    size that wanders over months, the same for every fund."""
    size = 0.0
    sizes = np.empty(n)
    for t, e in enumerate(rng.normal(size=n)):
        size = 0.985 * size + 0.1 * e
        sizes[t] = size
    scale = 1.0 if calm else np.exp(sizes - sizes.var() / 2)[:, None]
    shared, own = rng.standard_t(5, size=(n, 1)), rng.standard_t(5, size=(n, funds))
    return 0.008 * scale * (0.75 * shared + 0.66 * own)


def market(rng, n: int = 2000, funds: int = 5, late: tuple = (), sessions: int = 0) -> MarketData:
    """A made-up market. late: how much of the history has passed when each of the last funds
    starts. sessions: five-minute bars instead, of so many sessions, one in thirty of them short."""
    clock, keys = None, np.arange(n)
    if sessions:
        lengths = np.where(np.arange(sessions) % 30 == 29, 42, 78)
        n = int(lengths.sum())
        place = np.concatenate([np.arange(1, k + 1) for k in lengths])
        day = np.repeat(np.arange(sessions), lengths)
        clock = {"session": 19000 + day, "since_open": place, "to_close": lengths[day] - place}
        keys = (19000 + day) * 1440 + 570 + 5 * place
    r = returns(rng, n, funds)
    night = np.zeros_like(r)
    if sessions:                                   # wilder near the open and the close, and a move overnight
        first = clock["since_open"] == 1
        night[first] = 0.7 * returns(rng, int(first.sum()), funds)
        r *= 0.12 * (1.0 + 1.5 * ((clock["since_open"] - 39) / 39.0) ** 2)[:, None]
    close = 50.0 * np.exp(np.cumsum(r + night, axis=0))
    open_ = np.vstack([close[:1], close[:-1]]) * np.exp(night)
    wide = np.abs(rng.normal(size=(n, funds))) * np.abs(r).mean()
    volume = 1e6 * np.exp(rng.normal(size=(n, funds)) * 0.4)
    arrays = {f: close.copy() for f in FIELDS}
    arrays.update(open=open_, high=np.maximum(open_, close) * (1 + wide), low=np.minimum(open_, close) * (1 - wide),
                  volume=volume)
    for k, share in enumerate(late):
        for v in arrays.values():
            v[:int(share * n), funds - 1 - k] = np.nan
    return MarketData(keys, True, FUNDS[:funds], arrays, clock=clock)


def unrelated(rng, n: int, count: int, memory: float) -> np.ndarray:
    """Values that have nothing to do with the market but resemble each other."""
    noise = 0.8 * rng.normal(size=(n + 400, 1)) + 0.6 * rng.normal(size=(n + 400, count))
    out = np.zeros_like(noise)
    for t in range(1, len(noise)):
        out[t] = memory * out[t - 1] + noise[t]
    return out[400:]


def spells(rng, n: int, length: float) -> np.ndarray:
    """A state that has nothing to do with the market, in stretches of about `length` bars. One that
    never changes has nothing to compare, and is drawn again."""
    while True:
        on = np.cumsum(rng.random(n) < 1.0 / length) % 2 == 1
        if 0.05 < on.mean() < 0.95:
            return on


def series(data, x) -> pd.Series:
    return pd.Series(np.asarray(x), index=data.days)


def frame(data, x) -> pd.DataFrame:
    return pd.DataFrame(x, index=data.days, columns=[f"v{i}" for i in range(x.shape[1])])


def ret(data, h, funds=None):
    return {"kind": "forward_return", "symbol": funds or data.symbols, "horizon": h}


def stated(luck) -> None:
    """A table that states no luck at all has not been tested, and must not count as one that did not pass."""
    if not np.isfinite(np.asarray(luck, dtype=float)).any():
        raise ValueError("no luck level is stated: give the case more bars (five-minute cases need 40 sessions of 78)")


def passes(table: pd.DataFrame, statistic: str = "rank_correlation") -> bool:
    stated(table["luck"])
    return bool((table[statistic].abs() > table["luck"]).any())


def by_level(table: pd.DataFrame) -> bool:
    stated(table["luck"])
    whole = table.loc["all", "mean"]
    return bool(((table["mean"] - whole).abs() > table["luck"]).any())


def by_state(table: pd.DataFrame) -> bool:
    stated(table.loc["luck", ["mean", "rank_correlation"]])
    return any(abs(table.loc["difference", c]) > table.loc["luck", c] for c in ("mean", "rank_correlation"))


def case(name: str, rng, n: int, h: int) -> bool:
    late = (0.8, 0.5) if name == "late_starts" else ()
    d = market(rng, n, late=late, sessions=n // 78 if name.startswith("five_minute") else 0).view()
    close = d.frame()
    own = close[FUNDS[:3]]
    if name == "unrelated_fast":
        return passes(study.screen(d, frame(d, unrelated(rng, n, 8, 0.0)), ret(d, h)))
    if name == "unrelated_slow":
        return passes(study.screen(d, frame(d, unrelated(rng, n, 8, 0.98)), ret(d, h)))
    if name in ("own_past", "late_starts"):
        own = close[FUNDS[-3:]] if late else own
        return passes(study.screen(d, {"a": ta.roc(own, 5), "b": ta.zscore(own, 20), "c": ta.rsi(own, 14)}, ret(d, h)))
    if name == "own_slow":
        return passes(study.screen(d, {"a": ta.zscore(own, 120), "b": ta.roc(own, 100), "c": ta.percent_rank(own, 250)},
                                   ret(d, h)))
    if name == "price_level":
        return passes(study.screen(d, own, ret(d, h)))
    if name == "volatility":
        return passes(study.screen(d, frame(d, unrelated(rng, n, 8, 0.98)), {**ret(d, h), "kind": "forward_volatility"}))
    if name == "by_period":
        return passes(study.screen(d, {"a": ta.zscore(close["AAA"], 20)}, ret(d, h, ["AAA", "BBB"]), periods=5))
    if name == "nearby":
        return passes(study.nearby(d, lambda k: ta.zscore(close["AAA"], k), range(14, 27, 2), ret(d, h, "AAA")))
    if name == "levels":
        return by_level(study.levels(d, ta.zscore(close["AAA"], 20), ret(d, h, "AAA"), 5))
    if name == "two_values":
        return by_level(study.levels(d, {"x": ta.zscore(close["AAA"], 20), "y": ta.zscore(close["BBB"], 40)},
                                     ret(d, h, "AAA"), 3))
    if name == "path":
        return passes(study.path(d, ta.crossed_above(close["AAA"], ta.sma(close["AAA"], 30)), "AAA", 5, 20, "return"),
                      "difference")
    if name.startswith("states"):
        x = ta.zscore(close["AAA"], 10)
        if name == "states_own":
            on = close["AAA"] > ta.sma(close["AAA"], 200)
        else:
            on = series(d, spells(rng, n, float(name.rsplit("_", 1)[1])))
        return by_state(study.states(d, on, ret(d, h, "AAA"), value=x))
    if name.startswith("five_minute"):
        clock = d.clock()
        window = {"five_minute_bars": {"horizon": h}, "five_minute_close": {"window": "to_close"},
                  "five_minute_night": {"window": "overnight"}}[name]
        values = {"a": ta.roc(own, 12), "b": own / ta.session(own, clock, "first", 0) - 1,
                  "c": ta.roc(own, 390), "d": ta.same_time(d.series("AAA", "volume"), clock, 10)["ratio"]}
        return passes(study.screen(d, values, {"kind": "forward_return", "symbol": d.symbols[:3], **window}))
    raise ValueError(f"unknown case {name}")


CASES = ("unrelated_fast", "unrelated_slow", "own_past", "own_slow", "price_level", "late_starts", "volatility",
         "by_period", "nearby", "levels", "two_values", "path", "states_60", "states_250", "states_own",
         "five_minute_bars", "five_minute_close", "five_minute_night")


def share_passing(name: str, markets: int, n: int, h: int, seed: int = 11) -> float:
    rng = np.random.default_rng(seed)
    return float(np.mean([case(name, rng, n, h) for _ in range(markets)]))


if __name__ == "__main__":
    asked = CASES if sys.argv[1] == "all" else sys.argv[1].split(",")
    markets, n, h = (int(sys.argv[i]) if len(sys.argv) > i else d for i, d in ((2, 300), (3, 2000), (4, 5)))
    for name in asked:
        began = time.time()
        share = share_passing(name, markets, n, h)
        print(f"{name:18s} bars {n:6d} horizon {h:3d}: {share:6.1%} pass (+-{np.sqrt(0.05 * 0.95 / markets):.1%}), "
              f"{markets} markets, {time.time() - began:.0f} s", flush=True)
