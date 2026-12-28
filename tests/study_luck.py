"""How often does the best of a `study` table pass its stated luck when nothing is there?

    uv run python tests/study_luck.py CASE [MARKETS] [BARS] [HORIZON]

CASE is one of CASES or TOGETHER, several with commas between them, `all`, `together`, or `evidence`: how
many separate funds a pool states it is worth, against the number that many markets show.

Not a test: it takes about a minute a case and prints one line. tests/test_study.py checks a few of the
cases on fewer markets, and docs/measurements.md gives the figures. Every market is made up here:
funds that move together, fat-tailed returns, quiet and wild stretches, and no value that says
anything about what comes later. About 5% should pass."""
from __future__ import annotations

import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.sandbox import study, ta  # noqa: E402
from engine.sandbox.market import FIELDS, MarketData  # noqa: E402

FUNDS = [letter * 3 for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]


def returns(rng, n: int, funds: int, calm: bool = False, alike: float = 0.75) -> np.ndarray:
    """One-bar returns: a shared part (`alike` of the size) and a part of each fund's own, fat tails,
    and (unless calm) a size that wanders over months, the same for every fund."""
    size = 0.0
    sizes = np.empty(n)
    for t, e in enumerate(rng.normal(size=n)):
        size = 0.985 * size + 0.1 * e
        sizes[t] = size
    scale = 1.0 if calm else np.exp(sizes - sizes.var() / 2)[:, None]
    shared, own = rng.standard_t(5, size=(n, 1)), rng.standard_t(5, size=(n, funds))
    return 0.008 * scale * (alike * shared + (0.66 if alike == 0.75 else np.sqrt(1.0 - alike ** 2)) * own)


def market(rng, n: int = 2000, funds: int = 5, late: tuple = (), sessions: int = 0, alike: float = 0.75) -> MarketData:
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
    r = returns(rng, n, funds, alike=alike)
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


def per_fund(data, x) -> pd.DataFrame:
    return pd.DataFrame(x, index=data.days, columns=data.symbols)


def group(data, h):
    return {"kind": "forward_group_return", "symbols": data.symbols, "horizon": h}


def every_pair(data, h) -> dict:
    return {"kind": "forward_relative_return", "pairs": list(combinations(data.symbols, 2)), "horizon": h}


def of_pairs(outcome: dict, make) -> pd.DataFrame:
    """A column for each pair of the outcome, named as `study` wants it."""
    return pd.DataFrame({f"{a}-{b}": make(a, b) for a, b in outcome["pairs"]})


def ret(data, h, funds=None):
    return {"kind": "forward_return", "symbol": funds or data.symbols, "horizon": h}


def stated(luck) -> None:
    """A table that states no luck at all has not been tested, and must not count as one that did not pass."""
    if not np.isfinite(np.asarray(luck, dtype=float)).any():
        raise ValueError("no luck level is stated: give the case more bars (five-minute cases need 40 sessions of 78)")


def passes(table: pd.DataFrame, statistic: str = "rank_correlation") -> bool:
    stated(table["luck"])
    statistic = "partial_" + statistic if "partial_" + statistic in table else statistic
    return bool((table[statistic].abs() > table["luck"]).any())


def any_figure(table: pd.DataFrame) -> bool:
    """The figures of a table over several funds: each stands in the row of its luck."""
    if "partial_rank_correlation" in table:
        return passes(table)
    pairs = [(c, m) for c, m in (("difference", "luck"), ("rank_correlation", "luck"), ("mean", "mean_luck"))
             if c in table and m in table and not (c == "rank_correlation" and "difference" in table)]
    return any([passes(table.rename(columns={m: "luck", "luck": "_"} if m != "luck" else {}), c) for c, m in pairs])


def by_level(table: pd.DataFrame) -> bool:
    stated(table["luck"])
    whole = table.loc["all", "mean"]
    return bool(((table["mean"] - whole).abs() > table["luck"]).any())


def by_state(table: pd.DataFrame) -> bool:
    stated(table.loc["luck", ["mean", "rank_correlation"]])
    return any(abs(table.loc["difference", c]) > table.loc["luck", c] for c in ("mean", "rank_correlation"))


def together(name: str, rng, n: int, h: int) -> pd.DataFrame:
    """Calls over ten funds: `group` ranks them each day, `pool` makes one calculation in each. The end
    of a name changes the market: `alike`, funds that hardly differ; `apart`, that share nothing;
    `late`, four of them that start late."""
    what, _, funds = name.partition(":")
    d = market(rng, n, funds=10, late=(0.7, 0.6, 0.5, 0.2) if funds == "late" else (),
               alike={"alike": 0.97, "apart": 0.0}.get(funds, 0.75)).view()
    close, outcome = d.frame(), group(d, h) if what.startswith("group") else ret(d, h)
    pool = {} if what.startswith("group") else {"pool": "only" if what.endswith("only") else True}
    what = what.split("_")[1]
    if what in ("fast", "slow"):
        x = [per_fund(d, unrelated(rng, n, 10, {"fast": 0.0, "slow": 0.99}[what])) for _ in range(1 if pool == {"pool": True} else 8)]
        return study.screen(d, {f"v{i}": v for i, v in enumerate(x)}, outcome, **pool)
    if what == "fixed":                            # rankings that never change
        x = {f"v{i}": per_fund(d, np.tile(rng.normal(size=10), (n, 1))) for i in range(4)}
        return study.screen(d, x, outcome, **pool)
    if what == "own":
        return study.screen(d, {"a": ta.roc(close, 5), "b": ta.zscore(close, 20), "c": ta.rsi(close, 14)}, outcome, **pool)
    if what == "beyond":                           # own past, beyond the engine's baseline
        x = {"a": ta.roc(close, 10), "b": ta.zscore(close, 20), "c": ta.zscore(close, 120), "d": ta.sma(close, 5) / close}
        return study.screen(d, x, outcome, beyond="baseline", **pool)
    if what == "ownslow":
        return study.screen(d, {"a": ta.zscore(close, 120), "b": ta.roc(close, 100), "c": ta.percent_rank(close, 250)},
                            outcome, **pool)
    if what == "volatility":
        x = ta.realized_volatility(close, 20) if hasattr(ta, "realized_volatility") else close.pct_change().rolling(20).std()
        return study.screen(d, {"a": x, "b": x.rolling(100).mean()}, outcome if not pool else {**outcome, "kind": "forward_return"}, **pool)
    if what == "latervol":                         # slow values against an outcome that is slow itself
        x = {f"v{i}": per_fund(d, unrelated(rng, n, 10, 0.98)) for i in range(3)}
        return study.screen(d, x, {**outcome, "kind": "forward_volatility"}, **pool)
    if what == "periods":
        return study.screen(d, {"a": ta.zscore(close, 20)}, outcome, periods=5, **pool)
    if what == "levels":
        return study.levels(d, ta.zscore(close, 20), outcome, 3, **pool)
    if what == "cuts":
        return study.levels(d, {"x": ta.zscore(close, 20), "y": ta.roc(close, 60)}, outcome, {"x": [-1.0, 1.0], "y": [0.0]}, **pool)
    if what == "states":
        on = series(d, spells(rng, n, 60.0))
        return study.states(d, on, outcome, value=ta.zscore(close, 10), **pool)
    if what == "ownstates":
        return study.states(d, close > ta.sma(close, 100), outcome, value=ta.zscore(close, 10), **pool)
    raise ValueError(f"unknown case {name}")


def case(name: str, rng, n: int, h: int) -> bool:
    if name.startswith(("pairs", "funds")):             # ten funds: every pair by its own past, or every fund's by every other's
        d = market(rng, n, funds=10).view()
        close, every = d.frame(), every_pair(d, h)
        if name == "funds_across":
            return passes(study.screen(d, ta.zscore(close, 20), ret(d, h)))
        ratio = of_pairs(every, lambda a, b: close[a] / close[b])
        values = {"a": ta.roc(ratio, 5), "b": ta.zscore(ratio, 20), "c": ta.rsi(ratio, 14)}
        if name == "pairs_unrelated":
            values = {k: pd.DataFrame(rng.normal(size=v.shape), v.index, v.columns) for k, v in values.items()}
        return passes(study.screen(d, values, every, same_fund=True, beyond="baseline" if name == "pairs_beyond" else None))
    if name.startswith(("group", "pool")):
        return any_figure(together(name, rng, n, h))
    late = (0.8, 0.5) if name == "late_starts" else ()
    d = market(rng, n, late=late, sessions=n // 78 if name.startswith("five_minute") else 0).view()
    close = d.frame()
    own = close[d.symbols[:3]]
    if name == "unrelated_fast":
        return passes(study.screen(d, frame(d, unrelated(rng, n, 8, 0.0)), ret(d, h)))
    if name == "unrelated_slow":
        return passes(study.screen(d, frame(d, unrelated(rng, n, 8, 0.98)), ret(d, h)))
    if name in ("own_past", "late_starts"):
        own = close[d.symbols[-3:]] if late else own
        return passes(study.screen(d, {"a": ta.roc(own, 5), "b": ta.zscore(own, 20), "c": ta.rsi(own, 14)}, ret(d, h)))
    if name == "own_slow":
        return passes(study.screen(d, {"a": ta.zscore(own, 120), "b": ta.roc(own, 100), "c": ta.percent_rank(own, 250)},
                                   ret(d, h)))
    if name.startswith("beyond"):                  # own past, or slow values; beyond the engine's baseline and a column
        kind = {"beyond_volatility": "forward_volatility"}.get(name, "forward_return")
        x = {"a": ta.roc(own, 5), "b": ta.zscore(own, 20), "c": ta.zscore(own, 120)} if name == "beyond_own" else frame(
            d, unrelated(rng, n, 8, 0.98))
        beyond = {"engine": "baseline", "column": ta.roc(close["AAA"], 60)} if name == "beyond_two" else "baseline"
        return passes(study.screen(d, x, {**ret(d, h), "kind": kind}, beyond=beyond))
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
                  "five_minute_night": {"window": "overnight"}}[name.removesuffix("_beyond")]
        values = {"a": ta.roc(own, 12), "b": own / ta.session(own, clock, "first", 0) - 1,
                  "c": ta.roc(own, 390), "d": ta.same_time(d.series("AAA", "volume"), clock, 10)["ratio"]}
        return passes(study.screen(d, values, {"kind": "forward_return", "symbol": d.symbols[:3], **window},
                                   beyond="baseline" if name.endswith("_beyond") else None))
    raise ValueError(f"unknown case {name}")


CASES = ("unrelated_fast", "unrelated_slow", "own_past", "own_slow", "price_level", "late_starts", "volatility",
         "by_period", "nearby", "levels", "two_values", "path", "states_60", "states_250", "states_own",
         "five_minute_bars", "five_minute_close", "five_minute_night", "beyond_own", "beyond_slow", "beyond_two",
         "beyond_volatility", "five_minute_close_beyond", "pairs_unrelated", "pairs_own", "pairs_beyond",
         "funds_across")
TOGETHER = ("group_fast", "group_slow", "group_fixed", "group_own", "group_ownslow", "group_volatility", "group_periods",
            "group_levels", "group_cuts", "group_states", "group_beyond", "pool_beyond", "pool_beyond_only", "pool_fast", "pool_slow", "pool_slow_only", "pool_own", "pool_own_only",
            "pool_ownslow_only", "pool_latervol_only", "pool_periods_only", "pool_levels", "pool_levels_only", "pool_cuts_only",
            "pool_states_only", "pool_ownstates_only")


def share_passing(name: str, markets: int, n: int, h: int, seed: int = 11) -> float:
    rng = np.random.default_rng(seed)
    return float(np.mean([case(name, rng, n, h) for _ in range(markets)]))


def evidence(alike: float, markets: int, n: int, h: int, funds: int = 8, seed: int = 5) -> tuple[float, float]:
    """(the separate funds a pool is worth, the average it states). The first is counted from how far the
    figures of single funds and of the pool stray over many markets with nothing there."""
    rng, pool, each, said = np.random.default_rng(seed), [], [], []
    for _ in range(markets):
        d = market(rng, n, funds=funds, alike=alike).view()
        t = study.screen(d, ta.roc(d.frame(), 10), ret(d, h), pool=True)
        pool.append(t["rank_correlation"].iloc[0])
        each.append(t["rank_correlation"].iloc[1:].to_numpy())
        said.append(t["independent"].iloc[0] / t["independent"].iloc[1:].mean())
    return float((np.sqrt(np.mean(np.square(each), axis=0)).mean() / np.sqrt(np.mean(np.square(pool)))) ** 2), float(np.mean(said))


if __name__ == "__main__":
    asked = {"all": CASES, "together": TOGETHER}.get(sys.argv[1]) or sys.argv[1].split(",")
    markets, n, h = (int(sys.argv[i]) if len(sys.argv) > i else d for i, d in ((2, 300), (3, 2000), (4, 5)))
    if asked == ["evidence"]:
        for alike in (0.0, 0.75, 0.97):
            print("shared part %.2f: worth %.1f funds, states %.1f" % (alike, *evidence(alike, markets, n, h)), flush=True)
        asked = []
    for name in asked:
        began = time.time()
        share = share_passing(name, markets, n, h)
        print(f"{name:26s} bars {n:6d} horizon {h:3d}: {share:6.1%} pass (+-{np.sqrt(0.05 * 0.95 / markets):.1%}), "
              f"{markets} markets, {time.time() - began:.0f} s", flush=True)
