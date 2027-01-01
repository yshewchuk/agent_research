"""How often a signal that ranks a group is confirmed on made-up markets: by chance, with a faint
effect in every fund, and what the reply shows in the two traps. From the repository root,
uv run python -m tests.study_groups [chance|looks|power|sizes|traps] [--markets N] [--horizons 20 40 60] [--first 0]. `looks`:
how often the finder's own range lies on one side of zero with nothing there, and how often that is held up later. The market functions are shared
with tests/test_groups.py, which runs a small part of it."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from engine.confirmation import CONFIRMED, confirmation
from engine.groups import daily_correlations, date_range, group_baselines, group_outcomes, measure_group
from engine.outcomes import GroupSpec, trailing_volatility
from engine.sandbox.market import FIELDS, MarketData

FINDER, HELD = 1512, 504
DAY = 0.01                                # one day's typical move
NAMES = tuple("ABCDEFGHIJ")


def returns(rng, funds=6, common=0.0, betas=None, drift=0.0, bars=FINDER + HELD) -> np.ndarray:
    """Daily returns with fat tails. `common` is the share of a fund's variance that all share."""
    shared = rng.standard_t(5, size=(bars, 1)) / np.sqrt(5 / 3) * DAY + drift
    own = rng.standard_t(5, size=(bars, funds)) / np.sqrt(5 / 3) * DAY
    r = np.sqrt(common) * shared + np.sqrt(1 - common) * own
    return r if betas is None else r * np.asarray(betas)


def market_of(r: np.ndarray) -> tuple[MarketData, tuple[str, ...]]:
    """A market whose opens are the closes before them, so forward_return at a horizon of 1 from
    bar t is the move of bar t + 1."""
    close = 100 * np.exp(np.cumsum(r, axis=0))
    names = NAMES[:r.shape[1]]
    arrays = {f: np.full(r.shape, np.nan) for f in FIELDS}
    arrays["close"], arrays["open"] = close, np.vstack([close[:1], close[:-1]])
    return MarketData(np.arange(len(r)), False, list(names), arrays, "disguised"), names


def own_effect(rng, r: np.ndarray, size: float, funds) -> np.ndarray:
    """Noise that has a correlation of `size` with the next move of each of `funds`. Changes `r`."""
    s = rng.normal(size=r.shape)
    for f in funds:
        r[1:, f] = np.sqrt(1 - size ** 2) * r[1:, f] + size * DAY * s[:-1, f]
    return s


def finders(values, market, spec) -> np.ndarray:
    """Each day's rank correlation on the finder's bars."""
    own = group_outcomes(market, spec)[:FINDER].copy()
    own[-spec.horizon - 1:] = np.nan                         # the finder's outcomes end at its cap
    return daily_correlations(values[:FINDER], own)


def confirmed(values, market, spec, samples=1000) -> bool:
    """The rule of a finder run: the last bars held back, both stretches measured apart."""
    y = group_outcomes(market, spec)
    found = finders(values, market, spec).mean()
    later = date_range(daily_correlations(values[FINDER:], y[FINDER:]), spec.horizon, samples=samples)
    card = {"measurements": {"rank_correlation": found}, "unseen": {"measurements": {"rank_correlation_range_90": later}}}
    return confirmation(card)["status"] == CONFIRMED


def finder_reply(values, market, spec, samples=300) -> dict:
    """What test_signal would measure on the finder's bars."""
    cut = MarketData(market.keys[:FINDER], False, market.symbols, {f: a[:FINDER] for f, a in market.arrays.items()},
                     "disguised")
    return measure_group(values[:FINDER], group_outcomes(cut, spec), group_baselines(cut, spec), cut.labels(), False,
                         spec, samples=samples)


# ---------- chance ----------

MARKETS = {"independent": {}, "a strong common move": {"common": 0.8},
           "one fund twice as volatile": {"common": 0.8, "betas": [2, 1, 1, 1, 1, 1]}}
SIGNALS = ("new every day", "slow noise", "past 60-day return")


def meaningless(kind: str, rng, r: np.ndarray) -> np.ndarray:
    if kind == "new every day":
        return rng.normal(size=r.shape)
    if kind == "slow noise":
        x = rng.normal(size=r.shape)
        x[0] *= 7
        for t in range(1, len(x)):
            x[t] += 0.99 * x[t - 1]
        return x
    c, s = np.cumsum(r, axis=0), np.full(r.shape, np.nan)
    s[60:] = c[60:] - c[:-60]
    return s


def looks(market: str, kind: str, horizon: int, seed: int) -> list[bool]:
    """[looks strong to the finder, held up later]"""
    rng = np.random.default_rng([seed, horizon, list(MARKETS).index(market), SIGNALS.index(kind)])
    r = returns(rng, **MARKETS[market])
    m, names = market_of(r)
    spec, values = GroupSpec(names, horizon), meaningless(kind, rng, r)
    low, high = date_range(finders(values, m, spec), horizon, samples=300)
    return [not low <= 0 <= high, confirmed(values, m, spec, 300)]


def chance(market: str, kind: str, horizon: int, seed: int) -> bool:
    rng = np.random.default_rng([seed, horizon, list(MARKETS).index(market), SIGNALS.index(kind)])
    r = returns(rng, **MARKETS[market])
    m, names = market_of(r)
    return confirmed(meaningless(kind, rng, r), m, GroupSpec(names, horizon))


def power(funds: int, common: float, seed: int) -> bool:
    """A rank correlation of about 0.05 between each fund's own value and its next move."""
    rng = np.random.default_rng([seed, funds, int(10 * common)])
    r = returns(rng, funds, common)
    s = own_effect(rng, r, 0.05, range(funds))
    m, names = market_of(r)
    return confirmed(s, m, GroupSpec(names, 1))


# ---------- traps ----------

def one_fund(seed: int) -> dict:
    """The whole effect in fund C."""
    rng = np.random.default_rng([seed, 1])
    r = returns(rng, common=0.6)
    s = own_effect(rng, r, 0.15, [2])
    m, names = market_of(r)
    reply = finder_reply(s, m, GroupSpec(names, 1))
    without = reply["without_largest_contributor"]
    low, high = without["rank_correlation_range_90"]
    return {"looks good": reply["rank_correlation_range_90"][0] > 0, "names the fund": without["symbol"] == "C",
            "nothing left without it": low <= 0 <= high}


RISKS = {"one at twice the risk": [2, 1, 1, 1, 1, 1], "spread out": [0.5, 0.8, 1, 1.2, 1.5, 2.2]}


def riskiest_first(risks: str, window: int | None, seed: int) -> dict:
    """The funds ranked by risk (volatility over `window` bars, or the true figure) in a market
    that rises by about 30% a year."""
    rng = np.random.default_rng([seed, 2])
    m, names = market_of(returns(rng, common=0.7, betas=RISKS[risks], drift=0.0012))
    s = (np.tile(np.array(RISKS[risks], dtype=float), (len(m), 1)) if window is None else
         np.column_stack([trailing_volatility(m.column(f, "close"), window) for f in names]))
    reply = finder_reply(s, m, GroupSpec(names, 1))
    base = reply["baseline"]
    left = base["partial_rank_correlation_range_90"]
    return {"looks good": reply["rank_correlation_range_90"][0] > 0,
            "seems to add to the baselines": left is not None and left[0] > 0,
            "agreement with volatility": base["trailing_volatility"]["rank_correlation_with_signal"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("chance", "looks", "power", "sizes", "traps"))
    parser.add_argument("--markets", type=int, default=400)
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 5, 20])
    parser.add_argument("--first", type=int, default=0, help="the first market")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    seeds = range(args.first, args.first + args.markets)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        def share(work, *given):
            return np.mean(list(pool.map(partial(work, *given), seeds, chunksize=10)))

        def shares(work, *given):
            rows = list(pool.map(partial(work, *given), seeds, chunksize=5))
            return {k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0]}

        if args.part == "chance":
            for h in args.horizons:
                for market in MARKETS:
                    print(h, market, {k: f"{share(chance, market, k, h):.1%}" for k in SIGNALS}, flush=True)
        elif args.part == "looks":
            for h in args.horizons:
                for market in MARKETS:
                    for kind in SIGNALS:
                        found = np.array(list(pool.map(partial(looks, market, kind, h), seeds, chunksize=5)))
                        print(f"{market + ', ' + kind:50} h {h:3} looks strong {found[:, 0].sum():5} held up {found[:, 1].sum():5} "
                              f"both {found.all(axis=1).sum():4} of {len(found):6}", flush=True)
        elif args.part in ("power", "sizes"):
            for funds in ((6,) if args.part == "power" else (4, 5, 6, 8, 10)):
                print(funds, "funds:", f"{share(power, funds, 0.6):.1%} with a common move,",
                      f"{share(power, funds, 0.0):.1%} independent", flush=True)
        else:
            print("one fund", shares(one_fund), flush=True)
            for risks in RISKS:
                for window in (20, 60, 250, None):
                    print("riskiest first,", risks, window, shares(riskiest_first, risks, window), flush=True)


if __name__ == "__main__":
    main()
