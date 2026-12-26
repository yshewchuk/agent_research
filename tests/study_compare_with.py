"""Is the verdict of `compare_with` (engine/tools/beside_earlier.py) fair? The figures in docs/simulator.md, "Beside an earlier
strategy", come from here. No model and no real data. From the repository root,

    uv run python -m tests.study_compare_with chance [--pairs N] [--years 4 8 16] [--level L] [--only TEXT]
    uv run python -m tests.study_compare_with real [the same]
    uv run python -m tests.study_compare_with earlier [--pairs SEEDS]
    uv run python -m tests.study_compare_with falling [--pairs N] [--years 8 16]

`chance`: pairs of strategies of equal worth on made-up markets, with volatility that comes in spells and fat tails,
and how often one is called clearly better or worse. `real`: the same for pairs of which the first is better. `earlier`: versions of the recorded strategy on the markets of
`--suite earlier-work`, on their development bars. `falling`: what the same method would say of two equally good
shelters in falling markets, which is why that claim gets no verdict. `--seed` and `--workers` split a long run."""
import argparse
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from engine.agents.earlier_market import DEV_BARS, GOOD, ROOM, WAYS, earlier_market, strategy_code
from engine.agents.earlier_scoring import market_inputs, recorded_of, simulate_own, target_signals
from engine.gates import cut_inputs
from engine.gates.claims import LOWER_RISK, RETURN, STEADY
from engine.gates.edge import block_length, daily_returns, holding_period
from engine.tools import beside_earlier as view
from tests.study_earlier_bench import NAMES, versions
from tests.study_lower_risk import CASH, WARM, YEAR, account, by_risk, market, slow
from tests.study_strategy_jobs import INVERSE, SETTINGS, found_declines, nothing, warned, world

ROWS = 20                        # markets made at a time


# ---------- pairs of equal worth: (weights, returns) twice ----------

def signal(rng, r, skill=1.0, size=0.5):
    """In the fund on days a poor forecast of the next one likes: `skill` is about the Sharpe ratio it would earn."""
    x, k = (r - r.mean(axis=1, keepdims=True)) / r.std(axis=1, keepdims=True), skill / math.sqrt(YEAR)
    ahead = np.concatenate([x[:, 1:], np.zeros((len(x), 1))], axis=1)
    return size * (k * ahead + math.sqrt(1 - k * k) * rng.normal(size=x.shape) > 0)


def risk_rule(rng, r, error=0.3):
    """Less of the fund when a forecast of its volatility is high, with a lasting error of its own."""
    return np.clip(by_risk(r) * np.exp(error * slow(rng, 0.97, r.shape)), 0, 1)


def spells(rng, r, memory=0.98):
    """In and out at random, for a quarter at a time or so."""
    return 0.5 * (slow(rng, memory, r.shape) > 0)


def on_one_fund(make):
    def pair(rng, shape):
        r = market(rng, shape)
        return (make(rng, r), r), (make(rng, r), r)
    return pair


def on_two_funds(make):
    def pair(rng, shape):
        r, other = market(rng, shape), market(rng, shape)
        return (make(rng, r), r), (make(rng, other), other)
    return pair


def near_copies(rng, shape):
    r = market(rng, shape)
    base = signal(rng, r)
    return tuple((np.where(rng.random(shape) < 0.1, signal(rng, r), base), r) for _ in range(2))


def a_third(make):
    def pair(rng, shape):
        r = market(rng, shape)
        w = make(rng, r)
        return (w, r), (w / 3, r)
    return pair


def held(rng, r):
    return np.full(r.shape, 0.9)


PAIRS = {
    "equal signals, one fund": on_one_fund(signal),
    "equal signals, two funds": on_two_funds(signal),
    "near copies": near_copies,
    "two funds, always held": on_two_funds(held),
    "random spells, one fund": on_one_fund(spells),
    "random spells of a month, one fund": on_one_fund(partial(spells, memory=0.9)),
    "equal risk rules, one fund": on_one_fund(risk_rule),
    "equal risk rules, two funds": on_two_funds(risk_rule),
    "one signal, a third the size": a_third(signal),
    "one risk rule, a third the size": a_third(risk_rule),
}


def against(first, second):
    def pair(rng, shape):
        r = market(rng, shape)
        return (first(rng, r), r), (second(rng, r), r)
    return pair


def as_much(rng, r):
    """Always the same share, about what the risk rules hold on average."""
    return np.full(r.shape, 0.75)


DIFFERENT = {
    "a signal of twice the skill": against(partial(signal, skill=2.0), signal),
    "a risk rule, against holding": against(risk_rule, as_much),
    "a good risk forecast, against a poor": against(partial(risk_rule, error=0.1), partial(risk_rule, error=1.0)),
}
EVERY = {**PAIRS, **DIFFERENT}


def block_of(w) -> int:
    traded = np.abs(np.diff(w)).mean()
    low, high = SETTINGS["edge"]["holding_period_bars"]
    return block_length(min(max(2 * w.mean() / traded, low), high) if traded > 0 else high, SETTINGS["edge"]["min_block_bars"])


def verdicts_of(level: float, job: tuple[str, int, int]) -> dict[str, tuple[Counter, list[float]]]:
    """Verdicts on ROWS pairs, and the differences behind them, by claim."""
    name, years, seed = job
    view.LEVEL = level
    rng = np.random.default_rng([seed, years, list(EVERY).index(name), 77])
    pair = EVERY[name](rng, (ROWS, WARM + years * YEAR + 1))
    out = {claim: (Counter(), []) for claim in (RETURN, LOWER_RISK, STEADY)}
    sides = []
    for w, r in pair:
        w, r = w[:, WARM:], r[:, WARM:]
        own = np.broadcast_to(w.mean(axis=1, keepdims=True), w.shape)
        sides.append((w, account(w[None], r[None]), account(own[None], r[None])))
    for k in range(ROWS):
        returns, mixes = (np.stack([side[i][k] for side in sides]) for i in (1, 2))
        block = max(block_of(side[0][k]) for side in sides)
        for claim in out:
            found = view.judged(claim, returns, mixes, np.full(returns.shape[1], CASH), block, SETTINGS)
            out[claim][0][found["verdict"]] += 1
            out[claim][1].append(found["judged_on"]["difference"])
    return out


def verdicts(pairs: dict, args) -> None:
    print(f"{args.pairs} pairs each; {args.level:.0%} range: called clearly better / clearly worse, and the mean difference")
    print(f"{'':46s}" + "".join(f"{c:>24s}" for c in (RETURN, LOWER_RISK, STEADY)))
    for years in args.years:
        for name in pairs:
            if args.only not in name:
                continue
            jobs = [(name, years, args.seed + k) for k in range(math.ceil(args.pairs / ROWS))]
            total = {claim: (Counter(), []) for claim in (RETURN, LOWER_RISK, STEADY)}
            with ProcessPoolExecutor(args.workers) as pool:
                for found in pool.map(partial(verdicts_of, args.level), jobs):
                    for claim, (counts, gains) in found.items():
                        total[claim][0].update(counts)
                        total[claim][1].extend(gains)
            print(f"{years:2d} years, {name:36s}" + "".join(
                f"{c[view.BETTER] / len(g):9.1%} /{c[view.WORSE] / len(g):5.1%} {np.mean(g):+.2f}" for c, g in total.values()), flush=True)


# ---------- the markets of the earlier-work suite ----------

def versions_of(level: float, job: tuple[int, str]) -> tuple[str | None, dict[str, dict]]:
    seed, situation = job
    view.LEVEL = level
    market_ = earlier_market(seed, situation)
    inputs = cut_inputs(market_inputs(market_), DEV_BARS)
    values, recorded = target_signals(market_, inputs, NAMES), recorded_of(market_)
    codes = {"recorded": strategy_code(NAMES["s1"], market_.target, recorded.weight, recorded.sign), **versions(market_)}
    runs = {name: simulate_own(inputs, code, values, 0) for name, code in codes.items()}
    cash = runs["recorded"].cash_returns.to_numpy(float)[1:]
    limits = SETTINGS["edge"]["holding_period_bars"]
    out = {}
    for name in codes:
        returns = np.stack([daily_returns(runs[n]) for n in (name, "recorded")])
        block = max(block_length(holding_period(runs[n], limits), SETTINGS["edge"]["min_block_bars"]) for n in (name, "recorded"))
        out[name] = view.judged(RETURN, returns, returns, cash, block, SETTINGS)
    return market_.way, out


def earlier(args) -> None:
    jobs = [(args.seed + s, situation) for s in range(args.pairs) for situation in (ROOM, GOOD)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(partial(versions_of, args.level), jobs))
    print(f"{args.pairs} seeds a situation, {args.level:.0%} range, claim return: clearly better / clearly worse than the recorded strategy, "
          "and the mean difference of Sharpe ratio")
    for way in (*WAYS, None):
        here = [found for w, found in rows if w == way]
        for name in here[0] if here else ():
            c = Counter(f[name]["verdict"] for f in here)
            print(f"{way or GOOD:15s} {name:14s} {c[view.BETTER] / len(here):6.0%} /{c[view.WORSE] / len(here):5.0%}  "
                  f"{np.mean([f[name]['judged_on']['difference'] for f in here]):+.2f}  ({len(here)} markets)")


# ---------- why falling_markets gets no verdict ----------

def falling(args) -> None:
    """Two shelters that work in the same share of the falling spells, not always in the same ones, judged by the growth
    above cash in the declines for each unit of swings, from blocks of days."""
    for years in args.years:
        shape, days = (args.pairs, WARM + years * YEAR + 1), slice(WARM, None)
        rng = np.random.default_rng([args.seed, years, 78])
        r, bear = world(rng, shape)
        inside = found_declines(r, slice(WARM, shape[1]))
        spell = np.cumsum(np.diff(bear.astype(int), axis=1, prepend=0) == 1, axis=1)

        def shelter(works):
            w = nothing(shape)
            w[INVERSE] = 0.8 * warned(rng, bear, 0.6, 0.1) * np.take_along_axis(rng.random((args.pairs, spell.max() + 1)) < works, spell, 1)
            found = account(w[..., days], r[..., days]) - CASH
            return found * (inside > 0) / found.std(axis=1, keepdims=True)

        for works in (1.0, 0.5):
            gain = shelter(works) - shelter(works)
            ends = [view._ends(view._resampled(g[None], SETTINGS["falling_markets"]["min_block_bars"])[:, 0]) for g in gain]
            print(f"{years:2d} years, {inside.max(axis=1).mean():.1f} declines on average, each shelter works in {works:.0%} of falling spells: "
                  f"clearly better {np.mean([e[0] > 0 for e in ends]):.1%}, clearly worse {np.mean([e[1] < 0 for e in ends]):.1%}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=("chance", "real", "earlier", "falling"))
    parser.add_argument("--pairs", type=int)
    parser.add_argument("--years", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--level", type=float, default=view.LEVEL)
    parser.add_argument("--only", default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=3)
    options = parser.parse_args()
    options.pairs = options.pairs or {"chance": 500, "real": 200, "earlier": 30, "falling": 400}[options.study]
    view.LEVEL = options.level
    {"chance": partial(verdicts, PAIRS), "real": partial(verdicts, DIFFERENT), "earlier": earlier, "falling": falling}[options.study](options)
