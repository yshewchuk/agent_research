"""Is the verdict of `compare_with` (engine/tools/beside_earlier.py) fair? The figures in docs/simulator.md, "Beside an earlier
strategy", come from here. No model and no real data. From the repository root,

    uv run python -m tests.study_compare_with chance [--pairs N] [--years 4 8 16] [--level L] [--only TEXT]
    uv run python -m tests.study_compare_with real [the same]
    uv run python -m tests.study_compare_with earlier [--pairs SEEDS]
    uv run python -m tests.study_compare_with falling [--pairs N] [--years 8 16]

`chance`: pairs of strategies of equal worth on made-up markets, with volatility that comes in spells and fat tails, and
how often one is called clearly better or worse. `real`: the same for pairs of which the first is better. `falling`: both
for the claim `falling_markets`, on markets with falling spells. `earlier`: versions of the recorded strategy on the markets
of `--suite earlier-work`, on their development bars. `--seed` and `--workers` split a long run; the
figures for `falling` are from `--seed 1000`."""
import argparse
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from engine.agents.earlier_market import DEV_BARS, GOOD, ROOM, WAYS, sound_market, strategy_code
from engine.agents.earlier_scoring import market_inputs, recorded_of, simulate_own, target_signals
from engine.gates import cut_inputs, declines
from engine.gates.claims import FALLING, LOWER_RISK, RETURN, STEADY
from engine.gates.edge import block_length, daily_returns, holding_period
from engine.tools import beside_earlier as view
from tests.study_earlier_bench import NAMES, look, versions
from tests.study_lower_risk import CASH, WARM, YEAR, account, by_risk, market, slow
from tests.study_strategy_jobs import INVERSE, SETTINGS, STOCKS, found_declines, nothing, warned, world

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

TRULY_WORSE = -0.1               # Sharpe ratio on the unseen bars, on average over the markets of one kind


def versions_of(level: float, job: tuple[int, str]) -> tuple[str | None, dict[str, dict], dict[str, float]]:
    """(the kind of room, what is said of each version on the development bars, its true gain on the unseen bars)."""
    seed, situation = job
    view.LEVEL = level
    market_ = sound_market(seed, situation)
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
    return market_.way, out, {"recorded": 0.0, **look(job)["unseen"]}


def earlier(args) -> None:
    jobs = [(args.seed + s, situation) for s in range(args.pairs) for situation in (ROOM, GOOD)]
    with ProcessPoolExecutor(args.workers) as pool:
        show_versions(list(pool.map(partial(versions_of, args.level), jobs)), args.level)


def show_versions(rows: list, level: float) -> None:
    print(f"{level:.0%} range, claim return: clearly better / clearly worse than the recorded strategy, and the mean difference of "
          "Sharpe ratio on the development bars and on the unseen ones")
    best, worse, others = (Counter() for _ in range(3))
    for way in (*WAYS, None):
        here = [(found, true) for w, found, true in rows if w == way]
        for name in here[0][0] if here else ():
            c, gain = Counter(f[name]["verdict"] for f, _ in here), np.mean([t[name] for _, t in here])
            (best if name == way else worse if gain <= TRULY_WORSE else others).update(c)
            print(f"{way or GOOD:15s} {name:14s} {c[view.BETTER] / len(here):6.0%} /{c[view.WORSE] / len(here):5.0%}  "
                  f"{np.mean([f[name]['judged_on']['difference'] for f, _ in here]):+.2f} {gain:+.2f}  ({len(here)} markets)")
    for name, c in (("the planted better version", best), (f"versions truly worse by {-TRULY_WORSE} or more", worse)):
        print(f"{name}: better {c[view.BETTER]}, worse {c[view.WORSE]}, of {c.total()}")


# ---------- falling markets: they need a market with declines in it ----------

def shelter(rng, bear, works=1.0, right=0.6, size=0.8):
    """In the inverse fund on a noisy warning, in this share of the falling spells, drawn anew for each strategy."""
    spell = np.cumsum(np.diff(bear.astype(int), axis=1, prepend=0) == 1, axis=1)
    w = nothing(bear.shape)
    w[INVERSE] = size * warned(rng, bear, right, 0.1) * np.take_along_axis(rng.random((len(bear), spell.max() + 1)) < works, spell, 1)
    return w


def of_size(rng, bear):
    w = shelter(rng, bear)
    return w, w / 3


SHELTERS = {
    "equal": lambda rng, bear: (shelter(rng, bear), shelter(rng, bear)),
    "equal, in 3 of 4 falling spells": lambda rng, bear: (shelter(rng, bear, 0.75), shelter(rng, bear, 0.75)),
    "equal, in half of them": lambda rng, bear: (shelter(rng, bear, 0.5), shelter(rng, bear, 0.5)),
    "equal, in a quarter of them": lambda rng, bear: (shelter(rng, bear, 0.25), shelter(rng, bear, 0.25)),
    "one shelter, a third the size": of_size,
    "BETTER: in all, against half": lambda rng, bear: (shelter(rng, bear), shelter(rng, bear, 0.5)),
    "BETTER: in all, against a quarter": lambda rng, bear: (shelter(rng, bear), shelter(rng, bear, 0.25)),
    "BETTER: 80% of days, against 40%": lambda rng, bear: (shelter(rng, bear, right=0.8), shelter(rng, bear, right=0.4)),
}


def shelters_of(level: float, job: tuple[str, int, int]) -> Counter:
    name, years, seed = job
    view.LEVEL = level
    rng = np.random.default_rng([seed, years, list(SHELTERS).index(name), 78])
    r, bear = world(rng, (ROWS, WARM + years * YEAR + 1))
    days, inside = slice(WARM, r.shape[-1]), found_declines(r, slice(WARM, r.shape[-1]))
    sides = [w[..., days] for w in SHELTERS[name](rng, bear)]
    own = [np.broadcast_to(w.mean(axis=-1, keepdims=True), w.shape) for w in sides]
    s, m = (np.stack([account(w, r[..., days]) for w in which], axis=1) for which in (sides, own))
    cash, stocks = np.full(s.shape[-1], CASH), r[STOCKS][:, WARM + 1:]
    out = Counter()
    for k in range(ROWS):
        found = [declines.compare(a, b, cash, stocks[k], 10, SETTINGS, inside[k]) for a, b in zip(s[k], m[k])]
        out[view.judged(FALLING, s[k], m[k], cash, 10, SETTINGS, found)["verdict"]] += 1
    return out


def falling(args) -> None:
    print(f"{args.pairs} pairs of shelters each; {args.level:.0%} range: clearly better / clearly worse, and no verdict for too few declines")
    for years in args.years:
        for name in SHELTERS:
            if args.only in name:
                with ProcessPoolExecutor(args.workers) as pool:
                    c = sum(pool.map(partial(shelters_of, args.level), [(name, years, args.seed + k) for k in range(math.ceil(args.pairs / ROWS))]), Counter())
                judged = max(c.total() - c[None], 1)
                print(f"{years:2d} years, {name:34s} {c[view.BETTER] / judged:6.1%} /{c[view.WORSE] / judged:5.1%} of those judged; "
                      f"no verdict {c[None] / c.total():.0%}", flush=True)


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
    options.pairs = options.pairs or {"chance": 500, "real": 200, "earlier": 60, "falling": 1000}[options.study]
    view.LEVEL = options.level
    {"chance": partial(verdicts, PAIRS), "real": partial(verdicts, DIFFERENT), "earlier": earlier, "falling": falling}[options.study](options)
