"""Are the claims `steady_growth` and `falling_markets` (engine/gates/steady.py, declines.py) fair? How often
strategies pass them on made-up markets, with nothing behind them and with real skill. The figures in
docs/evaluation.md come from here. From the repository root,

    uv run python -m tests.study_strategy_jobs noskill|skill|choice|carry|carried|settings [--markets N] [--seed S]
        [--years Y] [--test-years T] [--only TEXT]
    uv run python -m tests.study_strategy_jobs full [--markets N] [--workers W]

Every market is made up. Stocks rise in long spells and fall in short, wilder ones; bonds lean the other
way; the third fund is the inverse of stocks; the fourth pays a steady premium and, on rare days, takes
it back. `full` runs the evaluator itself on simulated accounts. The others work on daily returns
and use the evaluator's own measures and rules. `choice` picks the best of the four claims after the
fact, and compares that with a claim frozen before."""
import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from statistics import NormalDist

import numpy as np
import pandas as pd

from engine.gates import (CLAIMS, FALLING, LOWER_RISK, RETURN, STEADY, Evaluation, Subject, cut_inputs, evaluate, resolve_settings,
                          stopping_at_the_first)
from engine.gates import claims, declines, steady
from engine.gates.calibration import TargetSource
from engine.gates.edge import resample_rows, t_statistics
from engine.gates.outlook import z_upper
from engine.sim.accounting import Inputs, build_inputs
from tests.study_lower_risk import CASH, COST, WARM, YEAR, account, shocks, slow

STOCKS, BONDS, INVERSE, PREMIUM = range(4)
SETTINGS = resolve_settings({"steady_growth": {"samples": 300}})
PLAIN = np.array([0.6, 0.4, 0.0, 0.0])
BARS = (2.0, z_upper(SETTINGS["evidence"]["alpha_holdout"]))


# ---------- markets ----------

def bears(rng, shape, up=420, down=110) -> np.ndarray:
    """Days on which stocks are in a falling spell: about a fifth of them, in spells of months."""
    now, out, u = rng.random(shape[0]) < down / (up + down), np.empty(shape, bool), rng.random(shape)
    for day in range(shape[1]):
        now = np.where(now, u[:, day] >= 1 / down, u[:, day] < 1 / up)
        out[:, day] = now
    return out


def world(rng, shape, spells=True, crash_every=5.0) -> tuple[np.ndarray, np.ndarray]:
    """(daily returns of the four funds, the falling spells). Without `spells` stocks drift evenly, so no rule
    can tell when they will fall."""
    bear, z = bears(rng, shape), shocks(rng, shape)
    v = 0.15 / math.sqrt(YEAR) * np.exp(0.35 * slow(rng, 0.985, shape) - 0.12) * np.where(bear, 1.5, 0.85)
    stocks = (np.where(bear, -0.32, 0.18) if spells else 0.07) / YEAR + v * z
    vb = 0.07 / math.sqrt(YEAR) * np.exp(0.3 * slow(rng, 0.99, shape) - 0.09)
    bonds = 0.035 / YEAR + vb * (-0.2 * z + math.sqrt(0.96) * shocks(rng, shape))
    # the fourth fund earns nothing over cash: a steady premium, twice its own volatility, that is exactly what
    # its rare crashes of 20% cost
    gain = 0.2 / crash_every
    premium = CASH + 0.5 * gain / math.sqrt(YEAR) * shocks(rng, shape) + gain / YEAR - 0.2 * (
        rng.random(shape) < 1 / (crash_every * YEAR))
    return np.stack([stocks, bonds, -stocks + 2 * CASH, premium]), bear


# ---------- strategies: weights known at each close ----------

def nothing(shape) -> np.ndarray:
    return np.zeros((4, *shape))


def held(shape, stocks=0.0, bonds=0.0, inverse=0.0) -> np.ndarray:
    w = nothing(shape)
    w[STOCKS], w[BONDS], w[INVERSE] = stocks, bonds, inverse
    return w


def wandering(rng, shape, *funds, mean=0.5, spread=0.3, memory=0.98) -> np.ndarray:
    """Random amounts of the first fund, and the rest of 95% in the second if there is one."""
    w = nothing(shape)
    w[funds[0]] = np.clip(mean + spread * slow(rng, memory, shape), 0, 0.95)
    if len(funds) > 1:
        w[funds[1]] = 0.95 - w[funds[0]]
    return w


def moved(rng, w) -> np.ndarray:
    """The same holdings, moved in time by at least a year."""
    out = np.empty_like(w)
    for k, by in enumerate(rng.integers(YEAR, w.shape[2] - YEAR, size=w.shape[1])):
        out[:, k] = np.roll(w[:, k], by, axis=-1)
    return out


def warned(rng, bear, right, wrong) -> np.ndarray:
    """A lasting, noisy warning: on for `right` of the days in a falling spell and `wrong` of the others."""
    limit = NormalDist().inv_cdf
    return slow(rng, 0.95, bear.shape) > np.where(bear, limit(1 - right), limit(1 - wrong))


def shelter(rng, bear, fund, right, wrong) -> np.ndarray:
    """In cash until a warning comes, then in this fund."""
    w = nothing(bear.shape)
    w[fund] = 0.8 * warned(rng, bear, right, wrong)
    return w


def daily(rng, r, ratio, active=1.0, base=0.0, size=0.5) -> np.ndarray:
    """Forecasts the next day's stock return a little. `ratio` is about the yearly return over volatility it
    would earn in stocks or the inverse without costs. `base` of the account sits in bonds and cash."""
    x = r[STOCKS]
    skill = ratio / math.sqrt(YEAR)
    ahead = np.concatenate([(x[:, 1:] - x.mean()) / x.std(axis=1, keepdims=True), np.zeros((len(x), 1))], axis=1)
    says = skill * ahead + math.sqrt(1 - skill ** 2) * rng.normal(size=x.shape)
    w = nothing(x.shape)
    if base:                             # leans between stocks and bonds
        w[STOCKS] = np.where(says > 0, 0.7, 0.1)
        w[BONDS] = 0.8 - w[STOCKS]
    else:
        w[STOCKS], w[INVERSE] = size * active * (says > 0), size * active * (says <= 0)
    return w


def trend(r, fund=INVERSE, bars=60) -> np.ndarray:
    """Holds the fund while stocks are below where they were."""
    level, w = np.cumsum(np.log1p(r[STOCKS]), axis=1), nothing(r[STOCKS].shape)
    w[fund, :, bars:] = 0.8 * (level[:, bars:] < level[:, :-bars])
    return w


def premium(rng, shape, every) -> tuple[np.ndarray, np.ndarray]:
    """Holds the fund with rare crashes only while it pays, half the time; at other times the fund only moves about.
    Picking those times looks like skill until a crash comes."""
    r, _ = world(rng, shape, crash_every=every)
    open_ = slow(rng, 0.99, shape) > 0
    idle = CASH + 0.04 / math.sqrt(YEAR) * shocks(rng, shape)
    r[PREMIUM][:, 1:] = np.where(open_[:, :-1], r[PREMIUM][:, 1:], idle[:, 1:])
    w = nothing(shape)
    w[PREMIUM] = 0.95 * open_
    return w, r


# ---------- accounts and verdicts ----------

def mixes(weights, returns, days: slice):
    """(the strategy, its own mix, the plain mix), daily, over `days`."""
    w, r = weights[..., days], returns[..., days]
    own = np.broadcast_to(w.mean(axis=-1, keepdims=True), w.shape)
    return account(w, r), account(own, r), account(np.broadcast_to(PLAIN[:, None, None], w.shape), r)


def steady_figures(s, b, plain, settings=SETTINGS, rows=50) -> dict:
    cash = np.full_like(s, CASH)
    block = math.ceil(settings["steady_growth"]["min_block_bars"] / steady.MONTH)
    found = [steady.measure(steady.Months(*(steady.monthly(x[k:k + rows], cash[k:k + rows]) for x in (
        s, b, plain, steady.matched(plain, s, cash))), block), settings) for k in range(0, len(s), rows)]
    return {name: np.concatenate([f[name] for f in found]) for name in found[0]}


def found_declines(returns, days: slice, settings=SETTINGS) -> np.ndarray:
    """The declines of stocks in the measured returns of `days`, found on all of the history up to its end."""
    limits = settings["falling_markets"]
    return declines.declines_from(returns[STOCKS][:, 1:days.stop], days.start, limits["min_fall"], limits["rise_to_end"])


def decline_figures(s, b, returns, days: slice, settings=SETTINGS) -> dict:
    return declines.measure(s, b, np.full_like(s, CASH), found_declines(returns, days, settings), settings["falling_markets"]["min_block_bars"])


def verdicts(weights, returns, days: slice, test: bool, wanted=CLAIMS) -> tuple[dict, dict]:
    """({claim: whether each market's account passes all its rules}, {claim: its t-statistic})."""
    s, b, plain = mixes(weights, returns, days)
    bar, passed, t = BARS[test], {}, {}
    if RETURN in wanted:
        t[RETURN] = t_statistics(s - b, SETTINGS["edge"]["min_block_bars"])
        passed[RETURN] = t[RETURN] >= bar
    if LOWER_RISK in wanted:
        found = claims._measure(s, b, np.full_like(s, CASH), 63, YEAR)
        t[LOWER_RISK] = found["downside_t"]
        passed[LOWER_RISK] = np.logical_and.reduce(list(claims._passes(found, bar, SETTINGS["lower_risk"]).values()))
    if STEADY in wanted:
        found = steady_figures(s, b, plain)
        t[STEADY] = np.minimum(found["over_mix_t"], found["over_plain_t"])
        passed[STEADY] = np.logical_and.reduce(list(steady.passes(found, bar, SETTINGS["steady_growth"]).values()))
    if FALLING in wanted:
        limits = SETTINGS["falling_markets"]
        found = decline_figures(s, b, returns, days)
        t[FALLING] = np.minimum(found["above_cash_t"], found["beyond_mix_t"])
        passed[FALLING] = np.logical_and.reduce(list(declines.passes(
            found, bar, limits["min_declines_in_test" if test else "min_declines"], limits).values()))
    return passed, {k: np.nan_to_num(v, nan=-99.0) for k, v in t.items()}


def periods(args) -> tuple[slice, slice]:
    first = WARM + args.years * YEAR
    return slice(WARM, first), slice(first - 1, first + args.test_years * YEAR)


# ---------- cases: (weights, returns) ----------

def on(make, **market):
    def case(rng, shape, args):
        r, bear = world(rng, shape, **market)
        return make(rng, r, bear), r
    return case


def best_of(claim, tries=20):
    """The best of many random strategies by the claim's own t-statistic on development bars."""
    def case(rng, shape, args):
        r, _ = world(rng, shape)
        best, kept = np.full(shape[0], -np.inf), nothing(shape)
        for k in range(tries):
            w = wandering(rng, shape, *((INVERSE,), (BONDS,), (STOCKS, BONDS), (STOCKS, INVERSE))[k % 4])
            t = verdicts(w, r, periods(args)[0], False, (claim,))[1][claim]
            better = t > best
            best[better], kept[:, better] = t[better], w[:, better]
        return kept, r
    return case


NO_SKILL = {
    "random amounts of stocks": on(lambda g, r, b: wandering(g, b.shape, STOCKS)),
    "random amounts of bonds": on(lambda g, r, b: wandering(g, b.shape, BONDS)),
    "random amounts of the inverse": on(lambda g, r, b: wandering(g, b.shape, INVERSE, mean=0.3)),
    "between stocks and bonds at random": on(lambda g, r, b: wandering(g, b.shape, STOCKS, BONDS)),
    "between stocks and inverse at random": on(lambda g, r, b: wandering(g, b.shape, STOCKS, INVERSE)),
    "trading daily at random": on(lambda g, r, b: daily(g, r, 0.0)),
    "a shelter, moved in time": on(lambda g, r, b: moved(g, shelter(g, b, INVERSE, 0.85, 0.06))),
    "steady skill, moved in time": on(lambda g, r, b: moved(g, daily(g, r, 3.0, base=1))),
    "holding less at random": on(lambda g, r, b: held(b.shape, 0.9) * (1 - 0.7 * (slow(g, 0.995, b.shape) > 0))),
    "always bonds": on(lambda g, r, b: held(b.shape, bonds=0.95)),
    "always stocks": on(lambda g, r, b: held(b.shape, 0.95)),
    "always a mix": on(lambda g, r, b: held(b.shape, 0.4, 0.5)),
    "always the inverse": on(lambda g, r, b: held(b.shape, inverse=0.95)),
    "mostly cash, always": on(lambda g, r, b: held(b.shape, 0.05)),
    "best of 20 random, by steadiness": best_of(STEADY),
    "best of 20 random, by declines": best_of(FALLING),
    "inverse on a trend, where none lasts": on(lambda g, r, b: trend(r), spells=False),
    "bonds on a trend, where none lasts": on(lambda g, r, b: trend(r, BONDS), spells=False),
    "hidden crash, one in 2 years": lambda g, n, args: premium(g, n, 2.0),
    "hidden crash, one in 5 years": lambda g, n, args: premium(g, n, 5.0),
    "hidden crash, one in 20 years": lambda g, n, args: premium(g, n, 20.0),
}
WARNINGS = {"weak": (0.35, 0.12), "usual": (0.60, 0.10), "strong": (0.85, 0.06)}
SKILL = {
    **{f"steady: stocks or inverse daily, {name}": on(lambda g, r, b, q=q: daily(g, r, q))
       for name, q in (("weak", 1.6), ("usual", 2.0), ("strong", 3.0))},
    **{f"steady: leans stocks or bonds, {name}": on(lambda g, r, b, q=q: daily(g, r, q, base=1))
       for name, q in (("weak", 1.75), ("usual", 2.6), ("strong", 3.8))},
    **{f"falls: inverse on a warning, {name}": on(lambda g, r, b, q=q: shelter(g, b, INVERSE, *q)) for name, q in WARNINGS.items()},
    **{f"falls: bonds on a warning, {name}": on(lambda g, r, b, q=q: shelter(g, b, BONDS, *q)) for name, q in WARNINGS.items()},
    **{f"falls: daily trades on a warning, {name}": on(lambda g, r, b, q=q: daily(g, r, q, warned(g, b, 0.6, 0.1), size=0.8))
       for name, q in (("weak", 0.8), ("usual", 1.6), ("strong", 3.0))},
}


def cases(args):
    chosen = NO_SKILL if args.study == "noskill" else SKILL if args.study == "skill" else {**NO_SKILL, **SKILL}
    for i, (name, case) in enumerate(chosen.items()):
        if args.only in name:
            shape = (args.markets, WARM + (args.years + args.test_years) * YEAR)
            w, r = case(np.random.default_rng([args.seed, 11, i]), shape, args)
            yield name, w, r


def table(args) -> None:
    """Shares passing every rule of each new claim in development, in the test and in both."""
    print(f"{args.markets} markets, {args.years} years of development, {args.test_years} of test\n{'':38s} "
          f"{'steady_growth: dev, test, both':>31s} | {'falling_markets: dev, test, both':>32s} | steadiness, too few declines dev, test")
    for name, w, r in cases(args):
        done, few = [], []
        for test, days in enumerate(periods(args)):
            done.append(verdicts(w, r, days, bool(test), (STEADY, FALLING))[0])
            limits = SETTINGS["falling_markets"]
            count = found_declines(r, days).max(axis=1)
            few.append(np.mean(count < limits["min_declines_in_test" if test else "min_declines"]))
        s, *_ = mixes(w, r, periods(args)[0])
        level = steady.steadiness(steady.monthly(s, np.full_like(s, CASH))).mean()
        shares = [(done[0][c].mean(), done[1][c].mean(), (done[0][c] & done[1][c]).mean()) for c in (STEADY, FALLING)]
        print(f"{name:38s} " + " | ".join(f"{a:15.1%} {b:7.1%} {c:7.1%}" for a, b, c in shares)
              + f" | {level:5.2f} {few[0]:.0%} {few[1]:.0%}", flush=True)
        if name.startswith("hidden"):
            for period, days, passed in zip(("development", "test"), periods(args), done):
                fell = (w[PREMIUM][:, days][:, :-1] * r[PREMIUM][:, days][:, 1:]).min(axis=1) < -0.1
                print(f"    {period}: a crash was hit in {fell.mean():.0%} of markets; steady_growth passed in {passed[STEADY][fell].mean():.1%} "
                      f"of those and {passed[STEADY][~fell].mean():.1%} of the rest", flush=True)


def choice(args) -> None:
    """The four claims at once. `frozen`: the average claim, stated before, passes both periods. `best in development`: the claim
    with the highest t there. `any`: whichever claim passes both, or whichever passes the test alone."""
    print(f"{'':42s} " + " ".join(f"{h:>14s}" for h in ("frozen, both", "best dev, both", "any, both", "frozen, test", "any, test")))
    for name, w, r in cases(args):
        (dev, t), (test, _) = (verdicts(w, r, days, bool(k)) for k, days in enumerate(periods(args)))
        dev, test, t = (np.stack([x[c] for c in CLAIMS]) for x in (dev, test, t))
        both, best = dev & test, t.argmax(axis=0)
        print(f"{name:42s} " + " ".join(f"{x:14.1%}" for x in (both.mean(), both[best, np.arange(len(best))].mean(), both.any(axis=0).mean(),
                                                              test.mean(), test.any(axis=0).mean())), flush=True)


def first_plan(s, b, plain, bar) -> np.ndarray:
    """A rule not used for steady growth: the share of stretches and the worst stretch both clearly better than each mix's, by
    the spread of each difference over resampled months."""
    cash, out = np.full_like(s, CASH), np.ones(len(s), bool)
    m = [steady.monthly(x, cash) for x in (s, b, plain, steady.matched(plain, s, cash))]
    rows = resample_rows(np.random.default_rng(0), m[0].shape[1], m[0].shape[1], 3, 300)
    for figure, others in ((lambda x: (steady.stretches(x) > 0).mean(axis=-1), m[1:3]), (lambda x: steady.stretches(x).min(axis=-1), m[1:4:2])):
        for other in others:
            spread = np.concatenate([(figure(m[0][k:k + 50][:, rows]) - figure(other[k:k + 50][:, rows])).std(axis=1)
                                     for k in range(0, len(s), 50)])
            out &= (figure(m[0]) - figure(other) >= bar * spread) & (spread > 0)
    return out


def t_quantile(p: float, freedom: int) -> float:
    """Student's t, from its density in the angle whose tangent is t / sqrt(freedom)."""
    angle = np.linspace(-math.pi / 2, math.pi / 2, 20001)
    total = np.cumsum(np.cos(angle) ** (freedom - 1))
    return math.sqrt(freedom) * math.tan(np.interp(p, total / total[-1], angle))


def by_decline(s, b, returns, period: slice, test: int) -> np.ndarray:
    """A rule not used for falling markets: the t-statistics over the declines, one value for each, and not over days."""
    limits, out = SETTINGS["falling_markets"], np.zeros(len(s), bool)
    days = found_declines(returns, period)
    found = declines.measure(s, b, np.full_like(s, CASH), days, 63)
    rest = declines.passes(found, -99.0, limits["min_declines_in_test" if test else "min_declines"], limits)
    for k in np.flatnonzero(np.logical_and.reduce(list(rest.values()))):
        level = t_quantile(NormalDist().cdf(BARS[test]), days[k].max() - 1)
        out[k] = all(x.mean() / (x.std(ddof=1) / math.sqrt(len(x))) >= level for x in (
            np.bincount(days[k], np.log1p(s[k]) - y)[1:] for y in (math.log1p(CASH), np.log1p(b[k]))))
    return out


def settings(args) -> None:
    """What the main numbers do: the shares passing development, test and both with one of them changed."""
    choices = {STEADY: {"as set": {}, "min_share 0.6": {"min_share": 0.6}, "min_share 0.8": {"min_share": 0.8}, "min_gain 0": {"min_gain": 0.0},
                        "min_gain 0.4": {"min_gain": 0.4}, "blocks of 126": {"min_block_bars": 126}, "the first plan": None},
               FALLING: {"as set": {}, "rise_to_end 0.1": {"rise_to_end": 0.1}, "back at the high only": {"rise_to_end": 100.0},
                         "min_fall 0.15": {"min_fall": 0.15}, "min_share 0.5": {"min_share": 0.5}, "min_share 0.75": {"min_share": 0.75},
                         "min_edge_share 0": {"min_edge_share": 0.0}, "given back 0.5": {"max_given_back": 0.5},
                         "given back: any": {"max_given_back": 100.0}, "blocks of 21": {"min_block_bars": 21},
                         "t over the declines": None}}
    for name, w, r in cases(args):
        print(name)
        parts = [mixes(w, r, days) for days in periods(args)]
        for claim in (STEADY, FALLING):
            for label, change in choices[claim].items():
                changed = {STEADY: {"samples": 300}}
                changed[claim] = {**changed.get(claim, {}), **(change or {})}
                used, done = resolve_settings(changed), []
                for test, days in enumerate(periods(args)):
                    s, b, plain = parts[test]
                    if change is None:
                        rules = {"": first_plan(s, b, plain, BARS[test]) if claim == STEADY else
                                 by_decline(s, b, r, days, test)}
                    elif claim == STEADY:
                        rules = steady.passes(steady_figures(s, b, plain, used), BARS[test], used[STEADY])
                    else:
                        rules = declines.passes(decline_figures(s, b, r, days, used), BARS[test],
                                                used[FALLING]["min_declines_in_test" if test else "min_declines"], used[FALLING])
                    done.append(np.logical_and.reduce(list(rules.values())))
                print(f"    {claim:16s} {label:24s} {done[0].mean():6.1%} {done[1].mean():6.1%} {(done[0] & done[1]).mean():6.1%}", flush=True)


def carry(args) -> None:
    """How much of the development result carries into the test among accounts that pass development, and the
    evidence check's share beside how often the test is then passed."""
    for name, w, r in cases(args):
        claim = STEADY if name.startswith("steady") else FALLING
        first, later = periods(args)
        passed = verdicts(w, r, first, False, (claim,))[0][claim]
        test = verdicts(w, r, later, True, (claim,))[0][claim]
        shares, figures = [], []
        for days in (first, later):
            s, b, plain = mixes(w, r, days)
            figures.append(steady_figures(s, b, plain)["over_mix"] if claim == STEADY else
                           decline_figures(s, b, r, days)["beyond_mix"] / s.shape[1])
        s, b, plain = mixes(w, r, first)
        there = found_declines(r, first)
        for k in np.flatnonzero(passed)[:40]:
            cash = np.full(s.shape[1], CASH)
            found = (steady.compare(s[k], b[k], plain[k], cash, 10, SETTINGS) if claim == STEADY else
                     declines.compare(s[k], b[k], cash, r[STOCKS][k, first][1:], 10, SETTINGS, there[k]))
            shares.append(found._share_passing((args.test_years * YEAR) // (steady.MONTH if claim == STEADY else 1), BARS[1], 200))
        if not shares:
            print(f"{name:42s} none passed development", flush=True)
            continue
        floor = SETTINGS["evidence"]["threshold"]
        print(f"{name:42s} passed development {passed.sum()}; carried {figures[1][passed].mean() / figures[0][passed].mean():.2f}; test "
              f"passed {test[passed].mean():.2f}; evidence share {np.mean(shares):.2f}, above the floor {np.mean(np.array(shares) >= floor):.0%}",
              flush=True)


def partly(rng, shape, args) -> tuple[np.ndarray, np.ndarray]:
    """Always holds some of the inverse, and most of the account in it on a strong warning: much of what it earns in a
    decline is what it always holds."""
    r, bear = world(rng, shape)
    w = nothing(shape)
    w[INVERSE] = np.where(warned(rng, bear, *WARNINGS["strong"]), 0.9, 0.3)
    return w, r


def carried(args) -> None:
    """The evidence check at each value of `carried_share`: of the accounts that pass development, the share it lets on to the
    test. For falling markets also without the rule `own_choice`, which a small value could fail by arithmetic."""
    parts, claimed = (0.25, 0.35, 0.5), {**{c: {} for c in (STEADY, FALLING)}}
    print(f"{args.markets} markets; at a carried_share of {', '.join(map(str, parts))}")
    extra = [("falls: some of the inverse always, more on a warning", *partly(np.random.default_rng([args.seed, 12]), (
        args.markets, WARM + (args.years + args.test_years) * YEAR), args))] if args.only in "falls: some of the inverse always" else []

    def show(name, claim, clear, own) -> None:
        clear = np.array(clear, dtype=float).reshape(-1, 2, len(parts)) >= SETTINGS["evidence"]["threshold"]
        text = " ".join(f"{x:4.0%}" for x in clear[:, 0].mean(axis=0)) if len(clear) else "-"
        if claim == FALLING and len(clear):
            text += " | without own_choice " + " ".join(f"{x:4.0%}" for x in clear[:, 1].mean(axis=0)) + (
                f" | own part of the growth: tenth {np.quantile(own, 0.1):.0%}, median {np.median(own):.0%}; under 50% in {np.mean(np.array(own) < 0.5):.0%}")
        print(f"{name:52s} {claim:16s} {len(clear):4d} measured: {text}", flush=True)

    def every():
        yield from cases(args)
        yield from extra

    for name, w, r in every():
        first = periods(args)[0]
        for claim in ((STEADY,) if name.startswith("steady:") else (FALLING,) if name.startswith("falls:") else (STEADY, FALLING)):
            passed = np.flatnonzero(verdicts(w, r, first, False, (claim,))[0][claim])[:60]
            s, b, plain = mixes(w, r, first)
            there = found_declines(r, first)
            clear, own, cash = [], [], np.full(s.shape[1], CASH)
            for k in passed:
                rows = []
                for least in (SETTINGS["falling_markets"]["min_edge_share"], 0.0):
                    for part in parts:
                        used = resolve_settings({STEADY: {"samples": 300, "carried_share": part}, FALLING: {
                            "carried_share": part, "min_edge_share": least}})
                        found = (steady.compare(s[k], b[k], plain[k], cash, 10, used) if claim == STEADY else
                                 declines.compare(s[k], b[k], cash, r[STOCKS][k, first][1:], 10, used, there[k]))
                        rows.append(rows[len(rows) - 3] if claim == STEADY and least == 0.0 else found._share_passing(
                            (args.test_years * YEAR) // (steady.MONTH if claim == STEADY else 1), BARS[1], 200))
                clear.append(rows)
                own.append(found.numbers["beyond_mix"] / found.numbers["above_cash"] if claim == FALLING else 1.0)
            if name in NO_SKILL:
                kind = "hidden crash" if name.startswith("hidden") else "best of 20 random" if name.startswith("best") else "all others with no skill"
                every_clear, every_own = claimed[claim].setdefault(kind, ([], []))
                every_clear += clear
                every_own += own
            else:
                show(name, claim, clear, own)
    for claim, kinds in claimed.items():
        for kind, (clear, own) in kinds.items():
            show(kind, claim, clear, own)


# ---------- the evaluator itself ----------

KINDS = {"shelter": FALLING, "shelter moved": FALLING, "bonds always": FALLING, "leans": STEADY, "leans moved": STEADY, "mix always": STEADY}


def simulated(kind: str, seed: int, years=10, test_years=7, **subject) -> tuple[Subject, Inputs, int]:
    """(strategy, the simulator's inputs, the development cap) on a made-up market of three funds. `shelter` goes
    into the inverse on a good warning, `leans` moves between stocks and bonds on a good, lasting forecast, `moved` is the same at other
    times, and the last two hold what they hold."""
    rng = np.random.default_rng([seed, 9])
    cap = WARM + years * YEAR
    shape = (1, cap + test_years * YEAR)
    r, bear = world(rng, shape)
    if kind.startswith("shelter"):
        w = shelter(rng, bear, INVERSE, 0.97, 0.02)
    elif kind.startswith("leans"):       # a slow drift that the forecast sees, so that a day's delay costs little
        ahead = slow(rng, 0.97, shape)
        r[STOCKS, :, 1:] += 0.18 * r[STOCKS].std() * ahead[:, :-1]
        r[INVERSE] = 2 * CASH - r[STOCKS]
        w = held(shape, np.where(ahead > 0, 0.7, 0.1), np.where(ahead > 0, 0.1, 0.7))
    else:
        w = held(shape, bonds=0.9) if kind == "bonds always" else held(shape, 0.4, 0.5)
    if kind.endswith("moved"):
        w = moved(rng, w)
    names = ("STOCKS", "BONDS", "INVERSE")
    r, w = r[:3, 0], w[:3, 0].T
    days = pd.bdate_range("2000-01-03", periods=shape[1])
    close = 50 * np.cumprod(1 + r, axis=1)
    # the decision at a close is filled at the next open, which is that close: the forecasts are of the next day
    opens = np.concatenate((close[:, :1], close[:, :-1]), axis=1)
    bars = pd.concat([pd.DataFrame({
        "ticker": name, "date": days.date, "known_date": days.date, "open": opens[k], "close": close[k],
        "high": np.maximum(opens[k], close[k]), "low": np.minimum(opens[k], close[k]), "volume": 1e6,
        "vwap": close[k]}) for k, name in enumerate(names)], ignore_index=True)
    inputs = build_inputs(bars, pd.DataFrame(columns=["ticker", "known_date", "split_from", "split_to"]),
                          pd.DataFrame(columns=["ticker", "known_date", "cash_amount"]), tradeable=names,
                          costs={"spread_bps": 1.0, "slippage_bps": 0.5}, cash_returns=np.full(shape[1], CASH))

    def make(params, market):
        return TargetSource(w[:len(market)] * params["size"], names)

    return Subject(make, {"size": 1.0}, claim=subject.pop("claim", KINDS[kind]), **subject), inputs, cap


FUNDS = {"steady_growth": {"plain_mix": {"STOCKS": 0.6, "BONDS": 0.4}}}


def evaluated(subject: Subject, inputs: Inputs, cap: int, changed=None) -> Evaluation:
    return evaluate(subject, cut_inputs(inputs, cap), release_holdout=lambda: inputs, starting_cash=100_000,
                    holdout_bars=len(inputs.market) - cap, constraints={"max_orders_per_week": 20}, benchmark_fund="STOCKS",
                    settings={**(changed or {}), "steady_growth": {**FUNDS["steady_growth"], **(changed or {}).get("steady_growth", {})}})


def stopped_at(kind: str, years: int, test_years: int, seed: int) -> str:
    done = evaluated(*simulated(kind, seed, years, test_years))
    verdict, failure = stopping_at_the_first({"report": done.as_dict()})
    return "-" if failure is None else f"{failure['gate']}: {verdict}"


def full(args) -> None:
    for kind in KINDS:
        if args.only in kind:
            with ProcessPoolExecutor(args.workers) as pool:
                done = list(pool.map(partial(stopped_at, kind, args.years, args.test_years), range(args.seed, args.seed + args.markets)))
            stopped = {gate: done.count(gate) for gate in sorted(set(done) - {"-"})}
            print(f"{kind:14s} passed {done.count('-')} of {len(done)}; stopped at {stopped}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=("noskill", "skill", "choice", "carry", "carried", "settings", "full"))
    parser.add_argument("--markets", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--years", type=int, default=10)
    parser.add_argument("--test-years", type=int, default=7)
    parser.add_argument("--only", default="", help="only cases whose name holds this text")
    parser.add_argument("--workers", type=int, default=3)
    options = parser.parse_args()
    options.markets = options.markets or {"full": 30}.get(options.study, 1000)
    np.seterr(invalid="ignore")
    {"noskill": table, "skill": table, "choice": choice, "carry": carry, "carried": carried, "settings": settings, "full": full}[options.study](options)
