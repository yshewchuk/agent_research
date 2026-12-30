"""Is the lower-risk claim (engine/gates/claims.py) fair? How often strategies pass it on made-up markets,
with nothing behind them and with real sizing by risk. The figures in docs/evaluation.md, "The
lower-risk claim", come from here. From the repository root,

    uv run python -m tests.study_lower_risk noskill|skill|slack|weights|share|settings [--markets N] [--seed S] [--years Y]
    uv run python -m tests.study_lower_risk full [--markets N] [--workers W]

Every market is made up: volatility that comes in spells and wanders over years, fat tails, and no
way to tell which way a fund will go. `full` runs the evaluator itself on simulated accounts; the
others work on daily returns (weights set at one close earn the next day's return, less costs)
and use the evaluator's own measures and rules, so that thousands of markets take a minute."""
import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

from engine.gates import Evaluation, Subject, cut_inputs, evaluate, resolve_settings, stopping_at_the_first
from engine.gates.calibration import TargetSource
from engine.gates.claims import LOWER_RISK, Comparison, _measure, _passes, _share_passing, _shrunk
from engine.gates.outlook import z_upper
from engine.sim.accounting import Inputs, build_inputs

YEAR, WARM, TEST = 252, 300, 1764            # a strategy test of seven years
CASH, COST = 0.02 / YEAR, 3e-4
SETTINGS = resolve_settings()


# ---------- markets ----------

def slow(rng, memory: float, shape) -> np.ndarray:
    """Noise with this correlation from one day to the next, and a spread of 1, one row a market."""
    shocks = rng.normal(size=shape) * math.sqrt(1 - memory ** 2)
    out, x = np.empty(shape), rng.normal(size=shape[0])
    for day in range(shape[1]):
        x = memory * x + shocks[:, day]
        out[:, day] = x
    return out


def volatility(rng, shape, spread=0.5, yearly=0.16) -> np.ndarray:
    """Daily volatility: spells of weeks to months (`spread` in logs) and a level that wanders over years."""
    level = spread * slow(rng, 0.985, shape) + 0.25 * slow(rng, 0.998, shape)
    return yearly / math.sqrt(YEAR) * np.exp(level - np.mean(np.square(spread)) - 0.25 ** 2)


def shocks(rng, shape) -> np.ndarray:
    return rng.standard_t(6, size=shape) / math.sqrt(1.5)


def market(rng, shape, spread=0.5, yearly=0.16, gain=0.07) -> np.ndarray:
    return volatility(rng, shape, spread, yearly) * shocks(rng, shape) + gain / YEAR


# ---------- strategies: weights known at each close ----------

def by_risk(returns: np.ndarray, target=0.11) -> np.ndarray:
    """Real skill at risk: smaller when a plain running forecast of volatility is high."""
    v, out = returns.var(axis=1), np.empty_like(returns)
    for day in range(returns.shape[1]):
        v = 0.94 * v + 0.06 * returns[:, day] ** 2
        out[:, day] = v
    return np.minimum(1.0, target / np.sqrt(out * YEAR))


def moved(rng, w: np.ndarray) -> np.ndarray:
    """The same holdings, moved in time by at least a year."""
    return np.stack([np.roll(row, k) for row, k in zip(w, rng.integers(YEAR, w.shape[1] - YEAR, size=len(w)))])


def spells(rng, shape, length: int) -> np.ndarray:
    return (np.cumsum(rng.random(shape) < 1 / length, axis=1) + rng.integers(0, 2, size=(shape[0], 1))) % 2.0


def once_away(rng, shape, bars=500) -> np.ndarray:
    first = rng.integers(0, shape[1] - bars, size=(shape[0], 1))
    day = np.arange(shape[1])
    return np.where((day >= first) & (day < first + bars), 0.2, 1.0)


# ---------- accounts and verdicts ----------

def account(weights, returns) -> np.ndarray:
    """Daily returns of holding `weights` (funds x markets x days) of funds with these returns."""
    held = weights[..., :-1]
    traded = np.abs(np.diff(held, axis=-1, prepend=0.0)).sum(axis=0)
    return (held * returns[..., 1:]).sum(axis=0) + (1 - held.sum(axis=0)) * CASH - COST * traded


def measured(weights, returns, days: slice, block: int, mix_of=None) -> tuple[dict, np.ndarray, np.ndarray]:
    """The claim's figures over `days`, against the mix at the strategy's own average weights there
    (or over the days `mix_of`)."""
    w, r = weights[..., days], returns[..., days]
    average = (w if mix_of is None else weights[..., mix_of]).mean(axis=-1, keepdims=True)
    s, b = account(w, r), account(np.broadcast_to(average, w.shape), r)
    return _measure(s, b, np.full_like(s, CASH), block, YEAR), s, b


def judged(found, bar, **changes) -> tuple[np.ndarray, dict]:
    each = _passes(found, bar, {**SETTINGS["lower_risk"], **changes})
    return np.logical_and.reduce(list(each.values())), each


def periods(development: int) -> tuple[slice, slice]:
    return slice(WARM, WARM + development), slice(WARM + development - 1, WARM + development + TEST)


BARS = {"development": SETTINGS["lower_risk"]["min_t"], "test": z_upper(SETTINGS["evidence"]["alpha_holdout"])}


# ---------- cases ----------

def one(w, r):
    return w[None], r[None]


def hidden(rng, shape, each_year: float):
    """Rare falls of 10% to 25% in a day that come out of quiet markets, when sizing by risk holds the
    most. At one every two years its true swings are no smaller than the mix's."""
    v = volatility(rng, shape)
    quiet = v < np.median(v, axis=1, keepdims=True)
    normal = v * shocks(rng, shape) + 0.07 / YEAR
    falls = quiet * (rng.random(shape) < 2 * each_year / YEAR) * rng.uniform(0.10, 0.25, size=shape)
    return one(by_risk(normal), normal - falls + each_year * 0.175 / YEAR)


def two_funds(rng, shape, first):
    return np.stack([first, 1 - first]), np.stack([market(rng, shape), market(rng, shape, 0.3, 0.05, 0.03)])


def searched(rng, shape, tries=20):
    """The best of many random holdings, by the claim's own t-statistic on development bars."""
    r = market(rng, shape)
    best, kept = np.full(shape[0], -np.inf), np.zeros(shape)
    for _ in range(tries):
        w = np.clip(0.6 + 0.15 * slow(rng, 0.99, shape), 0, 1)
        t = measured(*one(w, r), slice(WARM, shape[1] - TEST), 63)[0]["downside_t"]
        better = t > best
        best[better], kept[better] = t[better], w[better]
    return one(kept, r)


def offset(rng, shape):
    """Sizing by risk whose gain is undone by random moves of its own: true swings about equal the mix's."""
    r = market(rng, shape)
    return one(by_risk(r) * np.clip(1 + 0.95 * slow(rng, 0.99, shape), 0, 2) / 2, r)


NO_SKILL = {
    "same holdings, moved in time": lambda g, n: (lambda r: one(moved(g, by_risk(r)), r))(market(g, n)),
    "random holdings that wander": lambda g, n: one(np.clip(0.6 + 0.2 * slow(g, 0.99, n), 0, 1), market(g, n)),
    "nearly constant holdings": lambda g, n: one(np.clip(0.6 + 0.08 * slow(g, 0.995, n), 0, 1), market(g, n)),
    "in and out at random": lambda g, n: one(spells(g, n, 20), market(g, n)),
    "holding less at random": lambda g, n: one(1 - 0.7 * spells(g, n, 250), market(g, n)),
    "away once, for two years": lambda g, n: one(once_away(g, n), market(g, n)),
    "always the safer fund": lambda g, n: two_funds(g, n, np.zeros(n)),
    "mostly cash, always": lambda g, n: one(np.full(n, 0.3), market(g, n)),
    "between two funds at random": lambda g, n: two_funds(g, n, np.clip(0.5 + 0.2 * slow(g, 0.99, n), 0, 1)),
    "best of 20 random holdings": searched,
    "gain undone by random moves": offset,
    "hidden falls, one in 2 years": partial(hidden, each_year=0.5),
    "hidden falls, one in 5 years": partial(hidden, each_year=0.2),
    "hidden falls, one in 20 years": partial(hidden, each_year=0.05),
}


def priced(rng, shape, part: float):
    """Markets that pay for risk day by day: this part of the gain over cash rises and falls with the variance,
    so that holding less in wild stretches gives up return."""
    v = volatility(rng, shape)
    pay = 0.05 / YEAR * (1 - part + part * v ** 2 / (v ** 2).mean(axis=1, keepdims=True))
    r = v * shocks(rng, shape) + CASH + pay
    return one(by_risk(r), r)


def changed(rng, shape):
    """The strength of the spells, and the level of volatility, drawn anew for the strategy test."""
    lengths = [shape[1] - TEST, TEST]
    spread = np.repeat(rng.uniform(0.2, 0.65, size=(shape[0], 2)), lengths, axis=1)
    level = np.repeat(np.exp(0.2 * rng.normal(size=(shape[0], 2))), lengths, axis=1)
    v = 0.16 / math.sqrt(YEAR) * level * np.exp(spread * slow(rng, 0.985, shape) - spread ** 2)
    r = v * shocks(rng, shape) + 0.07 / YEAR
    return one(by_risk(r), r)


def sized(rng, shape, spread):
    r = market(rng, shape, spread)
    return one(by_risk(r), r)


SKILL = {
    "sizing by risk, weak spells": partial(sized, spread=0.3),
    "sizing by risk, usual spells": partial(sized, spread=0.5),
    "sizing by risk, strong spells": partial(sized, spread=0.7),
    "sizing by risk, half the gain pays for risk": partial(priced, part=0.5),
    "sizing by risk, all the gain pays for risk": partial(priced, part=1.0),
    "sizing by risk, the market changes": changed,
}


def table(cases, args) -> None:
    """Shares passing: the t-statistic alone, then every rule, in development and in the test."""
    development = args.years * YEAR
    print(f"{args.markets} markets, {args.years} years of development, a seven-year test (bar {BARS['test']:.2f})")
    print(f"{'':44s} {'true change':>16s} | development: t alone, all rules | test: t alone, all rules | both")
    for i, (name, case) in enumerate(cases.items()):
        rng = np.random.default_rng([args.seed, i])
        w, r = case(rng, (args.markets, WARM + development + TEST))
        done = {}
        for period, days in zip(BARS, periods(development)):
            found, *_ = measured(w, r, days, 63)
            done[period] = (*judged(found, BARS[period]), found)
        passed = [np.mean(v) for p in done.values() for v in (p[1]["downside_t"], p[0])]
        both = np.mean(done["development"][0] & done["test"][0])
        # over every market and both periods together
        own, mixed = (sum(np.mean(p[2][k] ** 2) for p in done.values()) for k in ("downside_swings", "mix_downside_swings"))
        print(f"{name:44s} {math.sqrt(own / mixed) - 1:+16.1%} | {passed[0]:20.1%} {passed[1]:10.1%} |"
              f" {passed[2]:13.1%} {passed[3]:10.1%} | {both:.1%}", flush=True)
        if name.startswith("hidden"):
            for period, days in zip(BARS, periods(development)):
                fell = r[0][:, days].min(axis=1) < -0.095
                print(f"    {period}: a fall in the data in {fell.mean():.0%} of markets, passed {done[period][0][fell].mean():.1%} of "
                      f"those and {done[period][0][~fell].mean():.1%} of the rest", flush=True)


SLACK = {"no slack": {"return_slack_errors": 0.0}, "as set": {}, "as set, without the most": {"max_return_slack": 1.0},
         "one standard error": {"return_slack_errors": 1.0, "max_return_slack": 1.0}}


def slack(args) -> None:
    """What the slack on both limits of the return lets through: the share passing development and the test together, for
    real sizing by risk that truly gives up more and more return, and for the cases most like it without a use."""
    development, whole = args.years * YEAR, WARM + args.years * YEAR + TEST
    cases = {f"usual spells, {cost:.0%} a year given up": (SKILL["sizing by risk, usual spells"], cost) for cost in (0.0, 0.01, 0.02, 0.03)}
    cases |= {name: (case, 0.0) for name, case in NO_SKILL.items() if name.startswith(("best", "gain undone", "hidden"))}
    print(f"{'':44s}" + " ".join(f"{name:>26s}" for name in SLACK) + "   slack in development: mean, at the most")
    for name, (case, cost) in cases.items():
        w, r = case(np.random.default_rng([args.seed, 0]), (args.markets, whole))
        passed, given = dict.fromkeys(SLACK, True), None
        for period, days in zip(BARS, periods(development)):
            _, s, b = measured(w, r, days, 63)
            found = _measure(s - cost / YEAR, b, np.full_like(s, CASH), 63, YEAR)
            given = found["return_error"] * SETTINGS["lower_risk"]["return_slack_errors"] if given is None else given
            passed = {choice: judged(found, BARS[period], **change)[0] & passed[choice] for choice, change in SLACK.items()}
        most = SETTINGS["lower_risk"]["max_return_slack"]
        print(f"{name:44s}" + " ".join(f"{np.mean(v):26.1%}" for v in passed.values())
              + f"   {np.minimum(given, most).mean():.2%}, {np.mean(given >= most):.0%}", flush=True)


def weights(args) -> None:
    """The strategy test against the mix at the development weights (as the return claim's test is) and
    against the mix at the strategy's own average weights in the test."""
    development, test = periods(args.years * YEAR)
    for i, (name, case) in enumerate({**NO_SKILL, **SKILL}.items()):
        w, r = case(np.random.default_rng([args.seed, i]), (args.markets, WARM + args.years * YEAR + TEST))
        passed = [np.mean(judged(measured(w, r, test, 63, mix_of)[0], BARS["test"])[0]) for mix_of in (development, None)]
        print(f"{name:44s} development weights {passed[0]:6.1%}, own weights in the test {passed[1]:6.1%}", flush=True)


def share(args) -> None:
    """How much of the reduction carries into the test, among strategies that pass development, and the
    evidence share at several settings next to how often the test is then passed."""
    development, test = periods(args.years * YEAR)
    tried = (0.5, 0.6, 0.65, 0.7, 0.8, 1.0)
    for i, (name, case) in enumerate(SKILL.items()):
        w, r = case(np.random.default_rng([args.seed, i]), (args.markets, WARM + args.years * YEAR + TEST))
        (first, s, b), (later, *_) = measured(w, r, development, 63), measured(w, r, test, 63)
        kept = np.flatnonzero(judged(first, BARS["development"])[0])
        if not len(kept):
            print(f"{name:44s} none of {args.markets} passed development", flush=True)
            continue
        carried = later["downside_change"][kept].mean() / first["downside_change"][kept].mean()
        low, middle = np.percentile(later["downside_change"][kept] / first["downside_change"][kept], [25, 50])
        passes = judged(later, BARS["test"])[0][kept].mean()
        shares = {}
        for part in tried:
            settings = resolve_settings({"lower_risk": {"reduction_share": part}})
            found = []
            for k in kept[:60]:
                c = Comparison(s[k], b[k], np.full(len(s[k]), CASH), 63, YEAR)
                found.append(_share_passing(c, _shrunk(c, settings), TEST, BARS["test"], settings, 200))
            shares[part] = f"{np.mean(found):.2f} ({np.mean(np.array(found) >= SETTINGS['evidence']['threshold']):.0%})"
        print(f"{name:44s} carried {carried:.2f} (a quarter below {low:.2f}, half below {middle:.2f}); test passed "
              f"{passes:.2f}\n    evidence share by setting (share above the floor): {shares}", flush=True)


def settings(args) -> None:
    """What each starting number does: the shares passing development and the test with one changed."""
    choices = {"as set": {}, "block of 10 bars": {"block": 10}, "block of 21 bars": {"block": 21},
               "block of 126 bars": {"block": 126}, "holding less: behind by 1%": {"max_behind_holding_less": 0.01},
               "holding less: not judged": {"max_behind_holding_less": 1.0},
               "return weighs 1": {"return_weight": 1}, "return weighs 3": {"return_weight": 3},
               "no return given up": {"return_weight": 1e9}, "no slack": SLACK["no slack"], "swings: 5% smaller": {"min_reduction": 0.05},
               "swings: 15% smaller": {"min_reduction": 0.15}, "swings: any reduction": {"min_reduction": 0.0}}
    names = ("same holdings, moved in time", "random holdings that wander", "nearly constant holdings",
             "gain undone by random moves", "sizing by risk, usual spells", "sizing by risk, all the gain pays for risk")
    cases = {**NO_SKILL, **SKILL}
    print(" " * 28 + " ".join(f"{n[:26]:>27s}" for n in names))
    rows = {c: [] for c in choices}
    for i, name in enumerate(names):
        w, r = cases[name](np.random.default_rng([args.seed, i]), (args.markets, WARM + args.years * YEAR + TEST))
        for choice, change in choices.items():
            block, limits = change.get("block", 63), {k: v for k, v in change.items() if k != "block"}
            rows[choice].append([np.mean(judged(measured(w, r, days, block)[0], BARS[p], **limits)[0])
                                 for p, days in zip(BARS, periods(args.years * YEAR))])
    for choice, row in rows.items():
        print(f"{choice:28s}" + " ".join(f"{a:18.1%}, {b:6.1%} " for a, b in row), flush=True)


# ---------- the evaluator itself ----------

def simulated(kind: str, seed: int, claim=LOWER_RISK) -> tuple[Subject, Inputs, int]:
    """(strategy, the simulator's inputs, the development cap) on a made-up market of two funds. `sized`
    holds less of the first when a running forecast of its volatility is high, `moved` holds the same
    amounts at other times, `random` amounts that wander, and `less` is `sized` until the cap and then
    simply holds little."""
    rng = np.random.default_rng([seed, 5])
    n, cap = WARM + 10 * YEAR + TEST, WARM + 10 * YEAR
    r = market(rng, (2, n), np.array([[0.5], [0.3]]), np.array([[0.16], [0.05]]))
    days = pd.bdate_range("2000-01-03", periods=n)
    close = 50 * np.exp(np.cumsum(r - r.var(axis=1, keepdims=True) / 2, axis=1))
    night = np.concatenate((np.zeros((2, 1)), 0.3 * np.log(close[:, 1:] / close[:, :-1])), axis=1)
    opens = np.concatenate((close[:, :1], close[:, :-1]), axis=1) * np.exp(night)
    bars = pd.concat([pd.DataFrame({
        "ticker": name, "date": days.date, "known_date": days.date, "open": opens[k], "close": close[k],
        "high": np.maximum(opens[k], close[k]), "low": np.minimum(opens[k], close[k]), "volume": 1e6,
        "vwap": close[k]}) for k, name in enumerate(("RISKY", "CALM"))], ignore_index=True)
    inputs = build_inputs(bars, pd.DataFrame(columns=["ticker", "known_date", "split_from", "split_to"]),
                          pd.DataFrame(columns=["ticker", "known_date", "cash_amount"]), tradeable=("RISKY", "CALM"),
                          costs={"spread_bps": 2.0, "slippage_bps": 1.0}, cash_returns=np.full(n, CASH))
    drawn, drifting = moved(rng, np.arange(n, dtype=float)[None])[0].astype(int), slow(rng, 0.99, (1, n))[0]

    def make(params, market_):
        v, level = np.empty(n), r[0].var()
        for day in range(n):
            level += (r[0, day] ** 2 - level) / params["memory"]
            v[day] = level
        w = np.minimum(0.9, params["target"] / np.sqrt(v * YEAR))
        if kind == "moved":
            w = w[drawn]
        elif kind == "random":
            w = np.clip(params["target"] * 5 + 0.2 * drifting, 0, 0.9)
        elif kind == "less":
            w[cap:] = 0.3 + 0.01 * (np.arange(n - cap) // 5 % 2)
        w = np.stack([w, np.zeros(n)], axis=1)
        w[np.arange(n) % 5 != 0] = np.nan              # looked at once a week
        return TargetSource(w[:len(market_)], ("RISKY", "CALM"))

    return Subject(make, {"memory": 16.0, "target": 0.11}, claim=claim), inputs, cap


def evaluated(subject: Subject, inputs: Inputs, cap: int, settings=None) -> Evaluation:
    return evaluate(subject, cut_inputs(inputs, cap), release_holdout=lambda: inputs, starting_cash=100_000,
                    holdout_bars=TEST, constraints={"max_orders_per_week": 20}, settings=settings)


def stopped_at(kind: str, seed: int) -> str:
    """The gate that stopped it; the holdout where its result there does not clear the bar."""
    done = evaluated(*simulated(kind, seed))
    failure = stopping_at_the_first({"report": done.as_dict()})[1]
    return failure["gate"] if failure else "-" if done.gates[-1]["numbers"]["clears_bar"] else "holdout"


def full(args) -> None:
    for kind in ("sized", "moved", "random"):
        with ProcessPoolExecutor(args.workers) as pool:
            done = list(pool.map(partial(stopped_at, kind), range(args.seed, args.seed + args.markets)))
        stopped = {gate: done.count(gate) for gate in ("stress", "screen", "evidence", "holdout", "-")}
        print(f"{kind:7s} passed {stopped.pop('-')} of {len(done)}; stopped at {stopped}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=("noskill", "skill", "slack", "weights", "share", "settings", "full"))
    parser.add_argument("--markets", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--years", type=int, default=10)
    parser.add_argument("--workers", type=int, default=3)
    options = parser.parse_args()
    options.markets = options.markets or {"full": 60, "share": 800}.get(options.study, 2000)
    np.seterr(invalid="ignore")
    {"noskill": partial(table, NO_SKILL), "skill": partial(table, SKILL), "slack": slack, "weights": weights, "share": share,
     "settings": settings, "full": full}[options.study](options)
