"""How often an idea with nothing behind it passes when a web source had seen the years it is tested on, with and without
the discount of engine/sources.py. The figures in docs/web-access.md come from here. From the repository root,

    uv run python -m tests.study_source_discount signals|strategies [--markets N] [--years N] [--rules 10 93] [--real SIZE]

On made-up daily markets a source tries a number of rules on L years of data and names the best one, whichever way it
points. Nothing is behind any of them, unless --real plants an effect in one. The pick then takes this engine's own test on N years, of which the source had seen all, half or none.
The deduction is `discount`; a signal is judged by `judge` and `confirmation`, a strategy by the t-statistic
of the gates against their bars. Other --seed values give other markets."""
import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from engine.confirmation import CONFIRMED, confirmation
from engine.gates import resolve_settings
from engine.gates.edge import t_statistics
from engine.gates.outlook import holdout_bar
from engine.heldback import Stretch, judge
from engine.outcomes import OutcomeSpec
from engine.sources import DEFAULT_FACTOR, discount
from tests.study_confirmation import DAY, average, change, moves, slow

YEAR = 252
FINDER, WARM = 10 * YEAR, 260        # the finder's own bars, and those before the oldest source so that every rule has values
SEEN = {"all": 1.0, "half": 0.5, "none": 0.0}
SPEC = OutcomeSpec("forward_return", "A", 1)
BARS = {f"bar {prior + 1}": holdout_bar(prior, resolve_settings(None)) [0] for prior in range(3)}


def rules_of(rng, r: np.ndarray, count: int) -> np.ndarray:
    """`count` rules on one market, a third each: new every day, slow and unrelated, and made from past prices."""
    price, out = np.cumsum(r), []
    for i in range(count):
        if i % 3 == 0:
            out.append(rng.normal(size=len(r)))
        elif i % 3 == 1:
            out.append(slow(rng, rng.uniform(0.5, 0.99), len(r)))
        else:
            days = int(rng.integers(2, 250))
            out.append(change(price, days) if i % 2 else price - average(price, days))
    return np.array(out)


def market(rng, count: int, bars: int, real: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(the rules' values, the next day's return, what each rule's product with it adds up to), each day known at its close."""
    r = moves(rng, bars)
    if real:
        x = slow(rng, 0.9, bars)
        r[1:] += real * DAY * x[:-1]
    rules = rules_of(rng, r, count)
    if real:
        rules[0] = x
    return rules[:, WARM:-1], r[WARM + 1:], rules[:, WARM:-1] * r[WARM + 1:]


def pick(products: np.ndarray, first: int, last: int) -> tuple[int, float]:
    """The rule that did best on the source's days, and which way it points."""
    part = products[:, first:last]
    t = part.sum(axis=1) / np.sqrt((part ** 2).sum(axis=1))
    best = int(np.argmax(np.abs(t)))
    return best, float(np.sign(t[best]))


def as_signal(x, y, start: int, d: float) -> bool:
    """Whether the pick is confirmed as a signal, by the engine's own rule."""
    own = Stretch(x[start - FINDER:start], y[start - FINDER:start], np.arange(FINDER), 1)
    held = Stretch(x[start:], y[start:], np.arange(len(x) - start), 1)
    found = float(np.corrcoef(own.values.argsort().argsort(), own.outcomes.argsort().argsort())[0, 1])
    card = {"outcome": SPEC.as_dict(), "measurements": {"rank_correlation": found}, "unseen": {"judged": judge(SPEC, own, held, 0.0), "discount": {"d": d}}}
    return confirmation(card)["status"] == CONFIRMED


def as_strategy(x, y, start: int, sign: float) -> float:
    """The t-statistic of holding the fund on the days the pick likes, over a fixed mix of the same average size."""
    held = (sign * x[start:] > sign * np.median(x[start - FINDER:start])).astype(float)
    return float(t_statistics((held - held.mean()) * y[start:], resolve_settings(None)["edge"]["min_block_bars"])[0])


def one(part: str, rules: tuple, behind: tuple, years: float, real: float, factor: float, seed: int, i: int) -> dict:
    """What one market gives: {(rules, years behind the source, seen, stated, test): (passes without, passes with)}."""
    out, test = {}, int(years * YEAR)
    start = int(max(behind) * YEAR) if max(behind) * YEAR > FINDER else FINDER
    for count in rules:
        rng = np.random.default_rng([seed, i, count])
        x, y, products = market(rng, count, WARM + start + test + 1, real)
        for source_years in behind:
            for seen, share in SEEN.items():
                last = start + int(share * test)
                which, sign = pick(products, last - int(source_years * YEAR), last)
                for stated in (True, False):
                    d = discount({"date": "", "dated": True, "source_years": float(source_years) if stated else None}, last - start, test, factor)["d"]
                    key = (count, source_years, seen, stated)
                    if part == "signals":
                        out[(*key, "confirmed")] = as_signal(x[which], y, start, 0.0), as_signal(x[which], y, start, d)
                    else:
                        t = as_strategy(x[which], y, start, sign)
                        out.update({(*key, name): (t >= bar, t >= bar + d) for name, bar in BARS.items()})
    return out


def shares(part: str, rules=(10, 93), behind=(9, 12, 20), years=2.0, real=0.0, factor=DEFAULT_FACTOR, markets=1000, seed=1, workers=2) -> dict:
    """{(rules, years behind the source, seen, stated, test): (share that passes without the discount, and with it)}."""
    work = partial(one, part, tuple(rules), tuple(behind), years, real, factor, seed)
    if workers < 2:
        rows = [work(i) for i in range(markets)]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(work, range(markets), chunksize=5))
    return {key: tuple(np.mean([r[key] for r in rows], axis=0)) for key in rows[0]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", choices=("signals", "strategies"))
    p.add_argument("--rules", type=int, nargs="+", default=[10, 93])
    p.add_argument("--behind", type=float, nargs="+", default=[9, 12, 20], help="years of data behind the source")
    p.add_argument("--years", type=float, default=2.0, help="length of the test")
    p.add_argument("--real", type=float, default=0.0, help="size of a real effect in the first rule, in days' typical moves")
    p.add_argument("--factor", type=float, default=DEFAULT_FACTOR)
    p.add_argument("--markets", type=int, default=1000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    found = shares(a.part, a.rules, a.behind, a.years, a.real, a.factor, a.markets, a.seed, a.workers)
    error = 100 * math.sqrt(0.05 * 0.95 / a.markets)
    print(f"{a.part}: {a.markets} markets (seed {a.seed}), a test of {a.years:g} years, factor {a.factor:g}"
          + (f", a real effect of {a.real:g}" if a.real else ", nothing behind any rule") + f"; a share of 5% is known to about {error:.1f} points")
    print(f"{'rules':>6}{'years behind':>14}{'seen':>7}{'test':>11}{'no discount':>13}{'years stated':>14}{'not stated':>12}")
    for (count, source, seen, stated, test), (plain, less) in found.items():
        if stated:
            print(f"{count:>6}{source:>14g}{seen:>7}{test:>11}{plain:>13.1%}{less:>14.1%}{found[count, source, seen, False, test][1]:>12.1%}")


if __name__ == "__main__":
    main()
