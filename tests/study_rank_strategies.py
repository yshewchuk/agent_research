"""Where the defaults of `research strategies rank` come from, and whether its order beats two simple ones.

    uv run python -m tests.study_rank_strategies defaults [--records N] [--seed S]
    uv run python -m tests.study_rank_strategies bench OUT [--markets N] [--seed S]

`defaults` makes records of strategies whose truth is known and tries each setting on them. The records differ in how
many signals are real, how strong they are and how much is left of an effect after development, and no setting is fitted to
one of them. `bench` makes a small finished developer benchmark from simulated developers, for `rank --check OUT`.
No model is called and no instance is read.
"""
from __future__ import annotations

import argparse
import itertools

import numpy as np

from engine.ranking.strategy_model import RANGE, Settings, lucky_best

BEST = np.vectorize(lucky_best)
# share of signals that are real, the yearly t of a real one, what is left of it after development
WORLDS = tuple(itertools.product((0.15, 0.35, 0.7), (0.3, 0.6), (1.0, 0.5)))


# ---------- made-up records ----------

def record(rng, real: float, size: float, left: float, count: int = 40) -> dict[str, np.ndarray]:
    """One store's strategies that passed, in units of their own yearly noise. A finder keeps a signal with a t of 2 on
    his 6 to 14 years that is confirmed on the 3 after them. A developer tries versions of a strategy on it, alike in
    their luck and sharing some of the signal's, and hands in the best, which passes with a t of 2 on all of those years."""
    n = 60 * count
    finder = rng.uniform(6, 14, n)
    truth = np.where(rng.random(n) < real, size * rng.lognormal(0, 0.4, n), 0.0)
    seen, held = truth + rng.normal(size=n) / np.sqrt(finder), truth + rng.normal(size=n) / np.sqrt(3)
    keep = (seen * np.sqrt(finder) > 2) & (held * np.sqrt(3) > 0.8)
    finder, truth, seen, held = (x[keep] for x in (finder, truth, seen, held))
    n, years = len(truth), finder + 3
    luck = (finder * (seen - truth) + 3 * (held - truth)) / years                    # the signal's, over all of the years
    tries = np.exp(rng.uniform(np.log(3), np.log(60), n)).astype(int)
    alike = rng.uniform(0.5, 0.9, n)
    results = np.full((n, 60), -np.inf)
    carried = np.clip(rng.uniform(0.2, 0.8, n)[:, None] + 0.1 * rng.normal(size=(n, 60)), 0, 1)
    shared, own = rng.normal(size=(n, 1)), rng.normal(size=(n, 60))
    noise = 0.5 * (luck * np.sqrt(years))[:, None] + np.sqrt(0.75) * (np.sqrt(alike)[:, None] * shared + np.sqrt(1 - alike)[:, None] * own)
    value = carried * truth[:, None] + noise / np.sqrt(years)[:, None]
    results[np.arange(60) < tries[:, None]] = value[np.arange(60) < tries[:, None]]
    best = results.argmax(1)
    row = np.arange(n)
    result, true = results[row, best], carried[row, best] * truth * left
    near = value[row[:, None], rng.integers(0, 60, (n, 6))]                          # settings near the submitted one
    average = (result[:, None] + (0.8 * (result[:, None]) + 0.2 * near).sum(1, keepdims=True)).ravel() / 7
    strength = (0.5 * finder * seen - 1 + 3 * held) / (0.5 * finder + 3 + 4)         # as the signals' ranking has it
    unseen = rng.choice([0.0, 0.0, 0.0, 0.5, 4.0], n)
    came = true + rng.normal(size=n) / np.sqrt(np.maximum(unseen, 1e-9))
    use = np.flatnonzero(result * np.sqrt(years) > 2)[:count]
    out = dict(years=years, result=result, average=average, tries=tries, strength=strength, unseen=unseen,
               came=np.where(unseen > 0, came, 0.0), true=true)
    return {name: x[use] for name, x in out.items()}


def forecast(r: dict, s: Settings) -> tuple[np.ndarray, np.ndarray]:
    w = s.development_year
    below = w * r["years"] + r["unseen"] + s.caution
    above = (w * r["years"] * r["average"] - w * s.picked * BEST(r["tries"]) * np.sqrt(r["years"]) + r["unseen"] * r["came"]
             + s.caution * s.support * np.maximum(r["strength"], 0))
    return above / below, 1 / np.sqrt(below)


def ranks(x) -> np.ndarray:
    return np.argsort(np.argsort(x)).astype(float)


def judged(records: list[dict], s: Settings) -> dict[str, float]:
    order, off, lean, inside = [], [], [], []
    for r in records:
        e, half = forecast(r, s)
        order.append(np.corrcoef(ranks(e), ranks(r["true"] + 1e-9 * np.arange(len(e))))[0, 1])
        off.append(((e - r["true"]) ** 2).mean())
        lean.append((e - r["true"]).mean())
        inside.append((np.abs(e - r["true"]) <= RANGE * half).mean())
    return {"order": np.mean(order), "error": np.sqrt(np.mean(off)), "too_high": np.mean(lean), "in_range": np.mean(inside)}


def defaults(count: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    records = {w: [r for r in (record(rng, *w) for _ in range(count)) if len(r["true"]) >= 15] for w in WORLDS}
    everything = [r for some in records.values() for r in some]
    print(f"{len(everything)} records of up to 40 strategies, in {len(WORLDS)} kinds of world; the true result averages "
          f"{np.mean([r['true'].mean() for r in everything]):.2f} of a year's noise, development said {np.mean([r['result'].mean() for r in everything]):.2f}")
    print("One setting changed at a time. order: rank correlation with the truth; error, too_high: in a year's noise;")
    print("in_range: how often the truth lies in the 90% range")
    base = Settings()

    def line(name, s, of=everything):
        print(f"  {name:24s} " + "  ".join(f"{k} {v:+.3f}" for k, v in judged(of, s).items()))

    line("the defaults", base)
    for name, values in (("development_year", (0.25, 0.5, 1.0)), ("caution", (3, 5, 10, 20)), ("picked", (0.0, 0.25, 0.5, 1.0)),
                         ("support", (0.0, 0.25, 0.5, 0.75))):
        for v in values:
            line(f"{name} {v:g}", Settings(**{name: v}))
    for name, key in (("development result alone", "result"), ("signals alone", "strength")):
        order = [np.corrcoef(ranks(r[key]), ranks(r["true"] + 1e-9 * np.arange(len(r["true"]))))[0, 1] for r in everything]
        print(f"  {name:24s} order {np.mean(order):+.3f}")
    print("The defaults in each kind of world (share real, yearly t of a real signal, left after development):")
    for w, some in records.items():
        if some:
            line(f"{w[0]:.0%} {w[1]} {w[2]:.0%}", base, some)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="part", required=True)
    d = sub.add_parser("defaults")
    d.add_argument("--records", type=int, default=60, help="for each kind of world")
    d.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.part == "defaults":
        defaults(args.records, args.seed)


if __name__ == "__main__":
    main()
