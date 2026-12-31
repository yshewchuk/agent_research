"""Does the time shift (engine/tools/time_shift.py) point at the signal that a strategy can do without?

    uv run python -m tests.study_which_signal make OUT [--kinds a|all] [--parts N] [--seed S] [--workers N] [--minutes M]
    uv run python -m tests.study_which_signal read OUT

No model is called and no instance is read. `make` goes on where an earlier call for the same folder stopped.

THE PLAN, written before the first run (31 December 2026).

Strategies.  Each reads two made-up signals, A and B, on one fund. A rule goes in and out by each signal (its smoothing, level and gap), and
holds either a weighted part for each (30 to 70% for A) or the fund only while both say so. A simulated developer tries 3 to 60 settings at random
and hands in the one with the best t on the 2,400 development days, if that is above 1. Effects are 0.3, 0.5 or 0.8 a year and last. A useful
signal has passed the finder's bar and the unseen years, on the returns that hold both effects.

    a, idle     A is useful. B says nothing, and nobody checked it: it did nothing in the tested years either
    a, lucky    A is useful. B says nothing, but passed the finder's bar and the unseen years by luck, as the useless signals in a ledger have
    b           both are useful, each with an effect of its own
    c           A is useful, and B is a near-copy of it (correlation 0.95) that has passed the same bars
    d           both are lucky

Asked twice in (a), because "useless" means two things. The check can only see the tested years. `idle` is what a developer asks: does this signal
do anything in my strategy? `lucky` is what the ledger holds. The first study found that lucky signals lose their money when they are moved, as real ones do.

The check.  The engine's own delays (20, the same for each view), and its own shares: how much of the result is left with A late, with B late, with both.
Measured on the last three quarters of the development days. Where the own result there has a t below 1 the check gives no share; those are counted and left out.

Read in two ways, neither of which the reply suggests:
  - NAMED: of the two, the signal with the larger share left. A coin toss names the useless one in half of the cases.
  - DISPENSABLE: 100% lies inside or below the 90% range of a signal's delayed versions, so the strategy's own result does not stand out from them.

(a) WORKS for a kind of useless signal if both hold: the useless one is NAMED in more than two thirds of the strategies, by the lower end of the 90% range; and
the useful one alone is DISPENSABLE, which points at the wrong one, in less than one in ten, by the upper end.
If it does not work for `idle` the study ends there. (a) is run and read first. If it works for `idle` and not for `lucky`, b, c and d are run, and
the answer is given as that: it finds what did nothing in the tested years, and not what was luck.

(b) How often a useful signal is called DISPENSABLE, over all of them, and over those that truly carry at least a fifth of the strategy: what the planted effects alone
give on 1,750 later days, less the same with the signal delayed. (c) How often one, both, or neither of the copies is DISPENSABLE, and what is left with one late and with
both late. (d) The same as (c). A useless pair that looks needed is no fault of the check, but it is what a reader has to know.

Ranges are 90%, from drawing the strategies again. Also: how far the shares from 20 delays are from those of every delay there is, on one strategy in ten.

What I expect: it works for `idle`, not for `lucky` (named in 50 to 60%). In (b) a useful signal looks dispensable in 10 to 25%, more often where it carries little. In (c)
both copies look dispensable much more often than in (b). In (d) both look needed about as often as in (b).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from engine.luck.markets import (DAYS, FINDER, HORIZONS, MEMORY, SEEN, UNSEEN, LATER, Bars, Case, World, draw, finder_t, judged, size_of, wander)
from engine.luck.sweeps import holdings, profits, t_of
from engine.tools.time_shift import LEAST_MOVE, Late, above_zero, beside, moves
from tests.study_time_shift import GAPS, LEVELS, SIZES, SMOOTHINGS, in_parts, smoothed, yearly

KINDS = ("a, idle", "a, lucky", "b", "c", "d")
COPY = 0.95                      # how alike a near-copy is
A_PART, EVERY_DELAY = 10, 10     # strategies of a kind in one file; one in so many is also run with every delay
BATCH, SMALL_BATCH = 1000, 20
DRAWS = 2000
CARRIES = 0.2                    # the part of the true result that a useful signal carries, to count as one the strategy rests on


# ---------- two signals on one fund ----------

def passes(signal: np.ndarray, returns: np.ndarray, horizon: int) -> bool:
    return bool(finder_t(signal[:FINDER], returns[:FINDER], horizon) >= Bars().finder_t and judged(signal[:SEEN], returns[:SEEN], horizon)[1])


def second(rng, kind: str, case: Case) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(signal B, the fund's returns, what is planted in them), or None where this draw did not pass."""
    returns, planted = case.returns, case.planted
    if kind == "a, idle":
        return wander(rng, rng.choice(MEMORY, 1), DAYS)[0], returns, planted
    if kind == "c":
        signal = COPY * case.signal + math.sqrt(1 - COPY ** 2) * wander(rng, rng.choice(MEMORY, 1), DAYS)[0]
        return (signal, returns, planted) if passes(signal, returns, case.horizon) else None
    if kind == "b":
        for _ in range(SMALL_BATCH):
            first, rest = wander(rng, np.repeat(rng.choice(MEMORY), 2), DAYS)
            push = np.concatenate([[0.0], math.sqrt(2) * size_of(float(rng.choice(SIZES))) * first[:-1]])
            signal = (first + rest) / math.sqrt(2)
            if passes(signal, returns + push, int(rng.choice(HORIZONS))) and passes(case.signal, returns + push, case.horizon):
                return signal, returns + push, planted + push
        return None
    memory, horizon = rng.choice(MEMORY, BATCH), int(rng.choice(HORIZONS))                    # a lucky one, in `a, lucky` and `d`
    start = wander(rng, memory, FINDER)
    t = finder_t(start, returns[:FINDER], horizon)
    for k in np.flatnonzero(np.abs(t) >= Bars().finder_t):
        signal = np.sign(t[k]) * np.concatenate([start[k], wander(rng, memory[k:k + 1], UNSEEN + LATER, start[k:k + 1, -1])[0]])
        if passes(signal, returns, horizon):
            return signal, returns, planted
    return None


# ---------- a strategy on both ----------

def held(p: dict, signals: dict[str, np.ndarray], scales: dict, first: int = 0) -> np.ndarray:
    """What the rule holds at each close from day `first` on, where it begins."""
    a, b = (holdings(smoothed(signals[x][first:], p[x]["smooth"]) / scales[x, p[x]["smooth"]], (p[x]["level"],), (p[x]["gap"],))[0] for x in "AB")
    return a * b if p["both"] else p["weight"] * a + (1 - p["weight"]) * b


def views(p: dict, signals: dict, scales: dict, returns: np.ndarray, days: list[int], first: int) -> tuple[float, float, dict[str, np.ndarray]]:
    """(own yearly result from day `first` on, its t, {which signal is late: the result of each delayed version})."""
    def daily(late: Late) -> np.ndarray:
        return profits(held(p, late(signals), scales, first), returns[first:])

    own = daily(Late(first, 0))
    return float(own.mean() * 252), float(t_of(own)), {name: np.array([daily(Late(first, k, only)).mean() * 252 for k in days])
                                                       for name, only in (("A", "A"), ("B", "B"), ("both", None))}


def strategy(rng, kind: str, case: Case, every_delay: bool) -> dict | None:
    found = second(rng, kind, case)
    if found is None:
        return None
    b, returns, planted = found
    signals, both, best = {"A": case.signal, "B": b}, bool(rng.random() < 0.5), None
    scales = {(x, s): float(smoothed(signals[x], s)[:SEEN].std()) for x in "AB" for s in SMOOTHINGS}
    for _ in range(int(np.exp(rng.uniform(math.log(3), math.log(60))))):
        p = {x: {"smooth": int(rng.choice(SMOOTHINGS)), "level": float(rng.choice(LEVELS)), "gap": float(rng.choice(GAPS))} for x in "AB"}
        p |= {"both": both, "weight": float(rng.choice((0.3, 0.4, 0.5, 0.6, 0.7)))}
        hold = held(p, signals, scales)[:SEEN]
        if hold.std() < 0.05:
            continue
        t = float(t_of(profits(hold, returns[:SEEN])))
        if best is None or t > best[0]:
            best = t, p
    if best is None or best[0] <= 1:
        return None
    t, p = best
    first, days = moves(SEEN)
    dev = {x: s[:SEEN] for x, s in signals.items()}
    own, own_t, late = views(p, dev, scales, returns[:SEEN], days, first)
    row = {"kind": kind, "t": t, "both": both, "own": own, "own_t": own_t, "shown": above_zero(own, own_t),
           "views": {name: beside(own, own_t, moved) for name, moved in late.items()}}
    # the truth: what was planted alone, on the later days, with each signal on time and delayed
    after = {x: s[SEEN - first:] for x, s in signals.items()}
    true, _, truly = views(p, after, scales, planted[SEEN - first:], days, first)
    row |= {"true": true, "truly_left": {name: float(moved.mean()) for name, moved in truly.items()}}
    if every_delay:
        row["every_delay"] = {name: beside(own, own_t, moved) for name, moved in
                              views(p, dev, scales, returns[:SEEN], list(range(LEAST_MOVE, first + 1)), first)[2].items()}
    return row


def part(job: tuple[Path, str, int, int]) -> None:
    out, kind, seed, number = job
    rng, rows = np.random.default_rng([seed, number, KINDS.index(kind)]), []
    while len(rows) < A_PART:
        for case in draw(rng, World(0.0) if kind == "d" else World(float(rng.choice(SIZES))), Bars())[:2]:
            if len(rows) < A_PART and (found := strategy(rng, kind, case, len(rows) % EVERY_DELAY == 0)) is not None:
                rows.append(found)
    file = file_of(job)
    file.with_suffix(".writing").write_text(json.dumps(rows))
    os.replace(file.with_suffix(".writing"), file)


def file_of(job: tuple[Path, str, int, int]) -> Path:
    out, kind, seed, number = job
    return out / f"{kind.replace(', ', '-')}-{seed}-{number:04d}.json"


# ---------- what it said ----------

def dispensable(view: dict) -> bool:
    return view["left_range_90"][1] >= 1


def share(rng, yes, counted=None) -> tuple[float, float, float]:
    """(share of yes, the ends of its 90% range), a row for each strategy, which is drawn again as a whole. `counted`: which entries count."""
    yes = np.asarray(yes, dtype=float).reshape(len(yes), -1)
    counted = np.ones(yes.shape) if counted is None else np.asarray(counted, dtype=float).reshape(yes.shape)
    hits, of = (yes * counted).sum(axis=1), counted.sum(axis=1)
    if not of.sum():
        return (math.nan,) * 3
    drawn = rng.integers(len(yes), size=(DRAWS, len(yes)))
    low, high = np.nanquantile(hits[drawn].sum(axis=1) / of[drawn].sum(axis=1), (0.05, 0.95))
    return float(hits.sum() / of.sum()), float(low), float(high)


def said(found: tuple[float, float, float]) -> str:
    return "{:.0%} ({:.0%} to {:.0%})".format(*found)


def read(out: Path) -> Iterator[str]:
    rng = np.random.default_rng(3)
    rows = [r for f in sorted(out.glob("*.json")) for r in json.loads(f.read_text())]
    for kind in KINDS:
        all_rows = [r for r in rows if r["kind"] == kind]
        some = [r for r in all_rows if r["shown"]]
        if not some:
            continue
        left = {x: np.array([r["views"][x]["left"] for r in some]) for x in ("A", "B", "both")}
        spare = {x: np.array([dispensable(r["views"][x]) for r in some]) for x in ("A", "B", "both")}
        yield (f"{kind}: {len(all_rows)} strategies, {len(all_rows) - len(some)} without a share (own t below 1). Average t {np.mean([r['t'] for r in all_rows]):.1f}, "
               f"{np.mean([r['true'] > 0 for r in all_rows]):.0%} truly worth something")
        yield "  left, middle and middle half: " + ", ".join("{} late {:.0%} ({:.0%} to {:.0%})".format(x, *np.quantile(v, (0.5, 0.25, 0.75))) for x, v in left.items())
        if kind.startswith("a"):
            named, wrong = share(rng, left["B"] > left["A"]), share(rng, spare["A"] & ~spare["B"])
            yield f"  the useless one is NAMED in {said(named)}"
            for title, both in (("a part for each", False), ("only while both", True)):
                yield f"    where the rule holds {title}: {said(share(rng, [r['views']['B']['left'] > r['views']['A']['left'] for r in some if r['both'] == both]))}"
            yield (f"  DISPENSABLE: the useless one alone {said(share(rng, spare['B'] & ~spare['A']))}, the useful one alone {said(wrong)}, both {said(share(rng, spare['A'] & spare['B']))}, "
                   f"neither {said(share(rng, ~spare['A'] & ~spare['B']))}")
            yield f"  so it {'WORKS' if named[1] > 2 / 3 and wrong[2] < 0.1 else 'DOES NOT WORK'} for this kind, by the plan's rule"
        else:
            yield (f"  DISPENSABLE: only one {said(share(rng, spare['A'] ^ spare['B']))}, both {said(share(rng, spare['A'] & spare['B']))}, neither "
                   f"{said(share(rng, ~spare['A'] & ~spare['B']))}; all signals together {said(share(rng, spare['both']))}")
        if kind == "b":
            pairs, worth = np.column_stack([spare["A"], spare["B"]]), np.array([r["true"] > 0 for r in some])
            carries = np.array([[1 - r["truly_left"][x] / r["true"] >= CARRIES for x in "AB"] if r["true"] > 0 else [False, False] for r in some])
            yield f"  a useful signal is DISPENSABLE in {said(share(rng, pairs))} of all"
            for title, which in (("at least", carries), ("less than", ~carries & worth[:, None])):
                yield f"    of the {which.sum()} that truly carry {title} a fifth of the strategy: {said(share(rng, pairs, which))}"
    whole = [r for r in rows if "every_delay" in r and r["shown"]]
    if whole:
        off = {x: np.array([r["views"][x]["left"] - r["every_delay"][x]["left"] for r in whole]) for x in ("A", "B", "both")}
        yield (f"20 delays against every delay, on {len(whole)} strategies, in points of the share left (typical size, lean): "
               + ", ".join(f"{x} late {100 * v.std():.0f}, {100 * v.mean():+.0f}" for x, v in off.items()))
        alike = [dispensable(r["views"][x]) == dispensable(r["every_delay"][x]) for r in whole for x in "AB"]
        yield f"  DISPENSABLE comes out the same in {np.mean(alike):.0%}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    m = sub.add_parser("make")
    m.add_argument("out", type=Path)
    m.add_argument("--kinds", choices=("a", "all"), default="a")
    m.add_argument("--parts", type=int, default=30, help="for each kind")
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--workers", type=int, default=1)
    m.add_argument("--minutes", type=float, default=1.0)
    sub.add_parser("read").add_argument("out", type=Path)
    args = p.parse_args()
    if args.what == "read":
        print("\n".join(read(args.out)))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    kinds = KINDS if args.kinds == "all" else [k for k in KINDS if k.startswith("a")]
    in_parts(part, [(args.out, kind, args.seed, n) for n in range(args.parts) for kind in kinds], lambda job: file_of(job).exists(), args.workers, args.minutes)


if __name__ == "__main__":
    main()
