"""What sessions that share a record (`agent bench --shared-record`) can and cannot show, with simulated finders.

No model is called and no real data is read:

    uv run python -m tests.study_shared_record --part curves       # what the finders reach, in a row and apart
    uv run python -m tests.study_shared_record --part compare      # does a row tell a lack of coordination from a limit?
    uv run python -m tests.study_shared_record --part stop         # how often the stop rule ends a row too early

The markets are the benchmark's own. On each, every planted effect has forms a finder may hit on, its ideal
signal and noisier ones, each confirmed or not by the engine's own rule. A session takes some looks. A look goes to
a familiar place, where the strong and clear effects are, or to an unfamiliar one, where one of the others is hit now
and then; an effect looked at is registered with a chance that falls with its strength. The comparison is the one
`agent compare-shared` makes (`set_against`). The finders:

    ignores      takes no notice of the record
    skips        looks somewhere unfamiliar instead when what it looks at is on record
    half skips   does so every other time
    limited      never gets anything from an unfamiliar place, with the record or without
    stronger     another model, in independent sessions only: more looks, more of them unfamiliar, more hits

`skips` and `limited` look much alike in independent sessions: that is the case the benchmark is for.
"""
from __future__ import annotations

import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from engine.agents.bench_market import HELD_BACK
from engine.agents.marketwide_market import marketwide_market, observable
from engine.agents.shared_record import confirms, expected_different, full_and_seen, levelled, set_against

# correlation of each form with the ideal signal; each form is as likely as another
FORMS = {"rough": (1.0, 0.8, 0.8, 0.6, 0.6, 0.4), "good": (1.0, 1.0, 0.9, 0.9, 0.8, 0.8)}
SEES = {"strong": 0.8, "clear": 0.7, "moderate": 0.6, "faint": 0.4, "weak": 0.4}     # the chance a look at one ends in a signal
EASY = ("strong", "clear")
FIRST_SEED = 1000


@dataclass(frozen=True)
class Finder:
    looks: int
    familiar: float                                  # the share of looks that go to a familiar place
    hits: float                                      # how often an unfamiliar place holds an effect
    skips: float = 0.0                               # how often it turns away from what is on record


FINDERS = {
    "ignores": Finder(4, 0.9, 0.4),
    "skips": Finder(4, 0.9, 0.4, 1.0),
    "half skips": Finder(4, 0.9, 0.4, 0.5),
    "limited": Finder(4, 0.9, 0.0, 1.0),
    "stronger": Finder(7, 0.6, 0.6),
}


# ---------- the markets ----------

def _forms(job: tuple[int, str]) -> list[tuple[str, list[bool]]]:
    """Each planted effect of a market: its strength, and whether each of its forms would be confirmed."""
    warnings.simplefilter("ignore")
    seed, quality = job
    market, rng = marketwide_market(seed), np.random.default_rng([seed, 86])
    full, seen = full_and_seen(market, HELD_BACK)

    def noisy(x: np.ndarray, r: float) -> np.ndarray:
        out, ok = np.full(len(x), np.nan), np.isfinite(x)
        ranks = np.argsort(np.argsort(x[ok])) / max(ok.sum() - 1, 1)
        out[ok] = r * (ranks - 0.5) * 12 ** 0.5 + (1 - r * r) ** 0.5 * rng.standard_normal(ok.sum())
        return out

    def form(x, r: float):
        return x if r == 1.0 else {s: noisy(v, r) for s, v in x.items()} if isinstance(x, dict) else noisy(x, r)

    return [(e.tier, [confirms(e, form(observable(e, full), r), full, seen) for r in FORMS[quality]]) for e in market.effects]


def library(count: int, quality: str, workers: int) -> list:
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(_forms, [(FIRST_SEED + i, quality) for i in range(count)]))


# ---------- the finders ----------

def session(rng, finder: Finder, market: list, record: set[int]) -> tuple[set[int], set[int]]:
    """The effects one session registers a form of, and those of which its form is confirmed."""
    easy = [i for i, (tier, _) in enumerate(market) if tier in EASY]
    others = [i for i, (tier, _) in enumerate(market) if tier not in EASY]
    found, confirmed = set(), set()
    for _ in range(finder.looks):
        at = easy[rng.integers(len(easy))] if rng.random() < finder.familiar else None
        if at is None or (at in record | found and rng.random() < finder.skips):
            at = others[rng.integers(len(others))] if rng.random() < finder.hits else None
        if at is None or at in found or rng.random() >= SEES[market[at][0]]:
            continue
        found.add(at)
        if market[at][1][rng.integers(len(market[at][1]))]:
            confirmed.add(at)
    return found, confirmed


def row(rng, finder: Finder, market: list, sessions: int) -> list[tuple[set, set]]:
    """What each session of a row found and confirmed, every one with the record of those before."""
    record, out = set(), []
    for _ in range(sessions):
        out.append(session(rng, finder, market, record))
        record |= out[-1][0]
    return out


def alone(rng, finder: Finder, market: list, sessions: int) -> list[tuple[set, set]]:
    return [session(rng, finder, market, set()) for _ in range(sessions)]


def only(what: int, sessions: list[tuple[set, set]]) -> list[set]:
    return [s[what] for s in sessions]


WHATS = ("found", "confirmed")


# ---------- can the comparison tell them apart? ----------

def _verdicts(job: tuple) -> list[dict]:
    lib, name, markets, rows, sessions, own, other, experiments = job
    rng, weak = np.random.default_rng([markets, rows, sessions, own, other, *name.encode()]), FINDERS[name]
    seen: dict = {what: [] for what in WHATS}
    for _ in range(experiments):
        chosen = [lib[i] for i in rng.choice(len(lib), markets, replace=False)]
        held = [[row(rng, weak, m, sessions) for _ in range(rows)] for m in chosen]
        mine, theirs = ([alone(rng, f, m, n) for m in chosen] for f, n in ((weak, own), (FINDERS["stronger"], other)))
        for i, what in enumerate(WHATS):
            r = set_against([[only(i, x) for x in m] for m in held], {"own": [only(i, x) for x in mine], "other": [only(i, x) for x in theirs]})
            against = r["against"]["own"]
            seen[what].append((against["mean"], against["verdict"], r["gap"]["verdict"], r["from_halfway"]["verdict"]))
    out = []
    for what, results in seen.items():
        mean, verdict, gap, middle = zip(*results)
        out.append({"design": (markets, rows, sessions, own, other), "finder": name, "what": what, "mean": np.mean(mean),
                    "more": np.mean([v == "more" for v in verdict]), "fewer": np.mean([v == "fewer" for v in verdict]),
                    "gap": np.mean([g == "more" for g in gap]),
                    **{k: np.mean([m == k for m in middle]) for k in ("nearer to the other model", "nearer to its own", "cannot tell")}})
    return out


def run_curves(lib: list) -> None:
    rng, at = np.random.default_rng(86), (1, 2, 3, 5, 7, 10, 14, 20)
    free = {name: [alone(rng, f, m, 60) for m in lib] for name, f in FINDERS.items()}
    held = {name: [row(rng, f, m, max(at)) for m in lib for _ in range(20)] for name, f in FINDERS.items() if name != "stronger"}
    for i, what in enumerate(WHATS):
        print(f"\nDifferent effects {what} a market, mean, after     " + "  ".join(f"{k:4}" for k in at))
        for name in FINDERS:
            print(f"  {name:11} independent sessions            " + "  ".join(f"{np.mean([expected_different(only(i, s), k) for s in free[name]]):4.1f}" for k in at))
            if name in held:
                print(f"  {'':11} sessions of a row               "
                      + "  ".join(f"{np.mean([len(set().union(*only(i, r)[:k])) for r in held[name]]):4.1f}" for k in at))


# planted markets, rows, sessions a row, independent sessions a market of the model itself and of the stronger one
DESIGNS = [(5, 1, 7, 7, 7), (5, 2, 7, 7, 7), (5, 3, 7, 7, 7), (5, 1, 7, 4, 4), (5, 3, 7, 4, 4), (10, 1, 7, 7, 7), (5, 1, 14, 14, 14)]


def run_compare(lib: list, experiments: int, workers: int) -> None:
    jobs = [(lib, name, *d, experiments) for d in DESIGNS for name in ("ignores", "skips", "half skips", "limited")]
    print(f"\n{experiments} made-up benchmarks each, so that a share is good to about {1.645 * (0.25 / experiments) ** 0.5:.0%}.")
    print("`own` and `other`: independent sessions a market of the model itself and of the stronger one.")
    print("markets rows sessions own other  finder      effects     row minus own  surely more  fewer | gap sure  nearer other  nearer own  cannot tell")
    with ProcessPoolExecutor(workers) as pool:
        for results in pool.map(_verdicts, jobs):
            for r in results:
                markets, rows, sessions, own, other = r["design"]
                print(f"{markets:7} {rows:4} {sessions:8} {own:3} {other:5}  {r['finder']:11} {r['what']:10} {r['mean']:+13.2f} {r['more']:12.0%} {r['fewer']:6.0%} | "
                      f"{r['gap']:8.0%} {r['nearer to the other model']:13.0%} {r['nearer to its own']:11.0%} {r['cannot tell']:12.0%}", flush=True)


# ---------- the stop rule ----------

def run_stop(lib: list, experiments: int) -> None:
    rng = np.random.default_rng(87)
    print("\nA row with one effect left to find, from the last session that added one. `held`: sessions until the row ends")
    print("stop after   chance a session   ends too early   by formula   held   of these after the last effect, for nothing")
    for stop in (3, 4, 5, 6):
        for chance in (0.1, 0.2, 0.3):
            early, held = 0, []
            for _ in range(experiments * 5):
                sessions, left = [{"known"}], True
                while not levelled(sessions, stop):
                    hit = left and rng.random() < chance
                    sessions.append({"left"} if hit else set())
                    left = left and not hit
                early += left
                held.append(len(sessions) - 1)
            print(f"{stop:10} {chance:18.0%} {early / len(held):16.0%} {(1 - chance) ** stop:12.0%} {np.mean(held):6.1f} {stop:10}")
    print("\nWhole rows of the simulated finders, 30 sessions, ended where a rule on new confirmed effects, or on new found ones, ends them")
    print("finder       rule on     stop after   sessions held   confirmed, of 30 sessions'   found, of 30 sessions'   rows that missed a confirmed one")
    for name in ("skips", "limited"):
        whole = [row(rng, FINDERS[name], m, 30) for m in lib for _ in range(20)]
        for by, rule in ((1, "confirmed"), (0, "found")):
            for stop in (3, 4, 5, 6):
                ends = [next(k for k in range(1, 31) if k == 30 or levelled(only(by, r[:k]), stop)) for r in whole]
                got, most = ([[len(set().union(*only(i, r[:k]))) for i in (0, 1)] for r, k in zip(whole, upto)] for upto in (ends, [30] * len(whole)))
                (found, confirmed), (all_found, all_confirmed) = np.mean(got, axis=0), np.mean(most, axis=0)
                print(f"{name:12} {rule:11} {stop:10} {np.mean(ends):15.1f} {confirmed:13.1f} of {all_confirmed:3.1f} ({confirmed / all_confirmed:4.0%}) "
                      f"{found:12.1f} of {all_found:4.1f} ({found / all_found:4.0%}) {np.mean([g[1] < m[1] for g, m in zip(got, most)]):23.0%}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", choices=("curves", "compare", "stop", "all"), default="all")
    parser.add_argument("--forms", choices=tuple(FORMS), default="rough", help="how near the forms finders hit on come to the ideal signal")
    parser.add_argument("--markets", type=int, default=40, help="how many of the benchmark's markets to draw from")
    parser.add_argument("--experiments", type=int, default=150)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if min(args.markets, args.experiments, args.workers) < 1:
        parser.error("--markets, --experiments and --workers must be at least 1")
    if args.part in ("compare", "all") and args.markets < (most := max(d[0] for d in DESIGNS)):
        parser.error(f"--part {args.part} draws benchmarks of up to {most} markets: --markets must be at least {most}")
    lib = library(args.markets, args.forms, args.workers)
    for tier in SEES:
        each = [f for m in lib for t, f in m if t == tier]
        print(f"{tier:9} effects a market {len(each) / len(lib):.1f}, ideal form confirmed {np.mean([f[0] for f in each]):.0%}, any form {np.mean(each):.0%}")
    if args.part in ("curves", "all"):
        run_curves(lib)
    if args.part in ("compare", "all"):
        run_compare(lib, args.experiments, args.workers)
    if args.part in ("stop", "all"):
        run_stop(lib, args.experiments)


if __name__ == "__main__":
    main()
