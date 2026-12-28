"""Run the checks on made-up signals and strategies that already passed, and say how well each tells them apart."""
from __future__ import annotations

import math
import multiprocessing
from collections import defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace

import numpy as np

from .checks import CHECKS, SIGNAL, STRATEGY, Signal
from .markets import FINDER, LATER, UNSEEN, YEAR, Bars, World, draw
from .sets import report as sets_report, some_sets
from .sweeps import NARROW, WIDE, strategy

STRENGTHS, SHARES = (0.3, 0.5, 0.8), (1.0, 0.5, 0.25)
LUCKY = World(0.0)
REAL = [World(s, share) for share in SHARES for s in STRENGTHS] + [World(s, left=0.5) for s in STRENGTHS]
MIDDLE = World(0.5)
A_JOB = 10                    # signals that passed, drawn by one task
GIVE_UP = 10_000              # batches without enough of them
FOLDS = 10
LITTLE = 0.03                 # an addition to the share above that is too small to be of use


@dataclass(frozen=True)
class Job:
    world: World
    bars: Bars
    seed: tuple
    checks: tuple[str, ...]


def work(job: Job) -> list[dict]:
    """A row for each signal and each strategy, with every check's number and the truth."""
    rng, cases = np.random.default_rng(job.seed), []
    for _ in range(GIVE_UP):
        cases += draw(rng, job.world, job.bars)
        if len(cases) >= A_JOB:
            break
    signal_checks, strategy_checks = ([c for c in map(CHECKS.get, job.checks) if kind in c.judges]
                                      for kind in (SIGNAL, STRATEGY))
    rows = []
    for number, case in enumerate(cases[:A_JOB]):
        same = {"signal": (*job.seed, number), "world": job.world, "both": (case.finder_t, case.unseen_t)}
        if signal_checks:
            view = Signal(case)
            rows.append({**same, "judged": SIGNAL, "real": job.world.strength > 0,
                         "checks": {c.name: c.score(view) for c in signal_checks}})
        if not strategy_checks:
            continue
        # a lucky signal gives a strategy for every kind of sweep; a real one for the kind its world names
        shares = SHARES if not job.world.strength else (job.world.share,)
        for sweep, share in [(WIDE, s) for s in shares] + ([(NARROW, 1.0)] if job.world.share == 1 else []):
            made = strategy(replace(case, world=replace(job.world, share=share)), sweep)
            if made is not None:
                rows.append({**same, "judged": STRATEGY, "sweep": sweep, "share": share, "real": made.good,
                             "checks": {c.name: c.score(made) for c in strategy_checks}, "later": made.later})
    return rows


def jobs(lucky: int, real: int, bars: Bars, seed: int, checks: tuple[str, ...]) -> list[Job]:
    return [Job(world, bars, (seed, place, k), checks) for place, world in enumerate([LUCKY, *REAL])
            for k in range(math.ceil((real if world.strength else lucky) / A_JOB))]


def _side_by_side(what: Callable, todo: list[tuple], processes: int, done: Callable[[int, int], None]) -> list:
    """What `what` finds for each entry, in order: the same however many processes."""
    found = []

    def take(results):
        for n, one in enumerate(results, 1):
            found.extend(one)
            done(n, len(todo))

    if processes < 2:
        take(what(*t) for t in todo)
    else:
        with ProcessPoolExecutor(processes, multiprocessing.get_context("spawn")) as pool:
            take(pool.map(what, *zip(*todo)))
    return found


def run(lucky: int = 600, real: int = 150, bars: Bars = Bars(), seed: int = 0, checks: tuple[str, ...] = tuple(CHECKS),
        processes: int = 4, done: Callable[[int, int], None] = lambda n, of: None) -> list[dict]:
    return _side_by_side(work, [(job,) for job in jobs(lucky, real, bars, seed, checks)], processes, done)


def run_sets(count: int = 400, bars: Bars = Bars(), seed: int = 0, processes: int = 4,
             done: Callable[[int, int], None] = lambda n, of: None) -> Iterator[str]:
    todo = [((seed, len(REAL) + 1, k), A_JOB, bars) for k in range(math.ceil(count / A_JOB))]
    yield from sets_report(_side_by_side(some_sets, todo, processes, done))


# ---------- scores ----------

def _pairs_won(real, lucky) -> tuple[np.ndarray, np.ndarray]:
    """(for each real one the share of lucky ones it scores above, for each lucky one the share of real ones above it),
    ties counting half."""
    real, lucky = np.asarray(real, dtype=float), np.asarray(lucky, dtype=float)
    order_l, order_r = np.sort(lucky), np.sort(real)
    beats = (np.searchsorted(order_l, real, "left") + np.searchsorted(order_l, real, "right")) / (2 * len(lucky))
    loses = 1 - (np.searchsorted(order_r, lucky, "left") + np.searchsorted(order_r, lucky, "right")) / (2 * len(real))
    return beats, loses


def _error(beats: np.ndarray, loses: np.ndarray) -> float:
    return math.sqrt(beats.var(ddof=1) / len(beats) + loses.var(ddof=1) / len(loses))


def above(real, lucky) -> tuple[float, float]:
    """(how often a real one scores above a lucky one, ties counting half; the standard error of that)."""
    if min(len(real), len(lucky)) < 2:
        return math.nan, math.nan
    beats, loses = _pairs_won(real, lucky)
    return float(beats.mean()), _error(beats, loses)


def _fitted(x: np.ndarray, real: np.ndarray) -> np.ndarray:
    """Weights of a logistic regression, with a constant and a touch of shrinkage so that it always has an answer."""
    x = np.column_stack([np.ones(len(x)), x])
    weights = np.zeros(x.shape[1])
    for _ in range(25):
        share = 1 / (1 + np.exp(-np.clip(x @ weights, -30, 30)))
        step = np.linalg.solve((x * (share * (1 - share))[:, None]).T @ x + 1e-2 * np.eye(x.shape[1]),
                               x.T @ (real - share) - 1e-2 * weights)
        weights += step
        if np.abs(step).max() < 1e-8:
            break
    return weights


def _even(values: np.ndarray) -> np.ndarray:
    """Places among all values, -1 to 1: a check's scale is its own affair, its order is what counts."""
    order = np.sort(values)
    return (np.searchsorted(order, values, "left") + np.searchsorted(order, values, "right")) / len(values) - 1


def added(rows: list[dict], name: str) -> tuple[float, float]:
    """(how much more often a real one scores above a lucky one when the check joins the finder's t and the unseen t,
    the standard error of that). Both scores are the best mix of their parts, found on nine tenths of the signals and
    used on the last tenth, in turn."""
    real = np.array([r["real"] for r in rows], dtype=float)
    if min(real.sum(), len(real) - real.sum()) < 2 * FOLDS:
        return math.nan, math.nan
    both = np.array([r["both"] for r in rows])
    # the two t's, their squares and their product: a check that is only a bent copy of them is to add nothing
    both = np.column_stack([both, both ** 2, both[:, 0] * both[:, 1]])
    both = (both - both.mean(0)) / both.std(0)
    more = np.column_stack([both, _even(np.array([r["checks"][name] for r in rows]))])
    signals = {key: n for n, key in enumerate(dict.fromkeys(r["signal"] for r in rows))}
    fold = np.random.default_rng(0).permutation(len(signals))[[signals[r["signal"]] for r in rows]] % FOLDS
    scores = np.empty((2, len(rows)))
    for k in range(FOLDS):
        for score, x in zip(scores, (both, more)):
            weights = _fitted(x[fold != k], real[fold != k])
            score[fold == k] = weights[0] + x[fold == k] @ weights[1:]
    (beats, loses), (beats_more, loses_more) = (_pairs_won(s[real == 1], s[real == 0]) for s in scores)
    return float((beats_more - beats).mean()), _error(beats_more - beats, loses_more - loses)


def verdict(value: float, error: float) -> str:
    """From the 90% range and not from its middle."""
    if math.isnan(value):
        return "too few cases to say"
    low, high = value - 1.645 * error, value + 1.645 * error
    word = (("adds something" + (", too little to be of use" if high < LITTLE else "")) if low > 0 else
            "adds nothing measurable" if high < LITTLE else "too few cases to say")
    return f"{word} ({value:+.3f}, 90% range {low:+.3f} to {high:+.3f})"


def _verdicts(rows: list[dict], names: list[str], what: str) -> Iterator[str]:
    real = sum(r["real"] for r in rows)
    yield f"What each adds to the finder's t and the unseen t together, on {what}: {real} against {len(rows) - real}."
    for name in names:
        yield f"  {name}: {verdict(*added(rows, name))}. [{CHECKS[name].says}]"


def _numbers(rows: list[dict], name: str) -> list[float]:
    return [r["checks"][name] for r in rows if name in r["checks"]]


def _cell(real: list[dict], lucky: list[dict], name: str) -> str:
    value, error = above(_numbers(real, name), _numbers(lucky, name))
    return "-" if math.isnan(value) else f"{value:.2f} ±{1.645 * error:.2f}"


def _passed(rows: list[dict], name: str) -> str:
    values = _numbers(rows, name)
    return f"{np.mean(np.array(values) >= CHECKS[name].bar):.0%}" if values else "-"


def _table(head: list[str], lines: list[list[str]]) -> Iterator[str]:
    widths = [max(len(line[i]) for line in [head, *lines]) for i in range(len(head))]
    for line in [head, *lines]:
        yield ("  " + "  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(line, widths)))).rstrip()


def _signals(rows: list[dict], names: list[str]) -> Iterator[str]:
    by = defaultdict(list)
    for r in rows:
        by[r["world"]].append(r)
    lucky = by.pop(LUCKY, [])
    columns = [("0.3", World(0.3)), ("0.5", MIDDLE), ("0.8", World(0.8)), ("0.5, half left", World(0.5, left=0.5)),
               ("0.5, quarter related", World(0.5, 0.25))]
    yield "SIGNALS. Is the effect real?"
    yield (f"How often a real signal scores above a lucky one, after both passed (0.5 is no help), for {len(lucky)} lucky "
           f"signals and {min(len(by[w]) for _, w in columns)} or more real ones a column.")
    yield "Columns: the true strength, as a yearly Sharpe ratio; half left: half of it after the finder's years; quarter"
    yield "related: related funds have a quarter of it (they have all of it elsewhere). Then the share let through at the bar."
    yield from _table(["check", *(c for c, _ in columns), "bar", "lucky", "real 0.5"],
                      [[n, *(_cell(by[w], lucky, n) for _, w in columns), f"{CHECKS[n].bar:g}", _passed(lucky, n),
                        _passed(by[MIDDLE], n)] for n in names])
    yield from _verdicts(rows, names, "real signals of every kind against lucky ones")


def _strategies(rows: list[dict], names: list[str]) -> Iterator[str]:
    def pool(sweep, share, left=1.0):
        return [r for r in rows if r["sweep"] == sweep and r["share"] == share
                and (r["world"] == LUCKY or r["world"].left == left)]

    columns = [("narrow", pool(NARROW, 1.0)), ("wide", pool(WIDE, 1.0)), ("wide, half", pool(WIDE, 0.5)),
               ("wide, quarter", pool(WIDE, 0.25)), ("wide, half left", pool(WIDE, 1.0, 0.5))]
    split = {name: ([r for r in found if r["real"]], [r for r in found if not r["real"]]) for name, found in columns}
    yield "STRATEGIES. Do the trading rules work?"
    yield ("How often a good strategy scores above a lucky one. A strategy is the best setting of a sweep on a signal that "
           "passed, real or lucky;")
    yield "it is good when the planted effect pays for its trades on later years. Each fits the same signals as above."
    yield "Columns: 3 settings; up to 96; half or a quarter of them sharing the effect, and related funds having as much of it;"
    yield "half of the effect left after the finder's years."
    yield from _table(["check", *(c for c, _ in columns), "bar", "lucky", "good"],
                      [[n, *(_cell(*split[c], n) for c, _ in columns), f"{CHECKS[n].bar:g}", _passed(split["wide"][1], n),
                        _passed(split["wide"][0], n)] for n in names])
    # each lucky signal once, its sweep's kind in turn, since a developer cannot tell how many settings share the effect
    once = [r for r in rows if r["sweep"] == WIDE and (r["world"] != LUCKY or r["share"] == SHARES[r["signal"][-1] % len(SHARES)])]
    yield from _verdicts(once, names, "wide sweeps of every kind, good strategies against lucky ones")
    yield "  good and lucky strategies in each column: " + "; ".join(f"{c} {len(good)} and {len(bad)}" for c, (good, bad) in split.items())
    yield ""
    yield "What it earned a year beyond its own average holding, after costs: before, and on the later years"
    lines = []
    for c, found in columns:
        for label, chosen in (("lucky signal", lambda r: r["world"] == LUCKY), ("real signal", lambda r: r["world"] != LUCKY)):
            later = [r["later"] for r in found if chosen(r)]
            if len(later) > 1:
                lines.append([f"{c}, {label}", f"{np.mean([x['best_before'] for x in later]):.1%}",
                              *(f"{np.mean([x[k] for x in later]):.1%} ±{1.645 * np.std([x[k] for x in later]) / math.sqrt(len(later)):.1%}"
                                for k in ("best", "average")),
                              *(f"{np.mean([x[k] for x in later]):.2f}" for k in ("best_t", "average_t"))])
    yield from _table(["", "best setting before", "best setting later", "average of settings later", "t of best", "t of average"], lines)


def report(rows: list[dict], bars: Bars) -> Iterator[str]:
    asked = {name for r in rows for name in r["checks"]}
    passed = f"t of at least {bars.finder_t:g} on the finder's {FINDER / YEAR:.1f} years"
    if bars.unseen:
        passed += f", then confirmed on the {UNSEEN / YEAR:.1f} it never saw"
    yield f"Every signal here passed: {passed}. The later years are {LATER / YEAR:.1f} more."
    yield "Ranges are 90%."
    for kind, table in ((SIGNAL, _signals), (STRATEGY, _strategies)):
        names = [c.name for c in CHECKS.values() if c.name in asked and kind in c.judges]
        if names:
            yield ""
            yield from table([r for r in rows if r["judged"] == kind], names)
