"""Does the time shift of a strategy (engine/tools/time_shift.py) say anything that the ranking does not count already?

    uv run python -m tests.study_time_shift make OUT [--parts N] [--seed S] [--workers N] [--minutes M]
    uv run python -m tests.study_time_shift read OUT
    uv run python -m tests.study_time_shift engine OUT [--markets N] [--sessions N] [--seed S] [--workers N] [--minutes M]
    uv run python -m tests.study_time_shift read-engine OUT

No model is called and no instance is read. `make` and `engine` go on where an earlier call for the same folder stopped.

THE PLAN, written before the first run (30 December 2026).

Strategies.  One for each made-up signal of `research luck-trial` (engine/luck/markets.py), so each has passed the finder's bar and
the unseen years. A simulated developer tries 3 to 60 settings of a rule at random and hands in the one with the best t on the
development days, if that is above 1. Four kinds, the same number of each:

    real       the signal is real (0.3, 0.5 or 0.8 a year, in half of the cases with half of the effect left later) and the rule goes
               in and out by it
    lucky      the signal is lucky and the rule is the same
    pattern    the signal is real, but the rule reads a version of it that says nothing (`Case.other`), and half to nine tenths of its
               money goes in and out by the last days' prices: what it earns comes from its holding pattern alone. In `pattern, there`
               the market has such an effect (0.3, 0.5 or 0.8 a year, half of it left later in half of the cases). In
               `pattern, luck` it has none, and the best of the tries looked good by luck

The truth.  What the handed-in rule earns a year over its own average holding on the 1,750 days after development, from what was
planted alone, after costs: no luck of those days is in it. A strategy is worthless where that is 0 or less.

Without the shift.  All that the ranking counts: its own figure (engine/ranking/strategy_model.py, with the weakest of as built, dearer
costs, a day late and nearby settings; the tries; the signal's expected strength, in which the signal's own shuffle counts), and
beside it the development edge, its t, the tries and that strength one by one. They are combined as well as they can be: a
linear forecast of the truth's place from their places, squares and the product of t and strength, fitted on nine tenths of the
strategies and used on the last tenth, in turn. With the shift: the same and the shift's strength and its square. Both are also given
beside the plain order of the ranking's figure.

Compared.  The rank correlation with the truth, with the shift less without it, on two mixes: (1) real and lucky; (2) all four kinds.
90% ranges from drawing the strategies again. Then the same forecasts inside each kind.

How it will be read, by the rule of the luck trial. The shift ADDS SOMETHING if the whole range of the difference lies above 0, and TOO LITTLE
TO BE OF USE if it also ends below 0.03. It ADDS NOTHING MEASURABLE if the range holds 0 and ends below 0.03. Otherwise there are
TOO FEW cases to say. Mix (1) answers whether it tells real from lucky. A gain in mix (2) alone would only say that it recognises
rules that live by prices, and what that is worth hangs on how many of those are real: so mix (2) is also read with only
`pattern, there` and with only `pattern, luck`. If the sign differs between the two, the shift must not move a place in the list by itself.

What I expect: nothing in (1), since a lucky signal's best fit beats its moved versions too; a gain with `pattern, luck` alone; harm or
nothing with `pattern, there` alone.

Second, whatever the first says:
  - does it say what it is made for: how often a strategy of `real` has a higher strength than one of `pattern`, and what share of their
    own result the moved versions keep;
  - how closely it goes with the development t and with the shuffle of the signal by itself (rank correlations);
  - how precise 40 moves are: against the strength from every move there is, and from another 40.

`engine` is a check of the same on the real simulator, with the strength from the engine's own function and the ranking's own figure from an evaluation
by gates 1 to 5: the simulated developers of tests/study_rank_strategies.py on its markets, for the claim `return`. What came later is
measured there, luck included, so ranges are wide. It is read by the same rule, with the ranking's figure and its t without the shift, and no kind
is told apart. It can contradict the first part, and is too small to confirm it.

ADDED AFTER THE FIRST READING, and so no part of the plan: `looked_at_later`, which `read` prints last under its own heading. The kinds turned
out to differ much in t, so `real` and `pattern` are compared again at the same t; and which way the shift points inside each kind once t is known.

CORRECTED AFTER THE FIRST READING: the forecasts took the truth's places among all strategies, those they were tried on included, and now among those they are
fitted on. No difference moved by more than 0.001, and one inside `pattern, luck` went from "adds something" to "too few cases to say".
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from engine.luck.markets import DAILY_MOVE, FINDER, SEEN, UNSEEN, YEAR, Bars, Case, World, draw, finder_t, judged, later_returns, size_of
from engine.luck.sweeps import COST, holdings, profits, t_of
from engine.luck.trial import _even, above, verdict
from engine.measure import spearman
from engine.agents.developer_market import market_plan
from engine.gates import RETURN
from engine.ranking import shuffle
from engine.ranking.strategies import add_support, expect
from engine.ranking.strategy_check import signal_strengths
from engine.ranking.strategy_evidence import development_findings, development_side
from engine.ranking.strategy_evidence import read as read_strategy
from engine.ranking.strategy_model import Settings, expected
from engine.tools import time_shift as measure
from engine.tools.time_shift import LEAST_MOVE, SEED, Late, NotMeasured, beside, time_shift
from tests import study_rank_strategies as developers
from tests.study_developer_bench import build_env

KINDS = ("real", "lucky", "pattern, there", "pattern, luck")
SIZES, LEFT = (0.3, 0.5, 0.8), (1.0, 0.5)
SMOOTHINGS, LEVELS, GAPS = (1, 3, 5, 10), (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0), (0.0, 0.5, 1.0)
LOOKS = (2, 3, 5, 10)                            # days of prices that a rule looks back on
EFFECT_LOOK = 5                                  # and those that a market's own effect goes by: a fall is followed by a rise
A_PART = 10                                      # strategies of each kind in one file
EVERY_MOVE = 2                                   # of them, how many are also run with every move there is
FOLDS, DRAWS = 10, 2000
MOVES = 40                                       # as the measure had when this was run; it has fewer in each of its views now


def moves(measured: int, seed: int = SEED) -> tuple[int, list[int]]:
    return measure.moves(measured, 0, MOVES, seed)


def strength(own: float, moved: np.ndarray) -> tuple[float, float, float, float]:
    found = beside(own, None, moved)
    if found["strength"] is None:
        raise NotMeasured("the moved versions all came out the same")
    return found["strength"], found["result"], found["spread"], found["share_better"]


# ---------- made-up strategies ----------

def with_price_effect(case: Case, size: float, left: float) -> tuple[np.ndarray, np.ndarray]:
    """(returns, what is planted in them) of the same market with a fall over the last days followed by a rise."""
    returns, planted = case.returns.copy(), case.planted.copy()
    size, scale = size_of(size), DAILY_MOVE * math.sqrt(EFFECT_LOOK)
    for day in range(EFFECT_LOOK, len(returns)):
        push = -size * (left if day > FINDER else 1.0) * np.clip(returns[day - EFFECT_LOOK:day].sum() / scale, -2, 2)
        returns[day] += push
        planted[day] += push
    return returns, planted


def fallen(returns: np.ndarray, days: int) -> np.ndarray:
    """How far the price fell over the last days, in usual moves; known at each close."""
    total = np.concatenate([np.zeros(days), np.cumsum(returns)])
    return -(total[days:] - total[:-days]) / (DAILY_MOVE * math.sqrt(days))


def smoothed(signal: np.ndarray, days: int) -> np.ndarray:
    return pd.Series(signal).ewm(span=days).mean().to_numpy()


def held(p: dict, signal: np.ndarray, returns: np.ndarray, scale: float, first: int = 0) -> np.ndarray:
    """What the rule holds at each close from day `first` on, where it begins. `scale`: the spread of the smoothed signal on development."""
    out = holdings(smoothed(signal[first:], p["smooth"]) / scale, (p["level"],), (p["gap"],))[0]
    if p["by_price"]:
        prices = holdings(p["side"] * fallen(returns, p["look"])[first:], (p["price_level"],), (p["price_gap"],))[0]
        out = p["by_price"] * prices + (1 - p["by_price"]) * out
    return out


def setting(rng, by_price: float) -> dict:
    p = {"smooth": int(rng.choice(SMOOTHINGS)), "level": float(rng.choice(LEVELS)), "gap": float(rng.choice(GAPS)), "by_price": by_price}
    if by_price:
        p |= {"look": int(rng.choice(LOOKS)), "side": float(rng.choice((1.0, -1.0))), "price_level": float(rng.choice(LEVELS)),
              "price_gap": float(rng.choice(GAPS))}
    return p


def near(p: dict) -> list[dict]:
    names = ("price_level", "price_gap") if p["by_price"] else ("level", "gap")
    return [{**p, name: p[name] + step} for name in names for step in (-0.2, -0.1, 0.1, 0.2) if name in ("level", "price_level") or p[name] + step >= 0]


def yearly(hold: np.ndarray, returns: np.ndarray, **how) -> float:
    return float(profits(hold, returns, **how).mean() * YEAR)


def shifted(p: dict, signal: np.ndarray, returns: np.ndarray, scale: float, days: list[int], first: int) -> tuple[float, np.ndarray]:
    """(the rule's own yearly result from day `first` on, that of each moved version), with the engine's own moved signals."""
    def one(late: int) -> float:
        return yearly(held(p, Late(first, late)({"x": signal})["x"], returns, scale, first), returns[first:])

    return one(0), np.array([one(k) for k in days])


def signal_strength(case: Case, returns: np.ndarray) -> dict:
    """The signal by itself as the ranked list of signals counts it (engine/ranking/strength.py, at its starting beliefs)."""
    t = float(finder_t(case.signal[:FINDER], returns[:FINDER], case.horizon))
    unseen, _ = judged(case.signal, returns, case.horizon)
    after = later_returns(returns[:FINDER], case.horizon)
    found = shuffle.strength(case.signal[:len(after)], after, None, case.horizon, False)
    moved = t if found is None else found[1]
    seen, held_back = FINDER / YEAR, UNSEEN / YEAR
    return {"finder_t": t, "unseen_t": unseen, "signal_shuffle": moved,
            "signal_strength": (0.7 * (0.5 * t + 0.5 * moved) * math.sqrt(seen) - 1 + unseen * math.sqrt(held_back)) / (0.7 * seen + held_back + 12)}


def strategy(rng, kind: str, case: Case, every_move: bool) -> dict | None:
    """The best of a developer's tries on one made-up signal, with what the ranking counts, the shift and the truth."""
    pattern = kind.startswith("pattern")
    effect = float(rng.choice(SIZES)) if kind == "pattern, there" else 0.0
    returns, planted = with_price_effect(case, effect, float(rng.choice(LEFT))) if effect else (case.returns, case.planted)
    signal = case.other if pattern else case.signal
    scales = {s: float(smoothed(signal, s)[:SEEN].std()) for s in SMOOTHINGS}
    share = float(rng.uniform(0.5, 0.9)) if pattern else 0.0
    tries, best = int(np.exp(rng.uniform(math.log(3), math.log(60)))), None
    for _ in range(tries):
        p = setting(rng, share)
        hold = held(p, signal, returns, scales[p["smooth"]])
        if hold[:SEEN].std() < 0.05:                             # nearly always in, or out: no strategy
            continue
        t = float(t_of(profits(hold[:SEEN], returns[:SEEN])))
        if best is None or t > best[0]:
            best = t, p, hold
    if best is None or best[0] <= 1:
        return None
    t, p, hold = best
    seen, dev, scale = hold[:SEEN], returns[:SEEN], scales[p["smooth"]]
    daily, years = profits(seen, dev), SEEN / YEAR
    built = float(daily.mean() * YEAR)
    beside = [yearly(held(q, signal, returns, scale)[:SEEN], dev) for q in near(p)]
    weakest = min(built, yearly(seen, dev, cost=2 * COST), yearly(seen, dev, late=1), float(np.median(beside)))
    noise, by_itself, all_tries = float(daily.std() * math.sqrt(YEAR)), signal_strength(case, returns), tries + int(rng.integers(5, 61))
    s = Settings()
    figure = expected((years, weakest), (0.0, 0.0), (0.0, 0.0), noise, all_tries, max(by_itself["signal_strength"], 0.0), s, s.caution).expected
    first, days = moves(SEEN)
    own, moved = shifted(p, signal[:SEEN], dev, scale, days, first)
    value, mean, spread, better = strength(own, moved)
    out = {"kind": kind, "size": case.world.strength, "effect": effect, "left": case.world.left, "tries": all_tries, "t": t, "edge": built, "weakest": weakest,
           "noise": noise, "list": figure, **by_itself, "shift": value, "own": own, "moved_mean": mean, "spread": spread, "better": better,
           "true": yearly(hold[SEEN:], planted[SEEN:]), "later": yearly(hold[SEEN:], returns[SEEN:])}
    if every_move:
        _, whole = shifted(p, signal[:SEEN], dev, scale, list(range(LEAST_MOVE, first + 1)), first)
        out |= {"shift_every_move": strength(own, whole)[0],
                "shift_other_seed": strength(own, shifted(p, signal[:SEEN], dev, scale, moves(SEEN, seed=SEED + 1)[1], first)[1])[0]}
    return out


def part(job: tuple[Path, int, int]) -> str:
    """One file: the same number of strategies of each kind."""
    out, seed, number = job
    file = out / f"part-{seed}-{number:04d}.json"
    if file.exists():
        return file.name
    rows = []
    for place, kind in enumerate(KINDS):
        rng, mine = np.random.default_rng([seed, number, place]), []
        while len(mine) < A_PART:
            world = World(0.0) if kind == "lucky" else World(float(rng.choice(SIZES)), left=float(rng.choice(LEFT)))
            for case in draw(rng, world, Bars())[:2]:            # few of each draw, so that sizes and years mix
                if len(mine) < A_PART and (found := strategy(rng, kind, case, len(mine) < EVERY_MOVE)) is not None:
                    mine.append(found)
        rows += mine
    file.with_suffix(".writing").write_text(json.dumps(rows))
    os.replace(file.with_suffix(".writing"), file)
    return file.name


def in_parts(task: Callable, jobs: list[tuple], done: Callable[[tuple], bool], workers: int, minutes: float) -> None:
    """No job is begun after `minutes`; what is under way is finished. The next call does the rest."""
    todo, clock = [j for j in jobs if not done(j)], time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        waiting = {pool.submit(task, j) for j in todo[:workers]}
        rest = iter(todo[workers:])
        while waiting:
            ended = next(as_completed(waiting))
            waiting.remove(ended)
            ended.result()
            if time.monotonic() - clock < 60 * minutes and (job := next(rest, None)) is not None:
                waiting.add(pool.submit(task, job))
    print(f"{sum(map(done, jobs))} of {len(jobs)} parts, {time.monotonic() - clock:.0f} s")


# ---------- with and without the shift ----------

def forecast(rows: list[dict], *names: str) -> np.ndarray:
    """The place of the truth as the best mix of the named figures tells it, each strategy by a mix fitted without it."""
    truth = np.array([r["true"] for r in rows])
    x = [_even(np.array([r[name] for r in rows], dtype=float)) for name in names]
    x = np.column_stack([np.ones(len(rows)), *x, *(v ** 2 for v in x),
                         *([x[names.index("t")] * x[names.index("signal_strength")]] if "signal_strength" in names else [])])
    fold, out = np.random.default_rng(0).permutation(len(rows)) % FOLDS, np.empty(len(rows))
    for k in range(FOLDS):
        use = fold != k
        weights = np.linalg.solve(x[use].T @ x[use] + 0.1 * np.eye(x.shape[1]), x[use].T @ _even(truth[use]))      # places among those it is fitted on
        out[~use] = x[~use] @ weights
    return out


COUNTED = ("list", "edge", "t", "tries", "signal_strength")


def order(score: np.ndarray, truth: np.ndarray) -> float:
    return spearman(score, truth) if np.ptp(score) and np.ptp(truth) else math.nan


def orders(rows: list[dict], scores: dict[str, np.ndarray], pairs: list[tuple[str, str]], truth: str = "true") -> dict[str, tuple[float, float, float]]:
    """{name: (rank correlation with the truth, the ends of its 90% range)}, and the same of the difference for each pair. The ranges
    come from drawing the strategies again, or whole markets where the rows name one, since those of a market share its luck."""
    true, rng = np.array([r[truth] for r in rows]), np.random.default_rng(1)
    of = np.unique([r.get("market", i) for i, r in enumerate(rows)], return_inverse=True)[1]
    members = [np.flatnonzero(of == m) for m in range(of.max() + 1)]

    def once(some) -> dict[str, float]:
        found = {name: order(score[some], true[some]) for name, score in scores.items()}
        return found | {f"{a} less {b}": found[a] - found[b] for a, b in pairs}

    drawn = [once(np.concatenate([members[m] for m in rng.integers(len(members), size=len(members))])) for _ in range(DRAWS)]
    return {name: (value, *np.nanquantile([d[name] for d in drawn], (0.05, 0.95))) for name, value in once(np.arange(len(rows))).items()}


def said(low: float, high: float) -> str:
    """The rule of the plan, which is that of the luck trial (engine/luck/trial.py, `verdict`)."""
    return verdict((low + high) / 2, (high - low) / 2 / 1.645).split(" (")[0]


def shown(found: dict[str, tuple[float, float, float]]) -> Iterator[str]:
    for name, (value, low, high) in found.items():
        yield f"    {name:32s} {value:+.3f} ({low:+.3f} to {high:+.3f})" + (f"  {said(low, high)}" if " less " in name else "")


def compared(rows: list[dict], inside: bool = False) -> Iterator[str]:
    scores = {"the ranking's figure": np.array([r["list"] for r in rows]), "without": forecast(rows, *COUNTED), "with": forecast(rows, *COUNTED, "shift"),
              "with, and the moved mean": forecast(rows, *COUNTED, "shift", "moved_mean"), "the shift alone": np.array([r["shift"] for r in rows])}
    pairs = [("with", "without"), ("with, and the moved mean", "without")]
    yield from shown(orders(rows, scores, pairs))
    if inside:
        for kind in dict.fromkeys(r["kind"] for r in rows):
            here = np.array([r["kind"] == kind for r in rows])
            yield f"  inside `{kind}`:"
            yield from shown(orders([r for r in rows if r["kind"] == kind], {k: v[here] for k, v in scores.items()}, pairs[:1]))


def read(out: Path) -> Iterator[str]:
    rows = [r for f in sorted(out.glob("part-*.json")) for r in json.loads(f.read_text())]
    by = {k: [r for r in rows if r["kind"] == k] for k in KINDS}

    def some(name: str, *kinds: str) -> np.ndarray:
        return np.array([r[name] for k in kinds or KINDS for r in by[k] if name in r], dtype=float)

    yield "Rank correlation with the truth, 90% ranges in brackets."
    for title, kinds in (("(1) real and lucky", KINDS[:2]), ("(2) all four kinds", KINDS), ("(2) with only `pattern, there`", KINDS[:3]),
                         ("(2) with only `pattern, luck`", (*KINDS[:2], KINDS[3]))):
        mixed = [r for k in kinds for r in by[k]]
        yield f"{title}: {len(mixed)} strategies, {sum(r['true'] <= 0 for r in mixed)} worthless"
        yield from compared(mixed, inside=kinds in (KINDS[:2], KINDS))
    yield "Each kind: strategies, worthless, and the averages of t, the shift's strength, own result, moved mean, truth (points a year)"
    for k in KINDS:
        yield (f"  {k:15s} {len(by[k]):5d} {np.mean(some('true', k) <= 0):5.0%}  t {some('t', k).mean():.2f}  shift {some('shift', k).mean():+.2f} "
               f"(middle half {np.quantile(some('shift', k), 0.25):+.2f} to {np.quantile(some('shift', k), 0.75):+.2f})  own {100 * some('own', k).mean():+.2f}  "
               f"moved {100 * some('moved_mean', k).mean():+.2f}  true {100 * some('true', k).mean():+.2f}")
    yield "How often one scores above the other (0.5 is a coin toss), with ranges of 90%:"
    for a, b in (("real", "lucky"), ("real", "pattern, there"), ("real", "pattern, luck"), ("pattern, there", "pattern, luck")):
        yield f"  {a} above {b}: " + ", ".join(f"{name} {v:.2f} ±{1.645 * e:.2f}" for name in ("shift", "t", "list", "signal_shuffle")
                                               for v, e in [above(some(name, a), some(name, b))])
    yield "How closely the shift goes with what is known (rank correlation):"
    for title, kinds in (("real and lucky", KINDS[:2]), *((k, (k,)) for k in KINDS), ("all", KINDS)):
        yield f"  {title:15s} " + ", ".join(f"{name} {spearman(some('shift', *kinds), some(name, *kinds)):+.2f}" for name in ("t", "signal_shuffle", "signal_strength", "list"))
    whole = [r for r in rows if "shift_every_move" in r]
    if whole:
        a, b, c = (np.array([r[k] for r in whole]) for k in ("shift", "shift_every_move", "shift_other_seed"))
        yield (f"40 moves on {len(whole)} strategies: off from every move by {(a - b).std():.2f} (typical size), lean {np.mean(a - b):+.2f}, rank correlation "
               f"{spearman(a, b):.3f}; from another 40 by {(a - c).std():.2f}")
    yield from looked_at_later(by)


def looked_at_later(by: dict[str, list[dict]]) -> Iterator[str]:
    yield "NOT IN THE PLAN, looked at after the first reading:"
    yield "  How often `real` has the higher shift, among pairs whose t differ by less than 0.1 (0.5 is a coin toss):"
    rng = np.random.default_rng(2)
    for other in KINDS[1:]:
        (t, shift), (t_other, shift_other) = (np.array([[r["t"] for r in rows], [r["shift"] for r in rows]]) for rows in (by["real"], by[other]))
        near_t, higher = np.abs(t[:, None] - t_other) < 0.1, shift[:, None] > shift_other
        drawn = []
        for _ in range(500):
            i, j = (rng.integers(n, size=n) for n in near_t.shape)
            drawn.append(higher[np.ix_(i, j)][near_t[np.ix_(i, j)]].mean())
        yield (f"    than {other:15s} {higher[near_t].mean():.2f} ({np.quantile(drawn, 0.05):.2f} to {np.quantile(drawn, 0.95):.2f}), {near_t.sum()} pairs of "
               f"{near_t.any(axis=1).sum()} and {near_t.any(axis=0).sum()} strategies")
    yield "  Strategies with a strength of 2 or more: " + ", ".join(f"{k} {np.mean([r['shift'] >= 2 for r in rows]):.0%}" for k, rows in by.items())
    yield "  Rank correlation of the shift with the truth inside a kind, what goes with t taken out of both:"
    for kind, rows in by.items():
        places = np.column_stack([_even(np.array([r[k] for r in rows], dtype=float)) for k in ("shift", "true", "t")])

        def left(x) -> float:
            a, b, c = np.corrcoef(x, rowvar=False)[[0, 0, 1], [1, 2, 2]]
            return (a - b * c) / math.sqrt((1 - b * b) * (1 - c * c))

        drawn = [left(places[rng.integers(len(places), size=len(places))]) for _ in range(DRAWS)]
        yield f"    {kind:15s} {left(places):+.3f} ({np.quantile(drawn, 0.05):+.3f} to {np.quantile(drawn, 0.95):+.3f})"


# ---------- on the real simulator ----------

def _engine_file(job: tuple[Path, str, str, int, int]) -> Path:
    """Named by all that decides what is in it, so that a call with other settings does not take it for its own."""
    out, name, situation, seed, sessions = job
    return out / f"{name}-{situation}-{seed}-{sessions}.json"


def _engine_market(job: tuple[Path, str, str, int, int]) -> str:
    """The return strategies of one market of the developer benchmark, each with its evaluation and its time shift."""
    out, name, situation, seed, sessions = job
    file = _engine_file(job)
    if file.exists():
        return name
    env, rows = build_env(seed, situation), []
    cards = [{**developers._card(n, spec, env, f"finder-{n}"), "signal_id": f"sig-{n:04d}"} for n, spec in enumerate(env.signal_map.values(), 1)]
    strengths = signal_strengths(cards)
    for i in range(1, sessions + 1):
        found = developers._developer(env, np.random.default_rng([seed, i, len(situation), 11]), RETURN, gates=True)
        if found is None:
            continue
        make = developers.rule_of(env, RETURN, found["signals"])
        clock = time.monotonic()
        try:
            shift = time_shift(env.dev_inputs, lambda p, change, make=make: make((p["a"], p["b"]), change)(), dict(zip("ab", found["p"])), claim=RETURN, start=0,
                               horizon=max(env.signal_map[k].horizon for k in found["signals"]), settings=env.settings,
                               options={"starting_cash": developers.STARTING_CASH, "max_orders_per_week": developers.MAX_ORDERS_PER_WEEK},
                               signals=found["signals"][:1], count=MOVES)["views"][0]       # all of them together
            if shift.get("strength") is None:
                shift = {"not_measured": shift.get("unavailable", "its signals do not change what it earns")}
        except NotMeasured as e:
            shift = {"not_measured": str(e)}
        rows.append({**found, "strengths": strengths, "shift": shift, "seconds": time.monotonic() - clock})
    file.with_suffix(".writing").write_text(json.dumps(rows, default=float))
    os.replace(file.with_suffix(".writing"), file)
    return name


def read_engine(out: Path) -> Iterator[str]:
    rows, left_out, s = [], 0, Settings()
    for file in sorted(out.glob("*.json")):
        for row in json.loads(file.read_text()):
            side = development_side(row["evaluation"])
            if development_findings(row["evaluation"]).faults or "not_measured" in row["shift"]:
                left_out += 1
                continue
            spec = {"strategy_id": "", "claim": row["claim"], "signals": row["signals"], "development": row["development"]}
            found = read_strategy(spec, side, s.return_weight)
            add_support(found, {k: tuple(v) for k, v in row["strengths"].items()})
            rows.append({"market": file.stem, "true": row["later"], "list": expect(found, s).expected, "shift": row["shift"]["strength"],
                         "t": row["development"]["outlook"]["figures"]["difference"]["edge_t"], "seconds": row["seconds"]})
    if len(rows) < 2 * FOLDS:
        yield f"{len(rows)} strategies: too few."
        return
    yield (f"On the real simulator: {len(rows)} return strategies on {len({r['market'] for r in rows})} markets, {sum(r['true'] <= 0 for r in rows)} worthless "
           f"in 5,000 later days; {left_out} left out for a fault or without a strength. {np.mean([r['seconds'] for r in rows]):.0f} s a strategy for its 41 runs.")
    known = ("list", "t")
    yield from shown(orders(rows, {"the ranking's figure": np.array([r["list"] for r in rows]), "without": forecast(rows, *known), "with": forecast(rows, *known, "shift"),
                                   "the shift alone": np.array([r["shift"] for r in rows])}, [("with", "without")]))
    shift = np.array([r["shift"] for r in rows])
    yield f"  the shift goes with t {spearman(shift, np.array([r['t'] for r in rows])):+.2f}, with the ranking's figure {spearman(shift, np.array([r['list'] for r in rows])):+.2f}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    m = sub.add_parser("make")
    m.add_argument("out", type=Path)
    m.add_argument("--parts", type=int, default=50)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--workers", type=int, default=2)
    m.add_argument("--minutes", type=float, default=1.0)
    e = sub.add_parser("engine")
    e.add_argument("out", type=Path)
    e.add_argument("--markets", type=int, default=8, help="for each of the five situations")
    e.add_argument("--sessions", type=int, default=3, help="for each market")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--workers", type=int, default=2)
    e.add_argument("--minutes", type=float, default=1.0)
    for name in ("read", "read-engine"):
        sub.add_parser(name).add_argument("out", type=Path)
    args = p.parse_args()
    if args.what in ("make", "engine"):
        args.out.mkdir(parents=True, exist_ok=True)
    if args.what == "engine":
        in_parts(_engine_market, [(args.out, name, situation, key, args.sessions) for name, situation, key in market_plan(args.seed, args.markets)],
                 lambda j: _engine_file(j).exists(), args.workers, args.minutes)
    elif args.what == "read-engine":
        print("\n".join(read_engine(args.out)))
    elif args.what == "make":
        in_parts(part, [(args.out, args.seed, n) for n in range(args.parts)], lambda j: (j[0] / f"part-{j[1]}-{j[2]:04d}.json").exists(),
                 args.workers, args.minutes)
    else:
        print("\n".join(read(args.out)))


if __name__ == "__main__":
    main()
