"""Where the defaults of `research strategies rank` come from, and whether its order beats two simple ones.

    uv run python -m tests.study_rank_strategies defaults [--records N] [--seed S]
    uv run python -m tests.study_rank_strategies bench OUT [--markets N] [--sessions N] [--seed S]

`defaults` makes records of strategies whose truth is known and tries each setting on them. The records differ in how
many signals are real, how strong they are and how much is left of an effect after development, and no setting is fitted to
one of them. `bench` makes a small finished developer benchmark from simulated developers, for `rank --check OUT`.
No model is called and no instance is read.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from engine.agents.developer_market import (DEV_BARS, FINDER_BARS, HOLDOUT_BARS, MAX_ORDERS_PER_WEEK, STARTING_CASH, market_plan)
from engine.gates import FALLING, LOWER_RISK, NOT_RELEASED, RETURN, STEADY
from engine.gates.claims import compare
from engine.gates.jobs import Judge
from engine.gates.outlook import development_edge, evidence, holdout_bar
from engine.ledger import Ledger
from engine.measure import measure_signal
from engine.outcomes import OutcomeSpec, baseline_values, outcome_values
from engine.ranking.strategy_check import order_agrees
from engine.ranking.strategy_model import RANGE, Settings, lucky_best
from engine.sim.accounting import RuleBreach, simulate
from engine.sim.stats import stats
from tests.study_developer_bench import _BandSource, _eval_source_unseen, _norm_dev, _SmoothRiskSource, build_env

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


def order_of(score: np.ndarray, truth: np.ndarray) -> float:
    """Rank correlation with the truth, equal truths sharing one rank. Where all came out the same there is no order to
    find: not a number, and left out of the averages."""
    return order_agrees(score, truth) if np.ptp(truth) else np.nan


def judged(records: list[dict], s: Settings) -> dict[str, float]:
    order, off, lean, inside = [], [], [], []
    for r in records:
        e, half = forecast(r, s)
        order.append(order_of(e, r["true"]))
        off.append(((e - r["true"]) ** 2).mean())
        lean.append((e - r["true"]).mean())
        inside.append((np.abs(e - r["true"]) <= RANGE * half).mean())
    return {"order": np.nanmean(order), "error": np.sqrt(np.mean(off)), "too_high": np.mean(lean), "in_range": np.mean(inside)}


def defaults(count: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    records = {w: [r for r in (record(rng, *w) for _ in range(count)) if len(r["true"]) >= 15] for w in WORLDS}
    everything = [r for some in records.values() for r in some]
    print(f"{len(everything)} records of up to 40 strategies, in {len(WORLDS)} kinds of world; the true result averages "
          f"{np.mean([r['true'].mean() for r in everything]):.2f} of a year's noise, development said {np.mean([r['result'].mean() for r in everything]):.2f}. "
          f"In {sum(not np.ptp(r['true']) for r in everything)} of them all came out the same: they have no order, and count for the sizes only")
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
        print(f"  {name:24s} order {np.nanmean([order_of(r[key], r['true']) for r in everything]):+.3f}")
    print("The defaults in each kind of world (share real, yearly t of a real signal, left after development):")
    for w, some in records.items():
        if some:
            line(f"{w[0]:.0%} {w[1]} {w[2]:.0%}", base, some)


# ---------- a small finished benchmark ----------

def _card(number: int, spec, env, run: str) -> dict:
    """A signal's card with the two results a ranking reads, measured as the engine measures them."""
    outcome = OutcomeSpec(spec.kind, spec.symbol, spec.horizon)
    dev = env.dev_inputs.market
    x, y, base = env.sig_arrays[f"sig-{number:04d}"][:DEV_BARS], outcome_values(dev, outcome), baseline_values(dev, outcome)

    def measured(days):
        return measure_signal(x[days], y[days], base[days], dev.labels()[days], False, spec.horizon)

    last = FINDER_BARS - spec.horizon - 1                        # an outcome of the finder's days ends inside them
    return {"title": f"signal {number}", "store": "disguised", "seen_through": FINDER_BARS, "run": run,
            "outcome": {"kind": spec.kind, "symbol": spec.symbol, "horizon": spec.horizon},
            "measurements": measured(slice(0, last)), "unseen": {"last_day": DEV_BARS, "measurements": measured(slice(FINDER_BARS, DEV_BARS))}}


def _backtest(env, make, claim: str, shows: bool = False) -> dict | None:
    """What a developer's backtest keeps of one version: its figures and, if asked, what the evidence check would say."""
    judge = Judge(claim, env.settings, env.benchmark_fund, STARTING_CASH)
    try:
        run = simulate(env.dev_inputs, make(), starting_cash=STARTING_CASH, max_orders_per_week=MAX_ORDERS_PER_WEEK)
        dev = development_edge(run, env.dev_inputs, starting_cash=STARTING_CASH, settings=env.settings)
        figures = judge.figures(compare(run, dev.mix, dev.block, env.settings), run, dev.mix, env.dev_inputs, dev.block)
        d, share = figures["difference"], None
        t = {RETURN: d["edge_t"], LOWER_RISK: d["downside_t"], FALLING: figures["declines"]["beyond_mix_t"],
             STEADY: min(figures["steady"]["over_mix_t"], figures["steady"]["over_plain_t"])}[claim]
    except (RuleBreach, TypeError, ValueError):
        return None
    if shows and claim == RETURN:
        share = evidence(dev.edge, run, HOLDOUT_BARS, 0, env.settings, quick_search=True)["edge_shows"]["share"]
    elif shows:                                                  # 0.0: no web source stands behind a simulated developer's signals
        share = judge.evidence(judge.measure(run, dev.mix, env.dev_inputs, dev.block), HOLDOUT_BARS, holdout_bar(0, env.settings)[0], 0.0)["share"]
    return None if t is None else {"t": t, "development": {"bars": DEV_BARS, "full_period": stats(run), "outlook": {
        "figures": figures, "evidence": {"share": share}}}}


def _developer(env, rng) -> dict | None:
    """One session: versions of a strategy with settings drawn at random, the one with the best t handed in for its job."""
    returns = [k for k, v in env.signal_map.items() if v.kind == "forward_return"]
    swings = [k for k, v in env.signal_map.items() if v.kind != "forward_return"]
    claim = str(rng.choice([RETURN, LOWER_RISK, STEADY, FALLING], p=[0.45, 0.25, 0.2, 0.1]))
    used = swings[:1] if claim == LOWER_RISK else [str(k) for k in rng.permutation(returns)[:rng.integers(1, len(returns) + 1)]]
    z = sum(np.copysign(1.0, env.signal_map[k].early_corr) * _norm_dev(env.sig_arrays[k]) for k in used)

    def maker(p):
        if claim == LOWER_RISK:
            return lambda: _SmoothRiskSource(z, env.target, 1.0, base=p[1], scale=p[0], band=0.18)
        return lambda: _BandSource(z, env.target, 1.0, enter=p[0], exit_=-p[0], weight=p[1])

    best, tries = None, int(rng.integers(2, 9))
    for _ in range(tries):
        p = (rng.uniform(0.3, 0.7), rng.uniform(0.5, 0.75)) if claim == LOWER_RISK else (rng.uniform(0.05, 0.8), rng.uniform(0.5, 0.95))
        found = _backtest(env, maker(p), claim)
        if found is not None and found["t"] > 1 and (best is None or found["t"] > best["t"]):
            best = {**found, "p": p}
    if best is None:
        return None
    best.update(_backtest(env, maker(best["p"]), claim, shows=True))
    best["development"]["nearby_parameters"] = [
        {"parameter": "ab"[k], "value": q[k], "stats": near["development"]["full_period"]}
        for k in (0, 1) for f in (0.8, 0.9, 1.1, 1.2) if (q := tuple(v * (f if i == k else 1) for i, v in enumerate(best["p"])))[1] <= 0.95
        and (near := _backtest(env, maker(q), claim)) is not None]
    later = _eval_source_unseen(env, maker(best["p"]), claim, run_gates=True)
    return {"claim": claim, "signals": sorted(used), "development": best["development"], "tries": tries, "later": later}


def _made(trial: Path, settings: dict) -> dict | None:
    """The market as an earlier call left it, or None where it did not finish it. One made with other settings is refused."""
    try:
        kept = json.loads((trial / "rows.json").read_text())
    except (OSError, ValueError):
        return None
    if kept.get("settings") != settings:
        raise SystemExit(f"{trial} was made with {kept.get('settings')}, and this call asks for {settings}: take another folder")
    return kept


def _market(job: tuple[Path, str, str, int, int]) -> str:
    out, name, situation, seed, sessions = job
    trial, settings = out / "trials" / "made-up" / name, {"situation": situation, "seed": seed, "sessions": sessions}
    if _made(trial, settings) is not None:
        return name
    shutil.rmtree(trial, ignore_errors=True)
    env, rows = build_env(seed, situation), []
    for i in range(1, sessions + 1):
        run, found = f"run-{name}-{i}", _developer(env, np.random.default_rng([seed, i, len(situation)]))
        folder = trial / "runs" / f"{i:02d}" / "ledger-copy"
        folder.mkdir(parents=True)
        ledger = Ledger(folder)
        for number, spec in enumerate(env.signal_map.values(), 1):
            ledger.write_signal(_card(number, spec, env, f"finder-{number}"), f"def signal(data): return {number}")
        rows.append({"label": f"{i:02d}", "run": run, "instance": "-", "scored": True, "action": "submitted" if found else "declined", "strategies": []})
        if found:
            sid = ledger.write_strategy({
                "status": "submitted", "title": f"{found['claim']} on {', '.join(found['signals'])}", "claim": found["claim"], "store": "disguised",
                "seen_through": DEV_BARS, "signals": found["signals"], "params": {}, "run": run, "checksum": f"{seed:032d}{i:032d}",
                "development": json.loads(json.dumps(found["development"], default=float)),
                "trials": {"run": {"trials": found["tries"]}, "signals": {k: {"trials": 5} for k in found["signals"]}}}, "PARAMS = {}")[0]["strategy_id"]
            rows[-1]["strategies"].append({"strategy_id": sid, "claim": found["claim"], "gates_verdict": found["later"]["gates_verdict"],
                                           "gates_passed": found["later"]["gates_verdict"] == NOT_RELEASED, "unseen_measure": float(found["later"]["measure"])})
        shutil.rmtree(folder / ".git")
    # in place only once it is whole
    (trial / "rows.json.part").write_text(json.dumps({"settings": settings, "runs": rows}))
    os.replace(trial / "rows.json.part", trial / "rows.json")
    return name


def bench(out: Path, markets: int, sessions: int, seed: int, workers: int) -> None:
    """Takes up where an earlier call for the same folder stopped."""
    plan, clock = market_plan(seed, markets), time.monotonic()
    for name, situation, key in plan:                            # before anything is made
        _made(out / "trials" / "made-up" / name, {"situation": situation, "seed": key, "sessions": sessions})
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, name in enumerate(pool.map(_market, [(out, name, sit, key, sessions) for name, sit, key in plan]), 1):
            print(f"{name}: {i} of {len(plan)} markets, {time.monotonic() - clock:.0f} s", flush=True)
    cells = {name: json.loads((out / "trials" / "made-up" / name / "rows.json").read_text()) for name, _, _ in plan}
    (out / "scorecard.json").write_text(json.dumps({"bench": {"suite": "developer", "reserved": False, "finished": "made up"}, "cells": {"made-up": cells}}))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="part", required=True)
    d = sub.add_parser("defaults")
    d.add_argument("--records", type=int, default=60, help="for each kind of world")
    d.add_argument("--seed", type=int, default=0)
    b = sub.add_parser("bench")
    b.add_argument("out", type=Path)
    b.add_argument("--markets", type=int, default=2, help="for each of the five situations")
    b.add_argument("--sessions", type=int, default=2, help="for each market")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    if args.part == "defaults":
        defaults(args.records, args.seed)
    else:
        bench(args.out, args.markets, args.sessions, args.seed, args.workers)


if __name__ == "__main__":
    main()
