"""Where the defaults of `research strategies rank` come from, and whether its order beats two simple ones.

    uv run python -m tests.study_rank_strategies defaults [--records N] [--seed S]
    uv run python -m tests.study_rank_strategies bench OUT [--markets N] [--sessions N] [--seed S]
    uv run python -m tests.study_rank_strategies weakest OUT [--markets N] [--sessions N] [--seed S] [--claim CLAIM]

`defaults` makes records of strategies whose truth is known and tries each setting on them. The records differ in how
many signals are real, how strong they are and how much is left of an effect after development, and no setting is fitted to
one of them. `bench` makes a small finished developer benchmark from simulated developers, for `rank --check OUT`.
`weakest` sends the strategies of simulated developers through gates 1 to 5 and sets two lists against what came later: that of
before 30 December 2026, with the strategies that passed every check by the average of their settings, and today's, with all
that have no fault by the weakest of their development results.
No model is called and no instance is read.
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import os
import shutil
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from engine.agents.developer_market import (DEV_BARS, FINDER_BARS, HOLDOUT_BARS, MAX_ORDERS_PER_WEEK, STARTING_CASH, market_plan)
from engine.gates import CLAIMS, FALLING, LOWER_RISK, NOT_RELEASED, RETURN, STEADY, Subject, evaluate, stopping_at_the_first
from engine.gates.claims import compare
from engine.gates.jobs import Judge
from engine.gates.outlook import development_edge, evidence, holdout_bar
from engine.ledger import Ledger
from engine.measure import measure_signal
from engine.outcomes import OutcomeSpec, baseline_values, outcome_values
from engine.ranking.strategies import add_support, expect
from engine.ranking.strategy_check import order_agrees, signal_strengths
from engine.ranking.strategy_evidence import NONE, RISK_APART, _at_settings, _checks, _risk, development_findings, development_side, read
from engine.ranking.strategy_model import RANGE, Settings, lucky_best, worth
from engine.sim.accounting import RuleBreach, simulate
from engine.sim.stats import stats
from tests.study_developer_bench import CONSTRAINTS, _BandSource, _eval_source_unseen, _norm_dev, _SmoothRiskSource, build_env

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
    near = 0.8 * result[:, None] + 0.2 * near
    average = (result + near.sum(1)) / 7
    weakest = np.minimum(result, np.median(near, axis=1))
    strength = (0.5 * finder * seen - 1 + 3 * held) / (0.5 * finder + 3 + 4)         # as the signals' ranking has it
    unseen = rng.choice([0.0, 0.0, 0.0, 0.5, 4.0], n)
    came = true + rng.normal(size=n) / np.sqrt(np.maximum(unseen, 1e-9))
    use = np.flatnonzero(result * np.sqrt(years) > 2)[:count]
    out = dict(years=years, result=result, average=average, weakest=weakest, tries=tries, strength=strength, unseen=unseen,
               came=np.where(unseen > 0, came, 0.0), true=true)
    return {name: x[use] for name, x in out.items()}


def forecast(r: dict, s: Settings, by: str = "weakest") -> tuple[np.ndarray, np.ndarray]:
    w = s.development_year
    below = w * r["years"] + r["unseen"] + s.caution
    above = (w * r["years"] * r[by] - w * s.picked * BEST(r["tries"]) * np.sqrt(r["years"]) + r["unseen"] * r["came"]
             + s.caution * s.support * np.maximum(r["strength"], 0))
    return above / below, 1 / np.sqrt(below)


def order_of(score: np.ndarray, truth: np.ndarray) -> float:
    """Rank correlation with the truth, equal truths sharing one rank. Where all came out the same there is no order to
    find: not a number, and left out of the averages."""
    return order_agrees(score, truth) if np.ptp(truth) else np.nan


def judged(records: list[dict], s: Settings, by: str = "weakest") -> dict[str, float]:
    order, off, lean, inside = [], [], [], []
    for r in records:
        e, half = forecast(r, s, by)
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
    print("  by the average of the settings, as until 30 December 2026: " + "  ".join(f"{k} {v:+.3f}" for k, v in judged(everything, base, "average").items()))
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


def rule_of(env, claim: str, used: list[str]):
    """maker(setting, change): the rule that reads these signals, with its values changed where asked (engine/tools/time_shift.py)."""
    z = sum(np.copysign(1.0, env.signal_map[k].early_corr) * _norm_dev(env.sig_arrays[k]) for k in used)

    def maker(p, change=None):
        read = change({"z": z})["z"] if change else z
        if claim == LOWER_RISK:
            return lambda: _SmoothRiskSource(read, env.target, 1.0, base=p[1], scale=p[0], band=0.18)
        return lambda: _BandSource(read, env.target, 1.0, enter=p[0], exit_=-p[0], weight=p[1])

    return maker


def _developer(env, rng, claim: str | None = None, gates: bool = False) -> dict | None:
    """One session: versions of a strategy with settings drawn at random, the one with the best t handed in for its job.
    `claim`: the job, drawn at random by default. `gates`: with an evaluation of gates 1 to 5 that varies its settings."""
    returns = [k for k, v in env.signal_map.items() if v.kind == "forward_return"]
    swings = [k for k, v in env.signal_map.items() if v.kind != "forward_return"]
    drawn = str(rng.choice([RETURN, LOWER_RISK, STEADY, FALLING], p=[0.45, 0.25, 0.2, 0.1]))
    claim = claim or drawn
    used = swings[:1] if claim == LOWER_RISK else [str(k) for k in rng.permutation(returns)[:rng.integers(1, len(returns) + 1)]]
    maker = rule_of(env, claim, used)
    best, tries = None, int(rng.integers(2, 9))
    for _ in range(tries):
        p = (rng.uniform(0.3, 0.7), rng.uniform(0.5, 0.75)) if claim == LOWER_RISK else (rng.uniform(0.05, 0.8), rng.uniform(0.5, 0.95))
        found = _backtest(env, maker(p), claim)
        if found is not None and found["t"] > 1 and (best is None or found["t"] > best["t"]):
            best = {**found, "p": p}
    if best is None:
        return None
    if gates:
        return {"claim": claim, "signals": sorted(used), "p": best["p"], "tries": tries, "development": best["development"], "evaluation": _evaluation(
            env, claim, maker, best["p"], tries), "later": float(_eval_source_unseen(env, maker(best["p"]), claim)["measure"])}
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
            later = found["later"]
            rows[-1]["strategies"].append({"strategy_id": sid, "claim": found["claim"], "gates_verdict": later["gates_verdict"],
                                           "gates_passed": later["gates_verdict"] == NOT_RELEASED, "gates_faults": later["gates_faults"],
                                           "unseen_measure": float(later["measure"])})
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


# ---------- the list by the weakest result, against the list as it was ----------

def _evaluation(env, claim: str, maker, p: tuple[float, float], tries: int) -> dict:
    """What an evaluation without a final test records. Few missed-order seeds: the list does not read their results."""
    settings = {**env.settings, "stress": {**env.settings["stress"], "missed_order_seeds": 5, "resampling_samples": 100}}
    done = evaluate(Subject(make_source=lambda params, market: maker((params["a"], params["b"]))(), declared={"a": p[0], "b": p[1]}, claim=claim, trials=tries),
                    env.dev_inputs, release_holdout=None, settings=settings, constraints=CONSTRAINTS, starting_cash=STARTING_CASH,
                    holdout_bars=HOLDOUT_BARS, benchmark_fund=env.benchmark_fund, for_report=False)
    return json.loads(json.dumps({"claim": claim, "verdict": done.verdict, "report": done.as_dict(), "figures": done.figures, "thresholds": done.settings,
                                  "subject": {"trials": {"total": tries}}}, default=float))


def by_the_average(s, side: dict, weight: float):
    """The strategy as the list read it until 30 December 2026: by the average of the submitted and the nearby settings."""
    found, years = side["figures"], s.sides["return"].development[0]
    full, mix_return = s.spec["development"]["full_period"], found["fixed_mix"]["yearly_return"]
    rows = [r for r in _checks(side, "nearby_parameters", "neighbours") if r.get("permitted")]
    near = [x for x in _at_settings(s.claim, rows, years, full["annualised_volatility"], mix_return) if x is not None]
    average = {"return": np.mean([s.submitted, *(r for r, _ in near)])}
    if s.claim in RISK_APART:
        average["risk"] = np.mean([_risk(found, mix_return, weight)[0], *(worth(c, mix_return, weight) for _, c in near if c is not None)])
    return dataclasses.replace(s, sides={name: dataclasses.replace(x, development=(years, float(average[name])), test=NONE, paper=NONE)
                                         for name, x in s.sides.items()})


def _weakest_market(job: tuple[Path, str, str, int, int, str]) -> str:
    out, name, situation, seed, sessions, claim = job
    file, about = out / f"{name}-{claim}.json", {"situation": situation, "seed": seed, "sessions": sessions, "claim": claim}
    if file.exists():
        if json.loads(file.read_text())["about"] != about:
            raise SystemExit(f"{file} was made with other settings: take another folder")
        return name
    env, rows = build_env(seed, situation), []
    strengths = signal_strengths([{**_card(n, spec, env, f"finder-{n}"), "signal_id": f"sig-{n:04d}"} for n, spec in enumerate(env.signal_map.values(), 1)])
    for i in range(1, sessions + 1):
        if (found := _developer(env, np.random.default_rng([seed, i, len(situation), 7]), claim, gates=True)) is not None:
            rows.append({**found, "strengths": strengths})
    file.with_suffix(".part").write_text(json.dumps({"about": about, "rows": rows}, default=float))
    os.replace(file.with_suffix(".part"), file)
    return name


def both_lists(file: Path, settings: Settings = Settings()) -> list[dict]:
    """Every strategy of one market without a fault: its figure in each list, whether the older list held it, and what came later."""
    kept, out = json.loads(file.read_text()), []
    for row in kept["rows"]:
        evaluation, side = row["evaluation"], development_side(row["evaluation"])
        held = development_findings(evaluation)
        if held.faults:
            continue
        spec = {"strategy_id": "", "claim": row["claim"], "signals": row["signals"], "development": row["development"]}
        s = read(spec, side, settings.return_weight)
        add_support(s, {k: tuple(v) for k, v in row["strengths"].items()})
        before = by_the_average(s, side, settings.return_weight)
        before.strength = s.strength
        out.append({"market": file.stem, "situation": kept["about"]["situation"], "later": row["later"], "now": expect(s, settings).expected,
                    "before": expect(before, settings).expected, "passed": stopping_at_the_first(evaluation)[0] == NOT_RELEASED,
                    "weaknesses": [w["check"] for w in held.weaknesses]})
    return out


FIRST = 10                       # places of a list that are looked at


def lists_against_later(rows: list[dict]) -> dict[str, float]:
    """What the two lists say of strategies whose later result is known."""
    later, now, before, passed = (np.array([r[k] for r in rows]) for k in ("later", "now", "before", "passed"))
    out = {"order now": order_agrees(now, later), "order before, had it held all": order_agrees(before, later)}
    if passed.sum() > 2:
        out |= {"order now, those that passed": order_agrees(now[passed], later[passed]), "order before, those that passed": order_agrees(before[passed], later[passed])}
    top_now, top_before = np.argsort(-now, kind="stable")[:FIRST], np.flatnonzero(passed)[np.argsort(-before[passed], kind="stable")[:FIRST]]
    for name, top in (("now", top_now), ("before", top_before)):
        out |= {f"first {FIRST} {name}, later": later[top].mean() if len(top) else np.nan, f"first {FIRST} {name}, worthless": (later[top] <= 0).mean() if len(top) else np.nan}
    return out


def weakest(out: Path, markets: int, sessions: int, seed: int, workers: int, claim: str) -> None:
    """Takes up where an earlier call for the same folder stopped."""
    out.mkdir(parents=True, exist_ok=True)
    plan, clock = market_plan(seed, markets), time.monotonic()
    jobs = [(out, f"{name}-{seed}", situation, key, sessions, claim) for name, situation, key in plan]
    if workers == 1:
        for i, job in enumerate(jobs, 1):
            print(f"{_weakest_market(job)}: {i} of {len(jobs)} markets, {time.monotonic() - clock:.0f} s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, name in enumerate(pool.map(_weakest_market, jobs), 1):
                print(f"{name}: {i} of {len(jobs)} markets, {time.monotonic() - clock:.0f} s", flush=True)
    print("\n".join(comparison([rows for f in sorted(out.glob(f"m*-{claim}.json")) if (rows := both_lists(f))], claim)))


def comparison(by_market: list[list[dict]], claim: str) -> Iterator[str]:
    """The two lists against each other; `by_market` holds the rows of `both_lists` for each market that has some."""
    if not by_market:
        yield f"{claim}: no strategy without a fault on any market, so there is nothing to compare."
        return

    def between(draws: list[float]) -> str:
        some = [d for d in draws if np.isfinite(d)]
        return f"({np.quantile(some, 0.05):+.3f} to {np.quantile(some, 0.95):+.3f})" if some else "(no range: not defined in any draw)"

    rows = [r for some in by_market for r in some]
    found, rng = lists_against_later(rows), np.random.default_rng(0)
    draws = [lists_against_later([r for i in rng.integers(len(by_market), size=len(by_market)) for r in by_market[i]]) for _ in range(1000)]
    later, passed = np.array([r["later"] for r in rows]), np.array([r["passed"] for r in rows])
    yield (f"{claim}: {len(rows)} strategies without a fault on {len(by_market)} markets, {(later <= 0).sum()} of them worthless "
           f"(nothing or less in 5,000 later days). {passed.sum()} passed every check, {(later[passed] <= 0).sum()} of those worthless.")
    yield "90% ranges in brackets, from drawing whole markets again"
    for name, value in found.items():
        yield f"  {name:36s} {value:+.3f} {between([d[name] for d in draws if name in d])}"
    pairs = [("order now", "order before, had it held all"), ("order now, those that passed", "order before, those that passed"),
             *((f"first {FIRST} now, {what}", f"first {FIRST} before, {what}") for what in ("later", "worthless"))]
    for a, b in pairs:
        if a in found and b in found:
            yield f"  {a} less {b}: {found[a] - found[b]:+.3f} {between([d[a] - d[b] for d in draws if a in d and b in d])}"
    for check in sorted({w for r in rows for w in r["weaknesses"]}):
        with_it = np.array([check in r["weaknesses"] for r in rows])
        yield (f"  weakness {check:20s} {with_it.sum():4d} strategies, later {later[with_it].mean():+.3f} a year on average; the others "
               + (f"{later[~with_it].mean():+.3f}" if (~with_it).any() else "-"))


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
    w = sub.add_parser("weakest")
    w.add_argument("out", type=Path)
    w.add_argument("--markets", type=int, default=2, help="for each of the five situations")
    w.add_argument("--sessions", type=int, default=3, help="for each market")
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--workers", type=int, default=1)
    w.add_argument("--claim", choices=CLAIMS, default=RETURN)
    args = p.parse_args()
    if args.part == "defaults":
        defaults(args.records, args.seed)
    elif args.part == "weakest":
        weakest(args.out, args.markets, args.sessions, args.seed, args.workers, args.claim)
    else:
        bench(args.out, args.markets, args.sessions, args.seed, args.workers)


if __name__ == "__main__":
    main()
