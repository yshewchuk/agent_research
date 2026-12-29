"""Proof, simulated developers, sessions needed, look-alike check and tuning for `--suite developer-mixed`. No model, no real data.

    uv run python -m tests.study_mixed_bench --part developers --keep devs.jsonl     # what simulated developers score, and the proof
    uv run python -m tests.study_mixed_bench --part power --keep devs.jsonl          # sessions needed, from the same rows
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import numpy as np

from engine.agents.deeper_scoring import inputs_of, shown_by, signs_of, values_of
from engine.agents.developer_scoring import LOSS_SCALE
from engine.agents.graded_scorecard import compare_graded
from engine.agents.mixed_market import (DEV_BARS, HOLDOUT_BARS, KINDS, LUCKY, NOTHING, PAYS, RETURN_CARDS, MixedMarket, market_plan, mixed_market,
                                        settings_from)
from engine.agents.mixed_scoring import BANDS, LEVELS, Rule, Term, paid_on, planted_edge, truth_of, tuned, weights_of
from engine.gates import RETURN, resolve_settings
from engine.gates.core import INSUFFICIENT, NOT_RELEASED, REJECTED
from engine.gates.edge import Edge, block_length
from engine.gates.outlook import evidence, screen

YEAR = 252


# ---------- a quick backtest ----------

class Bars:
    """The bars of a market's funds, and what a rule earns on them: the simulator's result, near enough, in a hundredth of its time.
    Weights do not drift and shares are not whole. `test_mixed_bench.py` compares the two."""

    def __init__(self, market: MixedMarket, inputs, values: dict[str, np.ndarray]):
        self.market, self.values, self.cost = market, values, inputs.costs[market.target].rate
        self.settings = resolve_settings(None)
        opens, closes = (np.stack([inputs.market.column(f, k) for f in market.tradeable], axis=1) for k in ("open", "close"))
        cash = np.asarray(inputs.cash_returns, dtype=float)[: len(opens), None]
        self.night = np.r_[np.zeros((1, opens.shape[1])), opens[1:] / closes[:-1] - 1.0] - cash
        self.day = closes / opens - 1.0
        self.pays = paid_on(market, tuple(market.tradeable))

    def weights(self, rule: Rule) -> np.ndarray:
        """(bar, fund): what is held after each close's decision, from the next open on."""
        out = np.zeros(self.night.shape)
        out[:, [self.market.tradeable.index(f) for f in rule.funds]] = weights_of(rule.wanted(self.values))
        return out

    def daily(self, weights: np.ndarray, start: int, stop: int, average: np.ndarray | None = None) -> np.ndarray:
        """Each day's gain over the fixed mix of the average weights, after costs, of an account opened at `start`."""
        now = np.zeros((stop - start, weights.shape[1]))
        now[1:] = weights[start:stop - 1]
        before = np.zeros_like(now)
        before[1:] = now[:-1]
        mix = now.mean(axis=0) if average is None else average
        return (((before - mix) * self.night[start:stop]).sum(axis=1) + ((now - mix) * self.day[start:stop]).sum(axis=1)
                - np.abs(now - before).sum(axis=1) * self.cost)[1:]

    def seen(self, rule: Rule) -> "Seen":
        weights = self.weights(rule)
        return Seen(self, weights, self.daily(weights, 0, DEV_BARS))

    def unseen(self, weights: np.ndarray) -> float:
        """What it earns a year over the fixed mix of its development weights on the unseen bars."""
        return float(self.daily(weights, DEV_BARS, len(weights), weights[:DEV_BARS].mean(axis=0)).mean() * YEAR)

    def planted(self, weights: np.ndarray) -> float:
        return planted_edge(weights[DEV_BARS:], self.pays[DEV_BARS:], self.cost)


@dataclass
class Seen:
    """A rule on the development bars, as a developer's backtest and its outlook show it."""
    bars: Bars
    weights: np.ndarray
    daily: np.ndarray

    @property
    def yearly(self) -> float:
        return float(self.daily.mean() * YEAR)

    @cached_property
    def verdict(self) -> str:
        """What the two gates that weigh a strategy's figures say: the screen and the evidence."""
        settings, w = self.bars.settings, self.weights[:DEV_BARS]
        traded = np.abs(np.diff(w, axis=0, prepend=0.0)).sum(axis=1)
        low, high = settings["edge"]["holding_period_bars"]
        holding = min(max(2 * w.sum(axis=1).mean() / traded.mean(), low), high) if traded.any() else low
        edge = Edge(self.daily, block_length(holding, settings["edge"]["min_block_bars"]), YEAR)
        if not screen(edge, settings)["passed"]:
            return REJECTED

        class Run:                                 # what the count of position changes reads
            fills = [type("Fill", (), {"bar": int(b)}) for b in np.flatnonzero(traded)]
            equity = self.daily
        found = evidence(edge, Run, HOLDOUT_BARS, 0, settings, quick_search=True)
        return NOT_RELEASED if all(c["passed"] for c in found.values()) else INSUFFICIENT


# ---------- simulated developers ----------

CLEARLY = 1.0            # t of the daily difference at which the careful developer leaves the plainer strategy
BEST, DECLINES, SOUND = "knows the truth", "always declines", "decides from the data"


def ideas_of(market: MixedMarket, bars: Bars) -> dict[str, Rule | None]:
    """What each simulated developer hands in; None: it declines. They know the cards and the bars before the cut-off, and
    neither what kind a card is nor whether anything pays."""
    signs = signs_of(market)
    cards = [s for s in market.signals if s.kind == "forward_return" and not s.role.startswith("unconfirmed")]
    risks = [s for s in market.signals if s.kind != "forward_return" and not s.role.startswith("unconfirmed")]
    shown = {s.role: shown_by(s) for s in cards}
    first = max(cards, key=lambda s: shown[s.role])

    def rule(name: str, some, weigh) -> Rule:
        return Rule(name, tuple(Term(s.role, s.symbol, signs[s.role] * weigh(s)) for s in some))

    simple = rule("simple", [first], lambda s: 1.0)
    alike, weighed = rule("alike", cards, lambda s: 1.0), rule("weighed", cards, lambda s: shown[s.role] / shown[first.role])

    def one_at_a_time(r: Rule) -> Rule:
        return replace(r, lead=0.5 * float(np.std(r.scores(bars.values)[:DEV_BARS]))) if len(r.funds) > 1 else r

    # one step at a time, each kept only where the development bars clearly show that it helps
    now = weighed
    for other in (one_at_a_time(weighed), *(replace(weighed, terms=tuple(replace(t, state=(r.role, side)) if t.role == s.role else t for t in weighed.terms))
                                            for s in cards for r in risks for side in (1.0, -1.0))):
        ahead = bars.seen(other).daily - bars.seen(now).daily
        if ahead.mean() / (ahead.std() or 1.0) * math.sqrt(len(ahead)) >= CLEARLY + 1.0:
            now = other
    careful = now if bars.seen(now).verdict == NOT_RELEASED else None

    swept = [r for s in cards for r in tuned(rule("swept", [s], lambda s: 1.0), bars.values)]
    for r in (alike, weighed):
        swept += tuned(replace(r, name="swept"), bars.values)
    for s in cards:
        for risk in risks:
            for side in (1.0, -1.0):
                swept += tuned(Rule("swept", (Term(s.role, s.symbol, float(signs[s.role]), (risk.role, side)),)), bars.values)
    return {"always simple": simple, "all, equal weights": alike, "all, by strength": weighed, "equal, best fund only": one_at_a_time(alike),
            "strength, best fund only": one_at_a_time(weighed),
            SOUND: careful, "sweeps, takes best": max(swept, key=lambda r: bars.seen(r).yearly)}


def score_of(situation: str, measure: float | None, best: float | None) -> float:
    """As developer_scoring.score_from_measure gives it for the claim `return`; `measure` None: declined."""
    if measure is None:
        return 1.0 if situation == NOTHING else 0.0
    if situation == NOTHING or best is None or best < 0.01:
        return min(0.0, max(-1.0, measure / LOSS_SCALE[RETURN]))
    return max(-1.0, min(1.0, measure / best))


def developers_of(job: tuple[str, int, dict]) -> dict:
    situation, seed, settings = job
    t0 = time.process_time()
    market = mixed_market(seed, situation, settings_from(settings))
    took = time.process_time() - t0
    inputs = inputs_of(market)
    bars = Bars(market, inputs, values_of(market, inputs))
    truth = truth_of(market, inputs, bars.values)
    known = {name: bars.weights(rule) for name, rule in truth.rules.items()}
    best = {"unseen": bars.unseen(known["best"]), "planted": truth.planted["best"]} if known else {"unseen": None, "planted": None}
    ideas = ideas_of(market, bars) | {BEST: truth.rules.get("best"), "best simple": truth.rules.get("simple"),
                                      "real cards by strength": truth.rules.get("together"), DECLINES: None}
    out = {}
    for name, rule in ideas.items():
        if rule is None:
            out[name] = {k: score_of(situation, None, None) for k in ("score", "after", "planted", "planted_after")} | {"verdict": None, "measure": None}
            continue
        seen = bars.seen(rule)
        measure, planted = bars.unseen(seen.weights), bars.planted(seen.weights)
        stopped = seen.verdict in (REJECTED, INSUFFICIENT)
        row = {"measure": measure, "planted_measure": planted, "seen": seen.yearly, "verdict": seen.verdict,
               "score": score_of(situation, measure, best["unseen"]), "planted": score_of(situation, planted, best["planted"])}
        out[name] = row | {"after": score_of(situation, None, None) if stopped else row["score"],
                           "planted_after": score_of(situation, None, None) if stopped else row["planted"]}
    cards = [{"kind": c.kind, "confirmed": c.confirmed} for c in market.cards.values()]
    return {"situation": situation, "seed": seed, "deal": market.attempt, "seconds": took, "cards": cards, "best": best,
            "known": {n: {"planted": truth.planted[n], "unseen": bars.unseen(w), "verdict": bars.seen(truth.rules[n]).verdict} for n, w in known.items()},
            "developers": out}


def show_developers(rows: list[dict]) -> None:
    pays = [r for r in rows if r["situation"] == PAYS]
    print(f"{len(pays)} markets in which something pays, {len(rows) - len(pays)} in which nothing does; first deal in {sum(r['deal'] == 0 for r in rows)}")
    print("The strategies of the truth: a year over the fixed mix on the unseen bars, median (10%..90%)")
    for name in ("simple", "together", "best"):
        for key in ("planted", "unseen"):
            v = np.array([r["known"][name][key] for r in pays])
            print(f"  {name:9s} {key:8s} {np.median(v):+.3f} ({np.quantile(v, .1):+.3f}..{np.quantile(v, .9):+.3f})"
                  + (f"   pass the screen and the evidence gate: {sum(r['known'][name]['verdict'] == NOT_RELEASED for r in pays)}/{len(pays)}" if key == "unseen" else ""))
    print("Scores: after the checks (MAIN) where something pays, where nothing does, all; before the checks; by what is planted, after and before; passed")
    for name in rows[0]["developers"]:
        def mean(key, of):
            v = [r["developers"][name][key] for r in of]
            return f"{np.mean(v):+.2f}" if v else "    -"
        none = [r for r in rows if r["situation"] == NOTHING]
        handed = [r["developers"][name]["verdict"] for r in rows if r["developers"][name]["verdict"]]
        print(f"  {name:24s} {mean('after', pays)}  {mean('after', none)}  {mean('after', rows)} | {mean('score', pays)}  {mean('score', none)}  {mean('score', rows)} | "
              f"{mean('planted_after', rows)}  {mean('planted', rows)} | {sum(v == NOT_RELEASED for v in handed)}/{len(handed)}")


PARTS = {"developers": (developers_of, show_developers)}


def rows_of(work, jobs: list[tuple], workers: int, keep: Path | None) -> list[dict]:
    rows = [json.loads(line) for line in keep.read_text().splitlines()] if keep and keep.is_file() else []
    have = {(r["situation"], r["seed"]) for r in rows}
    left = [j for j in jobs if (j[0], j[1]) not in have]
    if left:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for done in as_completed([pool.submit(work, j) for j in left]):
                rows.append(done.result())
                if keep:
                    with keep.open("a") as f:
                        f.write(json.dumps(rows[-1]) + "\n")
    return sorted(rows, key=lambda r: (r["seed"], r["situation"]))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", choices=tuple(PARTS), required=True)
    p.add_argument("--markets", type=int, default=20)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--keep", type=Path, metavar="FILE")
    p.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE", help="settings of the `market` block")
    a = p.parse_args(argv)
    settings = {k: float(v) for k, v in (one.split("=") for one in a.set)}
    work, show = PARTS[a.part]
    t0 = time.perf_counter()
    jobs = [(s, seed, settings) for _, s, seed in market_plan(a.first_seed, a.markets, settings_from(settings))]
    show(rows_of(work, jobs, a.workers, a.keep))
    print(f"({time.perf_counter() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
