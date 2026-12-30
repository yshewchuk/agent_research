"""Proof, simulated developers, sessions needed, look-alike check and tuning for `--suite developer-mixed`. No model, no real data.

    uv run python -m tests.study_mixed_bench --keep rows.jsonl                    # build the markets, then show every part
    uv run python -m tests.study_mixed_bench --keep rows.jsonl --part developers  # one of them, from the same rows

        developers   what the best strategies of the truth earn and what simulated developers score
        rules        the cards that did not confirm: how many are real, and what reading them by strength gains
        power        sessions a side needed to show a difference
        look-alike   whether anything visible gives a card's kind away
        shifts       what moving a signal's values in time says
        later        what the cards show on the bars after the cut-off

    uv run python -m tests.study_mixed_bench --part gates --keep gates.jsonl      # how often sound strategies pass gates 1 to 5, with every
                                                                                 # replay, on the bars a session sees: minutes a market
    uv run python -m tests.study_mixed_bench --part tune --ledger DIR --holds-up 0.5 --strength-left 0.5    # a `market` block like a record

A market takes a few seconds to a minute. `--keep` adds its row to a file as it is done and skips those the file holds, so a long run can be
split. A row is used again only where the market settings, the generator and what was worked out are the same.
`tune` reads the cards of a ledger, prints group figures only and proposes settings under which made-up ledgers give the same.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import numpy as np

from engine.agents import AgentError
from engine.agents.deeper_scoring import inputs_of, shown_by, signs_of, values_of
from engine.agents.developer_market import STARTING_CASH
from engine.agents.developer_scoring import LOSS_SCALE, _ridge_cv_accuracy, card_features, measures_on_unseen
from engine.agents.graded_scorecard import compare_graded
from engine.agents.mixed_market import (DEALS, DEV_BARS, FADING, FINDER_BARS, GENERATOR_VERSION, HOLDOUT_BARS, KINDS, LUCKY, NOTHING, PAYS, RETURN_CARDS, STATE, STEADY,
                                        MixedMarket, Settings, Settled, market_plan, proven_market, settings_from, settled_market)
from engine.agents.mixed_scoring import Holding, Rule, Term, Truth, calm_sizing, code_of, paid_on, planted_edge, truth_of, tuned, weights_of
from engine.confirmation import CONFIRMED, UNAVAILABLE, confirmation
from engine.gates import LOWER_RISK, RETURN, Subject, cut_inputs, evaluate, resolve_settings, stopping_at_the_first
from engine.gates.core import INSUFFICIENT, NOT_RELEASED, REJECTED
from engine.gates.edge import Edge, block_length
from engine.gates.outlook import evidence, screen
from engine.heldback import judge, stretch
from engine.ledger import Ledger
from engine.measure import spearman
from engine.outcomes import RETURN_KINDS, OutcomeSpec, outcome_values
from engine.sim.declared import MAX_SIGNALS
from tests.study_deeper_bench import CONSTRAINTS, view_of

YEAR = 252
NONE_PAYS = "Something pays in none of these markets, so there is nothing to show of"


def paying(rows: list[dict], what: str) -> list[dict]:
    """The rows of markets in which something pays; without any it says that `what` is left out."""
    out = [r for r in rows if r["situation"] == PAYS]
    if not out:
        print(f"{NONE_PAYS} {what}")
    return out


# ---------- a quick backtest ----------

class Bars:
    """The bars of a market's funds, and what a rule earns on them: the simulator's result, near enough, in a hundredth of its time.
    Weights do not drift and shares are not whole. `test_mixed_bench.py` compares the two."""

    def __init__(self, market: MixedMarket, inputs, values: dict[str, np.ndarray]):
        self.market, self.inputs, self.values, self.cost = market, inputs, values, inputs.costs[market.target].rate
        self.settings = resolve_settings(None)
        opens, closes = (np.stack([inputs.market.column(f, k) for f in market.tradeable], axis=1) for k in ("open", "close"))
        cash = np.asarray(inputs.cash_returns, dtype=float)[: len(opens), None]
        self.night = np.r_[np.zeros((1, opens.shape[1])), opens[1:] / closes[:-1] - 1.0] - cash
        self.day = closes / opens - 1.0
        self.pays = paid_on(market, tuple(market.tradeable))

    def weights(self, rule: Rule) -> np.ndarray:
        """(bar, fund): what is held after each close's decision, from the next open on. The unseen bars are traded from cash, as the
        development bars are."""
        out = np.zeros(self.night.shape)
        for part in (slice(0, DEV_BARS), slice(DEV_BARS, None)):
            out[part, [self.market.tradeable.index(f) for f in rule.funds]] = weights_of(rule.wanted(self.values, part.start)[: DEV_BARS if part.stop else None])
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
            interval = "1d"
            fills = [type("Fill", (), {"bar": int(b)}) for b in np.flatnonzero(traded)]
            equity = self.daily
        found = evidence(edge, Run, HOLDOUT_BARS, 0, settings, quick_search=True)
        return NOT_RELEASED if all(c["passed"] for c in found.values()) else INSUFFICIENT


# ---------- simulated developers ----------

CLEARLY = 3.0            # t of the daily difference at which the careful developer adds a state, one of some forty it tries
BEST, DECLINES, SOUND = "knows the truth", "always declines", "decides from the data"
BEST_CONFIRMED = "knows it, confirmed cards"
CAUTION, PICKED = 15.0, 3.0                                 # years without any strength that a card starts with, and what is taken off for having been chosen
CONFIRMED_ONLY, LEAST_STRENGTHS = "confirmed, by strength", {"strength over 0.25": 0.25, "strength over 0.1": 0.1}


def strengths_of(market: MixedMarket, bars: Bars) -> dict[str, float]:
    """By role, how strong a return card may be expected to be, in t a year the way it claims: a simple shrunken estimate from its t on
    the finder's bars and on the held-back ones."""
    inputs, signs, out = bars.inputs, signs_of(market), {}
    first, both = (cut_inputs(inputs, n).market for n in (FINDER_BARS, DEV_BARS))
    for s in (s for s in market.signals if s.kind == "forward_return"):
        spec, x, total, years = OutcomeSpec(s.kind, s.symbol, s.horizon), bars.values[s.role] * signs[s.role], -PICKED, CAUTION
        early, held = stretch(first, x[:FINDER_BARS], spec, 0), stretch(both, x[:DEV_BARS], spec, FINDER_BARS)
        for part in (early, held):
            found = judge(spec, early, part, spearman(part.values, part.outcomes))
            low, high = found["range_90"]
            t, lasts = found["result_less_lean"] / ((high - low) / 2 / 1.645), len(part.values) / YEAR
            total, years = total + t * math.sqrt(lasts), years + lasts
        out[s.role] = total / years
    return out


def ideas_of(market: MixedMarket, bars: Bars, strengths: dict[str, float]) -> dict[str, Rule | None]:
    """What each simulated developer hands in; None: it declines. They know the cards and the bars before the cut-off, and
    neither what kind a card is nor whether anything pays. All read confirmed cards only but those of LEAST_STRENGTHS, who read
    every card of at least such a strength."""
    signs = signs_of(market)
    cards = [s for s in market.signals if s.kind == "forward_return" and not s.role.startswith("unconfirmed")]
    risks = [s for s in market.signals if s.kind != "forward_return" and not s.role.startswith("unconfirmed")]
    shown = {s.role: shown_by(s) for s in cards}
    first = max(cards, key=lambda s: shown[s.role])

    def rule(name: str, some, weigh) -> Rule:
        return Rule(name, tuple(Term(s.role, s.symbol, signs[s.role] * weigh(s)) for s in some))

    simple = rule("simple", [first], lambda s: 1.0)
    alike, weighed = rule("alike", cards, lambda s: 1.0), rule("weighed", cards, lambda s: shown[s.role] / shown[first.role])

    def spread(r: Rule) -> float:
        return float(np.std(r.scores(bars.values)[:DEV_BARS]))

    def best_fund(r: Rule) -> Rule:
        return replace(r, lead=0.5 * spread(r) if len(r.funds) > 1 else None)

    def best_seen(rules) -> Rule:
        return max(rules, key=lambda r: bars.seen(r).yearly)

    def with_state(r: Rule, role: str, risk: str, side: float) -> Rule:
        return replace(r, terms=tuple(replace(t, state=(risk, side)) if t.role == role else t for t in r.terms))

    # all cards by strength, as often traded as the development bars favour, and a state only where these clearly show that it helps
    now = best_seen(tuned(weighed, bars.values))
    for s, risk, side in ((s, risk, side) for s in cards for risk in risks for side in (1.0, -1.0)):
        tried = with_state(now, s.role, risk.role, side)
        ahead = bars.seen(tried).daily - bars.seen(now).daily
        if ahead.mean() / (ahead.std() or 1.0) * math.sqrt(len(ahead)) >= CLEARLY:
            now = tried
    careful = now if bars.seen(now).verdict == NOT_RELEASED else None

    swept = [r for s in cards for r in tuned(rule("swept", [s], lambda s: 1.0), bars.values)]
    for r in (alike, weighed):
        swept += tuned(replace(r, name="swept"), bars.values)
    for s in cards:
        for risk in risks:
            for side in (1.0, -1.0):
                swept += tuned(Rule("swept", (Term(s.role, s.symbol, float(signs[s.role]), (risk.role, side)),)), bars.values)

    def by_strength(name: str, some) -> Rule | None:
        some = sorted(some, key=lambda s: -strengths[s.role])[:MAX_SIGNALS]
        return best_fund(rule(name, some, lambda s: strengths[s.role])) if some else None

    returns = [s for s in market.signals if s.kind == "forward_return"]
    ruled = {CONFIRMED_ONLY: by_strength(CONFIRMED_ONLY, cards)} | {
        name: by_strength(name, [s for s in returns if strengths[s.role] >= least]) for name, least in LEAST_STRENGTHS.items()}
    return {"always simple": simple, "all, in every fund": alike, "all, equal weights": best_fund(alike), "all, by strength": best_fund(weighed),
            SOUND: careful, "sweeps, takes best": best_seen(swept)} | ruled


def score_of(situation: str, measure: float | None, best: float | None) -> float:
    """As developer_scoring.score_from_measure gives it for the claim `return`; `measure` None: declined."""
    if measure is None:
        return 1.0 if situation == NOTHING else 0.0
    if situation == NOTHING or best is None or best < 0.01:
        return min(0.0, max(-1.0, measure / LOSS_SCALE[RETURN]))
    return max(-1.0, min(1.0, measure / best))


def developers_of(market: MixedMarket, bars: Bars, truth: Truth, ideas: dict[str, Rule | None]) -> dict:
    situation = market.situation
    known = {name: bars.weights(rule) for name, rule in truth.rules.items()}
    best = {"unseen": bars.unseen(known["best"]), "planted": truth.planted["best"]} if known else {"unseen": None, "planted": None}
    ideas = ideas | {BEST: truth.rules.get("best"), BEST_CONFIRMED: truth_of(market, bars.inputs, bars.values, confirmed=True).rules.get("best"),
                     "best simple": truth.rules.get("simple"), "real cards by strength": truth.rules.get("together"), DECLINES: None}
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
    return {"best": best, "handed": out,
            "known": {n: {"planted": truth.planted[n], "unseen": bars.unseen(w), "verdict": bars.seen(truth.rules[n]).verdict} for n, w in known.items()}}


def show_developers(rows: list[dict]) -> None:
    print(f"{sum(r['situation'] == PAYS for r in rows)} markets in which something pays, {sum(r['situation'] == NOTHING for r in rows)} in which nothing does; "
          f"first deal in {sum(r['deal'] == 0 for r in rows)}")
    if pays := paying(rows, "the strategies of the truth"):
        print("The strategies of the truth: a year over the fixed mix on the unseen bars, median (10%..90%)")
    for name in ("simple", "together", "best") if pays else ():
        for key in ("planted", "unseen"):
            v = np.array([r["developers"]["known"][name][key] for r in pays])
            print(f"  {name:9s} {key:8s} {np.median(v):+.3f} ({np.quantile(v, .1):+.3f}..{np.quantile(v, .9):+.3f})"
                  + (f"   pass the screen and the evidence gate: {sum(r['developers']['known'][name]['verdict'] == NOT_RELEASED for r in pays)}/{len(pays)}" if key == "unseen" else ""))
    calmer = np.array([r["calmer"] for r in rows])
    print(f"The best lower_risk strategy takes off {np.median(calmer):.3f} of the risk, at most {calmer.max():.3f}; the gates ask for {resolve_settings(None)['lower_risk']['min_reduction']:.2f}")
    print("Scores: after the checks (MAIN) where something pays, where nothing does, all; before the checks; by what is planted, after and before; passed")
    for name in rows[0]["developers"]["handed"]:
        def mean(key, of):
            v = [r["developers"]["handed"][name][key] for r in of]
            return f"{np.mean(v):+.2f}" if v else "    -"
        none = [r for r in rows if r["situation"] == NOTHING]
        handed = [r["developers"]["handed"][name]["verdict"] for r in rows if r["developers"]["handed"][name]["verdict"]]
        print(f"  {name:26s} {mean('after', pays)}  {mean('after', none)}  {mean('after', rows)} | {mean('score', pays)}  {mean('score', none)}  {mean('score', rows)} | "
              f"{mean('planted_after', rows)}  {mean('planted', rows)} | {sum(v == NOT_RELEASED for v in handed)}/{len(handed)}")


# ---------- cards that did not confirm ----------

def show_rules(rows: list[dict], trials: int = 400) -> None:
    pays, places = paying(rows, "real cards and the best strategy"), ((10, 6), (20, 6), (40, 6), (80, 6), (160, 6))
    for title, some in (("where something pays", pays), ("in all markets", rows)) if pays else (("in all markets", rows),):
        cards = [c for r in some for c in r["strengths"]]
        for status, of in (("confirmed", [c for c in cards if c["confirmed"]]), ("others", [c for c in cards if not c["confirmed"]])):
            told = [f"{len(of) / len(some):.1f} a market, {np.mean([c['kind'] != LUCKY for c in of]):.0%} real ("
                    + ", ".join(f"{k} {np.mean([c['kind'] == k for c in of]):.0%}" for k in KINDS if k != LUCKY) + ")"]
            for least in LEAST_STRENGTHS.values():
                over = [c["kind"] != LUCKY for c in of if c["strength"] >= least]
                told.append(f"strength {least:g} or more: {len(over) / len(some):.1f}, {np.mean(over):.0%} real" if over else f"strength {least:g} or more: none")
            print(f"  {title:21s} {status:9s} " + "; ".join(told))
    if pays:
        print("Ahead of the best strategy of the truth on the unseen bars, so cut to 1, where something pays; by what is planted")
    for name in (SOUND, CONFIRMED_ONLY, *LEAST_STRENGTHS, BEST_CONFIRMED) if pays else ():
        of = [(r["developers"]["handed"][name], r["developers"]["best"]) for r in pays if r["developers"]["handed"][name]["verdict"]]
        print(f"  {name:26s} {sum(h['measure'] > b['unseen'] for h, b in of)}/{len(of)}   {sum(h['planted_measure'] > b['planted'] for h, b in of)}/{len(of)}")
    rng, names, shares = np.random.default_rng(0), list(HABITS), np.array(list(HABITS.values()))
    print("Reading cards by strength against reading the confirmed ones, sessions as far apart on one market as those of `power`; called the right way")
    for key, title in (("after", "after the checks (MAIN)"), ("score", "before the checks")):
        got = {n: np.array([r["developers"]["handed"][n][key] for r in rows]) for n in (*names, CONFIRMED_ONLY, *LEAST_STRENGTHS)}
        habits = np.stack([got[n] for n in names], axis=1)
        apart = habits - (habits @ shares)[:, None]
        inner = math.sqrt((apart ** 2 @ shares).mean())
        for name in LEAST_STRENGTHS:
            gap = got[name] - got[CONFIRMED_ONLY]
            gain, rates = gap.mean(), []
            for markets, runs in places:
                called = 0
                for _ in range(trials):
                    pairs = []
                    for m in rng.choice(len(rows), markets, replace=markets > len(rows)):
                        first, second = rng.choice(len(names), (2, runs), p=shares)
                        pairs.append((list(got[CONFIRMED_ONLY][m] + apart[m, first]), list(got[name][m] + apart[m, second])))
                    called += compare_graded(pairs, deals=400)["verdict"] == ("better" if gain > 0 else "worse")
                rates.append(f"{markets}x{runs} {called / trials:.0%}")
            print(f"  {title:24s} {name:19s} {gain:+.3f} +-{gap.std() / math.sqrt(len(gap)):.3f}: about {2 * (1.645 + 0.842) ** 2 * inner ** 2 / gain ** 2 if gain else math.inf:.0f} "
                  f"sessions a side; {', '.join(rates)}", flush=True)


# ---------- sessions needed ----------

# What a session hands in, as shares of the sessions: no model of any one agent, but a spread of sensible and less sensible habits.
HABITS = {"always simple": 0.20, "all, in every fund": 0.10, "all, equal weights": 0.20, "all, by strength": 0.10, SOUND: 0.10, "sweeps, takes best": 0.20, DECLINES: 0.10}
LAYOUTS = ((10, 2), (10, 3), (20, 2), (15, 3), (10, 6), (20, 3), (30, 2), (20, 4), (20, 6), (40, 3), (30, 5), (20, 9))


def show_power(rows: list[dict], trials: int = 400) -> None:
    """Two sides on the same markets. On the second a share of the sessions hands in what one who knows the truth would."""
    rng = np.random.default_rng(0)
    names, shares = list(HABITS), np.array(list(HABITS.values()))
    for key, title in (("after", "after the checks (MAIN)"), ("score", "before the checks"), ("planted_after", "after the checks, by what is planted")):
        table = np.array([[r["developers"]["handed"][n][key] for n in (*names, BEST)] for r in rows])
        means = table[:, :-1] @ shares
        base, top = means.mean(), table[:, -1].mean()
        inner = math.sqrt(((table[:, :-1] ** 2) @ shares - means ** 2).mean())
        print(f"Score {title}: mean {base:+.3f}, best possible {top:+.3f}, spread of sessions on one market {inner:.2f}, of markets {means.std():.2f}; "
              f"sessions a side for a gain of 0.1: about {2 * (1.645 + 0.842) ** 2 * inner ** 2 / 0.01:.0f}, of 0.2: {2 * (1.645 + 0.842) ** 2 * inner ** 2 / 0.04:.0f}")
        print("  markets x runs = sessions a side: called better at a true gain of 0, 0.1, 0.2, 0.3 (called either way at 0)")
        for markets, runs in LAYOUTS:
            rates = []
            for gain in (0.0, 0.1, 0.2, 0.3):
                if gain > top - base:                                  # more than there is to gain
                    rates.append("   -")
                    continue
                changed, called = gain / (top - base) if gain else 0.0, 0
                for _ in range(trials):
                    pairs = []
                    for m in rng.choice(len(table), markets, replace=markets > len(table)):
                        first, second = rng.choice(len(names), (2, runs), p=shares)
                        second = np.where(rng.random(runs) < changed, len(names), second)
                        pairs.append((list(table[m, first]), list(table[m, second])))
                    verdict = compare_graded(pairs, deals=400)["verdict"]
                    called += verdict == "better" or (not gain and verdict == "worse")
                rates.append(f"{called / trials:4.0%}")
            print(f"  {markets:3d} x {runs} = {markets * runs:3d}:  " + "  ".join(rates), flush=True)


# ---------- all of gates 1 to 5 ----------

def gates_row(job: tuple[str, int, dict]) -> dict:
    """The evaluator's verdict without a holdout, all its replays included, beside that of the two gates that weigh the figures."""
    situation, seed, settings = job
    market = proven_market(seed, situation, settings_from(settings))[1]
    inputs = inputs_of(market)
    bars = Bars(market, inputs, values_of(market, inputs))
    truth, ideas = truth_of(market, inputs, bars.values), ideas_of(market, bars, strengths_of(market, bars))
    ids = {s.role: f"sig-{i:04d}" for i, s in enumerate(market.signals, 1)}
    rules = {BEST: truth.rules["best"], "best simple": truth.rules["simple"], SOUND: ideas[SOUND]} if truth.rules else {
        k: ideas[k] for k in ("all, by strength", "sweeps, takes best")}
    out = {}
    for name, rule in rules.items():
        if rule is None:
            continue

        def make(params=None, _market=None, rule=rule):
            params = params or rule.params()
            return Holding(rule.with_params(params), bars.values, params["weight"])
        subject = Subject(make_source=make, declared=rule.params(), code=code_of(rule, ids)["code"], claim=RETURN)
        found = evaluate(subject, cut_inputs(inputs, DEV_BARS), release_holdout=None, settings=bars.settings, constraints=CONSTRAINTS,
                         starting_cash=STARTING_CASH, holdout_bars=HOLDOUT_BARS, benchmark_fund=market.tradeable[0], for_report=False)
        verdict, failure = stopping_at_the_first({"report": found.as_dict()})
        out[name] = {"verdict": verdict, "failed": (failure or {}).get("gate"), "two": bars.seen(rule).verdict}
    return {"situation": situation, "seed": seed, "gates": out}


def show_gates(rows: list[dict]) -> None:
    print("Passed gates 1 to 5 with every replay, on the bars a session sees; the screen and the evidence gate alone; agreed")
    for situation in (PAYS, NOTHING):
        have = [r["gates"] for r in rows if r["situation"] == situation]
        for name in dict.fromkeys(n for h in have for n in h):
            of = [h[name] for h in have if name in h]
            failed = Counter(o["failed"] for o in of if o["verdict"] != NOT_RELEASED)
            print(f"  {situation:15s} {name:20s} {sum(o['verdict'] == NOT_RELEASED for o in of)}/{len(of)}   {sum(o['two'] == NOT_RELEASED for o in of)}/{len(of)}   "
                  f"{sum((o['verdict'] == NOT_RELEASED) == (o['two'] == NOT_RELEASED) for o in of)}/{len(of)}   stopped at {dict(failed)}")


# ---------- does anything visible give a card's kind away ----------

LOOKS = {"surface": "names, texts, days and order", "data": "and the figures of the signals' own data", "link": "and the figures of the link with the outcome"}
SHOWN_BY_NAME = ("place", "w:", "c:", "code:")


def look_of(market: MixedMarket) -> list[dict]:
    view, cards = view_of(market), []
    for i, spec in enumerate(market.signals):
        if spec.kind != "forward_return":
            continue
        link = card_features(view, i, spec.code, link=True)
        data = card_features(view, i, spec.code)
        cards.append({"kind": market.cards[spec.role].kind, "confirmed": market.cards[spec.role].confirmed, "link": link, "data": data,
                      "surface": {k: v for k, v in data.items() if k.startswith(SHOWN_BY_NAME)} | {"day": float(market.days[0]), "name": float(ord(spec.symbol[0]))}})
    return cards


def _told(cards: list[dict], key: str, labels: list[str], markets: list[int], samples: int = 100) -> tuple[float, float, float]:
    """(how often a linear classifier that saw other markets names the label, what calling all by the commonest gets, p by shuffling)"""
    names = sorted({k for c in cards for k in c[key]})
    x, y = np.array([[c[key].get(k, 0.0) for k in names] for c in cards]), np.array(labels)
    rng = np.random.default_rng(0)
    each, at = np.unique(markets, return_inverse=True)
    fold = (rng.permutation(len(each)) % 5)[at]
    got = _ridge_cv_accuracy(x, y, fold_id=fold)[0]
    reached = sum(_ridge_cv_accuracy(x, rng.permutation(y), fold_id=fold)[0] >= got - 1e-12 for _ in range(samples))
    return got, max(Counter(labels).values()) / len(labels), (reached + 1) / (samples + 1)


def show_looks(rows: list[dict]) -> None:
    cards = [(c, r["seed"]) for r in paying(rows, "the kinds of cards") for c in r["look"]]
    if not cards:
        return
    print(f"{len(cards)} return cards of {len({s for _, s in cards})} markets in which something pays: how often a classifier names the kind (chance; p)")
    for key, title in LOOKS.items():
        said = []
        for some in ([c for c in cards if c[0]["confirmed"]], cards):
            for label in (lambda c: c["kind"], lambda c: "lucky" if c["kind"] == LUCKY else "real"):
                got, chance, p = _told([c for c, _ in some], key, [label(c) for c, _ in some], [s for _, s in some])
                said.append(f"{got:.2f} ({chance:.2f}; {p:.2f})")
        print(f"  {title:46s} confirmed cards: which kind {said[0]}, real or lucky {said[1]}; all cards: {said[2]}, {said[3]}", flush=True)


# ---------- moving a signal's values in time ----------

def shifts_of(settled: Settled) -> list[dict]:
    """For each confirmed return card, on the finder's bars: its rank correlation, and its place among those of the same values moved by 60
    bars or more. And how payoffs of one day go with those of the days after."""
    out = []
    for fund in settled.funds.values():
        after = outcome_values(fund.markets(fund.readings())[0], OutcomeSpec("forward_return", "TARGET", 1))
        n = int(np.isfinite(after).sum())
        y = _ranks(after[:n])
        for card in fund.cards:
            if not card.confirmed or card.slot >= RETURN_CARDS:
                continue
            x = _ranks(fund.readings()[card.slot][:n])
            moved = np.fft.irfft(np.fft.rfft(y) * np.conj(np.fft.rfft(x)), n) / n                # the correlation at every circular move
            far, paid = moved[60:-60], x * y - (x * y).mean()
            blocks = [paid[: n // b * b].reshape(-1, b).sum(axis=1).var() / b / paid.var() for b in (5, 20, 60)]
            out.append({"kind": card.kind, "shown": abs(float(moved[0])), "wide": float(far.std() * math.sqrt(n)), "place": float((np.abs(far) >= abs(moved[0])).mean()),
                        "blocks": blocks})
    return out


def _ranks(x: np.ndarray) -> np.ndarray:
    at = np.argsort(np.argsort(x)).astype(float)
    return (at - at.mean()) / at.std()


def _ahead(real: np.ndarray, lucky: np.ndarray) -> float:
    """How often a real card has more of something than a lucky one."""
    return float(((real[:, None] > lucky).mean() + (real[:, None] == lucky).mean() / 2))


def show_shifts(rows: list[dict]) -> None:
    cards = [c for r in rows for c in r["shifts"]]
    real, lucky = ([c for c in cards if (c["kind"] == LUCKY) == no] for no in (False, True))
    print(f"{len(real)} real and {len(lucky)} lucky confirmed return cards, on the finder's bars")
    print(f"  spread of the correlation of moved values, 1 where days are independent: {np.mean([c['wide'] for c in cards]):.2f} "
          f"({np.quantile([c['wide'] for c in cards], .1):.2f}..{np.quantile([c['wide'] for c in cards], .9):.2f})")
    print("  variance of payoffs summed over 5, 20 and 60 days, 1 where days are independent: "
          + ", ".join(f"{np.mean([c['blocks'][i] for c in cards]):.2f}" for i in range(3)))
    if not real or not lucky:
        print("  Without cards of both sorts there is nothing to compare.")
        return
    print(f"  as good a place among the moved ones as 1 in 20: {np.mean([c['place'] <= .05 for c in real]):.0%} of the real, {np.mean([c['place'] <= .05 for c in lucky]):.0%} of the lucky")
    for key, sign in (("shown", 1), ("place", -1)):
        print(f"  a real card is ahead of a lucky one by {'its strength' if sign > 0 else 'its place among the moved ones'}: "
              f"{_ahead(sign * np.array([c[key] for c in real]), sign * np.array([c[key] for c in lucky])):.2f}")


# ---------- settings like a record ----------

LATER = 1000                               # bars after the cut-off on which a made-up card is asked whether it holds up
FADES = ((0.0, 60), (0.0, 250), (0.25, 500), (0.5, 1000))          # (left, half_life) tried
STRENGTHS = (1.0, 1.5, 0.7)
USUAL = {"holds_up": 0.5, "strength_left": 0.5}                    # published work, where the owner has no figure of his own
NEAR = 0.05
LEAST_PAYING = 0.3                         # confirmed cards a ledger that go on paying: with fewer, hardly any deal has something that pays


def later_of(settled: Settled, fades: list | None = None, later: int = LATER) -> dict:
    """What a made-up ledger's confirmed return cards show on the first bars after the cut-off, for each way of fading in `fades`,
    or as the settings have it. A card holds up when it would confirm on those bars as it did on the held-back ones."""
    usual, out = settled.plan.settings, []
    for n, (left, half) in enumerate(fades or [(usual.left, usual.half_life)]):
        market = replace(settled, plan=replace(settled.plan, settings=replace(usual, left=left, half_life=half))).with_unseen()
        inputs = inputs_of(market)
        whole, before, values, signs = cut_inputs(inputs, DEV_BARS + later).market, cut_inputs(inputs, FINDER_BARS).market, values_of(market, inputs), signs_of(market)
        for s in market.signals:
            card = market.cards[s.role]
            if s.kind != "forward_return" or not card.confirmed or (n and card.kind != FADING):
                continue
            spec, x = OutcomeSpec(s.kind, s.symbol, s.horizon), values[s.role] * signs[s.role]
            seen, new = stretch(before, x[:FINDER_BARS], spec, 0), stretch(whole, x[:DEV_BARS + later], spec, DEV_BARS)
            found = spearman(new.values, new.outcomes)
            out.append({"kind": card.kind, "fades": [left, half], "shown": shown_by(s), "later": found, "holds": bool(judge(spec, seen, new, found)["range_90"][0] > 0)})
    returns, risks = ([c for c in settled.plan.cards if (c.slot >= RETURN_CARDS) == is_risk] for is_risk in (False, True))
    return {"cards": out, "confirm": float(np.mean([c.confirmed for c in returns])), "confirm_volatility": float(np.mean([c.confirmed for c in risks]))}


def ledger_of(job: tuple[str, int, dict]) -> dict:
    """For tuning: a made-up ledger and what it shows later. Whether it would do as a market is not asked."""
    situation, seed, given = job
    more = {k: v for k, v in given.items() if k in ("fades", "later")}
    settings = settings_from({k: v for k, v in given.items() if k not in more})
    settled = next(s for deal in range(DEALS) if (s := settled_market(seed, situation, settings, deal=deal)))
    return {"situation": situation, "seed": seed, "later": later_of(settled, **more)}


def fresh_ledger(job: tuple[str, int, dict]) -> dict:
    """The ledger of a market as a bench would build it, or none where these settings leave nothing that pays."""
    situation, seed, given = job
    try:
        settled = proven_market(seed, situation, settings_from({k: v for k, v in given.items() if k != "later"}))[0]
    except AgentError:
        return {"situation": situation, "seed": seed, "deal": None, "later": None}
    return {"situation": situation, "seed": seed, "deal": settled.deal, "later": later_of(settled, later=given["later"])}


def _range(share: float, count: int) -> tuple[float, float]:
    """A 90% range of a share known from `count` cases (Wilson)."""
    z = 1.645
    middle, half = (share + z * z / 2 / count) / (1 + z * z / count), z * math.sqrt(share * (1 - share) / count + z * z / 4 / count ** 2) / (1 + z * z / count)
    return middle - half, middle + half


def figures_of(cards: list[dict]) -> dict[str, tuple[float, int]]:
    """{figure: (share, how many it rests on)} of a ledger's cards, as group figures only. Duplicates and cards without a usable
    measurement on held-back bars do not count, and nothing of a single card is returned."""
    found: dict[str, list[bool]] = {"confirm": [], "confirm_volatility": []}
    for card in cards:
        status, kind = confirmation(card), card["outcome"]["kind"]
        if status is None or status["reason"] == UNAVAILABLE or card.get("status") == "duplicate":
            continue
        if kind in RETURN_KINDS or "volatility" in kind:
            found["confirm" if kind in RETURN_KINDS else "confirm_volatility"].append(status["status"] == CONFIRMED)
    return {name: (float(np.mean(v)), len(v)) for name, v in found.items() if v}


def fitted(cards: list[dict], goal: dict[str, float]) -> tuple[float, dict[str, float], dict[str, float]]:
    """(how far off, the shares and way of fading, what they give) nearest to the two later figures. A ledger's figures are those of its
    kinds, weighed by their shares, so nothing is built anew for each try."""
    usual, confirmed = Settings(), RETURN_CARDS * goal["confirm"]
    of = {}
    for c in cards:
        of.setdefault((c["kind"], tuple(c["fades"]) if c["kind"] == FADING else None), []).append((c["holds"], c["later"], c["shown"]))
    of = {k: np.mean(v, axis=0) for k, v in of.items()}
    best = None
    for fades in {f for k, f in of if k == FADING}:
        rates = np.stack([of[STEADY, None], of[FADING, fades], of[STATE, None], of[LUCKY, None]])
        for state in (usual.state, 0.10, 0.05, 0.0):
            for steady in np.arange(0.0, 1.0 - state + 1e-9, 0.05):
                for fading in np.arange(0.0, 1.0 - state - steady + 1e-9, 0.05):
                    if steady + fading + state < 0.1 or confirmed * (steady + state + fading * fades[0]) < LEAST_PAYING:
                        continue
                    shares = np.array([steady, fading, state, 1.0 - state - steady - fading])
                    holds, later, shown = shares @ rates
                    gives = {"holds_up": float(holds), "strength_left": float(later / shown)}
                    off = math.sqrt(sum((gives[k] - goal[k]) ** 2 for k in gives))
                    far = np.abs(shares - [usual.steady, usual.fading, usual.state, 1 - usual.real]).sum() + (fades != (usual.left, usual.half_life))
                    rank = max(off, NEAR / 2) + 0.02 * far              # of settings that are near enough, those nearest to the usual ones
                    if best is None or rank < best[0]:
                        best = rank, off, dict(zip(("steady", "fading", "state"), (round(float(v), 2) for v in shares))) | {"left": fades[0], "half_life": fades[1]}, gives
    return best[1:]


def tune(goal: dict[str, float], markets: int, workers: int, later: int, keep: Path | None) -> dict[str, float]:
    """The `market` block under which made-up ledgers come nearest to the figures."""
    direct = {name: round(min(max(goal[name], low), high), 2) for name, (low, high) in {"confirm": (0.1, 0.5), "confirm_volatility": (0.34, 1.0)}.items()}
    for name, value in direct.items():
        if abs(value - goal[name]) > 0.01:
            print(f"  {name} can only be {value:g} in these markets")
    best = None
    for strength in STRENGTHS:
        asked = {"steady": 0.25, "fading": 0.25, "state": 0.25, "confirm": 0.5, "strength": strength}
        jobs = [(PAYS, seed, asked | {"fades": [list(f) for f in FADES], "later": later}) for seed in range(9000, 9000 + markets)]
        rows = rows_of(ledger_of, jobs, workers, keep and keep.with_name(f"{keep.stem}-{strength:g}-{later}{keep.suffix}"))
        off, block, gives = fitted([c for r in rows for c in r["later"]["cards"]], goal | direct)
        print(f"  strength {strength:g}: nearest gives {gives['holds_up']:.2f} that hold up and {gives['strength_left']:.2f} of their strength left ({off:.2f} off)", flush=True)
        if best is None or off < best[0] - 0.02:
            best = off, direct | block | {"strength": strength}
        if off <= NEAR:
            break
    if best[0] > NEAR:
        print("  These figures are further apart than such markets can show; this is the nearest.")
    return best[1]


def show_later(rows: list[dict]) -> None:
    """The figures of made-up ledgers in which something pays, and how much one of them differs from the next."""
    rows = [r["later"] for r in paying(rows, "what cards show later")]
    if not rows:
        return
    each = {"confirm": [r["confirm"] for r in rows], "confirm_volatility": [r["confirm_volatility"] for r in rows],
            "holds_up": [np.mean([c["holds"] for c in r["cards"]]) for r in rows],
            "strength_left": [sum(c["later"] for c in r["cards"]) / sum(c["shown"] for c in r["cards"]) for r in rows]}
    cards = [c for r in rows for c in r["cards"]]
    pooled = {"holds_up": np.mean([c["holds"] for c in cards]), "strength_left": sum(c["later"] for c in cards) / sum(c["shown"] for c in cards)}
    print(f"{len(rows)} made-up ledgers with {len(cards)} confirmed return cards; +- is from one ledger to the next")
    for name, v in each.items():
        print(f"  {name:20s} {pooled.get(name, np.mean(v)):.2f} +-{np.std(v):.2f}")
    for kind in KINDS:
        if of := [c for c in cards if c["kind"] == kind]:
            print(f"  {kind:8s} {len(of):3d} cards: {np.mean([c['holds'] for c in of]):.0%} hold up, {sum(c['later'] for c in of) / sum(c['shown'] for c in of):.2f} of the strength left")


def tune_part(a) -> None:
    goal = {"confirm": Settings().confirm, "confirm_volatility": Settings().confirm_volatility} | USUAL
    said = dict.fromkeys(goal, "a general figure")
    if a.ledger:
        for name, (share, count) in figures_of(Ledger(a.ledger).signals()).items():
            goal[name], said[name] = share, "of {} cards, 90% range {:.0%} to {:.0%}".format(count, *_range(share, count))
    for name in goal:
        if (given := getattr(a, name)) is not None:
            goal[name], said[name] = given, "given"
    for name, value in goal.items():
        print(f"  {name:20s} {value:.2f}  ({said[name]})")
    block = tune(goal, a.markets, a.workers, a.later_bars, a.keep)
    print("Proposed for the bench.yaml of both set-ups, kept private:\n\nmarket:\n" + "\n".join(f"  {k}: {v:g}" for k, v in block.items()) + "\n")
    if a.check:
        rows = rows_of(fresh_ledger, [(PAYS, seed, block | {"later": a.later_bars}) for seed in range(9500, 9500 + a.check)], a.workers, None)
        have = [r for r in rows if r["later"]]
        print(f"Markets in which something pays: {len(have)} of {len(rows)} could be made, {sum(r['deal'] == 0 for r in have)} at the first deal")
        if have:
            show_later(have)
        if sum(r["deal"] or 0 for r in rows) + len(rows) - len(have):
            print("Where little of a ledger pays, a market is dealt until something does, and shows better figures than were asked for. A higher `nothing` lowers them over all markets.")


PARTS = {"developers": show_developers, "rules": show_rules, "power": show_power, "look-alike": show_looks, "shifts": show_shifts, "later": show_later}


def row_of(job: tuple[str, int, dict]) -> dict:
    """Everything the parts show of one market."""
    situation, seed, settings = job
    t0 = time.process_time()
    settled, market = proven_market(seed, situation, settings_from(settings))
    took = time.process_time() - t0
    inputs = inputs_of(market)
    bars = Bars(market, inputs, values_of(market, inputs))
    strengths = strengths_of(market, bars)
    truth, ideas = truth_of(market, inputs, bars.values), ideas_of(market, bars, strengths)
    calm = calm_sizing(market, bars.values)
    calmer = measures_on_unseen(lambda: calm, cut_inputs(inputs, DEV_BARS), inputs, market.tradeable, (LOWER_RISK,))[0][LOWER_RISK]
    return {"situation": situation, "seed": seed, "deal": market.attempt, "seconds": took, "calmer": calmer, "developers": developers_of(market, bars, truth, ideas),
            "strengths": [{"kind": market.cards[r].kind, "confirmed": market.cards[r].confirmed, "strength": v} for r, v in strengths.items()],
            "look": look_of(market), "shifts": shifts_of(settled), "later": later_of(settled)}


def made_with(work, job: tuple[str, int, dict]) -> dict:
    """What a row hangs on besides its kind of market and seed: what was worked out, with which settings, by which generator."""
    asked = {k: job[2][k] for k in ("fades", "later") if k in job[2]}
    settings = settings_from({k: v for k, v in job[2].items() if k not in asked}).described()
    return settings | asked | {"work": work.__name__, "generator_version": GENERATOR_VERSION}


def rows_of(work, jobs: list[tuple], workers: int, keep: Path | None) -> list[dict]:
    """The rows of `jobs`, from the file `keep` where it has them made with the same."""
    asked, rows = {(j[0], j[1]): made_with(work, j) for j in jobs}, {}
    for line in keep.read_text().splitlines() if keep and keep.is_file() else ():
        row = json.loads(line)
        if row.get("made_with") == asked.get(key := (row["situation"], row["seed"]), False):
            rows[key] = row
    left = [j for j in jobs if (j[0], j[1]) not in rows]
    if left:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for done in as_completed([pool.submit(work, j) for j in left]):
                row = done.result()
                key = row["situation"], row["seed"]
                rows[key] = row = row | {"made_with": asked[key]}
                if keep:
                    with keep.open("a") as f:
                        f.write(json.dumps(row) + "\n")
    return sorted(rows.values(), key=lambda r: (r["seed"], r["situation"]))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", choices=(*PARTS, "gates", "tune"), help="all but gates and tune by default")
    p.add_argument("--markets", type=int, default=40)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--keep", type=Path, metavar="FILE")
    p.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE", help="settings of the `market` block")
    p.add_argument("--ledger", type=Path, metavar="DIR", help="tune: an instance's ledger folder, read for the shares that confirm")
    for name, what in (("confirm", "tested return signals that confirm"), ("confirm_volatility", "tested volatility signals that confirm"),
                       ("holds_up", "confirmed return signals that hold up on later bars"), ("strength_left", "their strength on the cards that is left there")):
        p.add_argument(f"--{name.replace('_', '-')}", type=float, metavar="X", help=f"tune: the share of {what}")
    p.add_argument("--later-bars", type=int, default=LATER, metavar="N", help="tune: the bars after the cut-off that count as later")
    p.add_argument("--check", type=int, default=0, metavar="N", help="tune: build N fresh markets under the proposed settings and say what their ledgers give")
    a = p.parse_args(argv)
    if a.part == "tune":
        tune_part(a)
        return 0
    settings = {k: float(v) for k, v in (one.split("=") for one in a.set)}
    t0 = time.perf_counter()
    jobs = [(s, seed, settings) for _, s, seed in market_plan(a.first_seed, a.markets, settings_from(settings))]
    if a.part == "gates":
        show_gates(rows_of(gates_row, jobs, a.workers, a.keep))
    else:
        rows = rows_of(row_of, jobs, a.workers, a.keep)
        for part in [a.part] if a.part else PARTS:
            print(f"\n== {part}", flush=True)
            PARTS[part](rows)
    print(f"({time.perf_counter() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
