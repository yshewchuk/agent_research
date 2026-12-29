"""The truth about the markets of `--suite developer-mixed`, and the private answers.

Three strategies are worked out for each market by one who knows what is planted, from all its real cards, whether they confirmed
or not. So the scale is the same for a set-up whose developers may read confirmed signals only and for one that lets them read
more:

- **the best simple one**: one real card, one threshold, with or without a band around it;
- **the real cards together**, each by its true strength and nothing else known of it;
- **the best one**: the same, knowing also on which side of its volatility card a state-bound card pays and how much of a
  fading one is left on every bar.

Their settings are chosen by what is planted (`planted_edge`), not by the prices, so none is the luckiest of many. What
each then earns on the unseen bars is measured by the simulator, as any strategy is.

The score is the developer suite's: the share of what the best one earns over its fixed mix. Beside it stands `place`,
where a strategy lies between the best simple one (0) and the best (1). Where nothing pays there is no best strategy:
declining scores 1, as in that suite, and there is no place.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import numpy as np
import yaml

from ..gates.claims import CLAIMS, RETURN
from ..gates.core import cut_inputs
from ..sim.declared import MAX_SIGNALS
from .deeper_scoring import inputs_of, shown_by, signs_of, values_of
from .mixed_market import (DEV_BARS, FADING, FINDER_UNSEEN_BARS, HOLDOUT_BARS, LIMIT, NOTHING, PAYS, STATE, STORE, SUITE, SWING, UNSEEN_BARS,
                           MixedMarket, SignalSpec)

WEIGHT = 0.95
YEAR = 252
LEAST = 0.02                               # a year: what the best strategy has to earn from what is planted, where something pays
LEAST_GAP = 0.01                           # a year: with less between the best simple strategy and the best there is no place
LEVELS, BANDS, LEADS = (-0.25, 0.0, 0.25, 0.5), (0.0, 0.25, 0.5), (0.0, 0.5, 1.0)          # in spreads of a rule's scores


@dataclass(frozen=True)
class Term:
    """What one card adds to the score of its fund."""
    role: str
    fund: str
    weight: float                                    # signed
    state: tuple[str, float] | None = None           # (the volatility card's role, the side on which it counts)
    fades: tuple[float, float, float] | None = None  # (what is left in the end, how long it lasts, the last bar on which all of it is there)

    def value(self, values: dict[str, np.ndarray]) -> np.ndarray:
        out = self.weight * values[self.role]
        if self.state:
            out = out * (self.state[1] * values[self.state[0]] > 0)
        if self.fades:
            left, lasts, seen = self.fades
            out = out * (left + (1.0 - left) * np.exp(-np.maximum(0, np.arange(len(out)) - seen) / lasts))
        return out


@dataclass(frozen=True)
class Rule:
    """A strategy that scores each fund by a sum of cards and holds the funds whose score is high, the account shared equally among
    them, or, with a `lead`, the best one alone, changed for another that is ahead by the lead."""
    name: str
    terms: tuple[Term, ...]
    level: float = 0.0
    band: float = 0.0
    lead: float | None = None

    @cached_property
    def funds(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(t.fund for t in self.terms))

    def scores(self, values: dict[str, np.ndarray]) -> np.ndarray:
        """(bar, fund)"""
        return np.stack([sum(t.value(values) for t in self.terms if t.fund == f) for f in self.funds], axis=1)

    def next(self, scores: list[float], held: list[str]) -> list[str]:
        """The funds it wants after a close with these scores, by the order of `funds`, while it holds `held`."""
        score, low, high = dict(zip(self.funds, scores)), self.level - self.band, self.level + self.band
        if self.lead is None:
            return [f for f, v in score.items() if (v >= low if f in held else v > high)]
        top, now = max(score, key=score.get), next((f for f in held if score[f] >= low), None)
        if score[top] > high and (now is None or score[top] > score[now] + self.lead):
            now = top
        return [] if now is None else [now]

    def wanted(self, values: dict[str, np.ndarray], start: int = 0) -> np.ndarray:
        """(bar, fund): whether it wants the fund on each bar from `start` on, when it holds none before the first of them. What `next`
        gives when every order is filled, worked out at once."""
        scores, leave, enter = self.scores(values)[start:], self.level - self.band, self.level + self.band
        if self.lead is None:
            above = scores > enter
            last = np.maximum.accumulate(np.where(above | (scores < leave), np.arange(len(scores))[:, None], -1), axis=0)
            return np.where(last >= 0, np.take_along_axis(above, np.maximum(last, 0), axis=0), False)
        out, now, best = np.zeros(scores.shape, dtype=bool), -1, scores.argmax(axis=1)
        for t, row in enumerate(scores.tolist()):
            top = best[t]
            if now >= 0 and row[now] < leave:
                now = -1
            if row[top] > enter and (now < 0 or row[top] > row[now] + self.lead):
                now = top
            if now >= 0:
                out[t, now] = True
        return out

    # ---------- as numbers a strategy declares ----------

    def params(self) -> dict[str, float]:
        out = {"weight": WEIGHT, "level": self.level, "band": self.band, **({} if self.lead is None else {"lead": self.lead})}
        out |= {f"w{n}": t.weight for n, t in enumerate(self.terms)}
        if faded := next((t.fades for t in self.terms if t.fades), None):
            out |= dict(zip(("left", "lasts", "seen"), faded))
        return {k: float(f"{v:.6g}") for k, v in out.items()}

    def with_params(self, params: dict[str, float]) -> "Rule":
        terms = tuple(replace(t, weight=params[f"w{n}"], fades=(params["left"], params["lasts"], params["seen"]) if t.fades else None)
                      for n, t in enumerate(self.terms))
        return replace(self, terms=terms, level=params["level"], band=params["band"], lead=params.get("lead"))


def tuned(rule: Rule, values: dict[str, np.ndarray], leads: bool = True) -> list[Rule]:
    """The rule at every setting tried: levels, bands and leads as shares of the spread of its scores on the bars a developer sees."""
    spread = float(np.std(rule.scores(values)[:DEV_BARS]))
    each = [None, *LEADS] if leads and len(rule.funds) > 1 else [None]
    return [replace(rule, level=level * spread, band=band * spread, lead=None if lead is None else lead * spread)
            for level in LEVELS for band in BANDS for lead in each]


# ---------- the truth ----------

def _payer(market: MixedMarket, role: str) -> float:
    """What a real card pays a unit of its reading on average over the unseen bars."""
    card = market.cards[role]
    return card.pay * (float(market.left[DEV_BARS:].mean()) if card.kind == FADING else 1.0)


def real_cards(market: MixedMarket, confirmed: bool = False) -> list[SignalSpec]:
    """The real return cards, or the `confirmed` ones of them, the strongest first."""
    return sorted((s for s in market.signals if (c := market.cards[s.role]).real and c.confirmed >= confirmed), key=lambda s: -_payer(market, s.role))


def best_cards(market: MixedMarket, confirmed: bool = False) -> list[SignalSpec]:
    """As many of them, the strongest first, as one strategy may read with their volatility cards."""
    cards = real_cards(market, confirmed)
    while len(cards) + len({market.cards[s.role].state[0] for s in cards if market.cards[s.role].kind == STATE}) > MAX_SIGNALS:
        cards.pop()
    return cards


def rules_of(market: MixedMarket, values: dict[str, np.ndarray], confirmed: bool = False) -> dict[str, list[Rule]]:
    """What is tried for each of the three, each within the signals that a strategy of its own may read. The weights are what a card pays,
    in basis points a day a unit of its reading. The best one reads as many of the strongest cards as earn the most: a weak one on
    another fund can cost more in trades than it brings."""
    signs, roles, cards = signs_of(market), {c.slot: r for r, c in market.cards.items()}, real_cards(market, confirmed)
    simple = [Term(s.role, s.symbol, float(signs[s.role])) for s in cards]
    together = [Term(s.role, s.symbol, 1e4 * signs[s.role] * _payer(market, s.role)) for s in cards[:MAX_SIGNALS]]
    best = []
    for spec in best_cards(market, confirmed):
        card, weight, state = market.cards[spec.role], 1e4 * signs[spec.role], None
        if card.kind == STATE:
            shown_by_card = roles[card.state[0]]
            state = shown_by_card, float(card.state[1] * signs[shown_by_card])
        best.append(Term(spec.role, spec.symbol, weight * card.pay * (2.0 if state else 1.0), state,
                         (market.settings.left, market.settings.half_life / math.log(2.0), DEV_BARS - 1) if card.kind == FADING else None))
    if not best:
        return {}
    return {"simple": [r for t in simple for r in tuned(Rule(f"simple: {t.role}", (t,)), values)],
            "together": tuned(Rule("the real cards by their strength", tuple(together)), values),
            "best": [r for n in range(1, len(best) + 1) for r in tuned(Rule("knows the truth", tuple(best[:n])), values)]}


def paid_on(market: MixedMarket, funds: tuple[str, ...]) -> np.ndarray:
    """(bar, fund): what all cards' readings known at each close pay over the day from the next open."""
    out = np.zeros((len(market.days), len(funds)))
    for role, pays in market.pays.items():
        if market.fund_of(role) in funds:
            out[:, funds.index(market.fund_of(role))] += pays
    return out


def planted_edge(weights: np.ndarray, pays: np.ndarray, cost: float) -> float:
    """What a strategy earns in a year over its fixed mix from what is planted alone, after costs: its result without the luck of
    the prices. `weights` and `pays` are (bar, fund)."""
    paid = np.abs(np.diff(weights, axis=0, prepend=0.0)).sum() * cost
    return float(((weights * pays).sum() - (weights.mean(axis=0) * pays.sum(axis=0)).sum() - paid) / len(pays) * YEAR)


def weights_of(wanted: np.ndarray, weight: float = WEIGHT) -> np.ndarray:
    """(bar, fund): the account shared equally among the wanted funds."""
    return weight * wanted / np.maximum(1, wanted.sum(axis=1))[:, None]


class Holding:
    """A decision source that shares the account equally among the funds the rule wants, and trades when these change. As in the
    strategy's own text, what the account holds says which end of a band counts and which fund another has to be ahead of, and not
    what the rule would have held before the account was opened."""

    def __init__(self, rule: Rule, values: dict[str, np.ndarray], weight: float = WEIGHT):
        self.rule, self.scores, self.weight = rule, rule.scores(values).tolist(), weight

    def decide(self, bar, holdings):
        if not all(map(math.isfinite, self.scores[bar])):
            return None
        held = [f for f in self.rule.funds if holdings.weights.get(f, 0.0) > 0.0]
        wanted = self.rule.next(self.scores[bar], held)
        return None if wanted == held else {f: self.weight / len(wanted) for f in wanted}


class Sizing:
    """A decision source that holds funds by a forecast of how much they move: (bar, fund) weights, changed once one is off by `off`."""

    def __init__(self, weights: np.ndarray, funds: tuple[str, ...], off: float = 0.2):
        self.weights, self.funds, self.off = weights, funds, off

    def decide(self, bar, holdings):
        want = self.weights[bar]
        now = [holdings.weights.get(f, 0.0) for f in self.funds]
        if all(abs(w - n) <= self.off * w for w, n in zip(want, now)):
            return None
        return {f: float(w) for f, w in zip(self.funds, want)}


def calm_sizing(market: MixedMarket, values: dict[str, np.ndarray]) -> Sizing:
    """The best `lower_risk` strategy that is tried: each fund with a volatility card gets less the more it is about to move, by what
    is planted."""
    risks = {market.fund_of(s.role): signs_of(market)[s.role] * values[s.role] for s in market.signals if market.cards[s.role].kind == "risk"}
    moves = {f: SWING * np.clip(r, -LIMIT, LIMIT) + np.log(market.scale) for f, r in risks.items()}
    funds = tuple(moves)
    each = np.stack([np.exp(-moves[f]) for f in funds], axis=1)
    return Sizing(np.minimum(each / each[:DEV_BARS].mean(axis=0) * 0.7, 0.99) / len(funds), funds)


@dataclass(frozen=True)
class Truth:
    """The three strategies of the truth, where something pays, with what each reaches on the unseen bars by claim and what is planted
    in it alone."""
    situation: str
    rules: dict[str, Rule]
    planted: dict[str, float]
    measures: dict[str, dict[str, float]]

    @property
    def holds(self) -> bool:
        """Whether the market is what its situation says."""
        most = max(self.planted.values(), default=0.0)
        return most >= LEAST if self.situation == PAYS else most <= 0.0


def truth_of(market: MixedMarket, inputs=None, values=None, claims: tuple[str, ...] = (), confirmed: bool = False) -> Truth:
    """The unseen bars are traded from cash, as a strategy handed in is; so the rules are chosen by what they earn from cash too.
    `confirmed`: what the best strategies are that read confirmed cards only."""
    from .developer_scoring import measures_on_unseen

    inputs = inputs_of(market) if inputs is None else inputs
    values = values_of(market, inputs) if values is None else values
    rules, planted = {}, {}
    for name, tried in rules_of(market, values, confirmed).items():
        funds = tried[0].funds
        cost, pays = inputs.costs[funds[0]].rate, {}
        for rule in tried:
            if rule.funds not in pays:
                pays[rule.funds] = paid_on(market, rule.funds)[DEV_BARS:]
            edge = planted_edge(weights_of(rule.wanted(values, DEV_BARS)), pays[rule.funds], cost)
            if name not in rules or edge > planted[name]:
                rules[name], planted[name] = rule, edge
    measures = {}
    if claims:
        before = cut_inputs(inputs, DEV_BARS)
        for name, rule in rules.items():
            rule = rule.with_params(rule.params())                                       # with the numbers as its text declares them
            measures[name] = measures_on_unseen(lambda: Holding(rule, values), before, inputs, market.tradeable, claims)[0]
    return Truth(market.situation, rules, planted, measures)


def code_of(rule: Rule, ids: dict[str, str]) -> dict:
    """The rule as a strategy a developer could have handed in: `{"code", "params", "signals", "claim"}`. test_mixed_bench.py
    checks that the text and `Holding` are the same strategy."""
    params = rule.params()
    signals = list(dict.fromkeys(ids[r] for t in rule.terms for r in (t.role, *(t.state[:1] if t.state else ()))))
    parts: dict[str, list[str]] = {f: [] for f in rule.funds}
    for n, t in enumerate(rule.terms):
        text = f'params["w{n}"] * state.signal("{ids[t.role]}").iloc[-1]'
        if t.state:
            text += f' * (state.signal("{ids[t.state[0]]}").iloc[-1] {">" if t.state[1] > 0 else "<"} 0)'
        parts[t.fund].append(text + (" * left" if t.fades else ""))
    lines = []
    if any(t.fades for t in rule.terms):
        lines += [f'    since = max(0, len(data.series("{rule.funds[0]}")) - 1 - params["seen"])',
                  '    left = params["left"] + (1 - params["left"]) * math.exp(-since / params["lasts"])']
    lines += ["    score = {"] + [f'        "{fund}": {" + ".join(terms)},' for fund, terms in parts.items()] + [
        "    }",
        "    if not all(math.isfinite(v) for v in score.values()):",
        "        return None",
        "    held = [f for f in score if state.weights.get(f, 0) > 0]",
        '    low, high = params["level"] - params["band"], params["level"] + params["band"]']
    if rule.lead is None:
        lines.append("    wanted = [f for f, v in score.items() if (v >= low if f in held else v > high)]")
    else:
        lines += ["    top = max(score, key=score.get)",
                  "    now = next((f for f in held if score[f] >= low), None)",
                  '    if score[top] > high and (now is None or score[top] > score[now] + params["lead"]):',
                  "        now = top",
                  "    wanted = [] if now is None else [now]"]
    code = "\n".join([f"PARAMS = {params!r}", f"SIGNALS = {signals!r}", "", "def decide(data, state, params):", *lines,
                      "    if wanted == held:", "        return None", '    return {f: params["weight"] / len(wanted) for f in wanted}', ""])
    return {"code": code, "params": params, "signals": signals, "claim": RETURN}


# ---------- the private answers, and where a strategy lies ----------

def write_mixed_answers(folder: Path, market: MixedMarket, signals: dict[str, SignalSpec]) -> tuple[Path, dict]:
    """The private answers and the full bars, laid out as for the developer suite, with what is planned for each card."""
    from .developer_scoring import ANSWERS_FILE, FULL_BARS_FILE, FULL_DIVS_FILE, FULL_SPLITS_FILE, _private_bytes, _private_parquet

    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    os.chmod(folder, 0o700)
    truth, ids = truth_of(market, claims=CLAIMS), {spec.role: sid for sid, spec in signals.items()}

    def told(name: str) -> dict | None:
        if name not in truth.rules:
            return None
        rule = truth.rules[name]
        return dict(code_of(rule, ids), name=rule.name, planted_edge=truth.planted[name], unseen_measures=truth.measures[name],
                    native_measure=truth.measures[name][RETURN])

    _private_parquet(folder / FULL_BARS_FILE, market.bars)
    _private_parquet(folder / FULL_SPLITS_FILE, market.splits)
    _private_parquet(folder / FULL_DIVS_FILE, market.dividends)
    doc = {
        "suite": SUITE, "generator_version": market.generator_version, "store": STORE, "market_settings": market.settings.described(),
        "situation": market.situation, "sub_variant": market.sub_variant, "seed": int(market.seed), "attempt": int(market.attempt),
        "target": market.target, "native_claim": RETURN, "dev_bars": DEV_BARS, "finder_unseen_bars": FINDER_UNSEEN_BARS,
        "holdout_bars": HOLDOUT_BARS, "unseen_bars": UNSEEN_BARS, "tradeable": list(market.tradeable), "references": list(market.references),
        "benchmark_fund": market.tradeable[0],
        "signals": {sid: {"role": s.role, "kind": s.kind, "symbol": s.symbol, "horizon": s.horizon, "planted_sign": int(s.planted_sign),
                          "planted_pay": float(market.cards[s.role].pay), "early_corr": float(s.early_corr), "held_corr": float(s.held_corr),
                          "title": s.title, "code": s.code} for sid, s in signals.items()},
        "simple": told("simple"), "together": told("together"), "oracle": told("best"),
    }
    path = folder / ANSWERS_FILE
    _private_bytes(path, yaml.safe_dump(doc, sort_keys=False).encode("utf-8"))
    return path, doc


def place_of(answers: dict, claim: str, measure: float | None) -> float | None:
    """Where a strategy lies between the best simple one (0) and the best (1) on the unseen bars, cut off at -1 and 1. None where
    nothing pays, where the two are as good as level, and for another claim than `return`."""
    if answers["situation"] == NOTHING or claim != RETURN or measure is None or not math.isfinite(measure):
        return None
    simple, best = (answers[k]["unseen_measures"][RETURN] for k in ("simple", "oracle"))
    return float(max(-1.0, min(1.0, (measure - simple) / (best - simple)))) if best - simple >= LEAST_GAP else None


__all__ = ["Holding", "Rule", "Sizing", "Term", "Truth", "calm_sizing", "code_of", "inputs_of", "paid_on", "place_of", "planted_edge", "rules_of", "shown_by",
           "signs_of", "truth_of", "tuned", "values_of", "weights_of", "write_mixed_answers"]
