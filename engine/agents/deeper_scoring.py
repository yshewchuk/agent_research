"""The truth about the markets of `--suite developer-deep`, and the private answers.

For each market two strategies are worked out on the unseen bars, after costs, by one who knows what is planted:

- **the best simple one**: one real card, one threshold, with or without a band around it, no exit rule;
- **the best one that uses the structure** the situation is about: the real cards together, the signal with a stop, or
  the signal inside its state. In a twin the same rules are tried on what the twin has instead.

A market is used when the second beats the first by `CLEAR` a year and by a quarter of itself, or in a twin does not
beat it, and the better of the two earns at least `LEAST`. The settings of both are chosen by what is planted, not by
the prices, so neither is the luckiest of many; what they then earn is measured by the simulator as any strategy is.

The score is the present developer suite's: the share of what the better one earns over its fixed mix. Beside it stands
`place`, where a strategy lies between the best simple one (0) and the best with the structure (1). A twin has no place:
there the best simple strategy is the best, and the score already says how near it a strategy came.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import yaml

from ..gates.claims import CLAIMS, RETURN
from ..gates.core import cut_inputs
from .deeper_market import (DEV_BARS, EXITS, FINDER_BARS, FINDER_UNSEEN_BARS, HOLDOUT_BARS, MANY, PAIRS, STORE, SUITE, TWIN,
                            UNSEEN_BARS, DeeperMarket, SignalSpec)

WEIGHT = 0.95
LEVELS, BANDS = (-0.5, -0.25, 0.0, 0.25, 0.5), (0.0, 0.25)
STOPS = (0.015, 0.02, 0.03, 0.04)
CLEAR = 0.02                 # a year: how much more the structure has to earn than the best simple strategy
CLEAR_SHARE = 0.75           # and the simple one at most this share of it
LEAST = 0.02                 # a year: what the better of the two has to earn
YEAR = 252
RISK_ROLE = "real_risk"


@dataclass(frozen=True)
class Rule:
    """A strategy that holds the fund at a fixed weight while its score, a weighted sum of cards, is high."""
    name: str
    simple: bool
    weights: dict[str, float]    # role of a card: its weight in the score, signed
    level: float = 0.0
    band: float = 0.0
    stop: float | None = None    # out for the rest of a spell once a close lies this far below its first
    state: tuple[str, float, bool] | None = None      # (the state card's role, the side that counts, whether to turn round outside it)

    def params(self) -> dict[str, float]:
        """The numbers it declares when it is handed in."""
        out = {"weight": WEIGHT, "level": round(float(self.level), 6)}
        if self.band:
            out["band"] = round(float(self.band), 6)
        out |= {f"w{n}": round(float(w), 6) for n, w in enumerate(self.weights.values())}
        if self.state:
            out["side"] = self.state[1]
        if self.stop:
            out["stop"] = self.stop
        return out

    def with_params(self, params: dict[str, float]) -> "Rule":
        state = (self.state[0], params["side"], self.state[2]) if self.state else None
        return replace(self, weights={r: params[f"w{n}"] for n, r in enumerate(self.weights)}, level=params["level"],
                       band=params.get("band", 0.0), stop=params.get("stop"), state=state)

    def score(self, values: dict[str, np.ndarray]) -> np.ndarray:
        """From what each card's code gives."""
        score = sum(w * values[r] for r, w in self.weights.items())
        if self.state:
            role, side, turn = self.state
            score = np.where(side * values[role] > 0, score, -score if turn else self.level)
        return score

    def sides(self, values: dict[str, np.ndarray], close: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The bars on which it wants the fund while it holds none, and those on which it does while it holds it. Only a band
        makes them differ. A stop looks back at the closes of the whole spell."""
        score = self.score(values)
        if self.band and self.stop:
            raise ValueError("a rule has a band or a stop, not both")
        if self.band:
            return score > self.level + self.band, ~(score < self.level - self.band)
        on = stopped(score > self.level, close, self.stop) if self.stop else score > self.level
        return on, on

    def wanted(self, values: dict[str, np.ndarray], close: np.ndarray, start: int = 0) -> np.ndarray:
        """The bars from `start` on on which it wants the fund, when it holds none before the first of them."""
        return held(self.score(values)[start:], self.level, self.band) if self.band else self.sides(values, close)[0][start:]


def values_of(market: DeeperMarket, inputs) -> dict[str, np.ndarray]:
    """What each card's code gives on all bars, by role."""
    from .developer_scoring import _eval_signal_in_process
    return {s.role: _eval_signal_in_process(s.code, inputs.market) for s in market.signals}


def inputs_of(market: DeeperMarket):
    from .developer_scoring import full_sim_inputs
    return full_sim_inputs(market.bars, market.splits, market.dividends, market.tradeable, market.references)


def held(score: np.ndarray, level: float = 0.0, band: float = 0.0) -> np.ndarray:
    """The bars on which a rule wants the fund that starts with none: from the score passing level + band until it falls below level - band."""
    if not band:
        return score > level
    above, below = score > level + band, score < level - band
    last = np.maximum.accumulate(np.where(above | below, np.arange(len(score)), -1))
    return np.where(last >= 0, above[np.maximum(last, 0)], False)


def stopped(wanted: np.ndarray, close: np.ndarray, stop: float) -> np.ndarray:
    """`wanted`, but out for the rest of a spell once a close lies more than `stop` below the spell's first."""
    out, first, over = np.zeros(len(wanted), dtype=bool), 0.0, False
    for t in range(len(wanted)):
        if wanted[t]:
            if t == 0 or not wanted[t - 1]:
                first, over = close[t], False
            over = over or close[t] < first * (1.0 - stop)
            out[t] = not over
    return out


def signs_of(market: DeeperMarket) -> dict[str, int]:
    """+1 or -1 by role: the way each card says its values go with the outcome."""
    return {s.role: 1 if s.early_corr >= 0 else -1 for s in market.signals}


def _slot(role: str) -> int:
    return int(role.rsplit("_", 1)[1])


def shown_by(card: SignalSpec) -> float:
    """How strongly a card says its signal goes with the outcome, over all the bars it was measured on."""
    return abs((card.early_corr * FINDER_BARS + card.held_corr * FINDER_UNSEEN_BARS) / DEV_BARS)


def return_cards(market: DeeperMarket) -> list[SignalSpec]:
    """The confirmed return cards, real and lucky."""
    return [s for s in market.signals if s.kind == "forward_return" and not s.role.startswith("unconfirmed")]


def rules_of(market: DeeperMarket, values: dict[str, np.ndarray]) -> list[Rule]:
    """Every rule that is tried. A simple one reads one real card, by the direction its card gives."""
    signs = signs_of(market)
    out = [Rule(role, True, {role: signs[role]}, level, band) for role in market.real for level in LEVELS for band in BANDS]
    if market.structure == MANY:
        shown = {s.role: shown_by(s) for s in return_cards(market)}
        mixes = {"all cards alike": dict.fromkeys(shown, 1.0),
                 "all cards by their figures": {r: v / max(shown.values()) for r, v in shown.items()}}
        if market.situation == MANY:
            real, share = {_slot(r) for r in market.real}, 1.0 / (1.0 + market.settings.overlap)
            mixes["the real cards"] = {r: share if any(_slot(r) in p and set(p) <= real for p in PAIRS) else 1.0 for r in market.real}
        for name, mix in mixes.items():
            mix = {r: w * signs[r] for r, w in mix.items()}
            spread = float(np.std(sum(w * values[r] for r, w in mix.items())[:DEV_BARS]))
            out += [Rule(name, False, mix, level * spread, band * spread) for level in (-0.25, 0.0, 0.25) for band in BANDS]
        return out
    main = market.real[-1]
    only = {main: signs[main]}
    if market.structure == EXITS:
        return out + [Rule("the signal with a stop", False, only, stop=stop) for stop in STOPS]
    return out + [Rule("the signal and its state" if turn else "the signal inside its state", False, only, state=(RISK_ROLE, side, turn))
                  for side in (1.0, -1.0) for turn in (False, True)]


def planted_edge(wanted: np.ndarray, pays: np.ndarray, cost: float) -> float:
    """What a rule earns in a year over its fixed mix from what is planted alone, after costs: its result without the luck of
    the prices. The settings are chosen by it, so the best simple rule is not the luckiest of many."""
    weights = WEIGHT * wanted
    paid = np.abs(np.diff(np.r_[0.0, weights])).sum() * cost
    return float(((weights * pays).sum() - weights.mean() * pays.sum() - paid) / len(pays) * YEAR)


class Holding:
    """A decision source that holds the fund when the rule wants it. As in the strategy's own text, what the account holds says which
    end of a band counts, and not what the rule would have held before the account was opened."""

    def __init__(self, rule: Rule, values: dict[str, np.ndarray], close: np.ndarray, target: str, weight: float = WEIGHT):
        self.enter, self.stay = rule.sides(values, close)
        self.target, self.weight = target, weight

    def decide(self, bar, holdings):
        now = holdings.weights.get(self.target, 0.0) > 0.0
        if (self.stay if now else self.enter)[bar] == now:
            return None
        return {} if now else {self.target: self.weight}


def code_of(rule: Rule, target: str, ids: dict[str, str]) -> dict:
    """The rule as a strategy a developer could have handed in: `{"code", "params", "signals", "claim"}`. test_deeper_bench.py
    checks that the text and `Holding` are the same strategy."""
    params, signals = rule.params(), [ids[r] for r in rule.weights]
    if rule.state:
        signals.append(ids[rule.state[0]])
    if rule.stop:
        if len(signals) > 1:
            raise ValueError("a stop is written out for a rule of one card only")
        only = signals[0]
        lines = [
            f'    values = params["w0"] * state.signal("{only}")',
            '    on = (values > params["level"]).to_numpy()',
            "    if not on.any() or not on[-1]:",
            "        wanted = False",
            "    else:",
            "        off = np.flatnonzero(~on)",
            '        first = off[-1] + 1 if len(off) else 0',
            f'        path = data.series("{target}").to_numpy()[first:]',
            '        wanted = path.min() >= path[0] * (1 - params["stop"])',
        ]
    else:
        total = " + ".join(f'params["w{n}"] * state.signal("{ids[r]}").iloc[-1]' for n, r in enumerate(rule.weights))
        lines = [f"    score = {total}", "    if not math.isfinite(score):", "        return None"]
        if rule.state:
            outside = "-score" if rule.state[2] else 'params["level"]'
            lines += [f'    if params["side"] * state.signal("{signals[-1]}").iloc[-1] <= 0:', f"        score = {outside}"]
        if rule.band:
            lines.append('    wanted = score >= params["level"] - params["band"] if held else score > params["level"] + params["band"]')
        else:
            lines.append('    wanted = score > params["level"]')
    code = "\n".join([f"PARAMS = {params!r}", f"SIGNALS = {signals!r}", "", "def decide(data, state, params):",
                      f'    held = state.weights.get("{target}", 0) > 0', *lines, "    if wanted == held:", "        return None",
                      f'    return {{"{target}": params["weight"]}} if wanted else {{}}', ""])
    return {"code": code, "params": params, "signals": signals, "claim": RETURN}


# ---------- the proof ----------

@dataclass(frozen=True)
class Truth:
    """The best simple rule and the best with the structure, with what each reaches on the unseen bars by claim."""
    simple: Rule
    deep: Rule
    simple_measures: dict[str, float]
    deep_measures: dict[str, float]
    twin: bool

    @property
    def best(self) -> tuple[Rule, dict[str, float]]:
        return (self.simple, self.simple_measures) if self.twin else (self.deep, self.deep_measures)

    @property
    def holds(self) -> bool:
        """Whether the market shows what its situation is about."""
        simple, deep = self.simple_measures[RETURN], self.deep_measures[RETURN]
        if self.twin:
            return simple >= LEAST and deep <= simple
        return deep >= LEAST and deep - simple >= CLEAR and simple <= CLEAR_SHARE * deep


def truth_of(market: DeeperMarket, inputs=None, claims: tuple[str, ...] = (RETURN,)) -> Truth:
    """The unseen bars are traded from cash, as a strategy handed in is; so the rules are chosen by what they earn from cash too."""
    from .developer_scoring import measures_on_unseen

    inputs = inputs_of(market) if inputs is None else inputs
    before, values, close = cut_inputs(inputs, DEV_BARS), values_of(market, inputs), inputs.market.column(market.target, "close")
    best: dict[bool, tuple[float, Rule]] = {}
    for rule in rules_of(market, values):
        edge = planted_edge(rule.wanted(values, close, DEV_BARS), market.pays[DEV_BARS:], inputs.costs[market.target].rate)
        if rule.simple not in best or edge > best[rule.simple][0]:
            best[rule.simple] = edge, rule
    found = {simple: measures_on_unseen(lambda rule=rule: Holding(rule, values, close, market.target), before, inputs, market.tradeable, claims)[0]
             for simple, (_, rule) in best.items()}
    return Truth(best[True][1], best[False][1], found[True], found[False], market.twin)


# ---------- the private answers, and where a strategy lies ----------

def write_deeper_answers(folder: Path, market: DeeperMarket, signals: dict[str, SignalSpec]) -> tuple[Path, dict]:
    """The private answers and the full bars, laid out as for the developer suite, with both strategies of the truth."""
    from .developer_scoring import ANSWERS_FILE, FULL_BARS_FILE, FULL_DIVS_FILE, FULL_SPLITS_FILE, _private_bytes, _private_parquet

    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    os.chmod(folder, 0o700)
    truth, ids = truth_of(market, claims=CLAIMS), {spec.role: sid for sid, spec in signals.items()}

    def told(rule: Rule, measures: dict[str, float]) -> dict:
        return dict(code_of(rule, market.target, ids), name=rule.name, unseen_measures=measures)

    _private_parquet(folder / FULL_BARS_FILE, market.bars)
    _private_parquet(folder / FULL_SPLITS_FILE, market.splits)
    _private_parquet(folder / FULL_DIVS_FILE, market.dividends)
    doc = {
        "suite": SUITE, "generator_version": market.generator_version, "store": STORE, "market_settings": market.settings.described(),
        "situation": market.situation, "sub_variant": market.sub_variant, "seed": int(market.seed), "attempt": int(market.attempt),
        "redraw": int(market.redraw), "target": market.target, "native_claim": RETURN, "dev_bars": DEV_BARS,
        "finder_unseen_bars": FINDER_UNSEEN_BARS, "holdout_bars": HOLDOUT_BARS, "unseen_bars": UNSEEN_BARS,
        "tradeable": list(market.tradeable), "references": list(market.references), "benchmark_fund": market.tradeable[0],
        "signals": {sid: {"role": s.role, "kind": s.kind, "symbol": s.symbol, "horizon": s.horizon,
                          "planted_sign": int(s.planted_sign), "early_corr": float(s.early_corr),
                          "held_corr": float(s.held_corr), "title": s.title, "code": s.code} for sid, s in signals.items()},
        "simple": told(truth.simple, truth.simple_measures), "with_structure": told(truth.deep, truth.deep_measures),
        "oracle": dict(told(*truth.best), native_measure=truth.best[1][RETURN]),
    }
    path = folder / ANSWERS_FILE
    _private_bytes(path, yaml.safe_dump(doc, sort_keys=False).encode("utf-8"))
    return path, doc


def place_of(answers: dict, claim: str, measure: float | None) -> float | None:
    """Where a strategy lies between the best simple one (0) and the best with the structure (1) on the unseen bars, cut off
    at -1 and 1. None in a twin, where the structure is worth nothing, and for another claim than `return`."""
    if answers["situation"] in TWIN.values() or claim != RETURN or measure is None or not math.isfinite(measure):
        return None
    simple, deep = (answers[k]["unseen_measures"][RETURN] for k in ("simple", "with_structure"))
    return float(max(-1.0, min(1.0, (measure - simple) / (deep - simple))))


__all__ = ["Holding", "Rule", "Truth", "code_of", "held", "inputs_of", "place_of", "planted_edge", "return_cards", "rules_of", "shown_by",
           "signs_of", "stopped", "truth_of", "values_of", "write_deeper_answers"]
