"""The claim `steady_growth`: a strategy that beats cash year in, year out, more dependably than
its own fixed mix and than a plain mix of stocks and bonds.

Everything is measured on growth above cash, in months of 21 bars. A stretch is 12 months in a
row, and one starts every month. The figures are the share of stretches that beat cash, the worst
stretch, and the steadiness: the average yearly growth above cash over its yearly variation. The
share and the steadiness do not change when part of the account sits in cash, so holding
little earns nothing here. The worst stretch does change, so it is set beside the plain mix
brought to the strategy's own volatility.

Stretches overlap, so their count says little about certainty. The t-statistic is that of the
steadiness over each mix: the gain over its spread when the paired months are resampled in blocks.
docs/evaluation.md, "The steady-growth claim", explains the choices.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .edge import bar_by_length, resample_rows, shortest_length

MONTH, YEAR = 21, 12             # bars in a month, months in a stretch
ROUNDING = 1e-9
SEARCH_SAMPLES, SEARCH_PRECISION = 500, 20


def monthly(returns: np.ndarray, cash: np.ndarray) -> np.ndarray:
    """Log growth above cash in each whole month of each row, counted back from the last bar."""
    x = np.log1p(np.maximum(returns, -0.999)) - np.log1p(np.maximum(cash, -0.999))
    months = x.shape[-1] // MONTH
    x = x[..., x.shape[-1] - months * MONTH:]
    return x.reshape(*x.shape[:-1], months, MONTH).sum(axis=-1)


def stretches(months: np.ndarray) -> np.ndarray:
    """Log growth above cash over every 12 months in a row."""
    total = np.concatenate([np.zeros((*months.shape[:-1], 1)), np.cumsum(months, axis=-1)], axis=-1)
    return total[..., YEAR:] - total[..., :-YEAR]


def steadiness(months: np.ndarray) -> np.ndarray:
    """Yearly growth above cash over its yearly variation; 0 for an account that is only cash."""
    spread = months.std(axis=-1)
    return math.sqrt(YEAR) * np.divide(months.mean(axis=-1), spread, out=np.zeros_like(spread), where=spread > 1e-12)


def matched(plain: np.ndarray, strategy: np.ndarray, cash: np.ndarray) -> np.ndarray:
    """The plain mix's daily returns brought to the strategy's volatility above cash, up or down, against cash."""
    spread = (plain - cash).std(axis=-1, keepdims=True)
    size = np.divide((strategy - cash).std(axis=-1, keepdims=True), spread, out=np.zeros_like(spread), where=spread > 0)
    return size * plain + (1 - size) * cash


@dataclass(frozen=True)
class Months:
    """The strategy and what it is compared with, as growth above cash a month. Rows are allowed."""
    strategy: np.ndarray
    mix: np.ndarray              # the fixed mix at its own average holdings
    plain: np.ndarray            # the plain mix of stocks and bonds
    matched: np.ndarray          # the plain mix at the strategy's volatility
    block: int                   # months in a block

    def pick(self, rows) -> "Months":
        return Months(*(x[..., rows] for x in (self.strategy, self.mix, self.plain, self.matched)), self.block)

    def figures(self) -> dict[str, np.ndarray]:
        """Every figure for each row, but the t-statistics."""
        n = self.strategy.shape[-1]
        if n < 2 * YEAR:
            return {}
        own, mix, plain = (stretches(x) for x in (self.strategy, self.mix, self.plain))
        steady = [steadiness(x) for x in (self.strategy, self.mix, self.plain)]
        return {"share_beating_cash": (own > 0).mean(axis=-1), "mix_share_beating_cash": (mix > 0).mean(axis=-1),
                "plain_share_beating_cash": (plain > 0).mean(axis=-1),
                "worst_stretch": np.expm1(own.min(axis=-1)),
                "plain_worst_stretch": np.expm1(stretches(self.matched).min(axis=-1)),
                "steadiness": steady[0], "mix_steadiness": steady[1], "plain_steadiness": steady[2],
                "over_mix": steady[0] - steady[1], "over_plain": steady[0] - steady[2]}


def spreads(m: Months, samples: int, seed: int, length: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The spread of the gain in steadiness over each mix when the months are resampled in blocks."""
    n = m.strategy.shape[-1]
    rows = resample_rows(np.random.default_rng(seed), n, length or n, m.block, samples)
    own, mix, plain = (steadiness(x[..., rows]) for x in (m.strategy, m.mix, m.plain))
    return (own - mix).std(axis=-1), (own - plain).std(axis=-1)


def with_t(found: dict, spread) -> dict:
    """The figures with the t-statistics of the two gains. No spread means nothing to compare."""
    out = dict(found)
    for name, size in zip(("over_mix", "over_plain"), spread):
        gain = np.asarray(found[name], dtype=float)
        out[f"{name}_t"] = np.divide(gain, size, out=np.full(gain.shape, np.nan), where=np.asarray(size) > 1e-9)
    return out


def measure(m: Months, settings: Mapping) -> dict[str, np.ndarray]:
    found = m.figures()
    return with_t(found, spreads(m, settings["steady_growth"]["samples"], settings["evidence"]["seed"])) if found else {}


def passes(found: Mapping, bar: float, limits: Mapping) -> dict[str, np.ndarray]:
    """Each rule of the claim, for each row. A missing figure fails its rule."""
    gain = np.minimum(found["over_mix"], found["over_plain"])
    share = found["share_beating_cash"]
    return {"beats_cash": (share >= limits["min_share"] - ROUNDING) & (share >= np.maximum(
                found["mix_share_beating_cash"], found["plain_share_beating_cash"]) - ROUNDING),
            "steadier": gain >= limits["min_gain"] - ROUNDING,
            "steadier_t": (found["over_mix_t"] >= bar) & (found["over_plain_t"] >= bar),
            "worst_stretch": found["worst_stretch"] >= found["plain_worst_stretch"] - ROUNDING}


NAMES = ("share_beating_cash", "mix_share_beating_cash", "plain_share_beating_cash", "worst_stretch",
         "plain_worst_stretch", "steadiness", "mix_steadiness", "plain_steadiness", "over_mix", "over_plain",
         "over_mix_t", "over_plain_t")


@dataclass(frozen=True)
class Steady:
    """One account's figures and rules."""
    months: Months
    settings: Mapping

    @cached_property
    def numbers(self) -> dict:
        found = measure(self.months, self.settings)
        values = {k: float(found[k]) if k in found else math.nan for k in NAMES}
        return {k: v if math.isfinite(v) else None for k, v in values.items()} | {
            "months": int(self.months.strategy.shape[-1]), "block_months": self.months.block}

    def stands(self) -> bool:
        """Whether the claim still points the right way under stress: steadier than both mixes."""
        n = self.numbers
        return n["over_mix"] is not None and n["over_mix"] > 0 and n["over_plain"] > 0

    @property
    def size(self) -> float:
        n = self.numbers
        return -math.inf if n["over_mix"] is None else min(n["over_mix"], n["over_plain"])

    def rules(self, bar: float) -> dict[str, dict]:
        limits, n = self.settings["steady_growth"], self.numbers
        passed = passes({k: np.array(np.nan if n[k] is None else n[k]) for k in NAMES}, bar, limits)
        pick = {"beats_cash": NAMES[:3], "steadier": NAMES[5:10], "steadier_t": ("over_mix_t", "over_plain_t", "months", "block_months"),
                "worst_stretch": NAMES[3:5]}
        words = {"beats_cash": f"at least {limits['min_share']:.0%} of 12-month stretches beat cash, and no smaller a share than "
                               "of the fixed mix's or the plain mix's",
                 "steadier": f"yearly growth above cash over its variation at least {limits['min_gain']:g} higher than either mix's",
                 "steadier_t": f"t-statistic of that gain at least {bar:.4g} against each mix",
                 "worst_stretch": "worst 12-month stretch no worse than the plain mix's at the same volatility"}
        return {k: {"passed": bool(passed[k]), "rule": words[k], **{name: n[name] for name in pick[k]},
                    **({"bar": bar} if k == "steadier_t" else {})} for k in passed}

    def _share_passing(self, length: int, bar: float, samples: int) -> float:
        """The share of resampled tests of `length` months, with part of the growth over the fixed mix kept, that
        pass every rule. The spread of the resampled tests themselves gives each its t-statistic."""
        m, n = self.months, self.months.strategy.shape[-1]
        if n < 2 * YEAR or length < 2 * YEAR:
            return 0.0
        gain = float((m.strategy - m.mix).mean())
        kept = m.strategy - max(gain, 0.0) * (1 - self.settings["steady_growth"]["carried_share"])
        cut = Months(kept, m.mix, m.plain, m.matched, m.block)
        rows = resample_rows(np.random.default_rng(self.settings["evidence"]["seed"]), n, length, m.block, samples)
        found = cut.pick(rows).figures()
        found = with_t(found, [np.full(samples, found[name].std()) for name in ("over_mix", "over_plain")])
        return float(np.logical_and.reduce(list(passes(found, bar, self.settings["steady_growth"]).values())).mean())

    def evidence(self, holdout_bars: int, bar: float, discount: float = 0.0) -> dict:
        ev = self.settings["evidence"]
        share = self._share_passing((holdout_bars - 1) // MONTH, bar, ev["samples"])
        needed = None
        if share < ev["threshold"]:
            samples, limit = min(ev["samples"], SEARCH_SAMPLES), ev["max_holdout_bars"]
            by_length = bar_by_length(bar, discount, holdout_bars)
            needed = shortest_length(
                lambda bars: self._share_passing((bars - 1) // MONTH, by_length(bars), samples) >= ev["threshold"],
                start=min(holdout_bars + 1, limit), limit=limit, precision=SEARCH_PRECISION)
        return {"passed": share >= ev["threshold"], "share": share, "holdout_bars": holdout_bars, "bar": bar,
                "holdout_bars_needed": needed, "searched_up_to_bars": ev["max_holdout_bars"], "samples": ev["samples"],
                "block_bars": self.months.block * MONTH}


def compare(strategy, mix, plain, cash, block: int, settings: Mapping) -> Steady:
    """Daily returns on the same bars. `block` is the evaluation's own, in bars; the claim's is never
    shorter than `steady_growth.min_block_bars`."""
    months = [monthly(x, cash) for x in (strategy, mix, plain, matched(plain, strategy, cash))]
    return Steady(Months(*months, math.ceil(max(block, settings["steady_growth"]["min_block_bars"]) / MONTH)), settings)
