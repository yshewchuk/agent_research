"""The claim `falling_markets`: a strategy that earns while the market falls.

A decline is found once, from the benchmark fund and by one rule in the settings: a fall of at
least `min_fall` from a high, counted from that high to the low. It has ended once the fund is
back at the high or has risen by `rise_to_end` from the low. Finding highs and lows takes
hindsight. That is fair for judging, because no strategy is ever shown them.

Over the declines the strategy is compared with cash and with the fixed mix at its own average
holdings of the whole period, declines or not. A strategy that always holds the same fund is
that mix, so a fund that happened to rise earns it nothing. What it lost outside the declines is held
against what it earned inside. docs/evaluation.md, "The falling-markets claim", explains the choices.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .edge import bar_by_length, shortest_length, t_statistics

ROUNDING = 1e-9
SEARCH_SAMPLES, SEARCH_PRECISION = 200, 5       # each length searched means finding every decline again


def decline_days(market: np.ndarray, min_fall: float, rise_to_end: float) -> np.ndarray:
    """For each row of the benchmark fund's daily returns, the number of the decline each day belongs to:
    1 for the first, 2 for the second, 0 for a day outside any."""
    rows, days = market.shape
    price = np.concatenate([np.ones((rows, 1)), np.cumprod(1 + market, axis=1)], axis=1)
    high, low = np.ones(rows), np.ones(rows)                              # prices, and the closes they were at
    high_at, low_at = np.zeros(rows, int), np.zeros(rows, int)
    falling, count, out = np.zeros(rows, bool), np.zeros(rows, int), np.zeros((rows, days), np.int16)

    def close(which):
        for k in np.flatnonzero(which):
            count[k] += 1
            out[k, high_at[k]:low_at[k]] = count[k]

    for day in range(1, days + 1):
        p = price[:, day]
        fresh = (p >= high) | (falling & (p > low) & (p >= low * (1 + rise_to_end)))
        if (fresh & falling).any():
            close(fresh & falling)
        lower = fresh | (p < low)
        high, high_at = np.where(fresh, p, high), np.where(fresh, day, high_at)
        low, low_at = np.where(lower, p, low), np.where(lower, day, low_at)
        falling = ~fresh & (falling | (low <= high * (1 - min_fall)))
    close(falling)                                                        # one still under way at the end
    return out


def declines_from(market: np.ndarray, start: int, min_fall: float, rise_to_end: float) -> np.ndarray:
    """decline_days for the days from `start` on, found on the whole history, so that a decline is the same one wherever a
    strategy's measurement starts. One already under way at `start` counts from there if what is left of it is
    itself a fall of at least `min_fall`; otherwise its days belong to no decline."""
    whole = decline_days(market, min_fall, rise_to_end)
    out = whole[:, start:].copy()
    if start == 0 or not out.shape[1]:
        return out
    first = out[:, 0].copy()
    going = (first > 0) & (whole[:, start - 1] == first)
    left = np.prod(np.where(out == first[:, None], 1 + market[:, start:], 1.0), axis=1)
    small = going & (left > 1 - min_fall)
    out[small[:, None] & (out == first[:, None])] = 0
    before = np.where(going & ~small, first - 1, np.where(small, first, whole[:, :start].max(axis=1)))
    return np.where(out > 0, out - before[:, None], 0).astype(np.int16)


def _growth(returns) -> np.ndarray:
    return np.log1p(np.maximum(returns, -0.999))


def measure(strategy, mix, cash, declines, block: int) -> dict[str, np.ndarray]:
    """Every figure for each row of paired daily returns. Gains are log growth above cash, edges log growth
    above the fixed mix, over the days of the declines unless named otherwise."""
    s, b, c = map(_growth, (strategy, mix, cash))
    gain, edge, inside = s - c, s - b, declines > 0
    rows, most = len(declines), int(declines.max(initial=0))
    each = np.bincount((np.arange(rows)[:, None] * (most + 1) + declines).ravel(), gain.ravel(),
                       rows * (most + 1)).reshape(rows, most + 1)[:, 1:]
    count = declines.max(axis=1, initial=0).astype(float)
    earned = each.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(count > 0, (each > ROUNDING).sum(axis=1) / count, np.nan)
    return {"declines": count, "declines_beating_cash": share, "above_cash": earned, "above_cash_t": t_statistics(inside * gain, block),
            "beyond_mix": (inside * edge).sum(axis=1), "beyond_mix_t": t_statistics(inside * edge, block),
            "outside": gain.sum(axis=1) - earned, "days_in_declines": inside.mean(axis=1)}


def own_choice(above_cash, beyond_mix, limits: Mapping) -> np.ndarray:
    """Whether enough of the growth above cash in the declines is beyond the fixed mix."""
    return (above_cash > 0) & (beyond_mix >= limits["min_edge_share"] * above_cash - ROUNDING)


def passes(found: Mapping, bar: float, least: int, limits: Mapping) -> dict[str, np.ndarray]:
    """Each rule of the claim, for each row. A missing figure fails its rule."""
    return {"enough_declines": found["declines"] >= least,
            "beats_cash": found["declines_beating_cash"] >= limits["min_share"] - ROUNDING,
            "above_cash_t": found["above_cash_t"] >= bar,
            "own_choice": own_choice(found["above_cash"], found["beyond_mix"], limits),
            "beyond_mix_t": found["beyond_mix_t"] >= bar,
            "given_back": (found["above_cash"] > 0) & (-found["outside"] <= limits["max_given_back"] * found["above_cash"] + ROUNDING)}


NAMES = ("declines", "declines_beating_cash", "above_cash", "above_cash_t", "beyond_mix", "beyond_mix_t", "outside", "days_in_declines")


@dataclass(frozen=True)
class Declines:
    """One account over the declines of one stretch of bars, all daily returns."""
    strategy: np.ndarray
    mix: np.ndarray
    cash: np.ndarray
    market: np.ndarray           # the benchmark fund
    days: np.ndarray             # decline_days of it
    block: int
    settings: Mapping

    @cached_property
    def numbers(self) -> dict:
        if len(self.strategy) < 2:
            found = {}
        else:
            found = measure(self.strategy[None], self.mix[None], self.cash[None], self.days[None], self.block)
        values = {k: float(found[k][0]) if found else math.nan for k in NAMES}
        values["declines"] = int(values["declines"]) if found else 0
        return {k: v if math.isfinite(v) else None for k, v in values.items()} | {
            "returns": len(self.strategy), "block_bars": self.block}

    def each(self) -> list[tuple[int, int, float, float, float]]:
        """For each decline its first and last day, the benchmark fund's fall, and the account's log growth above cash and
        beyond the mix. The last two add up to `above_cash` and `beyond_mix`."""
        own, mix, cash = map(_growth, (self.strategy, self.mix, self.cash))
        found = (np.flatnonzero(self.days == number) for number in range(1, int(self.days.max(initial=0)) + 1))
        return [(int(d[0]), int(d[-1]), float(np.prod(1 + self.market[d]) - 1), float((own - cash)[d].sum()),
                 float((own - mix)[d].sum())) for d in found]

    def _least(self, holdout: bool) -> int:
        return self.settings["falling_markets"]["min_declines_in_test" if holdout else "min_declines"]

    def stands(self) -> bool:
        """Whether the claim still points the right way under stress: more than cash and than the mix in the
        declines, and no more than that given back outside them."""
        n, limits = self.numbers, self.settings["falling_markets"]
        return n["above_cash"] is not None and n["above_cash"] > 0 and n["beyond_mix"] > 0 and (
            -n["outside"] <= limits["max_given_back"] * n["above_cash"] + ROUNDING)

    @property
    def size(self) -> float:
        return -math.inf if self.numbers["beyond_mix"] is None else self.numbers["beyond_mix"]

    def rules(self, bar: float, holdout: bool = False) -> dict[str, dict]:
        limits, n, least = self.settings["falling_markets"], self.numbers, self._least(holdout)
        passed = passes({k: np.array(np.nan if n[k] is None else n[k]) for k in NAMES}, bar, least, limits)
        pick = {"enough_declines": ("declines", "days_in_declines"), "beats_cash": ("declines_beating_cash", "declines"),
                "above_cash_t": ("above_cash_t", "above_cash", "returns", "block_bars"), "own_choice": ("beyond_mix", "above_cash"),
                "beyond_mix_t": ("beyond_mix_t", "returns", "block_bars"), "given_back": ("outside", "above_cash")}
        words = {"enough_declines": f"at least {least} separate falls of {limits['min_fall']:.0%} or more in the benchmark fund",
                 "beats_cash": f"more than cash in at least {limits['min_share']:.0%} of them",
                 "above_cash_t": f"t-statistic of the growth above cash during them at least {bar:.4g}",
                 "own_choice": f"at least {limits['min_edge_share']:.0%} of that growth is beyond the fixed mix at its own average "
                               "holdings",
                 "beyond_mix_t": f"t-statistic of the growth beyond that mix during them at least {bar:.4g}",
                 "given_back": f"no more than {limits['max_given_back']:.0%} of the growth above cash during them lost outside them"}
        return {k: {"passed": bool(passed[k]), "rule": words[k], **{name: n[name] for name in pick[k]},
                    **({"bar": bar} if k.endswith("_t") else {})} for k in passed}

    def _resampled(self, length: int, samples: int, rng) -> np.ndarray:
        """Rows of days for tests of `length` bars. The unit is the decline with the stretch before it: whole ones are
        drawn at random and joined, from a random day of the first."""
        n, days = len(self.days), self.days
        last = np.flatnonzero((days > 0) & (np.append(days[1:], 0) != days)) + 1       # the day after each decline
        spans = [np.arange(a, b if b > a else b + n) % n for a, b in zip(np.roll(last, 1), last)]
        out = np.empty((samples, length), dtype=int)
        for row in out:
            part = spans[rng.integers(len(spans))]
            parts, have = [part[rng.integers(len(part)):]], 0
            have = len(parts[0])
            while have < length:
                parts.append(spans[rng.integers(len(spans))])
                have += len(parts[-1])
            row[:] = np.concatenate(parts)[:length]
        return out

    def _share_passing(self, length: int, bar: float, samples: int, chunk: int = 250) -> float:
        """The share of resampled tests, with part of the growth beyond the mix kept, that pass every rule. The declines
        are found again in each, so a test with too few of them does not pass. `own_choice` reads the growth before the
        cut: the cut is taken from what the strategy chose alone, so after it the rule would fail an account for how
        little is assumed to carry over and not for what it holds."""
        limits, inside = self.settings["falling_markets"], self.days > 0
        if not inside.any() or length < 2 * self.block:
            return 0.0
        cut = max(self.numbers["beyond_mix"], 0.0) * (1 - limits["carried_share"]) / inside.sum()
        strategy = np.where(inside, (1 + self.strategy) * math.exp(-cut) - 1, self.strategy)
        rng, hits = np.random.default_rng(self.settings["evidence"]["seed"]), 0
        for done in range(0, samples, chunk):
            rows = self._resampled(length, min(chunk, samples - done), rng)
            days = decline_days(self.market[rows], limits["min_fall"], limits["rise_to_end"])
            found = measure(strategy[rows], self.mix[rows], self.cash[rows], days, self.block)
            passed = passes(found, bar, self._least(True), limits)
            taken = cut * (inside[rows] & (days > 0)).sum(axis=1)
            passed["own_choice"] = own_choice(found["above_cash"] + taken, found["beyond_mix"] + taken, limits)
            hits += int(np.logical_and.reduce(list(passed.values())).sum())
        return hits / samples

    def evidence(self, holdout_bars: int, bar: float, discount: float = 0.0) -> dict:
        ev = self.settings["evidence"]
        share = self._share_passing(holdout_bars - 1, bar, ev["samples"])
        needed = None
        if share < ev["threshold"]:
            samples, limit = min(ev["samples"], SEARCH_SAMPLES), ev["max_holdout_bars"]
            by_length = bar_by_length(bar, discount, holdout_bars)
            needed = shortest_length(lambda bars: self._share_passing(bars - 1, by_length(bars), samples) >= ev["threshold"],
                                     start=min(holdout_bars + 1, limit), limit=limit, precision=SEARCH_PRECISION)
        return {"passed": share >= ev["threshold"], "share": share, "holdout_bars": holdout_bars, "bar": bar,
                "holdout_bars_needed": needed, "searched_up_to_bars": ev["max_holdout_bars"], "samples": ev["samples"],
                "block_bars": self.block}


def compare(strategy, mix, cash, market, block: int, settings: Mapping, days: np.ndarray | None = None) -> Declines:
    """Daily returns on the same bars, `market` being the benchmark fund's. `block` is the evaluation's own; the claim's is
    never shorter than `falling_markets.min_block_bars`."""
    limits = settings["falling_markets"]
    if days is None:
        days = decline_days(market[None], limits["min_fall"], limits["rise_to_end"])[0]
    return Declines(strategy, mix, cash, market, days, max(block, limits["min_block_bars"]), settings)
