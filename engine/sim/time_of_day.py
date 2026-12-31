"""The frictionless comparison for a five-minute account.

Trading happens at opens. The previous holdings earn the gap to the next open
(including overnight), then the new holdings earn the move from open to close.
Averaging closing weights against that same bar's return would use the price
move to choose exposure and credit an exit with a move it missed.

The developer's backtest and the evaluator's gates both compare with it. The final test
holds the average sizes of development, fixed before it starts (`Sizes`).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .accounting import Inputs, Simulation, simulate
from .decisions import Holdings
from .schedule import MAX_OPEN_OFFSET
from .stats import performance_frame, summarize

_WIDTH = MAX_OPEN_OFFSET + 1          # a slot is the length of the session times this, plus the bars since its open
_SLOTS = _WIDTH * _WIDTH
_DAY = 24 * 60 // 5                   # five-minute bars from one open to the next; a weekend counts as one night


@dataclass(frozen=True)
class Sizes:
    """Average sizes by time of day, for sessions of each length apart: per fund, the weight held inside
    each bar of the session (`inside`) and the weight carried from its close to the next open (`carried`).
    A length of session that never occurred has none, which counts as cash."""
    inside: dict[str, np.ndarray]
    carried: dict[str, np.ndarray]

    def as_dict(self) -> dict:
        """{session length: {"inside": {fund: [a weight for each bar]}, "carried": ...}}, as a record holds it."""
        out: dict = {}
        for name in ("inside", "carried"):
            for fund, table in getattr(self, name).items():
                for length in np.unique(np.flatnonzero(table) // _WIDTH).tolist():
                    row = table[length * _WIDTH + 1:length * _WIDTH + length + 1]
                    out.setdefault(str(length), {"inside": {}, "carried": {}})[name][fund] = row.tolist()
        return out

    @classmethod
    def from_dict(cls, found: Mapping) -> Sizes:
        parts: dict = {"inside": {}, "carried": {}}
        for length, by_name in found.items():
            first = int(length) * _WIDTH + 1
            for name, funds in by_name.items():
                for fund, row in funds.items():
                    table = parts[name].setdefault(fund, np.zeros(_SLOTS))
                    table[first:first + len(row)] = row
        funds = parts["inside"].keys() | parts["carried"].keys()
        return cls(*({fund: parts[name].get(fund, np.zeros(_SLOTS)) for fund in sorted(funds)} for name in ("inside", "carried")))

    @property
    def over_night(self) -> bool:
        """Whether anything is carried from a close to the next open."""
        slots = np.arange(_SLOTS)
        return any(bool(table[slots // _WIDTH == slots % _WIDTH].any()) for table in self.carried.values())

    def spread(self, night: bool = False) -> Sizes:
        """The same average holding in one size all day, for sessions of each length apart: the average over the session's bars,
        held from its open to its close, with what is carried over night as it is. With `night`, the average over the 24 hours from
        the open to the next one, held through the session and the night."""
        inside, carried = ({fund: np.zeros(_SLOTS) for fund in self.inside} for _ in range(2))
        for fund in self.inside:
            for length in np.unique(np.flatnonzero(self.inside[fund] + self.carried[fund]) // _WIDTH).tolist():
                bars, close = slice(length * _WIDTH + 1, length * _WIDTH + length + 1), length * _WIDTH + length
                size, over = self.inside[fund][bars].mean(), self.carried[fund][close]
                if night:
                    size = over = (length * size + (_DAY - length) * over) / _DAY
                inside[fund][bars] = carried[fund][bars] = size
                carried[fund][close] = over
        return Sizes(inside, carried)

    def weight_beyond(self, inputs: Inputs, run: Simulation) -> float:
        """The average weight at the closes of bars that `run` held where a mix of these sizes has only cash: in a fund, or
        on sessions of a length, that they hold nothing for at any time of day."""
        clock, span = inputs.market.clock, slice(run.start, run.start + len(run.equity))
        length = (clock["since_open"] + clock["to_close"])[span]
        beyond = 0.0
        for fund, weights in run.weights.items():
            tables = [table[fund] for table in (self.inside, self.carried) if fund in table]
            known = np.unique([slot // _WIDTH for table in tables for slot in np.flatnonzero(table)])
            beyond += float(np.where(np.isin(length, known), 0.0, weights.to_numpy()).mean())
        return beyond


@dataclass
class Comparison:
    returns: np.ndarray
    stats: dict
    holding_sessions: int
    frame: pd.DataFrame          # the mix's sessions, as `performance_frame` gives an account's
    sizes: Sizes


def session_returns(run: Simulation) -> np.ndarray:
    equity = np.r_[run.starting_cash, run.session_equity.to_numpy()]
    return np.divide(np.diff(equity), equity[:-1], out=np.zeros(len(equity) - 1), where=equity[:-1] > 0)


def _mean_by_slot(values, slots):
    counts = np.bincount(slots, minlength=_SLOTS)
    return np.bincount(slots, weights=values, minlength=_SLOTS) / np.maximum(counts, 1)


def _longest_holding(shares, sessions):
    """Count every session touched, including the gap up to the sale. A partial sale
    does not break a stretch of exposure. An open position ends at the last mark."""
    changes = np.diff(np.r_[0, shares > 0, 0])
    bought = np.flatnonzero(changes == 1)
    sold = np.minimum(np.flatnonzero(changes == -1), len(sessions) - 1)
    return int(np.max(sessions[sold] - sessions[bought] + 1, initial=0))


def _average_sizes(run: Simulation, prices: Mapping, held: list[str], slots: np.ndarray) -> Sizes:
    """The starting weight of each interval averaged over all its occurrences, including zeros."""
    # Post-fill equity at the open, before the return whose exposure we want.
    at_open = run.cash.to_numpy().copy()
    values = {fund: run.shares[fund].to_numpy() * prices[fund][0] for fund in held}
    for value in values.values():
        at_open += value
    inside, carried = {}, {}
    for fund, value in values.items():
        weight = np.divide(value, at_open, out=np.zeros_like(value), where=at_open > 0)
        # Measurement starts at the first bar *end*. There is no preceding
        # open in the comparison, even if this is a mid-session start.
        inside[fund] = _mean_by_slot(weight[1:], slots[1:])
        carried[fund] = _mean_by_slot(run.weights[fund].to_numpy()[:-1], slots[:-1])
    return Sizes(inside, carried)


def _slots(inputs: Inputs, run: Simulation) -> tuple[slice, np.ndarray, np.ndarray, np.ndarray]:
    """The run's bars, the bars since each one's open, its slot, and the first bar of each session."""
    m = inputs.market
    span = slice(run.start, run.start + len(run.equity))
    since = m.clock["since_open"][span]
    slots = (since + m.clock["to_close"][span]) * _WIDTH + since
    return span, since, slots, np.r_[0, np.flatnonzero(np.diff(m.clock["session"][span])) + 1]


def _prices(inputs: Inputs, span: slice, funds) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    prices = {}
    for fund in funds:
        # Missing quotes retain the same mark as the account. Events are already
        # placed at the first observed price, even if the session opens with a gap.
        close = pd.Series(inputs.market.column(fund, "raw_close")).ffill().to_numpy()[span]
        opening = inputs.market.column(fund, "raw_open")[span]
        prices[fund] = np.where(np.isfinite(opening), opening, close), close
    return prices


def _moves(inputs: Inputs, span: slice, prices: Mapping, sizes: Sizes, slots: np.ndarray, cash: np.ndarray):
    """For each fund of the mix: its size inside each bar and the move from open to close, and, for every bar but the
    first, its size over the gap before it and what that gap paid beyond cash."""
    for fund, (opening, close) in prices.items():
        profile = np.r_[0.0, sizes.inside[fund][slots[1:]]]
        prior = sizes.carried[fund][slots[:-1]]
        paid = np.nan_to_num(inputs.market.column(fund, "dividend")[span][1:])
        proceeds = opening[1:] + paid
        for bar, splits in inputs.splits.items():
            if span.start < bar < span.stop and fund in splits:
                proceeds[bar - span.start - 1] *= float(splits[fund])
        yield fund, profile, np.nan_to_num(close / opening - 1), prior, np.nan_to_num(proceeds / close[:-1] - 1 - cash[1:])


def time_of_day(inputs: Inputs, run: Simulation, sizes: Sizes | None = None) -> Comparison:
    """The mix that holds the run's own average weight in each fund at each time of day, or `sizes` when
    they were fixed before. Full and short sessions have separate averages. Use the previous close's slot
    for a gap, so an overnight weight belongs to the session the position was carried out of. No gap
    precedes the measured start.
    """
    span, since, slots, starts = _slots(inputs, run)
    sessions = np.cumsum(since == 1)
    cash = run.cash_returns.to_numpy()
    gap = cash.copy()
    inside = np.zeros(len(slots))
    invested = np.zeros(len(slots))
    held = [fund for fund in run.shares if run.shares[fund].to_numpy().any()]
    prices = _prices(inputs, span, held if sizes is None else sizes.inside)
    sizes = sizes or _average_sizes(run, prices, held, slots)

    for _fund, profile, move, prior, beyond in _moves(inputs, span, prices, sizes, slots, cash):
        invested += profile
        inside += profile * move
        gap[1:] += prior * beyond

    returns = np.multiply.reduceat((1 + gap) * (1 + inside), starts) - 1
    frame = performance_frame(run)
    frame["equity"] = run.starting_cash * np.cumprod(1 + returns)
    frame["invested"] = np.add.reduceat(invested, starts) / frame.bar_count
    # The synthetic mix has no execution ledger. Use the session statistics
    # without attributing the strategy's orders or turnover to the mix.
    figures = summarize(frame)
    shown = ("total_return", "annualised_return", "annualised_volatility", "sharpe",
             "max_drawdown", "average_invested", "sessions")
    holding = max((_longest_holding(run.shares[fund].to_numpy(), sessions) for fund in held), default=0)
    return Comparison(returns, {**{k: figures[k] for k in shown}, "cost": 0.0}, holding, frame, sizes)


def parts_of_mix(inputs: Inputs, run: Simulation, mix: Comparison) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Each fund's part of the session returns of `mix`, the comparison of `run`, and the part of its idle cash. They add up
    to `mix.returns`: a gap or a bar counts for what the mix had grown to by then since the session before."""
    span, _since, slots, starts = _slots(inputs, run)
    cash = run.cash_returns.to_numpy()
    moves = list(_moves(inputs, span, _prices(inputs, span, mix.sizes.inside), mix.sizes, slots, cash))
    gap, inside, idle = cash.copy(), np.zeros(len(slots)), cash.copy()
    for _fund, profile, move, prior, beyond in moves:
        inside += profile * move
        gap[1:] += prior * beyond
        idle[1:] -= prior * cash[1:]
    before = np.r_[1.0, np.cumprod((1 + gap) * (1 + inside))[:-1]]
    before /= np.repeat(before[starts], np.diff(np.r_[starts, len(slots)]))
    parts = {}
    for fund, profile, move, prior, beyond in moves:
        earned = before * (1 + gap) * profile * move
        earned[1:] += before[1:] * prior * (beyond + cash[1:])
        parts[fund] = np.add.reduceat(earned, starts)
    return parts, np.add.reduceat(before * idle, starts)


def buy_hold(inputs, fund, start, **options):
    """Request the fund at the first measured decision, retrying until filled.
    Use a trusted source which needs no price history of its own."""
    class Buy:
        def decide(self, bar: int, holdings: Holdings):
            return None if holdings.shares[fund] else {fund: 1.0}

    return simulate(inputs, Buy(), start=start, schedule="every", **options)
