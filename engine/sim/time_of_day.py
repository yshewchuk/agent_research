"""The frictionless comparison for a five-minute account.

Trading happens at opens. The previous holdings earn the gap to the next open
(including overnight), then the new holdings earn the move from open to close.
Averaging closing weights against that same bar's return would use the price
move to choose exposure and credit an exit with a move it missed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .accounting import Inputs, Simulation, simulate
from .decisions import Holdings
from .schedule import MAX_OPEN_OFFSET
from .stats import performance_frame, summarize


@dataclass
class Comparison:
    returns: np.ndarray
    stats: dict
    holding_sessions: int
    frame: pd.DataFrame          # the mix's sessions, as `performance_frame` gives an account's


def session_returns(run: Simulation) -> np.ndarray:
    equity = np.r_[run.starting_cash, run.session_equity.to_numpy()]
    return np.divide(np.diff(equity), equity[:-1], out=np.zeros(len(equity) - 1), where=equity[:-1] > 0)


def _mean_by_slot(values, slots):
    counts = np.bincount(slots)
    sums = np.bincount(slots, weights=values)
    return sums[slots] / counts[slots]


def _longest_holding(shares, sessions):
    """Count every session touched, including the gap up to the sale. A partial sale
    does not break a stretch of exposure. An open position ends at the last mark."""
    changes = np.diff(np.r_[0, shares > 0, 0])
    bought = np.flatnonzero(changes == 1)
    sold = np.minimum(np.flatnonzero(changes == -1), len(sessions) - 1)
    return int(np.max(sessions[sold] - sessions[bought] + 1, initial=0))


def time_of_day(inputs: Inputs, run: Simulation) -> Comparison:
    """Average the starting weight of each interval over all its occurrences,
    including zeros. Full and short sessions have separate profiles. Use the
    previous close's slot for a gap, so an overnight weight belongs to the
    session the position was carried out of. No gap precedes the measured start.
    """
    m = inputs.market
    start = run.start
    span = slice(start, start + len(run.equity))
    since = m.clock["since_open"][span]
    length = since + m.clock["to_close"][span]
    slots = length * (MAX_OPEN_OFFSET + 1) + since
    starts = np.r_[0, np.flatnonzero(np.diff(m.clock["session"][span])) + 1]
    sessions = np.cumsum(since == 1)
    cash = run.cash_returns.to_numpy()
    gap = cash.copy()
    inside = np.zeros(len(slots))
    invested = np.zeros(len(slots))
    holding = 0
    # Post-fill equity at the open, before the return whose exposure we want.
    at_open = run.cash.to_numpy().copy()
    assets = {}
    for fund in run.shares:
        shares = run.shares[fund].to_numpy()
        if not shares.any():
            continue
        holding = max(holding, _longest_holding(shares, sessions))
        # Missing quotes retain the same mark as the account. Events are already
        # placed at the first observed price, even if the session opens with a gap.
        close = pd.Series(m.column(fund, "raw_close")).ffill().to_numpy()[span]
        opening = m.column(fund, "raw_open")[span]
        opening = np.where(np.isfinite(opening), opening, close)
        assets[fund] = opening, close
        at_open += shares * opening

    for fund, (opening, close) in assets.items():
        value = run.shares[fund].to_numpy() * opening
        weight = np.divide(value, at_open, out=np.zeros_like(value), where=at_open > 0)
        # Measurement starts at the first bar *end*. There is no preceding
        # open in the comparison, even if this is a mid-session start.
        profile = np.r_[0.0, _mean_by_slot(weight[1:], slots[1:])]
        invested += profile
        inside += profile * (close / opening - 1)

        prior = _mean_by_slot(run.weights[fund].to_numpy()[:-1], slots[:-1])
        paid = np.nan_to_num(m.column(fund, "dividend")[span][1:])
        proceeds = opening[1:] + paid
        for bar, splits in inputs.splits.items():
            if start < bar < span.stop and fund in splits:
                proceeds[bar - start - 1] *= float(splits[fund])
        gap[1:] += prior * (proceeds / close[:-1] - 1 - cash[1:])

    returns = np.multiply.reduceat((1 + gap) * (1 + inside), starts) - 1
    frame = performance_frame(run)
    frame["equity"] = run.starting_cash * np.cumprod(1 + returns)
    frame["invested"] = np.add.reduceat(invested, starts) / frame.bar_count
    # The synthetic mix has no execution ledger. Use the session statistics
    # without attributing the strategy's orders or turnover to the mix.
    figures = summarize(frame)
    shown = ("total_return", "annualised_return", "annualised_volatility", "sharpe",
             "max_drawdown", "average_invested", "sessions")
    return Comparison(returns, {**{k: figures[k] for k in shown}, "cost": 0.0}, holding, frame)


def buy_hold(inputs, fund, start, **options):
    """Request the fund at the first measured decision, retrying until filled.
    Use a trusted source which needs no price history of its own."""
    class Buy:
        def decide(self, bar: int, holdings: Holdings):
            return None if holdings.shares[fund] else {fund: 1.0}

    return simulate(inputs, Buy(), start=start, schedule="every", **options)
