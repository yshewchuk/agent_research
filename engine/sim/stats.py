"""Performance of an account, over the whole run and by year."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .accounting import Simulation

BARS_PER_YEAR = 252


def performance_frame(run: Simulation) -> pd.DataFrame:
    """Put the account and both sides of trading on the same daily index."""
    traded = np.zeros(len(run.equity))
    orders = np.zeros(len(run.equity), dtype=int)
    for fill in run.fills:
        i = fill.bar - run.start
        traded[i] += abs(fill.shares) * fill.price
        orders[i] += 1
    return pd.DataFrame({"equity": run.equity, "cash": run.cash, "cash_return": run.cash_returns,
                         "traded": traded, "orders": orders})


def _period(frame, start, stop):
    # The first return of a new year belongs to that year. Include the previous
    # close as its starting point, but don't count its holdings or trades twice.
    period = frame.iloc[start:stop]
    equity = frame.equity.iloc[max(0, start - 1):stop].to_numpy()
    previous = equity[:-1]
    returns = np.divide(np.diff(equity), previous, out=np.zeros_like(previous), where=previous > 0)
    excess = returns - frame.cash_return.iloc[max(start, 1):stop].to_numpy()
    total = float(equity[-1] / equity[0] - 1) if equity[0] else 0.0
    annual = volatility = sharpe = None
    if len(returns):
        try:
            annual = (1 + total) ** (BARS_PER_YEAR / len(returns)) - 1
        except OverflowError:
            # A large gain over a short period can exceed the float range when compounded.
            annual = None
    if len(returns) >= 2:
        volatility = float(returns.std(ddof=1) * math.sqrt(BARS_PER_YEAR))
        # An all-cash account can differ from its cash rate by a few rounding bits.
        if np.ptp(excess) > 1e-14:
            sharpe = float(excess.mean() / excess.std(ddof=1) * math.sqrt(BARS_PER_YEAR))
    peaks = np.maximum.accumulate(equity)
    drawdowns = np.divide(peaks - equity, peaks, out=np.zeros_like(peaks), where=peaks > 0)
    invested = (1 - period.cash / period.equity).fillna(0)
    mean_equity = period.equity.mean()
    return {
        "total_return": total,
        "annualised_return": annual,
        "annualised_volatility": volatility,
        "sharpe": sharpe,
        "max_drawdown": float(drawdowns.max()),
        "average_invested": float(invested.mean()),
        "orders": int(period.orders.sum()),
        "turnover": float(period.traded.sum() / mean_equity) if mean_equity else 0.0,
    }


def summarize(frame: pd.DataFrame) -> dict:
    """Summarize a performance frame, including one formed by chaining test blocks."""
    days = frame.index
    years = days.year if isinstance(days, pd.DatetimeIndex) else np.arange(len(frame)) // BARS_PER_YEAR + 1
    report = _period(frame, 0, len(frame))
    by_year = {}
    for year in np.unique(years):
        rows = np.flatnonzero(years == year)
        by_year[int(year)] = _period(frame, rows[0], rows[-1] + 1)
    report["by_year"] = by_year
    return report


def stats(run: Simulation) -> dict:
    return summarize(performance_frame(run))
