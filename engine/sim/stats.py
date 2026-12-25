"""Performance of an account, over the whole run and by year.

On daily bars every observation is one day. On five-minute bars every return observation is one
session (never one bar): 78 bars of a day are not 78 observations.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .accounting import Simulation

BARS_PER_YEAR = 252
_MISSED_REASONS = frozenset({"missing_bar", "missed", "session_close"})


def _bar_session_positions(run: Simulation) -> np.ndarray:
    """Map each bar of a five-minute simulation to its 0-based position in `run.session_equity`."""
    sessions = run.session_equity.index
    bar_dates = (run.equity.index - pd.Timedelta(minutes=5)).normalize()
    pos = np.searchsorted(sessions.asi8, bar_dates.asi8)
    return pos


def performance_frame(run: Simulation) -> pd.DataFrame:
    """Put the account and both sides of trading on one session/daily index."""
    if run.interval == "5m":
        sessions = run.session_equity.index
        n_sessions = len(sessions)
        bar_pos = _bar_session_positions(run)
        traded = np.zeros(n_sessions, dtype=float)
        orders = np.zeros(n_sessions, dtype=int)
        cost = np.zeros(n_sessions, dtype=float)
        for fill in run.fills:
            s = int(bar_pos[fill.bar - run.start])
            traded[s] += abs(fill.shares) * fill.price
            orders[s] += 1
            cost[s] += fill.cost
        missed = np.zeros(n_sessions, dtype=int)
        for u in run.unfilled:
            if u.reason in _MISSED_REASONS:
                s = int(bar_pos[u.bar - run.start])
                missed[s] += 1
        eq = run.equity.to_numpy(dtype=float)
        cash = run.cash.to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            bar_invested = np.where(eq > 0, 1.0 - cash / eq, 0.0)
        bar_count = np.bincount(bar_pos, minlength=n_sessions).astype(int)
        invested_sum = np.bincount(bar_pos, weights=bar_invested, minlength=n_sessions)
        invested = np.divide(invested_sum, bar_count, out=np.zeros(n_sessions), where=bar_count > 0)
        held = np.isin(sessions.asi8, run.sessions_with_holdings.asi8).astype(int)
        frame = pd.DataFrame({
            "equity": run.session_equity,
            "cash": run.session_cash,
            "cash_return": run.session_cash_returns,
            "traded": traded,
            "orders": orders,
            "cost": cost,
            "missed_orders": missed,
            "invested": invested,
            "bar_count": bar_count,
            "ended_with_holdings": held,
            "orders_per_week": run.orders_per_week.to_numpy(dtype=int),
        }, index=sessions)
        frame.attrs["interval"] = "5m"
        frame.attrs["starting_cash"] = run.starting_cash
        return frame

    traded = np.zeros(len(run.equity))
    orders = np.zeros(len(run.equity), dtype=int)
    for fill in run.fills:
        i = fill.bar - run.start
        traded[i] += abs(fill.shares) * fill.price
        orders[i] += 1
    return pd.DataFrame({"equity": run.equity, "cash": run.cash, "cash_return": run.cash_returns,
                         "traded": traded, "orders": orders})


def _max_drawdown(equity: np.ndarray) -> float:
    peaks = np.maximum.accumulate(equity)
    drawdowns = np.divide(peaks - equity, peaks, out=np.zeros_like(peaks), where=peaks > 0)
    return float(drawdowns.max()) if len(drawdowns) else 0.0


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


def _intraday_period(frame: pd.DataFrame, start: int, stop: int, starting_cash: float,
                     bar_equity: np.ndarray | None = None,
                     bar_bounds: np.ndarray | None = None) -> dict:
    period = frame.iloc[start:stop]
    start_eq = float(starting_cash) if start == 0 else float(frame.equity.iloc[start - 1])
    equity = np.concatenate(([start_eq], period.equity.to_numpy(dtype=float)))
    previous = equity[:-1]
    returns = np.divide(np.diff(equity), previous, out=np.zeros_like(previous), where=previous > 0)
    excess = returns - period.cash_return.to_numpy(dtype=float)
    total = float(equity[-1] / equity[0] - 1) if equity[0] else 0.0
    annual = volatility = sharpe = None
    if len(returns):
        try:
            annual = (1 + total) ** (BARS_PER_YEAR / len(returns)) - 1
        except OverflowError:
            annual = None
    if len(returns) >= 2:
        volatility = float(returns.std(ddof=1) * math.sqrt(BARS_PER_YEAR))
        if np.ptp(excess) > 1e-14:
            sharpe = float(excess.mean() / excess.std(ddof=1) * math.sqrt(BARS_PER_YEAR))
    bar_counts = period.bar_count.to_numpy(dtype=float)
    total_bars = float(bar_counts.sum())
    avg_invested = float(np.dot(period.invested.to_numpy(dtype=float), bar_counts) / total_bars) if total_bars else 0.0
    mean_equity = float(period.equity.mean()) if len(period) else 0.0
    out = {
        "total_return": total,
        "annualised_return": annual,
        "annualised_volatility": volatility,
        "sharpe": sharpe,
        "max_drawdown": _max_drawdown(equity),
        "average_invested": avg_invested,
        "orders": int(period.orders.sum()),
        "turnover": float(period.traded.sum() / mean_equity) if mean_equity else 0.0,
        "cost": float(period.cost.sum()),
        "missed_orders": int(period.missed_orders.sum()),
        "sessions": int(stop - start),
        "sessions_with_holdings": int(period.ended_with_holdings.sum()),
        "max_orders_per_week": int(period.orders_per_week.max()) if len(period) else 0,
    }
    if bar_equity is not None and bar_bounds is not None:
        b_start, b_stop = int(bar_bounds[start]), int(bar_bounds[stop])
        bar_series = np.concatenate(([start_eq], bar_equity[b_start:b_stop]))
        out["intraday_max_drawdown"] = _max_drawdown(bar_series)
    return out


def years_of(days: pd.Index) -> np.ndarray:
    """The year each observation belongs to, or a count of 252 of them where days have only numbers."""
    return np.asarray(days.year if isinstance(days, pd.DatetimeIndex) else np.arange(len(days)) // BARS_PER_YEAR + 1)


def _summarize_intraday(frame: pd.DataFrame, starting_cash: float,
                        bar_equity: np.ndarray | None = None,
                        bar_bounds: np.ndarray | None = None) -> dict:
    years = years_of(frame.index)
    report = _intraday_period(frame, 0, len(frame), starting_cash, bar_equity, bar_bounds)
    by_year = {}
    for year in np.unique(years):
        rows = np.flatnonzero(years == year)
        by_year[int(year)] = _intraday_period(frame, int(rows[0]), int(rows[-1]) + 1, starting_cash,
                                              bar_equity, bar_bounds)
    report["by_year"] = by_year
    return report


def summarize(frame: pd.DataFrame) -> dict:
    """Summarize a performance frame, including one formed by chaining test blocks."""
    if frame.attrs.get("interval") == "5m":
        starting = frame.attrs.get("starting_cash")
        if starting is None:
            starting = float(frame.equity.iloc[0]) if len(frame) else 0.0
        return _summarize_intraday(frame, float(starting))
    years = years_of(frame.index)
    report = _period(frame, 0, len(frame))
    by_year = {}
    for year in np.unique(years):
        rows = np.flatnonzero(years == year)
        by_year[int(year)] = _period(frame, rows[0], rows[-1] + 1)
    report["by_year"] = by_year
    return report


def stats(run: Simulation) -> dict:
    frame = performance_frame(run)
    if run.interval == "5m":
        counts = frame.bar_count.to_numpy(dtype=np.int64)
        bounds = np.concatenate(([0], np.cumsum(counts)))
        report = _summarize_intraday(frame, float(run.starting_cash), run.equity.to_numpy(dtype=float), bounds)
        report["placement_bars"] = run.placement_bars
        report["flat_breaches"] = len(run.flat_breaches)
        return report
    return summarize(frame)
