"""Synthetic market tables for the research-engine tests. Every number is generated here."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

FIRST_DAY_NUMBER = 5000


def trading_days(n: int, start: date = date(2021, 1, 4)) -> list[date]:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def day_labels(n: int, calendar: bool, start: date = date(2021, 1, 4)) -> list:
    return trading_days(n, start) if calendar else list(range(FIRST_DAY_NUMBER, FIRST_DAY_NUMBER + n))


def random_walk(n: int, seed: int, start: float = 50.0, vol: float = 0.01) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return start * np.exp(np.cumsum(rng.normal(0.0, vol, n)))


def bars_frame(closes: dict[str, np.ndarray], calendar: bool = True, opens: dict | None = None,
               volumes: dict | None = None, start: date = date(2021, 1, 4)) -> pd.DataFrame:
    """Bars for several symbols on the same days. Opens default to the previous close."""
    rows = []
    for sym, close in closes.items():
        n = len(close)
        days = day_labels(n, calendar, start)
        op = opens[sym] if opens and sym in opens else np.concatenate(([close[0]], close[:-1]))
        vol = volumes[sym] if volumes and sym in volumes else np.full(n, 1_000_000.0)
        for i in range(n):
            hi, lo = max(op[i], close[i]) * 1.002, min(op[i], close[i]) * 0.998
            rows.append({"ticker": sym, "date": days[i], "known_date": days[i], "open": float(op[i]),
                         "high": float(hi), "low": float(lo), "close": float(close[i]),
                         "volume": float(vol[i]), "vwap": float((op[i] + close[i]) / 2)})
    return pd.DataFrame(rows)


def splits_frame(rows: list[tuple] = ()) -> pd.DataFrame:
    """rows: (ticker, known_date, split_from, split_to)"""
    return pd.DataFrame(list(rows), columns=["ticker", "known_date", "split_from", "split_to"])


def dividends_frame(rows: list[tuple] = ()) -> pd.DataFrame:
    """rows: (ticker, known_date, cash_amount)"""
    return pd.DataFrame(list(rows), columns=["ticker", "known_date", "cash_amount"])


def two_fund_market(n: int = 300, calendar: bool = True, seed: int = 1):
    """Two unrelated random walks: (bars, splits, dividends)."""
    closes = {"AAA": random_walk(n, seed), "BBB": random_walk(n, seed + 1, start=20.0)}
    return bars_frame(closes, calendar), splits_frame(), dividends_frame()
