"""A made-up market for calibration: volatility that clusters, funds that move together,
dividends, a split, and an optional planted relationship of chosen strength.

Four tradeable funds load on one market factor with GARCH(1,1) volatility and Student-t
shocks, plus their own GARCH noise. Each day's move is split into an overnight part (close
to next open) and an intraday part (open to close). A reference series REF, which is not
tradeable, follows a standardised AR(1) process p as 100 + 10 p. With a planted
relationship, one fund's intraday return on each day gets an extra
strength / sqrt(1 - strength^2) * sigma * p of the previous close, where sigma is the
typical volatility of that fund's intraday return: p then predicts the fund's next
open-to-close return with a correlation of `strength` (a little less with the fat-tailed
shocks), and the prediction lasts as long as p does (its persistence).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from engine.sim.accounting import Inputs, build_inputs

# name: market beta, own annual volatility, annual drift (log), dividend yield, bars between dividends
FUNDS = {
    "EQ": (1.0, 0.04, 0.07, 0.016, 63),
    "SC": (1.15, 0.10, 0.08, 0.012, 63),
    "IN": (0.85, 0.08, 0.06, 0.025, 63),
    "BD": (-0.08, 0.045, 0.03, 0.030, 21),
}
REFERENCE = "REF"
MARKET_VOL = 0.16             # annual volatility of the market factor
OVERNIGHT = 0.3               # share of each day's variance that arrives overnight
GARCH = (0.08, 0.90)          # alpha and beta
T_DOF = 5
CASH_RATE = 0.02              # annual, paid on idle cash
DEFAULT_COSTS = {"spread_bps": 2.0, "slippage_bps": 1.0}


@dataclass(frozen=True)
class Planted:
    fund: str = "SC"
    strength: float = 0.2         # correlation of p with the fund's next intraday return
    persistence: float = 0.9      # AR(1) coefficient of p


@dataclass(frozen=True)
class SyntheticMarket:
    bars: pd.DataFrame
    splits: pd.DataFrame
    dividends: pd.DataFrame
    tradeable: tuple[str, ...]
    reference: str
    predictor: np.ndarray         # p, one value per bar
    cash_returns: np.ndarray
    planted: Planted | None

    def inputs(self, costs: dict | None = None) -> Inputs:
        return build_inputs(self.bars, self.splits, self.dividends, tradeable=self.tradeable,
                            costs=DEFAULT_COSTS if costs is None else costs, cash_returns=self.cash_returns)


def _weekdays(n: int, start: date) -> list[date]:
    out, day = [], start
    while len(out) < n:
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


def _garch_shocks(rng: np.random.Generator, n: int, daily_vol: float, columns: int = 1) -> np.ndarray:
    """Shocks with clustered volatility: GARCH(1,1) variance on Student-t draws of unit variance."""
    alpha, beta = GARCH
    omega = daily_vol ** 2 * (1 - alpha - beta)
    draws = rng.standard_t(T_DOF, size=(n, columns)) / np.sqrt(T_DOF / (T_DOF - 2))
    out = np.empty((n, columns))
    variance = np.full(columns, daily_vol ** 2)
    for t in range(n):
        out[t] = np.sqrt(variance) * draws[t]
        variance = omega + alpha * out[t] ** 2 + beta * variance
    return out


def _ar1(rng: np.random.Generator, n: int, persistence: float) -> np.ndarray:
    """A standardised AR(1) series."""
    noise = rng.standard_normal(n) * np.sqrt(1 - persistence ** 2)
    out = np.empty(n)
    out[0] = rng.standard_normal()
    for t in range(1, n):
        out[t] = persistence * out[t - 1] + noise[t]
    return out


def synthetic_market(n_bars: int = 2520, *, seed: int = 0, planted: Planted | None = None,
                     start: date = date(2000, 1, 3), split: bool = True) -> SyntheticMarket:
    if n_bars < 10:
        raise ValueError("expected at least 10 bars")
    if planted is not None and planted.fund not in FUNDS:
        raise ValueError(f"the planted fund must be one of {sorted(FUNDS)}")
    rng = np.random.default_rng([seed, 4321])
    days = _weekdays(n_bars, start)
    names = list(FUNDS)
    daily = MARKET_VOL / np.sqrt(252)
    market_on = _garch_shocks(rng, n_bars, daily * np.sqrt(OVERNIGHT))[:, 0]
    market_id = _garch_shocks(rng, n_bars, daily * np.sqrt(1 - OVERNIGHT))[:, 0]
    persistence = planted.persistence if planted else 0.9
    predictor = _ar1(rng, n_bars, persistence)

    rows, dividends, splits = [], [], []
    split_bar = n_bars // 3
    for k, name in enumerate(names):
        beta, own, drift, yield_, every = FUNDS[name]
        own_daily = own / np.sqrt(252)
        own_on = _garch_shocks(rng, n_bars, own_daily * np.sqrt(OVERNIGHT))[:, 0]
        own_id = _garch_shocks(rng, n_bars, own_daily * np.sqrt(1 - OVERNIGHT))[:, 0]
        overnight = beta * market_on + own_on
        intraday = drift / 252 + beta * market_id + own_id
        if planted is not None and planted.fund == name:
            sigma = np.sqrt((beta ** 2 * daily ** 2 + own_daily ** 2) * (1 - OVERNIGHT))
            size = planted.strength / np.sqrt(1 - planted.strength ** 2) * sigma
            intraday[1:] += size * predictor[:-1]
        close = np.empty(n_bars)
        open_ = np.empty(n_bars)
        cash = np.zeros(n_bars)
        previous = 20.0 + 80.0 * rng.random()
        offset = int(rng.integers(0, every))
        for t in range(n_bars):
            gross_open = previous * np.exp(overnight[t])
            if t > 0 and (t + offset) % every == 0:
                cash[t] = round(yield_ * every / 252 * previous, 4)
            open_[t] = gross_open - cash[t]
            close[t] = gross_open * np.exp(intraday[t]) - cash[t]
            previous = close[t]
        scale = np.ones(n_bars)
        if split and name == "EQ" and 0 < split_bar < n_bars:
            scale[split_bar:] = 0.5
            splits.append((name, days[split_bar], 1, 2))
        open_, close, cash = open_ * scale, close * scale, cash * scale
        wiggle = np.abs(rng.standard_normal((2, n_bars))) * own_daily * 0.5 + daily * 0.3
        high = np.maximum(open_, close) * (1 + wiggle[0])
        low = np.minimum(open_, close) * (1 - np.minimum(wiggle[1], 0.5))
        log_volume = 14 + 0.5 * _ar1(rng, n_bars, 0.8) + 8 * np.abs(intraday + overnight)
        volume = np.round(np.exp(log_volume) / scale)
        for t in np.flatnonzero(cash):
            dividends.append((name, days[t], float(cash[t])))
        rows.append(pd.DataFrame({"ticker": name, "date": days, "known_date": days, "open": open_,
                                  "high": high, "low": low, "close": close, "volume": volume,
                                  "vwap": (open_ + close) / 2}))

    level = 100 + 10 * predictor
    previous = np.concatenate(([level[0]], level[:-1]))
    rows.append(pd.DataFrame({"ticker": REFERENCE, "date": days, "known_date": days, "open": previous,
                              "high": np.maximum(previous, level), "low": np.minimum(previous, level),
                              "close": level, "volume": 1_000_000.0, "vwap": (previous + level) / 2}))
    return SyntheticMarket(
        bars=pd.concat(rows, ignore_index=True),
        splits=pd.DataFrame(splits, columns=["ticker", "known_date", "split_from", "split_to"]),
        dividends=pd.DataFrame(dividends, columns=["ticker", "known_date", "cash_amount"]),
        tradeable=tuple(names), reference=REFERENCE, predictor=predictor,
        cash_returns=np.full(n_bars, CASH_RATE / 252), planted=planted)
