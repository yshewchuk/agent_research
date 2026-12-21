"""The outcome menu for `test_signal`, and the simple baseline predictor for each outcome.

A signal's value for bar t is computed after the close of bar t. An outcome for bar t is
measured over the bars that follow, for a horizon of h bars. The engine computes outcomes
from the run's capped data; a bar whose outcome window would pass the end of that data has
no outcome (NaN), so nothing after the cap can enter a measurement.

The rule every outcome obeys: an outcome holds nothing that is already known at bar t. It is
made only of what happens after t (prices and volumes of later bars, and returns from one bar
to the next). An outcome that divided by a trailing average, say, would be predictable from
that average by arithmetic alone, and any signal built from it would look as if it had found
something. What is known at t belongs in the baseline, where the measurements account for it.

With o = adjusted open, c = adjusted close, v = split-adjusted volume, and
r[u] = ln(c[u] / c[u-1]):

    forward_return           o[t+1+h] / o[t+1] - 1     (fill at the next open, hold h bars)
    forward_relative_return  the same for symbol A, minus the same for symbol B
    forward_volatility       sqrt(252) * sample standard deviation of r[t+1] .. r[t+h];
                             for h = 1, sqrt(252) * |r[t+1]|
    forward_volume           mean(v[t+1] .. v[t+h])

Baselines (what a signal is compared with), all known at the close of bar t:

    return kinds   trailing return over h bars: c[t] / c[t-h] - 1  (A minus B for the relative kind)
    volatility     trailing realised volatility: sqrt(252) * sample standard deviation of r[t-19] .. r[t]
    volume         trailing mean volume: mean(v[t-19] .. v[t])

Volume and volatility persist, so their baselines are strong predictors. That is the point of
them: the partial rank correlation shows what a signal adds once the baseline is removed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from .sandbox.market import MarketData

OUTCOME_KINDS = ("forward_return", "forward_relative_return", "forward_volatility", "forward_volume")
DEFAULT_MAX_HORIZON = 20
PERIODS_PER_YEAR = 252
BASELINE_VOLATILITY_BARS = 20
BASELINE_VOLUME_BARS = 20

OUTCOME_NOTES = {
    "forward_return": "return of `symbol` from the open of the next bar to the open `horizon` bars after that",
    "forward_relative_return": "forward_return of `symbol` minus forward_return of `symbol_b`",
    "forward_volatility": "annualised volatility of `symbol`'s daily log returns over the next `horizon` bars",
    "forward_volume": "mean volume of `symbol` over the next `horizon` bars (split-adjusted; nothing from the "
                      "current bar or earlier is in it)",
}
BASELINE_NAMES = {
    "forward_return": "trailing return over the horizon",
    "forward_relative_return": "trailing relative return over the horizon",
    "forward_volatility": "trailing 20-bar realised volatility",
    "forward_volume": "trailing mean volume over the last 20 bars",
}


@dataclass(frozen=True)
class OutcomeSpec:
    kind: str
    symbol: str
    horizon: int
    symbol_b: str | None = None

    def key(self) -> str:
        """Identifies the outcome: two signals target the same thing exactly when their keys
        are equal. It is a JSON list (kind, symbol, the second symbol if there is one, horizon),
        such as `["forward_relative_return","AAA","BBB",20]`, so no character in a symbol can
        make two outcomes look alike. (Joined with "-" and ":", the pair A-B and C had the same
        key as the pair A and B-C.)"""
        parts = [self.kind, self.symbol] + ([self.symbol_b] if self.symbol_b else []) + [self.horizon]
        return json.dumps(parts, ensure_ascii=False, separators=(",", ":"))

    def as_dict(self) -> dict:
        d = {"kind": self.kind, "symbol": self.symbol, "horizon": self.horizon}
        if self.symbol_b:
            d["symbol_b"] = self.symbol_b
        return d


def parse_outcome(doc, symbols: list[str], max_horizon: int = DEFAULT_MAX_HORIZON) -> OutcomeSpec:
    """Validate an outcome choice. Raises ValueError with a message for the caller that names
    everything wrong with it, not only the first thing."""
    if not isinstance(doc, dict):
        raise ValueError("outcome is required: an object such as "
                         "{\"kind\": \"forward_return\", \"symbol\": \"...\", \"horizon\": 5}")
    problems = []
    kind = doc.get("kind")
    if kind not in OUTCOME_KINDS:
        problems.append(f"outcome.kind must be one of: {', '.join(OUTCOME_KINDS)}")
    horizon = doc.get("horizon")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or not 1 <= horizon <= max_horizon:
        problems.append(f"outcome.horizon must be a whole number of bars from 1 to {max_horizon}")
    symbol = doc.get("symbol")
    if symbol not in symbols:
        problems.append("outcome.symbol must be one of the symbols from list_universe")
    symbol_b = doc.get("symbol_b")
    if kind == "forward_relative_return":
        if symbol_b not in symbols or symbol_b == symbol:
            problems.append("forward_relative_return needs outcome.symbol_b: a second, different symbol")
    elif symbol_b is not None and kind in OUTCOME_KINDS:
        problems.append("outcome.symbol_b is only used with forward_relative_return")
    unknown = sorted(str(k)[:40] for k in set(doc) - {"kind", "symbol", "symbol_b", "horizon"})
    if unknown:
        problems.append(f"outcome has unknown field(s): {', '.join(unknown[:10])}")
    if problems:
        raise ValueError("; ".join(problems))
    return OutcomeSpec(kind, symbol, horizon, symbol_b if kind == "forward_relative_return" else None)


def outcome_menu(max_horizon: int = DEFAULT_MAX_HORIZON) -> dict:
    return {
        "kinds": [{"kind": k, "what": OUTCOME_NOTES[k], "baseline": BASELINE_NAMES[k]} for k in OUTCOME_KINDS],
        "horizon": {"min": 1, "max": int(max_horizon), "unit": "bars"},
        "timing": "a signal value for a bar is computed after that bar's close; outcomes start at the next bar",
    }


# ---------- arithmetic on one symbol's full history ----------

def _windows(x: np.ndarray, size: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(x, size)


def _log_returns(close: np.ndarray) -> np.ndarray:
    r = np.full(len(close), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        r[1:] = np.log(close[1:] / close[:-1])
    return r


def _trailing_mean(x: np.ndarray, size: int) -> np.ndarray:
    """mean(x[t-size+1] .. x[t]) at t; NaN until the window is full."""
    out = np.full(len(x), np.nan)
    if len(x) >= size:
        out[size - 1:] = _windows(x, size).mean(axis=1)
    return out


def _forward_mean(x: np.ndarray, h: int) -> np.ndarray:
    """mean(x[t+1] .. x[t+h]) at t; NaN where the window passes the end."""
    out = np.full(len(x), np.nan)
    if len(x) > h:
        out[: len(x) - h] = _windows(x[1:], h).mean(axis=1)
    return out


def forward_return(open_: np.ndarray, h: int) -> np.ndarray:
    n = len(open_)
    out = np.full(n, np.nan)
    if n > h + 1:
        with np.errstate(divide="ignore", invalid="ignore"):
            out[: n - h - 1] = open_[h + 1:] / open_[1: n - h] - 1.0
    return out


def forward_volatility(close: np.ndarray, h: int) -> np.ndarray:
    n = len(close)
    r = _log_returns(close)
    out = np.full(n, np.nan)
    if n > h:
        w = _windows(r[1:], h)                      # row t holds r[t+1] .. r[t+h]
        out[: n - h] = np.abs(w[:, 0]) if h == 1 else w.std(axis=1, ddof=1)
    return out * np.sqrt(PERIODS_PER_YEAR)


def forward_volume(volume: np.ndarray, h: int) -> np.ndarray:
    """mean(v[t+1] .. v[t+h]) at t: later bars only. It is not divided by trailing volume, which
    is known at t and would make the outcome predictable from itself."""
    return _forward_mean(volume, h)


def trailing_return(close: np.ndarray, h: int) -> np.ndarray:
    out = np.full(len(close), np.nan)
    if len(close) > h:
        with np.errstate(divide="ignore", invalid="ignore"):
            out[h:] = close[h:] / close[:-h] - 1.0
    return out


def trailing_volatility(close: np.ndarray, bars: int = BASELINE_VOLATILITY_BARS) -> np.ndarray:
    r = _log_returns(close)
    out = np.full(len(close), np.nan)
    if len(close) > bars:
        out[bars:] = _windows(r[1:], bars).std(axis=1, ddof=1)   # row i holds r[i+1] .. r[i+bars], so t = i + bars
    return out * np.sqrt(PERIODS_PER_YEAR)


def trailing_volume(volume: np.ndarray, bars: int = BASELINE_VOLUME_BARS) -> np.ndarray:
    """mean(v[t-bars+1] .. v[t]) at t."""
    return _trailing_mean(volume, bars)


# ---------- on a market ----------

def outcome_values(market: MarketData, spec: OutcomeSpec) -> np.ndarray:
    """One outcome per bar of the market; NaN where there is none."""
    h = spec.horizon
    if spec.kind == "forward_return":
        return forward_return(market.column(spec.symbol, "open"), h)
    if spec.kind == "forward_relative_return":
        return (forward_return(market.column(spec.symbol, "open"), h)
                - forward_return(market.column(spec.symbol_b, "open"), h))
    if spec.kind == "forward_volatility":
        return forward_volatility(market.column(spec.symbol, "close"), h)
    if spec.kind == "forward_volume":
        return forward_volume(market.column(spec.symbol, "volume"), h)
    raise ValueError(f"unknown outcome kind {spec.kind!r}")


def baseline_values(market: MarketData, spec: OutcomeSpec) -> np.ndarray:
    """The baseline predictor for an outcome, one value per bar, known at that bar's close."""
    h = spec.horizon
    if spec.kind == "forward_return":
        return trailing_return(market.column(spec.symbol, "close"), h)
    if spec.kind == "forward_relative_return":
        return (trailing_return(market.column(spec.symbol, "close"), h)
                - trailing_return(market.column(spec.symbol_b, "close"), h))
    if spec.kind == "forward_volatility":
        return trailing_volatility(market.column(spec.symbol, "close"))
    if spec.kind == "forward_volume":
        return trailing_volume(market.column(spec.symbol, "volume"))
    raise ValueError(f"unknown outcome kind {spec.kind!r}")
