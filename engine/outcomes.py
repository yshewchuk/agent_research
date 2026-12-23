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
    forward_downside_volatility
                             sqrt(252) * sqrt(mean(d[t+1]^2 .. d[t+h]^2)) with d = min(r, 0): the
                             falls only, rises counting as zero. A window with no falling bar is 0
    forward_volume           mean(v[t+1] .. v[t+h])

    forward_group_return     forward_return of every fund of a named group (daily bars only): one
                             value per fund per bar, measured day by day by engine/groups.py

Baselines (what a signal is compared with), all known at the close of bar t:

    return kinds   trailing return over h bars: c[t] / c[t-h] - 1  (A minus B for the relative kind)
    volatility     trailing realised volatility: sqrt(252) * sample standard deviation of r[t-19] .. r[t]
                   (for forward_downside_volatility too: volatility, not its falling half)
    volume         trailing mean volume: mean(v[t-19] .. v[t])

Volume and volatility persist, so their baselines are strong predictors. That is the point of
them: the partial rank correlation shows what a signal adds once the baseline is removed.

A return outcome also carries the finder's claim, declared before the test: "order" (higher values
come before higher outcomes: the rank correlation, the default) or "payoff" (the mean outcome where
the signal is high differs from the mean where it is low, engine/payoff.py). It says which statistic
the held-back bars must confirm and changes nothing in the outcome itself.

Five-minute bars (a market with a schedule, engine/intraday.py) have their own menu: the same
kinds, each over a `window`, and a baseline that knows the time of day. See `intraday_values`
and docs/measurements.md ("Five-minute bars").
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace

import numpy as np

from .sandbox.market import MarketData

OUTCOME_KINDS = ("forward_return", "forward_relative_return", "forward_volatility", "forward_downside_volatility",
                 "forward_volume")
RETURN_KINDS = ("forward_return", "forward_relative_return")
CLAIMS = ("order", "payoff")
CLAIM_NOTES = {
    "order": "higher signal values come before higher outcomes (or before lower ones): the rank correlation. This is "
             "the default",
    "payoff": "the mean outcome where the signal is high differs from the mean where it is low: high_low.mean_difference. "
              "For return outcomes only",
}
GROUP_KIND = "forward_group_return"
# The smallest group whose ranking still says something with one fund missing or left out. On made-up
# markets with a faint effect in every fund (rank correlation 0.05) four funds confirm it 86% of
# the time and three 64%. See docs/measurements.md ("Groups of funds").
MIN_GROUP = 5
MAX_GROUP = 30
# A long window, unlike the one-fund baseline's 20 bars: it says which fund is the riskier one
# well enough that a ranking by risk, however it is computed, adds nothing to it.
GROUP_VOLATILITY_BARS = 120
DEFAULT_MAX_HORIZON = 20
PERIODS_PER_YEAR = 252
BASELINE_VOLATILITY_BARS = 20
BASELINE_VOLUME_BARS = 20

OUTCOME_NOTES = {
    "forward_return": "return of `symbol` from the open of the next bar to the open `horizon` bars after that",
    "forward_relative_return": "forward_return of `symbol` minus forward_return of `symbol_b`",
    "forward_volatility": "annualised volatility of `symbol`'s daily log returns over the next `horizon` bars",
    "forward_downside_volatility": "annualised root mean square of `symbol`'s daily log returns over the next `horizon` "
                                   "bars, with rises counted as zero; 0 when no bar falls",
    "forward_volume": "mean volume of `symbol` over the next `horizon` bars (split-adjusted; nothing from the "
                      "current bar or earlier is in it)",
}
GROUP_NOTE = (f"each day, how the order of the signal's values across the {MIN_GROUP} to {MAX_GROUP} funds in `symbols` "
              "compares with the order of their later returns (forward_return of each fund). signal(data) returns a "
              "DataFrame with one column per fund of `symbols`. A fund and its inverse cannot both be in it. It claims "
              "the order only")
GROUP_BASELINE = (f"trailing return over the horizon, and trailing {GROUP_VOLATILITY_BARS}-bar realised volatility, each "
                  "ranked across the group")
BASELINE_NAMES = {
    "forward_return": "trailing return over the horizon",
    "forward_relative_return": "trailing relative return over the horizon",
    "forward_volatility": "trailing 20-bar realised volatility",
    "forward_downside_volatility": "trailing 20-bar realised volatility",
    "forward_volume": "trailing mean volume over the last 20 bars",
}


# ---------- five-minute bars ----------

WINDOWS = ("bars", "to_close", "overnight")
INTRADAY_MAX_HORIZON = 78          # bars: one full regular session
SAME_SLOT_SESSIONS = 20            # the baseline: the same outcome at the same time of day, this many sessions back
SAME_SLOT_MINIMUM = 10             # ... of which at least this many must have one
WINDOW_NOTES = {
    "bars": "over the next `horizon` bars, entering at the next bar's open; the window runs on across the close "
            "into the next session (and over a weekend) when it reaches it",
    "to_close": "from the next bar's open to this session's last regular close; none at the session's last bar",
    "overnight": "from this session's last regular close to the next session's first regular open",
}
INTRADAY_NOTES = {
    ("forward_return", "bars"): "return of `symbol` from the next bar's open to the open `horizon` bars after it",
    ("forward_return", "to_close"): "return of `symbol` from the next bar's open to the last close of this session",
    ("forward_return", "overnight"): "return of `symbol` from this session's last close to the next session's "
                                     "first open (a dividend going ex that morning is in it)",
    ("forward_volatility", "bars"): "square root of the sum of squared bar-to-bar log returns of the closes over "
                                    "the next `horizon` bars (not annualised)",
    ("forward_volatility", "to_close"): "the same over the bars left in this session",
    ("forward_volatility", "overnight"): "absolute log change from this session's last close to the next session's "
                                         "first open",
    ("forward_downside_volatility", "bars"): "square root of the sum of squared bar-to-bar log returns of the closes "
                                             "over the next `horizon` bars, with rises counted as zero; 0 when no "
                                             "bar falls",
    ("forward_downside_volatility", "to_close"): "the same over the bars left in this session",
    ("forward_downside_volatility", "overnight"): "size of the log fall from this session's last close to the next "
                                                  "session's first open; 0 when it does not fall",
    ("forward_volume", "bars"): "mean split-adjusted volume of the next `horizon` bars",
    ("forward_volume", "to_close"): "mean split-adjusted volume of the bars left in this session",
}
INTRADAY_BASELINE = ("the same outcome at the same time of day (bars since the open), averaged over the previous "
                     f"{SAME_SLOT_SESSIONS} sessions where it was known by this bar")
INTRADAY_DOWNSIDE_BASELINE = INTRADAY_BASELINE.replace("the same outcome", "forward_volatility over the same window", 1)


@dataclass(frozen=True)
class OutcomeSpec:
    kind: str
    symbol: str
    horizon: int | None
    symbol_b: str | None = None
    window: str | None = None          # five-minute bars only: one of WINDOWS
    claim: str = "order"               # one of CLAIMS; "payoff" for RETURN_KINDS only

    def key(self) -> str:
        """Identifies the outcome: two signals target the same thing exactly when their keys
        are equal. It is a JSON list (kind, symbol, the second symbol if there is one, horizon),
        such as `["forward_relative_return","AAA","BBB",20]`, so no character in a symbol can
        make two outcomes look alike. (Joined with "-" and ":", the pair A-B and C had the same
        key as the pair A and B-C.)"""
        parts = [self.kind, self.symbol] + ([self.symbol_b] if self.symbol_b else []) + [self.horizon]
        if self.window is not None:        # five-minute bars: the window too, as in ["forward_return","AAA",null,"to_close"]
            parts.append(self.window)
        if self.claim != "order":          # an object, which no symbol, horizon or window can look like
            parts.append({"claim": self.claim})
        return json.dumps(parts, ensure_ascii=False, separators=(",", ":"))

    def as_dict(self) -> dict:
        d = {"kind": self.kind, "symbol": self.symbol}
        if self.window is not None:
            d["window"] = self.window
        if self.horizon is not None:
            d["horizon"] = self.horizon
        if self.symbol_b:
            d["symbol_b"] = self.symbol_b
        if self.claim != "order":
            d["claim"] = self.claim
        return d


def target_of(key: str | None) -> str | None:
    """An outcome key without its claim: what the signal predicts, however it is confirmed."""
    try:
        parts = json.loads(key)
    except (TypeError, ValueError):
        return key
    if isinstance(parts, list) and parts and isinstance(parts[-1], dict):
        return json.dumps(parts[:-1], ensure_ascii=False, separators=(",", ":"))
    return key


def _claim(doc: dict, problems: list[str]) -> str:
    claim = doc.get("claim", "order")
    if claim not in CLAIMS:
        problems.append(f"outcome.claim must be one of: {', '.join(CLAIMS)}")
    elif claim != "order" and doc.get("kind") in OUTCOME_KINDS and doc.get("kind") not in RETURN_KINDS:
        problems.append(f"outcome.claim '{claim}' is only for return outcomes: {', '.join(RETURN_KINDS)}")
    return claim


@dataclass(frozen=True)
class GroupSpec:
    """An outcome with one value per fund per bar: the later return of each fund of a group. The
    funds are kept in sorted order, so naming them in another order is the same outcome; the
    values of a group signal have one column per fund in this order wherever the engine holds
    them."""
    symbols: tuple[str, ...]
    horizon: int
    kind: str = GROUP_KIND

    def key(self) -> str:
        return json.dumps([self.kind, list(self.symbols), self.horizon], ensure_ascii=False, separators=(",", ":"))

    def as_dict(self) -> dict:
        return {"kind": self.kind, "symbols": list(self.symbols), "horizon": self.horizon}


def group_of(outcome) -> tuple[str, ...] | None:
    """The funds a trial's or a card's outcome ranks, in column order, or None for an outcome
    of one fund or one pair."""
    if not isinstance(outcome, dict) or outcome.get("kind") != GROUP_KIND:
        return None
    return tuple(outcome["symbols"])


def _parse_group(doc: dict, symbols: list[str], max_horizon: int, interval: str) -> GroupSpec:
    if interval == "5m":
        raise ValueError(f"{GROUP_KIND} is measured on daily bars only; on five-minute bars choose an outcome of one "
                         "fund or one pair")
    problems = []
    horizon, funds = doc.get("horizon"), doc.get("symbols")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or not 1 <= horizon <= max_horizon:
        problems.append(f"outcome.horizon must be a whole number of bars from 1 to {max_horizon}")
    if not isinstance(funds, list) or not all(isinstance(s, str) for s in funds):
        problems.append(f"{GROUP_KIND} needs outcome.symbols: a list of the {MIN_GROUP} to {MAX_GROUP} funds to rank")
    else:
        unknown = sorted({s[:40] for s in funds if s not in symbols})
        if unknown:
            problems.append(f"outcome.symbols names funds that are not in list_universe: {', '.join(unknown[:10])}")
        if len(set(funds)) != len(funds):
            problems.append("outcome.symbols names a fund more than once")
        if not MIN_GROUP <= len(funds) <= MAX_GROUP:
            problems.append(f"outcome.symbols must name {MIN_GROUP} to {MAX_GROUP} funds; it names {len(funds)}")
    if doc.get("claim", "order") != "order":
        problems.append(f"outcome.claim must be order, or left out, for {GROUP_KIND}: a ranking claims an order and "
                        "nothing else")
    other = sorted(str(k)[:40] for k in set(doc) - {"kind", "symbols", "horizon", "claim"})
    if other:
        problems.append(f"{GROUP_KIND} does not take outcome field(s): {', '.join(other[:10])}")
    if problems:
        raise ValueError("; ".join(problems))
    return GroupSpec(tuple(sorted(funds)), horizon)


def parse_outcome(doc, symbols: list[str], max_horizon: int = DEFAULT_MAX_HORIZON, interval: str = "1d") -> OutcomeSpec | GroupSpec:
    """Validate an outcome choice. Raises ValueError with a message for the caller that names
    everything wrong with it, not only the first thing. On five-minute bars (`interval` "5m")
    the outcome also names a window, and the horizon is in five-minute bars."""
    if isinstance(doc, dict) and doc.get("kind") == GROUP_KIND:
        return _parse_group(doc, symbols, max_horizon, interval)
    if interval == "5m":
        return _parse_intraday(doc, symbols)
    if not isinstance(doc, dict):
        raise ValueError("outcome is required: an object such as "
                         "{\"kind\": \"forward_return\", \"symbol\": \"...\", \"horizon\": 5}")
    problems = []
    kind = doc.get("kind")
    if kind not in OUTCOME_KINDS:
        problems.append(f"outcome.kind must be one of: {', '.join((*OUTCOME_KINDS, GROUP_KIND))}")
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
    claim = _claim(doc, problems)
    unknown = sorted(str(k)[:40] for k in set(doc) - {"kind", "symbol", "symbol_b", "horizon", "claim"})
    if unknown:
        problems.append(f"outcome has unknown field(s): {', '.join(unknown[:10])}")
    if problems:
        raise ValueError("; ".join(problems))
    return OutcomeSpec(kind, symbol, horizon, symbol_b if kind == "forward_relative_return" else None, claim=claim)


def _parse_intraday(doc, symbols: list[str]) -> OutcomeSpec:
    if not isinstance(doc, dict):
        raise ValueError("outcome is required: an object such as {\"kind\": \"forward_return\", \"symbol\": \"...\", "
                         "\"window\": \"to_close\"} or {..., \"window\": \"bars\", \"horizon\": 6}")
    problems = []
    kind = doc.get("kind")
    if kind not in OUTCOME_KINDS:
        problems.append(f"outcome.kind must be one of: {', '.join(OUTCOME_KINDS)}")
    window = doc.get("window", "bars")
    if window not in WINDOWS:
        problems.append(f"outcome.window must be one of: {', '.join(WINDOWS)}")
    elif kind == "forward_volume" and window == "overnight":
        problems.append("forward_volume has no overnight window: no regular-session volume trades between the close "
                        "and the next open")
    horizon = doc.get("horizon")
    if window == "bars":
        if isinstance(horizon, bool) or not isinstance(horizon, int) or not 1 <= horizon <= INTRADAY_MAX_HORIZON:
            problems.append(f"outcome.horizon must be a whole number of five-minute bars from 1 to "
                            f"{INTRADAY_MAX_HORIZON} with the window 'bars'")
    elif horizon is not None and window in WINDOWS:
        problems.append(f"outcome.horizon is only used with the window 'bars'; the window '{window}' sets its own end")
    symbol = doc.get("symbol")
    if symbol not in symbols:
        problems.append("outcome.symbol must be one of the symbols from list_universe")
    symbol_b = doc.get("symbol_b")
    if kind == "forward_relative_return":
        if symbol_b not in symbols or symbol_b == symbol:
            problems.append("forward_relative_return needs outcome.symbol_b: a second, different symbol")
    elif symbol_b is not None and kind in OUTCOME_KINDS:
        problems.append("outcome.symbol_b is only used with forward_relative_return")
    claim = _claim(doc, problems)
    unknown = sorted(str(k)[:40] for k in set(doc) - {"kind", "symbol", "symbol_b", "horizon", "window", "claim"})
    if unknown:
        problems.append(f"outcome has unknown field(s): {', '.join(unknown[:10])}")
    if problems:
        raise ValueError("; ".join(problems))
    return OutcomeSpec(kind, symbol, horizon if window == "bars" else None,
                       symbol_b if kind == "forward_relative_return" else None, window, claim)


def baseline_name(spec: OutcomeSpec | GroupSpec) -> str:
    if isinstance(spec, GroupSpec):
        return GROUP_BASELINE
    if spec.window is not None and spec.kind == "forward_downside_volatility":
        return INTRADAY_DOWNSIDE_BASELINE
    return INTRADAY_BASELINE if spec.window is not None else BASELINE_NAMES[spec.kind]


def outcome_menu(max_horizon: int = DEFAULT_MAX_HORIZON, interval: str = "1d") -> dict:
    if interval == "5m":
        kinds = []
        for k in OUTCOME_KINDS:
            base = "forward_return" if k == "forward_relative_return" else k
            windows = {w: INTRADAY_NOTES[(base, w)] for w in WINDOWS if (base, w) in INTRADAY_NOTES}
            if k == "forward_relative_return":
                windows = {w: f"{t}, minus the same for `symbol_b`" for w, t in windows.items()}
            kinds.append({"kind": k, "windows": windows,
                          "baseline": INTRADAY_DOWNSIDE_BASELINE if k == "forward_downside_volatility"
                          else INTRADAY_BASELINE})
        return {
            "kinds": kinds,
            "windows": WINDOW_NOTES,
            "claims": CLAIM_NOTES,
            "horizon": {"min": 1, "max": INTRADAY_MAX_HORIZON, "unit": "five-minute bars", "only_with_window": "bars"},
            "timing": "a signal value for a bar is computed once that bar has ended; outcomes start at the next bar",
            "missing": "a return has no outcome when its entry or exit price is missing (a `bars` return reads only "
                       "the two opens); volatility and volume have none when any bar inside the window is missing; "
                       "a window that runs past the end of the data has none; nothing is filled in",
            "example": {"kind": "forward_return", "symbol": "...", "window": "to_close"},
        }
    return {
        "kinds": [{"kind": k, "what": OUTCOME_NOTES[k], "baseline": BASELINE_NAMES[k]} for k in OUTCOME_KINDS]
        + [{"kind": GROUP_KIND, "what": GROUP_NOTE, "baseline": GROUP_BASELINE}],
        "horizon": {"min": 1, "max": int(max_horizon), "unit": "bars"},
        "claims": CLAIM_NOTES,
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


def forward_downside_volatility(close: np.ndarray, h: int) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan)
    if n > h:
        falls = np.minimum(_log_returns(close)[1:], 0.0)
        out[: n - h] = np.sqrt((_windows(falls, h) ** 2).mean(axis=1))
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
    if market.clock is not None:
        return intraday_values(market, spec)[0]
    h = spec.horizon
    if spec.kind == "forward_return":
        return forward_return(market.column(spec.symbol, "open"), h)
    if spec.kind == "forward_relative_return":
        return (forward_return(market.column(spec.symbol, "open"), h)
                - forward_return(market.column(spec.symbol_b, "open"), h))
    if spec.kind == "forward_volatility":
        return forward_volatility(market.column(spec.symbol, "close"), h)
    if spec.kind == "forward_downside_volatility":
        return forward_downside_volatility(market.column(spec.symbol, "close"), h)
    if spec.kind == "forward_volume":
        return forward_volume(market.column(spec.symbol, "volume"), h)
    raise ValueError(f"unknown outcome kind {spec.kind!r}")


def baseline_values(market: MarketData, spec: OutcomeSpec, close: np.ndarray | None = None) -> np.ndarray:
    """The baseline predictor for an outcome, one value per bar, known at that bar's close.
    `close` (five-minute bars, one fund) stands in for the fund's closes."""
    if market.clock is not None:
        if spec.kind == "forward_downside_volatility":
            spec = replace(spec, kind="forward_volatility")
        values, ends = intraday_values(market, spec, close)
        return same_slot_baseline(values, ends, market.clock["since_open"])
    h = spec.horizon
    if spec.kind == "forward_return":
        return trailing_return(market.column(spec.symbol, "close"), h)
    if spec.kind == "forward_relative_return":
        return (trailing_return(market.column(spec.symbol, "close"), h)
                - trailing_return(market.column(spec.symbol_b, "close"), h))
    if spec.kind in ("forward_volatility", "forward_downside_volatility"):
        return trailing_volatility(market.column(spec.symbol, "close"))
    if spec.kind == "forward_volume":
        return trailing_volume(market.column(spec.symbol, "volume"))
    raise ValueError(f"unknown outcome kind {spec.kind!r}")


# ---------- five-minute bars ----------
#
# Bar t has ended when its signal value is computed. With o, c, v the adjusted open, close and
# volume of each scheduled bar (NaN where the fund did not trade), L the last bar of t's session
# and r[u] = ln(c[u] / c[u-1]) (NaN unless both closes exist):
#
#   window "bars", horizon h      return      o[t+1+h] / o[t+1] - 1
#                                 volatility  sqrt(r[t+1]^2 + ... + r[t+h]^2)
#                                 volume      mean(v[t+1] .. v[t+h])
#   window "to_close" (t < L)     return      c[L] / o[t+1] - 1
#                                 volatility  sqrt(r[t+1]^2 + ... + r[L]^2)
#                                 volume      mean(v[t+1] .. v[L])
#   window "overnight"            return      o[L+1] / c[L] - 1     (L+1: the next session's first bar)
#                                 volatility  |ln(o[L+1] / c[L])|
#   forward_downside_volatility   the volatility of each window with min(r, 0) in place of r
#
# Positions count scheduled bars, so "h bars later" means the same for every fund and a window
# that reaches the close carries on at the next session's first bar, over a weekend if need be.
# Any missing price, return or volume in a window leaves that bar without an outcome, and so does
# a window that runs past the last bar of the data (the run's cap, or the end of the signal-test
# block): nothing is filled forward. c[L] is the last five-minute close of the session, the last
# trade before the closing auction; the official close, which a market-on-close order gets, is
# published after the session and is not used.


def _sum_over(x: np.ndarray, first: np.ndarray, last: np.ndarray) -> np.ndarray:
    """x[first] + ... + x[last] for each pair (inclusive), NaN if any is NaN or the range is empty
    or runs outside x."""
    n = len(x)
    ok = (first <= last) & (first >= 0) & (last < n)
    filled = np.where(np.isfinite(x), x, 0.0)
    total = np.concatenate(([0.0], np.cumsum(filled)))
    gaps = np.concatenate(([0], np.cumsum(~np.isfinite(x))))
    a, b = np.clip(first, 0, n), np.clip(last + 1, 0, n)
    out = np.where(ok & (gaps[b] - gaps[a] == 0), total[b] - total[a], np.nan)
    return out


def _at(x: np.ndarray, idx: np.ndarray) -> np.ndarray:
    ok = (idx >= 0) & (idx < len(x))
    out = np.full(len(idx), np.nan)
    out[ok] = x[idx[ok]]
    return out


def _intraday_one(market: MarketData, symbol: str, kind: str, window: str, h: int | None,
                  close: np.ndarray | None = None) -> np.ndarray:
    n = len(market)
    t = np.arange(n)
    last = t + market.clock["to_close"]                 # the last bar of each bar's session
    o, c = market.column(symbol, "open"), market.column(symbol, "close") if close is None else close
    with np.errstate(divide="ignore", invalid="ignore"):
        if kind in ("forward_return", "forward_relative_return"):
            if window == "bars":
                return _at(o, t + 1 + h) / _at(o, t + 1) - 1.0
            if window == "to_close":
                return np.where(t < last, _at(c, last) / _at(o, t + 1) - 1.0, np.nan)
            return _at(o, last + 1) / _at(c, last) - 1.0
        if kind in ("forward_volatility", "forward_downside_volatility"):
            falls = kind == "forward_downside_volatility"
            if window == "overnight":
                gap = np.log(_at(o, last + 1) / _at(c, last))
                return np.abs(np.minimum(gap, 0.0) if falls else gap)
            r = np.full(n, np.nan)
            r[1:] = np.log(c[1:] / c[:-1])
            if falls:
                r = np.minimum(r, 0.0)
            stop = t + h if window == "bars" else np.where(t < last, last, -1)
            return np.sqrt(_sum_over(r * r, t + 1, stop))
        if kind == "forward_volume":
            v = market.column(symbol, "volume")
            stop = t + h if window == "bars" else np.where(t < last, last, -1)
            return _sum_over(v, t + 1, stop) / (stop - t)
    raise ValueError(f"unknown outcome kind {kind!r}")


def outcome_ends(market: MarketData, spec: OutcomeSpec) -> np.ndarray:
    """The last bar each five-minute outcome reads (its exit), by position: what must have ended
    before the outcome is known."""
    t = np.arange(len(market))
    last = t + market.clock["to_close"]
    if spec.window == "bars":
        return t + 1 + spec.horizon if spec.kind in ("forward_return", "forward_relative_return") else t + spec.horizon
    if spec.window == "to_close":
        return last
    return last + 1


def intraday_values(market: MarketData, spec: OutcomeSpec,
                    close: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """A five-minute outcome per bar (NaN where there is none), and the position of the last bar
    each one reads."""
    values = _intraday_one(market, spec.symbol, spec.kind, spec.window, spec.horizon, close)
    if spec.kind == "forward_relative_return":
        values = values - _intraday_one(market, spec.symbol_b, spec.kind, spec.window, spec.horizon)
    return values, outcome_ends(market, spec)


def same_slot_baseline(values: np.ndarray, ends: np.ndarray, since_open: np.ndarray,
                       sessions: int = SAME_SLOT_SESSIONS, minimum: int = SAME_SLOT_MINIMUM) -> np.ndarray:
    """At bar t: the mean of the outcome at the same slot (bars since the open) of the previous
    `sessions` sessions that have that slot, using only those whose window had ended by bar t
    (a long window from yesterday may still be open), and only when at least `minimum` of them
    have an outcome. Nothing of bar t's own window is in it."""
    out = np.full(len(values), np.nan)
    for slot in np.unique(since_open):
        idx = np.flatnonzero(since_open == slot)
        if len(idx) < 2:
            continue
        pad = np.full(sessions, np.nan)
        y = _windows(np.concatenate((pad, values[idx])), sessions)[:len(idx)]       # row j: entries j-20 .. j-1
        e = _windows(np.concatenate((np.full(sessions, np.iinfo(np.int64).max), ends[idx])), sessions)[:len(idx)]
        ok = np.isfinite(y) & (e <= idx[:, None])
        count = ok.sum(axis=1)
        total = np.where(ok, y, 0.0).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[idx] = np.where(count >= minimum, total / count, np.nan)
    return out


def session_spans(market: MarketData, spec: OutcomeSpec) -> tuple[np.ndarray, np.ndarray]:
    """Per bar of a five-minute market: the ordinal of its session (0 for the first session of
    the market) and of the session of the last bar its outcome reads."""
    _days, sessions = np.unique(market.clock["session"], return_inverse=True)
    sessions = sessions.astype(np.int64)
    ends = np.clip(outcome_ends(market, spec), 0, len(market) - 1)
    return sessions, sessions[ends]


def time_units(market: MarketData, spec: OutcomeSpec, start: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """For bars `start` onwards: each bar's unit of time, counted from the first, and how many
    units its outcome's window spans. A unit is a bar, or a session on five-minute bars."""
    if market.clock is None:
        return np.arange(len(market) - start), np.full(len(market) - start, spec.horizon)
    first, last = (a[start:] for a in session_spans(market, spec))
    return first - first[0], last - first + 1
