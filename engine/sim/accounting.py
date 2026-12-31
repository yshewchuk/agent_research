"""Whole-share accounting on daily and five-minute bars.

Daily bars: decide at a close, trade at the following open.
Five-minute bars: decide only on the declared schedule (using completed bars), size whole shares
from the latest known marks, hold the order across `placement_bars` (adjusted for splits), and
fill at the target bar's open. Idle cash earns interest once per session, orders are limited per
rolling five sessions, and opening bars may carry a wider half-spread multiplier.

The market already aligns the raw prices and dividends with the strategy's calendar.
Only splits need an extra table. Trading never reads an adjusted price.
"""
from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from fractions import Fraction
from numbers import Real

import numpy as np
import pandas as pd

from engine.sandbox.fills import DEFAULT_PLACEMENT_BARS, fill_bar
from engine.sandbox.market import MarketData, build_market, day_keys, market_from_columns
from engine.sandbox.strategy import Trades
from .decisions import Decision, DecisionSource, Holdings
from .schedule import Schedule, parse_schedule

DEFAULT_OPEN_SPREAD_BARS = 6
DEFAULT_OPEN_SPREAD_MULTIPLIER = 2.0
_MINUTES_PER_DAY = 1440
_BAR_MINUTES = 5


def _decimal(value) -> Decimal:
    """Keep decimal amounts through sizing and settlement. In binary floating point,
    even floor(0.29 * 100) would lose a share. The public series are floats.
    """
    return Decimal(str(value))


@dataclass(frozen=True)
class Cost:
    rate: float                 # fraction of the open paid on either side (daily / regular hours)
    per_order: float
    per_share: float
    open_rate: float | None = None    # fraction paid on either side during the first open_bars of a session
    open_bars: int = 0                # opening bars where open_rate applies (since_open <= open_bars)


def load_costs(settings: Mapping, funds: Iterable[str]) -> dict[str, Cost]:
    """Read the mapping from costs.yaml. spread_bps is already the half-spread.

    Optional five-minute settings (ignored on daily bars):
      open_spread_bars         number of opening five-minute bars with wider spread (default 6)
      open_spread_multiplier   multiplier on the half-spread during those bars (default 2.0)
    """
    def amount(value):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
            raise ValueError("costs must be finite non-negative numbers")
        return float(value)

    per_order = amount(settings.get("commission_per_order", 0))
    per_share = amount(settings.get("commission_per_share", 0))
    spread = amount(settings.get("spread_bps", 0))
    slippage = amount(settings.get("slippage_bps", 0))
    overrides = settings.get("spread_bps_by_fund", {})
    if not isinstance(overrides, Mapping):
        raise ValueError("spread_bps_by_fund must be a mapping")
    open_bars = settings.get("open_spread_bars", DEFAULT_OPEN_SPREAD_BARS)
    if open_bars is None:
        open_bars = DEFAULT_OPEN_SPREAD_BARS
    if isinstance(open_bars, bool) or not isinstance(open_bars, int) or open_bars < 0:
        raise ValueError("open_spread_bars must be a non-negative integer")
    open_mult = settings.get("open_spread_multiplier", DEFAULT_OPEN_SPREAD_MULTIPLIER)
    if open_mult is None:
        open_mult = DEFAULT_OPEN_SPREAD_MULTIPLIER
    if isinstance(open_mult, bool) or not isinstance(open_mult, Real) or not math.isfinite(open_mult) or open_mult < 1:
        raise ValueError("open_spread_multiplier must be a finite number of at least 1")
    open_mult_f = float(open_mult)
    costs = {}
    for fund in funds:
        half = amount(overrides.get(fund, spread))
        rate = (half + slippage) / 10_000
        open_rate = (half * open_mult_f + slippage) / 10_000
        costs[fund] = Cost(rate, per_order, per_share, open_rate=open_rate, open_bars=open_bars)
    return costs


@dataclass(frozen=True)
class Inputs:
    market: MarketData
    tradeable: tuple[str, ...]
    splits: dict[int, dict[str, Fraction]]  # new shares per old share
    costs: dict[str, Cost]
    cash_returns: np.ndarray


def _split_events(market: MarketData, splits):
    """Like build_market, move an event on a missing day to the next bar of that fund.

    Keep ratios exact. Multiplying by a rounded reciprocal could turn a whole share
    into a fraction just below one, paid out as cash.
    """
    events = {}
    if splits is None:
        return events
    if isinstance(splits, Mapping):
        raw_tickers = np.asarray(splits["ticker"])
        if len(raw_tickers) == 0:
            return events
        if raw_tickers.dtype.kind in "iu":
            tickers = [market.symbols[int(c)] for c in raw_tickers]
        else:
            tickers = raw_tickers.tolist()
        keys = np.asarray(splits["known_date"], dtype=np.int64)
        old = np.asarray(splits["split_from"], dtype=float)
        new = np.asarray(splits["split_to"], dtype=float)
    else:
        if not len(splits):
            return events
        tickers = splits["ticker"]
        if market.clock is None:
            keys, _ = day_keys(splits["known_date"])
        else:
            kd = splits["known_date"]
            arr = kd.to_numpy() if hasattr(kd, "to_numpy") else np.asarray(kd)
            if arr.dtype.kind in "iu":
                keys = arr.astype(np.int64)
            else:
                d_keys, _ = day_keys(kd)
                keys = d_keys * _MINUTES_PER_DAY
        old = pd.to_numeric(splits["split_from"], errors="coerce").to_numpy(float, na_value=np.nan)
        new = pd.to_numeric(splits["split_to"], errors="coerce").to_numpy(float, na_value=np.nan)
    rows = {s: np.flatnonzero(np.isfinite(market.column(s, "raw_close"))) for s in market.symbols}
    for s, day, f, t in zip(tickers, keys, old, new):
        if s not in rows or not (0 < f < math.inf and 0 < t < math.inf):
            continue
        bars = rows[s]
        i = np.searchsorted(market.keys[bars], day)
        if 0 < i < len(bars):
            on_bar = events.setdefault(int(bars[i]), {})
            on_bar[s] = on_bar.get(s, 1) * Fraction(str(t)) / Fraction(str(f))
    return events


def _intraday_cash_returns(market: MarketData, cash_returns) -> np.ndarray:
    """Convert a scalar, per-session, or already-placed per-bar cash return into a per-bar array
    that is non-zero only on session-opening bars."""
    sess = market.clock["session"]
    n = len(market)
    starts = np.flatnonzero(np.concatenate(([True], sess[1:] != sess[:-1])))
    arr = np.asarray(cash_returns, dtype=float)
    if arr.ndim == 0:
        val = float(arr)
        if not math.isfinite(val) or val < -1:
            raise ValueError("expected a finite cash return of at least -1")
        rates = np.zeros(n, dtype=float)
        rates[starts] = val
        return rates
    if arr.ndim != 1 or not np.isfinite(arr).all() or (arr < -1).any():
        raise ValueError("expected finite cash returns of at least -1")
    if len(arr) == len(starts):
        rates = np.zeros(n, dtype=float)
        rates[starts] = arr
        return rates
    if len(arr) == n:
        non_start = np.ones(n, dtype=bool)
        non_start[starts] = False
        if np.any(arr[non_start] != 0.0):
            raise ValueError("idle cash earns interest once per session, not on intraday bars")
        return arr.copy()
    raise ValueError(f"expected a scalar, one cash return per session ({len(starts)}), or per bar ({n})")


def inputs_from_market(market: MarketData, splits=None, *, tradeable: Iterable[str] | None = None,
                       costs: Mapping | None = None, cash_returns=0.0) -> Inputs:
    """Build simulation inputs from an already constructed MarketData (daily or five-minute)."""
    funds = tuple(market.symbols if tradeable is None else tradeable)
    if len(set(funds)) != len(funds) or not set(funds) <= set(market.symbols):
        raise ValueError("tradeable funds must be distinct and known to the market")
    for fund in funds:
        prices = market.column(fund, "raw_open")[np.isfinite(market.column(fund, "raw_close"))]
        if not np.isfinite(prices).all() or (prices <= 0).any():
            raise ValueError(f"expected positive open prices for {fund!r}")
    if market.clock is None:
        rates = np.array(cash_returns, dtype=float)
        if rates.ndim == 0:
            rates = np.full(len(market), float(rates))
        if rates.shape != (len(market),) or not np.isfinite(rates).all() or (rates < -1).any():
            raise ValueError("expected one finite cash return of at least -1 per bar")
    else:
        rates = _intraday_cash_returns(market, cash_returns)
    return Inputs(market, funds, _split_events(market, splits), load_costs(costs or {}, funds), rates)


def build_inputs(bars, splits=None, dividends=None, *, tradeable: Iterable[str] | None = None,
                 costs: Mapping | None = None, cash_returns=0.0, store_kind="real", symbols=None,
                 clock: dict | None = None, through: date | None = None) -> Inputs:
    """Curated tables, cost settings and cash returns (per bar on daily; scalar or per session on
    five-minute bars).

    Accepts daily curated bars, curated five-minute bars (`bars_5m` carrying `bar_end`), or
    minute-keyed bars paired with an explicit `clock` dict matching `build_market`.
    Supply the tradeable list when the market also contains reference series.
    """
    if clock is None and isinstance(bars, pd.DataFrame) and "bar_end" in bars.columns:
        from engine.intraday import job_data as intraday_job_data

        data = intraday_job_data(bars, splits, dividends, store_kind=store_kind, through=through)
        if symbols is None:
            market = data.market()
            split_table = data.splits
        else:
            sym_list = list(symbols)
            if len(set(sym_list)) != len(sym_list) or not set(data.symbols) <= set(sym_list):
                raise ValueError("the list of symbols must name each symbol once and include every symbol that has bars")
            remap = np.array([sym_list.index(s) for s in data.symbols], dtype=np.int32)
            bars_c = {**data.bars, "ticker": remap[data.bars["ticker"]]}
            split_table = {**data.splits, "ticker": remap[data.splits["ticker"]]}
            divs_c = {**data.dividends, "ticker": remap[data.dividends["ticker"]]}
            market = market_from_columns(sym_list, True, store_kind, bars_c, split_table, divs_c, clock=data.clock)
        return inputs_from_market(market, splits=split_table, tradeable=tradeable,
                                  costs=costs, cash_returns=cash_returns)
    market = build_market(bars, splits, dividends, store_kind=store_kind, symbols=symbols, clock=clock)
    return inputs_from_market(market, splits=splits, tradeable=tradeable, costs=costs, cash_returns=cash_returns)


@dataclass(frozen=True)
class Fill:
    bar: int
    fund: str
    shares: int                 # positive for a buy, negative for a sale
    price: float                # price per share including spread and slippage
    cost: float                 # total cost in cash, including commissions
    time: pd.Timestamp | None = None      # fill bar's open time on five-minute bars; None on daily
    decision_bar: int | None = None       # bar whose decision generated the order; None on daily


@dataclass(frozen=True)
class Unfilled:
    bar: int
    fund: str
    shares: int
    reason: str
    time: pd.Timestamp | None = None      # attempted fill bar's open time (or session close); None on daily
    decision_bar: int | None = None       # bar whose decision generated the order; None on daily


@dataclass(frozen=True)
class FlatBreach:
    bar: int                              # last bar of the session in market coordinates
    session: pd.Timestamp                 # session date
    shares: dict[str, int]                # non-zero holdings still open at the close


@dataclass
class Simulation:
    start: int
    shares: pd.DataFrame
    weights: pd.DataFrame
    cash: pd.Series
    equity: pd.Series
    fills: list[Fill]
    unfilled: list[Unfilled]
    dividends: pd.Series
    interest: pd.Series
    cash_returns: pd.Series
    interval: str = "1d"
    starting_cash: float | None = None
    placement_bars: int | None = None
    schedule: Schedule | None = None
    session_equity: pd.Series | None = None
    session_cash: pd.Series | None = None
    session_cash_returns: pd.Series | None = None
    orders_per_week: pd.Series | None = None
    sessions_with_holdings: pd.DatetimeIndex | None = None
    flat_breaches: list[FlatBreach] = field(default_factory=list)
    total_cost: float | None = None
    # daily bars: after each bar's close, the whole shares ordered for the next open
    orders: list[dict[str, int]] = field(default_factory=list)
    # five-minute bars: by the bar of the decision, the whole shares it ordered
    ordered_at: dict[int, dict[str, int]] = field(default_factory=dict)


class RuleBreach(ValueError):
    def __init__(self, bar: int, rule: str, detail: str):
        self.bar = bar
        self.rule = rule
        self.detail = detail
        super().__init__(f"bar {bar}: {rule}: {detail}")

    def __reduce__(self):                        # so that it can come from another process
        return type(self), (self.bar, self.rule, self.detail), self.__dict__


class _Trades:
    """What each fund held now was bought for and when, and when a fund held before was sold out, from the fills the
    account really had (`State.position` and `State.bars_since_sold` in engine/sandbox/strategy.py).

    The average price is kept on the scale of the adjusted close, which is what a strategy compares it with. A fill is
    put on that scale with its own bar's adjusted close / raw close: a strategy is next asked after that close. Since
    adjusted prices are carried forward from the first bar, no later split or dividend changes a price already there.
    So a split moves nothing here, and a dividend shows as a gain in the closes that follow. A purchase that adds to a
    position moves the average, by shares, and a sale of a part moves nothing. Both leave the day it was opened.

    Changes are only noted down as they happen. They are worked out when a source asks, so that a run of the engine's
    own rules never has the adjusted prices of a large market made for it.
    """

    def __init__(self, market: MarketData):
        self.market = market
        self.noted: list[tuple[int, str, int, int, float]] = []      # bar, fund, shares before and after, price paid
        self.told: Trades = ({}, {})

    def note(self, bar: int, fund: str, before: int, after: int, price: float = 0.0) -> None:
        self.noted.append((bar, fund, before, after, price))

    def fill(self, fill: Fill, after: int) -> None:
        self.note(fill.bar, fill.fund, after - fill.shares, after, fill.price)

    def now(self) -> Trades:
        """What is so after the last fill (`Holdings._trades`): the same object until something changes."""
        if self.noted:
            held, sold = map(dict, self.told)
            for bar, fund, before, after, price in self.noted:
                if not after:
                    held.pop(fund, None)
                    sold[fund] = bar
                elif after > before:
                    scale = self.market.column(fund, "close")[bar] / self.market.column(fund, "raw_close")[bar]
                    average, opened = held.get(fund, (0.0, bar))
                    held[fund] = float((average * before + price * scale * (after - before)) / after), opened
                    sold.pop(fund, None)
            self.noted.clear()
            self.told = held, sold
        return self.told


def _targets(bar: int, decision: Decision, inputs: Inputs, shares) -> dict[str, float] | None:
    """Check a decision when it is made. None leaves the holdings alone."""
    if decision is None:
        return None
    if not isinstance(decision, Mapping):
        raise RuleBreach(bar, "decision", "expected a mapping of fund to weight or None")
    weights = {}
    for fund, weight in decision.items():
        if fund not in inputs.market.symbols:
            raise RuleBreach(bar, "unknown_fund", f"unknown fund {fund!r}")
        if fund not in shares:
            raise RuleBreach(bar, "tradeable", f"{fund!r} is not tradeable")
        if isinstance(weight, bool) or not isinstance(weight, Real) or not math.isfinite(weight):
            raise RuleBreach(bar, "finite_weight", f"{fund!r} needs a finite numeric weight")
        if weight < 0:
            raise RuleBreach(bar, "long_only", f"negative weight for {fund!r}")
        weights[fund] = float(weight)
    if any(w > 1 + 1e-9 for w in weights.values()) or math.fsum(weights.values()) > 1 + 1e-9:
        raise RuleBreach(bar, "no_margin", "weights sum to more than 1")
    return weights


def _orders(bar: int, weights: dict[str, float] | None, closes, shares, equity):
    """Turn checked target weights into share orders at this close."""
    if weights is None:
        return {}
    orders = {}
    for fund, held in shares.items():
        close = closes[fund][bar]
        if math.isfinite(close):
            target = int(_decimal(weights[fund]) * equity // _decimal(close)) if fund in weights else 0
            if target != held:
                orders[fund] = target - held
    return orders


def random_misses(probability: float, seed: int | None = None) -> Callable[[int, str, int], bool]:
    """Drop each order independently with this probability, drawing in order of placement."""
    if isinstance(probability, bool) or not isinstance(probability, Real) or not 0 <= probability <= 1:
        raise ValueError("the probability of a missed order must be between 0 and 1")
    rng = np.random.default_rng(seed)
    return lambda bar, fund, shares: bool(rng.random() < probability)


def _fill(bar: int, fund: str, quantity: int, price: float, cost: Cost, *,
          rate: float | None = None, time: pd.Timestamp | None = None,
          decision_bar: int | None = None) -> tuple[Fill, Decimal]:
    """The execution and its signed change to cash."""
    raw = _decimal(price)
    spread = raw * _decimal(cost.rate if rate is None else rate)
    paid = raw + spread if quantity > 0 else raw - spread
    commission = _decimal(cost.per_order) + abs(quantity) * _decimal(cost.per_share)
    expense = abs(quantity) * spread + commission
    return Fill(bar, fund, quantity, float(paid), float(expense), time=time, decision_bar=decision_bar), (
        -quantity * paid - commission
    )


def _affordable(bar, buys, cash, opens, costs):
    """Cut every buy by the same factor and pay commissions only on actual fills."""
    def basket(factor):
        fills, total = [], Decimal(0)
        for fund, requested in buys.items():
            quantity = math.floor(requested * factor)
            if quantity:
                fill, change = _fill(bar, fund, quantity, opens[fund][bar], costs[fund])
                fills.append(fill)
                total -= change
        return fills, total

    fills, total = basket(1)
    if total <= cash:
        return fills, total
    factor = Fraction(cash) / Fraction(total)
    fills, total = basket(factor)
    if total <= cash:
        return fills, total

    # A flat commission doesn't shrink with the order. If the cut still leaves
    # a shortfall, find the largest smaller common factor the cash can cover.
    low, high = 0.0, float(factor)
    best = ([], Decimal(0))
    while low < (mid := (low + high) / 2) < high:
        fills, total = basket(mid)
        if total <= cash:
            low, best = mid, (fills, total)
        else:
            high = mid
    return best


def _trade(bar, orders, shares, cash, opens, costs, fills, unfilled):
    buys = {}
    for fund, quantity in orders.items():
        if quantity == 0:
            continue
        price = opens[fund][bar]
        if not math.isfinite(price):
            unfilled.append(Unfilled(bar, fund, quantity, "missing_bar"))
        elif quantity < 0:
            fill, change = _fill(bar, fund, quantity, price, costs[fund])
            fills.append(fill)
            shares[fund] += quantity
            cash += change
        else:
            buys[fund] = quantity
    if cash < 0:
        raise RuleBreach(bar, "no_margin", "cash cannot cover sale commissions")
    if buys:
        purchases, total = _affordable(bar, buys, cash, opens, costs)
        for fill in purchases:
            shares[fill.fund] += fill.shares
            buys[fill.fund] -= fill.shares
        fills.extend(purchases)
        cash -= total
        for fund, remainder in buys.items():
            if remainder:
                unfilled.append(Unfilled(bar, fund, remainder, "cash"))
    return cash


def _effective_rate(cost: Cost, since_open: int) -> float:
    if cost.open_rate is not None and since_open <= cost.open_bars:
        return cost.open_rate
    return cost.rate


def _affordable_intraday(bar, offset, buys, cash, open_mat, fund_idx, costs, since_open, fill_time):
    """Proportional cash cut on five-minute bars, preserving fill times, decision bars and
    time-of-day cost rates."""
    def basket(factor):
        fills, total = [], Decimal(0)
        for fund, (requested, dec_bar) in buys.items():
            quantity = math.floor(requested * factor)
            if quantity:
                cost = costs[fund]
                fill, change = _fill(bar, fund, quantity, open_mat[offset, fund_idx[fund]], cost,
                                     rate=_effective_rate(cost, since_open), time=fill_time, decision_bar=dec_bar)
                fills.append(fill)
                total -= change
        return fills, total

    fills, total = basket(1)
    if total <= cash:
        return fills, total
    factor = Fraction(cash) / Fraction(total)
    fills, total = basket(factor)
    if total <= cash:
        return fills, total

    low, high = 0.0, float(factor)
    best = ([], Decimal(0))
    while low < (mid := (low + high) / 2) < high:
        fills, total = basket(mid)
        if total <= cash:
            low, best = mid, (fills, total)
        else:
            high = mid
    return best


def _trade_intraday(bar, offset, due, shares, cur_shares, fund_idx, cash, open_mat, costs, since_open,
                    fill_time, fills, unfilled):
    buys = {}
    for fund, (quantity, dec_bar) in due.items():
        if quantity == 0:
            continue
        j = fund_idx[fund]
        price = open_mat[offset, j]
        if not math.isfinite(price):
            unfilled.append(Unfilled(bar, fund, quantity, "missing_bar", time=fill_time, decision_bar=dec_bar))
        elif quantity < 0:
            sell_qty = max(quantity, -cur_shares[j])
            if sell_qty == 0:
                continue
            cost = costs[fund]
            fill, change = _fill(bar, fund, sell_qty, price, cost,
                                 rate=_effective_rate(cost, since_open), time=fill_time, decision_bar=dec_bar)
            fills.append(fill)
            cur_shares[j] += sell_qty
            shares[fund] = cur_shares[j]
            cash += change
        else:
            buys[fund] = (quantity, dec_bar)
    if cash < 0:
        raise RuleBreach(bar, "no_margin", "cash cannot cover sale commissions")
    if buys:
        purchases, total = _affordable_intraday(bar, offset, buys, cash, open_mat, fund_idx, costs, since_open,
                                                fill_time)
        bought = {}
        for fill in purchases:
            j = fund_idx[fill.fund]
            cur_shares[j] += fill.shares
            shares[fill.fund] = cur_shares[j]
            bought[fill.fund] = fill.shares
        fills.extend(purchases)
        cash -= total
        for fund, (requested, dec_bar) in buys.items():
            remainder = requested - bought.get(fund, 0)
            if remainder:
                unfilled.append(Unfilled(bar, fund, remainder, "cash", time=fill_time, decision_bar=dec_bar))
    return cash


def _forward_marks(market: MarketData, cols: list[int], start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
    """(close_mat, marks) over [start, stop) for tradeable columns.

    `marks[i, j]` is the most recent finite raw close of fund j at or before bar `start + i`,
    or 0.0 if the fund has never had a finite close yet.
    """
    n_bars = stop - start
    n_funds = len(cols)
    if n_funds == 0:
        empty = np.empty((n_bars, 0), dtype=np.float64)
        return empty, empty
    all_close = market.arrays["raw_close"]
    close_mat = all_close[start:stop][:, cols]
    init_mark = np.zeros(n_funds, dtype=np.float64)
    if start > 0:
        prior = all_close[:start][:, cols]
        for j in range(n_funds):
            seen = np.flatnonzero(np.isfinite(prior[:, j]))
            if len(seen):
                init_mark[j] = prior[seen[-1], j]
    finite = np.isfinite(close_mat)
    row_idx = np.where(finite, np.arange(n_bars, dtype=np.int64)[:, None], -1)
    np.maximum.accumulate(row_idx, axis=0, out=row_idx)
    marks = np.where(row_idx >= 0, close_mat[np.maximum(row_idx, 0), np.arange(n_funds)], init_mark)
    return close_mat, marks


def _simulate_intraday(inputs: Inputs, source: DecisionSource, *, starting_cash: float,
                       start: int, stop: int, schedule: Schedule, placement_bars: int,
                       enforce_flat: bool,
                       limit: int | None, miss: Callable[[int, str, int], bool] | None,
                       placed: Mapping[int, Mapping[str, int]] | None = None) -> Simulation:
    market = inputs.market
    funds = inputs.tradeable
    n_bars = stop - start
    n_funds = len(funds)
    cols = [market._col[f] for f in funds]
    fund_idx = {f: j for j, f in enumerate(funds)}

    keys = market.keys
    clock_session = market.clock["session"]
    since_open = market.clock["since_open"]
    to_close = market.clock["to_close"]

    sess_slice = clock_session[start:stop]
    is_sess_start = np.concatenate(([True], sess_slice[1:] != sess_slice[:-1]))
    sess_start_offs = np.flatnonzero(is_sess_start)
    sess_end_offs = np.concatenate((sess_start_offs[1:] - 1, [n_bars - 1]))
    unique_sessions = sess_slice[sess_start_offs]
    n_sessions = len(unique_sessions)
    session_idx_arr = np.cumsum(is_sess_start, dtype=np.int64) - 1

    rates = inputs.cash_returns[start:stop].copy()
    rates[0] = 0.0

    open_mat = market.arrays["raw_open"][start:stop][:, cols] if n_funds else np.empty((n_bars, 0), dtype=np.float64)
    div_mat = market.arrays["dividend"][start:stop][:, cols] if n_funds else np.empty((n_bars, 0), dtype=np.float64)
    close_mat, marks = _forward_marks(market, cols, start, stop)

    decision_mask = schedule.mask(market, start, stop)
    if n_funds:
        div_bars = np.any((div_mat != 0.0) & np.isfinite(div_mat) & np.isfinite(close_mat), axis=1)
    else:
        div_bars = np.zeros(n_bars, dtype=bool)
    split_bars = np.zeros(n_bars, dtype=bool)
    for b in inputs.splits:
        if start <= b < stop:
            split_bars[b - start] = True
    interest_bars = rates != 0.0
    close_bars = to_close[start:stop] == 0
    event_offs = np.flatnonzero(decision_mask | div_bars | split_bars | interest_bars | close_bars)

    shares_arr = np.empty((n_bars, n_funds), dtype=np.int64)
    weights_arr = np.zeros((n_bars, n_funds), dtype=np.float64)
    cash_arr = np.empty(n_bars, dtype=np.float64)
    equity_arr = np.empty(n_bars, dtype=np.float64)
    income_arr = np.zeros(n_bars, dtype=np.float64)
    interest_arr = np.zeros(n_bars, dtype=np.float64)

    cash = _decimal(starting_cash)
    cur_shares = [0] * n_funds
    shares = dict.fromkeys(funds, 0)
    pending: dict[int, dict[str, tuple[int, int]]] = {}   # fill_bar -> {fund: (qty, decision_bar)}
    in_flight: dict[str, int] = {}                        # fund -> fill_bar
    trades = _Trades(market)
    fills: list[Fill] = []
    fill_sessions: list[int] = []
    unfilled: list[Unfilled] = []
    ended_with_holdings: list[int] = []                    # places in the session index
    flat_breaches: list[FlatBreach] = []
    ordered_at: dict[int, dict[str, int]] = {}

    i = 0
    ev_pos = 0
    n_events = len(event_offs)
    while i < n_bars:
        next_ev = int(event_offs[ev_pos]) if ev_pos < n_events else n_bars
        if pending:
            next_fill = min(pending) - start
            if next_fill < next_ev:
                next_ev = next_fill
        if next_ev > i:
            shares_arr[i:next_ev] = cur_shares
            cash_arr[i:next_ev] = float(cash)
            i = next_ev
            if i >= n_bars:
                break
        if ev_pos < n_events and int(event_offs[ev_pos]) == i:
            ev_pos += 1
        bar = start + i

        r = rates[i]
        if r != 0.0:
            earned = cash * _decimal(r)
            interest_arr[i] = float(earned)
            cash += earned

        if split_bars[i]:
            for fund, ratio in inputs.splits[bar].items():
                j = fund_idx.get(fund)
                if j is None:
                    continue
                if cur_shares[j]:
                    whole, fraction = divmod(cur_shares[j] * ratio, 1)
                    if not whole:                    # less than one new share: paid out below
                        trades.note(bar, fund, cur_shares[j], 0)
                    cur_shares[j] = whole
                    shares[fund] = whole
                    if fraction:
                        cash += _decimal(open_mat[i, j]) * fraction.numerator / fraction.denominator
                if fund in in_flight:
                    fb = in_flight[fund]
                    qty, dec_bar = pending[fb][fund]
                    new_qty = int(qty * ratio)       # toward zero, even on a sale
                    if new_qty == 0:
                        del pending[fb][fund]
                        if not pending[fb]:
                            del pending[fb]
                        del in_flight[fund]
                    else:
                        pending[fb][fund] = (new_qty, dec_bar)

        if div_bars[i]:
            paid = Decimal(0)
            for j in range(n_funds):
                if cur_shares[j] and math.isfinite(close_mat[i, j]):
                    d = div_mat[i, j]
                    if d and math.isfinite(d):
                        paid += cur_shares[j] * _decimal(d)
            if paid:
                income_arr[i] = float(paid)
                cash += paid

        due = pending.pop(bar, None)
        if due:
            fill_time = pd.Timestamp(int(keys[bar] - _BAR_MINUTES), unit="m")
            for fund in due:
                del in_flight[fund]
            if miss is not None:
                for fund in list(due):
                    qty, dec_bar = due[fund]
                    j = fund_idx[fund]
                    if qty and math.isfinite(open_mat[i, j]) and miss(bar, fund, qty):
                        unfilled.append(Unfilled(bar, fund, qty, "missed", time=fill_time, decision_bar=dec_bar))
                        del due[fund]
            so = int(since_open[bar])
            before_fills = len(fills)
            cash = _trade_intraday(bar, i, due, shares, cur_shares, fund_idx, cash, open_mat,
                                   inputs.costs, so, fill_time, fills, unfilled)
            if len(fills) > before_fills:
                for fill in fills[before_fills:]:
                    trades.fill(fill, shares[fill.fund])
                s_idx = int(session_idx_arr[i])
                fill_sessions.extend([s_idx] * (len(fills) - before_fills))
                if limit is not None and len(fill_sessions) > limit and fill_sessions[-limit - 1] >= s_idx - 4:
                    raise RuleBreach(bar, "max_orders_per_week", f"more than {limit} fills in five sessions")

        shares_arr[i] = cur_shares
        cash_arr[i] = float(cash)

        if decision_mask[i]:
            total_val = Decimal(0)
            vals: dict[int, Decimal] = {}
            for j in range(n_funds):
                if cur_shares[j]:
                    v = cur_shares[j] * _decimal(marks[i, j])
                    vals[j] = v
                    total_val += v
            equity_dec = cash + total_val
            eq_f = float(equity_dec)
            equity_arr[i] = eq_f
            weight = dict.fromkeys(funds, 0.0)
            if vals and equity_dec:
                for j, v in vals.items():
                    w = float(v / equity_dec)
                    weights_arr[i, j] = w
                    weight[funds[j]] = w
            holdings = Holdings(shares.copy(), float(cash), eq_f, weight, _trades=trades.now)
            targets = _targets(bar, source.decide(bar, holdings), inputs, shares)
            stands = None if placed is None else placed.get(bar)
            if targets is not None or stands is not None:
                session_last = bar + int(to_close[bar])
                fills_at = fill_bar(bar, session_last, placement_bars)
                for j, fund in enumerate(funds):
                    if fund in in_flight:
                        continue
                    held = cur_shares[j]
                    if stands is not None:
                        qty = max(stands.get(fund, 0), -held)
                    else:
                        w = targets.get(fund, 0.0)
                        if w == 0.0:
                            target = 0
                        else:
                            mark = marks[i, j]
                            if not (mark > 0.0 and math.isfinite(mark)):
                                continue
                            target = int(_decimal(w) * equity_dec // _decimal(mark))
                        qty = target - held
                    if qty == 0:
                        continue
                    ordered_at.setdefault(bar, {})[fund] = qty
                    if schedule.flat and fills_at > session_last:        # it would wait for the next session
                        if session_last < stop:
                            close_time = pd.Timestamp(int(keys[session_last]), unit="m")
                            unfilled.append(Unfilled(session_last, fund, qty, "session_close",
                                                     time=close_time, decision_bar=bar))
                    elif fills_at < stop:
                        pending.setdefault(fills_at, {})[fund] = (qty, bar)
                        in_flight[fund] = fills_at

        if close_bars[i] and any(cur_shares):
            sess_ts = pd.Timestamp(int(clock_session[bar]), unit="D")
            ended_with_holdings.append(int(session_idx_arr[i]))
            if schedule.flat:
                held_map = {funds[j]: cur_shares[j] for j in range(n_funds) if cur_shares[j]}
                if enforce_flat:
                    raise RuleBreach(bar, "flat", f"held {held_map} at the close despite FLAT = True")
                flat_breaches.append(FlatBreach(bar, sess_ts, held_map))

        i += 1

    # Fill mark-to-market equity and weights on non-decision bars in vectorized NumPy.
    non_dec = ~decision_mask
    if np.any(non_dec):
        if n_funds:
            vals_arr = marks[non_dec] * shares_arr[non_dec]
            eq_non = cash_arr[non_dec] + vals_arr.sum(axis=1)
            equity_arr[non_dec] = eq_non
            with np.errstate(divide="ignore", invalid="ignore"):
                weights_arr[non_dec] = np.where(eq_non[:, None] != 0.0, vals_arr / eq_non[:, None], 0.0)
        else:
            equity_arr[non_dec] = cash_arr[non_dec]

    bar_index = market.index(stop, start)
    session_index = pd.DatetimeIndex(unique_sessions.astype("datetime64[D]").astype("datetime64[ns]"), name="session")
    session_equity = pd.Series(equity_arr[sess_end_offs], index=session_index, name="equity")
    session_cash = pd.Series(cash_arr[sess_end_offs], index=session_index, name="cash")
    session_cash_returns = pd.Series(rates[sess_start_offs], index=session_index, name="cash_return")

    fills_by_session = np.bincount(fill_sessions, minlength=n_sessions)
    cs = np.cumsum(fills_by_session, dtype=np.int64)
    rolling_orders = cs.copy()
    if len(rolling_orders) > 5:
        rolling_orders[5:] -= cs[:-5]
    orders_per_week = pd.Series(rolling_orders, index=session_index, name="orders_per_week")
    holdings_index = session_index[np.array(ended_with_holdings, dtype=np.intp)]      # its own labels, in its own unit
    total_cost = math.fsum(f.cost for f in fills)

    return Simulation(
        start,
        pd.DataFrame(shares_arr, index=bar_index, columns=funds),
        pd.DataFrame(weights_arr, index=bar_index, columns=funds),
        pd.Series(cash_arr, index=bar_index),
        pd.Series(equity_arr, index=bar_index),
        fills,
        unfilled,
        pd.Series(income_arr, index=bar_index),
        pd.Series(interest_arr, index=bar_index),
        pd.Series(rates, index=bar_index),
        interval="5m",
        starting_cash=float(starting_cash),
        placement_bars=placement_bars,
        schedule=schedule,
        session_equity=session_equity,
        session_cash=session_cash,
        session_cash_returns=session_cash_returns,
        orders_per_week=orders_per_week,
        sessions_with_holdings=holdings_index,
        flat_breaches=flat_breaches,
        total_cost=total_cost,
        ordered_at=ordered_at,
    )


def simulate(inputs: Inputs, source: DecisionSource, *, starting_cash: float,
             start: int = 0, stop: int | None = None, max_orders_per_week: int | None = None,
             fill_delay: int = 0, missed_orders: float | Callable[[int, str, int], bool] | None = None,
             missed_seed: int | None = None,
             schedule: Schedule | str | Sequence[str] | None = None,
             placement_bars: int | None = None,
             flat: bool | None = None, enforce_flat: bool = False,
             placed: Mapping[int, Mapping[str, int]] | None = None) -> Simulation:
    """Trade bars [start, stop) from cash. Bar numbers always refer to the original market.

    On daily markets (`inputs.market.clock is None`):
      `schedule`, `placement_bars` and `flat` must be omitted (None). With `fill_delay=d`, a
      decision made at one close is turned into orders at the close d bars later, from the
      holdings, equity and closes of that bar, and fills at the next open. `placed` gives, for
      some bars, the share orders that were placed at that close in an account already running
      (`Simulation.orders` of the earlier run): they stand, whatever the decision would order now,
      except that a sale is never of more shares than are held.

    On five-minute markets (`inputs.market.clock is not None`):
      `schedule` is required (`Schedule`, 'every', or a list of slots such as ['open+6', 'close-4']).
      `placement_bars` defaults to 1 (whole five-minute bars between decision and fill bar's open;
      0 is the ideal next-bar open). `fill_delay` must stay 0. Orders are sized at the decision
      and kept through the delay (adjusted for splits); `max_orders_per_week` limits fills per
      rolling five sessions; idle cash earns interest once per session. `placed` gives the orders of
      an account already running by the bar of their decision (`Simulation.ordered_at` of the
      earlier run), and they stand as on daily bars.
      With `enforce_flat=True`, a broken promise to end flat raises at that close.
      By default the simulation records breaches and continues for stress analysis.

    `missed_orders` is a probability (drawn with `missed_seed`) or a function of
    `(bar, fund, shares)` that returns True to drop an order at the open where it would fill.
    """
    market = inputs.market
    funds = inputs.tradeable
    stop = len(market) if stop is None else stop
    if not 0 <= start < stop <= len(market):
        raise ValueError("expected a non-empty range of market bars")
    if not math.isfinite(starting_cash) or starting_cash <= 0:
        raise ValueError("starting_cash must be finite and positive")
    limit = max_orders_per_week
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError("max_orders_per_week must be a non-negative integer")
    if type(fill_delay) is not int or fill_delay < 0:
        raise ValueError("fill_delay must be a non-negative integer")
    miss = random_misses(missed_orders, missed_seed) if isinstance(missed_orders, Real) else missed_orders
    if miss is not None and not callable(miss):
        raise ValueError("missed_orders must be a probability or a function")

    if market.clock is not None:
        if schedule is None:
            raise ValueError("five-minute simulations require a schedule")
        if fill_delay != 0:
            raise ValueError("use placement_bars instead of fill_delay on five-minute simulations")
        delay = DEFAULT_PLACEMENT_BARS if placement_bars is None else placement_bars
        if type(delay) is not int or delay < 0:
            raise ValueError("placement_bars must be a non-negative integer")
        parsed = parse_schedule(schedule, flat=flat)
        return _simulate_intraday(inputs, source, starting_cash=starting_cash, start=start, stop=stop,
                                  schedule=parsed, placement_bars=delay, enforce_flat=enforce_flat, limit=limit, miss=miss,
                                  placed=placed)

    if schedule is not None:
        raise ValueError("schedule applies only to five-minute simulations")
    if placement_bars is not None:
        raise ValueError("placement_bars applies only to five-minute simulations")
    if flat is not None:
        raise ValueError("flat applies only to five-minute simulations")

    pending = deque()
    # Python's own numbers: they have the same text as numpy's, so the same decimals, and are quicker to read one by one
    opens, closes, dividends = ({s: market.column(s, name)[:stop].tolist() for s in funds}
                                for name in ("raw_open", "raw_close", "dividend"))
    cash = _decimal(starting_cash)
    shares = dict.fromkeys(funds, 0)
    held = []                                    # the funds with shares. The others add nothing to any sum below
    last = dict.fromkeys(funds, 0.0)
    orders = {}
    fills, unfilled = [], []
    trades = _Trades(market)
    ordered = []
    positions, weights, balances, equities = [], [], [], []
    income, interest = [], []
    rates = inputs.cash_returns[start:stop].copy()
    rates[0] = 0.0
    for bar, rate in zip(range(start, stop), rates.tolist()):
        if rate:
            earned = cash * _decimal(rate)
            interest.append(float(earned))
            cash += earned
        else:
            interest.append(rate)

        for fund, ratio in inputs.splits.get(bar, {}).items():
            if fund not in shares:
                continue
            whole, fraction = divmod(shares[fund] * ratio, 1)
            if shares[fund] and not whole:           # less than one new share: paid out below
                trades.note(bar, fund, shares[fund], 0)
            shares[fund] = whole
            if fraction:
                cash += _decimal(opens[fund][bar]) * fraction.numerator / fraction.denominator
            if fund in orders:
                orders[fund] = int(orders[fund] * ratio)   # toward zero, even on a sale
            held = [s for s in funds if shares[s]]

        paid = sum(shares[s] * _decimal(dividends[s][bar]) for s in held
                   if math.isfinite(closes[s][bar]) and dividends[s][bar])
        income.append(float(paid))
        cash += paid
        if miss is not None:
            for fund, quantity in list(orders.items()):
                if quantity and math.isfinite(opens[fund][bar]) and miss(bar, fund, quantity):
                    unfilled.append(Unfilled(bar, fund, quantity, "missed"))
                    del orders[fund]
        if orders or cash < 0:
            done = len(fills)
            cash = _trade(bar, orders, shares, cash, opens, inputs.costs, fills, unfilled)
            held = [s for s in funds if shares[s]]
            for fill in fills[done:]:
                trades.fill(fill, shares[fill.fund])
        # Fills are in time order. The last limit + 1 all fall in this window
        # exactly when the oldest of them is no more than four bars back.
        if limit is not None and len(fills) > limit and fills[-limit - 1].bar >= bar - 4:
            raise RuleBreach(bar, "max_orders_per_week", f"more than {limit} fills in five bars")

        for fund in funds:
            close = closes[fund][bar]
            if math.isfinite(close):
                last[fund] = close
        values = {s: shares[s] * _decimal(last[s]) for s in held}
        equity = cash + sum(values.values())
        weight = dict.fromkeys(funds, 0.0)
        if equity:
            weight.update((s, float(value / equity)) for s, value in values.items())
        positions.append(shares.copy())
        weights.append(weight)
        balances.append(float(cash))
        equities.append(float(equity))
        holdings = Holdings(shares.copy(), float(cash), float(equity), weight.copy(), _trades=trades.now)
        targets = _targets(bar, source.decide(bar, holdings), inputs, shares)
        if fill_delay:
            pending.append(targets)
            targets = pending.popleft() if len(pending) > fill_delay else None
        orders = _orders(bar, targets, closes, shares, equity)
        if placed is not None and bar in placed:
            orders = {fund: max(quantity, -shares[fund]) for fund, quantity in placed[bar].items()}
        ordered.append(dict(orders))

    days = market.index(stop, start)
    return Simulation(start, pd.DataFrame(positions, index=days), pd.DataFrame(weights, index=days),
                      pd.Series(balances, index=days), pd.Series(equities, index=days), fills, unfilled,
                      pd.Series(income, index=days), pd.Series(interest, index=days), pd.Series(rates, index=days),
                      orders=ordered)
