"""Whole-share accounting. Decide at a close, trade at the following open.

The market already aligns the raw prices and dividends with the strategy's calendar.
Only splits need an extra table. Trading never reads an adjusted price.
"""
from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from numbers import Real

import numpy as np
import pandas as pd

from engine.sandbox.market import MarketData, build_market, day_keys
from .decisions import Decision, DecisionSource, Holdings


def _decimal(value) -> Decimal:
    """Keep decimal amounts through sizing and settlement. In binary floating point,
    even floor(0.29 * 100) would lose a share. The public series are floats.
    """
    return Decimal(str(value))


@dataclass(frozen=True)
class Cost:
    rate: float                 # fraction of the open paid on either side
    per_order: float
    per_share: float


def load_costs(settings: Mapping, funds: Iterable[str]) -> dict[str, Cost]:
    """Read the mapping from costs.yaml. spread_bps is already the half-spread."""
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
    costs = {}
    for fund in funds:
        rate = (amount(overrides.get(fund, spread)) + slippage) / 10_000
        costs[fund] = Cost(rate, per_order, per_share)
    return costs


@dataclass(frozen=True)
class Inputs:
    market: MarketData
    tradeable: tuple[str, ...]
    splits: dict[int, dict[str, Fraction]]  # new shares per old share
    costs: dict[str, Cost]
    cash_returns: np.ndarray


def _split_events(market, splits):
    """Like build_market, move an event on a missing day to the next bar of that fund.

    Keep ratios exact. Multiplying by a rounded reciprocal could turn a whole share
    into a fraction just below one, paid out as cash.
    """
    events = {}
    if splits is None or not len(splits):
        return events
    keys, _ = day_keys(splits["known_date"])
    old = pd.to_numeric(splits["split_from"], errors="coerce").to_numpy(float, na_value=np.nan)
    new = pd.to_numeric(splits["split_to"], errors="coerce").to_numpy(float, na_value=np.nan)
    rows = {s: np.flatnonzero(np.isfinite(market.column(s, "raw_close"))) for s in market.symbols}
    for s, day, f, t in zip(splits["ticker"], keys, old, new):
        if s not in rows or not (0 < f < math.inf and 0 < t < math.inf):
            continue
        bars = rows[s]
        i = np.searchsorted(market.keys[bars], day)
        if 0 < i < len(bars):
            on_bar = events.setdefault(int(bars[i]), {})
            on_bar[s] = on_bar.get(s, 1) * Fraction(str(t)) / Fraction(str(f))
    return events


def build_inputs(bars, splits=None, dividends=None, *, tradeable: Iterable[str] | None = None,
                 costs: Mapping | None = None, cash_returns=0.0, store_kind="real", symbols=None) -> Inputs:
    """Curated tables, cost settings and a cash return per calendar bar (or one flat rate).

    Supply the tradeable list when the market also contains reference series.
    """
    market = build_market(bars, splits, dividends, store_kind=store_kind, symbols=symbols)
    funds = tuple(market.symbols if tradeable is None else tradeable)
    if len(set(funds)) != len(funds) or not set(funds) <= set(market.symbols):
        raise ValueError("tradeable funds must be distinct and known to the market")
    for fund in funds:
        prices = market.column(fund, "raw_open")[np.isfinite(market.column(fund, "raw_close"))]
        if not np.isfinite(prices).all() or (prices <= 0).any():
            raise ValueError(f"expected positive open prices for {fund!r}")
    rates = np.array(cash_returns, dtype=float)
    if rates.ndim == 0:
        rates = np.full(len(market), float(rates))
    if rates.shape != (len(market),) or not np.isfinite(rates).all() or (rates < -1).any():
        raise ValueError("expected one finite cash return of at least -1 per bar")
    return Inputs(market, funds, _split_events(market, splits), load_costs(costs or {}, funds), rates)


@dataclass(frozen=True)
class Fill:
    bar: int
    fund: str
    shares: int                 # positive for a buy, negative for a sale
    price: float                # price per share including spread and slippage
    cost: float                 # total cost in cash, including commissions


@dataclass(frozen=True)
class Unfilled:
    bar: int
    fund: str
    shares: int
    reason: str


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


class RuleBreach(ValueError):
    def __init__(self, bar: int, rule: str, detail: str):
        self.bar = bar
        self.rule = rule
        self.detail = detail
        super().__init__(f"bar {bar}: {rule}: {detail}")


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


def _fill(bar: int, fund: str, quantity: int, price: float, cost: Cost) -> tuple[Fill, Decimal]:
    """The execution and its signed change to cash."""
    raw = _decimal(price)
    spread = raw * _decimal(cost.rate)
    paid = raw + spread if quantity > 0 else raw - spread
    commission = _decimal(cost.per_order) + abs(quantity) * _decimal(cost.per_share)
    expense = abs(quantity) * spread + commission
    return Fill(bar, fund, quantity, float(paid), float(expense)), -quantity * paid - commission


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


def simulate(inputs: Inputs, source: DecisionSource, *, starting_cash: float,
             start: int = 0, stop: int | None = None, max_orders_per_week: int | None = None,
             fill_delay: int = 0, missed_orders: float | Callable[[int, str, int], bool] | None = None,
             missed_seed: int | None = None) -> Simulation:
    """Trade bars [start, stop) from cash. Bar numbers always refer to the original market.

    Two options for stress tests, both off by default. With fill_delay=d, a decision made
    at one close is turned into orders at the close d bars later, from the holdings, equity
    and closes of that bar, and fills at the next open. missed_orders is a probability
    (drawn with missed_seed) or a function of (bar, fund, shares) that returns True to drop
    an order at the open where it would fill. A dropped order is recorded as unfilled.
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
    pending = deque()
    opens = {s: market.column(s, "raw_open") for s in funds}
    closes = {s: market.column(s, "raw_close") for s in funds}
    dividends = {s: market.column(s, "dividend") for s in funds}
    cash = _decimal(starting_cash)
    shares = dict.fromkeys(funds, 0)
    last = dict.fromkeys(funds, Decimal(0))
    orders = {}
    fills, unfilled = [], []
    positions, weights, balances, equities = [], [], [], []
    income, interest = [], []
    rates = inputs.cash_returns[start:stop].copy()
    rates[0] = 0.0
    for bar in range(start, stop):
        earned = cash * _decimal(rates[bar - start])
        interest.append(float(earned))
        cash += earned

        for fund, ratio in inputs.splits.get(bar, {}).items():
            if fund not in shares:
                continue
            whole, fraction = divmod(shares[fund] * ratio, 1)
            shares[fund] = whole
            if fraction:
                cash += _decimal(opens[fund][bar]) * fraction.numerator / fraction.denominator
            if fund in orders:
                orders[fund] = int(orders[fund] * ratio)   # toward zero, even on a sale

        paid = sum(shares[s] * _decimal(dividends[s][bar]) for s in funds
                   if shares[s] and math.isfinite(closes[s][bar]) and dividends[s][bar])
        income.append(float(paid))
        cash += paid
        if miss is not None:
            for fund, quantity in list(orders.items()):
                if quantity and math.isfinite(opens[fund][bar]) and miss(bar, fund, quantity):
                    unfilled.append(Unfilled(bar, fund, quantity, "missed"))
                    del orders[fund]
        cash = _trade(bar, orders, shares, cash, opens, inputs.costs, fills, unfilled)
        # Fills are in time order. The last limit + 1 all fall in this window
        # exactly when the oldest of them is no more than four bars back.
        if limit is not None and len(fills) > limit and fills[-limit - 1].bar >= bar - 4:
            raise RuleBreach(bar, "max_orders_per_week", f"more than {limit} fills in five bars")

        for fund in funds:
            close = closes[fund][bar]
            if math.isfinite(close):
                last[fund] = _decimal(close)
        values = {s: shares[s] * last[s] for s in funds}
        equity = cash + sum(values.values())
        weight = {s: float(value / equity) if equity else 0.0 for s, value in values.items()}
        positions.append(shares.copy())
        weights.append(weight)
        balances.append(float(cash))
        equities.append(float(equity))
        holdings = Holdings(shares.copy(), float(cash), float(equity), weight.copy())
        targets = _targets(bar, source.decide(bar, holdings), inputs, shares)
        if fill_delay:
            pending.append(targets)
            targets = pending.popleft() if len(pending) > fill_delay else None
        orders = _orders(bar, targets, closes, shares, equity)

    days = market.index(stop, start)
    return Simulation(start, pd.DataFrame(positions, index=days), pd.DataFrame(weights, index=days),
                      pd.Series(balances, index=days), pd.Series(equities, index=days), fills, unfilled,
                      pd.Series(income, index=days), pd.Series(interest, index=days), pd.Series(rates, index=days))
