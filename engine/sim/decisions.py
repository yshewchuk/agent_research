"""The boundary between a strategy and the account that trades for it.

InProcessSource executes trusted Python only. It is for tests and for the engine's own
strategies. It provides the same data interface as a signal, but no process isolation.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Protocol

import numpy as np
import pandas as pd

from engine.sandbox import ta
from engine.sandbox.market import DataView, MarketData

Decision = Mapping[str, float] | None
Params = dict[str, int | float]


@dataclass(frozen=True)
class Holdings:
    shares: dict[str, int]
    cash: float
    equity: float
    weights: dict[str, float]


class DecisionSource(Protocol):
    def decide(self, bar: int, holdings: Holdings) -> Decision:
        """Called once after each close, in order. None leaves all holdings alone."""
        ...


@dataclass(frozen=True)
class State(Holdings):
    _days: pd.Index
    _signals: dict[str, np.ndarray]

    def signal(self, signal_id: str) -> pd.Series:
        """A fresh copy of a registered signal, on the same days as the market view."""
        return pd.Series(self._signals[signal_id].copy(), index=self._days.copy(deep=True), name=signal_id)


Strategy = Callable[[DataView, State, Params], Decision]


def load_strategy(text: str) -> tuple[Strategy, Params]:
    """Load trusted strategy text in its own namespace, fresh for each simulation."""
    namespace = {"np": np, "pd": pd, "math": math, "ta": ta}
    exec(compile(text, "<strategy>", "exec"), namespace)
    if not callable(namespace.get("decide")):
        raise ValueError("strategy must define decide(data, state, params)")
    params = namespace.get("PARAMS")
    if not isinstance(params, dict):
        raise ValueError("strategy must declare a PARAMS dict")
    _check_params(params)
    return namespace["decide"], params.copy()


def _check_params(params):
    for key, value in params.items():
        if (not isinstance(key, str) or isinstance(value, bool)
                or not isinstance(value, Real) or not math.isfinite(value)):
            raise ValueError("PARAMS must map names to finite numbers")


class InProcessSource:
    def __init__(self, market: MarketData, strategy: str | Strategy,
                 signals: Mapping[str, np.ndarray] | None = None, params: Params | None = None):
        self.market = market
        if isinstance(strategy, str):
            self.function, declared = load_strategy(strategy)
            if unknown := (params or {}).keys() - declared.keys():
                raise ValueError(f"undeclared parameters: {sorted(unknown)}")
        else:
            self.function, declared = strategy, {}
        self.params = {**declared, **(params or {})}
        _check_params(self.params)
        self.signals = {}
        for name, values in (signals or {}).items():
            values = np.asarray(values, dtype=float)
            if values.shape != (len(market),):
                raise ValueError(f"signal {name!r} must have one value per bar")
            self.signals[name] = values

    def decide(self, bar: int, holdings: Holdings) -> Decision:
        m = self.market
        if not 0 <= bar < len(m):
            raise IndexError("decision bar outside the market")
        # Even the market behind the view ends here. A slice alone would leave the
        # rest of the history accessible through the numpy array's base.
        end = bar + 1
        past = MarketData(m.keys[:end].copy(), m.calendar, m.symbols,
                          {k: v[:end].copy() for k, v in m.arrays.items()}, m.store_kind)
        state = State(holdings.shares.copy(), holdings.cash, holdings.equity, holdings.weights.copy(),
                      past.days, {k: v[:end].copy() for k, v in self.signals.items()})
        return self.function(past.view(), state, self.params.copy())
