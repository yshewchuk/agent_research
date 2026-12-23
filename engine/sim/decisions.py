"""The boundary between a strategy and the account that trades for it.

InProcessSource executes trusted Python only. It is for tests and for the engine's own
strategies. It provides the same data interface as a signal, but no process isolation.
Strategy text written by an agent goes to `engine.sim.sandboxed.SandboxedSource`, which runs
it in the runner's locked-down child one bar at a time and gives it the same view.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from numbers import Real
from typing import Protocol

import numpy as np

from engine.sandbox.market import CLOCK_FIELDS, FIELDS, DataView, MarketData
from engine.sandbox.strategy import Book, Holdings, State, namespace
from .declared import read_declarations

Decision = Mapping[str, float] | None
Params = dict[str, int | float]

__all__ = ["Decision", "DecisionSource", "Holdings", "InProcessSource", "Params", "SourceFactory", "State",
           "Strategy", "close_source", "load_strategy", "trusted_factory"]


class DecisionSource(Protocol):
    def decide(self, bar: int, holdings: Holdings) -> Decision:
        """Called once after each close, in order. None leaves all holdings alone."""
        ...


SourceFactory = Callable[[Params], DecisionSource]   # a fresh source, with fresh strategy state, for these values
Strategy = Callable[[DataView, State, Params], Decision]


def close_source(source) -> None:
    """Release whatever a source holds (a sandboxed one has a process). Sources without
    anything to release have no `close`."""
    close = getattr(source, "close", None)
    if callable(close):
        close()


def load_strategy(text: str) -> tuple[Strategy, Params]:
    """Load trusted strategy text in its own namespace, fresh for each simulation."""
    names = namespace()
    exec(compile(text, "<strategy>", "exec"), names)
    if not callable(names.get("decide")):
        raise ValueError("strategy must define decide(data, state, params)")
    params = names.get("PARAMS")
    if not isinstance(params, dict):
        raise ValueError("strategy must declare a PARAMS dict")
    _check_params(params)
    return names["decide"], params.copy()


def _check_params(params):
    for key, value in params.items():
        if (not isinstance(key, str) or isinstance(value, bool)
                or not isinstance(value, Real) or not math.isfinite(value)):
            raise ValueError("PARAMS must map names to finite numbers")


def check_signals(market: MarketData, signals: Mapping[str, np.ndarray] | None) -> dict[str, np.ndarray]:
    out = {}
    for name, values in (signals or {}).items():
        values = np.asarray(values, dtype=float)
        if values.shape != (len(market),):
            raise ValueError(f"signal {name!r} must have one value per bar")
        out[name] = values
    return out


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
        self.signals = check_signals(market, signals)
        self._book: Book | None = None

    def decide(self, bar: int, holdings: Holdings) -> Decision:
        m = self.market
        if not 0 <= bar < len(m):
            raise IndexError("decision bar outside the market")
        end = bar + 1
        if m.clock is not None:
            # Incremental prefix buffer matching the sandboxed child: holds bars [0, bar] and
            # never copies the full five-minute history on every decision.
            if self._book is None or bar < self._book.n - 1:
                self._book = Book(
                    m.symbols, m.calendar, m.store_kind, m.keys[:end],
                    {f: m.arrays[f][:end] for f in FIELDS},
                    {k: v[:end] for k, v in self.signals.items()},
                    clock={f: m.clock[f][:end] for f in CLOCK_FIELDS},
                )
            elif bar >= self._book.n:
                self._book.append_slice(m, self._book.n, end, self.signals)
            past = self._book.market()
            state = State(holdings.shares.copy(), holdings.cash, holdings.equity, holdings.weights.copy(),
                          past.index, dict(past.signals))
            return self.function(past.view(), state, self.params.copy())
        # Even the market behind the view ends here. A slice alone would leave the
        # rest of the history accessible through the numpy array's base.
        signals = {k: v[:end].copy() for k, v in self.signals.items()}
        past = MarketData(m.keys[:end].copy(), m.calendar, m.symbols,
                          {k: v[:end].copy() for k, v in m.arrays.items()}, m.store_kind, signals)
        state = State(holdings.shares.copy(), holdings.cash, holdings.equity, holdings.weights.copy(),
                      past.days, {k: v.copy() for k, v in signals.items()})
        return self.function(past.view(), state, self.params.copy())


def trusted_factory(market: MarketData, text: str,
                    signals: Mapping[str, np.ndarray] | None = None) -> tuple[SourceFactory, Params]:
    """(make_source, declared) for trusted text: each call of make_source loads it afresh."""
    declared, _ = read_declarations(text)
    signals = check_signals(market, signals)

    def make_source(params: Params) -> InProcessSource:
        return InProcessSource(market, text, signals, params)

    return make_source, declared
