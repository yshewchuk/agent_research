"""Strategy text from an agent, run in the runner's locked-down child one bar at a time.

The accounting stays here, in the trusted process. Each simulation gets its own child: it is
started on the first decision with the history up to that bar, it is sent one bar per decision
and only after it has answered for the bar before, and it is killed when the simulation ends.
The trusted process never executes or imports the text: its parameters and signals are read
from it statically (`declared.read_declarations`).

What the child sends is hostile. `interpret` accepts exactly a reply of the forms listed in
`engine.sandbox.strategy` and turns it into the decision the account then judges, with the
same rules (unknown fund, finite weight, long only, no margin) as for a decision made in
process. Anything else stops the simulation with StrategyError.
"""
from __future__ import annotations

import math
import threading
from collections.abc import Callable, Mapping

import numpy as np

from engine.groups import columns
from engine.runner import Limits, Runner, StrategyError, StrategyProcess, _check_error
from engine.sandbox.market import CLOCK_FIELDS, FIELDS, MarketData
from .accounting import RuleBreach
from .decisions import Decision, Holdings, Params, SourceFactory, check_signals
from .declared import read_declarations

MAX_FUND_TEXT = 200


class _Opaque:
    """Something the child sent that is not a fund name or a number: it reaches the account
    only to be refused there, and shows as the text the child gave."""

    __slots__ = ("text",)

    def __init__(self, text: str):
        self.text = "".join(ch if ch.isprintable() else " " for ch in str(text))[:MAX_FUND_TEXT]

    def __repr__(self) -> str:
        return self.text


def _bad(message: str):
    raise StrategyError({"type": "BadOutput", "line": None, "message": message})


def _fund(key):
    if isinstance(key, str) and len(key) <= MAX_FUND_TEXT:
        return key
    if isinstance(key, dict) and set(key) == {"repr"} and isinstance(key["repr"], str):
        return _Opaque(key["repr"])
    _bad("the strategy's answer names a fund in a form the engine does not accept")


def _weight(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        try:
            return value if math.isfinite(float(value)) else math.inf
        except OverflowError:
            return math.inf
    if isinstance(value, float):
        return value
    if value in ("nan", "inf", "-inf"):
        return float(value)
    if isinstance(value, dict) and set(value) == {"type"} and isinstance(value["type"], str):
        return _Opaque(f"<{value['type'][:40]}>")
    _bad("the strategy's answer holds a weight in a form the engine does not accept")


def interpret(bar: int, reply: dict, symbols: int) -> Decision:
    """The decision a reply stands for. Raises StrategyError for a reply out of form and for a
    strategy that raised, RuleBreach where a decision made in process would have been refused
    before it reached the account."""
    if set(reply) == {"e"}:
        if not isinstance(reply["e"], dict):
            _bad("the strategy's error report is malformed")
        raise StrategyError(_check_error(reply["e"]))
    if set(reply) == {"bad"} and isinstance(reply["bad"], str):
        raise RuleBreach(bar, "decision", "expected a mapping of fund to weight or None")
    if set(reply) != {"d"}:
        _bad("the strategy's answer is malformed")
    pairs = reply["d"]
    if pairs is None:
        return None
    if not isinstance(pairs, list) or len(pairs) > 10 * symbols + 100:
        _bad("the strategy's answer is malformed")
    decision, names = {}, set()
    for pair in pairs:
        if not isinstance(pair, list) or len(pair) != 2:
            _bad("the strategy's answer is malformed")
        fund, weight = _fund(pair[0]), _weight(pair[1])
        if isinstance(fund, str):
            if fund in names:
                _bad("the strategy's answer names a fund twice")
            names.add(fund)
        decision[fund] = weight
    return decision


def _raw_views(m: MarketData, signals: Mapping[str, np.ndarray]) -> list[tuple[int, memoryview]]:
    """Byte views over each array of `m` and `signals` in little-endian row-major order,
    built once in the trusted parent so per-decision batch packing copies only [start, stop)."""
    n = len(m)
    out: list[tuple[int, memoryview]] = []

    def add(arr: np.ndarray, dtype: str) -> None:
        a = np.ascontiguousarray(arr, dtype=dtype)
        mv = memoryview(a).cast("B")
        out.append((len(mv) // n if n else 0, mv))

    add(m.keys, "<i8")
    if m.clock is not None:
        for f in CLOCK_FIELDS:
            add(m.clock[f], "<i8")
    for f in FIELDS:
        add(m.arrays[f], "<f8")
    for v in signals.values():
        add(v, "<f8")
    return out


def _pack_batch(views: list[tuple[int, memoryview]], start: int, stop: int) -> bytes:
    """Pack bars [start, stop) into little-endian int64/float64 blocks for the child process."""
    return b"".join(mv[start * stride:stop * stride] for stride, mv in views)


class SandboxedSource:
    """A DecisionSource for untrusted text. One child per source, started on the first decision.

    `signals` are the values of the registered signals the text declared, one per market bar
    (recomputed by the engine from their stored code). `on_start` is called once the child has
    locked down and before any bar is sent: from then on the text counts as having run on data.
    """

    def __init__(self, runner: Runner, code: str, market: MarketData, params: Params,
                 signals: Mapping[str, np.ndarray] | None = None, *, tag: str = "", limits: Limits | None = None,
                 on_start: Callable[[], None] | None = None):
        self.runner, self.code, self.market = runner, code, market
        self.params = dict(params)
        self.signals = check_signals(market, signals)
        self.tag, self.limits, self.on_start = tag, limits, on_start
        self._process: StrategyProcess | None = None
        self._next: int | None = None
        self._funds: list[str] | None = None
        self._told = None               # what the child knows of the account's trades
        self._views: list[tuple[int, memoryview]] | None = None
        self._closed = False

    def decide(self, bar: int, holdings: Holdings) -> Decision:
        if self._closed:
            raise StrategyError({"type": "Stopped", "line": None, "message": "the strategy's process has stopped"})
        m = self.market
        if not 0 <= bar < len(m):
            raise IndexError("decision bar outside the market")
        if self._process is None:
            self._funds = list(holdings.shares)
            self._process = self.runner.start_strategy(self.code, m, bar, self._funds, self.params, self.signals,
                                                       tag=self.tag, limits=self.limits)
            self._next = bar
            if self.on_start is not None:
                self.on_start()
        if m.clock is None:
            if bar != self._next or list(holdings.shares) != self._funds:
                self.close()
                raise ValueError("a sandboxed strategy must be asked about consecutive bars of the same account")
        elif bar < self._next or list(holdings.shares) != self._funds:
            self.close()
            raise ValueError("a sandboxed strategy must be asked about bars in increasing order of the same account")
        if self._views is None:
            self._views = _raw_views(m, self.signals)
        # The bars go as they are in memory. As decimal text they would be the same numbers, and take most of the time.
        payload = _pack_batch(self._views, self._next, bar + 1)
        request = {
            "count": bar - self._next + 1,
            "binary": len(payload),
            "shares": [int(holdings.shares[f]) for f in self._funds],
            "cash": float(holdings.cash), "equity": float(holdings.equity),
            "weights": [float(holdings.weights[f]) for f in self._funds],
        }
        if (trades := holdings._trades()) is not self._told:
            request["trades"] = self._told = trades
        try:
            decision = interpret(bar, self._process.exchange(request, payload), len(m.symbols))
        except BaseException:
            self.close()
            raise
        self._next = bar + 1
        return decision

    def close(self) -> None:
        self._closed = True
        if self._process is not None:
            self._process.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def sandbox_factory(runner: Runner, code: str, market: MarketData,
                    signals: Mapping[str, np.ndarray] | None = None, *, tag: str = "",
                    limits: Limits | None = None,
                    on_start: Callable[[], None] | None = None) -> tuple[SourceFactory, Params]:
    """(make_source, declared) for untrusted text. The declarations are read statically; each
    source made has its own child. `signals` must hold exactly the ids the text declares; one that
    ranks a group is {fund: values}, and the child is given each fund's values as a signal of
    its own, named "sig-0001:AAA" (engine/groups.py).

    make_source(params, change) gives the source change(signals) in place of the signals: other values under the same
    names, for the runs that ask what the signals are worth (engine/tools/time_shift.py)."""
    declared, wanted = read_declarations(code)
    if list(signals or {}) != wanted:
        raise ValueError(f"the strategy declares the signals {wanted} but was given {list(signals or {})}")
    signals = check_signals(market, columns(signals))
    lock = threading.Lock()

    def make_source(params: Params, change: Callable[[Mapping], Mapping] | None = None) -> SandboxedSource:
        if unknown := set(params) - set(declared):
            raise ValueError(f"undeclared parameters: {sorted(unknown)}")
        values = {**declared, **params}
        for name, value in values.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"parameter {name!r} must be a finite number")
        return SandboxedSource(runner, code, market, values, change(signals) if change else signals, tag=tag, limits=limits,
                               on_start=started)

    def started() -> None:
        if on_start is not None:
            with lock:
                on_start()

    return make_source, declared
