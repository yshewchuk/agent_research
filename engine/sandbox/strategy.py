"""Strategies on the sandbox side: what a decision function is given, and the loop that runs it
one bar at a time in the locked-down child.

A strategy is `decide(data, state, params)`, called once after each close. `data` is the
shared data interface positioned at the current bar; `state` holds the account (whole shares,
cash, equity, weights), `state.signal(id)`, and what the strategy may know of its own trades
(`state.position(fund)`, `state.bars_since_sold(fund)`); `params` are the parameter values of
this simulation.

The child is given, before it locks down, the history up to the first decision bar and nothing
else. After that it receives exactly one bar per decision, over a pipe, and it receives that bar
only once it has answered for the bar before. The parent holds the rest of the market. So the
child never holds a later bar: not in its memory, not in a file, not in the pipe, and nothing in
what it is given says how many bars are still to come. Its buffers grow as bars arrive.

The wire format, both ways, is a four-byte big-endian length followed by that many bytes of
UTF-8 JSON. A request is

    {"key": day key, "row": [[value per symbol] per field in FIELDS order],
     "signals": [value per signal, in the order of the job's signal ids],
     "shares": [whole shares per fund], "cash": c, "equity": e, "weights": [weight per fund],
     "trades": [{fund held: [average price paid, bar it was opened on]},
                {fund held before and not now: bar it was sold out on}]}

(`trades` only where it has changed since the request before), and a reply is one of

    {"d": null}                       leave holdings alone
    {"d": [[fund, weight], ...]}      the decision, as pairs in the strategy's own order
    {"bad": type name}                the strategy returned something that is not a mapping
    {"e": {"type", "message", "line"}} the strategy raised

A fund that is not a string is sent as {"repr": text}; a weight that is not a finite number is
sent as true/false, "nan", "inf", "-inf" or {"type": name}, so that the account rejects it with
the same rule as it would in process. Everything the child sends is checked again by the parent.
"""
from __future__ import annotations

import json
import math
import os
import struct
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from numbers import Real

import numpy as np
import pandas as pd

from . import ta
from .market import CLOCK_FIELDS, FIELDS, MarketData

SUBMITTED = "<submitted>"
HEADER = struct.Struct(">I")
MAX_REQUEST_BYTES = 8 * 1024 * 1024      # a bar of every field and fund, and the account
MAX_BINARY_BYTES = 512 * 1024 * 1024     # binary batch of bars sent by the trusted parent
MAX_REPLY_BYTES = 64 * 1024              # what the parent reads of one reply
MAX_MESSAGE = 300
MAX_KEY_TEXT = 100
_GROW_STEP = 32768                       # cap linear growth above this so large runs stay inside RLIMIT_AS


# {fund held: (average price paid, bar the position was opened on)}, {fund held before and not now: bar it was sold out on}
Trades = tuple[dict[str, tuple[float, int]], dict[str, int]]


@dataclass(frozen=True)
class Holdings:
    shares: dict[str, int]
    cash: float
    equity: float
    weights: dict[str, float]
    # a call, because working it out reads the adjusted prices, and the engine's own rules never ask
    _trades: Callable[[], Trades] = field(default=lambda: ({}, {}), kw_only=True, repr=False, compare=False)


@dataclass(frozen=True)
class Position:
    """A fund the account holds now. Its prices are on the scale of `data.price(fund)`, the adjusted close, so they
    compare with it and with `data.series(fund)` across any split or dividend. They do not compare with the raw
    fields. The closes counted are those of the fund's bars since the position was opened, up to the current one."""

    entry_price: float             # average price paid per share, with the spread and slippage of each buy
    bars_held: int                 # 1 at the close of the bar it was bought on
    highest_close: float
    lowest_close: float
    return_since_entry: float      # latest close / entry_price - 1; dividends count, commissions do not


@dataclass(frozen=True)
class State(Holdings):
    _days: pd.Index | Callable[[], pd.Index]
    _signals: dict[str, np.ndarray]
    _market: MarketData | None = None        # bars up to the current one, and none later

    def position(self, fund: str) -> Position | None:
        """What the account paid for `fund` and how it has done since; None when it is not held now."""
        if not self._shares_of(fund):
            return None
        paid, opened = self._trades()[0][fund]
        closes = self._market.column(fund, "close")[opened:]
        bars, closes = len(closes), closes[np.isfinite(closes)]
        return Position(paid, bars, float(closes.max()), float(closes.min()), float(closes[-1]) / paid - 1.0)

    def bars_since_sold(self, fund: str) -> int | None:
        """Bars since the last share of `fund` was sold, 1 at the close of the bar of that sale; None while it is
        held and when it was never held."""
        sold = None if self._shares_of(fund) else self._trades()[1].get(fund)
        return None if sold is None else len(self._market) - sold

    def _shares_of(self, fund: str) -> int:
        try:
            return self.shares[fund]
        except (KeyError, TypeError):
            raise KeyError(f"{str(fund)[:40]!r} is not a tradeable fund; state.shares lists them") from None

    def signal(self, signal_id: str) -> pd.Series:
        """A fresh copy of a registered signal, on the same days as the market view."""
        index = self._days() if callable(self._days) else self._days.copy(deep=True)
        return pd.Series(self._signals[signal_id].copy(), index=index, name=signal_id)


def namespace() -> dict:
    """What strategy text is executed in, in process and in the sandbox alike."""
    return {"__name__": "strategy", "np": np, "pd": pd, "math": math, "ta": ta}


# ---------- framing ----------

def write_frame(fd: int, obj) -> None:
    body = json.dumps(obj).encode("utf-8")
    data = HEADER.pack(len(body)) + body
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]


def _read_exactly(fd: int, count: int) -> bytes | None:
    chunks, total = [], 0
    while total < count:
        chunk = os.read(fd, min(count - total, 1 << 20))
        if not chunk:
            return None
        chunks.append(chunk)
        total += len(chunk)
    return b"".join(chunks)


def read_frame(fd: int, limit: int):
    """One message, or None when the other side has closed the pipe."""
    head = _read_exactly(fd, HEADER.size)
    if head is None:
        return None
    (size,) = HEADER.unpack(head)
    if size > limit:
        raise ValueError("message larger than allowed")
    body = _read_exactly(fd, size)
    if body is None:
        return None
    return json.loads(body.decode("utf-8"))


# ---------- what the child sends back ----------

def _weight(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, Real):
        try:
            f = float(v)
        except OverflowError:
            return "inf" if v > 0 else "-inf"
        if math.isfinite(f):
            return f
        return "nan" if f != f else ("inf" if f > 0 else "-inf")
    return {"type": type(v).__name__[:40]}


def _fund(k):
    if isinstance(k, str):
        return k
    try:
        text = repr(k)
    except Exception:  # noqa: BLE001 - a hostile __repr__ is still only a bad fund name
        text = f"<{type(k).__name__}>"
    return {"repr": text[:MAX_KEY_TEXT]}


def encode_decision(out) -> dict:
    if out is None:
        return {"d": None}
    if not isinstance(out, Mapping):
        return {"bad": type(out).__name__[:40]}
    return {"d": [[_fund(k), _weight(v)] for k, v in out.items()]}


def _line_in_submitted(exc: BaseException):
    line = None
    for frame in traceback.extract_tb(exc.__traceback__):
        if frame.filename == SUBMITTED:
            line = frame.lineno
    if isinstance(exc, SyntaxError) and exc.filename == SUBMITTED:
        line = exc.lineno
    return line


def error_report(e: BaseException) -> dict:
    out_of_memory = isinstance(e, MemoryError)
    try:
        message = "the memory limit was reached" if out_of_memory else str(e)[:MAX_MESSAGE]
    except Exception:  # noqa: BLE001
        message = ""
    return {"type": "MemoryError" if out_of_memory else type(e).__name__[:64], "message": message,
            "line": _line_in_submitted(e)}


# ---------- the history the child holds ----------

class Book:
    """The bars seen so far, in buffers that grow as bars arrive. Nothing in them is later than
    the last bar received; their capacity says only how many bars have been seen."""

    def __init__(self, symbols: list[str], calendar: bool, store_kind: str, keys: np.ndarray,
                 arrays: dict[str, np.ndarray], signals: dict[str, np.ndarray],
                 clock: dict[str, np.ndarray] | None = None):
        self.symbols, self.calendar, self.store_kind = list(symbols), bool(calendar), store_kind
        self.n = int(len(keys))
        self.signal_ids = list(signals)
        m = len(self.symbols)
        cap = max(64, self.n + min(self.n, _GROW_STEP))
        self.keys = np.zeros(cap, dtype=np.int64)
        self.keys[:self.n] = keys
        self.clock = None
        if clock is not None:
            self.clock = {}
            for f in CLOCK_FIELDS:
                buf = np.zeros(cap, dtype=np.int64)
                buf[:self.n] = clock[f]
                self.clock[f] = buf
        self.arrays = {}
        for f in FIELDS:
            buf = np.zeros((cap, m), dtype=np.float64)
            buf[:self.n] = np.asarray(arrays[f], dtype=np.float64).reshape(self.n, m)
            self.arrays[f] = buf
        self.signals = {}
        for k in self.signal_ids:
            buf = np.zeros(cap, dtype=np.float64)
            buf[:self.n] = signals[k]
            self.signals[k] = buf

    def _grow(self, needed: int | None = None) -> None:
        target = self.n + 1 if needed is None else needed
        cap = len(self.keys)
        while cap < target:
            cap += min(cap, _GROW_STEP)
        keys = np.zeros(cap, dtype=np.int64)
        keys[:self.n] = self.keys[:self.n]
        self.keys = keys
        if self.clock is not None:
            for f in CLOCK_FIELDS:
                old = self.clock[f]
                new = np.zeros(cap, dtype=np.int64)
                new[:self.n] = old[:self.n]
                self.clock[f] = new
                del old
        for f in FIELDS:
            old = self.arrays[f]
            new = np.zeros((cap, old.shape[1]), dtype=np.float64)
            new[:self.n] = old[:self.n]
            self.arrays[f] = new
            del old
        for k in self.signal_ids:
            old = self.signals[k]
            new = np.zeros(cap, dtype=np.float64)
            new[:self.n] = old[:self.n]
            self.signals[k] = new
            del old

    def append(self, key: int, row, signal_values) -> None:
        if self.n == len(self.keys):
            self._grow()
        m = len(self.symbols)
        values = np.asarray(row, dtype=np.float64)
        if values.shape != (len(FIELDS), m) or len(signal_values) != len(self.signal_ids):
            raise ValueError("a bar arrived in the wrong shape")
        if self.n and int(key) <= int(self.keys[self.n - 1]):
            raise ValueError("bars must arrive in order")
        self.keys[self.n] = int(key)
        for i, f in enumerate(FIELDS):
            self.arrays[f][self.n] = values[i]
        for k, v in zip(self.signal_ids, signal_values):
            self.signals[k][self.n] = np.nan if v is None else float(v)
        self.n += 1

    def append_binary(self, count: int, raw: bytes) -> None:
        """Append `count` bars packed as little-endian int64/float64 blocks from the parent."""
        if count < 1:
            raise ValueError("a batch must contain at least one bar")
        m = len(self.symbols)
        has_clock = self.clock is not None
        expected = count * (8 + (len(CLOCK_FIELDS) * 8 if has_clock else 0) + len(FIELDS) * m * 8 + len(self.signal_ids) * 8)
        if len(raw) != expected:
            raise ValueError("a batch of bars arrived in the wrong shape")
        end = self.n + count
        if end > len(self.keys):
            self._grow(end)
        off = 0
        keys = np.frombuffer(raw, dtype="<i8", count=count, offset=off)
        off += count * 8
        if (self.n and int(keys[0]) <= int(self.keys[self.n - 1])) or (count > 1 and np.any(np.diff(keys) <= 0)):
            raise ValueError("bars must arrive in order")
        self.keys[self.n:end] = keys
        if has_clock:
            for f in CLOCK_FIELDS:
                self.clock[f][self.n:end] = np.frombuffer(raw, dtype="<i8", count=count, offset=off)
                off += count * 8
        field_bytes = count * m * 8
        for f in FIELDS:
            self.arrays[f][self.n:end] = np.frombuffer(raw, dtype="<f8", count=count * m, offset=off).reshape(count, m)
            off += field_bytes
        sig_bytes = count * 8
        for k in self.signal_ids:
            self.signals[k][self.n:end] = np.frombuffer(raw, dtype="<f8", count=count, offset=off)
            off += sig_bytes
        self.n = end

    def append_slice(self, market: MarketData, start: int, stop: int, signals: Mapping[str, np.ndarray]) -> None:
        """Append bars [start, stop) from an in-process MarketData into this prefix buffer."""
        count = stop - start
        if count < 1:
            return
        end = self.n + count
        if end > len(self.keys):
            self._grow(end)
        self.keys[self.n:end] = market.keys[start:stop]
        if self.clock is not None:
            for f in CLOCK_FIELDS:
                self.clock[f][self.n:end] = market.clock[f][start:stop]
        for f in FIELDS:
            self.arrays[f][self.n:end] = market.arrays[f][start:stop]
        for k in self.signal_ids:
            self.signals[k][self.n:end] = signals[k][start:stop]
        self.n = end

    def market(self) -> MarketData:
        n = self.n
        clock = None if self.clock is None else {f: a[:n] for f, a in self.clock.items()}
        return MarketData(self.keys[:n], self.calendar, self.symbols, {f: a[:n] for f, a in self.arrays.items()},
                          self.store_kind, {k: v[:n] for k, v in self.signals.items()}, clock)


# ---------- the loop in the child ----------

def serve(code: str, job: dict, book: Book, request_fd: int, reply_fd: int) -> int:
    """Run after the lockdown. Answers one request per bar until the parent closes the pipe."""
    funds = list(job["funds"])
    params = dict(job["params"])
    decide, load_error = None, None
    trades: Trades = ({}, {})
    try:
        names = namespace()
        exec(compile(code, SUBMITTED, "exec"), names)
        decide = names.get("decide")
        if not callable(decide):
            raise NameError("the code must define a function named decide(data, state, params)")
    except BaseException as e:  # noqa: BLE001 - reported with the first decision
        load_error = error_report(e)
    while True:
        try:
            request = read_frame(request_fd, MAX_REQUEST_BYTES)
        except (OSError, ValueError):
            return 4
        if request is None:
            return 0
        raw = None
        if "binary" in request:
            size = int(request["binary"])
            if not 0 < size <= MAX_BINARY_BYTES:
                return 4
            try:
                raw = _read_exactly(request_fd, size)
            except OSError:
                return 4
            if raw is None:
                return 0
        if load_error is not None:
            reply = {"e": load_error}
        else:
            try:
                if raw is not None:
                    book.append_binary(int(request["count"]), raw)
                else:
                    book.append(request["key"], request["row"], request["signals"])
                market = book.market()
                trades = request.get("trades", trades)
                state = State(dict(zip(funds, request["shares"])), request["cash"], request["equity"],
                              dict(zip(funds, request["weights"])), market.index, dict(market.signals), market,
                              _trades=lambda trades=trades: trades)
                reply = encode_decision(decide(market.view(), state, params.copy()))
                market = state = None
            except BaseException as e:  # noqa: BLE001 - every failure of the strategy is reported
                market = state = None
                reply = {"e": error_report(e)}
        try:
            write_frame(reply_fd, reply)
        except (OSError, TypeError, ValueError):
            return 4
