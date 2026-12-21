"""Strategies on the sandbox side: what a decision function is given, and the loop that runs it
one bar at a time in the locked-down child.

A strategy is `decide(data, state, params)`, called once after each close. `data` is the
shared data interface positioned at the current bar; `state` holds the account (whole shares,
cash, equity, weights) and `state.signal(id)`; `params` are the parameter values of this
simulation.

The child is given, before it locks down, the history up to the first decision bar and nothing
else. After that it receives exactly one bar per decision, over a pipe, and it receives that bar
only once it has answered for the bar before. The parent holds the rest of the market. So the
child never holds a later bar: not in its memory, not in a file, not in the pipe, and nothing in
what it is given says how many bars are still to come. Its buffers grow as bars arrive.

The wire format, both ways, is a four-byte big-endian length followed by that many bytes of
UTF-8 JSON. A request is

    {"key": day key, "row": [[value per symbol] per field in FIELDS order],
     "signals": [value per signal, in the order of the job's signal ids],
     "shares": [whole shares per fund], "cash": c, "equity": e, "weights": [weight per fund]}

and a reply is one of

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
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real

import numpy as np
import pandas as pd

from . import ta
from .market import FIELDS, MarketData

SUBMITTED = "<submitted>"
HEADER = struct.Struct(">I")
MAX_REQUEST_BYTES = 8 * 1024 * 1024      # a bar of every field and fund, and the account
MAX_REPLY_BYTES = 64 * 1024              # what the parent reads of one reply
MAX_MESSAGE = 300
MAX_KEY_TEXT = 100


@dataclass(frozen=True)
class Holdings:
    shares: dict[str, int]
    cash: float
    equity: float
    weights: dict[str, float]


@dataclass(frozen=True)
class State(Holdings):
    _days: pd.Index
    _signals: dict[str, np.ndarray]

    def signal(self, signal_id: str) -> pd.Series:
        """A fresh copy of a registered signal, on the same days as the market view."""
        return pd.Series(self._signals[signal_id].copy(), index=self._days.copy(deep=True), name=signal_id)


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
                 arrays: dict[str, np.ndarray], signals: dict[str, np.ndarray]):
        self.symbols, self.calendar, self.store_kind = list(symbols), bool(calendar), store_kind
        self.n = int(len(keys))
        self.signal_ids = list(signals)
        m = len(self.symbols)
        cap = max(64, 2 * self.n)
        self.keys = np.zeros(cap, dtype=np.int64)
        self.keys[:self.n] = keys
        self.arrays = {}
        for f in FIELDS:
            buf = np.full((cap, m), np.nan)
            buf[:self.n] = np.asarray(arrays[f], dtype=np.float64).reshape(self.n, m)
            self.arrays[f] = buf
        self.signals = {}
        for k in self.signal_ids:
            buf = np.full(cap, np.nan)
            buf[:self.n] = signals[k]
            self.signals[k] = buf

    def _grow(self) -> None:
        cap = 2 * len(self.keys)
        keys = np.zeros(cap, dtype=np.int64)
        keys[:self.n] = self.keys[:self.n]
        self.keys = keys
        for f, old in self.arrays.items():
            new = np.full((cap, old.shape[1]), np.nan)
            new[:self.n] = old[:self.n]
            self.arrays[f] = new
        for k, old in self.signals.items():
            new = np.full(cap, np.nan)
            new[:self.n] = old[:self.n]
            self.signals[k] = new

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

    def market(self) -> MarketData:
        n = self.n
        return MarketData(self.keys[:n], self.calendar, self.symbols, {f: a[:n] for f, a in self.arrays.items()},
                          self.store_kind, {k: v[:n] for k, v in self.signals.items()})


# ---------- the loop in the child ----------

def serve(code: str, job: dict, book: Book, request_fd: int, reply_fd: int) -> int:
    """Run after the lockdown. Answers one request per bar until the parent closes the pipe."""
    funds = list(job["funds"])
    params = dict(job["params"])
    decide, load_error = None, None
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
        if load_error is not None:
            reply = {"e": load_error}
        else:
            try:
                book.append(request["key"], request["row"], request["signals"])
                market = book.market()
                state = State(dict(zip(funds, request["shares"])), request["cash"], request["equity"],
                              dict(zip(funds, request["weights"])), market.index(), dict(market.signals))
                reply = encode_decision(decide(market.view(), state, params.copy()))
            except BaseException as e:  # noqa: BLE001 - every failure of the strategy is reported
                reply = {"e": error_report(e)}
        try:
            write_frame(reply_fd, reply)
        except (OSError, TypeError, ValueError):
            return 4
