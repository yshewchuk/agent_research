"""The shared data interface.

Submitted code never opens files. It receives a `data` object (a `DataView`) positioned at an
"as of" bar, and everything it can read through that object lies at or before that bar. For
signals, exploration and charts the view sits at the last bar of the data the job was given;
a strategy simulator moves it forward one bar at a time.

Price adjustment
----------------
Curated tables hold prices as traded, plus split and dividend events with the day each became
known. Adjusted fields are built here, anchored at each symbol's FIRST bar and carried forward:

    adjusted_close[0] = raw_close[0]
    total_return[t]   = (raw_close[t] + dividend[t]) / (split_ratio[t] * raw_close[t-1])
    adjusted_close[t] = adjusted_close[t-1] * total_return[t]

`split_ratio[t]` is split_from / split_to for a split executed on bar t, otherwise 1 (a row with
split_from=4, split_to=1 is followed by a raw close about 4 times higher, so dividing by 4
undoes it). Every other price x of bar t (open, high, low, vwap) is adjusted the same way as the
close, from the previous bar:

    adjusted_x[t] = (raw_x[t] + dividend[t]) * adjusted_close[t-1] / (split_ratio[t] * raw_close[t-1])

For the close this is the adjusted close itself, and on a bar with no dividend it is the price
times that bar's adjusted_close / raw_close. On an ex-dividend bar the two differ, and the
difference matters: scaling the open by that bar's adjusted_close / raw_close would make the
adjusted open depend on where the bar goes on to close, so a return measured to that open would
change with what happened after it. With the rule above an adjusted price uses nothing of its
own bar beyond the price itself and the dividend: someone who bought at an open of 100 and sold
at the next open of 99, with 1.00 going ex-dividend that morning, made exactly nothing, whatever
the close.

Adjusted volume is raw volume put back on the first bar's share basis. Because nothing is
anchored at the last bar, a value for a past day never changes when later bars, splits or
dividends arrive.

An event is applied on its known day: on the symbol's bar of that day, or on its first bar after
it when the symbol has no bar that day. Events on or before a symbol's first bar do not move
its prices (there is no earlier close to compare with).

Five-minute bars
----------------
A five-minute market (`interval` "5m") has one row per scheduled regular-session slot of every
session in its span, whether or not a symbol traded in it: a missing bar is a row of NaN, never a
filled-in price. Its keys are the bars' END times, as minutes since 1970-01-01 on New York's wall
clock; a bar's values are known only once it has ended, so that is the label they carry. The
schedule (`clock`) is built by trusted code from the exchange calendar and handed over with the
bars: per row, the session's date (days since 1970-01-01), the bars since the open (1 for the
first bar of a session) and the bars still to come before the close (0 for the last). The same
adjustment rule applies bar by bar, an event taking effect on the symbol's first bar on or after
its known day, so a dividend or split moves the first observed bar of that session.

Series
------
A series is something that can be read and never held: a volatility index, an implied
volatility, the trading days to the next option expiry. It is not a symbol: it has no bars and no
prices, it cannot be the fund of an outcome, and nothing in the account can hold it. Each of its
values has the day it describes and the day it became known, and the second is the only one that
places it: a value sits on the first bar whose label is on or after the day it became known. Where
two values land on one bar the one describing the later day stays. A bar on which nothing new
became known holds NaN; nothing is carried forward here, and `ffill()` does that where wanted.
So code cannot read a value earlier than it was known, however it indexes: the value is not on
an earlier bar. On five-minute bars a value's key is the start of the day after it became known,
so it is first there in the next session, and it holds for every bar of that session.
"""
from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import Iterable

import numpy as np
import pandas as pd

from . import exchange_days
from .fills import DEFAULT_PLACEMENT_BARS

ADJUSTED_PRICE_FIELDS = ("open", "high", "low", "close", "vwap")
RAW_PRICE_FIELDS = ("raw_open", "raw_high", "raw_low", "raw_close")
FIELDS = ADJUSTED_PRICE_FIELDS + ("volume",) + RAW_PRICE_FIELDS + ("raw_volume", "dividend")
A_FUND = '"<fund>"'        # in a refusal that shows the right call; test_signal puts its outcome's fund there

FIELD_NOTES = {
    "open": "adjusted for splits and dividends (total return), anchored at the symbol's first bar",
    "high": "adjusted for splits and dividends (total return), anchored at the symbol's first bar",
    "low": "adjusted for splits and dividends (total return), anchored at the symbol's first bar",
    "close": "adjusted for splits and dividends: a total-return index that starts at the first raw close",
    "vwap": "adjusted for splits and dividends (total return), anchored at the symbol's first bar",
    "volume": "split-adjusted, on the share basis of the symbol's first bar",
    "raw_open": "as traded",
    "raw_high": "as traded",
    "raw_low": "as traded",
    "raw_close": "as traded",
    "raw_volume": "as traded",
    "dividend": "cash amount per share on its ex-dividend day, otherwise 0",
}

# What submitted code is told about the store. A pure-noise calibration store is presented as
# "disguised": telling the code which control it is running on would defeat the control.
STORE_KINDS = ("real", "disguised")
CLOCK_FIELDS = ("session", "since_open", "to_close")    # one int64 per row of a five-minute market


def _minutes(keys: np.ndarray) -> np.ndarray:
    """Minute keys as timestamps, in a new array. Multiplied out: numpy's own conversion takes many times as long, and a
    strategy asks for the labels of its whole history again and again."""
    return (keys * 60_000_000_000).view("datetime64[ns]")


def day_keys(values) -> tuple[np.ndarray, bool]:
    """Day labels as int64 keys, and whether they are calendar dates.

    Calendar dates (datetime.date objects or datetime64) become days since 1970-01-01; a
    disguised store's day numbers are used as they are.
    """
    arr = values.to_numpy() if hasattr(values, "to_numpy") else np.asarray(values)
    if arr.dtype.kind in "iu":
        return arr.astype(np.int64), False
    if arr.dtype.kind == "M":
        return arr.astype("datetime64[D]").astype(np.int64), True
    if arr.dtype.kind == "f":
        raise ValueError("day labels must be calendar dates or whole day numbers")
    return np.array(list(arr), dtype="datetime64[D]").astype(np.int64), True


def _event_keys(frame, calendar: bool) -> np.ndarray:
    if frame is None or len(frame) == 0:
        return np.empty(0, dtype=np.int64)
    keys, is_calendar = day_keys(frame["known_date"])
    if is_calendar != calendar:
        raise ValueError("bars and events disagree on whether days are calendar dates or day numbers")
    return keys


class MarketData:
    """Every symbol's bars on one shared calendar. Held by trusted code; submitted code only
    ever gets a `DataView` of it."""

    def __init__(self, keys: np.ndarray, calendar: bool, symbols: list[str],
                 arrays: dict[str, np.ndarray], store_kind: str = "real",
                 signals: dict[str, np.ndarray] | None = None, clock: dict[str, np.ndarray] | None = None,
                 reference: dict[str, np.ndarray] | None = None, placement_bars: int = DEFAULT_PLACEMENT_BARS):
        if store_kind not in STORE_KINDS:
            raise ValueError(f"store_kind must be one of {STORE_KINDS}")
        self.keys = np.asarray(keys, dtype=np.int64)
        # a five-minute market's schedule (see the module text); None on daily bars
        self.clock = None if clock is None else {f: np.asarray(clock[f], dtype=np.int64) for f in CLOCK_FIELDS}
        if self.clock is not None and any(len(v) != len(self.keys) for v in self.clock.values()):
            raise ValueError("the schedule must have one entry per bar")
        self.interval = "1d" if self.clock is None else "5m"
        # five-minute bars: how long an order takes to place by hand (fills.py), for what `study` measures
        self.placement_bars = placement_bars
        self.calendar = bool(calendar)
        self.symbols = list(symbols)
        self.arrays = arrays
        self.store_kind = store_kind
        # values of registered signals, one per bar, that the code was given (by id)
        self.signals = dict(signals or {})
        # series the code was given, by name: one value per bar, placed by the day each value
        # became known (see the module text). Never part of `symbols` or `arrays`.
        self.reference = {name: np.asarray(v, dtype=np.float64) for name, v in (reference or {}).items()}
        if any(v.shape != (len(self.keys),) for v in self.reference.values()):
            raise ValueError("a series must have one value per bar")
        # explore and chart only (None elsewhere): the series the run offers that this job was not
        # given, because the code does not name them, and those of them the code then asked for
        self.offered: frozenset[str] | None = None
        self.asked: list[str] = []
        self.read: set[str] = set()                    # the series given that `data.ref` was called for
        # for the trial log (`account`): the (fund, field) pairs read, the fields read of all funds at once, and
        # the outcomes `study` worked out
        self.looked: set[tuple[str, str]] = set()
        self.looked_whole: set[str] = set()
        self.measured: set[str] = set()
        self._col = {s: i for i, s in enumerate(self.symbols)}

    def __len__(self) -> int:
        return int(self.keys.shape[0])

    def index(self, stop: int | None = None, start: int = 0) -> pd.Index:
        """Day labels for bars start..stop-1, as a new index that shares no memory with the store."""
        k = self.keys[start:stop]
        if self.clock is not None:
            return pd.DatetimeIndex(_minutes(k), name="bar_end", copy=False)
        if self.calendar:
            return pd.DatetimeIndex((k * 86_400).view("datetime64[s]"), name="day", copy=False)
        return pd.Index(np.array(k), dtype=k.dtype, name="day")

    @property
    def days(self) -> pd.Index:
        return self.index()

    def label(self, i: int):
        """A JSON-friendly label for bar i: 'YYYY-MM-DD' for calendar dates, the number otherwise."""
        k = int(self.keys[i])
        if self.clock is not None:
            return str(np.datetime64(k, "m")).replace("T", " ")      # 'YYYY-MM-DD HH:MM', the bar's end
        return str(np.datetime64(k, "D")) if self.calendar else k

    def labels(self) -> list:
        return [self.label(i) for i in range(len(self))]

    def column(self, symbol: str, field: str = "close") -> np.ndarray:
        """One symbol's full history for a field (trusted callers only)."""
        return self.arrays[_check_field(field)][:, self._column_of(symbol)]

    def not_given(self, name) -> np.ndarray:
        """What `data.ref` gives for a series this job does not have. Where the run offers it, made-up
        numbers, so that the code goes on and asks for whatever else it needs. The job then has no
        result: child.py throws it away, and the engine runs the code again with these series."""
        if self.offered is not None and isinstance(name, str) and name in self.offered:
            if name not in self.asked:
                self.asked.append(name)
            return 1.0 + np.random.default_rng(list(name.encode())).random(len(self))
        given = ", ".join(sorted(self.reference)) or "none"
        why = ("write every name out in full in the code, as in data.ref(\"NAME\"): the record of a signal lists the "
               "series it reads, so one put together from parts is not handed over" if self.offered is None else
               "it is not among those this run may read, which list_universe gives")
        raise KeyError(f"series {str(name)[:40]!r} was not given to this code; {why} (given: {given})")

    def account(self) -> dict:
        """What was read of this market through its views, for the trial log."""
        funds: dict[str, list[str]] = {}
        for fund, field in sorted(self.looked):
            funds.setdefault(fund, []).append(field)
        return {"funds": funds, "all_funds": sorted(self.looked_whole), "outcomes": sorted(self.measured)}

    def _column_of(self, symbol: str, reader: str = "series") -> int:
        try:
            return self._col[symbol]
        except (KeyError, TypeError):
            if isinstance(symbol, str) and symbol in FIELDS:
                right = f'data.frame("{symbol}")' if reader == "frame" else f'data.{reader}({A_FUND}, "{symbol}")'
                raise KeyError(f"{symbol} is one of data.fields, not a fund; write {right}") from None
            raise KeyError(f"unknown symbol {symbol!r}; data.symbols lists the available ones") from None

    def session_label(self, i: int) -> str:
        """The session date of bar i of a five-minute market, as 'YYYY-MM-DD'."""
        return str(np.datetime64(int(self.clock["session"][i]), "D"))

    def view(self, asof: int | None = None) -> "DataView":
        return DataView(self, asof) if self.clock is None else IntradayView(self, asof)


def _check_field(field: str) -> str:
    if field not in FIELDS:
        raise KeyError(f"unknown field {field!r}; data.fields lists the available ones")
    return field


def _check_bars(bars, available: int) -> int:
    if bars is None:
        return available
    if isinstance(bars, bool) or not isinstance(bars, (int, np.integer)) or bars < 1:
        raise ValueError("bars must be a whole number of 1 or more, or None for all bars")
    return min(int(bars), available)


class DataView:
    """The `data` object given to submitted code: a market positioned at one bar.

    Nothing after that bar can be read through it. Everything returned is a copy.

        data.symbols, data.fields, data.days, data.now, data.store_kind
        data.series(symbol, field="close", bars=None)   -> Series, the last `bars` values up to now
        data.price(symbol, field="close", back=0)       -> one value, `back` bars ago
        data.frame(field="close", symbols=None, bars=None) -> DataFrame, one column per symbol
        data.signal(signal_id, bars=None)               -> Series, a registered signal's values up to now
        data.ref(name, bars=None)                       -> Series, a series that is read and never held
        data.ref_names                                  -> the series this code was given
        data.next_session(k=1, bars=None)               -> DataFrame, what is known of the k-th session to come
                                                           (real days only)

    Day labels are calendar dates in a real store and whole numbers in a disguised one.
    """

    __slots__ = ("_m", "_asof")

    def __init__(self, market: MarketData, asof: int | None = None):
        n = len(market)
        if n == 0:
            raise ValueError("the market holds no bars")
        if asof is None:
            asof = n - 1
        if isinstance(asof, bool) or not isinstance(asof, (int, np.integer)) or not 0 <= asof < n:
            raise IndexError("asof must be the position of an existing bar")
        self._m = market
        self._asof = int(asof)

    def __repr__(self) -> str:
        return (f"<data: {len(self._m.symbols)} symbols, {self._asof + 1} bars up to {self._m.label(self._asof)}, "
                f"{self._m.store_kind} store>")

    @property
    def symbols(self) -> list[str]:
        return list(self._m.symbols)

    @property
    def fields(self) -> tuple[str, ...]:
        return FIELDS

    @property
    def store_kind(self) -> str:
        return self._m.store_kind

    @property
    def days(self) -> pd.Index:
        """The day labels up to now."""
        return self._m.index(self._asof + 1)

    @property
    def now(self):
        """The label of the current bar."""
        return self._m.index(self._asof + 1, self._asof)[0]

    def series(self, symbol: str, field: str = "close", bars: int | None = None) -> pd.Series:
        """The last `bars` values up to now (all of them when bars is None), indexed by day."""
        col = self._m._column_of(symbol)
        stop = self._asof + 1
        start = stop - _check_bars(bars, stop)
        values = np.array(self._m.arrays[_check_field(field)][start:stop, col], dtype=np.float64)
        self._m.looked.add((symbol, field))
        return pd.Series(values, index=self._m.index(stop, start), name=symbol)

    def price(self, symbol: str, field: str = "close", back: int = 0) -> float:
        """One value, `back` bars ago (0 is the current bar). NaN before the first bar."""
        if isinstance(back, bool) or not isinstance(back, (int, np.integer)) or back < 0:
            raise ValueError("back must be 0 or more: later bars are not available")
        col = self._m._column_of(symbol, "price")
        _check_field(field)
        self._m.looked.add((symbol, field))
        i = self._asof - int(back)
        if i < 0:
            return float("nan")
        return float(self._m.arrays[field][i, col])

    def frame(self, field: str = "close", symbols: Iterable[str] | None = None,
              bars: int | None = None) -> pd.DataFrame:
        """One column per symbol (all symbols when None), the last `bars` rows up to now."""
        names = self.symbols if symbols is None else list(symbols)
        cols = [self._m._column_of(s, "frame") for s in names]
        stop = self._asof + 1
        start = stop - _check_bars(bars, stop)
        values = np.array(self._m.arrays[_check_field(field)][start:stop][:, cols], dtype=np.float64)
        if symbols is None:
            self._m.looked_whole.add(field)
        else:
            self._m.looked.update((s, field) for s in names)
        return pd.DataFrame(values, index=self._m.index(stop, start), columns=names)


    @property
    def signal_ids(self) -> list[str]:
        """The registered signals this code was given."""
        return sorted(self._m.signals)

    def signal(self, signal_id: str, bars: int | None = None) -> pd.Series:
        """A registered signal's values, the last `bars` of them up to now, indexed by day."""
        try:
            values = self._m.signals[signal_id]
        except (KeyError, TypeError):
            given = ", ".join(sorted(self._m.signals)) or "none"
            raise KeyError(f"signal {str(signal_id)[:40]!r} was not given to this code (given: {given}); name a "
                           "registered signal by its id, written out in the code") from None
        stop = self._asof + 1
        start = stop - _check_bars(bars, stop)
        return pd.Series(np.array(values[start:stop], dtype=np.float64), index=self._m.index(stop, start),
                         name=signal_id)

    @property
    def ref_names(self) -> list[str]:
        """The series this code was given."""
        return sorted(self._m.reference)

    def ref(self, name: str, bars: int | None = None) -> pd.Series:
        """A series' values, the last `bars` of them up to now, indexed like `data.days`. Each
        value sits on the first bar on or after the day it became known, and a bar on which
        nothing new became known holds NaN (`.ffill()` carries the last known value forward)."""
        try:
            values = self._m.reference[name]
            self._m.read.add(name)
        except (KeyError, TypeError):
            values = self._m.not_given(name)
        stop = self._asof + 1
        start = stop - _check_bars(bars, stop)
        return pd.Series(np.array(values[start:stop], dtype=np.float64), index=self._m.index(stop, start), name=name)

    def next_session(self, k: int = 1, bars: int | None = None) -> pd.DataFrame:
        """What is known at each bar of the k-th session after its own, by the exchange's rules alone
        (exchange_days.py): weekday (0 for Monday), day and month, left_in_month (sessions of its month
        that follow it), after_holiday (a holiday on a weekday lies just before it) and short (it closes
        early). Not where days are numbers: weekdays and holidays would say which days they are."""
        if not self._m.calendar:
            raise ValueError("data.next_session needs calendar dates, and the days of this store are numbers")
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= k <= exchange_days.MOST_AHEAD:
            raise ValueError(f"k must be a whole number from 1 (the next session) to {exchange_days.MOST_AHEAD}")
        stop = self._asof + 1
        start = stop - _check_bars(bars, stop)
        days = (self._m.keys if self._m.clock is None else self._m.clock["session"])[start:stop]
        return pd.DataFrame(exchange_days.coming(days, int(k)), index=self._m.index(stop, start))


class IntradayView(DataView):
    """The `data` object on five-minute bars: everything a daily view offers, on bars instead of
    days, and the schedule of each bar.

        data.days       the bars' labels up to now: each bar's END, New York wall-clock time
                        (a value labelled 10:05 is the 10:00-10:05 bar, known from 10:05 on)
        data.interval   "5m"
        data.clock(bars=None) -> DataFrame indexed like data.days, one row per bar up to now:
            bar_start        the bar's start, New York time
            session          the session's date
            bars_since_open  1 for a session's first bar, 2 for the next ...
            bars_to_close    bars of the session still to come: 77 after the first bar of a full
                             session, 41 on a 13:00 close, 0 after the last

    Only regular-session bars are present. A bar in which a symbol did not trade holds NaN.
    """

    __slots__ = ()

    def __repr__(self) -> str:
        return (f"<data: {len(self._m.symbols)} symbols, {self._asof + 1} five-minute bars up to "
                f"{self._m.label(self._asof)}, {self._m.store_kind} store>")

    @property
    def interval(self) -> str:
        return "5m"

    def clock(self, bars: int | None = None) -> pd.DataFrame:
        stop = self._asof + 1
        start = stop - _check_bars(bars, stop)
        index = self._m.index(stop, start)
        c = self._m.clock
        return pd.DataFrame({
            "bar_start": pd.DatetimeIndex(_minutes(self._m.keys[start:stop] - 5), copy=False),
            "session": pd.DatetimeIndex(_minutes(c["session"][start:stop] * 1440), copy=False),
            "bars_since_open": np.array(c["since_open"][start:stop], dtype=np.int64),
            "bars_to_close": np.array(c["to_close"][start:stop], dtype=np.int64),
        }, index=index)


def _numeric(frame, name: str) -> np.ndarray:
    """A column as floats, to be read only: a column of floats is given as it is, without a copy."""
    if frame[name].dtype == np.float64:
        return frame[name].to_numpy()
    return pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)


class _Fund:
    """One fund's bars as traded and its events, and any field worked out from them."""

    def __init__(self, raw: Mapping, mine: np.ndarray, ratios: list, cash: list):
        self._raw, self._mine = raw, mine
        self.ratio = np.ones(len(mine))      # price ratio of a split executed on this bar
        self.div = np.zeros(len(mine))       # cash per share going ex-dividend on this bar
        for i, r in ratios:
            self.ratio[i] *= r
        for i, c in cash:
            self.div[i] += c

    def raw(self, column: str) -> np.ndarray:
        return self._raw[column][self._mine]

    @functools.cached_property
    def carried(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        close, ratio, div = self.raw("close"), self.ratio, self.div
        total_return = np.ones(len(close))
        total_return[1:] = (close[1:] + div[1:]) / (ratio[1:] * close[:-1])
        adj_close = close[0] * np.cumprod(total_return)
        # What carries a price of bar t over from the previous bar's close, and the dividend that
        # a holder of that price has also received. The bar's own close is in neither, so an
        # adjusted open (or high, low, vwap) does not depend on where its bar closes.
        carry = np.ones(len(close))
        carry[1:] = adj_close[:-1] / (ratio[1:] * close[:-1])
        paid = div.copy()
        paid[0] = 0.0            # an event on the first bar moves nothing: there is no earlier close
        return adj_close, carry, paid

    def field(self, name: str) -> np.ndarray:
        if name == "dividend":
            return self.div
        if name.startswith("raw_"):
            return self.raw(name.removeprefix("raw_"))
        if name == "volume":
            return self.raw("volume") * np.cumprod(self.ratio)
        adj_close, carry, paid = self.carried
        return adj_close if name == "close" else (self.raw(name) + paid) * carry


def _columns_behind(field: str) -> set[str]:
    """The columns of the bars that a field is worked out from."""
    if field == "dividend":
        return set()
    return {field.removeprefix("raw_")} | ({"close"} if field in ADJUSTED_PRICE_FIELDS else set())


class _Fields(Mapping):
    """The fields of a market, each worked out from the bars when it is first read and kept from then on.
    On five-minute bars all of them together are the largest thing the engine holds, and it reads two or
    three. A column of the bars is let go once every field that needs it is there."""

    def __init__(self, shape: tuple[int, int], raw: dict, funds: list):
        self._shape, self._raw, self._funds = shape, raw, funds
        self._made: dict[str, np.ndarray] = {}

    def __getitem__(self, field: str) -> np.ndarray:
        raw = self._raw          # taken before looking: another thread may finish this field and let columns go
        if field not in self._made:
            if field not in FIELDS:
                raise KeyError(field)
            out = np.full(self._shape, np.nan, dtype=np.float64)
            for j, mine, rows, ratios, cash in self._funds:
                out[rows, j] = _Fund(raw, mine, ratios, cash).field(field)
            self._made.setdefault(field, out)
            needed = set().union(*(_columns_behind(f) for f in FIELDS if f not in self._made))
            self._raw = {c: v for c, v in self._raw.items() if c in needed}
        return self._made[field]

    def __iter__(self):
        return iter(FIELDS)

    def __len__(self) -> int:
        return len(FIELDS)

    def all_at_once(self) -> dict[str, np.ndarray]:
        """Every field as a plain dict, with each fund's events worked out once: quicker where all fit easily."""
        out = {f: np.full(self._shape, np.nan, dtype=np.float64) for f in FIELDS}
        for j, mine, rows, ratios, cash in self._funds:
            fund = _Fund(self._raw, mine, ratios, cash)
            for f in FIELDS:
                out[f][rows, j] = fund.field(f)
        return out


def build_market(bars, splits=None, dividends=None, store_kind: str = "real",
                 symbols: Iterable[str] | None = None, clock: dict | None = None) -> MarketData:
    """Build the adjusted market from curated tables (prices as traded plus events).

    bars: ticker, date, open, high, low, close, volume, vwap.
    splits: ticker, known_date, split_from, split_to.  dividends: ticker, known_date, cash_amount.
    Rows without a positive close are left out. See the module text for the adjustment rule.

    symbols: the symbols the market is to have, in that order. Without it they are the symbols
    that have bars. With it, a symbol that has no bar in `bars` is still there, as a column of
    NaN: on history cut off before a fund's first bar the fund is known but has no values yet,
    which is not the same as an unknown symbol.

    clock: a five-minute market's schedule, {"key": bar end in minutes, and CLOCK_FIELDS}, one
    entry per scheduled bar. Then `date` and `known_date` hold minute keys (an event's key is the
    start of its day), and the rows are the schedule's, not the days that have bars.
    """
    if bars is None or len(bars) == 0:
        raise ValueError("there are no bars")
    if clock is None:
        keys, calendar = day_keys(bars["date"])
    else:
        keys, calendar = np.asarray(bars["date"], dtype=np.int64), True
    # Keep the integer codes through the per-symbol masks on large five-minute histories.
    coded = clock is not None and isinstance(bars["ticker"].dtype, pd.CategoricalDtype)
    tickers = bars["ticker"].array if coded else bars["ticker"].to_numpy(dtype=object)
    raw = {f: _numeric(bars, f) for f in ("open", "high", "low", "close", "volume", "vwap")}
    # The rows that count are marked and picked out one symbol at a time: on five-minute bars a copy of
    # every column without the others is the largest thing a job would hold.
    use = np.isfinite(raw["close"]) & (raw["close"] > 0)
    if not use.any():
        raise ValueError("there are no bars with a positive close")

    if clock is None:
        all_days = np.unique(keys[use])
    else:
        all_days = np.asarray(clock["key"], dtype=np.int64)
        if len(all_days) == 0 or np.any(np.diff(all_days) <= 0):
            raise ValueError("the schedule's keys must be increasing")
        pos = np.minimum(np.searchsorted(all_days, keys), len(all_days) - 1)
        use &= all_days[pos] == keys                 # a bar off the schedule is not a regular bar
        del pos
        if not use.any():
            raise ValueError("there are no bars on the schedule")
    present = sorted(tickers[use].unique().tolist()) if coded else sorted(set(tickers[use].tolist()))
    if symbols is None:
        symbols = present
    else:
        symbols = list(symbols)
        if len(set(symbols)) != len(symbols) or not set(present) <= set(symbols):
            raise ValueError("the list of symbols must name each symbol once and include every symbol that has bars")
    n, m = len(all_days), len(symbols)

    if clock is None:
        split_keys = _event_keys(splits, calendar)
        div_keys = _event_keys(dividends, calendar)
    else:
        split_keys = (np.asarray(splits["known_date"], dtype=np.int64) if splits is not None and len(splits)
                      else np.empty(0, dtype=np.int64))
        div_keys = (np.asarray(dividends["known_date"], dtype=np.int64) if dividends is not None and len(dividends)
                    else np.empty(0, dtype=np.int64))
    split_tick = splits["ticker"].to_numpy(dtype=object) if len(split_keys) else np.empty(0, dtype=object)
    div_tick = dividends["ticker"].to_numpy(dtype=object) if len(div_keys) else np.empty(0, dtype=object)
    split_from = _numeric(splits, "split_from") if len(split_keys) else np.empty(0)
    split_to = _numeric(splits, "split_to") if len(split_keys) else np.empty(0)
    div_cash = _numeric(dividends, "cash_amount") if len(div_keys) else np.empty(0)

    funds = []
    for j, sym in enumerate(symbols):
        mine = np.flatnonzero(use & (tickers == sym))
        if len(mine) == 0:
            continue                 # no bar yet in this data: the column stays NaN
        k = keys[mine]
        order = np.argsort(k, kind="stable")
        k, mine = k[order], mine[order]
        first = np.concatenate(([True], k[1:] != k[:-1]))  # one bar per day (or slot): keep the first
        k, mine = k[first], mine[first]
        count = len(k)

        ratios, cash = [], []    # the bars on which a split is executed or a dividend goes ex, with what it does
        for e in np.flatnonzero(split_tick == sym):
            f_, t_ = split_from[e], split_to[e]
            i = int(np.searchsorted(k, split_keys[e], side="left"))
            if 0 < i < count and np.isfinite(f_) and np.isfinite(t_) and f_ > 0 and t_ > 0:
                ratios.append((i, f_ / t_))
        for e in np.flatnonzero(div_tick == sym):
            i = int(np.searchsorted(k, div_keys[e], side="left"))
            first_bar_day = i == 0 and div_keys[e] == k[0]
            if (0 < i < count or first_bar_day) and np.isfinite(div_cash[e]):
                cash.append((i, div_cash[e]))
        funds.append((j, mine.astype(np.int32), np.searchsorted(all_days, k).astype(np.int32), ratios, cash))

    arrays = _Fields((n, m), raw, funds)
    if clock is None:
        arrays = arrays.all_at_once()
    return MarketData(all_days, calendar, symbols, arrays, store_kind,
                      clock=None if clock is None else {f: clock[f] for f in CLOCK_FIELDS})


def place_series(keys: np.ndarray, known: np.ndarray, dates: np.ndarray, values: np.ndarray,
                 sessions: np.ndarray | None = None) -> np.ndarray:
    """One value per bar from a series' rows (see "Series" in the module text).

    keys: the bars' labels, increasing. known, dates, values: one entry per row of the series,
    the key from which a value may be read, the key of the day it describes, and the value.
    A row lands on the first bar whose key is on or after `known`; rows that are known only after
    the last bar land nowhere. Of several rows on one bar the one with the latest `dates` stays.
    sessions: on five-minute bars, each bar's session; a value then holds for the rest of the
    session it landed in, and for no other.
    """
    out = np.full(len(keys), np.nan, dtype=np.float64)
    known = np.asarray(known, dtype=np.int64)
    if len(known) == 0 or len(keys) == 0:
        return out
    dates = np.asarray(dates, dtype=np.int64)
    values = np.asarray(values, dtype=np.float64)
    pos = np.searchsorted(keys, known, side="left")
    on_a_bar = pos < len(keys)
    pos, dates, values = pos[on_a_bar], dates[on_a_bar], values[on_a_bar]
    if len(pos) == 0:
        return out
    order = np.lexsort((dates, pos))                 # by bar, then by the day described
    pos, values = pos[order], values[order]
    last = np.concatenate((pos[1:] != pos[:-1], [True]))
    out[pos[last]] = values[last]
    if sessions is not None:
        sessions = np.asarray(sessions, dtype=np.int64)
        landed = np.flatnonzero(np.isfinite(out))
        if len(landed):
            # the latest bar at or before each bar on which a value landed, if in the same session
            at = np.searchsorted(landed, np.arange(len(keys)), side="right") - 1
            source = landed[np.maximum(at, 0)]
            same = (at >= 0) & (sessions[source] == sessions)
            out = np.where(same, out[source], np.nan)
    return out


def market_from_columns(symbols: list[str], calendar: bool, store_kind: str, bars: dict, splits: dict,
                        dividends: dict, signals: dict | None = None, clock: dict | None = None,
                        series: dict | None = None, series_names: list[str] | None = None,
                        placement_bars: int = DEFAULT_PLACEMENT_BARS) -> MarketData:
    """Build the market from plain column arrays, the form in which a job's input tables travel.

    In every table `ticker` holds positions in `symbols` and the day column holds int64 day keys
    (days since 1970-01-01 when `calendar` is true, a disguised store's day numbers otherwise).

    series: the rows of the series the job was given, as columns "name" (positions in
    `series_names`), "date", "known_date" and "value"; on five-minute bars `known_date` holds the
    minute key from which the value may be read.
    """
    names = np.array(list(symbols), dtype=object)

    def frame(columns: dict, day_column: str) -> pd.DataFrame:
        cols = dict(columns)
        codes = np.asarray(cols.pop("ticker"), dtype=np.int64)
        days = np.asarray(cols.pop(day_column), dtype=np.int64)
        if clock is not None:
            # Reuse the codes instead of creating a string for every bar in each look-ahead job.
            return pd.DataFrame({"ticker": pd.Categorical.from_codes(codes, categories=names),
                                 day_column: days, **cols}, copy=False)
        out = {"ticker": names[codes] if len(codes) else np.empty(0, dtype=object),
               day_column: days.astype("datetime64[D]") if calendar else days}
        out.update({k: np.asarray(v, dtype=np.float64) for k, v in cols.items()})
        return pd.DataFrame(out)

    # every symbol the job was given, whether or not it has a bar in these tables: the same code
    # run on shortened history must find the same symbols
    market = build_market(frame(bars, "date"), frame(splits, "known_date"), frame(dividends, "known_date"),
                          store_kind=store_kind, symbols=list(symbols), clock=clock)
    market.placement_bars = placement_bars
    for name, values in (signals or {}).items():
        values = np.asarray(values, dtype=np.float64)
        if values.shape != (len(market),):
            raise ValueError(f"signal {name!r} must have one value per bar")
        market.signals[name] = values
    if series_names:
        if set(series_names) & set(symbols):
            raise ValueError("a series may not have the name of a symbol")
        codes = np.asarray(series["name"], dtype=np.int64)
        sessions = None if market.clock is None else market.clock["session"]
        for i, name in enumerate(series_names):
            mine = codes == i
            market.reference[name] = place_series(market.keys, np.asarray(series["known_date"])[mine],
                                                  np.asarray(series["date"])[mine],
                                                  np.asarray(series["value"])[mine], sessions)
    return market
