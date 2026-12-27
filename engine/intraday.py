"""The five-minute track: its blocks of history, its schedule of bars, and the tables a job gets.

A run names the track as its store, `intraday` (`research run start --store intraday`). It reads
the real curated zone's five-minute bars (`bars_5m`, regular session only) with the funds'
splits and dividends, for the instance's own funds. The store is the key every ledger rule
already compares on, so a signal registered on five-minute bars is compared, shown and reused
only within this track, and its card says `"store": "intraday"`.

Blocks (config/data.yaml, under `intraday`; each optional, the template's value by default):

    discovery_start      2017-01-01   finders see five-minute bars from here ...
    signal_test_start    2021-01-01   ... up to the day before this: their cap
    strategy_test_start  2023-01-01   the signal-test block ends the day before this

A finder's working copy holds the discovery block and nothing else: bars are cut physically at
both ends when it is built. When a finder registers a signal, the engine measures it once on the
signal-test block (engine/tools/signals.py, measure_unseen), from a second copy that ends the day
before `strategy_test_start`; nothing of the strategy-test block is ever copied for a finder.

The schedule. A five-minute market has one row per scheduled regular slot of every exchange
session (XNYS, from engine/sessions.py, early closes included) from the first session that has a
bar to the last. A slot in which a fund did not trade stays empty (NaN); nothing is filled in.
Keys are bar ends in minutes since 1970-01-01 on New York's wall clock, which increase through
every regular session whatever the time of year; an event's key is the start of its known day,
so it takes effect on the first bar observed that day or after. The schedule is built here, in
trusted code, and handed to the child with the bars: no calendar package runs in the sandbox.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .config import ConfigError, Instance
from .runner import BAR_COLUMNS, JobData, RunnerError, series_columns
from .sandbox.fills import DEFAULT_PLACEMENT_BARS
from .sessions import EXCHANGE_TZ, schedule

TRACK = "intraday"
EVALUATOR_REFUSAL = ("Five-minute evaluation is unavailable. The evaluator's gates have not been "
                     "calibrated on this track. The strategy test remains closed.")
DEVELOPER_DEFAULTS = {
    "placement_bars": DEFAULT_PLACEMENT_BARS,
    "walk_forward_train_sessions": 756,
    "walk_forward_test_sessions": 252,
    "walk_forward_gap_sessions": 2,
}
DATASETS = ("bars_5m", "splits", "dividends")
BAR_MINUTES = 5
MINUTES_PER_DAY = 1440
EPOCH = date(1970, 1, 1)
BLOCK_DEFAULTS = {
    "discovery_start": date(2017, 1, 1),
    "signal_test_start": date(2021, 1, 1),
    "strategy_test_start": date(2023, 1, 1),
}
BARS_NOTE = ("Five-minute bars of the regular session (09:30 to 16:00 New York time, 13:00 on early closes), "
             "prices as traded with splits and dividends applied as on daily bars. Each bar is labelled by its end: "
             "the value at 10:05 is the 10:00-10:05 bar, known from 10:05. Every scheduled slot is a row; a slot in "
             "which a fund did not trade holds NaN, and no price is filled in. The last bar's close is the last trade "
             "before the closing auction, not the official close.")


def developer_settings(inst: Instance) -> dict:
    """Only five-minute runs record these settings. Daily research settings stay unchanged."""
    section = inst.data_settings.get("intraday") or {}
    settings = {key: section.get(key, default) for key, default in DEVELOPER_DEFAULTS.items()}
    for key, value in settings.items():
        minimum = 1 if key == "walk_forward_test_sessions" else 0
        if type(value) is not int or value < minimum:
            raise ConfigError(f"config/data.yaml: intraday.{key} must be a whole number of at least {minimum}")
    if settings["walk_forward_train_sessions"] - settings["walk_forward_gap_sessions"] < 2:
        raise ConfigError("config/data.yaml: intraday.walk_forward_train_sessions must leave at least "
                          "two sessions after walk_forward_gap_sessions")
    return settings


def blocks(inst: Instance) -> dict:
    """The track's block dates from config/data.yaml (`intraday`), each defaulting to the
    template's, checked: discovery_start < signal_test_start < strategy_test_start. Returns the
    three dates and, derived from them, `finder_cap` (the last day a finder sees) and
    `signal_test_end` (the last day measured at registration)."""
    section = inst.data_settings.get("intraday") or {}
    if not isinstance(section, dict):
        raise ConfigError("config/data.yaml: intraday must hold settings as `name: value` lines")
    out = {}
    for name, default in BLOCK_DEFAULTS.items():
        value = section.get(name)
        if value is None:
            out[name] = default
            continue
        try:
            out[name] = value if isinstance(value, date) else date.fromisoformat(str(value))
        except ValueError:
            raise ConfigError(f"config/data.yaml: intraday.{name} must be a date (YYYY-MM-DD), not {value!r}") from None
    if not out["discovery_start"] < out["signal_test_start"] < out["strategy_test_start"]:
        raise ConfigError("config/data.yaml: the intraday blocks must be in order: discovery_start before "
                          "signal_test_start before strategy_test_start")
    out["finder_cap"] = out["signal_test_start"] - timedelta(days=1)
    out["signal_test_end"] = out["strategy_test_start"] - timedelta(days=1)
    return out


def blocks_text(b: dict) -> dict:
    """The blocks as a run records them and list_universe shows them."""
    return {"discovery": [b["discovery_start"].isoformat(), b["finder_cap"].isoformat()],
            "signal_test": [b["signal_test_start"].isoformat(), b["signal_test_end"].isoformat()],
            "strategy_test_start": b["strategy_test_start"].isoformat()}


def day_minutes(d: date) -> int:
    """The key of the start of day `d`: minutes since 1970-01-01."""
    return (d - EPOCH).days * MINUTES_PER_DAY


def session_schedule(first: date, last: date) -> dict[str, np.ndarray]:
    """Every scheduled regular bar of every exchange session from `first` to `last`, in order:
    {"key": bar end in minutes, "session": the session's day (days since 1970-01-01),
    "since_open": 1 .. n, "to_close": n - 1 .. 0}."""
    parts = {"key": [], "session": [], "since_open": [], "to_close": []}
    for year in range(first.year, last.year + 1):
        for day, (opens, closes) in sorted(schedule(year).items()):
            if not first <= day <= last:
                continue
            n = (closes - opens) // BAR_MINUTES
            ends = day_minutes(day) + opens + BAR_MINUTES * np.arange(1, n + 1, dtype=np.int64)
            parts["key"].append(ends)
            parts["session"].append(np.full(n, (day - EPOCH).days, dtype=np.int64))
            parts["since_open"].append(np.arange(1, n + 1, dtype=np.int64))
            parts["to_close"].append(np.arange(n - 1, -1, -1, dtype=np.int64))
    if not parts["key"]:
        return {k: np.empty(0, dtype=np.int64) for k in parts}
    return {k: np.concatenate(v) for k, v in parts.items()}


def _end_keys(bar_end: pd.Series) -> np.ndarray:
    ends = pd.to_datetime(bar_end)
    if ends.dt.tz is None:
        raise RunnerError("five-minute bars must carry time-zone-aware bar ends")
    local = ends.dt.tz_convert(EXCHANGE_TZ).dt.tz_localize(None)
    return local.to_numpy().astype("datetime64[m]").astype(np.int64)


def _day_keys(values) -> np.ndarray:
    days = pd.to_datetime(pd.Series(values)).to_numpy().astype("datetime64[D]").astype(np.int64)
    return days * MINUTES_PER_DAY


def read_bars(copy: Path, tickers: list[str] | None = None) -> Iterator[pd.DataFrame]:
    """The five-minute bars of a working copy, one file (a month) at a time and only what `job_data`
    reads: the whole table as one frame takes several times the memory of the columns made from it."""
    for f in sorted((copy / "bars_5m").glob("*.parquet")):
        bars = pq.read_table(f, columns=["ticker", "date", "bar_end", "regular_session", *BAR_COLUMNS])
        bars = bars.to_pandas(date_as_object=False)       # a day as an object each takes longer to read and to compare
        yield bars if tickers is None else bars[bars["ticker"].isin(tickers)]


def _bar_columns(frames: Iterable[pd.DataFrame]) -> tuple[list[str], date, date, dict]:
    """The regular-session bars of these frames, in their order, as plain columns: the funds, sorted;
    the first and the last day with a bar; and the table a job is given."""
    parts, tickers, days, rows = [], [], [], 0
    for bars in frames:
        rows += len(bars)
        if "regular_session" in bars:
            bars = bars[bars["regular_session"].fillna(False).astype(bool)]
        if len(bars) == 0:
            continue
        days += pd.to_datetime(bars["date"].agg(["min", "max"])).tolist()
        tickers.append(pd.Categorical(bars["ticker"].astype(str)))
        parts.append({"date": _end_keys(bars["bar_end"]), **{c: _numbers(bars, c) for c in BAR_COLUMNS}})
    if not parts:
        raise RunnerError("the working copy holds no " + ("regular-session " if rows else "") + "five-minute bars")
    symbols = sorted({str(c) for t in tickers for c in t.categories})
    place = {s: i for i, s in enumerate(symbols)}
    table = {"ticker": np.concatenate([np.array([place[c] for c in t.categories], dtype=np.int32)[t.codes] for t in tickers])}
    for c in ("date", *BAR_COLUMNS):
        table[c] = np.concatenate([p.pop(c) for p in parts])      # popped: never two copies of all the columns
    return symbols, min(days).date(), max(days).date(), table


def _numbers(frame: pd.DataFrame, name: str) -> np.ndarray:
    return np.asarray(frame[name].astype("float64").to_numpy(), dtype=np.float64)


def job_data(bars: pd.DataFrame | Iterable[pd.DataFrame] | None, splits: pd.DataFrame | None, dividends: pd.DataFrame | None,
             store_kind: str = "real", through: date | None = None, series: pd.DataFrame | None = None,
             series_names: list[str] | None = None, placement_bars: int = DEFAULT_PLACEMENT_BARS) -> JobData:
    """The tables of a five-minute run in the form jobs are given: bars keyed by their end, events
    by the start of their day, and the schedule from the first session with a bar to the last
    session on or before `through` (by default the last session with a bar). A run passes its cap,
    so that its schedule ends at the block's end even when no fund traded in its last session, and
    a longer copy through a later day begins with exactly the same bars.

    bars: one frame, or several that follow each other (`read_bars`).

    placement_bars: how long an order takes to place by hand, which decides where the windows of
    return outcomes begin and end (engine/sandbox/fills.py).

    series: the rows of `series_daily`. A daily value is joined by session: its key is the start
    of the day after it became known, so it is first there in the next session, where it holds
    for every bar (engine/sandbox/market.py, place_series)."""
    symbols, first, last, b = _bar_columns([] if bars is None else [bars] if isinstance(bars, pd.DataFrame) else bars)
    clock = session_schedule(first, through or last)
    code = {s: i for i, s in enumerate(symbols)}

    def events(frame, columns):
        if frame is None or len(frame) == 0:
            return {"ticker": np.empty(0, np.int32), "known_date": np.empty(0, np.int64),
                    **{c: np.empty(0, np.float64) for c in columns}}
        et = frame["ticker"].astype(object).to_numpy()
        keep = np.array([t in code for t in et], dtype=bool)
        out = {"ticker": np.array([code[t] for t in et[keep]], dtype=np.int32),
               "known_date": _day_keys(frame["known_date"])[keep]}
        out.update({c: _numbers(frame, c)[keep] for c in columns})
        return out

    names, table = series_columns(series, True, series_names)
    table = dict(table, date=table["date"] * MINUTES_PER_DAY, known_date=(table["known_date"] + 1) * MINUTES_PER_DAY)
    return JobData(symbols, True, store_kind, b, events(splits, ("split_from", "split_to")),
                   events(dividends, ("cash_amount",)), clock=clock, series=table, series_names=names,
                   placement_bars=placement_bars)
