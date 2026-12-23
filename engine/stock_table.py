"""Engine-only daily stock rows from the yearly EODHD sample. See docs/stock-table.md.

Read one code's complete history at a time, including the years it wasn't a member.
Spool the result by year, then order each year by day and numeric ID for column scans.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import re
import tempfile
from bisect import bisect_right
from collections import defaultdict
from contextlib import ExitStack
from datetime import date
from functools import cache
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as arrow_csv
import pyarrow.parquet as pq

from .sessions import schedule
from .storage import Storage
from .util import canonical_json, sha256_hex

DATASET = "stocks_daily"
PREFIX = "raw/eodhd"
VERSION = 1
PARTS = [None, "most_traded", "smaller"]
REASONS = [None, "no_previous", "gap", "off_calendar", "bad_price", "suspected_split", "split_mismatch", "bad_split"]

# Compact records only for the temporary transpose from stock histories to years.
# Keep prices and traded value at double precision. Returns are fractions.
ROW = np.dtype([
    ("stock_id", "uint64"), ("date", "datetime64[D]"),
    ("open", "float64"), ("high", "float64"), ("low", "float64"), ("close", "float64"),
    ("volume", "float64"), ("traded_value", "float64"),
    ("close_return", "float32"), ("intraday_return", "float32"), ("overnight_return", "float32"),
    ("sessions_since", "int32"), ("part", "uint8"), ("reason", "uint8"),
])
SCHEMA = pa.schema([(name, pa.from_numpy_dtype(ROW[name])) for name in ROW.names[:-2]] + [
    ("known_date", pa.date32()), ("is_member", pa.bool_()), ("sample_part", pa.string()),
    ("return_flagged", pa.bool_()), ("flag_reason", pa.string()),
])
FIELDS = ["Date", "Open", "High", "Low", "Close", "Adjusted_close", "Volume"]
TYPES = {field: pa.date32() if field == "Date" else pa.float64() for field in FIELDS}


def stock_id(code: str) -> int:
    """Keep the whole provider code, including an earlier company's _old suffix, in the hash."""
    return int(sha256_hex(code.encode())[:16], 16)


def _members(files) -> dict:
    by_year = {}
    for _, batch in files:
        for year, groups in batch.items():
            members = {}
            for part, label in enumerate(PARTS[1:], 1):
                for code in groups[label]:
                    if code in members:
                        raise ValueError(f"duplicate EODHD member in {year}")
                    members[code] = part
            by_year.setdefault(int(year), members)
    return by_year


def _splits(text: str) -> dict[date, float]:
    factors = {}
    for row in csv.DictReader(io.StringIO(text)):
        day = date.fromisoformat(row["Date"])
        try:
            new, old = map(float, row["Stock Splits"].split("/"))
            ratio = new / old if new > 0 and old > 0 else np.nan
        except (ValueError, AttributeError):
            ratio = np.nan
        if not math.isfinite(ratio) or factors.get(day, ratio) != ratio:
            ratio = np.nan
        factors[day] = ratio
    return factors


def _events(days, factors):
    """Shares received per old share in (previous row, this row], including non-trading days."""
    received = np.ones(len(days))
    for day, factor in sorted(factors.items()):
        i = days.searchsorted(np.datetime64(day))
        if 0 < i < len(days):
            received[i] *= factor
    return received


def _volume(days, reported, factors):
    """Undo only splits strictly after the bar. Split-day volume is already on the new basis."""
    volume = reported.copy()
    for day, factor in sorted(factors.items(), reverse=True):
        volume[days < np.datetime64(day)] /= factor
    return np.where(np.isfinite(volume) & (volume >= 0), volume, np.nan)


@cache
def _calendar(first: int, last: int):
    return np.array([d for year in range(first, last + 1) for d in schedule(year)], dtype="datetime64[D]")


def _gaps(days, years):
    calendar = _calendar(int(years[0]), int(years[-1]))
    positions = calendar.searchsorted(days)
    valid = calendar[positions.clip(max=len(calendar) - 1)] == days
    gaps = np.zeros(len(days), dtype=np.int32)
    gaps[1:] = np.where(valid[1:] & valid[:-1], np.diff(positions), 0)
    return gaps


def _previous(values):
    return np.r_[np.nan, values[:-1]]


def _divide(a, b):
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ratio = a / b
    return np.where((a > 0) & (b > 0) & np.isfinite(ratio), ratio, np.nan)


# Candidate sizes only for the warning. They are never used as adjustments.
SIZES = np.array([1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30, 40, 50, 100])
RATIOS = np.r_[1 / SIZES[::-1], SIZES]


def _suspected(price, volume, implied):
    """A split-like overnight price step needs corroboration from volume.

    When the feed adjusted volume even for an omitted event, the reported share counts
    can be level. Require confirmation from the change in adjusted/raw price in that case.
    """
    inverse = _divide(1, price)
    i = RATIOS.searchsorted(inverse).clip(1, len(RATIOS) - 1)
    factor = np.where(inverse ** 2 < RATIOS[i - 1] * RATIOS[i], RATIOS[i - 1], RATIOS[i])
    near = np.abs(price * factor - 1) <= 0.05
    opposite = np.where(factor > 1, volume > 1.2, volume < 1 / 1.2)
    reciprocal = opposite & (volume / factor >= 0.65) & (volume / factor <= 1.55)
    # A discontinuity in the vendor's adjustment scale is independent evidence.
    # Allow a wider price and volume range when both adjusted fields support it.
    rebased = ((np.abs(implied / factor - 1) <= 0.05) & (np.abs(price * factor - 1) <= 0.10)
               & (volume >= 0.5) & (volume <= 2))
    return (near & reciprocal) | rebased


def _returns(rows, factors, implied, volume_change):
    close, opening = rows["close"], rows["open"]
    prev = _previous(close)
    overnight = _divide(opening, prev)
    missing = (factors == 1) & _suspected(overnight, volume_change, implied)
    mismatch = (factors != 1) & (np.abs(implied / factors - 1) > 0.15)
    invalid = ~np.isfinite(factors) | (factors <= 0)
    gaps = rows["sessions_since"]
    intraday = _divide(close, opening)
    bad = ~np.isfinite(intraday) | ~np.isfinite(overnight)
    reason = rows["reason"]
    reason[gaps > 1] = REASONS.index("gap")
    reason[gaps == 0] = REASONS.index("off_calendar")
    reason[bad] = REASONS.index("bad_price")
    reason[missing] = REASONS.index("suspected_split")
    reason[mismatch] = REASONS.index("split_mismatch")
    reason[invalid] = REASONS.index("bad_split")
    reason[0] = REASONS.index("no_previous")
    trusted = np.where(missing | mismatch | invalid, np.nan, factors)
    rows["close_return"] = _divide(close, prev) * trusted - 1
    rows["overnight_return"] = overnight * trusted - 1
    rows["intraday_return"] = intraday - 1


def _prices(data: bytes):
    table = arrow_csv.read_csv(pa.BufferReader(data), read_options=arrow_csv.ReadOptions(use_threads=False),
                               convert_options=arrow_csv.ConvertOptions(column_types=TYPES, include_columns=FIELDS))
    if table["Date"].null_count:
        raise ValueError("EODHD bar without a date")
    return {k: table[k].to_numpy() for k in FIELDS}


def _history(files, snapshots, spool):
    """Combine batches by date, keeping the earliest observation of an overlapping bar."""
    columns = defaultdict(list)
    vintages = sorted(snapshots)
    for stamp, offset, size in files:
        spool.seek(offset)
        bars = _prices(spool.read(size))
        days = bars["Date"]
        if not len(days):
            continue
        for name, values in bars.items():
            columns[name].append(values)
        basis = max(0, bisect_right(vintages, stamp) - 1)
        factors = snapshots[vintages[basis]] if vintages else {}
        columns["as_traded"].append(_volume(days, bars["Volume"], factors))
        columns["vintage"].append(np.full(len(days), stamp.toordinal(), dtype=np.int32))
    if not columns:
        return None
    # _volume applies to the source's own ordering. Sort and deduplicate the dates here.
    days, first = np.unique(np.concatenate(columns["Date"]), return_index=True)
    bars = {k: np.concatenate(chunks)[first] for k, chunks in columns.items()}
    # A refreshed list takes effect on its snapshot day. Never apply a
    # late correction to an interval which already ended.
    received = np.ones(len(days))
    for i, stamp in enumerate(vintages):
        start = days.searchsorted(np.datetime64(stamp)) if i else 0
        if start < len(days):
            received[start:] = _events(days, snapshots[stamp])[start:]
    return bars, received


def _stock(code, bars, received, members):
    days = bars["Date"]
    years = days.astype("datetime64[Y]").astype(int) + 1970
    rows = np.zeros(len(days), dtype=ROW)
    rows["stock_id"] = stock_id(code)
    rows["date"] = days
    for name in ("Open", "High", "Low", "Close"):
        rows[name.lower()] = bars[name]
    rows["volume"] = bars["as_traded"]
    rows["traded_value"] = np.where(rows["close"] > 0, rows["close"] * rows["volume"], np.nan)
    rows["sessions_since"] = _gaps(days, years)

    # Adjusted close is only a check on split evidence within a single price
    # snapshot. A subsequent common rescaling of the two days cancels.
    same = bars["vintage"] == _previous(bars["vintage"])
    scale = _divide(bars["Adjusted_close"], bars["Close"])
    implied = np.where(same, _divide(scale, _previous(scale)), np.nan)
    change = np.where(same, _divide(bars["Volume"], _previous(bars["Volume"])),
                      _divide(rows["volume"], _previous(rows["volume"])))
    _returns(rows, received, implied, change)
    starts = np.r_[0, np.flatnonzero(np.diff(years)) + 1]
    for start, block in zip(starts, np.split(rows, starts[1:])):
        year = int(years[start])
        block["part"] = members.get(year, {}).get(code, 0)
        yield year, block


def _inputs(storage, folder):
    """Stage compressed objects once. Raw files have no specified manifest or checksums."""
    inputs = {"version": VERSION, "calendar": version("exchange-calendars")}
    groups = defaultdict(list)
    for key in storage.list(PREFIX):
        kind = key.removeprefix(f"{PREFIX}/").split("/")[0]
        if kind not in ("sample", "eod", "splits") or not key.endswith(".json.gz"):
            continue
        if kind == "sample" and "/members-" not in key:
            continue
        data = storage.get(key)
        inputs[key] = sha256_hex(data)
        path = folder / str(len(inputs))
        path.write_bytes(data)
        dates = re.findall(r"\d{4}-\d{2}-\d{2}", key)
        stamp = date.fromisoformat(dates[-1]) if dates else date.min
        groups[kind].append((stamp, path))
    return groups, sha256_hex(canonical_json(inputs))


def _batches(files):
    for stamp, path in sorted(files, key=lambda pair: pair[0]):
        with gzip.open(path, "rt", encoding="utf-8") as source:
            yield stamp, json.load(source)


def _transpose(groups, folder, stack):
    """Index the CSV payloads on disk so multiple batches of a stock form one history."""
    members = _members(_batches(groups["sample"]))
    splits = defaultdict(dict)
    for stamp, batch in _batches(groups["splits"]):
        for code, text in batch.items():
            # An explicit null is evidence that this snapshot had no known splits.
            splits[code].setdefault(stamp, {}).update(_splits(text) if text else {})
    spool = stack.enter_context(tempfile.TemporaryFile(dir=folder))
    files = defaultdict(list)
    for stamp, batch in _batches(groups["eod"]):
        for code, text in batch.items():
            if text:
                offset = spool.tell()
                files[code].append((stamp, offset, spool.write(text.encode())))
    if len({stock_id(code) for code in files}) != len(files):
        raise ValueError("EODHD stock ID collision")
    years = {}
    for code in sorted(files):
        history = _history(files[code], splits[code], spool)
        if history is None:
            continue
        for year, rows in _stock(code, *history, members):
            if year not in years:
                years[year] = stack.enter_context((folder / f"{year}.bin").open("wb"))
            years[year].write(rows.tobytes())
    return sorted(years)


def _parquet(rows):
    rows = rows[np.lexsort((rows["stock_id"], rows["date"]))]
    columns = {name: pa.array(rows[name], from_pandas=True) for name in ROW.names[:-2]}
    columns["known_date"] = columns["date"]
    columns["sessions_since"] = pa.array(rows["sessions_since"], mask=rows["sessions_since"] == 0)
    columns["is_member"] = rows["part"] != 0
    columns["sample_part"] = pa.array(PARTS).take(rows["part"])
    columns["return_flagged"] = rows["reason"] != 0
    columns["flag_reason"] = pa.array(REASONS).take(rows["reason"])
    table = pa.table(columns, schema=SCHEMA)
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="zstd", compression_level=3, row_group_size=64_000,
                   use_dictionary=["stock_id", "sample_part", "flag_reason", "date", "known_date", "sessions_since"],
                   use_byte_stream_split=[f.name for f in SCHEMA if pa.types.is_floating(f.type)])
    return buf.getvalue()


def build(storage: Storage, index: dict, root: str, full: bool) -> int | None:
    """A changed source can affect any year. Rebuild only years whose records changed."""
    old = {e["partition"]: e for e in index["files"] if e["dataset"] == DATASET}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        groups, digest = _inputs(storage, folder)
        if not groups.get("eod") and not old and DATASET not in index:
            return None
        if not full and index.get(DATASET) == digest:
            return 0
        with ExitStack() as stack:
            years = _transpose(groups, folder, stack)
        index["files"] = [e for e in index["files"] if e["dataset"] != DATASET]
        written = 0
        for year in years:
            part = f"year={year}"
            rows = np.fromfile(folder / f"{year}.bin", dtype=ROW)
            fingerprint = hashlib.sha256(f"{VERSION}:".encode())
            fingerprint.update(rows)
            fp = fingerprint.hexdigest()
            prior = old.pop(part, None)
            if not full and prior and prior["inputs_sha256"] == fp:
                index["files"].append(prior)
                continue
            key = f"{root}/{DATASET}/{part}/part.parquet"
            data = _parquet(rows)
            sha = storage.put(key, data)
            index["files"].append({
                "dataset": DATASET, "partition": part, "key": key, "rows": len(rows),
                "date_min": str(rows["date"].min()), "date_max": str(rows["date"].max()),
                "source": "eodhd", "inputs_sha256": fp, "bytes": len(data), "sha256": sha,
            })
            written += 1
        for stale in old.values():
            storage.delete(stale["key"])
        if groups.get("eod"):
            index[DATASET] = digest
        else:
            index.pop(DATASET, None)
        return written
