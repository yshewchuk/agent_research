"""Read EODHD stock histories without exposing provider formats to the table builder."""
from __future__ import annotations

import csv
import gzip
import io
import json
import math
import re
import tempfile
from collections import defaultdict
from collections.abc import Iterator
from datetime import date

import numpy as np
import pyarrow as pa
import pyarrow.csv as arrow_csv

from ..stock_table import Split, Stock
from ..storage import Storage
from ..util import sha256_hex
from .eodhd_volume import SWITCH_CALM, adjust_volume, price_switches

SOURCE = "eodhd"
PREFIX = f"raw/{SOURCE}"
MANIFEST = f"{PREFIX}/manifest.json"
FIELDS = ["Date", "Open", "High", "Low", "Close", "Adjusted_close", "Volume"]
TYPES = {field: pa.date32() if field == "Date" else pa.float64() for field in FIELDS}


def stock_id(code: str) -> int:
    """Keep the whole provider code, including an earlier company's _old suffix, in the hash."""
    return int(sha256_hex(code.encode())[:16], 16)


def _members(files) -> dict:
    """The latest sample file for each year wins, so re-choosing a year updates membership."""
    by_year = {}
    for _, batch in files:
        for year, groups in batch.items():
            by_year[year] = groups
    by_code = defaultdict(dict)
    for year, groups in by_year.items():
        for label in ("most_traded", "smaller"):
            for code in groups[label]:
                if int(year) in by_code[code]:
                    raise ValueError(f"duplicate EODHD member in {year}")
                by_code[code][int(year)] = label
    return by_code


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


def _changes(snapshots):
    """Emit a revision only on its first observation, including retractions."""
    previous = {}
    for i, stamp in enumerate(sorted(snapshots)):
        current = snapshots[stamp]
        for day in sorted(previous.keys() | current.keys()):
            ratio = current.get(day, 1.0)
            if previous.get(day, 1.0) != ratio:
                yield Split(day, ratio, stamp if stamp != date.min else day, backfill=i == 0)
        previous = current


def _basis(bars, factors, fetched):
    """Recover as-traded share volume using the shared split-basis rule (eodhd_volume.py). Mark the
    rows whose traded_value is not known, and by how much the prices change basis on each."""
    active = [(day, factor) for day, factor in factors.items() if fetched == date.min or day <= fetched]
    volume, uncertain = adjust_volume(bars["Date"], bars["Close"], bars["Volume"], active)
    change, unknown = price_switches(bars["Date"], bars["Open"], bars["Close"], bars["Volume"], active)
    return volume, uncertain | unknown & (volume != 0), change


def _switched(days, bars, files):
    """The rows on another price basis than the row before them in the merged history.

    Where the two come from different files, the later file has a price of its own for both days as a
    rule. How far the kept ones are from these belongs to the change, or cancels one within that file.
    """
    change = bars["change"].copy()
    for i in np.flatnonzero(np.diff(bars["price_file"])) + 1:
        k = max(bars["price_file"][i - 1:i + 1])
        now, then = (np.flatnonzero(files["Date"][k] == day) for day in days[[i, i - 1]])
        if len(now) and len(then):
            own = files["Close"][k][[now[0], then[0]]]
            with np.errstate(divide="ignore", invalid="ignore"):
                apart = np.diff(np.log(own / bars["Close"][[i, i - 1]]))[0]
            if np.isfinite(apart):
                change[i] = files["change"][k][now[0]] + apart
    return np.abs(change) > math.log(SWITCH_CALM)


def _check(bars):
    """Only adjacent changes in adjusted/raw scale within one price file are comparable."""
    check = np.full(len(bars["Date"]), np.nan)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        scale = bars["Adjusted_close"] / bars["Close"]
        ratio = scale[1:] / scale[:-1]
    same = bars["price_file"][1:] == bars["price_file"][:-1]
    check[1:] = np.where(same & np.isfinite(ratio) & (ratio > 0), ratio, np.nan)
    return check


def _prices(data: bytes):
    table = arrow_csv.read_csv(pa.BufferReader(data), read_options=arrow_csv.ReadOptions(use_threads=False),
                               convert_options=arrow_csv.ConvertOptions(column_types=TYPES, include_columns=FIELDS))
    if table["Date"].null_count:
        raise ValueError("EODHD bar without a date")
    bars = {k: table[k].to_numpy() for k in FIELDS}
    # This sentinel occurs even on rows with reported volume. Keep the date
    # and shares but do not use any of the bar's prices or adjustment scale.
    placeholder = bars["Close"] == 999999.9999
    if placeholder.any():
        for field in ("Open", "High", "Low", "Close", "Adjusted_close"):
            bars[field] = np.where(placeholder, np.nan, bars[field])
    return bars


def _history(code, files, snapshots, membership, spool) -> Stock | None:
    """Combine batches by date, keeping the earliest observation of an overlapping bar."""
    columns = defaultdict(list)
    # If we had a dated price file before the first split list, a subsequently
    # reported event isn't part of the initial backfill for this stock.
    first = files[0][0]
    if first != date.min and snapshots and first < min(snapshots):
        snapshots = {first: {}, **snapshots}
    for stamp, offset, size in files:
        spool.seek(offset)
        bars = _prices(spool.read(size))
        days = bars["Date"]
        if not len(days):
            continue
        for name, values in bars.items():
            columns[name].append(values)
        for name, values in zip(("as_traded", "uncertain", "change"), _basis(bars, snapshots.get(stamp, {}), stamp)):
            columns[name].append(values)
        columns["price_file"].append(np.full(len(days), len(columns["price_file"]), dtype=np.int32))
    if not columns:
        return None
    # _basis applies to the source's own ordering. Sort and deduplicate the dates here.
    days, first = np.unique(np.concatenate(columns["Date"]), return_index=True)
    bars = {k: np.concatenate(chunks)[first] for k, chunks in columns.items()}
    uncertain = bars["uncertain"] if bars["uncertain"].any() else None
    return Stock(stock_id(code), days, bars["Open"], bars["High"], bars["Low"], bars["Close"],
                 bars["as_traded"], splits=tuple(_changes(snapshots)), split_check=_check(bars),
                 membership=membership, uncertain_volume=uncertain, switched=_switched(days, bars, columns))


def inputs(storage: Storage) -> dict[str, str]:
    """Use the downloader's hashes when present. A standalone raw sample also works."""
    if storage.exists(MANIFEST):
        files = json.loads(storage.get(MANIFEST))["files"]
    else:
        files = dict.fromkeys(storage.list(PREFIX))
    prefixes = (f"{PREFIX}/sample/members-", f"{PREFIX}/eod/", f"{PREFIX}/splits/")
    keys = [key for key in files if key.startswith(prefixes) and key.endswith(".json.gz")]
    if not any(k.startswith(f"{PREFIX}/eod/") for k in keys):
        return {}
    return {k: files[k]["sha256"] if files[k] else sha256_hex(storage.get(k)) for k in keys}


def _batch_order(key):
    dates = re.findall(r"\d{4}-\d{2}-\d{2}", key)
    stamp = date.fromisoformat(dates[-1]) if dates else date.min
    number = re.search(r"_(\d+)\.json\.gz$", key)
    return stamp, int(number[1]) if number else 1, key


def _batches(storage, inputs, kind):
    keys = [key for key in inputs if key.startswith(f"{PREFIX}/{kind}/")]
    for stamp, _, key in sorted(map(_batch_order, keys)):
        data = storage.get(key)
        if sha256_hex(data) != inputs[key]:
            raise ValueError(f"EODHD checksum mismatch for {key}")
        yield stamp, json.loads(gzip.decompress(data))


def read(storage: Storage, inputs: dict[str, str]) -> Iterator[Stock]:
    """Index CSV payloads on disk so a code in several batches forms one history."""
    members = _members(_batches(storage, inputs, "sample"))
    splits = defaultdict(dict)
    for stamp, batch in _batches(storage, inputs, "splits"):
        for code, text in batch.items():
            # An explicit null is evidence that this snapshot had no known splits.
            splits[code][stamp] = _splits(text) if text else {}
    with tempfile.TemporaryFile() as spool:
        files = defaultdict(list)
        for stamp, batch in _batches(storage, inputs, "eod"):
            for code, text in batch.items():
                # Older downloads stored the provider's header-only no-history reply.
                if text and text != "Value\n" and text.strip() not in ("", "[]"):
                    # Numbered files on one UTC day are a single snapshot. The
                    # later complete history for the same code supersedes the first.
                    if stamp != date.min and files[code] and files[code][-1][0] == stamp:
                        files[code].pop()
                    offset = spool.tell()
                    files[code].append((stamp, offset, spool.write(text.encode())))
        for code in sorted(files):
            stock = _history(code, files[code], splits[code], members[code], spool)
            if stock is not None:
                yield stock
