"""Curated zone: Parquet partitioned by date, plus an index of every file.

Layout (relative to the lake folder):
    curated/<dataset>/<partition>/part.parquet
    curated/index.json

Partition grain: bars_daily, splits, dividends, stocks_daily and series_daily by year; market_daily and bars_5m
by month. Builds are deterministic: no timestamps, fixed row order, fixed Parquet settings.

`series_daily` holds the series that are read and never held (engine/series.py): one row per
series and day, with the day the value became known. The index document carries their catalogue
under `series`.
"""
from __future__ import annotations

import gzip
import io
import json
from datetime import date, timedelta
from importlib.metadata import version
from typing import Callable

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import stock_table
from .ingest import eodhd_stocks, yahoo
from .ingest.funds import MANIFEST_KEY as FUNDS_MANIFEST
from .ingest.intraday import MANIFEST_KEY as INTRADAY_MANIFEST, revision_order as intraday_revision_order
from .ingest.market_days import MANIFEST_KEY as MARKET_MANIFEST
from .sessions import BAR, EXCHANGE_TZ, regular_mask, trade_dates
from .storage import BeingRebuilt, Storage
from .util import pretty_json, sha256_hex

CURATED_ROOT = "curated"
BUILD_VERSION = "1"
SOURCE = "massive"
FUNDS_SOURCES = ("massive", "yahoo")

BAR_FIELDS = [("open", "o"), ("high", "h"), ("low", "l"), ("close", "c"), ("volume", "v"), ("vwap", "vw"), ("trades", "n")]


def schema_for(dataset: str, day_numbers: bool = False) -> pa.Schema:
    if dataset == stock_table.DATASET:
        return stock_table.SCHEMA
    d = pa.int64() if day_numbers else pa.date32()
    bars = [("date", d), ("known_date", d), ("open", pa.float64()), ("high", pa.float64()), ("low", pa.float64()),
            ("close", pa.float64()), ("volume", pa.float64()), ("vwap", pa.float64()), ("trades", pa.int64())]
    if dataset in ("bars_daily", "market_daily"):
        return pa.schema([("ticker", pa.string())] + bars)
    if dataset == "bars_5m":
        instant = pa.timestamp("ms", tz=EXCHANGE_TZ)
        return pa.schema([("ticker", pa.string()), *bars[:2], ("bar_start", instant), ("bar_end", instant),
                          ("regular_session", pa.bool_()), *bars[2:]])
    if dataset == "splits":
        return pa.schema([("ticker", pa.string()), ("known_date", d), ("split_from", pa.float64()),
                          ("split_to", pa.float64())])
    if dataset == "dividends":
        return pa.schema([("ticker", pa.string()), ("known_date", d), ("cash_amount", pa.float64()),
                          ("currency", pa.string()), ("dividend_type", pa.string()), ("frequency", pa.int64())])
    if dataset == "series_daily":
        return pa.schema([("ticker", pa.string()), ("date", d), ("known_date", d), ("value", pa.float64())])
    raise KeyError(dataset)


SORT_KEYS = {
    stock_table.DATASET: ["date", "stock_id"],
    "bars_daily": ["ticker", "date"],
    "bars_5m": ["ticker", "date", "bar_start"],
    "market_daily": ["ticker", "date"],
    "splits": ["ticker", "known_date", "split_from", "split_to"],
    "dividends": ["ticker", "known_date", "cash_amount"],
    "series_daily": ["ticker", "date"],
}
DATASETS = tuple(SORT_KEYS)


def to_parquet_bytes(df: pd.DataFrame, schema: pa.Schema) -> bytes:
    df = df.reindex(columns=schema.names)
    table = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
    table = table.replace_schema_metadata(None)
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="zstd", compression_level=3, use_dictionary=True,
                   write_statistics=True, data_page_version="2.0")
    return buf.getvalue()


def read_parquet_bytes(data: bytes) -> pd.DataFrame:
    return pq.read_table(io.BytesIO(data)).to_pandas()


def empty_frame(dataset: str, day_numbers: bool = False) -> pd.DataFrame:
    return schema_for(dataset, day_numbers).empty_table().to_pandas()


# ---------- index ----------

def index_key(root: str = CURATED_ROOT) -> str:
    return f"{root}/index.json"


def load_index_document(storage: Storage, root: str = CURATED_ROOT) -> tuple[dict, str | None]:
    """The index, and the SHA-256 of the document it was read from (None when the store has no
    index yet). The hash says which state of the store something was built from."""
    k = index_key(root)
    if storage.exists(k):
        raw = storage.get(k)
        return json.loads(raw), sha256_hex(raw)
    return {"build_version": BUILD_VERSION, "files": []}, None


def load_index(storage: Storage, root: str = CURATED_ROOT) -> dict:
    return load_index_document(storage, root)[0]


def save_index(storage: Storage, index: dict, root: str = CURATED_ROOT) -> None:
    index["files"].sort(key=lambda e: (e["dataset"], e["partition"]))
    storage.put(index_key(root), pretty_json(index))


def _bound(v):
    return v.isoformat() if isinstance(v, date) else int(v)


def write_dataset(
    storage: Storage,
    index: dict,
    root: str,
    dataset: str,
    df: pd.DataFrame,
    partition_of: Callable[[pd.DataFrame], pd.Series],
    inputs_sha256: str,
    day_numbers: bool = False,
    source: str = SOURCE,
    key_tag: str = "",
) -> int:
    """Replace every partition of a dataset. Returns the number of files written.

    A dataset with no rows has no files to carry its inputs' fingerprint, so the fingerprint is
    kept in the index under "empty", and the next build with the same inputs can leave it alone."""
    schema = schema_for(dataset, day_numbers)
    df = df.sort_values(SORT_KEYS[dataset], kind="mergesort").reset_index(drop=True)
    # drop the dataset's old entries and files
    old = [e for e in index["files"] if e["dataset"] == dataset]
    index["files"] = [e for e in index["files"] if e["dataset"] != dataset]
    written = set()
    if len(df):
        parts = partition_of(df)
        for part, sub in df.groupby(parts, sort=True):
            key = f"{root}/{dataset}/{part}/part{'-' + key_tag if key_tag else ''}.parquet"
            data = to_parquet_bytes(sub, schema)
            sha = storage.put(key, data)
            kd = sub["known_date"]
            index["files"].append({
                "dataset": dataset, "partition": part, "key": key, "rows": int(len(sub)),
                "date_min": _bound(kd.min()), "date_max": _bound(kd.max()),
                "source": source, "inputs_sha256": inputs_sha256, "bytes": len(data), "sha256": sha,
            })
            written.add(key)
    for e in old:
        if e["key"] not in written and storage.exists(e["key"]):
            storage.delete(e["key"])
    empty = index.pop("empty", {})
    empty.pop(dataset, None)
    if not written:
        empty[dataset] = inputs_sha256
    if empty:
        index["empty"] = dict(sorted(empty.items()))
    return len(written)


def year_partition(df: pd.DataFrame) -> pd.Series:
    return "year=" + pd.Series([d.year for d in df["known_date"]], index=df.index).astype(str)


def month_partition(df: pd.DataFrame) -> pd.Series:
    return "month=" + pd.Series([f"{d.year:04d}-{d.month:02d}" for d in df["known_date"]], index=df.index)


# ---------- reading ----------

def read_entry(storage: Storage, entry: dict) -> bytes:
    """The file of this entry of a store's index. BeingRebuilt where the store has another one by now, or none: files that
    one index does not name are never read together."""
    try:
        raw = storage.get(entry["key"], entry.get("sha256"))
    except FileNotFoundError as e:                       # a build removes the files that it replaces under another name
        raise BeingRebuilt from e
    if "sha256" in entry and sha256_hex(raw) != entry["sha256"]:
        raise BeingRebuilt
    return raw


def read_dataset(storage: Storage, dataset: str, root: str = CURATED_ROOT, index: dict | None = None,
                 day_numbers: bool = False) -> pd.DataFrame:
    index = index or load_index(storage, root)
    frames = [read_parquet_bytes(read_entry(storage, e))
              for e in sorted(index["files"], key=lambda e: e["partition"]) if e["dataset"] == dataset]
    if not frames:
        return empty_frame(dataset, day_numbers)
    return pd.concat(frames, ignore_index=True)


# ---------- raw parsing ----------

def _load_raw(storage: Storage, file: dict) -> dict:
    """The raw file of this entry of a manifest."""
    return json.loads(gzip.decompress(storage.get(file["key"], file["sha256"])))


def _ms_to_date(series: pd.Series) -> list[date]:
    return [d.date() for d in pd.to_datetime(series, unit="ms", utc=True)]


def bars_frame(rows: list[dict], ticker_field: str | None, ticker: str | None = None,
               fixed_date: date | None = None, *, intraday: bool = False) -> pd.DataFrame:
    if not rows:
        return empty_frame("bars_5m" if intraday else "bars_daily")
    raw = pd.DataFrame(rows)
    out = pd.DataFrame(index=raw.index)
    out["ticker"] = raw[ticker_field] if ticker_field else ticker
    if intraday:
        starts = pd.to_datetime(raw["t"], unit="ms", utc=True).dt.tz_convert(EXCHANGE_TZ)
        out["date"] = trade_dates(starts)
        out["bar_start"] = starts
        out["bar_end"] = starts + BAR
        out["regular_session"] = regular_mask(starts)
    else:
        out["date"] = [fixed_date] * len(raw) if fixed_date else _ms_to_date(raw["t"])
    out["known_date"] = out["date"]
    for name, src in BAR_FIELDS:
        col = raw[src] if src in raw else pd.Series([None] * len(raw))
        out[name] = pd.to_numeric(col, errors="coerce")
    out["trades"] = out["trades"].astype("Int64")
    return out


def _concat(frames: list[pd.DataFrame], dataset: str) -> pd.DataFrame:
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else empty_frame(dataset)


def _fingerprint(parts: list[str]) -> str:
    return sha256_hex("\n".join(sorted(parts)).encode())


def _merge_date_ranges(ranges: list[list[str]]) -> list[list[str]]:
    if not ranges:
        return []
    pairs = sorted((date.fromisoformat(a), date.fromisoformat(b)) for a, b in ranges)
    merged = [pairs[0]]
    for a, b in pairs[1:]:
        pa, pb = merged[-1]
        if a <= pb + timedelta(days=1):
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return [[a.isoformat(), b.isoformat()] for a, b in merged]


def _intraday_month(storage: Storage, month: str, items, extended_hours: bool) -> tuple[pd.DataFrame, dict]:
    frames = []
    coverage: dict[str, list[list[str]]] = {}
    for ticker, entry in sorted(items, key=lambda x: (x[0], intraday_revision_order(x[1]))):
        if entry["from"][:7] == month:
            coverage.setdefault(ticker, []).append([entry["from"], entry["to"]])
        rows = [dict(row, T=ticker) for page in _load_raw(storage, entry)["pages"]
                for row in (page.get("results") or [])]
        if not rows:
            continue
        part_df = bars_frame(rows, "T", intraday=True)
        part_df = part_df[month_partition(part_df) == f"month={month}"].drop_duplicates()
        if part_df.duplicated(SORT_KEYS["bars_5m"]).any():
            raise ValueError("conflicting five-minute bars for the same ticker and start")
        if len(part_df):
            frames.append(part_df)
    df = _concat(frames, "bars_5m")
    if len(df):
        # Overlapping retries keep the later file's bar so bars are never counted twice.
        df = df.drop_duplicates(subset=SORT_KEYS["bars_5m"], keep="last").reset_index(drop=True)
    # Keep the requested dates even for a completely empty month. A missing
    # session and one nobody requested are different in the quality report.
    info = {"coverage": {t: _merge_date_ranges(r) for t, r in sorted(coverage.items())}, "excluded": {}}
    if not extended_hours:
        outside = df[~df["regular_session"]]
        for ticker, group in outside.groupby("ticker"):
            info["excluded"][ticker] = {"count": len(group), "first": group["bar_start"].min().isoformat()}
        df = df[df["regular_session"]]
    return df, info


def _build_intraday(storage: Storage, index: dict, root: str, full: bool, extended_hours: bool) -> int:
    by_month = {}
    if storage.exists(INTRADAY_MANIFEST):
        slots = json.loads(storage.get(INTRADAY_MANIFEST))["bars_5m"]
        for ticker, slot in sorted(slots.items()):
            for entry in slot["files"]:
                for month in entry.get("months", [entry["from"][:7]]):
                    by_month.setdefault(month, []).append((ticker, entry))

    old = index.pop("intraday", {})
    have = {e["partition"]: e for e in index["files"] if e["dataset"] == "bars_5m"}
    index["files"] = [e for e in index["files"] if e["dataset"] != "bars_5m"]
    built = 0
    for month, items in sorted(by_month.items()):
        part = f"month={month}"
        inputs = [f"{f['key']}:{f['sha256']}" for _, f in items]
        inputs.extend([f"extended_hours={extended_hours}", f"XNYS={version('exchange-calendars')}"])
        fp = _fingerprint(inputs)
        previous = have.pop(part, None)
        info = old.get(part, {})
        if full or info.get("inputs_sha256") != fp:
            df, info = _intraday_month(storage, month, items, extended_hours)
            info["inputs_sha256"] = fp
            sub_index = {"files": [previous] if previous else []}
            write_dataset(storage, sub_index, root, "bars_5m", df, month_partition, fp)
            index["files"].extend(sub_index["files"])
            built += 1
        elif previous:
            index["files"].append(previous)
        index.setdefault("intraday", {})[part] = info
    for stale in have.values():
        storage.delete(stale["key"])
    return built


def build_curated(storage: Storage, full: bool = False, root: str = CURATED_ROOT,
                  funds_source: str = "massive", *, extended_hours: bool = False, events: bool = False,
                  foreign_holidays: bool = False) -> dict:
    """Build every curated dataset from the raw zone. Datasets and months whose raw inputs
    are unchanged since the last build are left as they are, unless full=True.

    funds_source: where the fund datasets (bars_daily, splits, dividends) come from, "massive"
    or "yahoo" (`funds_source` in config/data.yaml). Whole-market days and five-minute bars always come from Massive.

    events, foreign_holidays: also build the calendar and scheduled-event series, and the holidays of foreign
    exchanges (the lines of those names under `series` in config/data.yaml). The downloaded series are built
    whenever the raw zone holds them."""
    index = load_index(storage, root)
    if index.get("build_version") != BUILD_VERSION and index["files"]:
        full = True  # the transformation changed since these files were written
    index["build_version"] = BUILD_VERSION
    report: dict[str, int] = {}

    def current(dataset: str) -> dict[str, str]:
        """The inputs' fingerprint by partition; for a dataset built empty, the one it was built from."""
        found = {e["partition"]: e["inputs_sha256"] for e in index["files"] if e["dataset"] == dataset}
        if not found and dataset in index.get("empty", {}):
            found = {"": index["empty"][dataset]}
        return found

    # --- fund datasets, from the chosen source ---
    if funds_source == "massive":
        _build_massive_funds(storage, index, root, full, current, report)
    elif funds_source == yahoo.SOURCE:
        _build_yahoo_funds(storage, index, root, full, current, report)
    else:
        raise ValueError(f"unknown funds source {funds_source!r}: use one of {', '.join(FUNDS_SOURCES)}")

    # --- whole-market days, month by month ---
    mmk = MARKET_MANIFEST
    days = json.loads(storage.get(mmk))["days"] if storage.exists(mmk) else {}
    by_month: dict[str, list[tuple[str, dict]]] = {}
    for ds, e in sorted(days.items()):
        if e["status"] == "ok":
            by_month.setdefault(ds[:7], []).append((ds, e))
    have = {e["partition"]: e for e in index["files"] if e["dataset"] == "market_daily"}
    built_months = 0
    kept = [e for e in index["files"] if e["dataset"] != "market_daily"]
    new_entries = []
    for month, items in sorted(by_month.items()):
        part = f"month={month}"
        fp = _fingerprint([f"{e['key']}:{e['sha256']}" for _, e in items])
        old = have.get(part)
        if old and old["inputs_sha256"] == fp and not full:
            new_entries.append(old)
            continue
        frames = [bars_frame(_load_raw(storage, e).get("results") or [], "T",
                             fixed_date=date.fromisoformat(ds)) for ds, e in items]
        df = _concat(frames, "market_daily")
        sub_index = {"files": []}
        write_dataset(storage, sub_index, root, "market_daily", df, month_partition, fp)
        new_entries.extend(sub_index["files"])
        built_months += 1
    # drop stale month files no longer backed by raw
    for part, e in have.items():
        if part not in {f"month={m}" for m in by_month} and storage.exists(e["key"]):
            storage.delete(e["key"])
    index["files"] = kept + new_entries
    report["market_daily"] = built_months

    built = _build_intraday(storage, index, root, full, extended_hours)
    if index.get("intraday"):
        report["bars_5m"] = built
    built = build_series(storage, index, root, full, events, current, foreign_holidays)
    if built is not None:
        report["series_daily"] = built
    inputs = eodhd_stocks.inputs(storage)
    built = stock_table.build(storage, index, root, full, source=eodhd_stocks.SOURCE,
                              inputs=inputs, stocks=eodhd_stocks.read(storage, inputs))
    if built is not None:
        report[stock_table.DATASET] = built
    save_index(storage, index, root)
    return report


def _bars_span(index: dict) -> tuple[date, date] | None:
    """The first and last day of the store's daily bars, from the index."""
    files = [e for e in index["files"] if e["dataset"] == "bars_daily" and isinstance(e.get("date_min"), str)]
    if not files:
        return None
    return (date.fromisoformat(min(e["date_min"] for e in files)), date.fromisoformat(max(e["date_max"] for e in files)))


PRICES = ("bars_daily", "splits", "dividends")


def adjusted_closes(storage: Storage, index: dict, root: str) -> pd.DataFrame | None:
    """The funds' closes with splits and dividends carried, a row per day and a column per fund,
    or None in a store without daily bars."""
    from .sandbox.market import build_market

    bars, splits, dividends = (read_dataset(storage, ds, root, index) for ds in PRICES)
    if not len(bars):
        return None
    market = build_market(bars, splits, dividends)
    return pd.DataFrame({s: market.column(s, "close") for s in market.symbols}, index=pd.to_datetime(market.days).date)


def build_series(storage: Storage, index: dict, root: str, full: bool, events: bool, current, holidays: bool = False) -> int | None:
    """Build `series_daily` and the catalogue from every source the raw zone holds, and the event
    series when `events` is on, and those of foreign holidays when `holidays` is (they span the store's
    daily bars). Returns the number of files written, or None when nothing changed. A store with no series has
    no such dataset at all."""
    from .ingest import auctions, cboe, events as event_series, foreign_holidays, orats, orats_check, prices, stress, treasury

    bars = _bars_span(index)
    computed = [m for m, on in ((event_series, events), (foreign_holidays, holidays)) if on and bars]
    inputs = [f"cboe:{x}" for x in cboe.inputs(storage)] + [f"orats:{x}" for x in orats.inputs(storage)]
    inputs += [f"{m.SOURCE}:{x}" for m in (treasury, prices, auctions, stress) for x in m.inputs(storage)]
    if orats.inputs(storage):                     # its readings are checked against the funds' prices
        funds = sorted({f"{e['dataset']}:{e['inputs_sha256']}" for e in index["files"] if e["dataset"] in PRICES})
        inputs.append(f"orats_check:{orats_check.VERSION}:{','.join(funds)}")
    inputs += [f"{m.SOURCE}:{bars[0]}:{bars[1]}:{m.fingerprint()}" for m in computed]
    had = any(e["dataset"] == "series_daily" for e in index["files"]) or "series" in index
    if not inputs:
        if had:                                   # the sources are gone: so are their series
            write_dataset(storage, index, root, "series_daily", empty_frame("series_daily"), year_partition, "")
            index.get("empty", {}).pop("series_daily", None)
            if not index.get("empty"):
                index.pop("empty", None)
            index.pop("series", None)
            return 0
        return None
    fp = _fingerprint(inputs)
    if not full and set(current("series_daily").values()) == {fp} and "series" in index:
        return None
    frames, catalogue = [], {}
    for frame, entries, _ in (cboe.curated(storage), orats.curated(storage, adjusted_closes(storage, index, root)),
                              *(m.curated(storage) for m in (treasury, prices, auctions, stress)),
                              *((*m.build(*bars), None) for m in computed)):
        if frame is not None and len(frame):
            frames.append(frame)
        catalogue.update(entries)
    df = _concat(frames, "series_daily")
    if df.duplicated(SORT_KEYS["series_daily"]).any():
        raise ValueError("two sources give a series of the same name a value for the same day")
    written = write_dataset(storage, index, root, "series_daily", df, year_partition, fp, source="series")
    index["series"] = dict(sorted(catalogue.items()))
    return written


def _build_massive_funds(storage: Storage, index: dict, root: str, full: bool, current, report: dict) -> None:
    fmk = FUNDS_MANIFEST
    funds = json.loads(storage.get(fmk)) if storage.exists(fmk) else {"bars": {}, "splits": {}, "dividends": {}}

    bar_files = [(t, f) for t, v in sorted(funds["bars"].items()) for f in v["files"]]
    fp = _fingerprint([f"{f['key']}:{f['sha256']}" for _, f in bar_files])
    if full or set(current("bars_daily").values()) != {fp} or not bar_files:
        frames = []
        for t, f in bar_files:
            rows = [r for p in _load_raw(storage, f)["pages"] for r in (p.get("results") or [])]
            frames.append(bars_frame(rows, None, ticker=t))
        df = _concat(frames, "bars_daily")
        report["bars_daily"] = write_dataset(storage, index, root, "bars_daily", df, year_partition, fp)

    for kind in ("splits", "dividends"):
        latest = [(t, v["files"][-1]) for t, v in sorted(funds[kind].items()) if v["files"]]
        fp = _fingerprint([f"{f['key']}:{f['sha256']}" for _, f in latest])
        if not (full or set(current(kind).values()) != {fp} or not latest):
            continue
        rows = []
        for t, f in latest:
            for p in _load_raw(storage, f)["pages"]:
                rows.extend(p.get("results") or [])
        report[kind] = write_dataset(storage, index, root, kind, _reference_frame(kind, rows), year_partition, fp)


def _build_yahoo_funds(storage: Storage, index: dict, root: str, full: bool, current, report: dict) -> None:
    """Each fund's latest Yahoo download holds its whole history, splits and dividends: bars up
    to the file's `to` day, prices put back as traded (see engine.ingest.yahoo)."""
    mk = yahoo.MANIFEST_KEY
    manifest = json.loads(storage.get(mk)) if storage.exists(mk) else {"funds": {}}
    latest = yahoo.latest_files(manifest)
    fp = _fingerprint([f"{yahoo.SOURCE}:{f['key']}:{f['sha256']}:{f['to']}" for _, f in latest])
    stale = [ds for ds in ("bars_daily", "splits", "dividends") if set(current(ds).values()) != {fp}]
    if not (full or stale or not latest):
        return
    parts: dict[str, list[pd.DataFrame]] = {"bars_daily": [], "splits": [], "dividends": []}
    for t, f in latest:
        bars, splits, dividends = yahoo.chart_frames(yahoo.raw_document(storage, f["key"], f["sha256"]), t,
                                                     through=date.fromisoformat(f["to"]))
        parts["bars_daily"].append(bars)
        parts["splits"].append(splits)
        parts["dividends"].append(dividends)
    for ds, frames in parts.items():
        report[ds] = write_dataset(storage, index, root, ds, _concat(frames, ds), year_partition, fp,
                                   source=yahoo.SOURCE)


def _reference_frame(kind: str, rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return empty_frame(kind)
    raw = pd.DataFrame(rows)
    if kind == "splits":
        out = pd.DataFrame({
            "ticker": raw["ticker"],
            "known_date": [date.fromisoformat(x) for x in raw["execution_date"]],
            "split_from": pd.to_numeric(raw["split_from"]),
            "split_to": pd.to_numeric(raw["split_to"]),
        })
    else:
        out = pd.DataFrame({
            "ticker": raw["ticker"],
            "known_date": [date.fromisoformat(x) for x in raw["ex_dividend_date"]],
            "cash_amount": pd.to_numeric(raw["cash_amount"]),
            "currency": raw["currency"] if "currency" in raw else None,
            "dividend_type": raw["dividend_type"] if "dividend_type" in raw else None,
            "frequency": pd.to_numeric(raw["frequency"] if "frequency" in raw else pd.Series([None] * len(raw)),
                                       errors="coerce").astype("Int64"),
        })
    return out
