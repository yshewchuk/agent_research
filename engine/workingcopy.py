"""Working copies: what a run needs, pulled from the curated zone with the date cap applied."""
from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Iterator

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .cache import Cache
from .config import Instance
from .curated import load_index_document, read_entry, schema_for
from .storage import BeingRebuilt, Storage

DEFAULT_DATASETS = ("bars_daily", "splits", "dividends")
SERIES_DATASET = "series_daily"         # the series that are read and never held (engine/series.py)
STORE_ROOTS = {"curated": "curated", "disguised": "disguised/curated", "noise": "noise/curated"}


def parse_cap(value: str | int | date) -> date | int:
    """A calendar date (YYYY-MM-DD), or a day number for disguised stores."""
    if isinstance(value, (date, int)):
        return value
    v = str(value).strip()
    return int(v) if v.lstrip("-").isdigit() else date.fromisoformat(v)


@dataclass
class WorkingCopy:
    path: Path
    cap: date | int
    store: str
    files: dict[str, list[Path]] = field(default_factory=dict)
    rows: dict[str, int] = field(default_factory=dict)
    index_sha256: str | None = None        # of the store's index document this copy was built from

    def table(self, dataset: str) -> pd.DataFrame:
        files = self.files.get(dataset, [])
        if not files:
            return schema_for(dataset, isinstance(self.cap, int)).empty_table().to_pandas()
        return pd.concat([pq.read_table(f).to_pandas() for f in files], ignore_index=True)


def _cap_scalar(cap: date | int, col_type: pa.DataType) -> pa.Scalar:
    if isinstance(cap, int) != pa.types.is_integer(col_type):
        raise ValueError("cap type does not match the store: use YYYY-MM-DD for real dates and a number "
                         "for a disguised store's day numbers")
    return pa.scalar(cap, type=col_type)


def _starts_after(date_min, cap) -> bool:
    if isinstance(cap, date):
        if not isinstance(date_min, str):
            raise ValueError("cap is a calendar date but this store uses day numbers")
        return date_min > cap.isoformat()
    if isinstance(date_min, str):
        raise ValueError("cap is a day number but this store uses calendar dates")
    return date_min > cap


def build_working_copy(
    storage: Storage,
    cache: Cache,
    cap: date | int,
    store: str = "curated",
    datasets: tuple[str, ...] = DEFAULT_DATASETS,
    tickers: list[str] | None = None,
    start: date | None = None,
    series: list[str] | None = None,
) -> WorkingCopy:
    """`start`, if given, also leaves out bars (rows of a dataset with a `date` column) of trade
    dates before it: the five-minute track's discovery block begins there. Splits and dividends
    are kept from the beginning; an event before a fund's first bar moves nothing.

    `series`: the names kept in `series_daily` (None: all of them). `tickers` is for the funds'
    datasets. A series is cut at the cap like everything else, on its known date. `start` leaves
    out none of its rows: the last value from before the first bar is what that bar reads.

    Every file is the one that the index names. Where a build replaces one meanwhile, the copy is begun again from a fresh
    index, once; then BeingRebuilt."""
    given = storage, cache, cap, store, datasets, tickers, start, series
    try:
        return _built(*given)
    except BeingRebuilt:
        return _built(*given)


def _built(storage, cache, cap, store, datasets, tickers, start, series) -> WorkingCopy:
    root = STORE_ROOTS[store]
    index, index_sha256 = load_index_document(storage, root)
    cache.check()
    path = cache.new_workdir()
    wc = WorkingCopy(path=path, cap=cap, store=store, index_sha256=index_sha256)
    try:
        for ds in datasets:
            wc.files[ds], wc.rows[ds] = [], 0
            (path / ds).mkdir()
            for e in sorted((e for e in index["files"] if e["dataset"] == ds), key=lambda e: e["partition"]):
                if _starts_after(e["date_min"], cap):
                    continue
                if start is not None and ds.startswith("bars") and isinstance(e.get("date_max"), str) \
                        and e["date_max"] < start.isoformat():
                    continue
                cache.check(int(e["bytes"]) * 4)
                table = pq.read_table(pa.BufferReader(read_entry(storage, e)))
                mask = pc.less_equal(table["known_date"], _cap_scalar(cap, table.schema.field("known_date").type))
                table = table.filter(mask)
                if start is not None and ds != SERIES_DATASET and "date" in table.column_names:
                    first = pa.scalar(start, type=table.schema.field("date").type)
                    table = table.filter(pc.greater_equal(table["date"], first))
                names = series if ds == SERIES_DATASET else tickers
                if names is not None:
                    table = table.filter(pc.is_in(table["ticker"], pa.array(names, pa.string())))
                if table.num_rows == 0:
                    continue
                out = path / ds / f"{e['partition'].replace('=', '-')}.parquet"
                pq.write_table(table, out, compression="zstd")
                wc.files[ds].append(out)
                wc.rows[ds] += table.num_rows
                cache.check()
        (path / "_workingcopy.json").write_text(json.dumps(
            {"cap": cap.isoformat() if isinstance(cap, date) else cap, "store": store, "rows": wc.rows,
             **({"start": start.isoformat()} if start is not None else {})}))
    except BaseException:
        Cache.remove(path)
        raise
    return wc


@contextlib.contextmanager
def working_copy(
    inst: Instance,
    storage: Storage,
    cap: date | int | str,
    store: str = "curated",
    datasets: tuple[str, ...] = DEFAULT_DATASETS,
    tickers: list[str] | None = None,
    keep: bool = False,
    start: date | None = None,
    series: list[str] | None = None,
) -> Iterator[WorkingCopy]:
    """Context manager: the folder under cache/ exists inside the block and is deleted after,
    even on error (unless keep=True, for inspection)."""
    wc = build_working_copy(storage, Cache(inst), parse_cap(cap), store, datasets, tickers, start=start, series=series)
    try:
        yield wc
    finally:
        if not keep:
            Cache.remove(wc.path)
