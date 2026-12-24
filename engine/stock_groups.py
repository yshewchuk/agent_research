"""From stocks_daily to a daily reference. Only this reader sees stock IDs.

Read one year at a time, projecting the fields the two expressions name. Line up any
warm-up by ID before shuffling, then discard the IDs. Neither the run's working copy
nor a signal job ever holds the stock rows.
"""
from __future__ import annotations

import secrets
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .curated import load_index_document
from .lookahead import DEFAULT_BANDS, choose_cutoffs, test_bands
from .runner import JobData
from .sandbox.stock_groups import Program
from .stock_table import DATASET
from .storage import Storage
from .util import canonical_json, sha256_hex


def name_of(definition: dict) -> str:
    """Identify the code, combination and floor together, across runs."""
    return "SG." + sha256_hex(canonical_json(definition))[:20].upper()


def available(index: dict, cap: str) -> bool:
    return any(e["dataset"] == DATASET and e["date_min"] <= cap and e["rows"] for e in index["files"])


def _read(storage, entry, fields, keys):
    raw = storage.get(entry["key"])
    if sha256_hex(raw) != entry["sha256"]:
        raise ValueError("the stock table changed")
    table = pq.ParquetFile(pa.BufferReader(raw)).read(columns=sorted(fields), use_threads=False)
    # A row published late cannot be used on its trade date. The table normally has equality.
    keep = pc.and_(table["is_member"], pc.less_equal(table["known_date"], table["date"]))
    keep = pc.and_(keep, pc.is_in(table["date"], pa.array(keys.astype("datetime64[D]"))))
    return table.filter(keep).combine_chunks()


def _panel(table, keys, fields, rng):
    """Days by stocks. A missing observation stays absent even if the expressions
    would manufacture a finite value there."""
    ids, column = np.unique(table["stock_id"].to_numpy(), return_inverse=True)
    column = rng.permutation(len(ids))[column]
    day = np.searchsorted(keys, table["date"].to_numpy().astype(np.int64))
    shape = (len(keys), len(ids))
    present = np.zeros(shape, dtype=bool)
    present[day, column] = True
    if present.sum() != len(day):
        raise ValueError("duplicate stock observation")
    panel = {"is_member": present}
    flagged = table["return_flagged"].to_numpy()
    for field in fields - {"is_member"}:
        if field in ("flag_reason", "sample_part"):
            a = np.full(shape, b"", dtype="S24")
            a[day, column] = pc.fill_null(table[field], "").to_numpy()
        elif field == "return_flagged":
            a = np.zeros(shape, dtype=bool)
            a[day, column] = flagged
        else:
            a = np.full(shape, np.nan)
            a[day, column] = table[field].to_numpy().astype(np.float64)
            if field.endswith("_return"):
                a[day[flagged], column[flagged]] = np.nan
        panel[field] = a
    return panel


@dataclass
class Panels:
    storage: Storage
    index: dict
    keys: np.ndarray
    program: Program
    flagged: int = 0
    last: int | None = None

    def __iter__(self):
        fields = self.program.fields | {"stock_id", "date", "known_date", "is_member", "return_flagged"}
        rng = np.random.default_rng()
        years = self.keys.astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
        entries = {e["partition"]: e for e in self.index["files"] if e["dataset"] == DATASET}
        previous = None
        for year in np.unique(years):
            start, end = map(int, np.searchsorted(years, [year, year + 1]))
            entry = entries.get(f"year={year}")
            if entry is None:
                previous = None
                continue
            rows = _read(self.storage, entry, fields, self.keys[start:end])
            if not len(rows):
                previous = None
                continue
            self.flagged += int(rows["return_flagged"].to_numpy().sum())
            self.last = int(rows["date"].to_numpy().max().astype(int))
            warm = min(start, self.program.history)
            if warm and previous is not None:
                first = pa.scalar(int(self.keys[start - warm]), type=pa.date32())
                earlier = previous.filter(pc.greater_equal(previous["date"], first))
                rows = pa.concat_tables([earlier, rows])
            if self.program.history:
                previous = rows
            panel = _panel(rows, self.keys[start - warm:end], self.program.fields, rng)
            yield start, warm, panel


class GroupError(ValueError):
    """The only error shared with a caller. Never quote a row or a child's message."""

    def __init__(self):
        super().__init__("Could not compute the daily series. Check the array types and operations.")


def compute(storage, index_sha256, runner, tag, keys, definition, bands):
    """Return the daily array, masked row count, last observation and private screen record."""
    try:
        index, digest = load_index_document(storage)
        if digest != index_sha256:
            raise GroupError()
        if definition["minimum"] < 2:
            raise GroupError()
        program = Program(definition["code"], definition["combine"])
        panels = Panels(storage, index, keys, program)
        seed = secrets.randbits(63)
        cuts = choose_cutoffs(len(keys), seed, test_bands(bands)) if len(keys) >= 2 else []
        result = runner.stock_group(definition["code"], program.combine, definition["minimum"],
                                    panels, len(keys), cuts, tag)
        if not result.ok or panels.last is None:
            raise GroupError()
        return result.arrays["daily"], panels.flagged, panels.last, {"seed": seed, "cutoffs": cuts}
    except Exception:
        raise GroupError() from None


def with_groups(data, definitions, storage, index_sha256, runner, tag, bands=DEFAULT_BANDS):
    """Add only daily numbers, stamped for that close. The usual series cut then applies
    to every shortened signal job. Also return the last session with stock observations."""
    if not definitions:
        return data, None
    if data.clock is not None or not data.calendar:
        raise GroupError()
    keys = data.market().keys
    names, rows, last = list(data.series_names), [data.series], None
    for name, definition in definitions.items():
        if name != name_of(definition) or name in names:
            raise GroupError()
        daily, _, last, _ = compute(storage, index_sha256, runner, tag, keys, definition, bands)
        keep = np.isfinite(daily)
        rows.append({"name": np.full(keep.sum(), len(names), np.int32), "date": keys[keep],
                     "known_date": keys[keep], "value": daily[keep]})
        names.append(name)
    series = {field: np.concatenate([r[field] for r in rows]) for field in data.series}
    return JobData(data.symbols, data.calendar, data.store_kind, data.bars, data.splits, data.dividends,
                   data.signals, series=series, series_names=names), last
