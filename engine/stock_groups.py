"""From stocks_daily to a daily reference. Only this reader sees stock IDs.

Read one year at a time, projecting the fields the two expressions name. Line up any
warm-up by ID before shuffling, then discard the IDs, except for the scores of single stocks
(engine/stock_ranking.py): their shuffle stays here, in the engine's memory, to undo it. Neither the
run's working copy nor a signal job ever holds the stock rows.
"""
from __future__ import annotations

import secrets
from dataclasses import dataclass, field

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .lookahead import DEFAULT_BANDS, choose_cutoffs, test_bands
from .runner import JobData
from .sandbox.stock_groups import SCORES, Program
from .stock_files import index_of, read_year
from .stock_table import DATASET
from .stops import is_limit, stopped
from .storage import Storage, Unreachable
from .util import canonical_json, sha256_hex


def name_of(definition: dict) -> str:
    """Identify the code, combination and floor together, across runs. A definition that names `stocks` is the daily return
    of the best ones by a score (engine/stock_ranking.py)."""
    if "stocks" in definition:
        return _of_a_score().series_name(definition)
    return "SG." + sha256_hex(canonical_json(definition))[:20].upper()


def _of_a_score():
    from . import stock_ranking              # here: it builds on this module

    return stock_ranking


def available(index: dict, cap: str) -> bool:
    return any(e["dataset"] == DATASET and e["date_min"] <= cap and e["rows"] for e in index["files"])


def _read(source, fields, keys, ids=None, members=False):
    """Current members, or earlier observations of those IDs regardless of membership; with `members`, and of
    that day's members.
    Filter in batches so a year of histories outside the sample stays off the panel."""
    dates = pa.array(keys.astype("datetime64[D]"))
    batches = []
    for batch in source.iter_batches(columns=sorted(fields), use_threads=False):
        keep = batch["is_member"] if ids is None else pc.is_in(batch["stock_id"], ids)
        if members:
            keep = pc.or_(keep, batch["is_member"])
        # A late observation cannot be used at its trade date's close.
        keep = pc.and_(keep, pc.less_equal(batch["known_date"], batch["date"]))
        keep = pc.and_(keep, pc.is_in(batch["date"], dates))
        if pc.any(keep).as_py():
            batches.append(batch.filter(keep))
    return pa.Table.from_batches(batches) if batches else None


def _with_members(ids, history, keys):
    """These IDs and those of the members on any of these earlier days. An earlier day's rank is among that day's members,
    so each of them needs its own history, whether or not it is seen again later."""
    there = [_read(past, {"stock_id", "date", "known_date", "is_member"}, keys) for _, past in history]
    return pc.unique(pa.concat_arrays([ids, *(pc.unique(t["stock_id"]) for t in there if t is not None)]))


def _panel(table, keys, fields, rng):
    """Days by stocks, and the ID of each column. A missing observation stays absent even if the
    expressions would manufacture a finite value there."""
    ids, column = np.unique(table["stock_id"].to_numpy(), return_inverse=True)
    place = rng.permutation(len(ids))
    column = place[column]
    day = np.searchsorted(keys, table["date"].to_numpy().astype(np.int64))
    shape = (len(keys), len(ids))
    present = np.zeros(shape, dtype=bool)
    present[day, column] = True
    if present.sum() != len(day):
        raise ValueError("duplicate stock observation")
    # History may include a nonmember. Keep the membership flag as of each observation.
    present[day, column] = table["is_member"].to_numpy()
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
    return panel, ids[np.argsort(place)]


@dataclass
class Panels:
    storage: Storage
    index: dict
    keys: np.ndarray
    program: Program
    flagged: int = 0
    last: int | None = None
    columns: list = field(default_factory=list)    # for SCORES alone: each block's (start, end, ID of every column)

    def __iter__(self):
        fields = self.program.fields | {"stock_id", "date", "known_date", "is_member", "return_flagged"}
        rng = np.random.default_rng()
        years = self.keys.astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
        entries = {e["partition"]: e for e in self.index["files"] if e["dataset"] == DATASET}

        # Keep compressed files only while a session in them is still in reach.
        # A year without members can still supply the following year's history.
        history = []
        for year in np.unique(years):
            start, end = map(int, np.searchsorted(years, [year, year + 1]))
            warm = min(start, self.program.history)
            history = [(stop, source) for stop, source in history if stop > start - warm]
            entry = entries.get(f"year={year}")
            if entry is None:
                continue
            current = pq.ParquetFile(pa.BufferReader(read_year(self.storage, entry)))
            history.append((end, current))
            rows = _read(current, fields, self.keys[start:end])
            if rows is None:
                continue
            self.flagged += int(rows["return_flagged"].to_numpy().sum())
            self.last = int(rows["date"].to_numpy().max().astype(int))
            if warm:
                ids = pc.unique(rows["stock_id"])
                if self.program.ranks_past:
                    ids = _with_members(ids, history[:-1], self.keys[start - warm:start])
                for _, past in history[:-1]:
                    earlier = _read(past, fields, self.keys[start - warm:start], ids, self.program.ranks_past)
                    if earlier is not None:
                        rows = pa.concat_tables([earlier, rows])
            panel, ids = _panel(rows, self.keys[start - warm:end], self.program.fields, rng)
            if self.program.combine == SCORES:
                self.columns.append((start, end, ids))
            yield start, warm, panel


TOO_LONG = ("The scores of the stocks take more room than one job may write. The formulas may be right: the history is too "
            "long for them.")


class GroupError(ValueError):
    """The only error shared with a caller. Never quote a row or a child's message."""

    def __init__(self, stopped: str | None = None, too_long: bool = False):
        super().__init__(TOO_LONG if too_long else "Could not compute the daily series. Check the array types and operations.")
        self.stopped = stopped                   # what the machine stopped, for the evaluator alone (engine/stops.py)
        self.too_long = too_long                 # the scores of stocks did not fit in what a job may write

    def __reduce__(self):
        return type(self), (self.stopped, self.too_long)


def compute(storage, index_sha256, runner, tag, keys, definition, bands):
    """Return the daily array, masked row count, last observation and private screen record."""
    try:
        if "stocks" in definition:
            daily, last, screen = _of_a_score().daily_return(storage, index_sha256, runner, tag, keys, definition, bands)
            return daily, 0, last, screen
        index = index_of(storage, index_sha256)
        if definition["minimum"] < 2:
            raise GroupError()
        program = Program(definition["code"], definition["combine"])
        panels = Panels(storage, index, keys, program)
        seed = secrets.randbits(63)
        cuts = choose_cutoffs(len(keys), seed, test_bands(bands)) if len(keys) >= 2 else []
        result = runner.stock_group(definition["code"], program.combine, definition["minimum"],
                                    panels, len(keys), cuts, tag)
        if not result.ok or panels.last is None:
            raise GroupError(result.error["type"] if is_limit(result.error) else None)
        return result.arrays["daily"], panels.flagged, panels.last, {"seed": seed, "cutoffs": cuts}
    except (Unreachable, GroupError):
        raise
    except Exception as exc:
        raise GroupError(stopped(exc)) from None


def with_groups(data, definitions, storage, index_sha256, runner, tag, bands=DEFAULT_BANDS, kept=None):
    """Add only daily numbers, stamped for that close. The usual series cut then applies
    to every shortened signal job. Also return the last session with stock observations, unless `kept`
    (KeptGroups in tools/kept_values.py) has the numbers: a caller that asks for that day passes none."""
    if not definitions:
        return data, None
    if data.clock is not None or not data.calendar:
        raise GroupError()
    keys = data.market().keys
    names, rows, last = list(data.series_names), [data.series], None
    for name, definition in definitions.items():
        if name != name_of(definition) or name in names:
            raise GroupError()
        daily = kept.read(definition) if kept else None
        if daily is None:
            daily, _, last, _ = compute(storage, index_sha256, runner, tag, keys, definition, bands)
            if kept:
                kept.write(definition, daily)
        keep = np.isfinite(daily)
        rows.append({"name": np.full(keep.sum(), len(names), np.int32), "date": keys[keep],
                     "known_date": keys[keep], "value": daily[keep]})
        names.append(name)
    series = {field: np.concatenate([r[field] for r in rows]) for field in data.series}
    return JobData(data.symbols, data.calendar, data.store_kind, data.bars, data.splits, data.dividends,
                   data.signals, series=series, series_names=names), last
