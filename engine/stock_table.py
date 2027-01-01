"""Engine-only stock table. See docs/stock-table.md.

Take one stock's as-traded history at a time, including years outside its sample.
Spool by year, then order each year by day and numeric ID for column scans.
"""
from __future__ import annotations

import hashlib
import io
import tempfile
from collections.abc import Iterable
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import date
from functools import cache
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .sessions import schedule
from .storage import Storage
from .util import canonical_json, sha256_hex

DATASET = "stocks_daily"
VERSION = 9
PARTS = [None, "most_traded", "smaller"]
REASONS = [None, "no_previous", "gap", "off_calendar", "bad_price", "suspected_split", "split_mismatch", "bad_split",
           "zero_volume", "previous_zero_volume", "price_scale"]
MAX_MOVE = 25
SCALE_WATCH = 5

# Reading dividends, all as fractions of the previous close.
SMALLEST_DIVIDEND = 0.0001    # kept on top of what rounding explains
WORST_ROUNDING = 0.01         # where rounding could hide or make up this much, nothing is known
LARGE_DIVIDEND = 0.10         # one this large has to show in the price
WRONG_WAY_WATCH = 20          # rows during which a change that no dividend can cause raises the bar

# Compact records only for the temporary transpose from stock histories to years.
# Keep prices and traded value at double precision. Returns are fractions.
ROW = np.dtype([
    ("stock_id", "uint64"), ("date", "datetime64[D]"),
    ("open", "float64"), ("high", "float64"), ("low", "float64"), ("close", "float64"),
    ("volume", "float64"), ("traded_value", "float64"),
    ("close_return", "float32"), ("intraday_return", "float32"), ("overnight_return", "float32"),
    ("sessions_since", "int32"), ("dividend", "float32"), ("dividend_flagged", "bool"),
    ("part", "uint8"), ("reason", "uint8"),
])
SCHEMA = pa.schema([(name, pa.from_numpy_dtype(ROW[name])) for name in ROW.names[:-2]] + [
    ("known_date", pa.date32()), ("is_member", pa.bool_()), ("sample_part", pa.string()),
    ("return_flagged", pa.bool_()), ("flag_reason", pa.string()),
])


@dataclass(frozen=True)
class Split:
    """A ratio of new shares to old, or a revision of an earlier ratio on the same day.

    A ratio of one retracts an event. A historical backfill without publication
    dates can use the effective day while retaining the actual first observation.
    """
    day: date
    ratio: float
    first_seen: date
    backfill: bool = False


@dataclass
class Stock:
    """One stock's aligned arrays, one observation per date in increasing order.

    Prices and shares are as traded. Optional split_check[i] independently
    estimates the share ratio since i - 1, with NaN where unavailable. Optional
    switched[i] says that the source's prices changed basis since i - 1.
    Optional seen[i] is the day on which row i was first downloaded.
    Optional payout_scale[i] is the change since i - 1 of the ratio of a close adjusted for splits
    and dividends to the raw one, and payout_rounding[i] the largest relative error that rounded
    prices can leave in it. Without them no dividend is known.
    """
    stock_id: int
    days: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    splits: tuple[Split, ...] = ()
    split_check: np.ndarray | None = None
    membership: dict[int, str] = field(default_factory=dict)
    uncertain_volume: np.ndarray | None = None
    switched: np.ndarray | None = None
    seen: np.ndarray | None = None
    payout_scale: np.ndarray | None = None
    payout_rounding: np.ndarray | None = None


def _events(days, splits, seen=None):
    """Use the last ratio known by the first close on or after each event, or when that close was
    first downloaded: a split that came with it was known as soon as the close was."""
    known_by = days if seen is None else np.maximum(days, seen)
    known = {}
    for event in sorted(splits, key=lambda s: s.first_seen):
        i = days.searchsorted(np.datetime64(event.day))
        if 0 < i < len(days) and (event.backfill or np.datetime64(event.first_seen) <= known_by[i]):
            known[event.day] = (i, event.ratio)
    received = np.ones(len(days))
    for day in sorted(known):
        i, ratio = known[day]
        received[i] *= ratio
    return received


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
    valid = (a > 0) & (b > 0) & np.isfinite(a) & np.isfinite(b) & np.isfinite(ratio)
    return np.where(valid, ratio, np.nan)


# Candidate sizes only for the warning. They are never used as adjustments.
SIZES = np.array([1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30, 40, 50, 100])
RATIOS = np.r_[1 / SIZES[::-1], SIZES]


def _suspected(price, volume, implied):
    """A split-like overnight price step needs corroboration from volume or the independent check."""
    inverse = _divide(1, price)
    i = RATIOS.searchsorted(inverse).clip(1, len(RATIOS) - 1)
    factor = np.where(inverse ** 2 < RATIOS[i - 1] * RATIOS[i], RATIOS[i - 1], RATIOS[i])
    near = np.abs(price * factor - 1) <= 0.05
    opposite = np.where(factor > 1, volume > 1.2, volume < 1 / 1.2)
    reciprocal = opposite & (volume / factor >= 0.65) & (volume / factor <= 1.55)
    # Allow a wider price and volume range with independent evidence of a split.
    confirmed = ((np.abs(implied / factor - 1) <= 0.05) & (np.abs(price * factor - 1) <= 0.10)
                 & (volume >= 0.5) & (volume <= 2))
    return (near & reciprocal) | confirmed


def _price_scale(close, prev, factors, overnight, daily, intraday):
    """Flag a scale break at once. No later close can clear an earlier flag.

    For a short run at the new level, keep the original close as a reference
    in current shares. The move back is unreliable too. After five observations
    accept a persistent new level as the basis for subsequent comparisons.
    """
    suspect = np.zeros(len(close), dtype=bool)
    for ratio in (overnight, daily, intraday):
        suspect |= (ratio > MAX_MOVE) | (ratio < 1 / MAX_MOVE)
    flagged = np.zeros(len(close), dtype=bool)
    for start in np.flatnonzero(suspect):
        if flagged[start]:
            continue
        reference = prev[start]
        for i in range(start, min(start + SCALE_WATCH, len(close))):
            flagged[i] = True
            if not (np.isfinite(reference) and reference > 0 and factors[i] > 0):
                break
            reference /= factors[i]
            if reference / 2 <= close[i] <= reference * 2:
                break
    return flagged


def _returns(rows, factors, implied, switched=False):
    idle = rows["volume"] == 0
    close = np.where(idle, np.nan, rows["close"])
    opening = np.where(idle, np.nan, rows["open"])
    prev = _previous(close)
    overnight = _divide(opening, prev)
    volume_change = _divide(rows["volume"], _previous(rows["volume"]))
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
    reason[np.r_[False, idle[:-1]]] = REASONS.index("previous_zero_volume")
    reason[idle] = REASONS.index("zero_volume")
    reason[~np.isfinite(rows["close"]) | (rows["close"] <= 0)] = REASONS.index("bad_price")
    trusted = np.where(mismatch | invalid | switched, np.nan, factors)
    daily = _divide(close, prev) * trusted
    overnight *= trusted
    # An unlisted split is only a suspicion. Do not let it hide an extreme
    # change of scale from the traded-value check.
    scale = _price_scale(close, prev, trusted, overnight, daily, intraday)
    rows["traded_value"][scale] = np.nan
    scale |= switched
    reason[scale] = REASONS.index("price_scale")
    rows["close_return"] = np.where(scale | missing, np.nan, daily - 1)
    rows["overnight_return"] = np.where(scale | missing, np.nan, overnight - 1)
    rows["intraday_return"] = np.where(scale, np.nan, intraday - 1)


def _dividends(rows, factors, scale, rounding):
    """The cash paid since the previous row as a fraction of its close, to be added to `close_return`.

    Before an ex-day the source lowers its adjusted closes by that fraction, so adjusted over raw
    close grows by 1 / (1 - fraction) on the day, and by the factor of a split. A change that rounding
    can explain is no dividend. Nothing lets that ratio fall, so a fall is an error of the source,
    and for some rows afterwards a rise has to be twice as large as it: the error may be taken back,
    or the series be noisy. A large payment that neither the open nor the close shows is an error too.
    Across missing sessions a payment is a fraction of a close that is not there, so it stays unknown.
    """
    gap = rows["sessions_since"] > 1
    paid = 1 - _divide(factors, scale)
    noise = rounding + SMALLEST_DIVIDEND
    bar = noise
    back = np.where(paid < -noise, -paid, 0)
    if back.any():
        lately = np.r_[np.zeros(WRONG_WAY_WATCH - 1), back]
        bar = np.maximum(noise, 2 * np.lib.stride_tricks.sliding_window_view(lately, WRONG_WAY_WATCH).max(axis=1))
    known = np.isfinite(rows["close_return"]) & np.isfinite(paid) & (noise <= WORST_ROUNDING)
    cents = _divide(0.005, rows["close"])          # a fall within closes rounded to cents is nothing to report
    with np.errstate(invalid="ignore"):
        fell = np.fmin(rows["close_return"], rows["overnight_return"]) <= -paid / 2
        impossible = known & ((paid < -noise - cents - _previous(cents)) | (paid > LARGE_DIVIDEND) & ~gap & ~fell)
    known &= ~impossible & ~(gap & (paid > bar))
    rows["dividend"] = np.where(known, np.where(paid > bar, paid, 0), np.nan)
    rows["dividend_flagged"] = impossible


def _stock(stock: Stock):
    days = stock.days
    if not len(days):
        return
    if (days[1:] <= days[:-1]).any() or np.isnat(days).any():
        raise ValueError("expected one stock observation per date in increasing order")
    years = days.astype("datetime64[Y]").astype(int) + 1970
    rows = np.zeros(len(days), dtype=ROW)
    rows["stock_id"] = stock.stock_id
    rows["date"] = days
    for name in ("open", "high", "low", "close", "volume"):
        rows[name] = getattr(stock, name)
    with np.errstate(invalid="ignore", over="ignore"):
        value = rows["close"] * rows["volume"]
    rows["traded_value"] = np.where((rows["close"] > 0) & np.isfinite(value), value, np.nan)
    if stock.uncertain_volume is not None:
        rows["traded_value"][stock.uncertain_volume] = np.nan
    rows["sessions_since"] = _gaps(days, years)
    check = stock.split_check if stock.split_check is not None else np.nan
    factors = _events(days, stock.splits, stock.seen)
    _returns(rows, factors, check, stock.switched if stock.switched is not None else False)
    unknown = np.full(len(days), np.nan)
    _dividends(rows, factors, *(unknown if a is None else a for a in (stock.payout_scale, stock.payout_rounding)))
    starts = np.r_[0, np.flatnonzero(np.diff(years)) + 1]
    for start, block in zip(starts, np.split(rows, starts[1:])):
        year = int(years[start])
        block["part"] = PARTS.index(stock.membership.get(year))
        yield year, block


def _transpose(stocks: Iterable[Stock], folder: Path, stack: ExitStack):
    years, seen = {}, set()
    for stock in stocks:
        if stock.stock_id in seen:
            raise ValueError("duplicate stock ID")
        seen.add(stock.stock_id)
        for year, rows in _stock(stock):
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


def build(storage: Storage, index: dict, root: str, full: bool, *, source: str,
          inputs: dict[str, str], stocks: Iterable[Stock]) -> int | None:
    """Consume histories lazily when reader inputs change. Rewrite only changed years."""
    old = {e["partition"]: e for e in index["files"] if e["dataset"] == DATASET}
    if not inputs and not old and DATASET not in index:
        return None
    digest = sha256_hex(canonical_json({"source": source, "inputs": inputs, "version": VERSION,
                                       "calendar": version("exchange-calendars")}))
    if not full and index.get(DATASET) == digest:
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        with ExitStack() as stack:
            years = _transpose(stocks, folder, stack)
        index["files"] = [e for e in index["files"] if e["dataset"] != DATASET]
        written = 0
        for year in years:
            part = f"year={year}"
            rows = np.fromfile(folder / f"{year}.bin", dtype=ROW)
            fingerprint = hashlib.sha256(f"{VERSION}:".encode())
            fingerprint.update(rows)
            fp = fingerprint.hexdigest()
            prior = old.pop(part, None)
            if not full and prior and prior["source"] == source and prior["inputs_sha256"] == fp:
                index["files"].append(prior)
                continue
            key = f"{root}/{DATASET}/{part}/part.parquet"
            data = _parquet(rows)
            sha = storage.put(key, data)
            index["files"].append({
                "dataset": DATASET, "partition": part, "key": key, "rows": len(rows),
                "date_min": str(rows["date"].min()), "date_max": str(rows["date"].max()),
                "source": source, "inputs_sha256": fp, "bytes": len(data), "sha256": sha,
            })
            written += 1
        for stale in old.values():
            storage.delete(stale["key"])
        if inputs:
            index[DATASET] = digest
        else:
            index.pop(DATASET, None)
        return written
