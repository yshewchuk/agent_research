"""Unadjusted five-minute aggregates, one fund and at most one calendar month per file."""
from __future__ import annotations

import calendar
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pandas as pd

from ..cache import Cache
from ..sessions import BAR, EXCHANGE_TZ, closes, regular_mask, schedule, sessions_between, trade_dates
from ..storage import Storage
from ..util import check_ticker, gzip_bytes, sha256_hex
from .funds import envelope, recover_pages
from .manifest import Manifest
from .massive import MassiveClient, MassiveError

MANIFEST_KEY = "raw/manifests/intraday.json"
DAY = timedelta(days=1)
# An empty or incomplete range whose requested end is older than this relative
# to the download's `end` date (with no later bars) settles on its next check so
# delisted or inactive tickers are not re-requested forever.
RECENT_DAYS = 7

_KEY_RE = re.compile(r"(\d{4}-\d\d-\d\d)_(\d{4}-\d\d-\d\d)(?:_retry(\d+))?\.json\.gz$")


def file_order(entry: dict) -> tuple[str, str, int, str]:
    """Deterministic chronological and retry order for a ticker's raw files."""
    match = _KEY_RE.fullmatch(entry["key"].rsplit("/", 1)[-1])
    retry = int(match.group(3)) if match and match.group(3) else 0
    return (entry["from"], entry["to"], retry, entry["key"])


def revision_order(entry: dict) -> tuple[int, int, int, str, str, int, str]:
    """Precedence order for overlapping raw files (later wins in curated dedup).
    Uses the upload-time revision (`rev`) when present; falls back deterministically
    for legacy entries without a revision."""
    rev = entry.get("rev")
    if isinstance(rev, int) and not isinstance(rev, bool) and rev > 0:
        return (1, rev, 0, "", "", 0, entry["key"])
    return (0, 0, int(bool(entry.get("complete"))), *file_order(entry))


def _bars_sha256(bar_rows: list[dict]) -> str:
    """Canonical SHA-256 of the bar payloads across all pages, ignoring request/paging metadata."""
    return sha256_hex(json.dumps(bar_rows, sort_keys=True, separators=(",", ":")).encode())


def _day_complete(day: date, starts: pd.Series) -> bool:
    """Whether regular-session bars in `starts` (in EXCHANGE_TZ, on trade date `day`) reach the close."""
    if day not in schedule(day.year):
        return True
    close_bar = pd.Timestamp(closes(day)) - BAR
    regular = starts[regular_mask(starts)]
    return bool(not regular.empty and regular.max() >= close_bar)


def _analyze_pages(ticker: str, first: date, last: date, pages: list[dict]) -> dict:
    """Validate raw pages for [first, last] and summarize actual bar coverage in exchange time."""
    bar_rows: list[dict] = []
    stamps: list[int] = []
    for page in pages:
        if page.get("adjusted") or page.get("ticker", ticker) != ticker:
            raise MassiveError(f"expected unadjusted five-minute bars for {ticker}")
        rows = page.get("results")
        if rows is None:
            continue
        if not isinstance(rows, list):
            raise MassiveError("expected a list of five-minute bars")
        for row in rows:
            if not isinstance(row, dict) or type(row.get("t")) is not int:
                raise MassiveError("expected a start timestamp in milliseconds on every five-minute bar")
            stamps.append(row["t"])
            bar_rows.append(row)

    months = {first.isoformat()[:7]}  # retain coverage of empty ranges
    bars_digest = _bars_sha256(bar_rows)
    if not stamps:
        return {"rows": 0, "months": sorted(months), "first_bar": None, "last_bar": None,
                "prev_bar": None, "complete": False, "last_ts": None, "bars_sha256": bars_digest}

    try:
        starts = pd.Series(pd.to_datetime(stamps, unit="ms", utc=True)).dt.tz_convert(EXCHANGE_TZ)
    except (OverflowError, OSError, ValueError, TypeError, pd.errors.OutOfBoundsDatetime):
        raise MassiveError("five-minute bar timestamp out of range") from None

    # Requests use trade dates. Overnight bars (from Dec 6, 2026) can appear on the
    # request for either their New York calendar day or their next-day trade date.
    ny_dates = starts.dt.date
    tdates = trade_dates(starts)
    in_range = (tdates >= first) & (tdates <= last)
    in_ny = (ny_dates >= first) & (ny_dates <= last)
    if not (in_range | in_ny).all():
        raise MassiveError(f"five-minute bars for {ticker} outside the requested dates {first} to {last}")

    months.update(d.isoformat()[:7] for d in tdates.unique())
    if not in_range.any():
        return {"rows": len(stamps), "months": sorted(months), "first_bar": None, "last_bar": None,
                "prev_bar": None, "complete": False, "last_ts": None, "bars_sha256": bars_digest}

    in_tdates = tdates[in_range]
    in_starts = starts[in_range]
    unique_days = sorted(in_tdates.unique())
    last_day = unique_days[-1]
    last_ts = max(t for t, keep in zip(stamps, in_range) if keep)
    return {
        "rows": len(stamps),
        "months": sorted(months),
        "first_bar": unique_days[0].isoformat(),
        "last_bar": last_day.isoformat(),
        "prev_bar": unique_days[-2].isoformat() if len(unique_days) >= 2 else None,
        "complete": _day_complete(last_day, in_starts[in_tdates == last_day]),
        "last_ts": last_ts,
        "bars_sha256": bars_digest,
    }


def _covered_intervals(files: list[dict]) -> list[tuple[date, date]]:
    """Disjoint sorted inclusive date ranges that need no further downloads."""
    latest_bar = max((f["last_bar"] for f in files if f.get("last_bar")), default=None)
    raw: list[tuple[date, date]] = []
    for f in files:
        first, last = date.fromisoformat(f["from"]), date.fromisoformat(f["to"])
        if f.get("settled") or (latest_bar and f["to"] < latest_bar):
            raw.append((first, last))
            continue
        lb_str = f.get("last_bar")
        if lb_str is None:
            continue
        lb = date.fromisoformat(lb_str)
        if f.get("complete"):
            later = sessions_between(lb + DAY, last)
            cov_end = later[0] - DAY if later else last
            raw.append((first, cov_end))
        elif lb > first:
            raw.append((first, lb - DAY))
    if not raw:
        return []
    raw.sort()
    merged = [raw[0]]
    for a, b in raw[1:]:
        pa, pb = merged[-1]
        if a <= pb + DAY:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def _uncovered_spans(start: date, end: date, files: list[dict]) -> list[tuple[date, date]]:
    """Uncovered inclusive date spans within [start, end] that contain at least one XNYS session."""
    if start > end:
        return []
    spans: list[tuple[date, date]] = []
    cur = start
    for a, b in _covered_intervals(files):
        if b < cur:
            continue
        if a > end:
            break
        if cur < a:
            stop = min(end, a - DAY)
            if sessions_between(cur, stop):
                spans.append((cur, stop))
        cur = max(cur, b + DAY)
        if cur > end:
            break
    if cur <= end and sessions_between(cur, end):
        spans.append((cur, end))
    return spans


def _ranges(start: date, end: date, files: list[dict]):
    """Uncovered inclusive ranges, including any gap left by moving the first date back or an
    incomplete tail. The 50,000 limit counts base minutes. Even 31 full days and a clock change fit."""
    for cur, stop in _uncovered_spans(start, end, files):
        while cur <= stop:
            month_end = cur.replace(day=calendar.monthrange(cur.year, cur.month)[1])
            chunk_end = min(month_end, stop)
            if sessions_between(cur, chunk_end):
                yield cur, chunk_end
            cur = chunk_end + DAY


def _remaining_gaps(start: date, end: date, files: list[dict]) -> list[list[str]]:
    """Uncovered trading-date ranges remaining in [start, end], trimmed to XNYS sessions."""
    gaps: list[list[str]] = []
    for a, b in _uncovered_spans(start, end, files):
        sessions = sessions_between(a, b)
        if not sessions:
            continue
        first_s, last_s = sessions[0], sessions[-1]
        if gaps and not sessions_between(date.fromisoformat(gaps[-1][1]) + DAY, first_s - DAY):
            gaps[-1][1] = last_s.isoformat()
        else:
            gaps.append([first_s.isoformat(), last_s.isoformat()])
    return gaps


def _covered_to(files: list[dict]) -> str | None:
    """Latest actual bar date proven complete or settled."""
    latest_bar = max((f["last_bar"] for f in files if f.get("last_bar")), default=None)
    covered = []
    for f in files:
        lb = f.get("last_bar")
        if not lb:
            continue
        if f.get("complete") or f.get("settled") or (latest_bar and f["to"] < latest_bar):
            covered.append(lb)
        elif f.get("prev_bar"):
            covered.append(f["prev_bar"])
    return max(covered, default=None)


def _settle_before_latest(files: list[dict]) -> None:
    """Any range strictly before an observed bar is before the first bar or in the middle: settle it."""
    latest_bar = max((f["last_bar"] for f in files if f.get("last_bar")), default=None)
    if not latest_bar:
        return
    for f in files:
        if "last_bar" in f and not f.get("settled") and f["to"] < latest_bar:
            f["settled"] = True


def _migrate_legacy(storage: Storage, ticker: str, files: list[dict]) -> None:
    """Older manifests recorded only requested dates. Inspect the last non-empty legacy file(s)
    once so actual tail coverage is known without re-downloading complete earlier months."""
    covered = _covered_to(files)
    latest_seen = max((f["last_bar"] for f in files if f.get("last_bar")), default=None)
    legacy_files = sorted(
        (f for f in files if f["rows"] and "last_bar" not in f),
        key=lambda f: (f["to"], f["from"], f["key"]),
        reverse=True,
    )
    updates: list[tuple[dict, dict]] = []
    for legacy in legacy_files:
        if covered and legacy["to"] < covered:
            break
        found = recover_pages(storage, legacy["key"])
        if not found or found[0] != legacy["sha256"]:
            raise MassiveError(f"cannot verify five-minute coverage from {legacy['key']}")
        info = _analyze_pages(ticker, date.fromisoformat(legacy["from"]), date.fromisoformat(legacy["to"]), found[1])
        if info["rows"] == 0:
            raise MassiveError(f"expected five-minute bars in {legacy['key']}")
        patch = {
            "first_bar": info["first_bar"],
            "last_bar": info["last_bar"],
            "prev_bar": info["prev_bar"],
            "complete": info["complete"],
            "last_ts": info["last_ts"],
            "bars_sha256": info["bars_sha256"],
            "settled": False,
        }
        updates.append((legacy, patch))
        is_settled = latest_seen is not None and legacy["to"] < latest_seen
        candidate = info["last_bar"] if (info["complete"] or is_settled) else info["prev_bar"]
        if candidate:
            covered = max(covered, candidate) if covered else candidate
        if info["last_bar"]:
            latest_seen = max(latest_seen, info["last_bar"]) if latest_seen else info["last_bar"]
    for legacy, patch in updates:
        legacy.update(patch)


def _next_rev(files: list[dict]) -> int:
    return max((f["rev"] for f in files if isinstance(f.get("rev"), int) and not isinstance(f["rev"], bool)), default=0) + 1


def _recover_uploads(storage: Storage, ticker: str, prefix: str, files: list[dict]) -> set[str]:
    """Recover valid unlisted uploads and return every occupied key under `prefix`."""
    # A process may die after an upload, even partway through a month. The next run
    # can have a later end date, so looking up only the new request's key would miss it.
    known = {f["key"] for f in files}
    keys = set(storage.list(prefix))
    recovered: list[dict] = []
    for key in sorted(keys - known):
        match = _KEY_RE.fullmatch(key.rsplit("/", 1)[-1])
        if not match:
            continue
        first_s, last_s = match.group(1), match.group(2)
        try:
            first_d, last_d = date.fromisoformat(first_s), date.fromisoformat(last_s)
        except ValueError:
            continue
        if first_d > last_d or first_s[:7] != last_s[:7]:
            continue
        found = recover_pages(storage, key)
        if not found:
            continue
        sha, pages = found
        try:
            info = _analyze_pages(ticker, first_d, last_d, pages)
        except MassiveError:
            # An invalid unlisted upload reserves its key, never its dates.
            continue
        recovered.append({"key": key, "from": first_s, "to": last_s, "sha256": sha, **info, "settled": False})
    # Assign upload revisions after any entries already listed in the manifest; among multiple
    # recovered orphans, prefer completed sessions and then chronological/retry order.
    rev = _next_rev(files)
    for entry in sorted(recovered, key=lambda e: (bool(e["complete"]), file_order(e))):
        entry["rev"] = rev
        rev += 1
        files.append(entry)
    return keys


def ingest_intraday(client: MassiveClient, storage: Storage, cache: Cache, tickers: list[str],
                    history_start: date, end: date, workers: int = 5) -> dict:
    """Keep all pages, including extended hours. Coverage at the recent end follows the bars
    received rather than the dates requested; empty or short ranges settle once a later bar
    arrives or their requested end is more than RECENT_DAYS behind `end`. Raw files are never
    overwritten or deleted."""
    symbols = sorted({check_ticker(t) for t in tickers})
    manifest = Manifest(storage, MANIFEST_KEY, {"bars_5m": {}})
    slots = manifest.data["bars_5m"]

    def one(ticker: str) -> tuple[int, list[list[str]]]:
        prefix = f"raw/funds/bars_5m/{ticker}"
        slot = slots[ticker]
        files = slot["files"]
        _migrate_legacy(storage, ticker, files)
        keys = _recover_uploads(storage, ticker, prefix, files)
        _settle_before_latest(files)
        files.sort(key=file_order)
        slot["covered_to"] = _covered_to(files)
        downloaded = 0
        try:
            for first, last in _ranges(history_start, end, files):
                url = client.url(f"/v2/aggs/ticker/{ticker}/range/5/minute/{first}/{last}",
                                 adjusted="false", sort="asc", limit=50000)
                pages = client.pages(url)
                info = _analyze_pages(ticker, first, last, pages)
                first_s, last_s = first.isoformat(), last.isoformat()
                latest_bar = max((f["last_bar"] for f in files if f.get("last_bar")), default=None)
                if info["last_bar"]:
                    latest_bar = max(latest_bar, info["last_bar"]) if latest_bar else info["last_bar"]
                is_tail_complete = (
                    info["last_bar"] is not None
                    and info["complete"]
                    and not sessions_between(date.fromisoformat(info["last_bar"]) + DAY, last)
                )
                settled = (
                    not is_tail_complete
                    and (
                        (latest_bar is not None and last_s < latest_bar)
                        or (end - last > timedelta(days=RECENT_DAYS))
                    )
                )
                if not info["complete"]:
                    if info["rows"] == 0:
                        if settled:
                            existing = next(
                                (f for f in files if f["from"] == first_s and f["to"] == last_s and not f["rows"]),
                                None,
                            )
                            if existing is not None:
                                existing.update(
                                    first_bar=None, last_bar=None, prev_bar=None, complete=False,
                                    last_ts=None, bars_sha256=info["bars_sha256"], settled=True,
                                )
                                continue
                        else:
                            # Keep one empty answer per open tail start date, even as `end` advances.
                            existing = next((f for f in files if f["from"] == first_s and not f["rows"]), None)
                            if existing is not None:
                                if "last_bar" not in existing:
                                    existing.update(
                                        first_bar=None, last_bar=None, prev_bar=None, complete=False,
                                        last_ts=None, bars_sha256=info["bars_sha256"], settled=False,
                                    )
                                continue
                    else:
                        # Covers both short sessions and overnight-spillover-only responses (rows > 0,
                        # last_bar=None): reuse only when canonical bar contents match the latest entry.
                        latest_same_start = max(
                            (f for f in files if f["from"] == first_s and f["rows"]),
                            key=revision_order,
                            default=None,
                        )
                        if (latest_same_start is not None
                                and not latest_same_start.get("complete")
                                and latest_same_start.get("bars_sha256") == info["bars_sha256"]):
                            if not settled:
                                continue
                            if latest_same_start["to"] == last_s:
                                latest_same_start["settled"] = True
                                continue

                stem = f"{prefix}/{first_s}_{last_s}"
                key = f"{stem}.json.gz"
                retry = 0
                while key in keys:
                    retry += 1
                    key = f"{stem}_retry{retry}.json.gz"
                gz = gzip_bytes(envelope(ticker, "bars_5m", key, pages))
                cache.stage_and_upload(storage, key, gz)
                keys.add(key)
                files.append({"key": key, "from": first_s, "to": last_s, "sha256": sha256_hex(gz),
                              **info, "settled": settled, "rev": _next_rev(files)})
                _settle_before_latest(files)
                slot["covered_to"] = _covered_to(files)
                downloaded += 1
        finally:
            _settle_before_latest(files)
            files.sort(key=file_order)
            slot["covered_to"] = _covered_to(files)
            gaps = _remaining_gaps(history_start, end, files)
            if gaps:
                slot["gaps"] = gaps
            else:
                slot.pop("gaps", None)
        return downloaded, gaps

    # Each worker owns one ticker's files. Save completed ranges even on an error.
    for ticker in symbols:
        slots.setdefault(ticker, {"files": []})
    downloaded = 0
    all_gaps: dict[str, list[list[str]]] = {}
    first_error: Exception | None = None
    try:
        with ThreadPoolExecutor(max_workers=min(workers, 5)) as pool:
            futures = {ticker: pool.submit(one, ticker) for ticker in symbols}
            for ticker, future in futures.items():
                try:
                    count, ticker_gaps = future.result()
                    downloaded += count
                    if ticker_gaps:
                        all_gaps[ticker] = ticker_gaps
                except Exception as exc:
                    first_error = first_error or exc
    finally:
        cache.cleanup_staging()
        manifest.save()
    if first_error:
        raise first_error
    return {"downloaded_files": downloaded, "gaps": all_gaps}
