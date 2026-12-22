"""Unadjusted five-minute aggregates, one fund and at most one calendar month per file."""
from __future__ import annotations

import calendar
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pandas as pd

from ..cache import Cache
from ..sessions import EXCHANGE_TZ, trade_dates
from ..storage import Storage
from ..util import check_ticker, gzip_bytes, sha256_hex
from .funds import envelope, recover_pages
from .manifest import Manifest
from .massive import MassiveClient, MassiveError

MANIFEST_KEY = "raw/manifests/intraday.json"
DAY = timedelta(days=1)


def _ranges(start: date, end: date, files: list[dict]):
    """Uncovered inclusive ranges, including any gap left by moving the first date back.
    The 50,000 limit counts base minutes. Even 31 full days and a clock change fit."""
    for entry in sorted(files, key=lambda f: f["from"]) + [None]:
        stop = min(end, date.fromisoformat(entry["from"]) - DAY) if entry else end
        while start <= stop:
            last = start.replace(day=calendar.monthrange(start.year, start.month)[1])
            yield start, min(last, stop)
            start = min(last, stop) + DAY
        if entry:
            start = max(start, date.fromisoformat(entry["to"]) + DAY)


def _entry(key: str, first: str, last: str, sha: str, pages: list[dict]) -> dict:
    # Requests use trade dates. Index the actual trade months too, so an
    # overlapping overnight page is an input to every partition it contributes to.
    stamps = [row.get("t") for page in pages for row in page.get("results") or []]
    if any(type(t) is not int for t in stamps):
        raise MassiveError("expected a start timestamp in milliseconds on every five-minute bar")
    months = {first[:7]}  # retain coverage of empty ranges
    if stamps:
        starts = pd.Series(pd.to_datetime(stamps, unit="ms", utc=True)).dt.tz_convert(EXCHANGE_TZ)
        months.update(d.isoformat()[:7] for d in trade_dates(starts).unique())
    return {"key": key, "from": first, "to": last, "sha256": sha, "rows": len(stamps), "months": sorted(months)}


def _recover_uploads(storage: Storage, prefix: str, files: list[dict]) -> None:
    # A process may die after an upload, even partway through a month. The next run
    # can have a later end date, so looking up only the new request's key would miss it.
    known = {f["key"] for f in files}
    for key in storage.list(prefix):
        if key in known or not key.endswith(".json.gz"):
            continue
        name = key.rsplit("/", 1)[-1].removesuffix(".json.gz")
        first, last = name.split("_")
        found = recover_pages(storage, key)
        if found:
            files.append(_entry(key, first, last, *found))


def ingest_intraday(client: MassiveClient, storage: Storage, cache: Cache, tickers: list[str],
                    history_start: date, end: date, workers: int = 5) -> dict:
    """Keep all pages, including extended hours. Only a complete range counts as covered."""
    symbols = sorted({check_ticker(t) for t in tickers})
    manifest = Manifest(storage, MANIFEST_KEY, {"bars_5m": {}})
    slots = manifest.data["bars_5m"]

    def one(ticker: str) -> int:
        prefix = f"raw/funds/bars_5m/{ticker}"
        files = slots[ticker]["files"]
        _recover_uploads(storage, prefix, files)
        downloaded = 0
        for first, last in _ranges(history_start, end, files):
            url = client.url(f"/v2/aggs/ticker/{ticker}/range/5/minute/{first}/{last}",
                             adjusted="false", sort="asc", limit=50000)
            pages = client.pages(url)
            if any(p.get("adjusted") or p.get("ticker", ticker) != ticker for p in pages):
                raise MassiveError(f"expected unadjusted five-minute bars for {ticker}")
            key = f"{prefix}/{first}_{last}.json.gz"
            gz = gzip_bytes(envelope(ticker, "bars_5m", key, pages))
            entry = _entry(key, first.isoformat(), last.isoformat(), sha256_hex(gz), pages)
            cache.stage_and_upload(storage, key, gz)
            files.append(entry)
            downloaded += 1
        return downloaded

    # Each worker owns one ticker's files. Save completed ranges even on an error.
    for ticker in symbols:
        slots.setdefault(ticker, {"files": []})
    try:
        with ThreadPoolExecutor(max_workers=min(workers, 5)) as pool:
            return {"downloaded_files": sum(pool.map(one, symbols))}
    finally:
        cache.cleanup_staging()
        for slot in slots.values():
            slot["files"].sort(key=lambda f: f["from"])
            if slot["files"]:
                slot["covered_to"] = slot["files"][-1]["to"]
        manifest.save()
