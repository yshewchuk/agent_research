"""Download daily bars, splits and dividends for each fund into the raw zone."""
from __future__ import annotations

import json
import zlib
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

from ..cache import Cache
from ..storage import Storage
from ..util import check_ticker, gzip_bytes, sha256_hex
from .manifest import Manifest
from .massive import MassiveClient

MANIFEST_KEY = "raw/manifests/funds.json"


def envelope(ticker: str, kind: str, request: str, pages: list[dict]) -> bytes:
    """Raw file content: the downloaded pages, unmodified, in one JSON document."""
    return json.dumps({"ticker": ticker, "kind": kind, "pages": pages}, sort_keys=True).encode()


def _fetch_bars(client: MassiveClient, ticker: str, start: date, end: date) -> list[dict]:
    url = client.url(
        f"/v2/aggs/ticker/{ticker}/range/1/day/{start.isoformat()}/{end.isoformat()}",
        adjusted="false", sort="asc", limit=50000,
    )
    return client.pages(url)


def _fetch_reference(client: MassiveClient, kind: str, ticker: str) -> list[dict]:
    url = client.url(f"/v3/reference/{kind}", ticker=ticker, limit=1000)
    return client.pages(url)


def recover_pages(storage: Storage, key: str) -> tuple[str, list[dict]] | None:
    """The checksum and pages of a raw file uploaded before its manifest was saved."""
    import gzip

    if not storage.exists(key):
        return None
    gz = storage.get(key)
    try:
        pages = json.loads(gzip.decompress(gz))["pages"]
        if not isinstance(pages, list) or not all(isinstance(p, dict) for p in pages):
            return None
        return sha256_hex(gz), pages
    except (OSError, EOFError, zlib.error, ValueError, KeyError, TypeError):
        return None


def count_results(pages: list[dict]) -> int:
    return sum(len(p.get("results") or []) for p in pages)


def _recover(storage: Storage, key: str) -> tuple[str, int] | None:
    found = recover_pages(storage, key)
    return (found[0], count_results(found[1])) if found else None


def ingest_funds(
    client: MassiveClient,
    storage: Storage,
    cache: Cache,
    tickers: list[str],
    history_start: date,
    end: date,
    refresh_reference: bool = False,
    today: date | None = None,
    workers: int = 5,
) -> dict:
    """Resumable and idempotent. Bars are fetched from the day after the last covered date;
    splits and dividends once per ticker (again, as a new dated file, with refresh_reference).
    Raw files are never rewritten."""
    for t in tickers:
        check_ticker(t)
    today = today or date.today()
    manifest = Manifest(storage, MANIFEST_KEY, {"bars": {}, "splits": {}, "dividends": {}})
    summary = {"downloaded_files": 0}
    lock = threading.Lock()

    def apply(kind: str, ticker: str, entry: dict) -> None:
        with lock:
            slot = manifest.data[kind].setdefault(ticker, {"files": []})
            slot["files"].append(entry)
            slot["files"].sort(key=lambda f: f["key"])
            if kind == "bars":
                slot["covered_to"] = entry["to"]
            summary["downloaded_files"] += 1

    def one(ticker: str) -> None:
        covered = manifest.data["bars"].get(ticker, {}).get("covered_to")
        start = date.fromisoformat(covered) + timedelta(days=1) if covered else history_start
        if start <= end:
            key = f"raw/funds/bars/{ticker}/{start.isoformat()}_{end.isoformat()}.json.gz"
            found = _recover(storage, key)
            if found is None:
                pages = _fetch_bars(client, ticker, start, end)
                gz = gzip_bytes(envelope(ticker, "bars", key, pages))
                cache.stage_and_upload(storage, key, gz)
                found = (sha256_hex(gz), count_results(pages))
            apply("bars", ticker, {"key": key, "sha256": found[0], "rows": found[1],
                                   "from": start.isoformat(), "to": end.isoformat()})
        for kind in ("splits", "dividends"):
            have = manifest.data[kind].get(ticker, {}).get("files", [])
            snap = f"raw/funds/{kind}/{ticker}/{today.isoformat()}.json.gz"
            if have and (not refresh_reference or any(f["key"] == snap for f in have)):
                continue
            found = _recover(storage, snap)
            if found is None:
                pages = _fetch_reference(client, kind, ticker)
                gz = gzip_bytes(envelope(ticker, kind, snap, pages))
                cache.stage_and_upload(storage, snap, gz)
                found = (sha256_hex(gz), count_results(pages))
            apply(kind, ticker, {"key": snap, "sha256": found[0], "rows": found[1],
                                 "fetched_on": today.isoformat()})

    first_error: Exception | None = None
    with ThreadPoolExecutor(max_workers=min(workers, 5)) as pool:
        futures = {t: pool.submit(one, t) for t in tickers}
        for t, f in futures.items():
            try:
                f.result()
            except Exception as e:  # keep what other tickers finished, then report
                first_error = first_error or e
    manifest.save()
    cache.cleanup_staging()
    if first_error:
        raise first_error
    return summary
