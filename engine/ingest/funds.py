"""Download daily bars, splits and dividends for each fund into the raw zone."""
from __future__ import annotations

import json
import re
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone

from ..cache import Cache
from ..storage import Storage
from ..util import check_ticker, gzip_bytes, sha256_hex
from .manifest import Manifest
from .massive import MassiveClient, MassiveError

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


def _last_bar(pages: list[dict]) -> str | None:
    """Use the same UTC day as the daily curated build, across all result pages."""
    stamps = [row.get("t") for page in pages for row in page.get("results") or []]
    if any(type(t) is not int for t in stamps):
        raise MassiveError("expected a start timestamp in milliseconds on every daily bar")
    return datetime.fromtimestamp(max(stamps) / 1000, timezone.utc).date().isoformat() if stamps else None


def _recover(storage: Storage, prefix: str, slot: dict) -> set[str]:
    """Recover interrupted uploads, including retries made with a different end date."""
    files = slot["files"]
    keys = set(storage.list(prefix))
    for key in sorted(keys - {f["key"] for f in files}):
        match = re.fullmatch(r"(\d{4}-\d\d-\d\d)_(\d{4}-\d\d-\d\d)(?:_retry\d+)?\.json\.gz", key.split("/")[-1])
        if match and (found := recover_pages(storage, key)):
            sha, pages = found
            files.append({"key": key, "sha256": sha, "rows": count_results(pages), "last_bar": _last_bar(pages),
                          "from": match[1], "to": match[2]})
    files.sort(key=lambda f: f["key"])
    # Older manifests used the requested end. Read just the last nonempty file once.
    last = next((f for f in reversed(files) if f["rows"]), None)
    if last and "last_bar" not in last:
        found = recover_pages(storage, last["key"])
        if not found or found[0] != last["sha256"]:
            raise MassiveError(f"cannot verify daily coverage from {last['key']}")
        last["last_bar"] = _last_bar(found[1])
    slot["covered_to"] = last["last_bar"] if last else None
    return keys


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
            if kind == "bars" and entry["last_bar"]:
                slot["covered_to"] = entry["last_bar"]
            summary["downloaded_files"] += 1

    def one(ticker: str) -> None:
        prefix = f"raw/funds/bars/{ticker}"
        slot = manifest.data["bars"].setdefault(ticker, {"files": []})
        keys = _recover(storage, prefix, slot)
        covered = slot["covered_to"]
        start = date.fromisoformat(covered) + timedelta(days=1) if covered else history_start
        if start <= end:
            pages = _fetch_bars(client, ticker, start, end)
            last = _last_bar(pages)
            # Keep one empty answer per open tail, even if the requested end keeps moving.
            if last or not any(f["from"] == str(start) and not f["rows"] for f in slot["files"]):
                stem = f"{prefix}/{start}_{end}"
                key = f"{stem}.json.gz"
                retry = 0
                while key in keys:
                    retry += 1
                    key = f"{stem}_retry{retry}.json.gz"
                gz = gzip_bytes(envelope(ticker, "bars", key, pages))
                cache.stage_and_upload(storage, key, gz)
                apply("bars", ticker, {"key": key, "sha256": sha256_hex(gz), "rows": count_results(pages),
                                       "from": str(start), "to": str(end), "last_bar": last})
        for kind in ("splits", "dividends"):
            have = manifest.data[kind].get(ticker, {}).get("files", [])
            snap = f"raw/funds/{kind}/{ticker}/{today.isoformat()}.json.gz"
            if have and (not refresh_reference or any(f["key"] == snap for f in have)):
                continue
            found = recover_pages(storage, snap)
            if found:
                sha, pages = found
            else:
                pages = _fetch_reference(client, kind, ticker)
                gz = gzip_bytes(envelope(ticker, kind, snap, pages))
                cache.stage_and_upload(storage, snap, gz)
                sha = sha256_hex(gz)
            apply(kind, ticker, {"key": snap, "sha256": sha, "rows": count_results(pages),
                                 "fetched_on": today.isoformat()})

    first_error: Exception | None = None
    with ThreadPoolExecutor(max_workers=min(workers, 5)) as pool:
        futures = {t: pool.submit(one, t) for t in dict.fromkeys(tickers)}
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
