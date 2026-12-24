"""Whole-market daily bars: one raw file per weekday, resumable, holidays recorded."""
from __future__ import annotations

import json
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

from ..cache import Cache
from ..sessions import sessions_between
from ..storage import Storage
from ..util import gzip_bytes, sha256_hex, weekdays
from .manifest import Manifest
from .massive import MassiveClient, MassiveError

MANIFEST_KEY = "raw/manifests/market_days.json"
RECENT_DAYS = 3  # an empty answer this close to today may just mean "not published yet"


def day_key(d: date) -> str:
    return f"raw/market_days/{d.year}/{d.isoformat()}.json.gz"


def _fetch_day(client: MassiveClient, d: date) -> tuple[bytes, int]:
    url = client.url(f"/v2/aggs/grouped/locale/us/market/stocks/{d.isoformat()}", adjusted="false")
    body, obj = client.get_json(url)
    return body, len(obj.get("results") or [])


def _recover_missing(storage: Storage, manifest: Manifest, start: date, end: date) -> None:
    """If a previous run died between uploading a day and saving the manifest, pick the file up."""
    days = manifest.data["days"]
    for key in storage.list("raw/market_days"):
        name = key.rsplit("/", 1)[-1]
        if not name.endswith(".json.gz"):
            continue
        ds = name[: -len(".json.gz")]
        if ds in days:
            continue
        import gzip
        gz = storage.get(key)
        try:
            rows = len(json.loads(gzip.decompress(gz)).get("results") or [])
        except (OSError, EOFError, zlib.error, ValueError, AttributeError):
            continue  # unreadable orphan: the day is simply downloaded again
        days[ds] = {"status": "ok", "rows": rows, "sha256": sha256_hex(gz), "key": key}


def ingest_market_days(
    client: MassiveClient,
    storage: Storage,
    cache: Cache,
    start: date,
    end: date,
    retry_empty: bool = False,
    today: date | None = None,
    workers: int = 5,
    chunk: int = 50,
    *,
    sessions_only: bool = False,
) -> dict:
    """For the daily update, ask only for exchange sessions. An empty answer on a known
    session is still pending, even when catching up after several days away."""
    today = today or date.today()
    manifest = Manifest(storage, MANIFEST_KEY, {"days": {}})
    _recover_missing(storage, manifest, start, end)
    days = manifest.data["days"]
    dates = sessions_between(start, end) if sessions_only else list(weekdays(start, end))
    pending = [
        d for d in dates
        if d.isoformat() not in days or (retry_empty and days[d.isoformat()]["status"] == "empty")
    ]
    summary = {"downloaded": 0, "holidays": 0, "pending_recent": 0, "already_done": 0}
    summary["already_done"] = len(dates) - len(pending)

    def one(d: date) -> tuple[str, dict | None]:
        body, rows = _fetch_day(client, d)
        if rows == 0:
            if sessions_only or today - d <= timedelta(days=RECENT_DAYS):
                return d.isoformat(), None  # too recent to call a holiday
            return d.isoformat(), {"status": "empty"}
        key = day_key(d)
        gz = gzip_bytes(body)
        cache.stage_and_upload(storage, key, gz)
        return d.isoformat(), {"status": "ok", "rows": rows, "sha256": sha256_hex(gz), "key": key}

    error: Exception | None = None
    try:
        with ThreadPoolExecutor(max_workers=min(workers, 5)) as pool:
            for i in range(0, len(pending), chunk):
                batch = pending[i : i + chunk]
                futures = [pool.submit(one, d) for d in batch]
                for f in futures:
                    try:
                        ds, entry = f.result()
                    except Exception as e:
                        error = error or e
                        continue
                    if entry is None:
                        summary["pending_recent"] += 1
                    else:
                        days[ds] = entry
                        summary["downloaded" if entry["status"] == "ok" else "holidays"] += 1
                manifest.save()
                if error:
                    break
    finally:
        manifest.save()
        cache.cleanup_staging()
    if error:
        raise error
    return summary
