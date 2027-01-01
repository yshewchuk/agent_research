"""What the small daily sources share (prices.py, auctions.py and stress.py): a client for public files, and the raw files.

A source has parts: a code of EODHD's, or a public file. A download keeps what is new of each part as text, as received, and
puts all of it in one file, `raw/series/<source>/<day>.json.gz`: {part: text}. Where a part is a table that grows by a row a
day, only the rows of days not stored before are new (`rows_from`). Read in order, the files therefore give every day's value
as it was first seen, and a year of them is read in seconds. Raw files are never rewritten. The manifest lists them and says
of each part how far it reaches (`through`).
"""
from __future__ import annotations

import gzip
import http.client
import json
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from ..cache import Cache
from ..storage import Storage
from ..util import canonical_json, gzip_bytes, sha256_hex
from .manifest import Manifest
from .massive import HttpTransport, TransportError, UrllibTransport

USER_AGENT = "research-engine/1"
READERS = 8                 # files read at once


class SourceError(Exception):
    """A source's answer that cannot be used. The message never holds more of it than a few words."""


class PublicFiles:
    """Gets one public file at a time. 429, 5xx and network errors are retried with backoff. No credentials are involved."""

    def __init__(self, transport: HttpTransport | None = None, max_attempts: int = 4, sleep: Callable[[float], None] = time.sleep):
        self.transport, self.max_attempts, self._sleep = transport or UrllibTransport(), max(int(max_attempts), 1), sleep

    def get(self, url: str, what: str, setting: str) -> str:
        """The file as text. `setting`: the line of config/data.yaml that holds its address."""
        delay, last = 2.0, "no attempt made"
        for attempt in range(self.max_attempts):
            try:
                resp = self.transport.get(url, {"User-Agent": USER_AGENT})
            except (TransportError, http.client.HTTPException) as e:         # the second: an answer cut short
                resp, last = None, f"network error ({e if isinstance(e, TransportError) else type(e).__name__})"
            if resp is not None:
                if resp.status == 200:
                    try:
                        return resp.body.decode("utf-8-sig")
                    except UnicodeDecodeError:
                        raise SourceError(f"{what} is not text") from None
                if resp.status != 429 and resp.status < 500:
                    raise SourceError(f"no {what} at this address (HTTP {resp.status}); {setting} in config/data.yaml holds it")
                last = f"HTTP {resp.status}"
            if attempt < self.max_attempts - 1:
                self._sleep(delay)
                delay = min(delay * 2, 60.0)
        raise SourceError(f"giving up on {what} after {self.max_attempts} attempts: {last}")


def rows_from(text: str, keep: Callable[[date], bool]) -> str:
    """A table of a row a day, its day first as YYYY-MM-DD: the header and, unchanged, the rows of the days to keep."""
    header, *rows = text.splitlines()
    return "\n".join([header, *(row for row in rows if row.strip() and keep(date.fromisoformat(row.split(",", 1)[0].strip())))]) + "\n"


def manifest_key(source: str) -> str:
    return f"raw/manifests/series_{source}.json"


def _manifest(storage: Storage, source: str) -> Manifest:
    return Manifest(storage, manifest_key(source), {"source": source, "files": [], "parts": {}})


def ingest(source: str, storage: Storage, cache: Cache, due: dict[str, date], fetch: Callable[[str, date | None], tuple[str | None, date]],
           today: date, **about) -> dict:
    """Ask for each part that does not yet reach its day in `due`, and store what is new. fetch(part, how far it reaches or
    None) -> (the text to keep or None where nothing is new, how far the part reaches with it). A part that fails does not stop the others: the first
    error is raised at the end. `about` is kept in the manifest as it is. Gives the numbers for the command and the daily
    update: `behind` names the parts that still do not reach their day."""
    manifest = _manifest(storage, source)
    parts, new, error = manifest.data["parts"], {}, None
    summary = {"downloaded_files": 0, "unchanged": 0, "up_to_date": 0}
    manifest.data.update(about)
    for part, day in due.items():
        slot = parts.get(part, {})
        before = date.fromisoformat(slot["through"]) if slot else None
        if before and before >= day:
            summary["up_to_date"] += 1
            continue
        try:
            text, through = fetch(part, before)
        except Exception as e:  # noqa: BLE001 - keep what the other parts give, then report
            error = error or e
            continue
        sha = slot.get("sha256") if text is None else sha256_hex(text.encode())
        if text is None or sha == slot.get("sha256"):
            summary["unchanged"] += 1
        else:
            new[part] = text
        parts[part] = {"through": max(through, before or through).isoformat(), "sha256": sha}
    if new:
        gz = gzip_bytes(canonical_json(new))
        sha, key = sha256_hex(gz), f"raw/series/{source}/{today.isoformat()}.json.gz"
        if any(f["key"] == key for f in manifest.data["files"]):
            key = key.replace(".json.gz", f"_{sha[:12]}.json.gz")
        cache.stage_and_upload(storage, key, gz)
        manifest.data["files"].append({"key": key, "sha256": sha, "parts": sorted(new), "fetched_on": today.isoformat()})
        summary["downloaded_files"] = 1
    manifest.save()
    cache.cleanup_staging()
    if error:
        raise error
    reached = {part: date.fromisoformat(parts[part]["through"]) for part in due}
    return {**summary, "through": min(reached.values(), default=None), "behind": [p for p, day in due.items() if reached[p] < day]}


def read_manifest(storage: Storage, source: str) -> dict:
    return _manifest(storage, source).data


def inputs(storage: Storage, source: str, version: int = 1) -> list[str]:
    """What the curated build reads, from the manifest alone, and the version of the rules that read it. None before a download."""
    data = read_manifest(storage, source)
    return [sha256_hex(canonical_json([version, data]))] if data["files"] else []


def texts(storage: Storage, source: str, last_of: tuple[str, ...] = ()) -> dict[str, list[str]]:
    """{part: its texts, the oldest first}. Of the parts in `last_of`, only the last text."""
    files = read_manifest(storage, source)["files"]
    last = {part: i for i, f in enumerate(files) for part in f["parts"]}
    wanted = [{p for p in f["parts"] if p not in last_of or last[p] == i} for i, f in enumerate(files)]

    def read(i: int) -> dict[str, str]:
        return json.loads(gzip.decompress(storage.get(files[i]["key"], files[i]["sha256"]))) if wanted[i] else {}

    found: dict[str, list[str]] = {}
    with ThreadPoolExecutor(READERS) as pool:
        for i, doc in enumerate(pool.map(read, range(len(files)))):
            for part in sorted(wanted[i]):
                found.setdefault(part, []).append(doc[part])
    return found
