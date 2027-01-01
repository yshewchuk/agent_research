"""Cboe's volatility indices, from Cboe's public history files, into the raw zone.

One file per index, the whole history in each: `<base>/<NAME>_History.csv`, a few hundred
kilobytes, no credentials. Two shapes are in use: `DATE,OPEN,HIGH,LOW,CLOSE` (the close is
taken) and `DATE,<NAME>` (one value a day). Dates are written month/day/year. The file is the
raw file, unmodified apart from gzip, so the reading below can be corrected and the curated zone
rebuilt without downloading again. Raw files are never rewritten: a download whose bytes differ
from the last one is a new dated file, and the curated build reads each index's latest.

Known date. An index's closing value is known the same day, after the close: Cboe calculates the
index on the S&P 500 until 4:15 p.m. New York time, a quarter of an hour after the funds close,
and SKEW once a day after the close. A trade on it is possible from the next open, which is where
every return outcome begins.

Publication. Cboe calculated many of these indices backwards when it launched them: "Index and
benchmark values for dates or time periods prior to an index launch date, if any, are
calculated using a theoretical approach involving back-testing historical data in accordance
with the methodology in place on the launch date" (Cboe's index methodology documents). The
catalogue therefore records, beside each index's first day, the day publication began, read from
the "First Value Date / Launch Date" tables of those documents. Where Cboe gives only a month
or a year, the last day of it is recorded, and the note keeps Cboe's wording. Values before
that day were not seen by anyone at the time; they keep the same known date and can be used, and
`list_universe` says which they are. Cboe supplies the history "without responsibility
for accuracy".

The base address is the one Cboe's own pages redirect to. The engine's transport does not follow
redirects, so the address is a setting (`series.cboe.base_url` in config/data.yaml).
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import time
from datetime import date, datetime, timezone
from typing import Callable

import pandas as pd

from .. import series as series_rules
from ..cache import Cache
from ..storage import Storage
from ..util import gzip_bytes, sha256_hex
from .manifest import Manifest
from .massive import HttpTransport, TransportError, UrllibTransport

SOURCE = "cboe"
MANIFEST_KEY = "raw/manifests/series_cboe.json"
BASE_URL = "https://cdn-api.cboe.com/api/global/us_indices/daily_prices"
USER_AGENT = "research-engine/1"
UNIT = "index points (annualised volatility, in percent)"
GOVERNANCE = "https://cdn.cboe.com/resources/indices/governance/"
SPX_TERM = GOVERNANCE + "Volatility_Index_Methodology_Selected_SPX_Target_Expected_Volatility_Term_Indices.pdf"
BROAD = GOVERNANCE + "Volatility_Index_Methodology_Selected_Broad_Based_Index_Equity_and_ETF_Volatility_Indices.pdf"

# name: what it is, the day publication began (the last day of the month or year where Cboe gives
# no day), Cboe's own wording of the launch, the document it was read from, and the range outside
# which a value is reported by `research check-data`
INDICES = {
    "VIX": {
        "what": "Cboe Volatility Index: 30-day expected volatility of the S&P 500, from SPX options",
        "published_from": "2003-09-22", "launch": "September 22, 2003",
        "document": GOVERNANCE + "Volatility_Index_Methodology_Cboe_Volatility_Index.pdf", "plausible": [5, 150]},
    "VIX9D": {
        "what": "Cboe S&P 500 9-Day Volatility Index: 9-day expected volatility of the S&P 500",
        "published_from": "2013-10-31", "launch": "October 2013", "document": SPX_TERM, "plausible": [3, 200]},
    "VIX3M": {
        "what": "Cboe S&P 500 3-Month Volatility Index: 3-month expected volatility of the S&P 500",
        "published_from": "2013-10-31", "launch": "October 2013", "document": SPX_TERM, "plausible": [5, 150]},
    "VIX6M": {
        "what": "Cboe S&P 500 6-Month Volatility Index: 6-month expected volatility of the S&P 500",
        "published_from": "2013-11-30", "launch": "November 2013", "document": SPX_TERM, "plausible": [5, 150]},
    "VIX1Y": {
        "what": "Cboe S&P 500 1-Year Volatility Index: 1-year expected volatility of the S&P 500",
        "published_from": "2018-12-31", "launch": "2018", "document": SPX_TERM, "plausible": [5, 150]},
    "VIX1D": {
        "what": "Cboe 1-Day Volatility Index: 1-day expected volatility of the S&P 500",
        "published_from": "2023-04-24", "launch": "April 24, 2023",
        "document": GOVERNANCE + "Volatility_Index_Methodology_Cboe_1-Day_Volatility_Index.pdf", "plausible": [2, 200]},
    "VVIX": {
        "what": "Cboe VIX of VIX Index: 30-day expected volatility of the VIX, from VIX options",
        "published_from": "2014-02-01", "launch": "February 1, 2014", "document": BROAD, "plausible": [30, 300],
        "unit": "index points (annualised volatility of the VIX, in percent)"},
    "SKEW": {
        "what": "Cboe SKEW Index: the price of tail risk in S&P 500 options (100 means none; higher means "
                "out-of-the-money puts are dearer)",
        "published_from": "2011-12-31", "launch": "2011",
        "document": "https://cdn.cboe.com/resources/general/Cboe_SKEW_Index_Methodology_Proposal_2026.pdf",
        "plausible": [90, 200], "unit": "index points",
        "extra": "Cboe consulted in 2026 on a new methodology under which values before January 22, 2013 would no "
                 "longer be published; a later download may differ from an earlier one."},
    "VXN": {
        "what": "Cboe Nasdaq-100 Volatility Index: 30-day expected volatility of the Nasdaq-100",
        "published_from": "2001-01-31", "launch": "January 2001", "document": BROAD, "plausible": [5, 150]},
    "RVX": {
        "what": "Cboe Russell 2000 Volatility Index: 30-day expected volatility of the Russell 2000",
        "published_from": "2013-12-31", "launch": "2013", "document": BROAD, "plausible": [5, 150]},
    "OVX": {
        "what": "Cboe Crude Oil ETF Volatility Index: 30-day expected volatility of the USO fund",
        "published_from": "2008-12-31", "launch": "2008", "document": BROAD, "plausible": [5, 400]},
    "GVZ": {
        "what": "Cboe Gold ETF Volatility Index: 30-day expected volatility of the GLD fund",
        "published_from": "2008-12-31", "launch": "2008", "document": BROAD, "plausible": [5, 150]},
}
DEFAULT_INDICES = tuple(INDICES)
PRICE_HEADER = ["DATE", "OPEN", "HIGH", "LOW", "CLOSE"]


class CboeError(Exception):
    pass


class CboeClient:
    """One history file at a time, at least `min_interval` seconds apart; 429, 5xx and network
    errors are retried with backoff. No credentials are involved."""

    def __init__(self, transport: HttpTransport | None = None, base_url: str = BASE_URL, min_interval: float = 1.0,
                 max_attempts: int = 4, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic):
        self.transport = transport or UrllibTransport()
        self.base_url = base_url.rstrip("/")
        self.min_interval = max(float(min_interval), 0.0)
        self.max_attempts = max(int(max_attempts), 1)
        self._sleep, self._clock = sleep, clock
        self._last: float | None = None

    def url(self, name: str) -> str:
        return f"{self.base_url}/{check_index(name)}_History.csv"

    def history(self, name: str) -> bytes:
        """The history file of one index, checked to read as one."""
        delay, last = 2.0, "no attempt made"
        for attempt in range(self.max_attempts):
            if self._last is not None:
                wait = self.min_interval - (self._clock() - self._last)
                if wait > 0:
                    self._sleep(wait)
            self._last = self._clock()
            try:
                resp = self.transport.get(self.url(name), {"User-Agent": USER_AGENT, "Accept": "text/csv"})
            except TransportError as e:
                resp, last = None, f"network error ({e})"
            if resp is not None:
                if resp.status == 200:
                    parse_history(resp.body, name)
                    return resp.body
                if resp.status in (301, 302, 303, 307, 308):
                    raise CboeError(f"Cboe moved the history file of {name} (HTTP {resp.status}); set "
                                    "series.cboe.base_url in config/data.yaml to the address it now gives")
                if resp.status == 429 or resp.status >= 500:
                    last = f"HTTP {resp.status}"
                else:
                    raise CboeError(f"Cboe has no history file for {name} at this address (HTTP {resp.status})")
            if attempt < self.max_attempts - 1:
                self._sleep(delay)
                delay = min(delay * 2, 60.0)
        raise CboeError(f"giving up on {name} after {self.max_attempts} attempts: {last}")


def check_index(name: str) -> str:
    series_rules.check_name(name)
    if name not in INDICES:
        raise CboeError(f"{name!r} is not an index this engine knows; it knows {', '.join(INDICES)}")
    return name


def parse_history(body: bytes, name: str) -> list[tuple[date, float]]:
    """(day, closing value) for each row of a history file, in file order. A row whose value is
    not a number is left out. CboeError when the file is not a history file of this index."""
    try:
        rows = list(csv.reader(io.StringIO(body.decode("utf-8-sig"))))
    except (UnicodeDecodeError, csv.Error):
        raise CboeError(f"the history file of {name} is not text in columns") from None
    if not rows:
        raise CboeError(f"the history file of {name} is empty")
    header = [h.strip().upper() for h in rows[0]]
    if header == PRICE_HEADER:
        column = 4
    elif len(header) == 2 and header[0] == "DATE" and header[1] == name:
        column = 1
    else:
        raise CboeError(f"the history file of {name} has columns this engine does not know: {', '.join(header)[:80]}")
    out = []
    for row in rows[1:]:
        if not row or not any(cell.strip() for cell in row):
            continue
        try:
            day = datetime.strptime(row[0].strip(), "%m/%d/%Y").date()
        except (ValueError, IndexError):
            raise CboeError(f"the history file of {name} holds a row without a date: {','.join(row)[:60]}") from None
        try:
            value = float(row[column])
        except (ValueError, IndexError):
            continue
        if value == value and abs(value) != float("inf"):
            out.append((day, value))
    if not out:
        raise CboeError(f"the history file of {name} holds no values")
    return out


def raw_bytes(storage: Storage, key: str, sha256: str | None = None) -> bytes:
    return gzip.decompress(storage.get(key, sha256))


def latest_files(manifest: dict) -> list[tuple[str, dict]]:
    """(index, its latest download) for each index that has one."""
    return [(n, v["files"][-1]) for n, v in sorted((manifest.get("indices") or {}).items()) if v.get("files")]


def ingest_cboe(client: CboeClient, storage: Storage, cache: Cache, names: list[str], refresh: bool = False,
                today: date | None = None) -> dict:
    """Resumable and idempotent. An index is downloaded when it has no file yet, when its latest
    file was fetched before today, or with `refresh`. A download whose bytes are the same as the
    latest file's is not stored again; only the day it was checked is noted."""
    for name in names:
        check_index(name)
    today = today or datetime.now(timezone.utc).date()
    manifest = Manifest(storage, MANIFEST_KEY, {"source": SOURCE, "indices": {}})
    indices = manifest.data.setdefault("indices", {})
    summary = {"downloaded_files": 0, "unchanged": 0, "up_to_date": 0}
    error: Exception | None = None
    try:
        for name in names:
            slot = indices.setdefault(name, {"files": []})
            last = slot["files"][-1] if slot["files"] else None
            if last and not refresh and slot.get("checked_on", last["fetched_on"]) >= today.isoformat():
                summary["up_to_date"] += 1
                continue
            try:
                body = client.history(name)
                rows = parse_history(body, name)
                gz = gzip_bytes(body)
                sha = sha256_hex(gz)
                if last and last["sha256"] == sha:
                    summary["unchanged"] += 1
                elif same := next((f for f in reversed(slot["files"]) if f["sha256"] == sha), None):
                    slot["files"].append(dict(same, fetched_on=today.isoformat()))      # that file is the latest again
                    summary["unchanged"] += 1
                else:
                    key = f"raw/series/cboe/{name}/{today.isoformat()}.csv.gz"
                    if any(f["key"] == key for f in slot["files"]):
                        key = f"raw/series/cboe/{name}/{today.isoformat()}_{sha[:12]}.csv.gz"
                    cache.stage_and_upload(storage, key, gz)
                    slot["files"].append({"key": key, "sha256": sha, "rows": len(rows), "source": SOURCE,
                                          "from": min(d for d, _ in rows).isoformat(),
                                          "to": max(d for d, _ in rows).isoformat(), "fetched_on": today.isoformat()})
                    summary["downloaded_files"] += 1
                slot["checked_on"] = today.isoformat()
                manifest.save()
            except Exception as e:      # keep what other indices finished, then report
                error = error or e
    finally:
        manifest.save()
        cache.cleanup_staging()
    if error:
        raise error
    return summary


def inputs(storage: Storage) -> list[str]:
    """What the curated build reads, from the manifest alone: each latest file and its hash."""
    if not storage.exists(MANIFEST_KEY):
        return []
    return [f"{f['key']}:{f['sha256']}" for _, f in latest_files(json.loads(storage.get(MANIFEST_KEY)))]


def curated(storage: Storage) -> tuple[pd.DataFrame | None, dict[str, dict], list[str]]:
    """The rows of every downloaded index for `series_daily`, their catalogue entries, and what
    they were built from (for the build's fingerprint)."""
    if not storage.exists(MANIFEST_KEY):
        return None, {}, []
    frames, entries, inputs = [], {}, []
    for name, f in latest_files(json.loads(storage.get(MANIFEST_KEY))):
        if name not in INDICES:
            continue
        rows = parse_history(raw_bytes(storage, f["key"], f["sha256"]), name)
        inputs.append(f"{f['key']}:{f['sha256']}")
        seen, days, values = set(), [], []
        for day, value in rows:
            if day not in seen:                  # a day listed twice keeps its first row
                seen.add(day)
                days.append(day)
                values.append(value)
        frames.append(pd.DataFrame({"ticker": name, "date": days, "known_date": days, "value": values}))
        info = INDICES[name]
        note = f"Cboe gives the launch as {info['launch']}."
        if info.get("extra"):
            note += " " + info["extra"]
        entries[name] = series_rules.entry(info["what"], info.get("unit", UNIT), SOURCE, min(days), max(days),
                                           series_rules.SAME_DAY, info["published_from"], note)
        entries[name]["plausible"] = list(info["plausible"])
        entries[name]["document"] = info["document"]
    return (pd.concat(frames, ignore_index=True) if frames else None), entries, inputs
