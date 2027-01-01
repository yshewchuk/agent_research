"""Daily interest rates from the US Treasury's public files, into the raw zone.

Two curves, one CSV file a year for each, no credentials: the par yield curve (from 1990) and the
par real yield curve of inflation-protected securities (from 2003). A file has a row per day,
newest first, dates month/day/year, and a column per maturity in percent. Which columns there are
changes over the years, so they are read by their header, and a header this engine does not know
is an error. The file is the raw file, unmodified apart from gzip. Raw files are never rewritten:
a download whose bytes are new is a new dated file.

Known date. "Yield curve rates are usually available at Treasury's interest rate website by 6:00 PM
Eastern Time each trading day, but may be delayed due to system problems or other issues"
(METHODOLOGY below). That is after the funds close, so a day's rates are known from the next session
of the stock exchange. The bond market keeps other holidays: rates of a day the exchange is closed
are known at its next session too, and a session without rates has no row.

Gaps. A blank cell is a rate that was not published, and gives no row. Nothing is filled in.

Corrections. The Treasury's pages do not say whether or how a published rate is corrected. A
day's rates are read from the first stored file that holds the day, as first released; what a
later file says about that day is kept in the raw zone and not used. History downloaded years
afterwards is as the Treasury shows it then.
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import math
import time
from bisect import bisect_right
from datetime import date, datetime, timedelta, timezone
from typing import Callable

import pandas as pd

from .. import series as series_rules
from ..cache import Cache
from ..storage import Storage
from ..util import gzip_bytes, sha256_hex
from .events import sessions_between
from .manifest import Manifest
from .massive import HttpTransport, TransportError, UrllibTransport

SOURCE = "treasury"
MANIFEST_KEY = "raw/manifests/series_treasury.json"
BASE_URL = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
            "daily-treasury-rates.csv")
METHODOLOGY = ("https://home.treasury.gov/policy-issues/financing-the-government/interest-rate-statistics/"
               "treasury-yield-curve-methodology")
USER_AGENT = "research-engine/1"
UNIT = "percent a year"
KNOWN = "the next session: the Treasury usually publishes a day's rates by 6:00 p.m. New York time, after the close"
METHOD_NOTE = ("On December 6, 2021 the Treasury changed its method from a quasi-cubic Hermite spline to a monotone "
               "convex one; it marks a series break there, and earlier rates \"remain official\". Its pages "
               "say nothing about corrected values; a day keeps the rate of the first file downloaded that holds it.")

# curve: the file's type, its first year, the day publication began where the Treasury gives one,
# what it is, the range outside which `research check-data` reports a value, and its columns
CURVES = {
    "nominal": {
        "type": "daily_treasury_yield_curve", "first_year": 1990, "published_from": None,
        "what": "US Treasury par yield at a constant maturity of", "plausible": [0, 15],
        "columns": {"1 Mo": "UST.1M", "1.5 Month": "UST.1.5M", "2 Mo": "UST.2M", "3 Mo": "UST.3M", "4 Mo": "UST.4M",
                    "6 Mo": "UST.6M", "1 Yr": "UST.1Y", "2 Yr": "UST.2Y", "3 Yr": "UST.3Y", "5 Yr": "UST.5Y",
                    "7 Yr": "UST.7Y", "10 Yr": "UST.10Y", "20 Yr": "UST.20Y", "30 Yr": "UST.30Y"}},
    "real": {
        "type": "daily_treasury_real_yield_curve", "first_year": 2003, "published_from": "2004-01-02",
        "what": "US Treasury par real yield (inflation-protected securities) at a constant maturity of",
        "plausible": [-5, 10],
        "columns": {"5 YR": "TIPS.5Y", "7 YR": "TIPS.7Y", "10 YR": "TIPS.10Y", "20 YR": "TIPS.20Y",
                    "30 YR": "TIPS.30Y"}},
}
# what the Treasury says about one maturity
NOTES = {
    "UST.1.5M": "Begun on February 18, 2025, with the first 6-week benchmark bill.",
    "UST.2M": "Begun on October 16, 2018, with the first 8-week bill.",
    "UST.4M": "Begun on October 19, 2022, with the first 17-week benchmark bill.",
    "UST.20Y": "Not published from 1987 to September 30, 1993.",
    "UST.30Y": "Discontinued on February 18, 2002 and reintroduced on February 9, 2006: no values between.",
}


class TreasuryError(Exception):
    pass


class NoRates(TreasuryError):
    """The Treasury has no file, or a file without rows, for a year."""


class TreasuryClient:
    """One file at a time, at least `min_interval` seconds apart; 429, 5xx and network errors are
    retried with backoff. No credentials are involved."""

    def __init__(self, transport: HttpTransport | None = None, base_url: str = BASE_URL, min_interval: float = 1.0,
                 max_attempts: int = 4, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic):
        self.transport = transport or UrllibTransport()
        self.base_url = base_url.rstrip("/")
        self.min_interval = max(float(min_interval), 0.0)
        self.max_attempts = max(int(max_attempts), 1)
        self._sleep, self._clock = sleep, clock
        self._last: float | None = None

    def url(self, curve: str, year: int) -> str:
        return (f"{self.base_url}/{year}/all?type={CURVES[curve]['type']}&field_tdr_date_value={year}"
                "&page&_format=csv")

    def rates(self, curve: str, year: int) -> bytes:
        """The file of one curve and year, as received."""
        what, delay, last = f"{curve} rates of {year}", 2.0, "no attempt made"
        for attempt in range(self.max_attempts):
            if self._last is not None:
                wait = self.min_interval - (self._clock() - self._last)
                if wait > 0:
                    self._sleep(wait)
            self._last = self._clock()
            try:
                resp = self.transport.get(self.url(curve, year), {"User-Agent": USER_AGENT, "Accept": "text/csv"})
            except TransportError as e:
                resp, last = None, f"network error ({e})"
            if resp is not None:
                if resp.status == 200:
                    return resp.body
                if resp.status in (301, 302, 303, 307, 308):
                    raise TreasuryError(f"the Treasury moved the {what} (HTTP {resp.status}); set "
                                        "series.treasury.base_url in config/data.yaml to the address it now gives")
                if resp.status == 404:
                    raise NoRates(f"the Treasury has no file for the {what} at this address (HTTP 404)")
                if resp.status != 429 and resp.status < 500:
                    raise TreasuryError(f"the Treasury refused the {what} (HTTP {resp.status})")
                last = f"HTTP {resp.status}"
            if attempt < self.max_attempts - 1:
                self._sleep(delay)
                delay = min(delay * 2, 60.0)
        raise TreasuryError(f"giving up on the {what} after {self.max_attempts} attempts: {last}")


def parse_rates(body: bytes, curve: str, year: int) -> dict[date, dict[str, float]]:
    """{day: {series: rate}} of one file. A blank cell is left out; anything else that is not
    understood is a TreasuryError."""
    what, columns = f"the file of {curve} rates of {year}", CURVES[curve]["columns"]
    try:
        rows = [r for r in csv.reader(io.StringIO(body.decode("utf-8-sig"))) if any(c.strip() for c in r)]
    except (UnicodeDecodeError, csv.Error):
        raise TreasuryError(f"{what} is not text in columns") from None
    if not rows:
        raise NoRates(f"{what} is empty")
    header = [h.strip() for h in rows[0]]
    if header[0] != "Date":
        raise TreasuryError(f"{what} is not a table of rates: it begins with {rows[0][0][:60]!r}")
    if unknown := [h for h in header[1:] if h not in columns]:
        raise TreasuryError(f"{what} has columns this engine does not know: {', '.join(unknown)[:80]}")
    if len(set(header)) != len(header):
        raise TreasuryError(f"{what} has two columns of the same name")
    out: dict[date, dict[str, float]] = {}
    for row in rows[1:]:
        try:
            day = datetime.strptime(row[0].strip(), "%m/%d/%Y").date()
            values = {columns[h]: float(c) for h, c in zip(header[1:], row[1:], strict=True) if c.strip()}
        except ValueError:
            raise TreasuryError(f"{what} holds a row this engine cannot read: {','.join(row)[:80]}") from None
        if day.year != year or day in out or not all(map(math.isfinite, values.values())):
            raise TreasuryError(f"{what} holds a day of another year, a day twice or a value that is not a number: "
                                f"{','.join(row)[:80]}")
        out[day] = values
    if not any(out.values()):
        raise NoRates(f"{what} holds no rates")
    return out


def rate_day(session: date) -> date:
    """Latest rates due for an evening update on a stock exchange session.

    The two regular extra bond holidays are Columbus Day and Veterans Day. A Sunday
    Veterans Day closes Monday, a Saturday one leaves Friday open (SIFMA holiday schedule).
    """
    monday = session.weekday() == 0
    columbus = session.month == 10 and monday and 8 <= session.day <= 14
    veterans = session.month == 11 and (session.day == 11 or (monday and session.day == 12))
    if columbus or veterans:
        return sessions_between(session - timedelta(days=7), session - timedelta(days=1))[-1]
    return session


def ingest_treasury(client: TreasuryClient, storage: Storage, cache: Cache, refresh: bool = False,
                    today: date | None = None, *, curves: tuple[str, ...] | None = None,
                    through: date | None = None) -> dict:
    """Resumable and idempotent. A year is downloaded at most once a day, until it has been checked
    after the January that follows it; `refresh` downloads every year again. A file whose bytes are
    already stored is not stored again. In the first week of January the new year may have no file yet.
    A daily run asks for selected curves through a specific publication day. Retry a short
    final year even on the same UTC day, without forcing a refresh of the whole history."""
    today = today or datetime.now(timezone.utc).date()
    last_year = (through or today).year
    selected = tuple(CURVES) if curves is None else curves
    manifest = Manifest(storage, MANIFEST_KEY, {"source": SOURCE, "curves": {}})
    summary = {"downloaded_files": 0, "unchanged": 0, "up_to_date": 0}
    error: Exception | None = None
    try:
        for curve, year in ((c, y) for c in selected for y in range(CURVES[c]["first_year"], last_year + 1)):
            slot = manifest.data["curves"].setdefault(curve, {}).setdefault(str(year), {"files": []})
            settled = min(today, date(year + 1, 2, 1)).isoformat()
            current = slot.get("checked_on", "") >= settled
            if through and year == last_year:
                current = any(f["to"] >= through.isoformat() for f in slot["files"])
            if not refresh and current:
                summary["up_to_date"] += 1
                continue
            try:
                body = client.rates(curve, year)
                days = parse_rates(body, curve, year)
                gz = gzip_bytes(body)
                sha = sha256_hex(gz)
                if any(f["sha256"] == sha for f in slot["files"]):
                    summary["unchanged"] += 1
                else:
                    key = f"raw/series/treasury/{curve}/{year}/{today.isoformat()}.csv.gz"
                    if any(f["key"] == key for f in slot["files"]):
                        key = key.replace(".csv.gz", f"_{sha[:12]}.csv.gz")
                    cache.stage_and_upload(storage, key, gz)
                    slot["files"].append({"key": key, "sha256": sha, "rows": len(days), "source": SOURCE,
                                          "from": min(days).isoformat(), "to": max(days).isoformat(),
                                          "fetched_on": today.isoformat()})
                    summary["downloaded_files"] += 1
                slot["checked_on"] = today.isoformat()
                manifest.save()
            except NoRates as e:
                if slot["files"] or today > date(year, 1, 7):
                    error = error or e
            except Exception as e:      # keep what other years finished, then report
                error = error or e
    finally:
        manifest.save()
        cache.cleanup_staging()
    if error:
        raise error
    return summary


def _files(storage: Storage) -> list[tuple[str, int, dict]]:
    """(curve, year, file) for every stored file, the oldest download of a year first."""
    if not storage.exists(MANIFEST_KEY):
        return []
    curves = json.loads(storage.get(MANIFEST_KEY))["curves"]
    return [(c, int(y), f) for c in sorted(curves) for y in sorted(curves[c]) for f in curves[c][y]["files"]]


def inputs(storage: Storage) -> list[str]:
    """What the curated build reads, from the manifest alone: each file and its hash."""
    return [f"{f['key']}:{f['sha256']}" for _, _, f in _files(storage)]


def curated(storage: Storage) -> tuple[pd.DataFrame | None, dict[str, dict], list[str]]:
    """The rows of every maturity for `series_daily`, their catalogue entries, and what they were
    built from (for the build's fingerprint)."""
    first: dict[str, dict[date, dict[str, float]]] = {}
    for curve, year, f in _files(storage):
        days = first.setdefault(curve, {})
        for day, values in parse_rates(gzip.decompress(storage.get(f["key"], f["sha256"])), curve, year).items():
            days.setdefault(day, values)                     # as first released
    if not first:
        return None, {}, []
    all_days = sorted(d for days in first.values() for d in days)
    sessions = sessions_between(all_days[0], all_days[-1] + timedelta(days=14))
    rows = [(name, day, sessions[bisect_right(sessions, day)], value)
            for days in first.values() for day, values in sorted(days.items()) for name, value in values.items()]
    frame = pd.DataFrame(rows, columns=["ticker", "date", "known_date", "value"])
    span = frame.groupby("ticker")["date"].agg(["min", "max"])
    entries = {}
    for info in CURVES.values():
        for header, name in info["columns"].items():
            if name not in span.index:
                continue
            number, unit = header.split()
            maturity = f"{number} {'month' if unit.startswith('Mo') else 'year'}{'' if number == '1' else 's'}"
            note = " ".join(filter(None, (NOTES.get(name), METHOD_NOTE)))
            entries[name] = series_rules.entry(f"{info['what']} {maturity}", UNIT, SOURCE, span.loc[name, "min"],
                                               span.loc[name, "max"], KNOWN, info["published_from"], note)
            entries[name]["plausible"] = list(info["plausible"])
            entries[name]["document"] = METHODOLOGY
    return frame, entries, inputs(storage)
