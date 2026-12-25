"""EODHD: the HTTP client, and the raw zone its downloads share (eodhd_sample.py, eodhd_daily.py
and eodhd_intraday.py). Needs a plan with end-of-day and intraday data.

The key goes in the `api_token` query parameter, the only way EODHD takes it, so no address is
ever put in a message, and an answer that repeats the key is refused rather than stored.

Documentation used:
    limits and costs    https://eodhd.com/financial-apis/api-limits
    daily history       https://eodhd.com/financial-apis/api-for-historical-data-and-volumes
    splits              https://eodhd.com/financial-apis/api-splits-dividends
    one market day      https://eodhd.com/financial-apis/bulk-api-eod-splits-dividends
    renamed codes       https://eodhd.com/financial-apis/us-stock-symbol-rename-history-api
    symbol lists        https://eodhd.com/financial-apis/exchanges-api-list-of-tickers-and-trading-hours
    one-minute bars     https://eodhd.com/financial-apis/intraday-historical-data-api

Raw files, under raw/eodhd/:
    symbols/<active|delisted>-<fetched>.json.gz     the symbol lists, as received
    symbols/exchanges-<fetched>.json.gz             the list of exchanges, as received
    foreign_symbols/<exchange>-<active|delisted>-<fetched>.json.gz      the symbol lists of the others
    foreign_eod/<fetched>_<n>.json.gz               {code.exchange: the CSV as received, or null}: histories of
                                                    stocks elsewhere, only to compare with a US code's
    bulk/<day>_<fetched>.csv.gz                     the whole market on one December day, as received
    sample/members-<date>.json.gz                   {year: {"most_traded": [...], "smaller": [...]}}, every year so far
    daily/<day>_<fetched>.csv.gz                    the rows of the year's sample from the whole market on one day
    eod/<fetched>_<n>.json.gz, splits/...           {code: the CSV as received, or null when EODHD has none}
    intraday_1m/<ticker>/<from>_<to>.csv.gz         UTC days, as received
    manifest.json                                   every file with its sha256, and what was found empty

File dates are a fixed contract, which readers rely on:
    - The last ISO date in the name of an eod/, splits/, symbols/, daily/ or sample/members file is the UTC
      day it was fetched (for members: chosen). `_0002`, `_0003` and so on order files of one day.
    - Files are never rewritten. For current use a newer file for a code replaces the older one,
      which stays as evidence of what was seen before.
    - Every history has a split list for its code fetched on the same UTC day.
    - EODHD gives no date on which a split was published or corrected, so a first download cannot
      show which entries were late. Only a difference between two downloads can.
"""
from __future__ import annotations

import csv
import gzip
import http.client
import json
import re
import threading
import time
import urllib.parse
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from typing import Callable, Iterable, Iterator
from zoneinfo import ZoneInfo

from ..cache import Cache
from ..sessions import EXCHANGE_TZ
from ..storage import Storage
from ..util import gzip_bytes, sha256_hex
from .manifest import Manifest
from .massive import HttpTransport, TransportError, UrllibTransport

BASE_URL = "https://eodhd.com/api"
ROOT = "raw/eodhd"
MANIFEST_KEY = f"{ROOT}/manifest.json"
KEEP_CALLS = 1000            # calls of the day's allowance left unused by default
REQUESTS_A_MINUTE = 900      # EODHD allows 1,000
RECOUNT_AFTER = 5000         # calls between two looks at EODHD's own count, which other programs also raise
WORKERS = 5
MAX_FAILURES = 20           # requests given up on before a download stops
RECENT_DAYS = 3              # an empty answer this close to today may just mean "not published yet"


class EodhdError(Exception):
    pass


class EodhdAuthError(EodhdError):
    pass


class DailyLimitReached(EodhdError):
    pass


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class EodhdClient:
    """Safe to use from several threads. Every attempt is counted before it is made, because
    EODHD charges for failed requests too."""

    def __init__(self, api_key: str, transport: HttpTransport | None = None, base_url: str = BASE_URL,
                 keep_calls: int = KEEP_CALLS, max_attempts: int = 6, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic, now: Callable[[], datetime] | None = None):
        if not api_key:
            raise EodhdError("EODHD_API_KEY is not set")
        self._key = api_key
        self.transport = transport or UrllibTransport()
        self.base_url = base_url.rstrip("/")
        if urllib.parse.urlparse(self.base_url).scheme != "https":
            raise EodhdError("the EODHD address must begin with https://: the key travels in it")
        self.keep_calls, self.max_attempts = keep_calls, max_attempts
        self._sleep, self._clock, self._now = sleep, clock, now or _utc_now
        self._count_lock, self._pace_lock = threading.Lock(), threading.Lock()
        self._next_start = 0.0
        self._day: str | None = None
        self._used = self._limit = self._since_recount = 0
        self.calls = 0       # charged to this client

    def today(self) -> date:
        """The UTC date: EODHD's day of calls begins at midnight UTC."""
        return self._now().date()

    def exchange_day(self) -> date:
        """The date in New York."""
        return self._now().astimezone(ZoneInfo(EXCHANGE_TZ)).date()

    def get(self, path: str, what: str, cost: int, **params) -> bytes | None:
        """The body of a 200 answer; None when EODHD has nothing for the request (404)."""
        body = self._get(path, what, cost, params)
        if body is not None and self._key.encode() in body:
            raise EodhdError(f"EODHD's answer for {what} repeats the API key: not stored")
        return body

    def _get(self, path: str, what: str, cost: int, params: dict) -> bytes | None:
        url = f"{self.base_url}/{urllib.parse.quote(path)}?" + urllib.parse.urlencode({"api_token": self._key, **params})
        delay, last = 1.0, "no attempt made"
        for attempt in range(self.max_attempts):
            if cost:
                self._charge(cost)
            self._pace()
            try:
                resp = self.transport.get(url, {"User-Agent": "research-engine/1"})
            except (TransportError, http.client.HTTPException) as e:
                resp, last = None, f"network error ({e if isinstance(e, TransportError) else type(e).__name__})"
            if resp is not None:
                if resp.status == 200:
                    return resp.body
                if resp.status == 404:
                    return None
                if resp.status == 402:
                    raise DailyLimitReached("EODHD says the day's calls are used up")
                if resp.status in (401, 403):
                    raise EodhdAuthError(f"EODHD refused the request for {what} (HTTP {resp.status}): check "
                                         "EODHD_API_KEY and that your plan includes this data")
                if resp.status != 429 and resp.status < 500:
                    raise EodhdError(f"unexpected HTTP {resp.status} from EODHD for {what}")
                last = f"HTTP {resp.status}"
                wait = resp.headers.get("Retry-After") or resp.headers.get("retry-after") or ""
                if wait.isdigit():
                    delay = max(delay, min(float(wait), 60.0))
            if attempt < self.max_attempts - 1:
                self._sleep(delay)
                delay = min(delay * 2, 60.0)
        raise EodhdError(f"giving up on {what} after {self.max_attempts} attempts: {last}")

    def _charge(self, cost: int) -> None:
        with self._count_lock:
            if self._day != self.today().isoformat() or self._since_recount >= RECOUNT_AFTER:
                self._recount()
            if self._used + cost > self._limit - self.keep_calls:
                raise DailyLimitReached(f"{self._used} of the day's {self._limit} EODHD calls are used, "
                                        f"and {self.keep_calls} are kept back")
            self._used += cost
            self._since_recount += cost
            self.calls += cost

    def _recount(self) -> None:
        today = self.today().isoformat()
        try:
            doc = json.loads(self._get("user", "the day's count of calls", 0, {"fmt": "json"}) or b"")
            # The counter is only set back by the first request of a day.
            used = int(doc["apiRequests"]) if doc["apiRequestsDate"] == today else 0
            self._limit = int(doc["dailyRateLimit"])
        except (ValueError, KeyError, TypeError):
            raise EodhdError("EODHD's answer about the day's count of calls could not be read") from None
        self._used = max(self._used, used) if self._day == today else used
        self._day, self._since_recount = today, 0

    def _pace(self) -> None:
        with self._pace_lock:
            now = self._clock()
            start = max(now, self._next_start)
            self._next_start = start + 60.0 / REQUESTS_A_MINUTE
        if start > now:
            self._sleep(start - now)


def rows(text: str) -> Iterator[dict[str, str]]:
    """The rows of one of EODHD's CSV answers, with lower-case names; none for an empty answer."""
    lines = csv.reader(text.splitlines())
    header = [name.strip().lower() for name in next(lines, [])]
    for line in lines:
        if len(line) == len(header):
            yield dict(zip(header, line))


def check_csv(body: bytes, column: str, what: str) -> str:
    """The answer as text. EODHD can send an empty body or `[]` when it has no rows."""
    text = body.decode("utf-8", errors="replace")
    if text.strip() not in ("", "[]") and column not in text.split("\n", 1)[0].strip().lower().split(","):
        raise EodhdError(f"EODHD's answer for {what} is not the CSV file expected")
    return text


def run_all(fn: Callable, items: Iterable) -> tuple[dict, dict, Exception | None]:
    """({item: result}, {item: error}, what stopped the work early or None). A failed request does
    not stop the others; the day's limit, a refused key, too many failures or any other error does."""
    done, failed, fatal = {}, {}, []

    def one(item) -> None:
        if fatal:
            return
        try:
            done[item] = fn(item)
        except (DailyLimitReached, EodhdAuthError) as e:
            fatal.append(e)
        except EodhdError as e:
            failed[item] = e
            if len(failed) > MAX_FAILURES:
                fatal.append(EodhdError(f"more than {MAX_FAILURES} requests failed, the last with: {e}"))
        except Exception as e:
            fatal.append(e)

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        list(pool.map(one, items))
    return done, failed, fatal[0] if fatal else None


class RawZone:
    """The files under raw/eodhd/ and their manifest. Files a killed run uploaded without saving
    the manifest are taken up again from what they hold."""

    def __init__(self, storage: Storage, cache: Cache, today: Callable[[], date]):
        self.storage, self.cache, self.today = storage, cache, today
        self.manifest = Manifest(storage, MANIFEST_KEY, {"files": {}, "closed_days": [], "empty_intraday": {}, "sample": {}})
        self.files: dict[str, dict] = self.manifest.data["files"]
        self.downloaded = 0
        self._lock = threading.Lock()
        self._occupied = set(storage.list(ROOT))
        for key in sorted(self._occupied - self.files.keys() - {MANIFEST_KEY}):
            try:
                gz = storage.get(key)
                self.files[key] = self._entry(key, gzip.decompress(gz), sha256_hex(gz))
            except (OSError, EOFError, zlib.error, ValueError, AttributeError):
                continue     # unreadable: it keeps its name, and its contents are downloaded again

    @staticmethod
    def _entry(key: str, body: bytes, sha: str) -> dict:
        entry: dict = {"sha256": sha}
        if key.startswith((f"{ROOT}/eod/", f"{ROOT}/splits/", f"{ROOT}/foreign_eod/")):
            texts = json.loads(body)
            entry |= {"codes": sorted(texts), "missing": sorted(c for c, text in texts.items() if text is None)}
        return entry

    def keys(self, prefix: str) -> list[str]:
        return sorted(k for k in self.files if k.startswith(f"{ROOT}/{prefix}"))

    def read(self, key: str) -> str:
        return gzip.decompress(self.storage.get(key)).decode("utf-8", errors="replace")

    def write(self, stem: str, suffix: str, body: bytes) -> str:
        """Store a new file. A name already taken gets a number, which sorts after it."""
        with self._lock:
            key, n = f"{ROOT}/{stem}{suffix}", 1
            while key in self._occupied:
                n += 1
                key = f"{ROOT}/{stem}_{n:04d}{suffix}"
            self._occupied.add(key)
        gz = gzip_bytes(body)
        self.cache.stage_and_upload(self.storage, key, gz)
        entry = self._entry(key, body, sha256_hex(gz))
        with self._lock:
            self.files[key] = entry
            self.downloaded += 1
        return key

    def save(self) -> None:
        self.manifest.save()
        self.cache.cleanup_staging()

    def latest(self, kind: str) -> dict[str, str]:
        """{code: the latest file that holds it} for `eod`, `splits` or `foreign_eod`."""
        return {code: key for key in self.keys(f"{kind}/") for code in self.files[key]["codes"]}

    def texts(self, kind: str, codes: Iterable[str]) -> Iterator[tuple[str, str | None]]:
        """(code, CSV or None) for those of the codes that were fetched, reading each file once."""
        latest, by_file = self.latest(kind), {}
        for code in codes:
            if code in latest:
                by_file.setdefault(latest[code], []).append(code)
        for key, wanted in by_file.items():
            texts = json.loads(self.read(key))
            for code in wanted:
                yield code, texts[code]


def fetched_on(key: str) -> str:
    """The day a file was fetched: the last date in its name (not for intraday files)."""
    return re.findall(r"\d{4}-\d\d-\d\d", key)[-1]
