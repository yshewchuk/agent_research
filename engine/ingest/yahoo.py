"""Daily bars, splits and dividends from Yahoo Finance, into the raw zone.

Yahoo is unofficial: no licence, no service promise, and the endpoint can change without
notice. It is here for personal research on funds' long history (back to each fund's launch),
which the Massive plan does not cover.

One request per fund: Yahoo's chart endpoint (the one the `yfinance` library reads) returns the
fund's whole daily history, its splits and its dividends in one JSON document. That document is
the raw file, unmodified, so the conversion below can be corrected and the curated zone rebuilt
without downloading again.

What Yahoo's numbers mean, and how they are turned into prices as traded
-------------------------------------------------------------------------
Yahoo's open, high, low and close are adjusted for every split up to the moment of the request
(not for dividends: that is its separate `adjclose`, which is not used). Its volume and its
dividend amounts are adjusted for splits the same way. Each split is reported with a numerator
and a denominator: "4:1" (numerator 4) is a forward split, after which a share is worth a
quarter; "1:5" (numerator 1, denominator 5) is a reverse split, common in inverse and leveraged
funds. For a bar or dividend on day d,

    factor(d)       = product of numerator / denominator over the splits executed after d
    price as traded = Yahoo's price  * factor(d)
    volume traded   = Yahoo's volume / factor(d)
    cash per share  = Yahoo's amount * factor(d)

A split executed on d itself is already in d's own prices, so it is not in factor(d). The splits
become curated split rows as Massive reports them (split_from = denominator, split_to =
numerator), and the curated build applies them exactly as it does for Massive.

Because the adjustment covers every split up to the request, while the response lists only the
splits between its first and last requested day, each request asks for the history through the
day after tomorrow; bars after the `--to` day are dropped when the curated zone is built.

Yahoo sends its prices as single-precision numbers (70.44999694824219 for 70.45); prices and
amounts are rounded to 7 significant digits after the factor is applied, which keeps
pre-decimal fractions such as 43.96875 exact. Volume is rounded to whole shares. For a fund with
large reverse splits after a day, Yahoo's volume for that day has been divided by the factor and
rounded, so the volume traded cannot be recovered closely (it may even be 0); its prices can.
"""
from __future__ import annotations

import gzip
import json
import math
import time
import urllib.parse
import zlib
from datetime import date, datetime, timedelta, timezone
from typing import Callable
from zoneinfo import ZoneInfo

import pandas as pd

from ..cache import Cache
from ..storage import Storage
from ..util import check_ticker, gzip_bytes, sha256_hex
from .manifest import Manifest
from .massive import HttpTransport, TransportError, UrllibTransport

SOURCE = "yahoo"
KIND = "yahoo_chart"
MANIFEST_KEY = "raw/manifests/funds_yahoo.json"
BASE_URL = "https://query2.finance.yahoo.com"
USER_AGENT = "Mozilla/5.0"     # Yahoo refuses some clients that do not look like a browser
SIGNIFICANT_DIGITS = 7
DEFAULT_TZ = "America/New_York"


class YahooError(Exception):
    pass


def _epoch(d: date) -> int:
    return int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp())


class YahooClient:
    """One chart request at a time, at least `min_interval` seconds apart; 429, 5xx and network
    errors are retried with backoff. No credentials are involved."""

    def __init__(self, transport: HttpTransport | None = None, base_url: str = BASE_URL,
                 min_interval: float = 1.0, max_attempts: int = 5,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic):
        self.transport = transport or UrllibTransport()
        self.base_url = base_url.rstrip("/")
        self.min_interval = max(float(min_interval), 0.0)
        self.max_attempts = max(int(max_attempts), 1)
        self._sleep = sleep
        self._clock = clock
        self._last: float | None = None

    def url(self, ticker: str, start: date, until: date) -> str:
        q = urllib.parse.urlencode({"period1": _epoch(start), "period2": _epoch(until), "interval": "1d",
                                    "events": "div,splits", "includeAdjustedClose": "true"})
        return f"{self.base_url}/v8/finance/chart/{urllib.parse.quote(ticker)}?{q}"

    def _pace(self) -> None:
        if self._last is not None:
            wait = self.min_interval - (self._clock() - self._last)
            if wait > 0:
                self._sleep(wait)
        self._last = self._clock()

    def get(self, url: str) -> bytes:
        headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
        delay, last = 2.0, "no attempt made"
        for attempt in range(self.max_attempts):
            self._pace()
            try:
                resp = self.transport.get(url, headers)
            except TransportError as e:
                resp, last = None, f"network error ({e})"
            if resp is not None:
                if resp.status == 200:
                    return resp.body
                if resp.status == 404:
                    return resp.body or b"{}"      # an unknown symbol: the body says so
                if resp.status == 429 or resp.status >= 500:
                    last = f"HTTP {resp.status}"
                else:
                    raise YahooError(f"unexpected HTTP {resp.status} from Yahoo")
            if attempt < self.max_attempts - 1:
                self._sleep(delay)
                delay = min(delay * 2, 60.0)
        raise YahooError(f"giving up after {self.max_attempts} attempts: {last}")

    def chart(self, ticker: str, start: date, until: date) -> dict:
        """The chart document for one fund, from `start` to `until`, checked to be usable."""
        body = self.get(self.url(ticker, start, until))
        try:
            doc = json.loads(body)
        except ValueError as e:
            raise YahooError(f"Yahoo's answer for {ticker} was not valid JSON") from e
        check_chart(doc, ticker)
        return doc


def check_chart(doc: dict, ticker: str) -> dict:
    """The one result of a chart document; YahooError when there is none or it is another symbol's."""
    chart = doc.get("chart") if isinstance(doc, dict) else None
    if not isinstance(chart, dict):
        raise YahooError(f"Yahoo's answer for {ticker} is not a chart document")
    err = chart.get("error")
    if err:
        desc = err.get("description") if isinstance(err, dict) else err
        raise YahooError(f"Yahoo has no data for {ticker}: {str(desc)[:200]}")
    results = chart.get("result") or []
    if len(results) != 1 or not isinstance(results[0], dict):
        raise YahooError(f"Yahoo's answer for {ticker} does not hold exactly one result")
    symbol = (results[0].get("meta") or {}).get("symbol")
    if symbol and str(symbol).upper() != ticker.upper():
        raise YahooError(f"Yahoo answered for {symbol}, not {ticker}")
    return results[0]


# ---------- conversion to prices as traded ----------

def _sig(x: float, digits: int = SIGNIFICANT_DIGITS) -> float:
    if x is None or not math.isfinite(x) or x == 0:
        return x
    return round(x, digits - 1 - int(math.floor(math.log10(abs(x)))))


def _zone(meta: dict):
    try:
        return ZoneInfo(str(meta.get("exchangeTimezoneName") or DEFAULT_TZ))
    except Exception:  # an unknown zone name: Yahoo's funds here all trade in New York
        return ZoneInfo(DEFAULT_TZ)


def _day(ts, tz) -> date:
    return datetime.fromtimestamp(int(ts), timezone.utc).astimezone(tz).date()


def _num(values, i):
    try:
        v = values[i]
    except (IndexError, TypeError):
        return None
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def chart_frames(doc: dict, ticker: str, through: date | None = None
                 ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(bars, splits, dividends) in the curated schema, prices as traded, from one chart document.
    Bars after `through` are left out; splits and dividends are all kept, as Massive's reference
    data is. Bars without a positive close are left out; a day reported twice keeps its first bar."""
    from ..curated import empty_frame

    res = check_chart(doc, ticker)
    meta = res.get("meta") or {}
    tz = _zone(meta)
    events = res.get("events") or {}

    splits = []
    for stamp, e in (events.get("splits") or {}).items():
        num, den = e.get("numerator"), e.get("denominator")
        if isinstance(num, (int, float)) and isinstance(den, (int, float)) and num > 0 and den > 0:
            splits.append((_day(e.get("date", stamp), tz), float(num), float(den)))
    splits.sort()

    def factor(d: date) -> float:
        f = 1.0
        for sd, num, den in splits:
            if sd > d:
                f *= num / den
        return f

    stamps = res.get("timestamp") or []
    q = ((res.get("indicators") or {}).get("quote") or [{}])[0] or {}
    rows, seen = [], set()
    for i, ts in enumerate(stamps):
        d = _day(ts, tz)
        if d in seen or (through is not None and d > through):
            continue
        close = _num(q.get("close"), i)
        if close is None or close <= 0:
            continue
        seen.add(d)
        f = factor(d)
        vol = _num(q.get("volume"), i)
        row = {"ticker": ticker, "date": d, "known_date": d}
        for name in ("open", "high", "low", "close"):
            v = _num(q.get(name), i)
            row[name] = _sig(v * f) if v is not None else float("nan")
        row["volume"] = float(round(vol / f)) if vol is not None else float("nan")
        row["vwap"] = float("nan")            # Yahoo has none
        row["trades"] = None
        rows.append(row)
    bars = pd.DataFrame(rows) if rows else empty_frame("bars_daily")
    if rows:
        bars["trades"] = bars["trades"].astype("Int64")

    split_rows = [{"ticker": ticker, "known_date": d, "split_from": den, "split_to": num} for d, num, den in splits]
    split_frame = pd.DataFrame(split_rows) if split_rows else empty_frame("splits")

    currency = meta.get("currency")
    div_rows = []
    for stamp, e in (events.get("dividends") or {}).items():
        amount = e.get("amount")
        if not isinstance(amount, (int, float)) or isinstance(amount, bool):
            continue
        d = _day(e.get("date", stamp), tz)
        div_rows.append({"ticker": ticker, "known_date": d, "cash_amount": _sig(float(amount) * factor(d)),
                         "currency": currency, "dividend_type": None, "frequency": None})
    if div_rows:
        divs = pd.DataFrame(div_rows).sort_values("known_date", kind="mergesort").reset_index(drop=True)
        divs["frequency"] = divs["frequency"].astype("Int64")
    else:
        divs = empty_frame("dividends")
    return bars, split_frame, divs


# ---------- ingestion ----------

def envelope(ticker: str, request: dict, doc: dict) -> bytes:
    """Raw file content: Yahoo's chart document, unmodified, with its source and what was asked."""
    return json.dumps({"source": SOURCE, "ticker": ticker, "kind": KIND, "request": request, "pages": [doc]},
                      sort_keys=True).encode()


def raw_document(storage: Storage, key: str, sha256: str | None = None) -> dict:
    return json.loads(gzip.decompress(storage.get(key, sha256)))["pages"][0]


def count_bars(doc: dict) -> int:
    try:
        return len(doc["chart"]["result"][0].get("timestamp") or [])
    except (KeyError, IndexError, TypeError, AttributeError):
        return 0


def _recover(storage: Storage, key: str) -> tuple[str, int] | None:
    """An already-uploaded raw file (a run that died before saving its manifest): (sha256, rows)."""
    if not storage.exists(key):
        return None
    gz = storage.get(key)
    try:
        obj = json.loads(gzip.decompress(gz))
        if obj.get("source") != SOURCE:
            return None
        return sha256_hex(gz), count_bars(obj["pages"][0])
    except (OSError, EOFError, zlib.error, ValueError, KeyError, TypeError, IndexError, AttributeError):
        return None


def latest_files(manifest: dict) -> list[tuple[str, dict]]:
    """(ticker, the file the curated build uses) for each fund: its latest download (files are
    listed in download order), which holds the fund's whole history from that file's `from` day
    to its `to` day. A download is only made when it covers more than the one before it (an
    earlier start, a later end) or is a refresh, so the latest is never the shorter."""
    return [(t, v["files"][-1]) for t, v in sorted((manifest.get("funds") or {}).items()) if v.get("files")]


def _has_bar(storage: Storage, key: str, ticker: str, end: date) -> bool:
    """The manifest's 'to' is the requested date. Check what the build can actually use."""
    bars, _, _ = chart_frames(raw_document(storage, key), ticker, through=end)
    return bool((bars["date"] == end).any())


def ingest_yahoo_funds(
    client: YahooClient,
    storage: Storage,
    cache: Cache,
    tickers: list[str],
    history_start: date,
    end: date,
    refresh: bool = False,
    today: date | None = None,
    *,
    retry_short: bool = False,
) -> dict:
    """Resumable and idempotent. A fund is downloaded (its whole history, in one request) when it
    has no file yet, when its latest file ends before `end` or starts after `history_start`, or
    with `refresh`; otherwise it is left alone. A new download never covers less than the latest
    one: it starts at the earlier of history_start and that file's start, and ends at the later
    of `end` and that file's end. Raw files are never rewritten: each download is a new file,
    listed after the others, and the curated build reads each fund's latest one.
    Funds are fetched one after another, politely spaced by the client.
    With retry_short, end is a known session. Retry a chart missing that bar even on the
    same UTC day, when the morning retry otherwise sees the evening's request as complete."""
    for t in tickers:
        check_ticker(t)
    if end < history_start:
        raise ValueError(f"the last day {end} is before history_start {history_start}")
    today = today or datetime.now(timezone.utc).date()
    manifest = Manifest(storage, MANIFEST_KEY, {"source": SOURCE, "funds": {}})
    manifest.data.setdefault("source", SOURCE)
    funds = manifest.data.setdefault("funds", {})
    summary = {"downloaded_files": 0, "up_to_date": 0}
    until = today + timedelta(days=2)    # every split up to now is in the prices, so ask for all of them
    error: Exception | None = None
    try:
        for ticker in tickers:
            try:
                have = funds.get(ticker, {}).get("files", [])
                last = have[-1] if have else None
                if (last and not refresh and last["to"] >= end.isoformat()
                        and last["from"] <= history_start.isoformat() and last.get("fetched_on")
                        and (not retry_short or _has_bar(storage, last["key"], ticker, end))):
                    summary["up_to_date"] += 1
                    continue
                first = min(history_start, date.fromisoformat(last["from"])) if last else history_start
                to = max(end, date.fromisoformat(last["to"])) if last else end
                stem = f"raw/funds/yahoo/{ticker}/{today.isoformat()}_{first.isoformat()}_{to.isoformat()}"
                key = f"{stem}.json.gz"
                keys = {f["key"] for f in have}
                if key in keys and not retry_short:
                    summary["up_to_date"] += 1    # already fetched today for this span (refresh asked twice)
                    continue
                retry = 0
                while key in keys:
                    retry += 1
                    key = f"{stem}_retry{retry}.json.gz"
                found = _recover(storage, key)
                if found is None:
                    request = {"from": first.isoformat(), "until": until.isoformat()}
                    doc = client.chart(ticker, first, until)
                    gz = gzip_bytes(envelope(ticker, request, doc))
                    if retry and sha256_hex(gz) == last["sha256"]:
                        summary["up_to_date"] += 1
                        continue
                    cache.stage_and_upload(storage, key, gz)
                    found = (sha256_hex(gz), count_bars(doc))
            except Exception as e:     # keep what other funds finished, then report
                error = error or e
                continue
            slot = funds.setdefault(ticker, {"files": []})
            slot["files"].append({"key": key, "sha256": found[0], "rows": found[1], "source": SOURCE,
                                  "from": first.isoformat(), "to": to.isoformat(),
                                  "fetched_on": today.isoformat()})
            slot["covered_to"] = slot["files"][-1]["to"]   # files stay in download order: the last is the latest
            summary["downloaded_files"] += 1
            manifest.save()
    finally:
        manifest.save()
        cache.cleanup_staging()
    if error:
        raise error
    return summary
