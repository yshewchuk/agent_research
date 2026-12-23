"""Per-fund implied volatility from ORATS, into the raw zone.

Read ORATS's terms before downloading (docs/series.md has the clauses): the command refuses to
run until `series.orats.download` is true in config/data.yaml.

What is asked for. ORATS's Data API, `GET /datav2/hist/summaries` ("end of day SMV summary
history"), with `ticker` and no `tradeDate`: one request returns one fund's whole history, back
to 2007 (https://orats.com/docs/historical-data-api; since December 7, 2026 a request without a
trade date takes one ticker). The token goes in the `token` query parameter, which is the only
way ORATS takes it, so no address this module builds is ever put in a message or a log. Fields
asked for, by their documented names (https://orats.com/docs/definitions):

    tradeDate    the trade date
    iv30d        30 calendar day interpolated implied volatility
    iv90d        90 calendar day interpolated implied volatility
    dlt25Iv30d   30 calendar day interpolated implied volatility at the 25 delta
    dlt75Iv30d   30 calendar day interpolated implied volatility at the 75 delta
    updatedAt    date and time of data updated

Deltas are call deltas: the 75 delta lies below the money (the put side), the 25 delta above.
Volatilities are fractions (0.105 is 10.5 percent a year).

The three series of a fund, here SPY:

    SPY.IV30     iv30d
    SPY.IVTERM   iv90d - iv30d: above 0 when three-month options are dearer than one-month
    SPY.IVSKEW   dlt75Iv30d - dlt25Iv30d: above 0 when downside options are dearer than upside

Known date. ORATS takes its end-of-day picture of the options market about a quarter of an hour
before the close (the rows' `updatedAt` is 15:46 or 15:50 New York time; 12:46 on a 13:00
close), so a day's value is known that day, after the close. If a row's `updatedAt` falls on a
later New York day than its trade date, that later day is its known date.

Publication. ORATS's documentation does not say when each day's value was first published, or
whether history was recalculated: the catalogue says so, and records no publication day.

The answer is the raw file, unmodified, in an envelope that says what was asked. Raw files are
never rewritten: each download is a new dated file and the curated build reads the latest.
"""
from __future__ import annotations

import gzip
import json
import math
import time
import urllib.parse
from datetime import date, datetime, timezone
from typing import Callable
from zoneinfo import ZoneInfo

import pandas as pd

from .. import series as series_rules
from ..cache import Cache
from ..storage import Storage
from ..util import check_ticker, gzip_bytes, sha256_hex
from . import orats_check
from .manifest import Manifest
from .massive import HttpTransport, TransportError, UrllibTransport

SOURCE = "orats"
KIND = "hist_summaries"
MANIFEST_KEY = "raw/manifests/series_orats.json"
BASE_URL = "https://api.orats.io/datav2"
PATH = "/hist/summaries"
FIELDS = ("ticker", "tradeDate", "iv30d", "iv90d", "dlt25Iv30d", "dlt75Iv30d", "updatedAt")
FIRST_DAY = date(2007, 1, 3)        # the first trade date ORATS's history holds
NEW_YORK = ZoneInfo("America/New_York")
UNIT = "annualised volatility, as a fraction (0.105 is 10.5 percent)"
KNOWN = ("the same day, after the close (ORATS takes its picture of the options market about a quarter of an "
         "hour before the close); a value ORATS updated on a later day in New York is known from that day")
NOTE = ("ORATS does not say when each day's value was first published or whether history was recalculated; "
        "no publication day is recorded. A day holds no value when ORATS's figure for it was far from the fund's last two "
        "weeks and neither the other funds nor the fund's own price that day explained it.")
MEASURES = {
    "IV30": "30-day implied volatility of {fund} options (ORATS iv30d)",
    "IVTERM": "term-structure slope of {fund} options: 90-day minus 30-day implied volatility (ORATS iv90d - iv30d)",
    "IVSKEW": "skew of {fund} options at 30 days: implied volatility at the 75 call delta (the put side) minus "
              "that at the 25 call delta (ORATS dlt75Iv30d - dlt25Iv30d)",
}
PLAUSIBLE = {"IV30": [0.01, 3.0], "IVTERM": [-1.5, 1.5], "IVSKEW": [-1.0, 1.5]}


class OratsError(Exception):
    pass


class OratsAuthError(OratsError):
    pass


class OratsClient:
    """One request at a time, at least `min_interval` seconds apart (ORATS allows 1,000 a
    minute); 429, 5xx and network errors are retried with backoff. Messages never hold the
    address of a request, because the token is part of it."""

    def __init__(self, token: str, transport: HttpTransport | None = None, base_url: str = BASE_URL,
                 min_interval: float = 0.5, max_attempts: int = 5, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic):
        if not token:
            raise OratsError("ORATS_API_KEY is not set")
        self._token = token
        self.transport = transport or UrllibTransport()
        self.base_url = base_url.rstrip("/")
        if urllib.parse.urlparse(self.base_url).scheme != "https":
            raise OratsError("the ORATS address must begin with https://: the token travels in it")
        self.min_interval = max(float(min_interval), 0.0)
        self.max_attempts = max(int(max_attempts), 1)
        self._sleep, self._clock = sleep, clock
        self._last: float | None = None

    def _url(self, **params) -> str:
        return f"{self.base_url}{PATH}?" + urllib.parse.urlencode({"token": self._token, **params})

    def _get(self, url: str, what: str) -> bytes | None:
        """The body of a 200 answer; None when ORATS has nothing for the request (404)."""
        delay, last = 2.0, "no attempt made"
        for attempt in range(self.max_attempts):
            if self._last is not None:
                wait = self.min_interval - (self._clock() - self._last)
                if wait > 0:
                    self._sleep(wait)
            self._last = self._clock()
            try:
                resp = self.transport.get(url, {"Accept": "application/json", "User-Agent": "research-engine/1"})
            except TransportError as e:
                resp, last = None, f"network error ({e})"
            if resp is not None:
                if resp.status == 200:
                    return resp.body
                if resp.status == 404:
                    return None
                if resp.status in (401, 403):
                    raise OratsAuthError(f"ORATS refused the request for {what} (HTTP {resp.status}): check "
                                         "ORATS_API_KEY and that the plan includes historical data")
                if resp.status == 429 or resp.status >= 500:
                    last = f"HTTP {resp.status}"
                else:
                    raise OratsError(f"unexpected HTTP {resp.status} from ORATS for {what}")
            if attempt < self.max_attempts - 1:
                self._sleep(delay)
                delay = min(delay * 2, 60.0)
        raise OratsError(f"giving up on {what} after {self.max_attempts} attempts: {last}")

    def summaries(self, ticker: str) -> dict:
        """One fund's whole history of the fields above: ORATS's document, `{"data": [...]}`,
        with an empty list when ORATS has no history for the fund."""
        check_ticker(ticker)
        body = self._get(self._url(ticker=ticker, fields=",".join(FIELDS)), f"the history of {ticker}")
        if body is None:
            return {"data": []}
        try:
            doc = json.loads(body)
        except ValueError:
            raise OratsError(f"ORATS's answer for {ticker} was not valid JSON") from None
        check_document(doc, ticker)
        return doc


def check_document(doc, ticker: str) -> list[dict]:
    """The rows of a summaries document; OratsError when it is not one, or holds another fund."""
    rows = doc.get("data") if isinstance(doc, dict) else None
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        message = str(doc.get("message"))[:120] if isinstance(doc, dict) and doc.get("message") else "no data list"
        raise OratsError(f"ORATS's answer for {ticker} is not a summaries document: {message}")
    other = {str(r.get("ticker")) for r in rows if r.get("ticker") not in (None, ticker)}
    if other:
        raise OratsError(f"ORATS answered for {sorted(other)[0][:12]}, not {ticker}")
    return rows


def _number(v) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def _known_day(trade: date, updated) -> date:
    """The trade date, or the New York day of `updatedAt` when that is later."""
    if isinstance(updated, str):
        try:
            stamp = datetime.fromisoformat(updated.replace("Z", "+00:00"))
        except ValueError:
            return trade
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return max(trade, stamp.astimezone(NEW_YORK).date())
    return trade


def series_name(ticker: str, measure: str) -> str:
    return series_rules.check_name(f"{ticker}.{measure}")


def frames(doc: dict, ticker: str) -> pd.DataFrame:
    """The rows of one fund's three series, in the `series_daily` schema. A measure with a missing
    or impossible input on a day has no row for that day; a day listed twice keeps its first row."""
    out, seen = [], set()
    for row in check_document(doc, ticker):
        try:
            trade = date.fromisoformat(str(row.get("tradeDate")))
        except ValueError:
            continue
        if trade in seen:
            continue
        seen.add(trade)
        known = _known_day(trade, row.get("updatedAt"))
        iv30, iv90 = _number(row.get("iv30d")), _number(row.get("iv90d"))
        low, high = _number(row.get("dlt75Iv30d")), _number(row.get("dlt25Iv30d"))
        values = {
            "IV30": iv30 if iv30 is not None and iv30 > 0 else None,
            "IVTERM": iv90 - iv30 if iv30 is not None and iv90 is not None and iv30 > 0 and iv90 > 0 else None,
            "IVSKEW": low - high if low is not None and high is not None and low > 0 and high > 0 else None,
        }
        out.extend({"ticker": series_name(ticker, m), "date": trade, "known_date": known, "value": v}
                   for m, v in values.items() if v is not None)
    if not out:
        from ..curated import empty_frame
        return empty_frame(series_rules.DATASET)
    return pd.DataFrame(out)


def envelope(ticker: str, doc: dict) -> bytes:
    """Raw file content: ORATS's document, unmodified, with its source and what was asked. The
    token is not part of it."""
    return json.dumps({"source": SOURCE, "ticker": ticker, "kind": KIND, "request": {"fields": list(FIELDS)},
                       "pages": [doc]}, sort_keys=True).encode()


def raw_document(storage: Storage, key: str) -> dict:
    return json.loads(gzip.decompress(storage.get(key)))["pages"][0]


def _span(doc: dict) -> tuple[str | None, str | None, int]:
    days = sorted(str(r.get("tradeDate")) for r in doc.get("data") or [] if r.get("tradeDate"))
    return (days[0], days[-1], len(days)) if days else (None, None, 0)


def latest_files(manifest: dict) -> list[tuple[str, dict]]:
    return [(t, v["files"][-1]) for t, v in sorted((manifest.get("funds") or {}).items()) if v.get("files")]


def ingest_orats(client: OratsClient, storage: Storage, cache: Cache, tickers: list[str], end: date,
                 refresh: bool = False, today: date | None = None) -> dict:
    """Resumable and idempotent: one request for each fund whose latest file ends before `end`
    (or for every fund with `refresh`). A fund ORATS has no history for is noted and asked for
    again only with `refresh`."""
    for t in tickers:
        check_ticker(t)
    today = today or datetime.now(timezone.utc).date()
    manifest = Manifest(storage, MANIFEST_KEY, {"source": SOURCE, "funds": {}})
    funds = manifest.data.setdefault("funds", {})
    summary = {"requests": 0, "downloaded_files": 0, "unchanged": 0, "up_to_date": 0, "no_history": []}
    error: Exception | None = None
    try:
        for ticker in tickers:
            slot = funds.setdefault(ticker, {"files": []})
            last = slot["files"][-1] if slot["files"] else None
            if not refresh and ((last and last["to"] >= end.isoformat()) or (not last and slot.get("no_history"))):
                summary["up_to_date"] += 1
                if not last:
                    summary["no_history"].append(ticker)
                continue
            key = f"raw/series/orats/summaries/{ticker}/{today.isoformat()}.json.gz"
            fetched_today = any(f["fetched_on"] == today.isoformat() for f in slot["files"])
            if fetched_today and not refresh:
                summary["up_to_date"] += 1
                continue
            try:
                summary["requests"] += 1
                doc = client.summaries(ticker)
                first, to, rows = _span(doc)
                if not rows:
                    slot["no_history"] = today.isoformat()
                    summary["no_history"].append(ticker)
                    manifest.save()
                    continue
                gz = gzip_bytes(envelope(ticker, doc))
                sha = sha256_hex(gz)
                same = next((f for f in reversed(slot["files"]) if f["sha256"] == sha), None)
                if same:                            # stored before: that file becomes the latest, unwritten
                    slot["files"].append(dict(same, fetched_on=today.isoformat()))
                    summary["unchanged"] += 1
                    manifest.save()
                    continue
                if any(f["key"] == key for f in slot["files"]):     # a second answer on one day: beside the first
                    key = f"raw/series/orats/summaries/{ticker}/{today.isoformat()}_{sha[:12]}.json.gz"
                cache.stage_and_upload(storage, key, gz)
            except Exception as e:      # keep what other funds finished, then report
                error = error or e
                continue
            slot.pop("no_history", None)
            slot["files"].append({"key": key, "sha256": sha, "rows": rows, "source": SOURCE,
                                  "from": first, "to": to, "fetched_on": today.isoformat()})
            summary["downloaded_files"] += 1
            manifest.save()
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


def _left_out(frame: pd.DataFrame, closes: pd.DataFrame | None) -> dict[str, list[date]]:
    """{fund: the days whose readings are errors}, by the rules of orats_check."""
    level = frame[frame["ticker"].str.endswith(".IV30")]
    level = level.assign(ticker=level["ticker"].str.rsplit(".", n=1).str[0], on_time=level["known_date"] == level["date"])
    wide = level.pivot(index="date", columns="ticker", values="value").sort_index()
    on_time = level.pivot(index="date", columns="ticker", values="on_time").reindex(wide.index).eq(True)
    # A stray is known only by what follows it, so it is left out of its own fund's days alone:
    # no other reading is judged differently for it.
    begins = {fund: orats_check.strays(list(wide[fund].dropna().index)) for fund in wide}
    wrong = orats_check.errors(wide, closes, on_time)
    return {fund: sorted({*begins[fund], *wrong.index[wrong[fund]]}) for fund in wide}


def curated(storage: Storage, closes: pd.DataFrame | None = None) -> tuple[pd.DataFrame | None, dict[str, dict], list[str]]:
    """The rows of every downloaded fund's series for `series_daily` without the readings that
    are errors (orats_check), their catalogue entries, and what they were built from. closes:
    adjusted closes, a row per day and a column per fund. An entry's `left_out` lists the days
    for the data check; agents are not shown it, because it covers days after their cap."""
    if not storage.exists(MANIFEST_KEY):
        return None, {}, []
    parts, entries, inputs = [], {}, []
    for ticker, f in latest_files(json.loads(storage.get(MANIFEST_KEY))):
        parts.append(frames(raw_document(storage, f["key"]), ticker))
        inputs.append(f"{f['key']}:{f['sha256']}")
    parts = [p for p in parts if len(p)]
    if not parts:
        return None, {}, inputs
    frame = pd.concat(parts, ignore_index=True)
    left_out = _left_out(frame, closes)
    dropped = {(series_name(fund, m), day) for fund, days in left_out.items() for m in MEASURES for day in days}
    frame = frame[[pair not in dropped for pair in zip(frame["ticker"], frame["date"])]].reset_index(drop=True)
    for name, rows in frame.groupby("ticker"):
        fund, measure = name.rsplit(".", 1)
        entries[name] = series_rules.entry(MEASURES[measure].format(fund=fund), UNIT, SOURCE, rows["date"].min(),
                                           rows["date"].max(), KNOWN, None, NOTE, fund)
        entries[name]["plausible"] = list(PLAUSIBLE[measure])
        if left_out.get(fund):
            entries[name]["left_out"] = [d.isoformat() for d in left_out[fund]]
    return frame, entries, inputs
