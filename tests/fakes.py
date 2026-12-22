"""A fake Massive HTTP transport returning synthetic responses in the documented shapes.
All tickers and numbers are made up."""
from __future__ import annotations

import json
import re
import urllib.parse
from datetime import date, datetime, timedelta, timezone

from engine.ingest.massive import HttpResponse, TransportError
from engine.util import weekdays

SPLIT_DATE = date(2021, 6, 15)
HOLIDAYS = {date(2021, 12, 24), date(2022, 1, 17)}
MARKET_TICKERS = ["AAA", "BBB", "CCC", "MKT1", "MKT2"]


def _ms(d: date) -> int:
    return int(datetime(d.year, d.month, d.day, 5, tzinfo=timezone.utc).timestamp() * 1000)


def synth_price(ticker: str, d: date) -> float:
    seed = sum(ord(c) for c in ticker)
    base = 40 + seed % 60
    n = (d - date(2020, 1, 1)).days
    p = base * (1 + 0.0005 * n) * (1 + 0.03 * (((n * 7 + seed) % 11) - 5) / 5)
    if ticker == "AAA" and d >= SPLIT_DATE:
        p /= 2  # unadjusted price halves on the split date
    return round(p, 4)


def bar(ticker: str, d: date, key: str = "t") -> dict:
    p = synth_price(ticker, d)
    row = {"t": _ms(d), "o": p * 0.99, "h": p * 1.01, "l": p * 0.98, "c": p,
           "v": 1_000_000 + (d.toordinal() % 7) * 1000, "vw": p, "n": 5000}
    if key == "T":
        row["T"] = ticker
    return row


class FakeMassive:
    def __init__(self, page_size: int = 2, holidays=HOLIDAYS):
        self.page_size = page_size
        self.holidays = set(holidays)
        self.requests: list[tuple[str, dict]] = []
        self.failures: list[tuple[str, int]] = []  # (substring, status) consumed in order
        self.network_failures: list[str] = []
        self.status_override: dict[str, int] = {}
        self.splits = {"AAA": [{"execution_date": SPLIT_DATE.isoformat(), "split_from": 1, "split_to": 2,
                                "ticker": "AAA", "id": "s1"}]}
        self.dividends = {
            "AAA": [{"cash_amount": 0.1 * (i + 1), "currency": "USD", "dividend_type": "CD",
                     "ex_dividend_date": (date(2020, 3, 1) + timedelta(days=90 * i)).isoformat(),
                     "frequency": 4, "pay_date": "2099-01-01", "record_date": "2099-01-01",
                     "ticker": "AAA", "id": f"d{i}"} for i in range(5)],
        }

    def count(self, needle: str) -> int:
        return sum(1 for u, _ in self.requests if needle in u)

    def get(self, url: str, headers: dict) -> HttpResponse:
        self.requests.append((url, dict(headers)))
        for needle, status in list(self.status_override.items()):
            if needle in url:
                return HttpResponse(status, b"{}")
        if self.network_failures and self.network_failures[0] in url:
            self.network_failures.pop(0)
            raise TransportError("simulated")
        if self.failures and self.failures[0][0] in url:
            _, status = self.failures.pop(0)
            return HttpResponse(status, b"{}")
        u = urllib.parse.urlparse(url)
        q = dict(urllib.parse.parse_qsl(u.query))
        path = u.path
        m = re.match(r"/v2/aggs/ticker/([A-Z0-9.]+)/range/1/day/([\d-]+)/([\d-]+)$", path)
        if m:
            assert q.get("adjusted") == "false"
            t, a, b = m.group(1), date.fromisoformat(m.group(2)), date.fromisoformat(m.group(3))
            rows = [bar(t, d) for d in weekdays(a, b) if d not in self.holidays and d >= date(2020, 1, 1)]
            body = {"ticker": t, "adjusted": False, "queryCount": len(rows), "resultsCount": len(rows),
                    "status": "OK", "request_id": "x"}
            if rows:
                body["results"] = rows
            return HttpResponse(200, json.dumps(body).encode())
        m = re.match(r"/v3/reference/(splits|dividends)$", path)
        if m:
            kind, ticker = m.group(1), q["ticker"]
            data = (self.splits if kind == "splits" else self.dividends).get(ticker, [])
            off = int(q.get("cursor", 0))
            page = data[off: off + self.page_size]
            body = {"status": "OK", "results": page, "request_id": "x"}
            if off + self.page_size < len(data):
                nxt = {"ticker": ticker, "cursor": off + self.page_size}
                body["next_url"] = f"https://api.massive.com{path}?{urllib.parse.urlencode(nxt)}"
            return HttpResponse(200, json.dumps(body).encode())
        m = re.match(r"/v2/aggs/grouped/locale/us/market/stocks/([\d-]+)$", path)
        if m:
            assert q.get("adjusted") == "false"
            d = date.fromisoformat(m.group(1))
            if d.weekday() >= 5 or d in self.holidays:
                body = {"status": "OK", "queryCount": 0, "resultsCount": 0, "adjusted": False}
            else:
                rows = [bar(t, d, "T") for t in MARKET_TICKERS]
                body = {"status": "OK", "queryCount": len(rows), "resultsCount": len(rows),
                        "adjusted": False, "results": rows}
            return HttpResponse(200, json.dumps(body).encode())
        return HttpResponse(404, b"{}")


# ---------- Yahoo ----------

NEW_YORK = "America/New_York"


def _open_stamp(d: date) -> int:
    """09:30 in New York on day d, as Yahoo stamps daily bars and events."""
    from zoneinfo import ZoneInfo

    return int(datetime(d.year, d.month, d.day, 9, 30, tzinfo=ZoneInfo(NEW_YORK)).timestamp())


def _single(x: float) -> float:
    """A number as Yahoo sends it: single precision, written out as a double."""
    import numpy as np

    return float(np.float32(x))


class FakeYahoo:
    """A fake Yahoo chart transport. Each fund is given as traded: bars (day, open, high, low,
    close, volume), splits (day, split_from, split_to) in Massive's terms, dividends (day, cash per
    share on that day). Answers are adjusted the way Yahoo adjusts them: prices, volume and
    dividends for every split after the day, including splits after the requested window, which
    are not listed in the answer. All tickers and numbers are made up."""

    def __init__(self, funds: dict[str, dict]):
        self.funds = funds
        self.requests: list[tuple[str, dict]] = []
        self.failures: list[tuple[str, int]] = []   # (substring, status) consumed in order
        self.network_failures: list[str] = []

    @classmethod
    def from_massive(cls, fake: FakeMassive, tickers, start: date, end: date) -> "FakeYahoo":
        """The same made-up history FakeMassive serves, as Yahoo would serve it."""
        funds = {}
        for t in tickers:
            bars = [(d, r["o"], r["h"], r["l"], r["c"], r["v"]) for d in weekdays(start, end)
                    if d not in fake.holidays and d >= date(2020, 1, 1) for r in [bar(t, d)]]
            splits = [(date.fromisoformat(s["execution_date"]), s["split_from"], s["split_to"])
                      for s in fake.splits.get(t, [])]
            dividends = [(date.fromisoformat(x["ex_dividend_date"]), x["cash_amount"]) for x in fake.dividends.get(t, [])]
            funds[t] = {"bars": bars, "splits": splits, "dividends": dividends}
        return cls(funds)

    def count(self, needle: str) -> int:
        return sum(1 for u, _ in self.requests if needle in u)

    @staticmethod
    def factor(fund: dict, d: date) -> float:
        """Yahoo's adjustment for day d: numerator / denominator over the splits after d."""
        f = 1.0
        for sd, split_from, split_to in fund.get("splits", []):
            if sd > d:
                f *= split_to / split_from
        return f

    def chart(self, ticker: str, start: date, until: date) -> dict:
        fund = self.funds[ticker]
        bars = [b for b in fund["bars"] if start <= b[0] < until]
        quote = {k: [] for k in ("open", "high", "low", "close", "volume")}
        for d, o, h, lo, c, v in bars:
            f = self.factor(fund, d)
            for k, x in (("open", o), ("high", h), ("low", lo), ("close", c)):
                quote[k].append(None if x is None else _single(x / f))
            quote["volume"].append(int(round(v * f)))
        events = {}
        splits = {str(_open_stamp(d)): {"date": _open_stamp(d), "numerator": float(st), "denominator": float(sf),
                                         "splitRatio": f"{st:g}:{sf:g}"}
                  for d, sf, st in fund.get("splits", []) if start <= d < until}
        divs = {str(_open_stamp(d)): {"amount": _single(a / self.factor(fund, d)), "date": _open_stamp(d)}
                for d, a in fund.get("dividends", []) if start <= d < until}
        if splits:
            events["splits"] = splits
        if divs:
            events["dividends"] = divs
        result = {"meta": {"currency": "USD", "symbol": ticker, "exchangeTimezoneName": NEW_YORK,
                           "instrumentType": "ETF", "gmtoffset": -18000, "dataGranularity": "1d"},
                  "timestamp": [_open_stamp(b[0]) for b in bars],
                  "indicators": {"quote": [quote], "adjclose": [{"adjclose": list(quote["close"])}]}}
        if events:
            result["events"] = events
        return {"chart": {"result": [result], "error": None}}

    def get(self, url: str, headers: dict) -> HttpResponse:
        self.requests.append((url, dict(headers)))
        if self.network_failures and self.network_failures[0] in url:
            self.network_failures.pop(0)
            raise TransportError("simulated")
        if self.failures and self.failures[0][0] in url:
            _, status = self.failures.pop(0)
            return HttpResponse(status, b"{}")
        u = urllib.parse.urlparse(url)
        q = dict(urllib.parse.parse_qsl(u.query))
        m = re.match(r"/v8/finance/chart/([A-Z0-9.\-]+)$", u.path)
        assert m and q.get("interval") == "1d" and "div" in q.get("events", "") and "split" in q.get("events", "")
        ticker = m.group(1)
        if ticker not in self.funds:
            body = {"chart": {"result": None, "error": {"code": "Not Found",
                                                         "description": "No data found, symbol may be delisted"}}}
            return HttpResponse(404, json.dumps(body).encode())
        day = lambda s: datetime.fromtimestamp(int(s), timezone.utc).date()  # noqa: E731
        return HttpResponse(200, json.dumps(self.chart(ticker, day(q["period1"]), day(q["period2"]))).encode())
