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
