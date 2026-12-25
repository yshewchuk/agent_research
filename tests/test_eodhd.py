"""EODHD's downloads, against a fake that behaves as EODHD was found to on 2026-12-23. All made up."""
import gzip
import http.client
import json
import math
import random
import re
import threading
import urllib.parse
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest

from engine import cli
from engine.cache import Cache
from engine.config import ConfigError
from engine.ingest import eodhd, eodhd_foreign, eodhd_sample, eodhd_volume
from engine.ingest.eodhd import EodhdAuthError, EodhdClient, EodhdError
from engine.ingest.eodhd_intraday import ingest_eodhd_intraday
from engine.ingest.eodhd_sample import choose, ingest_eodhd_sample, one_code_a_company, sample_settings
from engine.ingest.massive import HttpResponse, TransportError
from engine.sessions import sessions_between
from engine.storage import LocalStorage
from engine.util import weekdays

KEY = "made-up-key-0123"
HOLIDAY = date(2020, 12, 25)
SETTINGS = {"first_year": 2021, "most_traded": 2, "smaller": 1, "smaller_min_daily_value": 1_000_000,
            "extra_exchanges": [], "leave_out": []}
DEFAULT_MIN_BULK_ROWS = eodhd_sample.MIN_BULK_ROWS


def stock(value_m, price=10.0, first=date(2020, 1, 2), last=date(2022, 6, 30), **more):
    """A stock trading `value_m` million a day as traded."""
    return {"price": price, "shares": value_m * 1e6 / price, "first": first, "last": last, "splits": {},
            "unadjusted_splits": set(), "closes": {}, "kind": "Common Stock", "name": None, "isin": None,
            "delisted": False, "in_bulk": True, "exchange": "NYSE",
            "new_york": True, "volumes": {}, "bulk_volume": 1.0, "whole_history": False, **more}


class FakeEodhd:
    def __init__(self, stocks=None, today=date(2022, 3, 1), limit=100_000):
        self.stocks, self.today, self.limit = stocks or {}, today, limit
        self.used, self.used_day = 0, today
        self.lock = threading.Lock()
        self.requests: list[str] = []          # path and query, without the key
        self.fail: dict[str, list] = {}        # part of a request: answers to give first
        self.bars_from: dict[str, date] = {}   # first day of one-minute bars
        self.abroad: dict[str, dict[str, dict]] = {}       # {exchange: its stocks}
        self.unlisted: set[str] = set()        # exchanges missing from the list of exchanges

    def count(self, needle):
        return sum(needle in r for r in self.requests)

    def get(self, url, headers):
        with self.lock:
            return self.respond(url, headers)

    def respond(self, url, headers):
        assert KEY not in str(headers)
        u = urllib.parse.urlparse(url)
        q = dict(urllib.parse.parse_qsl(u.query))
        assert q.pop("api_token") == KEY
        path = u.path.removeprefix("/api/")
        request = path + "?" + urllib.parse.urlencode(q)
        if path == "user":
            return self.answer(json.dumps({"apiRequests": self.used, "apiRequestsDate": str(self.used_day),
                                           "dailyRateLimit": self.limit}))
        self.requests.append(request)
        if self.used_day != self.today:
            self.used, self.used_day = 0, self.today
        self.used += {"eod-bulk-last-day": 100, "intraday": 5}.get(path.split("/")[0], 1)
        assert self.used <= self.limit, "the day's limit was passed"
        for needle, answers in self.fail.items():
            if needle in request and answers:
                found = answers.pop(0)
                if isinstance(found, BaseException):
                    raise found
                return found
        kind, name = path.split("/")
        if kind == "exchanges-list":
            return self.answer(json.dumps([{"Code": c, "Country": "USA" if c == "US" else "Elsewhere"}
                                           for c in ("US", "FOREX", *self.abroad) if c not in self.unlisted]))
        if kind == "exchange-symbol-list":
            stocks = self.stocks if name == "US" else self.abroad[name]
            return self.answer(json.dumps([
                {"Code": c, "Name": s["name"] or f"Company {c}", "Type": s["kind"], "Isin": s["isin"],
                 "Exchange": s["exchange"]}
                for c, s in stocks.items() if s["delisted"] == (q.get("delisted") == "1")]
                or [{"Code": "NONE", "Type": "Fund"}] * (name == "US")))
        if kind == "eod-bulk-last-day":
            day = date.fromisoformat(q["date"])
            while day == HOLIDAY or day.weekday() > 4:
                day -= timedelta(days=1)
            return self.answer("Code,Ex,Date,Open,High,Low,Close,Adjusted_close,Volume\n" + "".join(
                f"{c},US,{self.row(s, day, s['bulk_volume'])}\n" for c, s in self.stocks.items()
                if s["in_bulk"] and s["first"] <= day <= s["last"]))
        code, _, exchange = name.rpartition(".")
        if kind == "intraday":
            return self.intraday(code, int(q["from"]), int(q["to"]))
        s = (self.stocks if exchange == "US" else self.abroad[exchange]).get(code)
        if s is None or (kind == "splits" and s["splits"] is None):
            return HttpResponse(404, b"Ticker Not Found.")
        if kind == "splits":
            def fmt_ratio(r):
                return f"{r:.6f}/1.000000" if r >= 1 else f"1.000000/{1 / r:.6f}"
            return self.answer("Date,Stock Splits\n" + "".join(
                f"{d},{fmt_ratio(r)}\n" for d, r in s["splits"].items() if d <= self.today))
        if not s["in_bulk"] and s["first"] > s["last"]:
            return self.answer("Value\n")
        return self.answer("Date,Open,High,Low,Close,Adjusted_close,Volume\n" + "".join(
            self.row(s, d, whole=s["whole_history"]) + "\n" for d in (sessions_between if s["new_york"] else weekdays)(s["first"], s["last"])
            if d != HOLIDAY))

    @staticmethod
    def answer(text):
        return HttpResponse(200, text.encode())

    def row(self, s, day, times=1.0, whole=False):
        """Price as traded; volume adjusted for later splits unless listed in `unadjusted_splits`.
        `bulk_volume` is how many times that volume the whole-market files have."""
        cum = 1.0
        for when, ratio in (s["splits"] or {}).items():
            if when <= day:
                cum *= ratio
        shares = s["shares"] * cum * (1 + day.day / 1000)
        for when, ratio in (s["splits"] or {}).items():
            if day < when <= self.today and when not in s["unadjusted_splits"]:
                shares *= ratio
        close = s["closes"].get(day, s["price"] / cum)
        shares = s["volumes"].get(day, shares) * times
        shares = round(shares) if whole else shares
        return f"{day},{close},{close},{close},{close},1,{shares}"

    def intraday(self, code, low, high):
        assert 0 < high - low < 120 * 86400
        head = "Timestamp,Gmtoffset,Datetime,Open,High,Low,Close,Volume\n"
        first = self.bars_from.get(code, date(2100, 1, 1))
        stamp = max(low, int(datetime(first.year, first.month, first.day, 9, tzinfo=timezone.utc).timestamp()))
        return self.answer(head + (f"{stamp},0,x,1,1,1,1,5\n" if stamp < high else ""))


def client_of(fake, **more):
    return EodhdClient(KEY, fake, sleep=lambda s: None, clock=lambda: 0.0,
                       now=lambda: datetime(fake.today.year, fake.today.month, fake.today.day, tzinfo=timezone.utc),
                       **{"keep_calls": 0, **more})


@pytest.fixture(autouse=True)
def _small_synthetic_market(monkeypatch):
    monkeypatch.setattr(eodhd_sample, "MIN_BULK_ROWS", 3)


@pytest.fixture
def lake(research_instance, tmp_path):
    return LocalStorage(tmp_path / "lake"), Cache(research_instance)


def sample(fake, lake, settings=SETTINGS, refetch_before=None, market_days=None,
           rechoose=False, reports_dir=None, **more):
    return ingest_eodhd_sample(client_of(fake, **more), *lake, settings, refetch_before,
                               market_days=market_days, rechoose=rechoose, reports_dir=reports_dir)


def intraday(fake, lake, tickers, start, end):
    return ingest_eodhd_intraday(client_of(fake), *lake, tickers, start, end)


def load(lake, key):
    return json.loads(gzip.decompress(lake[0].get(key)))


def members(lake):
    return load(lake, [k for k in lake[0].list("raw/eodhd/sample")][-1])


def manifest(lake):
    return json.loads(lake[0].get(eodhd.MANIFEST_KEY))


def market():
    return {
        "BIG": stock(90),
        "FAILS": stock(80, last=date(2021, 3, 1), delisted=True),
        "WINNER": stock(5, splits={date(2021, 8, 2): 40.0}),       # 200 a day without undoing the split
        "MID": stock(6),
        "TINY": stock(0.5),
        "FUND": stock(500, kind="ETF"),
    }


# ---------- the sample ----------

def test_members_are_chosen_from_volume_as_traded_and_failed_companies_stay(lake):
    fake = FakeEodhd(market())
    s = sample(fake, lake)
    chosen = members(lake)
    assert chosen["2021"]["most_traded"] == ["BIG", "FAILS"]           # WINNER would lead on volume as sent
    assert chosen["2021"]["smaller"][0] in ("WINNER", "MID")           # TINY trades too little, FUND is no stock
    assert chosen["2022"]["most_traded"] == ["BIG", "MID"] and chosen["2022"]["smaller"] == ["WINNER"]
    assert s["years"] == {"2021": 3, "2022": 3} and not s["stopped"] and s["left_out"] == {"2021": {}, "2022": {}}
    codes = {c for k in lake[0].list("raw/eodhd/eod") for c, text in load(lake, k).items() if text.startswith("Date,Open")}
    assert {"BIG", "FAILS", "WINNER"} <= codes and "FUND" not in codes


def test_the_raw_layout_and_the_calls_of_a_first_and_a_later_run(lake):
    fake = FakeEodhd(market())
    s = sample(fake, lake)
    december_days = 22 + 22
    assert fake.count("eod-bulk-last-day") == december_days and fake.count("exchange-symbol-list") == 2
    assert fake.count("splits/") == 5                                  # every common stock that traded
    assert fake.count("date=2020-12-25") == 0 and fake.count("date=2021-12-24") == 0
    histories = len({c for y in members(lake).values() for g in y.values() for c in g})
    assert fake.count("eod/") == histories
    assert fake.count("exchanges-list") == 1
    assert s["calls"] == fake.used == december_days * 100 + 2 + 5 + histories + 1
    keys = lake[0].list("raw/eodhd")
    assert {"raw/eodhd/symbols/active-2022-03-01.json.gz", "raw/eodhd/symbols/delisted-2022-03-01.json.gz",
            "raw/eodhd/sample/members-2022-03-01.json.gz", "raw/eodhd/eod/2022-03-01.json.gz",
            "raw/eodhd/splits/2022-03-01.json.gz", "raw/eodhd/bulk/2020-12-01_2022-03-01.csv.gz"} <= set(keys)
    files = manifest(lake)["files"]
    assert set(files) == set(keys) - {eodhd.MANIFEST_KEY}
    assert all(eodhd.sha256_hex(lake[0].get(k)) == entry["sha256"] for k, entry in files.items())
    again = sample(fake, lake)
    assert again["calls"] == again["downloaded_files"] == 0 and lake[0].list("raw/eodhd") == keys


def test_market_holidays_and_special_closures_are_skipped_and_stored_closed_files_ignored(lake):
    stocks = {c: {**s, "first": date(2018, 1, 2)} for c, s in market().items()}
    fake = FakeEodhd(stocks, today=date(2022, 3, 1))
    # Even if EODHD would answer empty or with one row on closed days, they are never asked.
    fake.fail["date=2020-12-25"] = [HttpResponse(200, b"")]
    fake.fail["date=2021-12-24"] = [HttpResponse(200, b"Code,Ex,Date,Open,High,Low,Close,Adjusted_close,Volume\nSTRANGE,US,2021-12-24,10,10,10,10,1,100\n")]
    fake.fail["date=2018-12-05"] = [HttpResponse(200, b"")]            # George H. W. Bush day of mourning
    # A closed-day file already in the lake (one row) must not count as a session or enter bars.
    closed_body = b"Code,Ex,Date,Open,High,Low,Close,Adjusted_close,Volume\nGHOST,US,2020-12-25,999,999,999,999,1,9999999\n"
    raw = eodhd.RawZone(*lake, lambda: fake.today)
    raw.write("bulk/2020-12-25_2022-02-01", ".csv.gz", closed_body)
    raw.write("bulk/2018-12-05_2022-02-01", ".csv.gz",
              b"Code,Ex,Date,Open,High,Low,Close,Adjusted_close,Volume\nGHOST,US,2018-12-05,999,999,999,999,1,9999999\n")
    raw.save()
    s = sample(fake, lake, {**SETTINGS, "first_year": 2019})
    assert not s["refused"] and set(members(lake)) == {"2019", "2020", "2021", "2022"}
    assert fake.count("date=2018-12-05") == 0 and fake.count("date=2020-12-25") == 0 and fake.count("date=2021-12-24") == 0
    assert manifest(lake)["sample"]["2019"]["days"] == 19              # Dec 2018: excludes Dec 5 and Dec 25
    assert manifest(lake)["sample"]["2021"]["days"] == 22              # closed-day file not counted
    assert manifest(lake)["sample"]["2022"]["days"] == 22              # Dec 2021: excludes Dec 24 observed holiday
    assert all("GHOST" not in g for y in members(lake).values() for g in y.values())


def test_empty_or_nearly_empty_real_session_refuses_the_year_and_second_run_fetches_only_missing(lake, monkeypatch):
    fake = FakeEodhd(market())
    fake.fail["date=2020-12-10"] = [HttpResponse(200, b"")]
    fake.fail["date=2021-12-10"] = [
        HttpResponse(200, b"Code,Ex,Date,Open,High,Low,Close,Adjusted_close,Volume\nBIG,US,2021-12-10,10,10,10,10,1,100\n")]
    first = sample(fake, lake)
    assert "empty" in first["refused"]["2021"]
    assert "only 1 row" in first["refused"]["2022"]
    assert not lake[0].list("raw/eodhd/sample")
    # Every other session is already stored in the lake; a second run asks ONLY for the 2 missing days.
    fake.requests.clear()
    second = sample(fake, lake)
    assert not second["refused"] and set(members(lake)) == {"2021", "2022"}
    bulk_asked = sorted(r for r in fake.requests if "eod-bulk-last-day" in r)
    assert bulk_asked == ["eod-bulk-last-day/US?date=2020-12-10&fmt=csv", "eod-bulk-last-day/US?date=2021-12-10&fmt=csv"]
    # Also verify the real default MIN_BULK_ROWS (>= 50) rejects a sparse answer (e.g. 6 rows) on a single session.
    lake2 = (LocalStorage(lake[0].root / "default-min"), lake[1])
    fake2 = FakeEodhd(market())
    sample(fake2, lake2, {**SETTINGS, "first_year": 2022})              # populate Dec 2021 sessions first
    # Remove one session file and restore default MIN_BULK_ROWS so that single session is fetched and rejected.
    drop = [k for k in lake2[0].list("raw/eodhd/bulk") if "2021-12-10_" in k][0]
    lake2[0].delete(drop)
    for k in lake2[0].list("raw/eodhd/sample"):
        lake2[0].delete(k)
    lake2[0].delete(eodhd.MANIFEST_KEY)
    monkeypatch.setattr(eodhd_sample, "MIN_BULK_ROWS", DEFAULT_MIN_BULK_ROWS)
    assert DEFAULT_MIN_BULK_ROWS >= 50
    r = sample(fake2, lake2, {**SETTINGS, "first_year": 2022})
    assert "2022" in r["refused"] and "only 5 row" in r["refused"]["2022"]


def test_a_company_whose_ticker_was_reused_is_added_before_ranking(lake):
    stocks = {**market(), "GONE_old": stock(300, last=date(2021, 2, 1), delisted=True, in_bulk=False),
              "GONE": stock(1, first=date(2021, 11, 1))}
    fake = FakeEodhd(stocks)
    sample(fake, lake)
    assert members(lake)["2021"]["most_traded"] == ["GONE_old", "BIG"]
    assert fake.count("eod/GONE_old.US") == 1


def test_a_company_under_two_tickers_counts_once():
    bars = {c: [(f"2020-12-{d:02d}", 10.0, v * d, "2022-03-01") for d in range(1, 13)] for c, v in
            {"NEW": 1, "OLDQ": 1, "GOOA": 3, "GOOB": 2, "XA": 5, "XB": 4, "S1": 7, "S2": 8}.items()}
    listed = {c: {"Name": n, "Isin": i, "active": a} for c, n, i, a in [
        ("NEW", "Renamed Inc", None, True), ("OLDQ", "Former Inc", None, False),               # the same bars
        ("GOOA", "Letters Inc Class A", "US02079K3059", True), ("GOOB", "Letters C", "US02079K1079", True),
        ("XA", "Twice Corp", None, False), ("XB", "TWICE Corp.", "CA0000000001", False),
        ("S1", "One", "KY0000000001", True), ("S2", "Two", "KY0000000002", True)]}
    values = {c: sum(bar[1] * bar[2] for bar in b) for c, b in bars.items()}
    assert set(one_code_a_company(values, bars, listed)) == {"NEW", "GOOA", "XA", "S1", "S2"}


@pytest.mark.parametrize("code,name,other", [
    ("XYZ-UN", "Xyz Corp", True), ("XYZ-U", "Xyz Corp", True), ("XYZ-WS", "Xyz Corp", True), ("XYZ-WS-A", "Xyz Corp", True),
    ("XYZ-WTB", "Xyz Corp", True), ("XYZ-RT", "Xyz Corp", True), ("XYZ-PC", "Xyz Corp", True), ("XYZ-P-C", "Xyz Corp", True),
    ("XYZ-WS_old", "Xyz Corp", True), ("XYZU", "Xyz Acquisition Corp. Units", True), ("XYZW", "Xyz Warrants expiring 2018", True),
    ("XYZZ", "Xyz Inc Unit 1 Com & 1/2 Wt Exp 2015", True), ("XYZR", "Xyz Inc Rights", True),
    ("XYZP", "Xyz Capital Trust 6.5% Preferred Series A", True),
    # Classes of shares, the shares of partnerships and trusts, and companies whose names hold such a word.
    ("XYZ-B", "Xyz Inc Class B", False), ("XYZ-A", "Xyz Inc", False), ("XYZ-CL", "Xyz Plc", False), ("XYZ-V", "Xyz", False),
    ("XYZL", "Xyz Partners L.P. Common Units", False), ("XYZM", "Xyz Energy LP Unit", False), ("XYZT", "Xyz Royalty Trust Units", False),
    ("UNX", "Unit Corp", False), ("PFX", "Preferred Bank", False), ("RMX", "Right Management Inc", False),
    ("PAX", "Xyz Preferred Apartment Inc", False), ("UTX", "United Units Holding", False)])
def test_units_warrants_rights_and_preferred_shares_are_told_from_classes_of_shares(code, name, other):
    assert eodhd_sample.other_paper(code, name) is other


def test_other_paper_called_common_stock_is_left_out_without_a_request_for_it(lake):
    fake = FakeEodhd({**market(), "BIG-WS": stock(300), "BIG-B": stock(85, name="Other Letters")})
    s = sample(fake, lake)
    assert members(lake)["2021"]["most_traded"] == ["BIG", "BIG-B"]
    assert s["left_out"]["2021"] == {eodhd_sample.OTHER_PAPER: ["BIG-WS"]} and fake.count("/BIG-WS") == 0


def test_a_stock_without_a_split_list_is_not_ranked_and_is_reported(lake):
    stocks = {**market(), "NOLIST": stock(900, splits=None), "ERRORS": stock(800)}
    fake = FakeEodhd(stocks)
    fake.fail["splits/ERRORS"] = [HttpResponse(500, b"")] * 99
    s = sample(fake, lake)
    assert s["left_out"] == {y: {"no usable split list": ["ERRORS", "NOLIST"]} for y in ("2021", "2022")}
    assert "HTTP 500" in s["failed"]["splits"]["ERRORS"] and fake.count("splits/ERRORS") == 6
    assert members(lake)["2021"]["most_traded"] == ["BIG", "FAILS"]
    assert manifest(lake)["sample"]["2021"]["left_out"] == s["left_out"]["2021"]


def test_a_year_lacking_many_split_lists_is_refused_alone_and_tried_again_the_next_day(lake):
    lacking = {f"N{i}": stock(1, first=date(2021, 6, 1), splits=None) for i in range(11)}
    fake = FakeEodhd({**market(), **lacking})
    s = sample(fake, lake)
    assert "11 of 15 stocks trading in December 2021" in s["refused"]["2022"]
    assert manifest(lake)["refused_years"] == s["refused"]
    assert list(members(lake)) == ["2021"] and fake.count("eod/BIG.US") == 1     # the histories are still fetched
    for name in lacking:
        fake.stocks[name]["splits"] = {}
    assert sample(fake, lake)["calls"] == 0                                      # not twice in a day
    fake.today += timedelta(days=1)
    asked = fake.count("splits/BIG")
    again = sample(fake, lake)
    assert not again["refused"] and set(members(lake)) == {"2021", "2022"} and fake.count("splits/BIG") == asked


def test_a_refused_year_does_not_stop_the_years_after_it(lake):
    fake = FakeEodhd({**market(), **{f"N{i}": stock(1, last=date(2021, 6, 1), splits=None) for i in range(11)}})
    assert list(sample(fake, lake)["refused"]) == ["2021"] and list(members(lake)) == ["2022"]


def test_a_market_day_that_fails_refuses_its_year_only(lake):
    fake = FakeEodhd(market())
    fake.fail["date=2020-12-01"] = [HttpResponse(422, b"")]
    s = sample(fake, lake)
    assert "422" in s["refused"]["2021"] and list(members(lake)) == ["2022"]
    assert not sample(fake, lake)["refused"] and set(members(lake)) == {"2021", "2022"}


def test_the_answer_for_a_stock_without_prices_is_no_history_and_other_headers_are_errors(lake):
    empty = stock(1, first=date(2021, 1, 2), last=date(2021, 1, 1), delisted=True, in_bulk=False)
    fake = FakeEodhd({**market(), "EMPTY_old": empty})
    s = sample(fake, lake)
    assert not s["failed"]["eod"] and fake.count("eod/EMPTY_old") == 1
    assert "EMPTY_old" in [c for k, f in manifest(lake)["files"].items() if "/eod/" in k for c in f["missing"]]
    assert sample(fake, lake)["calls"] == 0
    for body in (b"Value\n12.5\n", b"Message\n", b"value\n"):
        fake.fail["eod/BIG"] = [HttpResponse(200, body)]
        work = eodhd_sample._Sample(client_of(fake), eodhd.RawZone(*lake, lambda: fake.today), SETTINGS)
        work.fetch_batch("eod", ["BIG"], fake.today)
        assert "not the CSV file expected" in work.failed["eod"]["BIG"]


def december(price_of):
    """{day: close} over December 2020; None keeps the usual price."""
    days = [d for d in weekdays(date(2020, 12, 1), date(2020, 12, 31)) if d != HOLIDAY]
    return {d: price_of(i) for i, d in enumerate(days) if price_of(i) is not None}


def test_wrong_prices_buy_no_place_and_what_was_left_out_is_in_the_manifest(lake):
    fake = FakeEodhd({
        **market(),
        "HOLE": stock(1.5, closes=december(lambda i: 999999.9999 if i == 3 else None)),
        "HOLES": stock(1.5, closes=december(lambda i: 999999.9999 if i > 5 else None)),
        "FLIP": stock(1.5, closes=december(lambda i: 4000.0 if i in (4, 5, 11) else None)),
        "CRASH": stock(95, closes=december(lambda i: 0.5 if i >= 14 else None)),              # a 95% fall that stays
        "JUMP": stock(2, closes=december(lambda i: 5000.0 if i >= 18 else None)),
    })
    s = sample(fake, lake, {**SETTINGS, "smaller": 9})
    assert members(lake)["2021"]["most_traded"] == ["CRASH", "BIG"]
    assert set(members(lake)["2021"]["smaller"]) == {"FAILS", "WINNER", "MID", "HOLE", "JUMP"}
    assert s["left_out"]["2021"] == {"placeholder prices on most days": ["HOLES"], "price jumps back and forth": ["FLIP"]}
    noted = manifest(lake)["sample"]["2021"]
    assert noted["left_out"] == s["left_out"]["2021"] and noted["placeholder_days"] == {"HOLE": 1, "HOLES": 16}
    raw = gzip.decompress(lake[0].get("raw/eodhd/bulk/2020-12-04_2022-03-01.csv.gz"))
    assert b"HOLE,US,2020-12-04,999999.9999" in raw


def test_a_split_explains_a_jump():
    def bars(*closes):
        return [(f"2020-12-{i + 1:02d}", c, 100.0, "2022-03-01") for i, c in enumerate(closes)]

    joined = [("2020-12-03", 1 / 50)]                                     # fifty old shares into one, on the third
    assert not eodhd_sample.flips(bars(1, 1, 50, 50, 2, 2), joined)       # and a real fall after it
    assert not eodhd_sample.flips(bars(1, 50, 50, 50), joined)            # listed a day late
    assert eodhd_sample.flips(bars(1, 50, 1, 1), [])
    assert not eodhd_sample.flips(bars(20, 20, 1, 1), []) and not eodhd_sample.flips(bars(10, 40, 10, 40), [])


def test_volume_is_put_back_by_the_day_each_bar_was_fetched():
    split = [("2022-03-02", 2.0)]
    bars = [("2020-12-01", 1.0, 100.0, "2022-03-01"), ("2020-12-02", 1.0, 200.0, "2022-03-03")]
    assert eodhd_sample.daily_value(bars, split, 2) == 100.0
    assert eodhd_sample.daily_value(bars, split, 5) == 0.0                # traded on fewer than half of the days


def test_split_volume_basis_handles_adjusted_unadjusted_mixed_and_cashout(lake):
    d1, d2 = date(2021, 4, 1), date(2021, 9, 1)
    stocks = {
        "BIG": stock(90),
        "SECOND": stock(80),
        # Reverse 1-for-10 UNADJUSTED (true value 10M; naive undoing would inflate to 100M and take #1!)
        "REV_UNADJ": stock(10, splits={d1: 0.1}, unadjusted_splits={d1}),
        # Reverse 1-for-10 ADJUSTED (true value 110M; safe side is 11M, history proves adjusted -> #1!)
        "REV_ADJ": stock(110, splits={d1: 0.1}),
        # Forward 10-for-1 UNADJUSTED (true value 100M; safe side is 10M, history proves unadjusted -> #2!)
        "FWD_UNADJ": stock(100, splits={d1: 10.0}, unadjusted_splits={d1}),
        # Forward 10-for-1 ADJUSTED (true value 5M; stays out of top)
        "FWD_ADJ": stock(5, splits={d1: 10.0}),
        # Mixed: forward 5-for-1 ADJUSTED then reverse 1-for-10 UNADJUSTED (true value 95M -> beats BIG=90M!)
        "MIXED": stock(95, splits={d1: 5.0, d2: 0.1}, unadjusted_splits={d2}),
        # 1-for-12,500 cash-out with NO post-split trading (true value 0.02M; naive undoing -> 250M #1!)
        "CASHOUT_STOP": stock(0.02, last=date(2021, 3, 31), splits={d1: 1 / 12500},
                              unadjusted_splits={d1}, delisted=True),
        # 1-for-12,500 cash-out with unadjusted post-split trading (true value 0.02M; naive undoing -> 250M #1!)
        "CASHOUT_UNADJ": stock(0.02, splits={d1: 1 / 12500}, unadjusted_splits={d1}),
        # Small 2-for-1 split: below 3x limit -> never fetched just to check volume basis!
        "SMALL_SPLIT": stock(4, splits={d1: 2.0}, unadjusted_splits={d1}),
        # Tiny reverse-split stock whose upper bound is still < smaller_min_daily_value -> NEVER fetched!
        "TINY_REV": stock(0.05, splits={d1: 0.1}, unadjusted_splits={d1}),
        # Mid-cap reverse-split stock definitely in `others` (v_min=2M > 1M, v_max=20M < T_lo=80M) -> NOT fetched in step 5!
        "MID_REV": stock(2, splits={d1: 0.1}, unadjusted_splits={d1}),
    }
    fake = FakeEodhd(stocks)
    settings = {**SETTINGS, "first_year": 2021, "most_traded": 3, "smaller": 0}
    s = sample(fake, lake, settings)
    assert members(lake)["2021"]["most_traded"] == ["REV_ADJ", "FWD_UNADJ", "MIXED"]
    # Neither cash-out nor unadjusted reverse split reached the top!
    for bad in ("CASHOUT_STOP", "CASHOUT_UNADJ", "REV_UNADJ"):
        assert bad not in members(lake)["2021"]["most_traded"]
    # Stocks whose place could not depend on the split were never fetched at all.
    assert fake.count("eod/TINY_REV.US") == 0
    assert fake.count("eod/MID_REV.US") == 0
    assert fake.count("eod/SMALL_SPLIT.US") == 0
    assert fake.count("eod/FWD_ADJ.US") == 0
    assert fake.count("eod/BIG.US") == 0 and fake.count("eod/SECOND.US") == 0
    # Only the 6 stocks whose place depended on resolving a large split were fetched.
    assert fake.count("eod/") == 6 and s["volume_check_calls"] == 3


def test_a_history_verdict_is_used_on_the_volumes_it_was_read_from(lake, tmp_path):
    d1 = date(2021, 4, 1)
    fake = FakeEodhd({
        "BIG": stock(90), "SECOND": stock(80),
        # The histories are adjusted, and the whole-market files are not.
        "JOINED": stock(85, splits={d1: 0.1}, bulk_volume=10), "PENNY": stock(0.04, price=0.05, splits={d1: 1 / 4000}, bulk_volume=4000),
        "SPLIT": stock(95, splits={d1: 3.0}, bulk_volume=1 / 3), "SPLIT2": stock(20, splits={d1: 3.0}, bulk_volume=3),
    })
    sample(fake, lake, {**SETTINGS, "most_traded": 4, "smaller": 1}, reports_dir=tmp_path)
    noted = manifest(lake)["sample"]["2021"]
    assert members(lake)["2021"] == {"most_traded": ["SPLIT", "BIG", "JOINED", "SECOND"], "smaller": ["SPLIT2"]}
    top = {t["code"]: (round(t["median_traded_value"] / 1e6), t["volume_basis"]) for t in noted["top_30"]}
    assert top == {"BIG": (91, "as_traded"), "SECOND": (81, "as_traded"),
                   "SPLIT": (96, "adjusted, by the history alone"), "JOINED": (86, "adjusted, by the history alone")}
    assert noted["higher_by_other_basis"] == []


def history_of(value, price, splits, seed, first=date(2010, 1, 4), last=date(2016, 12, 30)):
    """(days, closes, volumes as traded) of a made-up stock trading about `value(day)` dollars a day."""
    rng, days = random.Random(seed), sessions_between(first, last)
    close, volume = [], []
    for d in days:
        price *= math.exp(rng.gauss(0, 0.02))
        close.append(price / math.prod(r for day, r in splits.items() if day <= d))
        volume.append(value(d) / close[-1] * math.exp(rng.gauss(0, 0.4)))
    return np.array(days, dtype="datetime64[D]"), np.array(close), np.array(volume)


def december_value(bars, splits):
    """What the sample makes of December 2010, with the label of the basis."""
    listed = [(str(d), r) for d, r in splits.items()]
    verdicts = eodhd_volume.decide_splits(*bars, listed)
    month = [(str(d), c, v, "2017-01-03") for d, c, v in zip(*bars) if str(d).startswith("2010-12")]
    return (eodhd_sample.daily_value(month, listed, len(month), verdicts),
            eodhd_sample._history_basis_label(month, listed, verdicts))


@pytest.mark.parametrize("splits", [{date(2015, 6, 1): 0.1}, {date(2015, 6, 1): 3.0},
                                    {date(2014, 6, 2): 0.01, date(2015, 6, 1): 0.004}])
def test_adjusted_volume_gives_the_value_of_the_day(splits):
    days, close, traded = history_of(lambda d: 2e9, 40.0, splits, 1)
    later = np.array([math.prod(r for s, r in splits.items() if d < np.datetime64(s)) for d in days])
    value, basis = december_value((days, close, traded * later), splits)
    assert basis == "adjusted" and value == pytest.approx(2e9, rel=0.3)


def test_a_verdict_does_not_reach_back_over_a_change_of_basis():
    """Adjusted near the split, and as traded until years before it."""
    for ratio, seed in ((0.1, 2), (1 / 5000, 3)):
        splits = {date(2015, 6, 1): ratio}
        days, close, traded = history_of(lambda d: 3e4, 0.06, splits, seed)
        changed = (days >= np.datetime64("2012-03-01")) & (days < np.datetime64("2015-06-01"))
        value, basis = december_value((days, close, np.where(changed, traded * ratio, traded)), splits)
        assert basis == eodhd_sample.UNDECIDED and value == pytest.approx(3e4, rel=0.3)


def test_trading_that_grows_after_a_reverse_split_is_not_adjusted_volume():
    splits = {date(2015, 6, 1): 1 / 5000}
    for growth in (300, 1e6):                                 # far from level on either basis
        bars = history_of(lambda d: 3e4 if d < date(2015, 6, 1) else 3e4 * growth, 0.06, splits, 4)
        value, basis = december_value(bars, splits)
        assert basis == eodhd_sample.UNDECIDED and value == pytest.approx(3e4, rel=0.3)


def test_a_reading_with_more_shares_than_any_stock_trades_is_not_used_and_is_counted(lake, tmp_path):
    """Trading grows by exactly the ratio of the reverse split: no history can tell this from adjusted volume."""
    split = date(2021, 4, 1)
    sessions = sessions_between(date(2020, 1, 2), date(2022, 6, 30))
    volumes = {d: 700_000 + d.day for d in sessions}
    fake = FakeEodhd({"BIG": stock(90), "MID": stock(50),
                      "PENNY": stock(0.03, price=0.04, splits={split: 1 / 30_000}, volumes=volumes)})
    sample(fake, lake, {**SETTINGS, "smaller": 5}, reports_dir=tmp_path)
    noted = manifest(lake)["sample"]["2021"]
    assert members(lake)["2021"] == {"most_traded": ["BIG", "MID"], "smaller": []}
    assert noted["higher_by_other_basis"] == ["PENNY"]
    report = (tmp_path / "eodhd_sample.md").read_text()
    assert "Ranked by the lower volume reading, because the basis is not proven: 1\n" in report
    assert "only by the higher reading: 1 (PENNY)" in report and "mostly companies that later did a reverse split" in report


def test_parts_of_shares_prove_a_division_by_reverse_splits_only():
    def shown(volumes, splits):
        return eodhd_sample._divided_by([(f"2020-12-{i + 1:02d}", 5.0, v, "2022-03-01") for i, v in enumerate(volumes)], splits)

    whole, late, later = [70_000.0 + 77 * i for i in range(20)], ("2021-06-01", 1 / 40), ("2021-09-01", 1 / 30)
    parts = [round(v / 40, 4) for v in whole]
    assert shown(parts, [late]) == {"2021-06-01": 1 / 40}
    assert shown(whole, [late]) == shown(whole[:19] + [811.3], [late]) == {}        # one day proves nothing
    assert shown(parts, [late, ("2021-09-01", 4.0)]) == shown(parts, [("2021-09-01", 4.0)]) == {}
    assert shown([v * 1.05 for v in whole], [late, ("2021-09-01", 1.05)]) == {}     # a small stock dividend explains them
    assert eodhd_sample._divided_by([(f"2026-12-{i + 1:02d}", 5.0, v, "2028-03-01") for i, v in enumerate(parts)],
                                    [("2027-06-01", 1 / 40)]) == {}                 # trades have parts of shares since 2026
    # Of two reverse splits, only the one that must have been applied.
    assert shown(parts, [late, later]) == {"2021-06-01": 1 / 40}
    assert shown([v / 1200 for v in whole], [late, later]) == dict([late, later])


@pytest.mark.parametrize("whole_history", [False, True])          # with True only the market days have the parts
def test_parts_of_shares_settle_the_volume_of_their_own_december_over_the_verdict_at_the_split(lake, tmp_path, whole_history):
    """The volumes are divided by the split up to June 2021, and not in the months before the split."""
    split = date(2022, 2, 1)
    as_traded = {d: 47_000_000 + 1000 * d.day for d in sessions_between(date(2021, 7, 1), date(2022, 1, 31))}
    fake = FakeEodhd({"BIG": stock(90), "MID": stock(60), "LOW": stock(40),
                      "COMPANY": stock(94, price=2.0, splits={split: 1 / 150}, volumes=as_traded, whole_history=whole_history)})
    sample(fake, lake, SETTINGS, reports_dir=tmp_path)
    noted = manifest(lake)["sample"]
    assert [members(lake)[y]["most_traded"] for y in ("2021", "2022")] == [["COMPANY", "BIG"]] * 2
    top = [{t["code"]: (round(t["median_traded_value"] / 1e6), t["volume_basis"]) for t in noted[y]["top_30"]}
           for y in ("2021", "2022")]
    assert top[0]["COMPANY"] == (95, "adjusted") and top[1]["COMPANY"] == (94, "unadjusted")
    assert [noted[y]["settled_by_parts"] for y in ("2021", "2022")] == [["COMPANY"], []]
    assert "Volume basis settled by parts of shares: 1 (COMPANY)" in (tmp_path / "eodhd_sample.md").read_text()


def test_market_days_on_another_basis_prove_nothing_about_the_history(lake):
    """The history of TRADED is as traded, and the one of DIVIDED is divided up to June 2021. The market days are not."""
    split = date(2022, 2, 1)
    sessions = sessions_between(date(2020, 1, 2), date(2022, 1, 31))
    traded = {d: 47_000_000 + 1001 * d.day for d in sessions}
    late = {d: v for d, v in traded.items() if d >= date(2021, 7, 1)}
    more = {"splits": {split: 1 / 150}, "whole_history": True}
    fake = FakeEodhd({"BIG": stock(98), "MID": stock(60), "TRADED": stock(94, price=2.0, volumes=traded, bulk_volume=1 / 150, **more),
                      "DIVIDED": stock(140, price=3.0, volumes=late, bulk_volume=150.001, **more)})
    sample(fake, lake)
    noted = manifest(lake)["sample"]["2021"]
    assert members(lake)["2021"] == {"most_traded": ["BIG", "TRADED"], "smaller": ["MID"]}
    assert noted["settled_by_parts"] == []


def test_only_days_with_the_historys_volume_but_for_rounding_count():
    def bars(volumes):
        return [(f"2020-12-{i + 1:02d}", 5.0, v, "2022-03-01") for i, v in enumerate(volumes)]

    split, own = [("2021-06-01", 1 / 40)], bars([8123.0, 9456.0, 7789.0, 412_345_678.0])
    near = eodhd_sample._unrounded(own, bars([8122.7, 9456.5, 7788.4, 412_345_000.5]))
    assert [b[2] for b in near] == [8122.7, 9456.5, 412_345_000.5]
    assert eodhd_sample._divided_by(near, split) == dict(split)
    one = eodhd_sample._unrounded(own, bars([8122.7, 9460.5, 7788.4, 412_345_678.0]))
    assert eodhd_sample._divided_by(one, split) == eodhd_sample._divided_by([], split) == {}


def test_codes_the_owner_leaves_out_are_in_no_year_and_in_the_report(lake, tmp_path):
    fake = FakeEodhd(market())
    sample(fake, lake, {**SETTINGS, "leave_out": ["BIG", "NO-SUCH_old"]}, reports_dir=tmp_path)
    noted = manifest(lake)["sample"]
    assert [members(lake)[y]["most_traded"] for y in ("2021", "2022")] == [["FAILS", "MID"], ["MID", "WINNER"]]
    assert all(noted[y]["left_out"][eodhd_sample.OWNERS_CHOICE] == ["BIG"] for y in ("2021", "2022"))
    assert "listed in eodhd.sample.leave_out: 1 (BIG)" in (tmp_path / "eodhd_sample.md").read_text()
    assert not fake.count("BIG.US")


def test_the_smaller_draw_alone_still_asks_for_the_histories_it_depends_on(lake):
    fake = FakeEodhd({**market(), "JOINED": stock(2, splits={date(2021, 4, 1): 0.1}, last=date(2021, 6, 30))})
    sample(fake, lake, {**SETTINGS, "most_traded": 0, "smaller": 9})
    assert "JOINED" in members(lake)["2021"]["smaller"] and members(lake)["2021"]["most_traded"] == []


def test_later_days_only_repair_volume_bookkeeping_and_never_affect_choice_otherwise(lake):
    d1 = date(2021, 5, 3)
    # Two identical stocks in Dec 2020 (both adjusted 10-for-1 on d1), except one surges 50x in Nov 2021.
    def make(boom):
        later = {date(2021, 11, day): 50.0 for day in range(1, 30) if date(2021, 11, day).weekday() < 5} if boom else {}
        return {
            "BIG": stock(90),
            "SECOND": stock(80),
            "FAILS": stock(0.5, last=date(2021, 3, 1), delisted=True),
            "WATCH": stock(20, splits={d1: 10.0}, closes=later),
        }
    lake_a = (LocalStorage(lake[0].root / "a"), lake[1])
    lake_b = (LocalStorage(lake[0].root / "b"), lake[1])
    sample(FakeEodhd(make(False)), lake_a, {**SETTINGS, "most_traded": 2, "smaller": 1})
    sample(FakeEodhd(make(True)), lake_b, {**SETTINGS, "most_traded": 2, "smaller": 1})
    assert members(lake_a)["2021"] == members(lake_b)["2021"]


def put_market_days(storage, fake, year, mapping, *, start_day=1):
    """Write `raw/market_days` files for December of `year - 1` with as-traded close & volume.
    `mapping`: {eodhd_code: ticker_on_day or callable(day) -> ticker_on_day} for exchange-listed stocks."""
    from engine.util import gzip_bytes

    for d in sessions_between(date(year - 1, 12, start_day), date(year - 1, 12, 31)):
        rows_m = []
        for code, ticker_fn in mapping.items():
            s = fake.stocks[code]
            if not (s["first"] <= d <= s["last"]):
                continue
            cum = 1.0
            for when, ratio in (s["splits"] or {}).items():
                if when <= d:
                    cum *= ratio
            close = s["closes"].get(d, s["price"] / cum)
            vol = s["shares"] * cum * (1 + d.day / 1000) * 1.02       # slight vendor volume diff (2%)
            ticker = ticker_fn(d) if callable(ticker_fn) else ticker_fn
            rows_m.append({"T": ticker, "c": close, "v": vol})
        key = f"raw/market_days/{d.year}/{d.isoformat()}.json.gz"
        storage.put(key, gzip_bytes(json.dumps({"status": "OK", "results": rows_m}).encode()))


def test_market_days_filters_foreign_series_keeps_renames_expensive_and_otc_failures_and_settles_volume(lake):
    d1, d2 = date(2021, 5, 3), date(2021, 9, 1)
    stocks = {
        "BIG": stock(90, price=50.0),
        # Renamed before December: traded as "OLDNAME" in Dec 2020, listed as "RENAMED" in EODHD today.
        "RENAMED": stock(85, price=40.0),
        # Renamed mid-December: "MID1" through Dec 14, "MID2" from Dec 15 onward.
        "MIDRENAME": stock(75, price=35.0),
        # Expensive genuine US stock (like BRK.A / NVR): must NEVER be dropped for its price.
        "EXPENSIVE": stock(80, price=250_000.0),
        # Failed US company that moved to OTC and delisted later: today's Exchange is OTC/PINK and delisted=True!
        "OTC_FAIL": stock(70, price=25.0, last=date(2021, 6, 1), delisted=True, exchange="PINK"),
        # Foreign stock under an old US ticker: huge foreign-currency price -> huge fake traded value!
        "FOREIGN": stock(500, price=4500.0, delisted=True),
        # Large reverse 1-for-10 UNADJUSTED split: settled directly by market_days (0 history check calls!).
        "REV_UNADJ": stock(60, price=10.0, splits={d1: 0.1}, unadjusted_splits={d1}),
        # Mixed splits (5/1 adjusted + 1/10 unadjusted): also settled directly by market_days!
        "MIXED": stock(95, price=20.0, splits={d1: 5.0, d2: 0.1}, unadjusted_splits={d2}),
    }
    fake = FakeEodhd(stocks)
    put_market_days(lake[0], fake, 2021, {
        "BIG": "BIG",
        "RENAMED": "OLDNAME",
        "MIDRENAME": lambda d: "MID1" if d.day <= 14 else "MID2",
        "EXPENSIVE": "EXPENSIVE",
        "OTC_FAIL": "OTC_FAIL",
        "REV_UNADJ": "REV_UNADJ",
        "MIXED": "MIXED",
    })
    put_market_days(lake[0], fake, 2022, {
        "BIG": "BIG",
        "RENAMED": "RENAMED",
        "MIDRENAME": "MID2",
        "EXPENSIVE": "EXPENSIVE",
        "REV_UNADJ": "REV_UNADJ",
        "MIXED": "MIXED",
    })
    s = sample(fake, lake, {**SETTINGS, "most_traded": 5, "smaller": 2})
    chosen_2021 = members(lake)["2021"]["most_traded"]
    assert chosen_2021 == ["MIXED", "BIG", "RENAMED", "EXPENSIVE", "MIDRENAME"]
    assert set(members(lake)["2021"]["smaller"]) == {"OTC_FAIL", "REV_UNADJ"}
    assert "FOREIGN" not in chosen_2021 and "FOREIGN" not in members(lake)["2021"]["smaller"]
    assert s["left_out"]["2021"] == {eodhd_sample.NOT_IN_MARKET_DAYS: ["FOREIGN"]}
    # market_days settled REV_UNADJ and MIXED without any Step-5 volume-check history fetches!
    assert s["volume_check_calls"] == 0
    assert manifest(lake)["sample"]["2021"]["confirmed"] == 7
    assert manifest(lake)["sample"]["2021"]["unchecked"] == 0


# ---------- series of other exchanges ----------

def wobble(first, last, price, value_m, seed, holidays=False):
    """{"closes", "volumes"} of a made-up stock that moves every day."""
    rng = random.Random(seed)
    days = weekdays(first, last) if holidays else sessions_between(first, last)
    closes, volumes = {}, {}
    for d in days:
        price *= math.exp(rng.gauss(0, 0.02))
        closes[d] = round(price, 4)
        volumes[d] = round(value_m * 1e6 / price * math.exp(rng.gauss(0, 0.5)))
    return {"closes": closes, "volumes": volumes}


def foreign_market():
    """Two US companies, and codes that other exchanges have too."""
    span = (date(2020, 1, 2), date(2022, 2, 28))
    vn = wobble(*span, 4500, 900, 1, holidays=True)
    de = wobble(*span, 60, 700, 2, holidays=True)
    us = wobble(*span, 40, 60, 3)
    alone = wobble(*span, 30, 400, 7, holidays=True)
    later = [d for d in vn["volumes"] if d.year == 2021 and d.month < 7]
    fake = FakeEodhd({
        "BIG": stock(90), "MID": stock(50),
        # Vietnam's series; the two agree in the first half of 2021 alone, their volumes apart by a few shares.
        "SOME": stock(1, new_york=False, closes=vn["closes"],
                      volumes={d: v + 3 if d in later else v * (2 + d.day % 5) for d, v in vn["volumes"].items()}),
        # Germany's, with prices and volumes on another split basis.
        "BASIS": stock(1, new_york=False, closes={d: round(c * 20, 4) for d, c in de["closes"].items()},
                       volumes={d: v / 20 for d, v in de["volumes"].items()}),
        "ABROAD": stock(1, **us),
        "NAME": stock(1, delisted=True, **wobble(*span, 25, 55, 4)),
        "COPIED": stock(1, **wobble(*span, 70, 65, 5)),
        "ALONE": stock(1, new_york=False, **alone),
        "TINY": stock(0.5),
    })
    fake.abroad = {
        "VN": {"SOME": stock(1, **vn), "NAME": stock(1, **wobble(*span, 900, 30, 6, holidays=True))},
        "DE": {"BASIS": stock(1, delisted=True, **de), "TINY": stock(0.3, price=7.0),
               # The company's own shares, in another currency and with another volume.
               "ABROAD": stock(1, closes={d: round(c * 0.9, 4) for d, c in us["closes"].items()},
                               volumes={d: round(v / 50 * (1 + d.day % 7)) for d, v in us["volumes"].items()}),
               "COPIED": fake.stocks["COPIED"]},
    }
    # An exchange trades on its own days. COPIED is the US series under a German code instead.
    for listed in fake.abroad.values():
        for code, s in listed.items():
            listed[code] = {**s, "new_york": code == "COPIED", "last": span[1]}
    return fake


ALL_IN = {**SETTINGS, "most_traded": 9, "smaller": 0}


def test_series_of_other_exchanges_are_left_out_and_companies_listed_abroad_stay(lake, tmp_path):
    fake = foreign_market()
    s = sample(fake, lake, ALL_IN, reports_dir=tmp_path)
    for year in ("2021", "2022"):         # SOME is out in 2021 too, though its December shows no match
        noted = manifest(lake)["sample"][year]
        assert set(members(lake)[year]["most_traded"]) == {"BIG", "MID", "ABROAD", "NAME", "COPIED", "ALONE", "TINY"}
        assert noted["foreign"] == {"SOME": "SOME.VN", "BASIS": "BASIS.DE"}
        assert sorted(s["left_out"][year][eodhd_sample.FOREIGN_SERIES]) == ["BASIS", "SOME"]
        # Cleared only where another exchange has the code, and enough days of it.
        assert noted["look_foreign"] == ["ALONE"] and noted["checks"] == {"cleared": 4, "neither": 3}
        assert set(noted["confirmed_by_nothing"]) == {"BIG", "MID", "ALONE"}
    text = (tmp_path / "eodhd_sample.md").read_text()
    assert "Of the 7 most traded: 0 confirmed by the second source, 4 cleared by comparison" in text and "3 by neither" in text
    assert re.search("Confirmed by nothing, among these: .*ALONE", text)
    assert "match no other exchange: ALONE" in text
    # A list of exchanges, two symbol lists of each, and one history for each code that both have.
    assert s["foreign_calls"] == 1 + 4 + 6 and f"other exchanges: {s['foreign_calls']}" in text
    assert fake.count("FOREX") == 0 and max(fake.requests.count(r) for r in fake.requests) == 1
    assert sample(fake, lake, ALL_IN, rechoose=True)["calls"] == 0


def test_a_comparison_stopped_by_the_days_limit_goes_on_without_repeated_calls(lake, monkeypatch):
    monkeypatch.setattr(eodhd_sample, "CODES_A_FILE", 2)
    fake = foreign_market()
    fake.limit = 4400 + 2 + 9 + 9 + 1 + 4 + 3         # within the histories of other exchanges
    first = sample(fake, lake, ALL_IN)
    assert first["stopped"] and fake.count(".VN") + fake.count(".DE") == 3 and not lake[0].list("raw/eodhd/sample")
    fake.today, fake.limit = date(2022, 3, 2), 100_000
    done = sample(fake, lake, ALL_IN)
    assert not done["stopped"] and done["calls"] == 3 and set(members(lake)) == {"2021", "2022"}
    assert max(fake.requests.count(r) for r in fake.requests) == 1


def test_what_an_exchange_does_not_send_is_reported_and_never_guessed(lake, monkeypatch):
    fake = foreign_market()
    fake.fail["exchange-symbol-list/VN"] = [HttpResponse(403, b"")] * 2
    fake.fail["eod/ABROAD.DE"] = [HttpResponse(422, b"")]
    s = sample(fake, lake, ALL_IN)
    assert s["lists_unread"] == ["VN active", "VN delisted"]
    assert s["left_out"]["2021"][eodhd_sample.NOT_COMPARED] == ["ABROAD"] and "SOME" in members(lake)["2021"]["most_traded"]
    monkeypatch.setattr(eodhd_sample, "MAX_FOREIGN", 3)
    with pytest.raises(EodhdError, match="MAX_FOREIGN"):
        sample(foreign_market(), (LocalStorage(lake[0].root / "bounded"), lake[1]), ALL_IN)


def test_a_code_with_an_ending_and_an_exchange_missing_from_the_list_are_compared_too(lake):
    span = (date(2020, 1, 2), date(2022, 2, 28))
    london, moscow = wobble(*span, 60, 700, 2, holidays=True), wobble(*span, 90, 800, 3, holidays=True)

    def market():
        fake = FakeEodhd({"BIG": stock(90), "MID": stock(50), "SOME-CL": stock(1, new_york=False, **london),
                          "RUS": stock(1, new_york=False, **moscow), "RUS2": stock(1, new_york=False, **{
                              **moscow, "volumes": {d: v * 0.9 for d, v in moscow["volumes"].items()}})})
        fake.abroad = {"LSE": {"SOME": stock(1, new_york=False, last=span[1], **london)},
                       "MCX": {"RUS": stock(1, new_york=False, last=span[1], **moscow)}}
        fake.unlisted = {"MCX"}
        return fake

    settings, fake = {**ALL_IN, "extra_exchanges": ["MCX"]}, market()
    s = sample(fake, lake, settings)
    # RUS2 is the same series under a second code, which Moscow does not have.
    assert manifest(lake)["sample"]["2021"]["foreign"] == {"SOME-CL": "SOME.LSE", "RUS": "RUS.MCX", "RUS2": "RUS.MCX"}
    assert set(members(lake)["2021"]["most_traded"]) == {"BIG", "MID"} and not s["lists_unread"]
    # An exchange that EODHD does not promise can refuse its lists or its histories: noted, and no reason to stop.
    for i, (needle, answer, unread) in enumerate([
            ("exchange-symbol-list/MCX", HttpResponse(403, b""), ["MCX active", "MCX delisted"]),
            ("exchange-symbol-list/MCX", HttpResponse(404, b""), []),
            ("eod/RUS.MCX", HttpResponse(403, b""), ["MCX histories"])]):
        fake, storage = market(), (LocalStorage(lake[0].root / str(i)), lake[1])
        fake.fail[needle] = [answer] * 9
        s = sample(fake, storage, settings)
        assert s["lists_unread"] == unread and "RUS" in members(storage)["2021"]["most_traded"]
        assert manifest(storage)["sample"]["2021"]["checks"] == {"neither": 3}


def series(first, last, seed, *, price=50.0, holidays=False):
    w = wobble(first, last, price, 20, seed, holidays)
    days = sorted(w["closes"])
    return (np.array(days, dtype="datetime64[D]"), np.array([w["closes"][d] for d in days]),
            np.array([float(w["volumes"][d]) for d in days]))


def join(*parts):
    return tuple(np.concatenate(columns) for columns in zip(*parts))


def test_a_match_holds_for_its_unbroken_run_only():
    theirs = series(date(2015, 1, 1), date(2018, 12, 31), 1, price=4000, holidays=True)
    recent = tuple(column[theirs[0] >= np.datetime64("2017-01-02")] for column in theirs)
    company = series(date(2015, 1, 1), date(2016, 12, 30), 2, price=20)
    after_a_jump = eodhd_foreign.compare(join(company, recent), [], {"X.VN": theirs}, [])
    assert [r.foreign for r in eodhd_foreign.in_month(after_a_jump, 2015, 12)] == [None]
    assert "X.VN" in [r.foreign for r in eodhd_foreign.in_month(after_a_jump, 2017, 12)]
    company = series(date(2015, 1, 1), date(2016, 10, 3), 2, price=4000)
    assert [r.foreign for r in eodhd_foreign.compare(join(company, recent), [], {"X.VN": theirs}, [])] == [None, "X.VN"]
    # A listed split is no break, whether the close is as traded or adjusted already.
    for close in (theirs[1], np.where(theirs[0] < np.datetime64("2016-06-01"), theirs[1] / 40, theirs[1])):
        assert len(eodhd_foreign.split_runs((theirs[0], close, theirs[2]), [("2016-06-01", 1 / 40)])) == 1


def test_a_few_equal_days_or_too_few_common_ones_prove_nothing():
    us, other = series(date(2015, 1, 1), date(2020, 12, 31), 1), series(date(2015, 1, 1), date(2020, 12, 31), 2)
    assert eodhd_foreign.agrees(us, other) is False
    for i in range(0, len(us[0]), 60):                                    # 26 days over six years
        other[1][i], other[2][i] = us[1][i], us[2][i]
    assert eodhd_foreign.agrees(us, other) is False
    assert eodhd_foreign.agrees(us, tuple(c[:11] for c in us)) is None
    penny = (us[0], np.full(len(us[0]), 0.001), np.full(len(us[0]), 50_000.0))
    assert eodhd_foreign.agrees(penny, penny) is None                     # too coarse to tell two stocks apart
    lots = (us[0], us[1], np.full(len(us[0]), 300.0))
    assert eodhd_foreign.agrees(lots, lots) is None                       # nor are a few round lots
    # Too few common days: the stock stays, and is not called cleared.
    late = series(date(2020, 12, 28), date(2021, 12, 31), 3)
    assert [(r.foreign, r.compared) for r in eodhd_foreign.compare(us, [], {"X.VN": late, "X.DE": None}, [])] == [(None, False)]


def test_agreeing_days_are_counted_among_all_common_days_and_need_not_follow_each_other():
    days, close, volume = series(date(2015, 1, 1), date(2020, 12, 31), 1)
    other = series(date(2015, 1, 1), date(2020, 12, 31), 2)

    def agreeing(at, factors):
        bars = tuple(column.copy() for column in other)
        for i, factor in zip(at, factors):
            bars[1][i], bars[2][i] = close[i] * factor, volume[i] / factor
        return eodhd_foreign.agrees((days, close, np.where(np.isin(np.arange(len(days)), at), volume, few)), bars)

    few = 3.0                                                        # days with too few shares to be used
    assert agreeing(range(0, 300, 25), [1] * 12) is False            # 12 days, 276 common days apart
    assert agreeing(range(0, 264, 22), [1] * 12) is True             # 243 days apart
    few = volume
    assert agreeing(range(0, 130, 10), [1] * 6 + [2] + [1] * 6) is True
    assert agreeing(range(0, 130, 10), [1] * 6 + [2] * 7) is False


def test_closes_in_one_steady_ratio_are_the_same_series_whatever_the_volumes():
    span = (date(2015, 1, 1), date(2016, 12, 31))
    days, close, volume = series(*span, 1, price=15_000, holidays=True)
    other_volume = series(*span, 9, holidays=True)[2]
    for ratio in (1.0, 0.8125):
        us = (days, np.round(close * ratio, 4), other_volume)
        [run] = eodhd_foreign.compare(us, [], {"X.VN": (days, close, volume)}, [])
        assert run.foreign == "X.VN"
        # Two weeks are not enough, nor are closes that stand still.
        assert not eodhd_foreign.agrees(tuple(c[:15] for c in us), (days, close, volume))
        still = np.full(len(days), 12_000.0)
        assert not eodhd_foreign.agrees((days, still * ratio, other_volume), (days, still, volume))


@pytest.mark.parametrize("name,currency,hours,tick", [
    ("floating currency", 0.005, 0.0, 0.01), ("floating currency, other hours", 0.005, 0.5, 0.01),
    ("a peg within a band, other hours", 0.0002, 0.5, 0.05), ("an exact peg, other hours", 0.0, 0.5, 0.01)])
def test_a_companys_own_shares_or_receipts_abroad_have_no_steady_ratio(name, currency, hours, tick):
    """Ten years of many made-up listings. `hours`: how much of a day's move comes after the other close."""
    rng = np.random.default_rng(5)
    for _ in range(100):
        move = rng.normal(0, 0.015, 2500)
        price = rng.uniform(5, 100) * np.exp(np.cumsum(move - move.mean()))
        rate = 7.8 * np.exp(np.cumsum(rng.normal(0, currency, 2500)) if currency > 0.001 else rng.normal(0, currency, 2500))
        abroad = price * np.exp(-hours * move * rng.uniform(0.3, 1.7, 2500)) * rate
        us, theirs = np.round(price, 2), np.maximum(np.round(abroad / tick) * tick, tick)
        assert not eodhd_foreign._steady_ratio(us, np.log(us / theirs), 0.00005 / us + 0.00005 / theirs)


def test_a_listing_abroad_in_dollars_at_new_yorks_hours_does_not_make_a_us_company_foreign():
    days, close, volume = series(date(2015, 1, 1), date(2016, 12, 31), 1)
    there = np.isin(np.arange(len(days)) % 5, (0, 1, 2, 3))          # it does not trade there every day
    abroad = (days[there], close[there], np.round(volume[there] / 40))
    [run] = eodhd_foreign.compare((days, close, volume), [], {"X.LIM": abroad}, [])
    assert run.foreign is None and run.compared


# ---------- prices on another split basis, and two codes of one company ----------

def test_a_close_adjusted_for_a_large_reverse_split_is_left_out(lake):
    split = date(2021, 6, 1)
    adjusted = {d: 500.0 for d in weekdays(date(2020, 1, 2), date(2021, 5, 31))}
    fake = FakeEodhd({
        "BIG": stock(90), "MID": stock(50),
        # One for 1,000: 0.50 as traded. ADJUSTED sends 500 before the split as well as after it.
        "ADJUSTED": stock(40, price=0.5, splits={split: 0.001}, closes=adjusted, unadjusted_splits={split}),
        "TRADED": stock(60, price=0.5, splits={split: 0.001}, unadjusted_splits={split}),
        "STOPS": stock(70, price=0.5, splits={split: 0.001}, last=date(2021, 5, 28), unadjusted_splits={split},
                       delisted=True),
    })
    s = sample(fake, lake, {**SETTINGS, "most_traded": 3, "smaller": 0})
    assert members(lake)["2021"]["most_traded"] == ["BIG", "TRADED", "MID"]
    assert s["left_out"]["2021"] == {eodhd_sample.PRICE_ADJUSTED: ["ADJUSTED"], eodhd_sample.PRICE_UNDECIDED: ["STOPS"]}


def test_a_second_source_confirms_no_price_before_a_split_it_does_not_cover(lake):
    split = date(2020, 12, 15)
    before = [d for d in sessions_between(date(2020, 1, 2), split) if d < split]
    fake = FakeEodhd({
        "BIG": stock(90), "MID": stock(50),
        "ADJUSTED": stock(80, price=0.5, splits={split: 0.05}, closes={d: 10.0 for d in before}, unadjusted_splits={split}),
        "TRADED": stock(70, price=0.5, splits={split: 0.05}, unadjusted_splits={split})})
    put_market_days(lake[0], fake, 2021, {c: c for c in fake.stocks}, start_day=16)
    s = sample(fake, lake, {**SETTINGS, "most_traded": 4, "smaller": 0})
    assert members(lake)["2021"]["most_traded"] == ["BIG", "TRADED", "MID"]
    assert s["left_out"]["2021"] == {eodhd_sample.PRICE_ADJUSTED: ["ADJUSTED"]}
    # The same where a few of its days lie before the split, and their closes match nothing.
    fake.stocks["ADJUSTED"]["closes"] = {}
    put_market_days(lake[0], fake, 2021, {c: c for c in fake.stocks}, start_day=11)
    assert "ADJUSTED" in sample(fake, lake, {**SETTINGS, "most_traded": 4, "smaller": 0},
                                rechoose=True)["left_out"]["2021"][eodhd_sample.PRICE_ADJUSTED]


@pytest.mark.parametrize("ratio,after,basis", [
    (0.01, 95.0, "as_traded"), (0.01, 40.0, "as_traded"), (0.01, 1.1, "adjusted"), (0.01, 10.0, "undecided"),
    (10.0, 0.1, "as_traded"), (10.0, 0.9, "adjusted")])
def test_the_price_basis_is_read_from_the_jump_at_the_split(ratio, after, basis):
    days = np.arange("2021-01-04", "2021-01-24", dtype="datetime64[D]")
    close = np.r_[np.full(10, 1.0), np.full(10, after)]
    [found] = eodhd_volume.decide_splits(days, close, np.full(20, 1e5), [("2021-01-14", ratio)])
    assert found.price == basis


def test_two_codes_with_the_same_closes_count_once_and_share_classes_stay_apart():
    def bars(closes, volumes):
        return [(f"2020-12-{i + 1:02d}", c, v, "2022-03-01") for i, (c, v) in enumerate(zip(closes, volumes))]

    closes = [100.0 + i for i in range(20)]
    volumes = [1e6 + 1000 * i for i in range(20)]
    found = {"NEW": bars(closes, volumes),
             "OLD": bars([*closes[:19], 90.0], [v + 37 for v in volumes]),      # one close differs
             "PRICE": bars(closes, [v / 3 for v in volumes]),                   # the same closes, other volumes
             "STILL": bars([50.0] * 20, volumes), "STILL2": bars([50.0] * 20, [v * 1.5 for v in volumes]),
             "HALF": bars([*closes[:10], *[c + 1 for c in closes[10:]]], volumes),
             "CLASS-B": bars([c + 0.1 * (i % 5) for i, c in enumerate(closes)], volumes)}
    listed = {c: {"Name": f"Company {c}", "Isin": None, "active": c != "OLD"} for c in found}
    values = {c: sum(b[1] * b[2] for b in found[c]) for c in found}
    # A close that stands still shows nothing. OLD trades more, and NEW is the code in use.
    assert set(one_code_a_company(values, found, listed)) == {"NEW", "HALF", "CLASS-B", "STILL", "STILL2"}
    values["PRICE"] = 9 * values["NEW"]                     # the most traded code, unless one like it is listed
    assert "PRICE" in one_code_a_company(values, found, listed)


@pytest.mark.parametrize("days,differ", [(22, 0), (21, 0), (21, 2), (22, 2)])
def test_closes_that_differ_only_by_rounding_are_the_same(days, differ):
    closes = [round(31.2 + 0.37 * (i % 7) + 0.005 * (i % 2), 4) for i in range(days)]
    near = [c + (0.0001 if i % 3 else -0.0001) for i, c in enumerate(closes)]      # on both sides of half a cent
    near[3:3 + differ] = [c + 0.4 for c in near[3:3 + differ]]
    bars = {code: [(f"2020-12-{i + 1:02d}", c, v, "2022-03-01") for i, c in enumerate(found)]
            for code, found, v in [("ONE", closes, 1e6), ("TWO", near, 4e5)]}
    assert eodhd_sample._same_closes(bars) == {"ONE": {"TWO"}, "TWO": {"ONE"}}


@pytest.mark.parametrize("price,apart", [
    (143.0, [0.0] * 17 + [0.01, -0.01, 0.12, -0.13]), (143.0, [0.0] * 16 + [0.01, -0.01, 0.2]),    # a few days further apart
    (46.0, [-0.0196 + 0.0001 * (i % 9) for i in range(22)])])                                      # every day a little
def test_copies_a_little_more_than_half_a_cent_apart_are_the_same_at_higher_prices(price, apart):
    closes = [round(price + 0.61 * (i % 6) - 0.23 * (i % 4), 2) for i in range(len(apart))]
    bars = {code: [(f"2020-12-{i + 1:02d}", c, v, "2022-03-01") for i, c in enumerate(found)]
            for code, found, v in [("ONE", closes, 1e6), ("TWO", [c + a for c, a in zip(closes, apart)], 4e5)]}
    assert eodhd_sample._same_closes(bars) == {"ONE": {"TWO"}, "TWO": {"ONE"}}


def test_companies_near_ten_dollars_that_move_by_a_cent_a_day_stay_apart():
    first = [round(9.97 + 0.01 * (i % 5), 2) for i in range(22)]               # up to 10.01
    found = {"SPAC1": first, "SPAC2": [round(c + 0.01, 2) for c in first], "SPAC3": [round(c - 0.01 * (i % 2), 2) for i, c in enumerate(first)]}
    assert eodhd_sample._same_closes({code: [(f"2020-12-{i + 1:02d}", c, 1e6, "2022-03-01") for i, c in enumerate(closes)]
                                      for code, closes in found.items()}) == {}


def test_rounding_joins_no_different_penny_stocks_and_makes_no_still_price_move():
    def bars(closes, volume):
        return [(f"2020-12-{i + 1:02d}", c, volume, "2022-03-01") for i, c in enumerate(closes)]

    moves = [0.0003, 0.0004, 0.0002, 0.0003] * 5
    assert eodhd_sample._same_closes({"P1": bars(moves, 1e6), "P2": bars([c + 0.0001 for c in moves], 1e6),
                                      "P3": bars([0.0003] * 20, 1e6), "P4": bars([0.0004] * 20, 1e6),
                                      "STILL": bars([12.0] * 20, 1e6), "JITTER": bars([12.0, 11.9999] * 10, 5e6)}) == {}


def test_without_market_days_everything_is_marked_unchecked_and_expensive_stocks_stay(lake):
    # Friend's lake with no raw/market_days files at all (and also test custom neutral MarketDays interface).
    stocks = {
        "BIG": stock(90, price=50.0),
        "EXPENSIVE": stock(80, price=300_000.0),
        "FOREIGN": stock(500, price=4500.0, delisted=True),
        "MID": stock(5, price=10.0),
    }
    fake = FakeEodhd(stocks)
    s = sample(fake, lake, {**SETTINGS, "most_traded": 3, "smaller": 1})
    # Without a second source, nothing is rejected by price alone, and all 4 are marked unchecked.
    assert set(members(lake)["2021"]["most_traded"]) == {"FOREIGN", "BIG", "EXPENSIVE"}
    assert manifest(lake)["sample"]["2021"]["unchecked"] == 4
    assert manifest(lake)["sample"]["2021"]["confirmed"] == 0

    # With a custom neutral MarketDays implementation (no lake files needed), FOREIGN is rejected!
    class CustomRef:
        def day(self, ds):
            d = date.fromisoformat(ds)
            if d.year != 2020:
                return None
            return [(c, stocks[c]["price"], stocks[c]["shares"] * (1 + d.day / 1000))
                    for c in ("BIG", "EXPENSIVE", "MID")]

    lake2 = (LocalStorage(lake[0].root / "custom-ref"), lake[1])
    fake2 = FakeEodhd(stocks)
    s2 = sample(fake2, lake2, {**SETTINGS, "most_traded": 3, "smaller": 0}, market_days=CustomRef())
    assert members(lake2)["2021"]["most_traded"] == ["BIG", "EXPENSIVE", "MID"]
    assert s2["left_out"]["2021"] == {eodhd_sample.NOT_IN_MARKET_DAYS: ["FOREIGN"]}

    # Random collisions across different US tickers on different days must NOT match as one stock.
    bars = [(f"2020-12-{d:02d}", 20.0, 1000.0, "2022-03-01") for d in range(1, 11)]
    ref_random = {f"2020-12-{d:02d}": eodhd_sample._index_day([(f"OTHER_{d}", 20.0, 1000.0)]) for d in range(1, 11)}
    assert eodhd_sample.match_market_days(bars, [], ref_random)[0] is False
    # Same close with totally different volume must NOT match either.
    ref_wrong_vol = {f"2020-12-{d:02d}": eodhd_sample._index_day([("SAME", 20.0, 50_000.0)]) for d in range(1, 11)}
    assert eodhd_sample.match_market_days(bars, [], ref_wrong_vol)[0] is False


def test_rechoosing_from_stored_files_costs_zero_calls_reports_changes_and_writes_report(lake, research_instance):
    d1 = date(2021, 5, 3)
    stocks = {
        "BIG": stock(90, price=50.0, name="Big Corp"),
        "MID": stock(40, price=20.0, name="Mid Corp"),
        "FOREIGN": stock(500, price=4500.0, name="Old US Name Inc", delisted=True),
        "REV": stock(60, price=10.0, name="Reverse Split Co", splits={d1: 0.1}, unadjusted_splits={d1}),
    }
    fake = FakeEodhd(stocks)
    # First run WITHOUT market_days: FOREIGN tops 2021 and 2022.
    first = sample(fake, lake, {**SETTINGS, "most_traded": 3, "smaller": 1}, reports_dir=research_instance.reports_dir)
    assert members(lake)["2021"]["most_traded"][0] == "FOREIGN"
    assert first["rechosen_years"] == [] and first["changed_years"] == []
    report_file = research_instance.reports_dir / "eodhd_sample.md"
    assert first["report_path"] == str(report_file) and report_file.is_file()

    # Re-choosing on a LATER day with the same lake files costs ZERO calls and reports no changes.
    fake.today = date(2022, 3, 10)
    fake.requests.clear()
    same = sample(fake, lake, {**SETTINGS, "most_traded": 3, "smaller": 1},
                  rechoose=True, reports_dir=research_instance.reports_dir)
    assert same["calls"] == 0 and fake.requests == []
    assert same["rechosen_years"] == ["2021", "2022"] and same["changed_years"] == []

    # Now add raw/market_days for 2021 only (leaving 2022 unchecked) and re-choose from stored files:
    # 2021 changes (FOREIGN dropped!), 2022 stays unchanged; still ZERO calls for stored files!
    put_market_days(lake[0], fake, 2021, {"BIG": "BIG", "MID": "MID", "REV": "REV"})
    fake.requests.clear()
    changed = sample(fake, lake, {**SETTINGS, "most_traded": 3, "smaller": 1},
                     rechoose=True, reports_dir=research_instance.reports_dir)
    assert changed["rechosen_years"] == ["2021", "2022"]
    assert changed["changed_years"] == ["2021"]
    assert members(lake)["2021"]["most_traded"] == ["BIG", "REV", "MID"]
    assert fake.count("eod-bulk-last-day") == 0 and fake.count("exchange-symbol-list") == 0
    assert fake.count("splits/") == 0

    # Check every required element in the human-checkable report written to the instance.
    text = report_file.read_text(encoding="utf-8")
    assert "## 2021" in text and "## 2022" in text
    assert "Re-chosen in this run: 2021, 2022 (changed: 2021)" in text
    assert "Big Corp" in text and "Reverse Split Co" in text
    assert "| 1 | BIG | Big Corp |" in text and "| unadjusted | confirmed |" in text
    assert f"{eodhd_sample.NOT_IN_MARKET_DAYS}: 1" in text
    assert "Could not be checked: 0" in text                           # 2021 fully checked
    assert "Could not be checked: 4" in text                           # 2022 unchecked


def test_earlier_version_year_like_2022_is_automatically_chosen_again(lake):
    stocks = {
        "BIG": stock(90, price=50.0, name="Big Corp"),
        "MID": stock(40, price=20.0, name="Mid Corp"),
        "FOREIGN": stock(500, price=4500.0, name="Old US Name Inc", delisted=True),
    }
    fake = FakeEodhd(stocks)
    # Populate the raw lake with a v1-style 2022 sample (no "version" key in manifest, wrong top stock!).
    sample(fake, lake, {**SETTINGS, "first_year": 2022, "most_traded": 2, "smaller": 0})
    assert members(lake)["2022"]["most_traded"] == ["FOREIGN", "BIG"]
    raw_manifest = json.loads(lake[0].get(eodhd.MANIFEST_KEY))
    raw_manifest["sample"]["2022"].pop("version", None)                # simulate pre-fix run's manifest
    lake[0].put(eodhd.MANIFEST_KEY, json.dumps(raw_manifest).encode())
    put_market_days(lake[0], fake, 2022, {"BIG": "BIG", "MID": "MID"})

    # A plain run (rechoose=False) MUST automatically re-choose 2022 and fix its members!
    fake.today = date(2022, 3, 2)
    fake.requests.clear()
    fixed = sample(fake, lake, {**SETTINGS, "first_year": 2022, "most_traded": 2, "smaller": 0})
    assert fixed["rechosen_years"] == ["2022"] and fixed["changed_years"] == ["2022"]
    assert members(lake)["2022"]["most_traded"] == ["BIG", "MID"]
    assert manifest(lake)["sample"]["2022"]["version"] == eodhd_sample.SAMPLE_VERSION
    # Only the newly added member MID needed a history fetch (bulk, symbols, splits all reused).
    assert fake.count("eod-bulk-last-day") == 0 and fake.count("exchange-symbol-list") == 0
    # A subsequent plain run does not re-choose 2022 again.
    fake.requests.clear()
    assert sample(fake, lake, {**SETTINGS, "first_year": 2022, "most_traded": 2, "smaller": 0})["calls"] == 0


def test_a_year_whose_new_members_could_not_be_stored_is_chosen_again(lake, monkeypatch):
    fake = FakeEodhd({"BIG": stock(90), "MID": stock(40), "FOREIGN": stock(500, price=4500.0)})
    settings = {**SETTINGS, "first_year": 2022, "smaller": 0}
    sample(fake, lake, settings)
    saved = json.loads(lake[0].get(eodhd.MANIFEST_KEY))
    saved["sample"]["2022"]["version"] = 1
    lake[0].put(eodhd.MANIFEST_KEY, json.dumps(saved).encode())
    put_market_days(lake[0], fake, 2022, {"BIG": "BIG", "MID": "MID"})
    write = eodhd.RawZone.write

    def failing(self, stem, suffix, body):
        if stem.startswith("sample/"):
            raise OSError("no space")
        return write(self, stem, suffix, body)

    monkeypatch.setattr(eodhd.RawZone, "write", failing)
    with pytest.raises(OSError):
        sample(fake, lake, settings)
    monkeypatch.undo()
    monkeypatch.setattr(eodhd_sample, "MIN_BULK_ROWS", 3)
    assert manifest(lake)["sample"]["2022"]["version"] == 1 and members(lake)["2022"]["most_traded"] == ["FOREIGN", "BIG"]
    assert sample(fake, lake, settings)["changed_years"] == ["2022"] and members(lake)["2022"]["most_traded"] == ["BIG", "MID"]


def test_a_new_year_keeps_old_members_and_asks_for_split_lists_as_new_as_its_volume(lake):
    fake = FakeEodhd(market(), today=date(2021, 3, 1))
    sample(fake, lake)
    first = members(lake)
    assert list(first) == ["2021"]
    fake.today = date(2022, 3, 1)          # WINNER has split in the meantime, and MID after its December
    fake.stocks["MID"]["splits"] = {date(2022, 2, 1): 50.0}
    fake.requests.clear()
    sample(fake, lake)
    assert members(lake)["2021"] == first["2021"]
    assert members(lake)["2022"]["most_traded"] == ["BIG", "MID"] and fake.count("splits/MID") == 1
    assert fake.count("date=2020-12") == 0
    assert paired_splits(lake)                          # the new lists do not disturb the older pairs


def test_a_year_waits_for_the_last_days_of_its_december(lake):
    fake = FakeEodhd(market(), today=date(2022, 1, 1))
    for s in fake.stocks.values():
        s["last"] = min(s["last"], date(2021, 12, 30))
    real = fake.get
    fake.get = lambda url, h: real(url.replace("date=2021-12-31", "date=2021-12-30"), h)   # not published yet
    assert sample(fake, lake)["not_ready"] == [2022]
    assert list(members(lake)) == ["2021"] and "2021-12-31" not in manifest(lake)["closed_days"]


def test_refetching_replaces_what_is_older_and_never_hides_a_history_that_is_gone(lake):
    fake = FakeEodhd(market())
    sample(fake, lake)
    fake.today, n = date(2022, 5, 2), len(fake.requests)
    del fake.stocks["FAILS"]
    sample(fake, lake, refetch_before=date(2022, 5, 1))
    assert len(fake.requests) > n
    held = [load(lake, k) for k in lake[0].list("raw/eodhd/eod")]
    assert any("FAILS" in h for h in held[:-1]) and "FAILS" not in held[-1] and "BIG" in held[-1]
    with pytest.raises(ValueError, match="future"):
        sample(fake, lake, refetch_before=date(2022, 5, 3))


def test_the_draw_is_by_a_hash_of_the_code_and_takes_no_stock_under_the_minimum():
    values = {f"S{i}": 1e6 * i for i in range(1, 40)}
    chosen = choose(values, {**SETTINGS, "most_traded": 5, "smaller": 10})
    assert chosen["most_traded"] == ["S39", "S38", "S37", "S36", "S35"]
    assert len(chosen["smaller"]) == 10 and all(int(c[1:]) > 1 for c in chosen["smaller"])
    del values[chosen["smaller"][0]]
    fewer = choose(values, {**SETTINGS, "most_traded": 5, "smaller": 9})
    assert fewer["smaller"] == chosen["smaller"][1:]     # one stock leaving moves no other


# ---------- a history and its split list ----------

def paired_splits(lake):
    """{(code, day of the history): the split list fetched that day}; every history must have one."""
    lists = {}
    for key in lake[0].list("raw/eodhd/splits"):
        lists |= {(c, eodhd.fetched_on(key)): text for c, text in load(lake, key).items()}
    return {(c, eodhd.fetched_on(key)): lists[c, eodhd.fetched_on(key)]
            for key in lake[0].list("raw/eodhd/eod") for c in load(lake, key)}


def test_a_split_between_the_list_and_the_history_is_in_both_after_a_resume(lake):
    stocks = market()
    stocks["BIG"]["splits"] = {date(2022, 3, 2): 3.0}
    fake = FakeEodhd(stocks, limit=4406)                # enough for the split lists of 2022 and no history
    assert sample(fake, lake)["stopped"] and not lake[0].list("raw/eodhd/eod")
    fake.today = date(2022, 3, 2)
    second = sample(fake, lake)
    histories = paired_splits(lake)
    assert "2022-03-02,3.0" in histories["BIG", "2022-03-02"]
    assert second["calls"] == 2 * len(histories) + 1    # the lists again, the histories, and the exchanges
    assert sample(fake, lake)["calls"] == 0


def test_a_day_that_ends_between_or_during_the_two_is_noticed(lake):
    for part in ("splits/BIG", "eod/BIG"):
        fake = FakeEodhd({**market(), "GONE_old": stock(300, delisted=True, in_bulk=False)})
        storage = (LocalStorage(lake[0].root / part.replace("/", "-")), lake[1])
        real = fake.get

        def get(url, headers):
            if part in url and fake.today == date(2022, 3, 1):
                fake.today = date(2022, 3, 2)
            return real(url, headers)

        fake.get = get
        sample(fake, storage)
        assert {day for code, day in paired_splits(storage) if code == "BIG"} == {"2022-03-02"}
        assert ("GONE_old", "2022-03-01") in paired_splits(storage)


def test_no_history_is_stored_when_its_split_list_fails(lake):
    fake = FakeEodhd(market())
    sample(fake, lake)
    fake.today = date(2022, 5, 2)
    fake.fail["splits/BIG"] = [HttpResponse(500, b"")] * 6
    s = sample(fake, lake, refetch_before=date(2022, 5, 1))
    assert "BIG" in s["failed"]["splits"] and ("BIG", "2022-05-02") not in paired_splits(lake)
    assert ("BIG", "2022-03-01") in paired_splits(lake) and not s["no_history"]


# ---------- stopping and going on ----------

def test_an_interrupted_run_goes_on_without_asking_again(lake, monkeypatch):
    monkeypatch.setattr(eodhd_sample, "CODES_A_FILE", 2)
    fake = FakeEodhd(market())
    fake.fail["splits/WINNER"] = [KeyboardInterrupt()]
    monkeypatch.setattr(eodhd.Manifest, "save", lambda self: None)     # killed: not even the manifest is saved
    with pytest.raises(KeyboardInterrupt):
        sample(fake, lake)
    monkeypatch.undo()
    monkeypatch.setattr(eodhd_sample, "CODES_A_FILE", 2)
    done = len(fake.requests)
    s = sample(fake, lake)
    assert not s["stopped"] and members(lake)["2021"]["most_traded"] == ["BIG", "FAILS"]
    asked = [r for r in fake.requests if "2020-12-25" not in r]        # only the holiday was in the lost manifest
    assert len(asked) - len(set(asked)) <= 2 and len(fake.requests) > done
    assert set(manifest(lake)["files"]) == set(lake[0].list("raw/eodhd")) - {eodhd.MANIFEST_KEY}


def test_a_run_stops_before_the_days_limit_and_goes_on_the_next_day(lake):
    fake = FakeEodhd(market(), limit=3000)
    fake.used = 100                                     # another program's
    first = sample(fake, lake, keep_calls=150)
    assert "2800 of the day's 3000" in first["stopped"] and first["calls"] == 2700 and fake.used == 2800
    assert not lake[0].list("raw/eodhd/sample")
    fake.today += timedelta(days=1)                     # `user` still shows yesterday's count
    second = sample(fake, lake, keep_calls=150)
    assert not second["stopped"] and second["calls"] < 2000 and set(members(lake)) == {"2021", "2022"}
    assert max(fake.requests.count(r) for r in fake.requests) == 1


def test_calls_of_other_programs_are_noticed_and_402_stops_the_run(lake, monkeypatch):
    monkeypatch.setattr(eodhd, "RECOUNT_AFTER", 500)
    fake = FakeEodhd(market(), limit=10_000)
    client = client_of(fake)
    for _ in range(5):
        client.get("eod-bulk-last-day/US", "x", 100, date="2020-12-01")
    fake.used = 9_990                                   # this client alone has used 500
    with pytest.raises(eodhd.DailyLimitReached, match="9990 of the day's 10000"):
        client.get("eod-bulk-last-day/US", "x", 100, date="2020-12-01")
    fake = FakeEodhd(market())
    fake.fail["splits/"] = [HttpResponse(402, b"API Rate Limit Exceeded")]
    assert "used up" in sample(fake, lake)["stopped"]


def test_requests_are_spaced_and_a_429_waits_as_told():
    fake, sleeps = FakeEodhd(market()), []
    fake.fail["eod/BIG"] = [HttpResponse(429, b"", {"Retry-After": "40"}), TransportError("reset"),
                            http.client.IncompleteRead(b"")]
    client = EodhdClient(KEY, fake, sleep=sleeps.append, clock=lambda: 0.0,
                         now=lambda: datetime(2022, 3, 1, tzinfo=timezone.utc))
    assert client.get("eod/BIG.US", "x", 1).startswith(b"Date")
    assert 40 in sleeps and client.calls == 4            # failed requests are charged too
    assert [round(s * 15) for s in sleeps if s < 1] == [1, 2, 3, 4]


# ---------- one-minute bars ----------

def test_minute_bars_are_asked_for_in_pieces_and_empty_ones_only_once(lake):
    fake = FakeEodhd()
    fake.bars_from = {"OLD": date(2020, 1, 1), "NEW": date(2021, 1, 10)}
    s = intraday(fake, lake, ["OLD", "NEW", "NONE"], date(2020, 1, 1), date(2021, 2, 28))
    assert s["no_bars"] == ["NONE"] and s["calls"] == 3 * 4 * 5
    keys = lake[0].list("raw/eodhd/intraday_1m")
    assert "raw/eodhd/intraday_1m/OLD/2020-01-01_2020-04-29.csv.gz" in keys
    assert [k for k in keys if "/NEW/" in k] == ["raw/eodhd/intraday_1m/NEW/2020-12-26_2021-02-28.csv.gz"]
    midnight = int(datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp())
    assert fake.count(f"from={midnight}&to={midnight + 120 * 86400 - 1}") == 3          # whole UTC days
    assert intraday(fake, lake, ["OLD", "NEW", "NONE"], date(2020, 1, 1), date(2021, 2, 28))["calls"] == 0
    assert intraday(fake, lake, ["NEW"], date(2019, 12, 1), date(2021, 3, 31))["calls"] == 10   # both ends


def test_minute_bars_resume_after_the_limit_and_keep_what_other_requests_got(lake):
    fake = FakeEodhd(limit=12)
    fake.bars_from = {"OLD": date(2020, 1, 1)}
    args = (["OLD"], date(2020, 1, 1), date(2021, 2, 28))
    assert intraday(fake, lake, *args)["stopped"]
    fake.today += timedelta(days=1)
    fake.fail["intraday/OLD"] = [HttpResponse(422, b"")]        # one of the two pieces left
    assert "422" in intraday(fake, lake, *args)["failed_ranges"][0]
    fake.limit = 1000
    s = intraday(fake, lake, *args)
    assert s["calls"] == 5 and len(lake[0].list("raw/eodhd/intraday_1m")) == 4
    with pytest.raises(ValueError, match="3 days ago"):
        intraday(fake, lake, ["OLD"], date(2020, 1, 1), fake.today)


def test_a_failed_piece_does_not_hide_the_limit_and_an_unanswered_one_is_not_called_empty(lake):
    fake = FakeEodhd(limit=12)
    fake.fail["intraday/"] = [HttpResponse(422, b"")]
    s = intraday(fake, lake, ["NONE"], date(2020, 1, 1), date(2021, 2, 28))
    assert s["stopped"] and "422" in s["failed_ranges"][0] and s["no_bars"] == []
    fake.limit = 1000
    assert intraday(fake, lake, ["NONE"], date(2020, 1, 1), date(2021, 2, 28))["no_bars"] == ["NONE"]


# ---------- the key ----------

def test_the_key_is_in_no_message_and_no_file(lake, research_instance, monkeypatch, capsys):
    fake = FakeEodhd(market())
    sample(fake, lake)
    for key in lake[0].list("raw/eodhd"):
        body = lake[0].get(key)
        assert KEY.encode() not in (gzip.decompress(body) if key.endswith(".gz") else body)
    bad = [HttpResponse(401, KEY.encode()), HttpResponse(422, KEY.encode()), HttpResponse(200, KEY.encode()),
           http.client.InvalidURL(f"bad {KEY}")]
    for answer in bad:
        fake.fail["eod/BIG"] = [answer] * 6
        with pytest.raises(EodhdError) as e:
            client_of(fake).get("eod/BIG.US", "eod of BIG", 1)
        assert KEY not in str(e.value) and "api_token" not in str(e.value)
    with pytest.raises(EodhdError, match="https"):
        EodhdClient(KEY, fake, base_url="http://eodhd.com/api")

    monkeypatch.setenv("EODHD_API_KEY", KEY)
    monkeypatch.setattr(eodhd, "UrllibTransport", lambda: fake)
    monkeypatch.setattr(eodhd, "_utc_now", lambda: datetime(2022, 3, 1, tzinfo=timezone.utc))
    fake.fail = {"": [HttpResponse(403, KEY.encode())]}
    where = ["--instance", str(research_instance.path)]
    assert cli.main(["ingest", "eodhd-intraday", "--ticker", "SPY", *where]) == 2
    said = capsys.readouterr()
    assert "check EODHD_API_KEY" in said.err and KEY not in said.err + said.out


def test_a_refused_key_stops_at_once(lake):
    fake = FakeEodhd(market())
    fake.fail["eod-bulk"] = [HttpResponse(401, b"")] * 999
    with pytest.raises(EodhdAuthError):
        sample(fake, lake)
    assert len(fake.requests) <= eodhd.WORKERS


# ---------- settings and commands ----------

def test_the_commands_report_and_a_stopped_run_exits_1(research_instance, monkeypatch, capsys):
    fake = FakeEodhd({**market(), "NOLIST": stock(900, splits=None)}, limit=5500)
    monkeypatch.setenv("EODHD_API_KEY", KEY)
    monkeypatch.setattr(eodhd, "UrllibTransport", lambda: fake)
    monkeypatch.setattr(eodhd, "_utc_now", lambda: datetime(2022, 3, 1, tzinfo=timezone.utc))
    monkeypatch.setattr(eodhd, "REQUESTS_A_MINUTE", 1e9)
    monkeypatch.setattr(eodhd_sample, "DEFAULTS", SETTINGS)
    monkeypatch.setattr(type(research_instance), "data_settings", {"eodhd": {"keep_calls": 1000}})
    where = ["--instance", str(research_instance.path)]
    assert cli.main(["ingest", "eodhd-sample", *where]) == 0
    out = capsys.readouterr().out
    assert "chosen for 2 years, 2 of them now" in out and "2021: left out of the ranking, no usable split list: 1 (NOLIST)" in out and "NOLIST" in out
    assert re.search(r"44\d\d EODHD calls used", out)
    report_path = research_instance.reports_dir / "eodhd_sample.md"
    assert f"Report: {report_path}" in out and report_path.is_file()
    # CLI --rechoose runs from stored files with zero calls and reports what changed.
    assert cli.main(["ingest", "eodhd-sample", "--rechoose", *where]) == 0
    re_out = capsys.readouterr().out
    assert "Re-chosen: 2021, 2022; changed: none." in re_out and "0 EODHD calls used" in re_out
    assert cli.main(["ingest", "eodhd-intraday", "--ticker", "SPY", "--to", "2022-02-20", *where]) == 1
    assert "Run the same command again after midnight UTC" in capsys.readouterr().out


def test_settings_are_checked_and_the_template_holds_the_defaults(research_instance):
    assert sample_settings(research_instance.data_settings["eodhd"]["sample"]) == eodhd_sample.DEFAULTS == sample_settings(None)
    for bad in ({"extra_exchanges": "MCX"}, {"extra_exchanges": ["../x"]}, {"leave_out": "BIG"},
                {"leave_out": [True]}, {"leave_out": ["A B"]}, {"leave_out": None}, {"most_traded": -1}, {"smaller": "many"}, {"typo": 1}, {"first_year": 0}, [1]):
        with pytest.raises(ConfigError):
            sample_settings(bad)
