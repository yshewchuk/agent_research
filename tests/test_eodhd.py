"""EODHD's downloads, against a fake that behaves as EODHD was found to on 2026-12-23. All made up."""
import gzip
import http.client
import json
import re
import threading
import urllib.parse
from datetime import date, datetime, timedelta, timezone

import pytest

from engine import cli
from engine.cache import Cache
from engine.config import ConfigError
from engine.ingest import eodhd, eodhd_sample
from engine.ingest.eodhd import EodhdAuthError, EodhdClient, EodhdError
from engine.ingest.eodhd_intraday import ingest_eodhd_intraday
from engine.ingest.eodhd_sample import choose, ingest_eodhd_sample, one_code_a_company, sample_settings
from engine.ingest.massive import HttpResponse, TransportError
from engine.storage import LocalStorage
from engine.util import weekdays

KEY = "made-up-key-0123"
HOLIDAY = date(2020, 12, 25)
SETTINGS = {"first_year": 2021, "most_traded": 2, "smaller": 1, "smaller_min_daily_value": 1_000_000}
DEFAULT_MIN_BULK_ROWS = eodhd_sample.MIN_BULK_ROWS


def stock(value_m, price=10.0, first=date(2020, 1, 2), last=date(2022, 6, 30), **more):
    """A stock trading `value_m` million a day as traded."""
    return {"price": price, "shares": value_m * 1e6 / price, "first": first, "last": last, "splits": {},
            "unadjusted_splits": set(), "closes": {}, "kind": "Common Stock", "name": None, "isin": None,
            "delisted": False, "in_bulk": True, "exchange": "NYSE", **more}


class FakeEodhd:
    def __init__(self, stocks=None, today=date(2022, 3, 1), limit=100_000):
        self.stocks, self.today, self.limit = stocks or {}, today, limit
        self.used, self.used_day = 0, today
        self.lock = threading.Lock()
        self.requests: list[str] = []          # path and query, without the key
        self.fail: dict[str, list] = {}        # part of a request: answers to give first
        self.bars_from: dict[str, date] = {}   # first day of one-minute bars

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
        if kind == "exchange-symbol-list":
            return self.answer(json.dumps([
                {"Code": c, "Name": s["name"] or f"Company {c}", "Type": s["kind"], "Isin": s["isin"],
                 "Exchange": s["exchange"]}
                for c, s in self.stocks.items() if s["delisted"] == (q.get("delisted") == "1")]))
        if kind == "eod-bulk-last-day":
            day = date.fromisoformat(q["date"])
            while day == HOLIDAY or day.weekday() > 4:
                day -= timedelta(days=1)
            return self.answer("Code,Ex,Date,Open,High,Low,Close,Adjusted_close,Volume\n" + "".join(
                f"{c},US,{self.row(s, day)}\n" for c, s in self.stocks.items()
                if s["in_bulk"] and s["first"] <= day <= s["last"]))
        code = name.removesuffix(".US")
        if kind == "intraday":
            return self.intraday(code, int(q["from"]), int(q["to"]))
        s = self.stocks.get(code)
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
            self.row(s, d) + "\n" for d in weekdays(s["first"], s["last"]) if d != HOLIDAY))

    @staticmethod
    def answer(text):
        return HttpResponse(200, text.encode())

    def row(self, s, day):
        """Price as traded; volume adjusted for later splits unless listed in `unadjusted_splits`."""
        cum = 1.0
        for when, ratio in (s["splits"] or {}).items():
            if when <= day:
                cum *= ratio
        shares = s["shares"] * cum * (1 + day.day / 1000)
        for when, ratio in (s["splits"] or {}).items():
            if day < when <= self.today and when not in s["unadjusted_splits"]:
                shares *= ratio
        close = s["closes"].get(day, s["price"] / cum)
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
    assert s["calls"] == fake.used == december_days * 100 + 2 + 5 + histories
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
    bars = {c: [(f"2020-12-{d:02d}", 10.0, v * d, "2022-03-01") for d in range(1, 9)] for c, v in
            {"NEW": 1, "OLDQ": 1, "GOOA": 3, "GOOB": 2, "XA": 5, "XB": 4, "S1": 7, "S2": 8}.items()}
    listed = {c: {"Name": n, "Isin": i, "active": a} for c, n, i, a in [
        ("NEW", "Renamed Inc", None, True), ("OLDQ", "Former Inc", None, False),               # the same bars
        ("GOOA", "Letters Inc Class A", "US02079K3059", True), ("GOOB", "Letters C", "US02079K1079", True),
        ("XA", "Twice Corp", None, False), ("XB", "TWICE Corp.", "CA0000000001", False),
        ("S1", "One", "KY0000000001", True), ("S2", "Two", "KY0000000002", True)]}
    values = {c: sum(bar[1] * bar[2] for bar in b) for c, b in bars.items()}
    assert set(one_code_a_company(values, bars, listed)) == {"NEW", "GOOA", "XA", "S1", "S2"}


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
    # Only the 6 stocks whose place depended on resolving a large split were fetched in volume check.
    assert s["volume_check_calls"] == fake.count("eod/") == 6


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
    from engine.sessions import sessions_between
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


def test_foreign_series_propagates_to_earlier_years_without_dropping_failed_otc_or_expensive_stocks(lake):
    # Years 2016 (Dec 2015: no market_days) and 2017 (Dec 2016: market_days starts Dec 22, 6 sessions!).
    d_split = date(2016, 6, 1)
    otc_crash_2016 = {date(2016, 12, day): 0.30 for day in range(1, 32) if date(2016, 12, day).weekday() < 5}
    stocks = {
        "BIG": stock(90, price=50.0, first=date(2015, 1, 2), last=date(2017, 6, 30)),
        "EXPENSIVE": stock(80, price=250_000.0, first=date(2015, 1, 2), last=date(2017, 6, 30)),
        # Genuine NYSE stock in Dec 2015 ($20, 70M/day) that failed and crashed to OTC ($0.30) by Dec 2016!
        "FELL_TO_OTC": stock(70, price=20.0, first=date(2015, 1, 2), last=date(2017, 6, 30),
                             closes=otc_crash_2016, delisted=True, exchange="PINK"),
        # Continuous foreign series under a US ticker: 5000 in Dec 2015 and 2500 after 2/1 split in Dec 2016.
        "FOREIGN": stock(500, price=5000.0, first=date(2015, 1, 2), last=date(2017, 6, 30),
                         splits={d_split: 2.0}, delisted=True),
        # Reused ticker: genuine US stock at $20 in Dec 2015, switched to unrelated 5000 foreign series in Dec 2016.
        "SWITCHED": stock(60, price=20.0, first=date(2015, 1, 2), last=date(2017, 6, 30),
                          closes={date(2016, 12, d): 5000.0 for d in range(1, 32) if date(2016, 12, d).weekday() < 5}),
    }
    fake = FakeEodhd(stocks, today=date(2017, 3, 1))
    # Whole-market days only exist from 2016-12-22 onward (mirroring the real lake!).
    put_market_days(lake[0], fake, 2017, {"BIG": "BIG", "EXPENSIVE": "EXPENSIVE"}, start_day=22)
    s = sample(fake, lake, {**SETTINGS, "first_year": 2016, "most_traded": 4, "smaller": 1})
    # In 2017 (checked): only BIG and EXPENSIVE match market_days; FOREIGN, FELL_TO_OTC, SWITCHED fail.
    assert members(lake)["2017"]["most_traded"] == ["BIG", "EXPENSIVE"]
    assert set(s["left_out"]["2017"][eodhd_sample.NOT_IN_MARKET_DAYS]) == {"FELL_TO_OTC", "FOREIGN", "SWITCHED"}
    # In 2016 (unchecked): FOREIGN is left out as the same continuous foreign series!
    # FELL_TO_OTC (crashed to $0.30 OTC), SWITCHED (250x jump), and EXPENSIVE (confirmed in 2017) are ALL KEPT!
    assert members(lake)["2016"]["most_traded"] == ["BIG", "EXPENSIVE", "FELL_TO_OTC", "SWITCHED"]
    assert s["left_out"]["2016"] == {eodhd_sample.FOREIGN_SERIES: ["FOREIGN"]}
    assert manifest(lake)["sample"]["2016"]["unchecked"] == 4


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
    assert "| 1 | BIG | Big Corp |" in text and "| unadjusted | yes |" in text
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
    fake = FakeEodhd(stocks, limit=4407)                # enough for every split list and no history
    assert sample(fake, lake)["stopped"] and not lake[0].list("raw/eodhd/eod")
    fake.today = date(2022, 3, 2)
    second = sample(fake, lake)
    histories = paired_splits(lake)
    assert "2022-03-02,3.0" in histories["BIG", "2022-03-02"]
    assert second["calls"] == 2 * len(histories)        # the lists again, and the histories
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
    for bad in ({"most_traded": -1}, {"smaller": "many"}, {"typo": 1}, {"first_year": 0}, [1]):
        with pytest.raises(ConfigError):
            sample_settings(bad)
