"""The small daily sources, offline: prices from EODHD, Treasury auctions, the stress index and the holidays of foreign exchanges
(engine/ingest/prices.py, auctions.py, stress.py, foreign_holidays.py, and daily_files.py, which they share). Every file and answer
here is made up, in the shape that the source uses."""
import gzip
import http.client
import json
from datetime import date, datetime, timedelta, timezone
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import pytest
import yaml

from engine import cli, staticcheck, tools
from engine import series as series_rules
from engine.agents.toolserver import tool_definitions
from engine.cache import Cache
from engine.config import ConfigError, Instance
from engine.curated import build_curated, load_index, read_dataset
from engine.ingest import auctions, daily_files, foreign_holidays, prices, stress
from engine.ingest.daily_files import PublicFiles, SourceError
from engine.ingest.eodhd import EodhdClient
from engine.ingest.events import sessions_between
from engine.ingest.massive import HttpResponse, TransportError
from engine.instance import TEMPLATES, init_instance
from engine.quality import Report, check_series
from engine.runs import end_run, open_run, start_run
from engine.sandbox import lockdown
from engine.storage import LocalStorage, open_storage
from engine.tools.kept_values import KeptValues
from engine.tools.signals import registered_values
from tests.helpers import populate
from tests.stores import set_config, write_store
from tests.synth import bars_frame, dividends_frame, random_walk, splits_frame, trading_days

THROUGH, TODAY = date(2022, 3, 1), date(2022, 3, 2)
KEY = "made-up-key-0000"
needs_sandbox = pytest.mark.skipif(not lockdown.support()["ok"], reason="requires runner isolation")
CODES = {"GOLD": "GLD.US", "USDKRW": "USDKRW.FOREX"}


class Fake:
    """Answers by the last part of the path, or by a part of the address: bytes for a 200, a status, or an exception."""

    def __init__(self, answers=None):
        self.answers, self.asked = dict(answers or {}), []

    def get(self, url, headers):
        self.asked.append({k: v[0] for k, v in parse_qs(urlparse(url).query).items()} | {"path": urlparse(url).path.rsplit("/", 1)[-1]})
        if self.asked[-1]["path"] == "user":                           # EODHD's count of the day's calls, which costs none
            self.asked.pop()
            return HttpResponse(200, b'{"apiRequests": 0, "apiRequestsDate": "2022-03-02", "dailyRateLimit": 100000}')
        answer = next((a for name, a in self.answers.items() if name in url), 404)
        if isinstance(answer, list):
            answer = answer.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return HttpResponse(answer, b"") if isinstance(answer, int) else HttpResponse(200, answer)


def eodhd_client(fake) -> EodhdClient:
    return EodhdClient(KEY, fake, sleep=lambda s: None, clock=lambda: 0.0, keep_calls=0,
                       now=lambda: datetime(2022, 3, 2, tzinfo=timezone.utc))


def files_client(fake, sleeps=None) -> PublicFiles:
    return PublicFiles(fake, sleep=(sleeps if sleeps is not None else []).append)


def eod(*rows) -> bytes:
    return ("Date,Open,High,Low,Close,Adjusted_close,Volume\n" + "".join(f"{d},1,2,0.5,999,{v},10\n" for d, v in rows)).encode()


@pytest.fixture
def lake(research_instance, tmp_path):
    return LocalStorage(tmp_path / "lake"), Cache(research_instance)


def of(frame, name, column="value") -> pd.Series:
    return frame[frame.ticker == name].set_index("date")[column]


# ---------- prices ----------

def daily_prices(lake, fake, through=THROUGH, codes=CODES, today=TODAY):
    return prices.ingest_prices(eodhd_client(fake), *lake, codes, through, today)


def test_a_price_is_an_index_that_no_later_adjustment_changes(lake):
    days = sessions_between(date(2022, 2, 14), date(2022, 3, 2))
    first = Fake({"GLD.US": eod(*((d, 50 + i) for i, d in enumerate(days[:-2])))})
    assert daily_prices(lake, first, days[-3], {"GOLD": "GLD.US"})["behind"] == []
    assert first.asked == [{"api_token": KEY, "fmt": "csv", "to": str(days[-3]), "path": "GLD.US"}]
    before = of(prices.curated(lake[0])[0], "GOLD")
    assert before.iloc[0] == 100 and before.iloc[1] == pytest.approx(102)
    # a payout later: the whole history is adjusted anew, and the newest day on record corrected
    again = [(d, (50 + i) * 0.4) for i, d in enumerate(days)]
    again[-3] = (days[-3], 30.0)
    second = Fake({"GLD.US": eod(*again[3:])})
    daily_prices(lake, second, days[-1], {"GOLD": "GLD.US"})
    assert second.asked[0]["from"] == str(days[-3] - timedelta(days=prices.OVERLAP)) and second.asked[0]["to"] == str(days[-1])
    frame, entries, _ = prices.curated(lake[0])
    now = of(frame, "GOLD")
    assert now[before.index].tolist() == before.tolist() and now[days[-1]] == pytest.approx(before.iloc[0] * (50 + len(days) - 1) / 50)
    assert (frame["known_date"] == frame["date"]).all() and entries["GOLD"]["known"] == series_rules.SAME_DAY
    assert "not the gold price itself" in entries["GOLD"]["what"] and entries["GOLD"]["last_day"] == str(days[-1])
    asked = len(second.asked)
    assert daily_prices(lake, second, days[-1], {"GOLD": "GLD.US"})["up_to_date"] == 1 and len(second.asked) == asked
    assert KEY.encode() not in b"".join(lake[0].get(k) for k in lake[0].list())


def test_a_spot_rate_is_asked_for_a_day_late_and_read_from_the_next_session(lake):
    # Monday 21 February 2022 was a holiday in New York
    rows = eod(*((date(2022, 2, 16) + timedelta(days=i), 1200 + i) for i in range(8)))
    fake = Fake({"USDKRW.FOREX": rows})
    daily_prices(lake, fake, date(2022, 2, 22), {"USDKRW": "USDKRW.FOREX"})
    assert fake.asked[0]["to"] == "2022-02-21"                         # the row of the 22nd can still be moving: it is not stored
    frame, entries, _ = prices.curated(lake[0])
    known = of(frame, "USDKRW", "known_date")
    assert {str(d)[8:]: str(k)[8:] for d, k in known.items()} == {"16": "17", "17": "18", "18": "22", "21": "22"}       # no weekend
    assert entries["USDKRW"]["known"] == prices.KNOWN_NEXT


def test_a_rate_begins_in_2000_whatever_came_before(lake):
    """Before that a spot rate can change its level a million times over and have no value for months."""
    rows = [(date(1989, 11, 10), 2.6e-3), (date(1989, 11, 13), 2600.0), (date(1999, 12, 31), 9.5), (date(2000, 1, 3), 9.4), (date(2000, 1, 4), 4.7 * 2.02)]
    daily_prices(lake, Fake({"USDKRW": eod(*rows)}), date(2000, 1, 5), {"USDKRW": "USDKRW.FOREX"})
    frame, entries, _ = prices.curated(lake[0])
    assert of(frame, "USDKRW").tolist() == pytest.approx([100, 101]) and entries["USDKRW"]["first_day"] == "2000-01-03"
    assert "left_out" not in entries["USDKRW"]


@pytest.mark.parametrize("code, moves, out", [
    ("USDKRW.FOREX", (1.10, 0.93, 1.13, 0.90), []),                    # the won in October 2008
    ("USDGBP.FOREX", (1.08,), []), ("USO.US", (0.75, 0.9, 1.25), []),
    ("USDKRW.FOREX", (1.4, 1 / 1.4, 1.0), [1]),                        # one wrong day, left out
    ("USDKRW.FOREX", (1.4, 1.01, 1.0), [1]),                           # a new level: the next day confirms it
    ("USDKRW.FOREX", (1.4, 1.4, 1 / 1.96, 1.0), [1, 2]), ("USO.US", (0.1, 10.0, 1.0), [1])])
def test_only_days_that_no_market_has_had_are_left_out_and_later_days_do_not_matter(code, moves, out):
    days, level = [(date(2022, 1, 3), 100.0)], 100.0
    for i, move in enumerate(moves, 1):
        days.append((date(2022, 1, 3) + timedelta(days=i), level := level * move))
    index, left = prices.chained([eod(*days).decode()], code)
    assert left == [days[i][0] for i in out] and index == pytest.approx({d: v for d, v in days if d not in left})
    for n in range(1, len(days)):                                      # what a day was judged to be never changes
        shorter, fewer = prices.chained([eod(*days[:n]).decode()], code)
        assert shorter == {d: index[d] for d, _ in days[:n] if d in index} and fewer == [d for d in left if d <= days[n - 1][0]]
        assert prices.chained([eod(*days[:n]).decode(), eod(*days).decode()], code) == (index, left)


def test_one_code_that_fails_keeps_the_others(lake):
    day = str(THROUGH)
    for answer, message in ((404, "no history of USDKRW.FOREX"), (b"[]", "holds no prices"), (b"<html>", "not the CSV file")):
        with pytest.raises(Exception, match=message) as error:
            daily_prices(lake, Fake({"GLD.US": eod((day, 5)), "USDKRW": answer}))
        assert KEY not in str(error.value)
        assert set(prices.curated(lake[0])[1]) == {"GOLD"}
    fake = Fake({"GLD.US": eod((day, 5)), "USDKRW": eod(("2022-02-28", 1200))})
    assert daily_prices(lake, fake)["behind"] == [] and [a["path"] for a in fake.asked] == ["USDKRW.FOREX"]
    late = daily_prices(lake, Fake({"GLD.US": eod((day, 5)), "USDKRW": eod(("2022-02-28", 1200))}), date(2022, 3, 3))
    assert late["behind"] == ["GLD.US", "USDKRW.FOREX"] and late["unchanged"] == 2       # not there yet: not an error
    with pytest.raises(SourceError, match="none of the days on record"):        # a history cut off would not join on
        daily_prices(lake, Fake({"GLD.US": eod(("2022-03-03", 5)), "USDKRW": eod(("2022-02-28", 1200))}), date(2022, 3, 3))


def test_the_codes_are_the_owners_and_are_checked():
    template = yaml.safe_load((TEMPLATES / "config/data.yaml").read_text())["series"]["prices"]
    assert template["download"] is False and template["codes"] == prices.codes_of({}) == prices.CODES
    assert set(prices.WHAT) == set(prices.CODES.values())
    assert prices.codes_of({"codes": {"SILVER": "SLV.US"}}) == {"SILVER": "SLV.US"}
    for bad in (["GLD.US"], {"gold": "GLD.US"}, {"GOLD": "GLD"}, {"GOLD": "../GLD.US"}, {"GOLD": 5}):
        with pytest.raises(ConfigError, match="series.prices.codes"):
            prices.codes_of({"codes": bad})


# ---------- Treasury auctions ----------

def past(announced, held, term="10-Year", kind="Note", **more) -> dict:
    return {"announcemt_date": announced, "auction_date": held, "issue_date": held, "security_type": kind, "security_term": term,
            "original_security_term": term, "reopening": "No", "inflation_index_security": "No", "floating_rate": "No", **more}


def history(*rows, pages=1) -> bytes:
    return json.dumps({"data": rows, "meta": {"total-pages": pages}}).encode()


def planned(announced, held, term="10-Year", kind="NOTE", tips="N", floating="N") -> str:
    return (f"<AuctionCalendarDate><AuctionDate>{held}</AuctionDate><AnnouncementDate>{announced}</AnnouncementDate><SecurityType>{kind}"
            f"</SecurityType><SecurityTermWeekYear>{term}</SecurityTermWeekYear><TIPS>{tips}</TIPS><FloatingRate>{floating}</FloatingRate>"
            "</AuctionCalendarDate>")


def calendar(first, last, *rows) -> bytes:
    """A tentative schedule. It also lists holidays, which have no auction, and bills."""
    return (f"<AuctionCalendar><StartDate>{first}</StartDate><EndDate>{last}</EndDate><AuctionCalendarDate><HolidayDate>{first}"
            f"</HolidayDate></AuctionCalendarDate>{planned(first, first, '4-Week', 'BILL')}{''.join(rows)}</AuctionCalendar>").encode()


def ask_auctions(lake, past_, plan, through=THROUGH):
    return auctions.ingest_auctions(files_client(Fake({"auctions_query": past_, "Schedule": plan})), *lake, {}, through, TODAY)


def test_an_auction_counts_from_its_announcement_in_the_history_and_in_the_schedule_alike(lake):
    known = history(past("2022-01-06", "2022-01-12"), past("2022-02-02", "2022-02-09"),
                    past("2022-01-06", "2022-01-13", "29-Year 11-Month", "Bond", reopening="Yes"),       # counts as 30 years
                    past("2022-02-10", "2022-02-16", "10-Year", inflation_index_security="Yes"),
                    past("2022-02-10", "2022-02-17", "2-Year", floating_rate="Yes"))
    plan = calendar("2022-02-14", "2022-08-31", planned("2022-02-24", "2022-03-02"), planned("2022-04-07", "2022-04-12"),
                    planned("2022-02-17", "2022-02-24", "10-Year", tips="Y"), planned("2022-02-17", "2022-02-23", "2-Year", floating="Y"))
    ask_auctions(lake, known, plan)
    frame, entries, _ = auctions.curated(lake[0])
    assert set(entries) == {"AUCTION.10Y.TO", "AUCTION.10Y.SINCE", "AUCTION.30Y.TO", "AUCTION.30Y.SINCE"}
    to, since = of(frame, "AUCTION.10Y.TO"), of(frame, "AUCTION.10Y.SINCE")
    assert {str(d)[5:]: v for d, v in to.items()} == {"01-06": 4, "01-07": 3, "01-10": 2, "01-11": 1, "01-12": 0, "02-02": 5, "02-03": 4,
                                                      "02-04": 3, "02-07": 2, "02-08": 1, "02-09": 0, "02-24": 4, "02-25": 3, "02-28": 2, "03-01": 1}
    assert since[date(2022, 1, 12)] == 0 and since[date(2022, 2, 8)] == 18 and since[date(2022, 2, 9)] == 0
    assert since.index[-1] == THROUGH and entries["AUCTION.10Y.TO"]["last_day"] == str(THROUGH) and entries["AUCTION.10Y.TO"]["pauses"]
    assert (frame["known_date"] == frame["date"]).all() and of(frame, "AUCTION.30Y.TO").index[-1] == date(2022, 1, 13)
    # the pauses are no fault; asked for the next session, both files are the same and only the day moves on
    r = Report()
    check_series(r, frame, entries)
    assert not r.findings["series_gaps"]
    assert ask_auctions(lake, known, plan, date(2022, 3, 2))["unchanged"] == 2
    assert of(auctions.curated(lake[0])[0], "AUCTION.10Y.TO")[date(2022, 3, 2)] == 0


def test_days_that_neither_file_covers_say_nothing(lake):
    """The history ends on 9 February and the first schedule begins on the 22nd: what was sold between them is not known."""
    known = history(past("2022-01-06", "2022-01-12"), past("2022-02-02", "2022-02-09"))
    plan = calendar("2022-02-22", "2022-08-31", planned("2022-02-17", "2022-02-25"))
    ask_auctions(lake, known, plan)
    frame = auctions.curated(lake[0])[0]
    assert [str(d)[5:] for d in of(frame, "AUCTION.10Y.TO").index if d > date(2022, 2, 9)] == ["02-22", "02-23", "02-24", "02-25"]
    assert [str(d)[5:] for d in of(frame, "AUCTION.10Y.SINCE").index if d >= date(2022, 2, 9)] == ["02-09", "02-25", "02-28", "03-01"]
    # once the history has caught up, the days are filled in; a later schedule takes the place of the earlier one from its first day on
    known = history(past("2022-01-06", "2022-01-12"), past("2022-02-02", "2022-02-09"), past("2022-02-10", "2022-02-16"), past("2022-02-17", "2022-02-25"))
    ask_auctions(lake, known, calendar("2022-02-28", "2022-08-31", planned("2022-02-28", "2022-03-03")), date(2022, 3, 2))
    frame = auctions.curated(lake[0])[0]
    assert of(frame, "AUCTION.10Y.SINCE")[date(2022, 2, 22)] == 3 and of(frame, "AUCTION.10Y.TO")[date(2022, 2, 28)] == 3


def test_an_auction_file_that_cannot_be_used_is_an_error_and_the_other_is_kept(lake):
    good, plan = history(past("2022-01-06", "2022-01-12")), calendar("2022-01-13", "2022-08-31", planned("2022-02-24", "2022-03-02"))
    for bad, message in ((b"{}", "not the table"), (history(past("2022-01-06", "2022-01-12"), pages=2), "2 pages"), (history(), "0 auctions")):
        with pytest.raises(SourceError, match=message):
            auctions.parse_history(bad.decode())
    bill = calendar("2022-01-13", "2022-08-31")
    for bad, message in ((b"<html>", "not the file"), (b"<!DOCTYPE x><a/>", "not the file"), (bill, "names no note"),
                         (calendar("2021-08-01", "2022-01-31", planned("2021-08-02", "2021-08-04")), "ends on 2022-01-31")):
        with pytest.raises(SourceError, match=message):
            ask_auctions(lake, good, bad)
    with pytest.raises(SourceError, match=r"no schedule of auctions at this address \(HTTP 404\); series.auctions.schedule_url"):
        ask_auctions(lake, good, 404)
    assert daily_files.read_manifest(lake[0], "auctions")["parts"].keys() == {"history"}
    assert ask_auctions(lake, good, plan)["downloaded_files"] == 1


# ---------- the stress index ----------

def fsi(*rows, header="Date,OFR FSI,Credit,Equity valuation,Safe assets,Funding,Volatility,United States,Other advanced economies,Emerging markets") -> bytes:
    return (header + "\n" + "".join(f"{d},{','.join(str(v + i / 10) for i in range(9)) if v is not None else ',' * 8}\n" for d, v in rows)).encode()


def test_a_day_of_the_stress_index_is_read_two_sessions_later_and_keeps_its_first_value(lake):
    def ask(body, through):
        return stress.ingest_stress(files_client(Fake({"fsi.csv": body})), *lake, {}, through, TODAY)
    # Presidents' Day, 21 February 2022, has a value although the exchange was closed
    days = ["2022-02-17", "2022-02-18", "2022-02-21", "2022-02-22"]
    assert ask(fsi(*((d, 1.0) for d in days[:3]), (days[3], None)), date(2022, 2, 23))["behind"] == []
    frame, entries, _ = stress.curated(lake[0])
    assert {str(d)[8:]: str(k)[8:] for d, k in of(frame, "STRESS", "known_date").items()} == {"17": "22", "18": "23", "21": "23"}
    assert {n: of(frame, n).iloc[0] for n in entries} == pytest.approx(
        {"STRESS": 1.0, "STRESS.CREDIT": 1.1, "STRESS.SAFE": 1.3, "STRESS.FUNDING": 1.4, "STRESS.EM": 1.8})
    assert {e["published_from"] for e in entries.values()} == {"2017-10-25"}
    # a later file changes the earlier days and has the one that was blank: only that one is new
    ask(fsi(*((d, 7.0) for d in days)), date(2022, 2, 25))
    assert of(stress.curated(lake[0])[0], "STRESS").tolist() == [1.0, 1.0, 1.0, 7.0]
    stored = [json.loads(gzip.decompress(lake[0].get(k)))["fsi"] for k in sorted(lake[0].list("raw/series/stress"))]
    assert sorted(len(text.splitlines()) for text in stored) == [2, 4]
    assert ask(fsi(*((d, 9.0) for d in days)), date(2022, 2, 28))["behind"] == ["fsi"]
    for bad in (b"<html>", fsi(("2022-02-17", 1.0), header="Date,OFR FSI,Credit"), fsi(("17/02/2022", 1.0))):
        with pytest.raises(SourceError, match="not the table"):
            ask(bad, date(2022, 2, 28))


# ---------- holidays of foreign exchanges ----------

def test_planned_closures_are_counted_down_to_and_surprises_are_not():
    frame, entries = foreign_holidays.build(date(2022, 1, 3), date(2022, 12, 30))
    assert len(entries) == 3 * len(foreign_holidays.EXCHANGES) and {e["last_day"] for e in entries.values()} == {"2022-12-30"}
    closed = {p: [str(d) for d, v in of(frame, f"{p}_CLOSED.TO").items() if v == 0] for p in foreign_holidays.EXCHANGES}
    assert "2022-02-03" in closed["HONG_KONG"] and "2022-09-12" in closed["HONG_KONG"]         # lunar holidays
    assert "2022-06-02" in closed["LONDON"] and "2022-09-19" not in closed["LONDON"]           # the jubilee, the funeral
    assert "2022-05-03" in closed["TOKYO"] and "2022-01-27" in closed["TAIPEI"] and "2022-09-07" in closed["SAO_PAULO"]
    # Tokyo's Golden Week: three sessions in a row, and the count is there before, during and until the next one
    to, since, length = (of(frame, f"TOKYO_CLOSED.{e}") for e in ("TO", "SINCE", "LENGTH"))
    week = [date(2022, 5, d) for d in (2, 3, 4, 5, 6)]
    assert to[week].tolist()[:4] == [1, 0, 0, 0] and since[week].tolist()[1:] == [0, 0, 0, 1] and length[week].tolist()[:4] == [3, 3, 3, 3]
    assert length[week[-1]] == 1 and (frame["known_date"] == frame["date"]).all()


@pytest.mark.parametrize("code, day, planned", [
    ("XTKS", "2000-01-03", True), ("XFRA", "2000-01-03", False),       # before Tokyo's first session of the year
    ("XHKG", "2018-02-16", True), ("XHKG", "2015-09-03", True), ("XHKG", "2017-08-23", False), ("XHKG", "2023-09-01", False),
    ("XTAI", "2015-07-10", False), ("XTAI", "2005-09-01", False), ("XTAI", "2016-02-08", True),
    ("XTKS", "2020-10-01", False), ("XTKS", "2019-05-01", True), ("XKRX", "2017-10-02", True), ("XLON", "2011-04-29", True)])
def test_storms_and_failures_are_no_holidays(code, day, planned):
    assert (date.fromisoformat(day) in foreign_holidays.closed_days(code, date(2024, 12, 31))) is planned


def test_the_package_still_has_the_lists_that_the_rule_reads():
    for code in foreign_holidays.UNPLANNED:
        unplanned = {str(d) for d in foreign_holidays._unplanned(code)}
        assert unplanned and unplanned >= set(foreign_holidays.PLANNED.get(code, ()))


# ---------- the shared files, the build, the check and the commands ----------

def test_public_files_are_asked_for_again_or_the_failure_is_explained():
    sleeps = []
    assert files_client(Fake({"x": [503, TransportError("down"), b"\xef\xbb\xbfDate"]}), sleeps).get("https://x", "file", "a.b") == "Date"
    assert sleeps == [2.0, 4.0]
    cut = http.client.IncompleteRead(b"Da", 9)                         # an answer cut short
    assert files_client(Fake({"x": [cut, b"Date"]})).get("https://x", "file", "a.b") == "Date"
    with pytest.raises(SourceError, match=r"giving up on file after 4 attempts: network error \(IncompleteRead\)"):
        files_client(Fake({"x": cut})).get("https://x", "file", "a.b")
    for answer, message in ((302, r"no file at this address \(HTTP 302\); a.b in config/data.yaml holds it"),
                            (500, "giving up on file after 4 attempts: HTTP 500"), (b"\xff\xfe\xfa", "file is not text")):
        with pytest.raises(SourceError, match=message):
            files_client(Fake({"x": answer})).get("https://x", "file", "a.b")


def everything() -> Fake:
    span = sessions_between(date(2020, 1, 2), date(2021, 12, 31))
    return Fake({"GLD.US": eod(*((d, 50.0) for d in span)), "USDKRW": eod(*((d, 1200.0) for d in span)),
                 "auctions_query": history(*(past(str(d - timedelta(days=6)), str(d), t) for t in ("2-Year", "10-Year") for d in span[5::21])),
                 "Schedule": calendar("2021-12-01", "2022-06-30", planned("2022-01-06", "2022-01-12")),
                 "fsi.csv": fsi(*((d, 1.0) for d in span))})


def test_every_name_can_be_written_in_submitted_code():
    names = [*prices.CODES, *(f"AUCTION.{y}Y.{e}" for y in auctions.YEARS for e in ("TO", "SINCE")), *(n for n, _ in stress.COLUMNS.values()),
             *(f"{p}_CLOSED.{e}" for p in foreign_holidays.EXCHANGES for e in ("TO", "SINCE", "LENGTH"))]
    for name in names:
        assert series_rules.check_name(name) == name
        assert staticcheck.check_code(f'def signal(data):\n    return data.ref("{name}").ffill()\n') == []


def test_the_commands_from_download_to_report(research_instance, monkeypatch, capsys):
    storage, fake, end = open_storage(research_instance), everything(), date(2021, 12, 31)
    populate(research_instance, storage.root)
    set_config(research_instance, "universe", tradeable=["AAA", "BBB"], non_traded=["CCC"], benchmark_fund="AAA")
    monkeypatch.setattr(cli, "make_files_client", lambda inst: files_client(fake))
    monkeypatch.setattr(cli, "_eodhd", lambda inst: (eodhd_client(fake), {}))
    monkeypatch.setattr(cli, "last_completed", lambda now: end)
    at = ["--instance", str(research_instance.path)]
    assert cli.main(["ingest", "prices", *at]) != 0 and "until series.prices.download is true" in capsys.readouterr().err
    settings = {"events": False, "foreign_holidays": True, "prices": {"download": True, "codes": CODES}}
    set_config(research_instance, "data", series=settings)
    for source, said in (("prices", "Prices up to the session of 2021-12-31: 1 raw files stored"), ("auctions", "Auctions up to"), ("stress", "Stress up to")):
        with research_instance.alone():                                # a daily update is at work
            assert cli.main(["ingest", source, *at]) != 0
        refused = capsys.readouterr()
        assert "a daily update, a ledger copy or another ingest is at work" in refused.err and not refused.out
        assert not storage.exists(daily_files.manifest_key(source))
        assert cli.main(["ingest", source, *at]) == 0 and said in capsys.readouterr().out
    assert cli.main(["build-curated", *at]) == 0
    index = load_index(storage)
    assert {e["source"] for e in index["series"].values()} == {"prices", "auctions", "foreign_holidays", "stress"}
    table = read_dataset(storage, "series_daily")
    assert set(table["ticker"]) == set(index["series"]) >= {"GOLD", "USDKRW", "AUCTION.2Y.TO", "STRESS.CREDIT", "TOKYO_CLOSED.LENGTH"}
    cli.main(["check-data", *at])
    report = (research_instance.reports_dir / "data_quality_curated.md").read_text()
    assert "Gaps in a series (to explain): 0" in report and "moved more than 4% and the next day undid it (to explain): 0" in report
    before = storage.get("curated/index.json")
    assert cli.main(["build-curated", *at]) == 0 and storage.get("curated/index.json") == before
    build_curated(storage, full=True, foreign_holidays=True)
    assert storage.get("curated/index.json") == before
    build_curated(storage)                                             # the holidays off: gone, and the rest stays
    assert {e["source"] for e in load_index(storage)["series"].values()} == {"prices", "auctions", "stress"}


def test_the_data_check_names_the_days_whose_move_was_undone():
    days = sessions_between(date(2022, 1, 3), date(2022, 1, 31))
    values = [100.0] * len(days)
    values[5], values[9:] = 94.5, [106.0] * (len(days) - 9)            # undone the next day; and one that stays
    table = pd.DataFrame({"ticker": "GOLD", "date": days, "known_date": days, "value": values})
    for source, found in (("prices", [f"GOLD: 1 days, {days[5]}"]), ("cboe", [])):
        r = Report()
        check_series(r, table, {"GOLD": series_rules.entry("w", "u", source, days[0], days[-1])})
        assert r.findings["series_undone_moves"] == found and not r.hard_errors


@pytest.mark.parametrize("days, found", [
    (("2022-01-14", "2022-01-18", "2022-01-19"), True), (("2022-01-14", "2022-01-17", "2022-01-18"), True),       # the 17th: a holiday
    (("2022-01-05", "2022-01-06", "2022-01-20"), False), (("2022-01-05", "2022-01-20", "2022-01-21"), False),
    (("2022-01-05", "2022-01-06", "2022-01-10"), False)])
def test_a_move_is_undone_the_next_day_only_if_no_session_lies_between(days, found):
    days = [date.fromisoformat(d) for d in days]
    table = pd.DataFrame({"ticker": "USDKRW", "date": days, "known_date": days, "value": [100.0, 110.0, 100.0]})
    r = Report()
    check_series(r, table, {"USDKRW": series_rules.entry("w", "u", "prices", days[0], days[-1])})
    assert r.findings["series_undone_moves"] == ([f"USDKRW: 1 days, {days[1]}"] if found else [])


# ---------- a session with them and one without ----------

GOLD_SIGNAL = 'def signal(data):\n    return data.ref("GOLD")\n'
STRATEGY = '''PARAMS = {"weight": 0.9}
SIGNALS = ["sig-0001"]


def decide(data, state, params):
    z = state.signal("sig-0001").iloc[-1]
    return {"AAA": params["weight"]} if z > 100 else {"BBB": params["weight"]}
'''


def market(folder) -> Instance:
    """Two funds, and three series. GOLD leads AAA by a day; only VIX is offered to every session."""
    inst, n = Instance(init_instance(folder, "research")), 900
    days, closes = trading_days(n, date(2017, 1, 3)), {"AAA": random_walk(n, 1), "BBB": random_walk(n, 2)}
    lead = np.append(closes["AAA"][1:] / closes["AAA"][:-1] - 1, 0.0) * 1000 + np.random.default_rng(3).normal(0, 5, n) + 100
    values = {"VIX": np.full(n, 20.0) + np.arange(n) % 3, "GOLD": lead, "AUCTION.10Y.TO": np.where(np.arange(n) % 21 < 6, 5.0 - np.arange(n) % 21, np.nan)}
    table = pd.concat([pd.DataFrame({"ticker": name, "date": days, "known_date": days, "value": v}) for name, v in values.items()]).dropna()
    catalogue = {name: series_rules.entry(f"made-up {name}", "points", source, days[0], days[-1], pauses=source == "auctions")
                 for name, source in (("VIX", "cboe"), ("GOLD", "prices"), ("AUCTION.10Y.TO", "auctions"))}
    write_store(inst, "curated", bars_frame(closes, start=days[0]), splits_frame(), dividends_frame(), cap=days[-1], series=table, catalogue=catalogue)
    set_config(inst, "universe", tradeable=["AAA", "BBB"], non_traded=[], benchmark_fund="AAA", series=["cboe"], more_series=["prices", "auctions"])
    set_config(inst, "costs", cash_rate_source=None, cash_rate_flat_annual=0.02)
    set_config(inst, "research", bootstrap_samples=200)
    return inst


@needs_sandbox
def test_a_session_without_them_is_told_nothing_and_still_works_with_a_signal_that_reads_one(tmp_path):
    inst = market(tmp_path / "inst")

    def begin(role, more):
        set_config(inst, "research", more_series=more)
        return start_run(inst, open_storage(inst), role, "curated")

    def told(record) -> str:
        return json.dumps([tools.list_universe(inst, record["id"]), [t.model_dump() for t in tool_definitions(record["role"], "curated", record)]])

    finder = begin("finder", True)
    assert [e["name"] for e in finder["series"]["offered"]] == ["VIX", "GOLD", "AUCTION.10Y.TO"] and "for_signals" not in finder["series"]
    assert "made-up GOLD" in told(finder) and "`panels`" in told(finder) and "for_signals" not in told(finder)
    tested = tools.test_signal(inst, finder["id"], {"code": GOLD_SIGNAL, "outcome": {"kind": "forward_return", "symbol": "AAA", "horizon": 1}})
    done = tools.register_signal(inst, finder["id"], {"trial_id": tested["trial_id"], "title": "t", "predicts": "p", "reason": "r"})
    assert done["status"] == "ok" and done["result"]["signal_id"] == "sig-0001", done
    plot = {"series": [{"symbol": "AAA"}, {"ref": "GOLD"}, {"ref": "AUCTION.10Y.TO"}], "panels": True}
    by_code = {"code": 'def chart(data):\n    return {"fund": data.series("AAA"), "gold": data.ref("GOLD")}\n', "panels": True, "log": True}
    drawn, coded = tools.chart(inst, finder["id"], plot), tools.chart(inst, finder["id"], by_code)
    assert drawn["result"]["options"]["panels"] is True and drawn["result"]["height"] > 738 == coded["result"]["height"], (drawn, coded)
    for extra in ({"rebase": True}, {"ratio": True}):
        assert "goes without rebase and ratio" in json.dumps(tools.chart(inst, finder["id"], {**plot, **extra}))
    end_run(inst, finder["id"])

    values, folders = [], []
    for more in (True, False):
        developer = begin("developer", more)
        ctx = open_run(inst, developer["id"])
        values.append(registered_values(ctx)[0][0]["values"])
        folders.append(KeptValues(ctx)._folder)
        if more:
            end_run(inst, developer["id"])
    assert np.array_equal(*values, equal_nan=True) and np.isfinite(values[0]).sum() > 800
    assert folders[0] == folders[1] and len(list(folders[0].iterdir())) == 1                          # worked out once for both
    assert [e["name"] for e in developer["series"]["offered"]] == ["VIX"] and developer["series"]["for_signals"] == ["GOLD", "AUCTION.10Y.TO"]
    assert not any(word in told(developer) for word in ("GOLD", "AUCTION", "panels", "more_series", "for_signals", "prices.download"))
    rid = developer["id"]
    backtest = tools.run_research_backtest(inst, rid, {"code": STRATEGY})
    assert backtest["status"] == "ok", backtest
    explored = tools.explore(inst, rid, {"code": 'def explore(data):\n    return {"n": int(data.signal("sig-0001").notna().sum())}\n'})
    assert explored["result"]["table"]["rows"] == [[int(np.isfinite(values[0]).sum())]], explored
    # code of its own gets the series as little as one that does not exist
    def refused(name) -> list:
        """What the two tools say of a series, with its name taken out."""
        replies = (tools.explore(inst, rid, {"code": f'def explore(data):\n    return {{"n": float(data.ref("{name}").sum())}}\n'}),
                   tools.chart(inst, rid, {"series": [{"ref": name}]}))
        return [json.loads(json.dumps([r["status"], r.get("error"), r.get("rejection")]).replace(name, "X")) for r in replies]

    assert refused("GOLD") == refused("LEAD") and {status for status, *_ in refused("GOLD")} == {"error", "rejected"}
    assert "unknown input field(s): panels" in json.dumps(tools.chart(inst, rid, {"series": [{"symbol": "AAA"}], "panels": True}))
    assert {"GOLD", "AUCTION.10Y.TO", "VIX"} == set(series_rules.names_in_store(inst, open_storage(inst), "curated"))
    end_run(inst, rid)
