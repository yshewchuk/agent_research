"""New days for the stock sample, against a fake market that answers as EODHD documents it. All made up."""
import gzip
import json
import urllib.parse
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from engine.cache import Cache
from engine.curated import build_curated, read_dataset
from engine.ingest import eodhd
from engine.ingest.eodhd import EodhdClient, EodhdError, RawZone
from engine.ingest.eodhd_daily import ingest_eodhd_daily
from engine.ingest.eodhd_sample import DEFAULTS, _Sample
from engine.ingest.eodhd_stocks import stock_id
from engine.ingest.massive import HttpResponse
from engine.sessions import closes, last_completed, sessions_between
from engine.stock_table import DATASET
from engine.storage import LocalStorage
from engine.util import canonical_json
from tests.test_eodhd import KEY, FakeEodhd, stock

NY = ZoneInfo("America/New_York")
MON, TUE, WED, THU, FRI = (date(2022, 3, d) for d in range(7, 12))
CODES = [f"S{i:02}" for i in range(20)]
HEAD = "Code,Ex,Date,Open,High,Low,Close,Adjusted_close,Volume\n"


class Market(FakeEodhd):
    """Shows only the sessions that are published by `now`, and the splits up to that day."""
    def __init__(self):
        super().__init__({c: stock(5 + i, price=20.0 + i, first=date(2021, 1, 4)) for i, c in enumerate(CODES)})
        self.late: dict[tuple[str, date], datetime] = {}       # when the row of a stock ("" for all) comes
        self.renames: list[tuple[date, str, str]] = []
        self.hidden_splits: set[str] = set()                   # stocks whose own list lacks them
        self.unlisted_market: set[str] = set()                 # and those the market's list lacks
        self.unreadable: set[str] = set()                      # stocks whose ratio the market's list garbles
        self.at(FRI - timedelta(days=7))

    def at(self, day, hour=20, minute=30):
        self.now = datetime(day.year, day.month, day.day, hour, minute, tzinfo=NY)
        self.today = day

    def shown(self, code, day):
        ready = max(self.late.get((c, day), closes(day)) for c in ("", code))
        s = self.stocks[code]
        return s["first"] <= day <= s["last"] and ready <= self.now

    def respond(self, url, headers):
        answer = super().respond(url, headers)
        path, _, query = self.requests[-1].partition("?") if "/user?" not in url else ("user", "", "")
        q = dict(urllib.parse.parse_qsl(query))
        kind, _, name = path.partition("/")
        if answer.status != 200 or KEY.encode() in answer.body or kind not in ("eod-bulk-last-day", "eod", "splits"):
            return answer
        if q.get("type") == "splits":
            return self.answer("Code,Ex,Date,Split\n" + "".join(
                f"{c},US,{q['date']},{'?' if c in self.unreadable else f'{ratio:.6f}/1.000000'}\n" for c, s in self.stocks.items()
                for day, ratio in s["splits"].items() if str(day) == q["date"] and day <= self.today and c not in self.unlisted_market))
        head, *lines = answer.body.decode().splitlines(keepends=True)
        if kind == "eod-bulk-last-day":
            lines = [x for x in lines if self.shown(x.split(",")[0], date.fromisoformat(x.split(",")[2]))]
        elif kind == "eod":
            lines = [x for x in lines if self.shown(name[:-3], date.fromisoformat(x[:10]))]
        elif name[:-3] in self.hidden_splits:
            lines = []
        return self.answer(head + "".join(lines))

    def get(self, url, headers):
        if "/symbol-change-history" in url:
            q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(url).query))
            self.requests.append("symbol-change-history")
            self.used += 1
            if self.fail.get("symbol-change-history"):
                return self.fail["symbol-change-history"][0]
            return self.answer("exchange,old_symbol,new_symbol,company_name,effective\n" + "".join(
                f"US,{old},{new},x,{day}\n" for day, old, new in self.renames if q["from"] <= str(day) <= q["to"]))
        return super().get(url, headers)


class Lake:
    def __init__(self, market, root, inst, year=2022):
        self.market, self.storage, self.cache = market, LocalStorage(root), Cache(inst)
        self.reports = root / "reports"
        raw = RawZone(self.storage, self.cache, self.client().today)
        raw.write(f"sample/members-{market.today}", ".json.gz", canonical_json(
            {str(year): {"most_traded": CODES[:12], "smaller": CODES[12:]}}))
        _Sample(self.client(), raw, DEFAULTS).fetch_histories(CODES)
        raw.save()
        self.files = {}
        market.requests.clear()

    def client(self, **more):
        now = self.market.now
        return EodhdClient(KEY, self.market, sleep=lambda s: None, clock=lambda: 0.0,
                           now=lambda: now.astimezone(timezone.utc), **{"keep_calls": 0, **more})

    def run(self, day=None, hour=20, **more):
        """One daily update. No file that was there before may change."""
        if day:
            self.market.at(day, hour)
        self.market.requests.clear()
        try:
            return ingest_eodhd_daily(self.client(**more), self.storage, self.cache, DEFAULTS,
                                      last_completed(self.market.now), reports_dir=self.reports)
        finally:
            files = {k: self.storage.get(k) for k in self.storage.list("raw") if k != eodhd.MANIFEST_KEY}
            assert files.items() >= self.files.items()
            self.files = files

    def daily(self):
        return [k.rsplit("/", 1)[-1] for k in self.storage.list("raw/eodhd/daily")]

    def table(self):
        build_curated(self.storage)
        return read_dataset(self.storage, DATASET)

    def of(self, code):
        t = self.table()
        return t[t.stock_id == stock_id(code)].set_index("date")


@pytest.fixture
def market(monkeypatch):
    monkeypatch.setattr("engine.ingest.eodhd_daily.FOR_EACH_DAY", 5)      # four missing days, then stock by stock
    return Market()


@pytest.fixture
def lake(market, research_instance, tmp_path):
    return Lake(market, tmp_path / "lake", research_instance)


def same_as_one_download(lake, tmp_path, inst):
    """The daily files give the table that one download of everything on the last day gives, but for
    the dividends of days that no whole history holds yet with the day before."""
    fresh = Lake(lake.market, tmp_path / "fresh", inst)
    a, b = lake.table(), fresh.table()
    held = set()
    for key in lake.storage.list("raw/eodhd/eod"):
        for code, text in json.loads(gzip.decompress(lake.storage.get(key))).items():
            days = [line.split(",")[0] for line in (text or "").splitlines()[1:]]
            held |= {(stock_id(code), *pair) for pair in zip(days, days[1:])}
    before = a.groupby("stock_id").date.shift()
    whole = np.array([(i, str(x), str(y)) in held for i, x, y in zip(a.stock_id, before, a.date)])
    assert whole.any() and a.dividend[~whole].isna().all()
    a["dividend"] = a.dividend.where(whole, b.dividend)
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-6)
    return a


def test_a_day_costs_201_calls_and_gives_the_same_table_as_whole_histories(lake, market, tmp_path, research_instance):
    for day in (MON, TUE, WED):
        s = lake.run(day)
        assert s["calls"] == 201 and s["through"] == day and not s["whole"] and s["priced"] == 20
    assert lake.daily() == ["2022-03-07_2022-03-08.csv.gz", "2022-03-08_2022-03-09.csv.gz", "2022-03-09_2022-03-10.csv.gz"]
    text = gzip.decompress(lake.files[f"raw/eodhd/daily/{lake.daily()[0]}"]).decode()
    assert text.startswith(HEAD + "S00,US,2022-03-07,20.0,") and len(text.splitlines()) == 21
    t = same_as_one_download(lake, tmp_path, research_instance)
    assert str(t.date.max()) == str(WED) and (t.known_date == t.date).all()
    before = lake.files
    assert lake.run(THU, hour=8)["calls"] == 0 and lake.files == before       # nothing is new before the next close


@pytest.mark.parametrize("ratio", [4.0, 2.0, 0.1])
def test_a_split_fetches_only_that_stock_whole(lake, market, tmp_path, research_instance, ratio):
    market.stocks["S03"]["splits"] = {WED: ratio}
    lake.run(MON)
    lake.run(TUE)
    s = lake.run(WED)
    assert s["whole"] == {"S03": "split"} and s["calls"] == 203
    lake.run(THU)
    rows = lake.of("S03").loc[MON:]
    assert not rows.return_flagged.any() and np.allclose(rows.close_return, 0, atol=1e-6)
    np.testing.assert_allclose(rows.close, [23, 23, 23 / ratio, 23 / ratio])
    shares = market.stocks["S03"]["shares"]
    np.testing.assert_allclose(rows.volume, [shares * 1.007, shares * 1.008, shares * 1.009 * ratio, shares * 1.010 * ratio])
    assert rows.traded_value.notna().all()


@pytest.mark.parametrize("unreadable", [(), ("S03",)])
def test_a_split_not_yet_in_the_stocks_own_list_waits_and_leaves_a_gap(lake, market, unreadable):
    market.stocks["S03"]["splits"], market.hidden_splits, market.unreadable = {TUE: 4.0}, {"S03"}, set(unreadable)
    lake.run(MON)
    s = lake.run(TUE)
    assert s["waiting"] == ["S03"] and s["priced"] == 19 and s["missing"] == {"S03": str(MON)}
    assert TUE not in lake.of("S03").index
    assert lake.run(WED, hour=8)["waiting"] == ["S03"]
    market.hidden_splits = set()
    s = lake.run(WED)
    assert not s["waiting"] and s["priced"] == 20
    rows = lake.of("S03").loc[MON:]
    assert list(rows.index) == [MON, TUE, WED] and np.allclose(rows.close_return, 0, atol=1e-6)


def test_a_waiting_split_holds_its_stock_back_when_many_days_are_caught_up(lake, market):
    market.stocks["S03"]["splits"], market.hidden_splits = {TUE: 4.0}, {"S03"}
    lake.run(MON)
    lake.run(TUE)
    s = lake.run(date(2022, 3, 15))
    assert s["waiting"] == ["S03"] and s["missing"] == {"S03": str(MON)} and s["priced"] == 19
    assert lake.of("S03").index.max() == MON
    market.hidden_splits = set()
    assert not lake.run(date(2022, 3, 16))["waiting"]
    assert np.allclose(lake.of("S03").loc[MON:].close_return, 0, atol=1e-6)


def test_a_split_of_the_day_that_begins_waits_for_its_close(lake, market):
    market.stocks["S03"]["splits"] = {WED: 4.0}
    lake.run(MON)
    s = lake.run(WED, hour=8)                             # Tuesday evening's run was missed
    assert s["through"] == TUE and s["waiting"] == ["S03"] and s["calls"] == 302
    s = lake.run(WED)
    assert s["priced"] == 20 and not s["waiting"]
    rows, shares = lake.of("S03").loc[MON:], market.stocks["S03"]["shares"]
    assert not rows.return_flagged.any() and np.allclose(rows.close_return, 0, atol=1e-6)
    np.testing.assert_allclose(rows.volume, [shares * 1.007, shares * 1.008, shares * 1.009 * 4])


def test_missed_days_are_caught_up_and_many_of_them_whole(lake, market, tmp_path, research_instance):
    market.stocks["S03"]["splits"] = {TUE: 4.0}
    s = lake.run(THU, hour=8)
    assert [name[:10] for name in lake.daily()] == [str(d) for d in (MON, TUE, WED)] and s["through"] == WED
    assert market.count("eod-bulk") == 3 + 4                    # the splits of the day that begins too
    same_as_one_download(lake, tmp_path, research_instance)
    market.stocks["S04"]["splits"] = {date(2022, 3, 16): 0.2}
    s = lake.run(date(2022, 3, 21))
    assert "many missing sessions: 20 stocks" in (lake.reports / "eodhd_daily.md").read_text()
    assert s["through"] == date(2022, 3, 21) and market.count("eod-bulk") == 0 and market.count("eod/") == 20
    same_as_one_download(lake, tmp_path / "second", research_instance)


def test_a_stock_that_missed_all_the_days_of_one_run_gets_its_second_try(lake, market):
    lake.run(MON)
    for day in (TUE, WED):
        market.late["S05", day] = datetime(2022, 3, 10, 9, tzinfo=NY)
    s = lake.run(THU, hour=8)
    assert s["through"] == WED and s["missing"] == {"S05": str(MON)}
    s = lake.run(THU, hour=10)
    assert s["whole"] == {"S05": "late"} and not s["missing"]
    assert lake.run(THU, hour=11)["calls"] == 0


def test_a_late_stock_gets_one_more_try_and_a_gone_one_no_third(lake, market):
    market.late["S05", TUE] = datetime(2022, 3, 9, 3, tzinfo=NY)
    market.stocks["S06"]["last"] = MON
    lake.run(MON)
    s = lake.run(TUE)
    assert s["through"] == TUE and s["priced"] == 18 and set(s["missing"]) == {"S05", "S06"}
    assert TUE not in lake.of("S05").index
    s = lake.run(WED, hour=8)
    assert s["whole"] == {"S05": "late", "S06": "late"} and s["calls"] == 4 and s["missing"] == {"S06": str(MON)}
    assert not lake.of("S05").loc[MON:].return_flagged.any()
    assert lake.run(WED, hour=9)["calls"] == 0 and lake.run(WED)["calls"] == 201
    assert "S06: last price 2022-03-07" in (lake.reports / "eodhd_daily.md").read_text()


def test_a_day_not_published_in_full_waits_and_an_empty_old_one_is_passed_over(lake, market, tmp_path, research_instance):
    for code in CODES[:5]:
        market.late[code, MON] = datetime(2022, 3, 8, 6, tzinfo=NY)
    s = lake.run(MON)
    assert s["through"] == FRI - timedelta(days=7) and s["calls"] == 100 and not lake.daily()
    assert lake.table().date.max() < MON
    assert lake.run(TUE, hour=8)["through"] == MON
    market.late["", TUE] = datetime(2023, 1, 1, tzinfo=NY)
    assert lake.run(WED)["through"] == MON                        # a later day does not jump the queue
    s = lake.run(FRI + timedelta(days=1), hour=9)
    assert s["passed_over"] == [TUE] and s["through"] == FRI
    rows = lake.of("S01").loc[MON:]
    assert TUE not in rows.index and rows.flag_reason[WED] == "gap" and rows.sessions_since[WED] == 2


def test_a_stock_back_after_a_gap_is_fetched_whole(lake, market):
    market.late["S05", TUE] = market.late["S05", WED] = datetime(2022, 3, 10, 12, tzinfo=NY)
    for day in (MON, TUE, WED):
        lake.run(day)
    s = lake.run(THU)
    assert s["whole"] == {"S05": "no price on the session before"}
    rows = lake.of("S05").loc[MON:]
    assert len(rows) == 4 and not rows.return_flagged.any()


def test_a_change_of_price_basis_gives_no_return(lake, market):
    lake.run(MON)
    s = market.stocks["S07"]
    s["closes"] = {d: 270.0 for d in sessions_between(s["first"], s["last"])}      # ten times 27, in all of its history
    s["closes"][THU] = 100.0                                                       # and a real fall
    assert lake.run(TUE)["whole"] == {"S07": "large move"}
    lake.run(WED)
    assert lake.run(THU)["whole"] == {"S07": "large move"}
    rows = lake.of("S07").loc[MON:]
    assert rows.return_flagged.tolist() == [False, True, False, False] and rows.flag_reason[TUE] == "price_scale"
    assert np.isnan(rows.close_return[TUE]) and rows.close_return[THU] == pytest.approx(100 / 270 - 1)


def test_stopped_anywhere_and_run_again_gives_the_same_table(lake, market, monkeypatch, tmp_path, research_instance):
    market.stocks["S03"]["splits"] = {MON: 4.0}
    market.stocks["S04"]["closes"] = {MON: 40.0, TUE: 40.0}
    write, left = RawZone.write, []

    def stop(self, stem, *a):
        if not left.pop(0):
            raise KeyboardInterrupt
        return write(self, stem, *a)

    monkeypatch.setattr(RawZone, "write", stop)
    for writes in (0, 1, 2):                          # the split lists, the histories, the day
        left[:] = [True] * writes + [False]
        with pytest.raises(KeyboardInterrupt):
            lake.run(MON)
        assert not lake.daily()
    monkeypatch.setattr(RawZone, "write", write)
    monkeypatch.setattr(RawZone, "save", lambda self: None)       # killed before the manifest was saved
    lake.run(MON)
    monkeypatch.undo()
    lake.run(TUE)
    assert len(lake.daily()) == 2
    same_as_one_download(lake, tmp_path, research_instance)


def test_a_renamed_stock_keeps_its_place_under_the_new_code(lake, market, tmp_path):
    lake.run(MON)
    market.stocks["NEW"] = {**market.stocks["S02"]}
    market.stocks["OTHER"] = stock(3, price=88.0, first=date(2021, 1, 4))
    market.stocks["S02"]["last"] = market.stocks["S09"]["last"] = MON
    market.renames = [(TUE, "S02", "NEW"), (TUE, "S09", "OTHER"), (TUE, "XX", "S01")]
    s = lake.run(TUE)
    assert s["renamed"] == {"S02": "NEW"} and s["missing"] == {"S09": str(MON)} and s["stocks"] == 20
    assert lake.run(WED)["priced"] == 19
    new, old = lake.of("NEW"), lake.of("S02")
    assert new.is_member.loc[MON:].all() and not old.is_member.any() and new.index.max() == WED
    assert not new.loc[MON:].return_flagged.any()


@pytest.mark.parametrize("listed_under", ["NEW", "S02"])
def test_a_stock_renamed_and_split_waits_for_its_split_list(lake, market, listed_under):
    lake.run(MON)
    market.stocks["NEW"] = {**market.stocks["S02"], "splits": {TUE: 4.0}}
    market.stocks["S02"] = {**market.stocks["S02"], "last": MON, "splits": {TUE: 4.0}}
    market.hidden_splits, market.unlisted_market = {"NEW"}, {"NEW", "S02"} - {listed_under}
    market.renames = [(TUE, "S02", "NEW")]
    assert not lake.run(TUE)["renamed"] and lake.of("NEW").empty
    market.hidden_splits = set()
    assert lake.run(WED)["renamed"] == {"S02": "NEW"}
    assert np.allclose(lake.of("NEW").loc[MON:].close_return, 0, atol=1e-6)


def test_without_the_list_of_renamed_codes_the_day_is_still_added(lake, market):
    market.fail["symbol-change-history"] = [HttpResponse(403, b"")]
    assert lake.run(MON)["through"] == MON


def test_a_new_year_waits_for_its_sample_and_then_catches_up(market, research_instance, tmp_path):
    market.at(date(2021, 12, 29))
    lake = Lake(market, tmp_path / "lake", research_instance, year=2021)
    s = lake.run(date(2022, 1, 4))
    assert s["through"] == date(2021, 12, 31) and s["no_sample_for"] == 2022
    assert lake.run(date(2022, 1, 5))["calls"] == 0 and len(lake.daily()) == 2
    raw = RawZone(lake.storage, lake.cache, lake.client().today)
    raw.write("sample/members-2022-01-06", ".json.gz", canonical_json({
        "2021": {"most_traded": CODES, "smaller": []}, "2022": {"most_traded": CODES[:19], "smaller": ["FRESH"]}}))
    market.stocks["FRESH"] = stock(4, first=date(2021, 6, 1))
    s = lake.run(date(2022, 1, 6))
    assert s["through"] == date(2022, 1, 6) and s["priced"] == 20 and s["whole"] == {"FRESH": "no history"}
    assert len(lake.of("FRESH").loc[date(2022, 1, 3):]) == 4 and s["no_sample_for"] is None


def test_the_days_limit_and_keep_calls(lake, market):
    market.limit = 1200
    s = lake.run(MON, keep_calls=1050)
    assert s["stopped"] and s["through"] == FRI - timedelta(days=7) and not lake.daily()
    assert lake.run(MON, keep_calls=0)["through"] == MON


def test_an_answer_the_table_cannot_read_is_not_stored(lake, market):
    market.stocks["S03"]["splits"] = {MON: 4.0}
    market.fail["eod/S03.US"] = [HttpResponse(200, b"Date,Open,High,Low,Close,Adjusted_close,Volume\n2022-03-07,a,b,c,d,e,f\n")]
    market.stocks["S04"]["closes"] = {MON: "n/a"}
    s = lake.run(MON)
    assert s["failed"] == ["S03"] and set(s["missing"]) == {"S03", "S04"} and s["through"] == MON
    assert len(lake.of("S01").loc[MON:]) == 1


def test_the_key_stays_out_of_errors_and_reports(lake, market, capsys):
    market.fail["eod-bulk-last-day"] = [HttpResponse(400, KEY.encode())]
    with pytest.raises(EodhdError) as e:
        lake.run(MON)
    assert KEY not in str(e.value)
    market.fail["eod-bulk-last-day"] = [HttpResponse(200, f"Code,Ex,Date\n{KEY}".encode())]
    with pytest.raises(EodhdError, match="not stored") as e:
        lake.run(MON)
    assert KEY not in str(e.value)
    lake.run(MON)
    assert KEY not in (lake.reports / "eodhd_daily.md").read_text() + capsys.readouterr().out
