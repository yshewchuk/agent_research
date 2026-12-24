"""The US Treasury's daily rates, offline. The files are made up, with the Treasury's real headers."""
from datetime import date, timedelta
from urllib.parse import parse_qs, urlparse

import pytest

from engine import cli, staticcheck
from engine import series as series_rules
from engine.cache import Cache
from engine.curated import build_curated, load_index, read_dataset
from engine.ingest import treasury
from engine.ingest.massive import HttpResponse, TransportError
from engine.storage import LocalStorage, open_storage
from tests.helpers import populate

OLD = 'Date,"3 Mo","6 Mo","1 Yr","2 Yr","3 Yr","5 Yr","7 Yr","10 Yr","30 Yr"'                       # 1990
NEW = ('Date,"1 Mo","1.5 Month","2 Mo","3 Mo","4 Mo","6 Mo","1 Yr","2 Yr","3 Yr","5 Yr","7 Yr","10 Yr",'
       '"20 Yr","30 Yr"')                                                                            # 2026
REAL = 'Date,"5 YR","7 YR","10 YR","20 YR","30 YR"'
TODAY = date(2004, 3, 1)


def table(header: str, *rows: str) -> bytes:
    return "\n".join([header, *rows]).encode()


def one_day(curve: str, year: int) -> bytes:
    if curve == "real":
        return table(REAL, f"01/05/{year},1,2,3,,")
    return table(OLD, f"01/05/{year},1,2,3,4,5,6,7,8,9")


class FakeTreasury:
    """Answers by (curve, year): bytes, a status or an exception; a list is used up in order. Any
    other year gets a file of one day."""

    def __init__(self, answers=None):
        self.answers, self.asked, self.urls = dict(answers or {}), [], []

    def get(self, url, headers):
        self.urls.append(url)
        query = parse_qs(urlparse(url).query)
        curve = "real" if "real" in query["type"][0] else "nominal"
        key = (curve, int(query["field_tdr_date_value"][0]))
        self.asked.append(key)
        answer = self.answers.get(key, one_day(*key))
        if isinstance(answer, list):
            answer = answer.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return HttpResponse(answer, b"") if isinstance(answer, int) else HttpResponse(200, answer)


def client(fake, sleeps=None):
    return treasury.TreasuryClient(fake, sleep=(sleeps if sleeps is not None else []).append, clock=lambda: 0.0)


@pytest.fixture
def lake(research_instance, tmp_path):
    storage, cache = LocalStorage(tmp_path / "lake"), Cache(research_instance)
    return storage, lambda fake, today=TODAY, **k: treasury.ingest_treasury(client(fake), storage, cache, today=today, **k)


def rates_of(storage, name):
    frame = treasury.curated(storage)[0]
    return frame[frame.ticker == name].set_index("date")


def test_columns_are_read_by_their_header_and_a_blank_cell_is_a_missing_rate():
    old = treasury.parse_rates(table(OLD, "01/03/1990,1,2,3,4,5,6,7,8,9", "01/02/1990,1,2,3,4,5,6,7,8.5,"), "nominal", 1990)
    assert old[date(1990, 1, 3)]["UST.3M"] == 1 and old[date(1990, 1, 3)]["UST.30Y"] == 9
    assert old[date(1990, 1, 2)]["UST.10Y"] == 8.5 and "UST.30Y" not in old[date(1990, 1, 2)]
    new = treasury.parse_rates(table(NEW, "01/02/2026,1,1.5,2,3,4,6,12,24,36,60,84,120,240,360"), "nominal", 2026)
    assert new == {date(2026, 1, 2): {"UST.1M": 1, "UST.1.5M": 1.5, "UST.2M": 2, "UST.3M": 3, "UST.4M": 4, "UST.6M": 6,
                                      "UST.1Y": 12, "UST.2Y": 24, "UST.3Y": 36, "UST.5Y": 60, "UST.7Y": 84,
                                      "UST.10Y": 120, "UST.20Y": 240, "UST.30Y": 360}}
    real = treasury.parse_rates(b"\xef\xbb\xbf" + table(REAL, "01/04/2010,-0.5,1,1.5,2,\r\n"), "real", 2010)
    assert real == {date(2010, 1, 4): {"TIPS.5Y": -0.5, "TIPS.7Y": 1, "TIPS.10Y": 1.5, "TIPS.20Y": 2}}


@pytest.mark.parametrize("body, message", [
    (b"", "is empty"), (table(REAL), "holds no rates"), (table(REAL, "01/04/2010,,,,,"), "holds no rates"),
    (b"<!doctype html><html><head>", "not a table of rates"), (b"\xff\xfe\x00", "not text"),
    (table(REAL + ',"40 YR"', "01/04/2010,1,2,3,4,5,6"), "does not know: 40 YR"),
    (table('Date,"5 YR","5 YR"', "01/04/2010,1,2"), "same name"),
    (table(REAL, "2010-01-04,1,2,3,4,5"), "cannot read"), (table(REAL, "01/04/2010,1,2"), "cannot read"),
    (table(REAL, "01/04/2010,1,2,3,4,N/A"), "cannot read"), (table(REAL, "01/04/2010,1,2,3,4,nan"), "not a number"),
    (table(REAL, "01/04/2011,1,2,3,4,5"), "another year"),
    (table(REAL, "01/04/2010,1,2,3,4,5", "01/04/2010,1,2,3,4,5"), "a day twice"),
])
def test_a_file_that_is_not_understood_is_an_error(body, message):
    with pytest.raises(treasury.TreasuryError, match=message):
        treasury.parse_rates(body, "real", 2010)


def test_failures_are_retried_or_explained():
    sleeps, good = [], one_day("real", 2010)
    fake = FakeTreasury({("real", 2010): [429, TransportError("timed out"), good]})
    assert client(fake, sleeps).rates("real", 2010) == good
    assert sleeps == [2.0, 1.0, 4.0, 1.0]                            # the backoff, and a second between requests
    assert fake.urls[0] == treasury.BASE_URL + ("/2010/all?type=daily_treasury_real_yield_curve"
                                                "&field_tdr_date_value=2010&page&_format=csv")
    for status, message in ((302, "series.treasury.base_url"), (404, "no file"), (403, "HTTP 403"),
                            (503, "giving up .* after 4 attempts: HTTP 503")):
        with pytest.raises(treasury.TreasuryError, match=message):
            client(FakeTreasury({("real", 2010): status})).rates("real", 2010)


def test_every_year_is_downloaded_once_and_later_only_those_that_can_have_changed(lake):
    storage, run = lake
    fake = FakeTreasury()
    assert run(fake) == {"downloaded_files": 17, "unchanged": 0, "up_to_date": 0}        # 1990-2004 and 2003-2004
    assert run(fake)["up_to_date"] == 17 and len(fake.asked) == 17                       # once a day
    fake.asked.clear()
    assert run(fake, today=TODAY + timedelta(days=1)) == {"downloaded_files": 0, "unchanged": 2, "up_to_date": 15}
    assert fake.asked == [("nominal", 2004), ("real", 2004)]
    fake.asked.clear()
    run(fake, today=date(2005, 1, 31))                               # the last days of 2004 may still be missing
    assert ("nominal", 2004) in fake.asked and ("nominal", 2003) not in fake.asked
    run(fake, today=date(2005, 2, 1))
    fake.asked.clear()
    run(fake, today=date(2005, 2, 2))
    assert fake.asked == [("nominal", 2005), ("real", 2005)]
    assert run(fake, today=date(2005, 2, 2), refresh=True)["unchanged"] == 19


def test_a_changed_file_is_kept_beside_the_old_one_and_a_day_keeps_its_first_rates(lake):
    storage, run = lake
    fake = FakeTreasury({("real", 2004): table(REAL, "02/27/2004,1,2,3,,")})
    run(fake)
    (key,) = storage.list("raw/series/treasury/real/2004/")
    before, inputs = storage.get(key), treasury.inputs(storage)
    fake.answers["real", 2004] = table(REAL, "03/01/2004,1.1,2,3,,", "02/27/2004,9,2,3,,")
    assert run(fake, refresh=True)["downloaded_files"] == 1          # on the same day: a name of its own
    assert len(storage.list("raw/series/treasury/real/2004/")) == 2 and storage.get(key) == before
    assert set(inputs) < set(treasury.inputs(storage))
    assert list(rates_of(storage, "TIPS.5Y")["value"].loc[date(2004, 2, 27):]) == [1.0, 1.1]
    fake.answers["real", 2004] = table(REAL, "02/27/2004,1,2,3,,")   # the first file again is not stored again
    assert run(fake, refresh=True)["downloaded_files"] == 0


def test_a_failed_year_is_reported_and_the_others_are_kept(lake):
    storage, run = lake
    fake = FakeTreasury({("nominal", 1995): b"<html>", ("real", 2003): 404})
    with pytest.raises(treasury.TreasuryError, match="nominal rates of 1995 is not a table"):
        run(fake)
    assert len(treasury.inputs(storage)) == 15
    del fake.answers["nominal", 1995], fake.answers["real", 2003]
    fake.asked.clear()
    assert run(fake)["downloaded_files"] == 2 and fake.asked == [("nominal", 1995), ("real", 2003)]


def test_a_new_year_may_have_no_file_in_its_first_week_only(lake):
    _, run = lake
    fake = FakeTreasury({("nominal", 2004): 404, ("real", 2004): table(REAL)})
    assert run(fake, today=date(2004, 1, 7))["downloaded_files"] == 15
    with pytest.raises(treasury.NoRates, match="nominal rates of 2004"):
        run(fake, today=date(2004, 1, 8))
    fake.answers["nominal", 2004] = table('Date,"40 Yr"', "01/02/2004,1")
    with pytest.raises(treasury.TreasuryError, match="does not know"):
        run(fake, today=date(2004, 1, 6), refresh=True)


def test_rates_are_known_at_the_exchanges_next_session_when_only_one_market_is_open(lake):
    storage, run = lake
    fake = FakeTreasury({("nominal", 2021): table(
        OLD, "12/31/2021,1,2,3,4,5,6,7,8,9", "10/12/2021,1,2,3,4,5,6,7,8,9", "10/08/2021,1,2,3,4,5,6,7,8,9",
        "04/02/2021,1,2,3,4,5,6,7,8,9", "04/01/2021,1,2,3,4,5,6,7,8,9")})
    run(fake, today=date(2022, 3, 1))
    known = rates_of(storage, "UST.10Y")["known_date"].loc[date(2021, 1, 1):date(2021, 12, 31)].to_dict()
    assert known == {
        date(2021, 4, 1): date(2021, 4, 5), date(2021, 4, 2): date(2021, 4, 5),       # Good Friday: the exchange is closed
        date(2021, 10, 8): date(2021, 10, 11), date(2021, 10, 12): date(2021, 10, 13),    # Columbus Day: no rates, a session
        date(2021, 12, 31): date(2022, 1, 3)}


def test_the_catalogue_gives_each_maturity_its_own_first_day_and_says_what_the_treasury_says(lake):
    storage, run = lake
    fake = FakeTreasury({("nominal", 2002): table(OLD, "02/19/2002,1,2,3,4,5,6,7,8,", "02/15/2002,1,2,3,4,5,6,7,8,9"),
                         ("nominal", 2003): table(OLD, "01/02/2003,1,2,3,4,5,6,7,8,"),
                         ("real", 2004): table(REAL, "07/27/2004,1,2,3,4,", "07/26/2004,1,2,3,,")})
    run(fake, today=date(2004, 8, 2))
    frame, entries, inputs = treasury.curated(storage)
    assert set(entries) == set(frame["ticker"]) and "UST.1M" not in entries and "TIPS.30Y" not in entries
    assert inputs == treasury.inputs(storage)
    assert entries["TIPS.20Y"]["first_day"] == "2004-07-27" and entries["TIPS.5Y"]["first_day"] == "2003-01-05"
    long = rates_of(storage, "UST.30Y").index
    assert date(2002, 2, 15) in long and not [d for d in long if date(2002, 2, 15) < d < date(2004, 1, 1)]
    e = entries["UST.30Y"]
    assert e["what"].endswith("constant maturity of 30 years") and e["source"] == "treasury" and e["unit"] == "percent a year"
    assert "next session" in e["known"] and "6:00 p.m." in e["known"] and "February 9, 2006" in e["note"]
    assert "December 6, 2021" in e["note"] and "corrected" in e["note"]
    assert "before 2004-01-02" in series_rules.shown("TIPS.5Y", entries["TIPS.5Y"])["calculated_afterwards"]
    assert "calculated_afterwards" not in series_rules.shown("UST.30Y", e)


def test_every_name_can_be_written_in_submitted_code():
    names = [n for info in treasury.CURVES.values() for n in info["columns"].values()]
    assert len(set(names)) == 19
    for name in names:
        assert series_rules.check_name(name) == name
        assert staticcheck.check_code(f'def signal(data):\n    return data.ref("{name}").ffill()\n') == []


def test_the_commands_from_download_to_catalogue(research_instance, monkeypatch, capsys):
    storage = open_storage(research_instance)
    populate(research_instance, storage.root)
    monkeypatch.setattr(cli, "make_treasury_client", lambda inst: client(FakeTreasury()))
    at = ["--instance", str(research_instance.path)]
    assert cli.main(["ingest", "treasury", *at]) == 0
    assert "raw files downloaded, 0 unchanged, 0 up to date" in capsys.readouterr().out
    assert cli.main(["build-curated", *at]) == 0
    index = load_index(storage)
    assert index["series"]["UST.10Y"]["first_day"] == "1990-01-05"
    assert "UST.10Y" in set(read_dataset(storage, "series_daily")["ticker"])
    assert "series_daily" not in build_curated(storage, events=True)                  # nothing changed
    assert series_rules.wanted(research_instance) == []                               # off until the owner lists it
    monkeypatch.setattr(cli, "make_treasury_client", lambda inst: client(FakeTreasury({("nominal", 1990): 302})))
    assert cli.main(["ingest", "treasury", "--refresh", *at]) == 2
    assert "series.treasury.base_url" in capsys.readouterr().err
