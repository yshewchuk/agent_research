"""The sources of series, offline: Cboe's history files, ORATS's answers, the scheduled events,
the curated build of all three, the data check, and the commands. Every file and answer here is
made up, in the shape the source uses."""
import json
import re
from datetime import date, timedelta
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import pytest

from engine import cli, staticcheck
from engine import series as series_rules
from engine.cache import Cache
from engine.curated import build_curated, load_index, read_dataset
from engine.ingest import cboe, event_dates, events, orats
from engine.ingest.massive import HttpResponse, TransportError
from engine.quality import Report, check_series
from engine.storage import LocalStorage, open_storage
from engine.util import weekdays
from tests.helpers import populate
from tests.stores import set_config

TODAY = date(2022, 3, 1)
TOKEN = "made-up-token-0000"
DAYS = [date(2021, 11, 24), date(2021, 11, 26), date(2021, 11, 29)]


class FakeSource:
    """Answers by index or fund: bytes for a 200, a status, or an exception. A list is used up in order."""

    def __init__(self, answers):
        self.answers, self.urls = dict(answers), []

    def get(self, url, headers):
        self.urls.append(url)
        query = parse_qs(urlparse(url).query)
        name = query["ticker"][0] if "ticker" in query else urlparse(url).path.rsplit("/", 1)[-1].replace("_History.csv", "")
        answer = self.answers.get(name, 404)
        if isinstance(answer, list):
            answer = answer.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return HttpResponse(answer, b"") if isinstance(answer, int) else HttpResponse(200, answer)


def cboe_client(fake, sleeps=None):
    return cboe.CboeClient(fake, sleep=(sleeps if sleeps is not None else []).append, clock=lambda: 0.0)


def orats_client(fake, sleeps=None):
    return orats.OratsClient(TOKEN, fake, sleep=(sleeps if sleeps is not None else []).append, clock=lambda: 0.0)


def prices(*rows) -> bytes:
    return ("DATE,OPEN,HIGH,LOW,CLOSE\n" + "".join(f"{d:%m/%d/%Y},1,2,0.5,{v}\n" for d, v in rows)).encode()


def summary(day, ticker="SPY", iv30=0.2, iv90=0.25, call=0.18, put=0.24, updated=None) -> dict:
    return {"ticker": ticker, "tradeDate": day.isoformat(), "iv30d": iv30, "iv90d": iv90, "dlt25Iv30d": call,
            "dlt75Iv30d": put, "updatedAt": updated or f"{day}T20:46:00Z"}


def answer(*rows) -> bytes:
    return json.dumps({"data": list(rows)}).encode()


# ---------- Cboe ----------

def test_both_shapes_of_a_cboe_file_are_read_and_anything_else_is_refused():
    assert cboe.parse_history(prices((DAYS[0], 18.58), (DAYS[1], 28.62)), "VIX") == [(DAYS[0], 18.58), (DAYS[1], 28.62)]
    assert cboe.parse_history(b"\xef\xbb\xbfDATE,SKEW\r\n11/24/2021,141.5\r\n\r\n11/26/2021,\r\n", "SKEW") == [(DAYS[0], 141.5)]
    for body, message in ((b"", "empty"), (b"<html>moved</html>", "does not know"), (b"DATE,VIX\n", "no values"),
                          (b"DATE,SKEW\n11/24/2021,1\n", "does not know"), (b"DATE,VIX\nnot a day,1\n", "without a date")):
        with pytest.raises(cboe.CboeError, match=message):
            cboe.parse_history(body, "VIX")


def test_cboe_files_are_stored_once_and_a_changed_file_is_kept_beside_the_old_one(research_instance, tmp_path):
    storage, cache = LocalStorage(tmp_path / "lake"), Cache(research_instance)
    fake = FakeSource({"VIX": prices((DAYS[0], 18.0)), "VVIX": b"DATE,VVIX\n11/24/2021,110.5\n"})
    run = lambda **k: cboe.ingest_cboe(cboe_client(fake), storage, cache, ["VIX", "VVIX"], **{"today": TODAY, **k})
    assert run() == {"downloaded_files": 2, "unchanged": 0, "up_to_date": 0}
    assert run() == {"downloaded_files": 0, "unchanged": 0, "up_to_date": 2} and len(fake.urls) == 2
    assert run(refresh=True)["unchanged"] == 2
    fake.answers["VIX"] = prices((DAYS[0], 18.0), (DAYS[1], 28.0))
    later = TODAY + timedelta(days=1)
    assert run(today=later) == {"downloaded_files": 1, "unchanged": 1, "up_to_date": 0}
    assert len([k for k in storage.list("raw/series/cboe/VIX/")]) == 2
    newest = fake.answers["VIX"]
    fake.answers["VIX"] = prices((DAYS[0], 18.0))                           # the first file again, and the newest again
    assert run(today=later, refresh=True) == {"downloaded_files": 0, "unchanged": 2, "up_to_date": 0}
    assert list(cboe.curated(storage)[0].query("ticker == 'VIX'")["value"]) == [18.0]
    fake.answers["VIX"] = newest
    assert run(today=later, refresh=True)["unchanged"] == 2 and len(storage.list("raw/series/cboe/VIX/")) == 2
    frame, entries, _ = cboe.curated(storage)
    assert list(frame[frame.ticker == "VIX"]["value"]) == [18.0, 28.0]      # the latest file
    assert (frame["known_date"] == frame["date"]).all()
    assert entries["VIX"]["published_from"] == "2003-09-22" and entries["VIX"]["last_day"] == "2021-11-26"
    assert "calculated_afterwards" not in series_rules.shown("VIX", entries["VIX"])    # it begins after publication did


def test_values_from_before_publication_are_said_to_be_calculated_after_the_fact(research_instance, tmp_path):
    storage = LocalStorage(tmp_path / "lake")
    fake = FakeSource({"VIX9D": prices((date(2011, 1, 4), 15.0))})
    cboe.ingest_cboe(cboe_client(fake), storage, Cache(research_instance), ["VIX9D"], today=TODAY)
    entry = cboe.curated(storage)[1]["VIX9D"]
    assert entry["first_day"] == "2011-01-04" and entry["published_from"] == "2013-10-31"
    assert "October 2013" in entry["note"]
    # list_universe says so in words; the value keeps its own day as its known date and can be used
    assert "from 2011-01-04 to the day before 2013-10-31" in series_rules.shown("VIX9D", entry)["calculated_afterwards"]
    assert list(cboe.curated(storage)[0]["known_date"]) == [date(2011, 1, 4)]


def test_cboe_failures_are_retried_or_explained_and_other_indices_are_kept(research_instance, tmp_path):
    sleeps = []
    fake = FakeSource({"VIX": [429, TransportError("timed out"), prices((DAYS[0], 18.0))]})
    assert cboe_client(fake, sleeps).history("VIX") == prices((DAYS[0], 18.0)) and len(fake.urls) == 3
    with pytest.raises(cboe.CboeError, match="series.cboe.base_url"):
        cboe_client(FakeSource({"VIX": 301})).history("VIX")
    with pytest.raises(cboe.CboeError, match="giving up on VIX after 4 attempts: HTTP 503"):
        cboe_client(FakeSource({"VIX": 503})).history("VIX")
    with pytest.raises(cboe.CboeError, match="not an index this engine knows"):
        cboe_client(FakeSource({})).history("VIXX")
    storage = LocalStorage(tmp_path / "lake")
    with pytest.raises(cboe.CboeError, match="HTTP 404"):
        cboe.ingest_cboe(cboe_client(FakeSource({"VVIX": b"DATE,VVIX\n11/24/2021,110.5\n"})), storage,
                         Cache(research_instance), ["VIX", "VVIX"], today=TODAY)
    assert set(cboe.curated(storage)[1]) == {"VVIX"}


# ---------- ORATS ----------

def test_the_three_measures_of_a_fund_and_the_day_each_became_known():
    doc = {"data": [
        summary(DAYS[0]),
        summary(DAYS[1], updated="2021-11-26T17:46:00Z"),                 # an early close
        summary(DAYS[2], updated="2021-11-30T06:00:00Z"),                 # 01:00 in New York on the next day
        summary(date(2021, 11, 30), iv90=None, put=0),                    # two inputs missing
        summary(DAYS[0], iv30=9.9),                                       # a day listed twice: the first stays
    ]}
    f = orats.frames(doc, "SPY")
    of = {n: g.set_index("date") for n, g in f.groupby("ticker")}
    assert sorted(of) == ["SPY.IV30", "SPY.IVSKEW", "SPY.IVTERM"]
    assert of["SPY.IV30"].loc[DAYS[0], "value"] == 0.2 and len(of["SPY.IV30"]) == 4
    assert of["SPY.IVTERM"].loc[DAYS[0], "value"] == pytest.approx(0.05) and len(of["SPY.IVTERM"]) == 3
    assert of["SPY.IVSKEW"].loc[DAYS[0], "value"] == pytest.approx(0.06) and len(of["SPY.IVSKEW"]) == 3
    known = of["SPY.IV30"]["known_date"]
    assert known.loc[DAYS[0]] == DAYS[0] and known.loc[DAYS[1]] == DAYS[1] and known.loc[DAYS[2]] == date(2021, 11, 30)


def test_one_request_a_fund_asks_for_the_documented_fields_and_the_token_is_stored_nowhere(research_instance, tmp_path, monkeypatch):
    storage, cache = LocalStorage(tmp_path / "lake"), Cache(research_instance)
    days = list(weekdays(date(2021, 11, 1), DAYS[-1]))                       # enough for a level (orats_check)
    fake = FakeSource({"SPY": answer(*(summary(d) for d in days))})
    run = lambda end, **k: orats.ingest_orats(orats_client(fake), storage, cache, ["SPY", "ZZZ"], end, **{"today": TODAY, **k})
    s = run(days[-1])
    assert s == {"requests": 2, "downloaded_files": 1, "unchanged": 0, "up_to_date": 0, "no_history": ["ZZZ"]}
    url = urlparse(fake.urls[0])
    query = {k: v[0] for k, v in parse_qs(url.query).items()}
    assert (url.scheme, url.netloc, url.path) == ("https", "api.orats.io", "/datav2/hist/summaries")
    assert query == {"token": TOKEN, "ticker": "SPY",
                     "fields": "ticker,tradeDate,iv30d,iv90d,dlt25Iv30d,dlt75Iv30d,updatedAt"}
    assert run(days[-1])["requests"] == 0                                    # nothing new is wanted
    fake.answers["SPY"] = answer(*(summary(d) for d in [*days, date(2021, 11, 30)]))
    assert run(TODAY, today=TODAY + timedelta(days=1))["downloaded_files"] == 1      # a later day is
    # a second download on one day: only with refresh, and beside the first file
    later = TODAY + timedelta(days=1)
    assert run(TODAY, today=later)["requests"] == 0
    assert run(TODAY, today=later, refresh=True)["unchanged"] == 1
    fake.answers["SPY"] = answer(*(summary(d, iv30=0.3) for d in days))
    assert run(TODAY, today=later, refresh=True)["downloaded_files"] == 1
    assert len(storage.list("raw/series/orats/summaries/SPY/")) == 3
    assert orats.curated(storage)[0]["value"].iloc[0] == 0.3
    # an answer seen before becomes the latest again, and its file is not written a second time
    fake.answers["SPY"] = answer(*(summary(d) for d in days))
    monkeypatch.setattr(Cache, "stage_and_upload", lambda *a: pytest.fail("a raw file may not be rewritten"))
    assert run(TODAY, today=later, refresh=True)["unchanged"] == 1
    assert len(storage.list("raw/series/orats/summaries/SPY/")) == 3
    assert orats.curated(storage)[0]["value"].iloc[0] == 0.2
    for key in storage.list(""):
        assert TOKEN.encode() not in (orats.gzip.decompress(storage.get(key)) if key.endswith(".gz") else storage.get(key))
    entry = orats.curated(storage)[1]["SPY.IVSKEW"]
    assert entry["fund"] == "SPY" and entry["published_from"] is None and "no publication day" in entry["note"]


def test_no_orats_error_shows_the_token_or_the_address_of_a_request():
    for given in (401, 403, 418, 503, TransportError("network"), b"not json", json.dumps({"message": "x"}).encode(),
                  answer(summary(DAYS[0], ticker="QQQ"))):
        with pytest.raises(orats.OratsError) as e:
            orats_client(FakeSource({"SPY": given})).summaries("SPY")
        assert TOKEN not in str(e.value) and "http" not in str(e.value).replace("HTTP", "")
    with pytest.raises(orats.OratsError, match="https"):
        orats.OratsClient(TOKEN, FakeSource({}), base_url="http://api.orats.io/datav2")


def test_the_orats_download_is_off_until_the_owner_turns_it_on(research_instance, monkeypatch, capsys):
    monkeypatch.setattr(orats, "UrllibTransport", lambda *a, **k: pytest.fail("no request may be made"))
    monkeypatch.setenv("ORATS_API_KEY", TOKEN)
    assert cli.main(["ingest", "orats", "--instance", str(research_instance.path)]) == 2
    said = capsys.readouterr()
    assert "series.orats.download" in said.err and "docs/series.md" in said.err and TOKEN not in said.err + said.out


# ---------- scheduled events ----------

def series_of(frame, name):
    return frame[frame.ticker == name].set_index("date")["value"]


def test_the_expiry_moves_to_thursday_when_the_third_friday_is_a_holiday():
    frame, _ = events.build(date(2022, 4, 1), date(2022, 6, 30))
    to, since = series_of(frame, "OPEX.TO"), series_of(frame, "OPEX.SINCE")
    # 15 April 2022, the third Friday, was Good Friday
    assert [d for d in to.index if to[d] == 0] == [date(2022, 4, 14), date(2022, 5, 20), date(2022, 6, 17)]
    assert to[date(2022, 4, 13)] == 1 and since[date(2022, 4, 18)] == 1 and to[date(2022, 4, 18)] == 24
    quarterly = series_of(frame, "QOPEX.TO")
    assert [d for d in quarterly.index if quarterly[d] == 0] == [date(2022, 6, 17)]
    assert series_of(frame, "MONTH_END.TO")[date(2022, 4, 29)] == 0
    assert series_of(frame, "QTR_END.SINCE")[date(2022, 4, 1)] == 1          # the quarter ended on 31 March
    assert (frame["known_date"] == frame["date"]).all()


def test_a_release_on_a_day_the_exchange_is_closed_counts_as_the_next_session():
    frame, _ = events.build(date(2021, 3, 1), date(2021, 5, 28))
    jobs = series_of(frame, "JOBS.TO")
    # the jobs report of 2 April 2021 came out on Good Friday
    assert date(2021, 4, 2) not in jobs.index and jobs[date(2021, 4, 1)] == 1 and jobs[date(2021, 4, 5)] == 0


def test_a_release_that_was_moved_counts_on_its_scheduled_day_and_nothing_is_counted_before_the_table():
    frame, entries = events.build(date(2006, 6, 1), date(2013, 12, 31))
    assert series_of(frame, "CPI.TO")[date(2013, 10, 16)] == 0 and series_of(frame, "CPI.TO")[date(2013, 10, 30)] != 0
    assert entries["FOMC.TO"]["first_day"] == entries["FOMC.SINCE"]["first_day"] == "2007-01-31"
    assert entries["OPEX.TO"]["first_day"] == "2006-06-01"


def test_nothing_is_counted_after_the_last_listed_day_of_a_table():
    frame, entries = events.build(date(2027, 10, 1), date(2027, 12, 31))
    assert entries["FOMC.SINCE"]["last_day"] == entries["FOMC.TO"]["last_day"] == "2027-11-17"
    assert series_of(frame, "FOMC.SINCE").iloc[-1] == 0
    assert entries["JOBS.SINCE"]["last_day"] == "2027-12-03" and entries["OPEX.SINCE"]["last_day"] == "2027-12-31"


def test_the_table_of_scheduled_days_holds_whole_years_of_weekdays():
    for kind, per_year in (("FOMC", 8), ("CPI", 12), ("JOBS", 12)):
        listed = event_dates.scheduled(kind)
        assert all(d.weekday() < 5 for d in listed)
        assert {y: sum(d.year == y for d in listed) for y in range(2007, 2028)} == dict.fromkeys(range(2007, 2028), per_year)
        assert {date.fromisoformat(d) for d in event_dates.MOVED[kind]} <= set(listed)
        assert all(re.match(r"https://www\.(federalreserve|bls)\.gov/", s) for s in event_dates.SOURCES[kind])


# ---------- the curated build ----------

def test_every_source_is_built_into_one_dataset_with_its_catalogue_and_only_when_something_changed(research_instance, tmp_path):
    storage, cache = populate(research_instance, tmp_path / "lake"), Cache(research_instance)
    assert "series" not in load_index(storage) and "series_daily" not in build_curated(storage)
    span = list(weekdays(date(2020, 1, 1), date(2021, 12, 31)))
    cboe.ingest_cboe(cboe_client(FakeSource({"VIX": prices(*((d, 20.0) for d in span))})), storage, cache, ["VIX"], today=TODAY)
    orats.ingest_orats(orats_client(FakeSource({"AAA": answer(*(summary(d, ticker="AAA") for d in span))})), storage, cache,
                       ["AAA"], span[-1], today=TODAY)
    assert build_curated(storage, events=True)["series_daily"] == 2          # one file a year
    index = load_index(storage)
    assert {e["source"] for e in index["series"].values()} == {"cboe", "orats", "events"}
    table = read_dataset(storage, "series_daily")
    assert set(table["ticker"]) == set(index["series"])
    assert set(index["series"]) >= {"VIX", "AAA.IV30", "AAA.IVTERM", "AAA.IVSKEW", "OPEX.TO", "FOMC.SINCE"}
    before = storage.get("curated/index.json")
    assert "series_daily" not in build_curated(storage, events=True)         # nothing changed
    assert storage.get("curated/index.json") == before
    build_curated(storage, full=True, events=True)
    assert storage.get("curated/index.json") == before                       # and a full build gives the same files
    build_curated(storage, events=False)
    assert set(load_index(storage)["series"]) == {"VIX", "AAA.IV30", "AAA.IVTERM", "AAA.IVSKEW"}


def test_every_name_can_be_written_in_submitted_code():
    names = [*cboe.INDICES, *(f"{k}.{e}" for k in (*events.CALENDAR_EVENTS, *event_dates.KINDS) for e in ("TO", "SINCE")),
             *(orats.series_name("SPY", m) for m in orats.MEASURES)]
    for name in names:
        assert series_rules.check_name(name) == name
        assert staticcheck.check_code(f'def signal(data):\n    return data.ref("{name}").ffill()\n') == []


# ---------- the data check ----------

def test_the_data_check_reports_each_kind_of_fault():
    days = list(weekdays(date(2021, 1, 4), date(2021, 3, 1)))
    def rows(name, value=20.0, days=days):
        return pd.DataFrame({"ticker": name, "date": days, "known_date": days, "value": value})
    good, gap, early, wild = rows("GOOD"), rows("GAP", days=days[:5] + days[20:]), rows("EARLY"), rows("WILD")
    early.loc[3, "known_date"] = days[2]
    wild.loc[4, "value"] = 900.0
    table = pd.concat([good, gap, early, wild, wild.head(1), rows("STRAY")], ignore_index=True)
    catalogue = {n: {**series_rules.entry("w", "u", "made_up", days[0], days[-1]), "plausible": [5, 150]}
                 for n in ("GOOD", "GAP", "EARLY", "WILD", "EMPTY")}
    r = Report()
    check_series(r, table, catalogue)
    found = {k: v for k, v in r.findings.items() if k.startswith("series_")}
    assert [x.split(":")[0] for x in found["series_known_before_date"]] == ["EARLY"]
    assert [x.split(":")[0] for x in found["series_duplicate_days"]] == ["WILD"]
    assert [x.split(":")[0] for x in found["series_gaps"]] == ["GAP"]
    assert [x.split(":")[0] for x in found["series_implausible_values"]] == ["WILD"] and "900" in found["series_implausible_values"][0]
    assert [x.split(":")[0] for x in found["series_not_in_catalogue"]] == ["STRAY", "EMPTY"]
    assert r.hard_errors == 2
    # rows without a catalogue entry are still checked for what needs none
    lost = rows("STRAY", days=[days[0], days[20]])
    lost.loc[1, "value"] = np.nan
    r = Report()
    check_series(r, lost, {})
    assert [len(r.findings[k]) for k in ("series_not_in_catalogue", "series_gaps", "series_implausible_values")] == [1, 1, 1]
    bare = Report()
    check_series(bare, good.iloc[:0], {"GOOD": catalogue["GOOD"]})
    assert bare.findings["series_not_in_catalogue"] == ["GOOD: a catalogue entry and no rows"]
    check_series(bare, good.iloc[:0], {})
    assert not any(bare.findings.values())
    clean = Report()
    check_series(clean, good, {"GOOD": catalogue["GOOD"]})
    assert clean.hard_errors == 0 and not any(clean.findings.values())


def test_the_commands_from_download_to_report(research_instance, monkeypatch, capsys):
    storage = open_storage(research_instance)
    populate(research_instance, storage.root)
    set_config(research_instance, "universe", tradeable=["AAA", "BBB"], non_traded=["CCC"], benchmark_fund="AAA")
    fake = FakeSource({"VIX": prices(*((d, 20.0) for d in weekdays(date(2020, 1, 1), date(2021, 12, 31))))})
    monkeypatch.setattr(cli, "make_cboe_client", lambda inst: cboe_client(fake))
    at = ["--instance", str(research_instance.path)]
    assert cli.main(["ingest", "cboe", "--index", "VIX", *at]) == 0
    assert "1 raw files downloaded" in capsys.readouterr().out
    assert cli.main(["build-curated", *at]) == 0
    cli.main(["check-data", *at])
    report = (research_instance.reports_dir / "data_quality_curated.md").read_text()
    assert "Series (read, never held)" in report and "Gaps in a series (to explain): 0" in report
    assert "OPEX.TO" in load_index(storage)["series"]                        # `series.events` is on in the template
