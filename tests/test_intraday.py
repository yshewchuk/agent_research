"""Five-minute aggregates on a made-up market. No network or vendor credentials."""
import gzip
import json
from datetime import date, datetime, timedelta
from urllib.parse import parse_qs, urlsplit
from zoneinfo import ZoneInfo

import pytest
import yaml

from engine import cli
from engine.cache import Cache
from engine.curated import build_curated, load_index, read_dataset
from engine.ingest.funds import envelope
from engine.ingest.intraday import MANIFEST_KEY, ingest_intraday
from engine.ingest.massive import HttpResponse, MassiveAuthError, MassiveClient, MassiveError
from engine.ingest.yahoo import YahooClient
from engine.quality import Report, check_intraday
from engine.storage import LocalStorage, open_storage
from engine.util import gzip_bytes, sha256_hex
from engine.workingcopy import working_copy
from tests.fakes import FakeYahoo

NY = ZoneInfo("America/New_York")


def bar(day, time="09:30", price=10, volume=100):
    stamp = datetime.fromisoformat(f"{day}T{time}").replace(tzinfo=NY)
    return dict(t=int(stamp.timestamp() * 1000), o=price, h=price + 1, l=price - 1, c=price + 0.5, v=volume)


def session(day, count=78):
    start = datetime.fromisoformat(f"{day}T09:30")
    return [bar(day, (start + timedelta(minutes=5 * i)).strftime("%H:%M"), price=10 + i) for i in range(count)]


class Aggregates:
    def __init__(self):
        self.rows = {}
        self.daily = {}
        self.requests = []
        self.fail = {}
        self.page_size = 1000
        self.adjusted = False

    def get(self, url, headers):
        assert headers["Authorization"] == "Bearer test-key-not-real"
        parts = urlsplit(url)
        if parts.path.startswith("/v3/reference/"):
            return HttpResponse(200, b'{"results":[]}')
        _, v2, aggs, marker, ticker, _, factor, unit, first, last = parts.path.split("/")
        assert (v2, aggs, marker) == ("v2", "aggs", "ticker")
        query = parse_qs(parts.query)
        offset = int(query.pop("offset", ["0"])[0])
        assert query == {"adjusted": ["false"], "sort": ["asc"], "limit": ["50000"]}
        assert (factor, unit) in (("5", "minute"), ("1", "day"))
        self.requests.append((ticker, first, last, offset))
        if statuses := self.fail.get((first, offset)):
            return HttpResponse(statuses.pop(0), b"")
        data = self.rows if unit == "minute" else self.daily
        rows = [r for d, values in sorted(data.get(ticker, {}).items()) if first <= d <= last for r in values]
        end = offset + self.page_size
        page = {"ticker": ticker, "adjusted": self.adjusted, "status": "OK", "request_id": "example"}
        if rows:
            page["results"] = rows[offset:end]
        if end < len(rows):
            page["next_url"] = f"{parts.scheme}://{parts.netloc}{parts.path}?{parts.query}&offset={end}"
        return HttpResponse(200, json.dumps(page).encode())


@pytest.fixture
def source(research_instance, tmp_path):
    fake, sleeps = Aggregates(), []
    client = MassiveClient("test-key-not-real", fake, sleep=sleeps.append)
    storage = LocalStorage(tmp_path / "lake")

    def download(first, last, symbols=("AAA",)):
        return ingest_intraday(client, storage, Cache(research_instance), list(symbols),
                               date.fromisoformat(first), date.fromisoformat(last))

    return fake, storage, download, sleeps


def test_pages_month_boundaries_retries_and_recovery(source):
    fake, storage, download, sleeps = source
    first, last = "2024-01-31", "2024-03-04"
    fake.rows["AAA"] = {first: session(first, 3), last: [bar(last, "15:55")]}
    fake.page_size = 2
    fake.fail[first, 0] = [429, 503]
    result = download(first, last)
    assert result["downloaded_files"] == 3 and result["gaps"] == {}
    assert sleeps == [1, 2]
    assert fake.requests[2:] == [("AAA", first, first, 0), ("AAA", first, first, 2),
                                 ("AAA", "2024-02-01", "2024-02-29", 0), ("AAA", "2024-03-01", last, 0)]
    files = json.loads(storage.get(MANIFEST_KEY))["bars_5m"]["AAA"]["files"]
    assert [f["rows"] for f in files] == [3, 0, 1]
    pages = json.loads(gzip.decompress(storage.get(files[0]["key"])))["pages"]
    assert pages[0]["request_id"] == "example" and pages[0]["next_url"]
    assert pages[0]["results"] + pages[1]["results"] == session(first, 3)
    before = {f["key"]: storage.get(f["key"]) for f in files}
    fake.requests.clear()
    assert download(first, last) == {"downloaded_files": 0, "gaps": {}} and not fake.requests
    storage.delete(MANIFEST_KEY)
    download("2024-01-29", "2024-03-05")
    assert fake.requests == [("AAA", "2024-01-29", "2024-01-30", 0),
                             ("AAA", "2024-03-05", "2024-03-05", 0)]
    assert all(storage.get(k) == data for k, data in before.items())


def test_interrupted_page_does_not_claim_coverage(source):
    fake, storage, download, _ = source
    fake.rows["AAA"] = {"2024-01-31": [bar("2024-01-31", "15:55")], "2024-02-01": session("2024-02-01", 3)}
    fake.page_size = 2
    fake.fail["2024-02-01", 2] = [403]
    with pytest.raises(MassiveAuthError):
        download("2024-01-01", "2024-02-01")
    slot = json.loads(storage.get(MANIFEST_KEY))["bars_5m"]["AAA"]
    assert slot["covered_to"] == "2024-01-31" and slot["gaps"] == [["2024-02-01", "2024-02-01"]]
    assert download("2024-01-01", "2024-02-01")["downloaded_files"] == 1
    assert len([r for r in fake.requests if r[1] == "2024-01-01"]) == 1
    fake.adjusted = True
    with pytest.raises(MassiveError, match="unadjusted"):
        download("2024-01-01", "2024-02-02")


def test_exchange_time_dst_half_day_extended_hours_and_months(source, research_instance):
    fake, storage, download, _ = source
    days = ["2024-03-08", "2024-03-11", "2024-11-01", "2024-11-04"]
    rows = {day: [bar(day)] for day in days}
    half = "2024-11-29"
    rows[half] = [bar(half, "08:00"), *session(half, 42), bar(half, "13:00"), bar(half, "19:30")]
    rows["2024-11-28"] = [bar("2024-11-28")]  # Thanksgiving
    fake.rows["AAA"] = rows
    download(days[0], half)
    build_curated(storage)
    bars = read_dataset(storage, "bars_5m")
    assert len(bars) == 46 and bars.regular_session.all()
    assert (bars.known_date == bars.date).all()
    assert str(bars.bar_start.dt.tz) == "America/New_York"
    assert list(bars.bar_start.dt.tz_convert("UTC").dt.hour[:4]) == [14, 13, 13, 14]
    assert bars.bar_end.iloc[-1].strftime("%H:%M") == "13:00"
    assert bars.close.iloc[-1] == 51.5 and bars.volume.iloc[-1] == 100
    assert [e["partition"] for e in load_index(storage)["files"]] == ["month=2024-03", "month=2024-11"]
    with working_copy(research_instance, storage, half) as wc:
        assert "bars_5m" not in wc.files
    report = Report()
    check_intraday(report, storage, load_index(storage), read_dataset(storage, "bars_daily"))
    assert any("4 excluded" in msg for msg in report.findings["intraday_outside_session"])
    assert not any(half in msg for msg in report.findings["intraday_short_sessions"])
    assert not any("2024-11-28" in msg for msg in report.findings["intraday_short_sessions"])
    build_curated(storage, extended_hours=True)
    all_bars = read_dataset(storage, "bars_5m")
    assert len(all_bars) == 50 and all_bars.regular_session.sum() == 46
    assert all_bars.date.iloc[-1] == date.fromisoformat(half)  # next day in UTC
    build_curated(storage)
    assert read_dataset(storage, "bars_5m").equals(bars)


def test_rebuild_only_changed_month_even_when_empty(source, monkeypatch):
    fake, storage, download, _ = source
    first, last = "2024-04-30", "2024-06-03"
    fake.rows["AAA"] = {first: [bar(first)], last: [bar(last)]}
    download(first, last)
    assert build_curated(storage)["bars_5m"] == 3
    snapshot = {k: storage.get(k) for k in storage.list("curated")}
    build_curated(storage, full=True)
    assert snapshot == {k: storage.get(k) for k in storage.list("curated")}
    reads = []
    get = storage.get
    monkeypatch.setattr(storage, "get", lambda k, *sha256: reads.append(k) or get(k, *sha256))
    assert build_curated(storage)["bars_5m"] == 0
    assert not any(k.endswith(".gz") for k in reads)
    more = "2024-06-04"
    fake.rows["AAA"][more] = [bar(more)]
    download(first, more)
    assert build_curated(storage)["bars_5m"] == 1
    assert all("/2024-06" in k for k in reads if k.endswith(".gz"))
    assert len(read_dataset(storage, "bars_5m")) == 3
    report = Report()
    check_intraday(report, storage, load_index(storage), read_dataset(storage, "bars_daily"))
    assert any("2024-05-01: 0 of 78" in m for m in report.findings["intraday_short_sessions"])
    storage.delete(MANIFEST_KEY)
    build_curated(storage)
    assert not storage.list("curated/bars_5m") and "intraday" not in load_index(storage)


def test_overnight_and_repeated_bar(source):
    fake, storage, download, _ = source
    day = "2026-12-07"
    rows = [bar("2026-12-06", "21:00"), bar(day), bar(day)]
    fake.rows["AAA"] = {day: rows}
    download(day, day)
    build_curated(storage, extended_hours=True)
    bars = read_dataset(storage, "bars_5m")
    assert list(bars.date) == [date(2026, 12, 7)] * 2
    assert list(bars.regular_session) == [False, True]


def test_month_end_overnight_overlap_and_recovery(source):
    fake, storage, download, _ = source
    march, april = "2027-03-31", "2027-04-01"
    overnight = bar(march, "21:00")
    # The April response includes the previous evening. Also simulate a
    # page that overlaps it from March, including a bar unique to that page.
    fake.rows["AAA"] = {march: [bar(march), overnight, bar(march, "21:05")], april: [overnight, bar(april, "15:55")]}
    download(april, april)
    build_curated(storage, extended_hours=True)
    assert len(read_dataset(storage, "bars_5m")) == 2
    download(march, april)
    assert build_curated(storage, extended_hours=True)["bars_5m"] == 2
    files = load_index(storage)["files"]
    assert [(e["partition"], e["rows"]) for e in files] == [("month=2027-03", 1), ("month=2027-04", 3)]
    storage.delete(MANIFEST_KEY)
    fake.requests.clear()
    assert download(march, april) == {"downloaded_files": 0, "gaps": {}} and not fake.requests
    assert build_curated(storage, extended_hours=True)["bars_5m"] == 0
    build_curated(storage)
    assert len(read_dataset(storage, "bars_5m")) == 2


def test_cli_old_settings_and_non_traded_fund(research_instance, monkeypatch):
    inst = research_instance
    fake = Aggregates()
    monkeypatch.setattr("engine.ingest.massive.UrllibTransport", lambda: fake)
    (inst.config_dir / "universe.yaml").write_text("tradeable: [AAA]\nnon_traded: [BBB]\n")
    (inst.config_dir / "data.yaml").write_text('history_start: "2016-12-22"\n')
    day = "2017-01-03"
    fake.rows["AAA"] = {day: [bar(day, "09:25"), bar(day)]}
    args = ["--instance", str(inst.path)]
    assert cli.main(["ingest", "intraday", "--to", day, *args]) == 0
    assert sorted(fake.requests) == [(t, "2017-01-01", day, 0) for t in ("AAA", "BBB")]
    assert cli.main(["build-curated", *args]) == 0
    assert len(read_dataset(open_storage(inst), "bars_5m")) == 1
    assert cli.main(["check-data", *args]) == 0
    assert "## Five-minute bars" in (inst.reports_dir / "data_quality_curated.md").read_text()


def test_cli_gaps_and_daily_comparison(research_instance, monkeypatch):
    inst, fake = research_instance, Aggregates()
    monkeypatch.setattr("engine.ingest.massive.UrllibTransport", lambda: fake)
    day = "2024-05-03"
    (inst.config_dir / "universe.yaml").write_text("tradeable: [AAA, BBB, CCC]\n")
    settings = {"history_start": day, "intraday": {"history_start": day, "extended_hours": True}}
    (inst.config_dir / "data.yaml").write_text(yaml.safe_dump(settings))
    for ticker in inst.all_tickers:
        fake.rows[ticker] = {day: [bar(day, "09:25", 900), *session(day), bar(day, "16:00", 500)]}
        fake.daily[ticker] = {day: [dict(bar(day), o=10.009, h=88, l=9, c=87.5, v=8050)]}
    del fake.rows["BBB"][day][3]  # 09:40 absent, no substitute row
    fake.daily["CCC"][day] = [dict(bar(day), o=8, h=99, l=7, c=80, v=9000)]
    args = ["--instance", str(inst.path)]
    for kind in ("funds", "intraday"):
        assert cli.main(["ingest", kind, *args, "--to", day]) == 0
    assert cli.main(["build-curated", *args]) == 0
    assert cli.main(["check-data", *args]) == 0
    report = json.loads((inst.reports_dir / "data_quality_curated.json").read_text())
    assert report["summary"]["bars_5m"] == 239 and report["hard_errors"] == 0
    findings = report["findings"]
    assert findings["intraday_short_sessions"] == ["BBB 2024-05-03: 77 of 78 regular bars"]
    assert len(findings["intraday_outside_session"]) == 3
    assert "09:40" in findings["intraday_gaps"][0]
    mismatches = findings["intraday_daily_mismatch"]
    assert len(mismatches) == 2 and "BBB" in mismatches[0] and "volume" in mismatches[0]
    assert "CCC" in mismatches[1] and all(k in mismatches[1] for k in ("open", "high", "low", "close", "volume"))
    settings["quality"] = {"intraday_price_tolerance": 0, "intraday_volume_tolerance": 0}
    (inst.config_dir / "data.yaml").write_text(yaml.safe_dump(settings))
    assert cli.main(["check-data", *args]) == 0
    report = json.loads((inst.reports_dir / "data_quality_curated.json").read_text())
    assert "AAA" in report["findings"]["intraday_daily_mismatch"][0]


def test_yahoo_daily_source_keeps_massive_intraday(research_instance, monkeypatch):
    inst = research_instance
    day = "2024-07-03"
    massive = Aggregates()
    massive.rows["AAA"] = {day: session(day, 42)}
    yahoo = FakeYahoo({"AAA": {"bars": [(date.fromisoformat(day), 10, 52, 9, 51.5, 4200)]}})
    monkeypatch.setattr("engine.ingest.massive.UrllibTransport", lambda: massive)
    monkeypatch.setattr(cli, "make_yahoo_client", lambda inst: YahooClient(yahoo))
    (inst.config_dir / "universe.yaml").write_text("tradeable: [AAA]\n")
    settings = {"history_start": "1993-01-01", "funds_source": "yahoo", "intraday": {"history_start": day}}
    (inst.config_dir / "data.yaml").write_text(yaml.safe_dump(settings))
    args = ["--instance", str(inst.path)]
    for kind in ("funds", "intraday"):
        assert cli.main(["ingest", kind, *args, "--to", day]) == 0
    assert massive.requests == [("AAA", day, day, 0)]
    assert cli.main(["build-curated", *args]) == 0
    storage = open_storage(inst)
    assert {e["dataset"]: e["source"] for e in load_index(storage)["files"]} == {
        "bars_daily": "yahoo", "bars_5m": "massive"}
    assert cli.main(["check-data", *args]) == 0
    report = json.loads((inst.reports_dir / "data_quality_curated.json").read_text())
    assert not any(report["findings"].values())
    assert build_curated(storage, funds_source="massive")["bars_5m"] == 0
    assert len(read_dataset(storage, "bars_5m")) == 42


def test_late_last_day_retries_and_reports_gaps(source):
    fake, storage, download, _ = source
    days = ["2024-02-01", "2024-02-02", "2024-02-05"]  # Thu, Fri, Mon
    fake.rows["AAA"] = {d: session(d) for d in days}
    fake.rows["BBB"] = {d: session(d) for d in days[:2]}  # Monday not published yet

    r1 = download(days[0], days[-1], symbols=("AAA", "BBB"))
    assert r1 == {"downloaded_files": 2, "gaps": {"BBB": [["2024-02-05", "2024-02-05"]]}}
    manifest = json.loads(storage.get(MANIFEST_KEY))["bars_5m"]
    assert manifest["AAA"]["covered_to"] == "2024-02-05" and "gaps" not in manifest["AAA"]
    assert manifest["BBB"]["covered_to"] == "2024-02-02"
    assert manifest["BBB"]["gaps"] == [["2024-02-05", "2024-02-05"]]

    # Retry while Monday is still missing: AAA is untouched, BBB retries Monday once without piling up files.
    fake.requests.clear()
    r2 = download(days[0], days[-1], symbols=("AAA", "BBB"))
    assert fake.requests == [("BBB", "2024-02-05", "2024-02-05", 0)]
    assert r2 == {"downloaded_files": 1, "gaps": {"BBB": [["2024-02-05", "2024-02-05"]]}}
    before = {k: storage.get(k) for k in storage.list("raw/funds/bars_5m")}

    fake.requests.clear()
    r3 = download(days[0], days[-1], symbols=("AAA", "BBB"))
    assert fake.requests == [("BBB", "2024-02-05", "2024-02-05", 0)]
    assert r3 == {"downloaded_files": 0, "gaps": {"BBB": [["2024-02-05", "2024-02-05"]]}}
    assert {k: storage.get(k) for k in storage.list("raw/funds/bars_5m")} == before

    # Monday arrives: stored under a fresh key, earlier files intact, curated build has no duplicates.
    fake.rows["BBB"]["2024-02-05"] = session("2024-02-05")
    fake.requests.clear()
    r4 = download(days[0], days[-1], symbols=("AAA", "BBB"))
    assert fake.requests == [("BBB", "2024-02-05", "2024-02-05", 0)]
    assert r4 == {"downloaded_files": 1, "gaps": {}}
    assert all(storage.get(k) == data for k, data in before.items())
    bbb_files = json.loads(storage.get(MANIFEST_KEY))["bars_5m"]["BBB"]["files"]
    assert bbb_files[-1]["key"].endswith("2024-02-05_2024-02-05_retry1.json.gz")

    fake.requests.clear()
    assert download(days[0], days[-1], symbols=("AAA", "BBB")) == {"downloaded_files": 0, "gaps": {}}
    assert not fake.requests

    build_curated(storage)
    bars = read_dataset(storage, "bars_5m")
    assert len(bars) == 78 * 3 * 2
    assert not bars.duplicated(["ticker", "date", "bar_start"]).any()
    report = Report()
    check_intraday(report, storage, load_index(storage), read_dataset(storage, "bars_daily"))
    assert not any(report.findings.values())


def test_empty_tail_retries_without_accumulating_files_and_settles_when_old(source):
    fake, storage, download, _ = source
    r1 = download("2024-02-01", "2024-02-05")
    assert r1 == {"downloaded_files": 1, "gaps": {"AAA": [["2024-02-01", "2024-02-05"]]}}
    assert json.loads(storage.get(MANIFEST_KEY))["bars_5m"]["AAA"]["covered_to"] is None
    keys = storage.list("raw/funds/bars_5m")

    for end in ("2024-02-05", "2024-02-06", "2024-02-07"):
        r = download("2024-02-01", end)
        assert r == {"downloaded_files": 0, "gaps": {"AAA": [["2024-02-01", end]]}}
        assert storage.list("raw/funds/bars_5m") == keys
    assert len(fake.requests) == 4

    # Once bars arrive, they get a fresh key without overwriting the empty file.
    before = {k: storage.get(k) for k in keys}
    fake.rows["AAA"] = {d: session(d) for d in ("2024-02-01", "2024-02-02", "2024-02-05")}
    r = download("2024-02-01", "2024-02-05")
    assert r == {"downloaded_files": 1, "gaps": {}}
    assert all(storage.get(k) == data for k, data in before.items())
    slot = json.loads(storage.get(MANIFEST_KEY))["bars_5m"]["AAA"]
    assert slot["covered_to"] == "2024-02-05"
    assert slot["files"][-1]["key"].endswith("2024-02-01_2024-02-05_retry1.json.gz")
    build_curated(storage)
    assert len(read_dataset(storage, "bars_5m")) == 78 * 3

    # An empty month older than RECENT_DAYS settles once rechecked, leaving only the recent tail open.
    download("2024-02-01", "2024-02-29", symbols=("BBB",))
    fake.requests.clear()
    r = download("2024-02-01", "2024-03-15", symbols=("BBB",))
    assert fake.requests == [("BBB", "2024-02-01", "2024-02-29", 0), ("BBB", "2024-03-01", "2024-03-15", 0)]
    assert r["gaps"] == {"BBB": [["2024-03-01", "2024-03-15"]]}
    fake.requests.clear()
    r = download("2024-02-01", "2024-03-18", symbols=("BBB",))
    assert fake.requests == [("BBB", "2024-03-01", "2024-03-18", 0)]
    assert r["gaps"] == {"BBB": [["2024-03-01", "2024-03-18"]]}


def test_short_tail_retries_preserves_raw_and_deduplicates_curated(source):
    fake, storage, download, _ = source
    day1, day2 = "2024-02-01", "2024-02-02"
    fake.rows["AAA"] = {day1: session(day1), day2: session(day2, 42)}  # stops at 12:55 on a 16:00 day

    r1 = download(day1, day2)
    assert r1 == {"downloaded_files": 1, "gaps": {"AAA": [[day2, day2]]}}
    slot = json.loads(storage.get(MANIFEST_KEY))["bars_5m"]["AAA"]
    assert slot["covered_to"] == day1

    # Retrying while still short checks day2 again and does not pile up identical short files.
    fake.requests.clear()
    assert download(day1, day2) == {"downloaded_files": 1, "gaps": {"AAA": [[day2, day2]]}}
    assert fake.requests == [("AAA", day2, day2, 0)]
    before = {k: storage.get(k) for k in storage.list("raw/funds/bars_5m")}

    fake.requests.clear()
    assert download(day1, day2) == {"downloaded_files": 0, "gaps": {"AAA": [[day2, day2]]}}
    assert fake.requests == [("AAA", day2, day2, 0)]
    assert {k: storage.get(k) for k in storage.list("raw/funds/bars_5m")} == before

    # The rest of day2 arrives, including a revised volume on the 12:55 bar and extended-hours bars.
    full_day2 = [bar(day2, "08:00"), *session(day2), bar(day2, "16:05")]
    full_day2[42]["v"] = 250  # 12:55 bar revised from 100 to 250
    fake.rows["AAA"][day2] = full_day2
    fake.requests.clear()
    r4 = download(day1, day2)
    assert fake.requests == [("AAA", day2, day2, 0)]
    assert r4 == {"downloaded_files": 1, "gaps": {}}
    assert all(storage.get(k) == data for k, data in before.items())
    slot = json.loads(storage.get(MANIFEST_KEY))["bars_5m"]["AAA"]
    assert slot["covered_to"] == day2 and slot["files"][-1]["key"].endswith("2024-02-02_2024-02-02_retry1.json.gz")

    fake.requests.clear()
    assert download(day1, day2) == {"downloaded_files": 0, "gaps": {}} and not fake.requests

    # Curated build deduplicates overlapping bars, keeps the later revision and merges coverage.
    build_curated(storage)
    bars = read_dataset(storage, "bars_5m")
    assert len(bars) == 78 * 2
    assert not bars.duplicated(["ticker", "date", "bar_start"]).any()
    revised = bars[(bars.date == date(2024, 2, 2)) & (bars.bar_start.dt.strftime("%H:%M") == "12:55")]
    assert len(revised) == 1 and revised.volume.iloc[0] == 250
    info = load_index(storage)["intraday"]["month=2024-02"]
    assert info["coverage"]["AAA"] == [[day1, day2]]
    assert info["excluded"]["AAA"]["count"] == 2
    report = Report()
    check_intraday(report, storage, load_index(storage), read_dataset(storage, "bars_daily"))
    assert not report.findings["intraday_short_sessions"] and not report.findings["intraday_gaps"]

    # Conflicting bars inside a single raw file are still rejected.
    conflict_key = "raw/funds/bars_5m/CON/2024-02-01_2024-02-01.json.gz"
    conflict_gz = gzip_bytes(envelope("CON", "bars_5m", conflict_key, [
        {"results": [bar(day1, "09:30", price=10), bar(day1, "09:30", price=12)]},
    ]))
    storage.put(conflict_key, conflict_gz)
    m = json.loads(storage.get(MANIFEST_KEY))
    m["bars_5m"]["CON"] = {"files": [{
        "key": conflict_key, "from": day1, "to": day1, "sha256": sha256_hex(conflict_gz),
        "rows": 2, "months": ["2024-02"],
    }]}
    storage.put(MANIFEST_KEY, json.dumps(m).encode())
    with pytest.raises(ValueError, match="conflicting five-minute bars"):
        build_curated(storage, full=True)


def test_real_empty_ranges_before_first_bar_and_in_middle_settle(source):
    fake, storage, download, _ = source
    # Empty Jan-Feb (before first bar), complete March (ends Thu 2024-03-28 before Good Friday),
    # real empty April in the middle, complete early May.
    fake.rows["AAA"] = {
        "2024-03-01": session("2024-03-01"),
        "2024-03-28": session("2024-03-28"),
        "2024-05-01": session("2024-05-01"),
        "2024-05-03": session("2024-05-03"),
    }
    r1 = download("2024-01-01", "2024-05-03")
    assert r1 == {"downloaded_files": 5, "gaps": {}}
    slot = json.loads(storage.get(MANIFEST_KEY))["bars_5m"]["AAA"]
    assert slot["covered_to"] == "2024-05-03"
    by_from = {f["from"]: f for f in slot["files"]}
    for month_start in ("2024-01-01", "2024-02-01", "2024-04-01"):
        assert by_from[month_start]["rows"] == 0 and by_from[month_start]["settled"] is True

    fake.requests.clear()
    assert download("2024-01-01", "2024-05-03") == {"downloaded_files": 0, "gaps": {}} and not fake.requests

    # Moving history_start earlier into another pre-IPO empty month fetches it once and settles immediately.
    assert download("2023-12-01", "2024-05-03") == {"downloaded_files": 1, "gaps": {}}
    assert fake.requests == [("AAA", "2023-12-01", "2023-12-31", 0)]
    fake.requests.clear()
    assert download("2023-12-01", "2024-05-03") == {"downloaded_files": 0, "gaps": {}} and not fake.requests

    # Quality report still flags the empty April sessions in the middle.
    build_curated(storage)
    report = Report()
    check_intraday(report, storage, load_index(storage), read_dataset(storage, "bars_daily"))
    assert any("2024-04-01: 0 of 78" in m for m in report.findings["intraday_short_sessions"])


def test_half_day_session_and_holiday_tail_are_complete(source):
    fake, storage, download, _ = source
    half = "2024-11-29"  # Black Friday: 09:30-13:00 (42 bars)
    fake.rows["AAA"] = {half: session(half, 41)}  # missing 12:55 -> short
    assert download(half, half) == {"downloaded_files": 1, "gaps": {"AAA": [[half, half]]}}

    fake.rows["AAA"][half] = session(half, 42)  # full 42-bar half-day session
    fake.requests.clear()
    assert download(half, half) == {"downloaded_files": 1, "gaps": {}}
    assert json.loads(storage.get(MANIFEST_KEY))["bars_5m"]["AAA"]["covered_to"] == half
    fake.requests.clear()
    assert download(half, half) == {"downloaded_files": 0, "gaps": {}} and not fake.requests

    # Trailing holiday/weekend days (Good Friday 2024-03-29 + Sat/Sun) do not leave an open gap.
    fake.rows["BBB"] = {"2024-03-28": session("2024-03-28")}
    r = download("2024-03-01", "2024-03-31", symbols=("BBB",))
    assert r == {"downloaded_files": 1, "gaps": {}}
    assert json.loads(storage.get(MANIFEST_KEY))["bars_5m"]["BBB"]["covered_to"] == "2024-03-28"
    fake.requests.clear()
    assert download("2024-03-01", "2024-03-31", symbols=("BBB",)) == {"downloaded_files": 0, "gaps": {}}
    assert not fake.requests


def test_clock_change_dst_boundaries_and_extended_hours(source):
    fake, storage, download, _ = source
    # Spring forward: Sunday 2024-03-10. Monday 2024-03-11 closes at 16:00 EDT (20:00 UTC, 1h earlier in UTC).
    fake.rows["AAA"] = {"2024-03-08": session("2024-03-08"), "2024-03-11": session("2024-03-11")}
    assert download("2024-03-08", "2024-03-11") == {"downloaded_files": 1, "gaps": {}}
    fake.requests.clear()
    assert download("2024-03-08", "2024-03-11") == {"downloaded_files": 0, "gaps": {}} and not fake.requests

    # Fall back: Sunday 2024-11-03. Monday 2024-11-04 stopping at 14:55 EST (= 19:55 UTC, Friday's UTC close)
    # is still one hour short and must be retried.
    fake.rows["BBB"] = {
        "2024-11-01": session("2024-11-01"),
        "2024-11-04": session("2024-11-04", 66),  # 09:30-14:55 EST
    }
    r1 = download("2024-11-01", "2024-11-04", symbols=("BBB",))
    assert r1 == {"downloaded_files": 1, "gaps": {"BBB": [["2024-11-04", "2024-11-04"]]}}
    assert json.loads(storage.get(MANIFEST_KEY))["bars_5m"]["BBB"]["covered_to"] == "2024-11-01"

    # Full session plus 19:30 EST (= 00:30 UTC on 2024-11-05) stays on trade date 2024-11-04 and completes it.
    fake.rows["BBB"]["2024-11-04"] = [*session("2024-11-04"), bar("2024-11-04", "19:30")]
    fake.requests.clear()
    r2 = download("2024-11-01", "2024-11-04", symbols=("BBB",))
    assert fake.requests == [("BBB", "2024-11-04", "2024-11-04", 0)]
    assert r2 == {"downloaded_files": 1, "gaps": {}}
    assert json.loads(storage.get(MANIFEST_KEY))["bars_5m"]["BBB"]["covered_to"] == "2024-11-04"
    fake.requests.clear()
    assert download("2024-11-01", "2024-11-04", symbols=("BBB",)) == {"downloaded_files": 0, "gaps": {}}
    assert not fake.requests


def _strip_to_legacy_manifest(storage):
    """Rewrite raw/manifests/intraday.json to the pre-fix legacy shape."""
    manifest = json.loads(storage.get(MANIFEST_KEY))
    for slot in manifest["bars_5m"].values():
        slot["files"] = [{k: f[k] for k in ("key", "from", "to", "sha256", "rows", "months")} for f in slot["files"]]
        slot["covered_to"] = slot["files"][-1]["to"]
        slot.pop("gaps", None)
    storage.put(MANIFEST_KEY, json.dumps(manifest).encode())


def test_old_manifest_complete_months_late_day_short_day_and_malformed(source, monkeypatch):
    fake, storage, download, _ = source
    # 1. Complete old manifest (pre-IPO empty Jan, complete Feb, complete Mar through Thu 2024-03-28):
    # First run reads only the tail raw file (1 storage read) and makes 0 HTTP requests.
    fake.rows["AAA"] = {"2024-02-29": session("2024-02-29"), "2024-03-28": session("2024-03-28")}
    download("2024-01-01", "2024-03-31")
    _strip_to_legacy_manifest(storage)

    reads = []
    real_get = storage.get
    monkeypatch.setattr(storage, "get", lambda k, *sha256: reads.append(k) or real_get(k, *sha256))
    fake.requests.clear()
    assert download("2024-01-01", "2024-03-31") == {"downloaded_files": 0, "gaps": {}}
    assert not fake.requests
    assert [k for k in reads if k.endswith(".gz")] == ["raw/funds/bars_5m/AAA/2024-03-01_2024-03-31.json.gz"]
    assert json.loads(real_get(MANIFEST_KEY))["bars_5m"]["AAA"]["covered_to"] == "2024-03-28"

    # Second run over the migrated manifest does 0 raw reads and 0 HTTP requests.
    reads.clear()
    assert download("2024-01-01", "2024-03-31") == {"downloaded_files": 0, "gaps": {}}
    assert not fake.requests and not any(k.endswith(".gz") for k in reads)

    # 2. Old manifest hiding a late last day (2024-03-04 missing inside 2024-03-01_2024-03-04):
    # Complete earlier month (2024-02) is untouched; first run makes 1 request for the missing day.
    fake.rows["BBB"] = {"2024-02-29": session("2024-02-29"), "2024-03-01": session("2024-03-01")}
    download("2024-02-01", "2024-03-04", symbols=("BBB",))
    _strip_to_legacy_manifest(storage)
    fake.rows["BBB"]["2024-03-04"] = session("2024-03-04")
    fake.requests.clear()
    assert download("2024-02-01", "2024-03-04", symbols=("BBB",)) == {"downloaded_files": 1, "gaps": {}}
    assert fake.requests == [("BBB", "2024-03-04", "2024-03-04", 0)]

    # 3. Old manifest hiding a short last day (2024-03-04 stopped at 12:55):
    fake.rows["CCC"] = {"2024-03-01": session("2024-03-01"), "2024-03-04": session("2024-03-04", 42)}
    download("2024-03-01", "2024-03-04", symbols=("CCC",))
    _strip_to_legacy_manifest(storage)
    fake.rows["CCC"]["2024-03-04"] = session("2024-03-04")
    fake.requests.clear()
    assert download("2024-03-01", "2024-03-04", symbols=("CCC",)) == {"downloaded_files": 1, "gaps": {}}
    assert fake.requests == [("CCC", "2024-03-04", "2024-03-04", 0)]
    build_curated(storage)
    ccc = read_dataset(storage, "bars_5m")
    assert len(ccc[ccc.ticker == "CCC"]) == 78 * 2

    # 4. Old manifest with a trailing empty month (2024-02 complete, 2024-03 empty):
    # First run leaves complete 2024-02 untouched and makes 1 request for the trailing empty month.
    fake.rows["DDD"] = {"2024-02-29": session("2024-02-29")}
    download("2024-02-01", "2024-03-04", symbols=("DDD",))
    _strip_to_legacy_manifest(storage)
    fake.rows["DDD"]["2024-03-04"] = session("2024-03-04")
    fake.requests.clear()
    assert download("2024-02-01", "2024-03-04", symbols=("DDD",)) == {"downloaded_files": 1, "gaps": {}}
    assert fake.requests == [("DDD", "2024-03-01", "2024-03-04", 0)]

    # 5. Malformed listed file and checksum mismatch stop legacy migration with 0 HTTP requests.
    day = "2024-02-01"
    bad_key = f"raw/funds/bars_5m/BAD/{day}_{day}.json.gz"
    invalid = gzip_bytes(envelope("BAD", "bars_5m", bad_key, [{"results": [{"t": "bad"}]}]))
    storage.put(bad_key, invalid)
    bad_slot = {"covered_to": day, "files": [
        {"key": bad_key, "from": day, "to": day, "sha256": sha256_hex(invalid), "rows": 1, "months": ["2024-02"]},
    ]}
    m = json.loads(real_get(MANIFEST_KEY))
    m["bars_5m"]["BAD"] = bad_slot
    storage.put(MANIFEST_KEY, json.dumps(m).encode())
    fake.requests.clear()
    with pytest.raises(MassiveError, match="timestamp"):
        download(day, day, symbols=("BAD",))
    assert not fake.requests and real_get(bad_key) == invalid
    assert json.loads(real_get(MANIFEST_KEY))["bars_5m"]["BAD"] == bad_slot

    m["bars_5m"]["BAD"]["files"][0]["sha256"] = "0" * 64
    storage.put(MANIFEST_KEY, json.dumps(m).encode())
    with pytest.raises(MassiveError, match="cannot verify"):
        download(day, day, symbols=("BAD",))
    assert not fake.requests


def test_interrupted_upload_with_later_end_and_unreadable_middle(source):
    fake, storage, download, _ = source
    fake.rows["AAA"] = {"2024-02-01": session("2024-02-01"), "2024-02-02": session("2024-02-02")}
    assert download("2024-02-01", "2024-02-05")["gaps"] == {"AAA": [["2024-02-05", "2024-02-05"]]}
    # Occupy 2024-02-05_2024-02-05.json.gz with an empty attempt so the next successful upload uses _retry1.
    assert download("2024-02-01", "2024-02-05")["downloaded_files"] == 1
    saved = storage.get(MANIFEST_KEY)

    # Monday arrives and uploads _retry1.json.gz, then simulate losing the manifest save.
    fake.rows["AAA"]["2024-02-05"] = session("2024-02-05")
    assert download("2024-02-01", "2024-02-05") == {"downloaded_files": 1, "gaps": {}}
    storage.put(MANIFEST_KEY, saved)

    # Resume with a later end date (2024-02-06): recovers _retry1 and fetches only 2024-02-06.
    fake.rows["AAA"]["2024-02-06"] = session("2024-02-06")
    fake.requests.clear()
    assert download("2024-02-01", "2024-02-06") == {"downloaded_files": 1, "gaps": {}}
    assert fake.requests == [("AAA", "2024-02-06", "2024-02-06", 0)]
    assert json.loads(storage.get(MANIFEST_KEY))["bars_5m"]["AAA"]["covered_to"] == "2024-02-06"
    build_curated(storage)
    bars = read_dataset(storage, "bars_5m")
    assert len(bars) == 78 * 4 and not bars.duplicated(["ticker", "date", "bar_start"]).any()

    # An unreadable upload in the middle reserves its key and cannot be jumped over by a later valid orphan.
    fake.rows["BBB"] = {d: session(d) for d in (
        "2024-02-01", "2024-02-02", "2024-02-05", "2024-02-06", "2024-02-07", "2024-02-08",
    )}
    download("2024-02-01", "2024-02-04", symbols=("BBB",))
    broken = "raw/funds/bars_5m/BBB/2024-02-05_2024-02-06.json.gz"
    storage.put(broken, b"unreadable")
    later = "raw/funds/bars_5m/BBB/2024-02-07_2024-02-08.json.gz"
    later_pages = [{"ticker": "BBB", "adjusted": False,
                    "results": [*session("2024-02-07"), *session("2024-02-08")]}]
    storage.put(later, gzip_bytes(envelope("BBB", "bars_5m", later, later_pages)))
    fake.requests.clear()
    assert download("2024-02-01", "2024-02-08", symbols=("BBB",)) == {"downloaded_files": 1, "gaps": {}}
    assert fake.requests == [("BBB", "2024-02-05", "2024-02-06", 0)]
    assert storage.get(broken) == b"unreadable"
    bbb_keys = [f["key"] for f in json.loads(storage.get(MANIFEST_KEY))["bars_5m"]["BBB"]["files"]]
    assert broken not in bbb_keys and later in bbb_keys
    assert any(k.endswith("2024-02-05_2024-02-06_retry1.json.gz") for k in bbb_keys)
    build_curated(storage)
    bbb = read_dataset(storage, "bars_5m")
    bbb = bbb[bbb.ticker == "BBB"]
    assert len(bbb) == 78 * 6 and not bbb.duplicated(["ticker", "date", "bar_start"]).any()

    # Overnight spillover on March 31 (trade date April 1) must not claim April 1 is covered.
    fake.rows["OVN"] = {
        "2027-03-31": [*session("2027-03-31"), bar("2027-03-31", "21:00")],
        "2027-04-01": [bar("2027-03-31", "21:00"), *session("2027-04-01")],
    }
    assert download("2027-03-31", "2027-03-31", symbols=("OVN",)) == {"downloaded_files": 1, "gaps": {}}
    assert json.loads(storage.get(MANIFEST_KEY))["bars_5m"]["OVN"]["covered_to"] == "2027-03-31"
    fake.requests.clear()
    assert download("2027-03-31", "2027-04-01", symbols=("OVN",)) == {"downloaded_files": 1, "gaps": {}}
    assert fake.requests == [("OVN", "2027-04-01", "2027-04-01", 0)]
    assert json.loads(storage.get(MANIFEST_KEY))["bars_5m"]["OVN"]["covered_to"] == "2027-04-01"


@pytest.mark.parametrize("pages", [
    [{"results": [{"t": "bad"}]}],
    [{"results": [{"t": 10**30}]}],
    [{"results": [None]}],
    [{"results": 1}],
    [{"ticker": "AAA", "adjusted": True, "results": session("2024-02-01")}],
    [{"ticker": "OTHER", "adjusted": False, "results": session("2024-02-01")}],
    [{"ticker": "AAA", "adjusted": False, "results": session("2024-02-02")}],  # outside requested dates
])
def test_malformed_unlisted_upload_reserves_key_and_gets_retry(source, pages):
    fake, storage, download, _ = source
    day = "2024-02-01"
    fake.rows["AAA"] = {day: session(day)}
    key = f"raw/funds/bars_5m/AAA/{day}_{day}.json.gz"
    invalid = gzip_bytes(envelope("AAA", "bars_5m", key, pages))
    storage.put(key, invalid)

    assert download(day, day) == {"downloaded_files": 1, "gaps": {}}
    assert storage.get(key) == invalid
    slot = json.loads(storage.get(MANIFEST_KEY))["bars_5m"]["AAA"]
    entry, = slot["files"]
    assert entry["key"].endswith("_retry1.json.gz") and slot["covered_to"] == day

    # Deleting and rebuilding the manifest still skips the invalid upload and recovers _retry1.
    storage.delete(MANIFEST_KEY)
    fake.requests.clear()
    assert download(day, day) == {"downloaded_files": 0, "gaps": {}} and not fake.requests
    assert json.loads(storage.get(MANIFEST_KEY))["bars_5m"]["AAA"] == slot


def test_extended_hours_do_not_mask_incomplete_regular_session(source):
    fake, storage, download, _ = source
    day = "2024-02-02"
    # Regular session stops at 12:55, but an after-hours bar at 16:05 is present.
    fake.rows["AAA"] = {day: [*session(day, 42), bar(day, "16:05")]}
    assert download(day, day) == {"downloaded_files": 1, "gaps": {"AAA": [[day, day]]}}
    assert json.loads(storage.get(MANIFEST_KEY))["bars_5m"]["AAA"]["covered_to"] is None

    # Half-day missing its 12:55 regular close bar is still incomplete despite a 13:05 bar.
    half = "2024-11-29"
    fake.rows["BBB"] = {half: [*session(half, 41), bar(half, "13:05")]}
    assert download(half, half, symbols=("BBB",)) == {"downloaded_files": 1, "gaps": {"BBB": [[half, half]]}}

    # Adding the 15:55 / 12:55 regular close bars completes both sessions.
    fake.rows["AAA"][day] = [*session(day), bar(day, "16:05")]
    fake.rows["BBB"][half] = [*session(half, 42), bar(half, "13:05")]
    assert download(day, day) == {"downloaded_files": 1, "gaps": {}}
    assert download(half, half, symbols=("BBB",)) == {"downloaded_files": 1, "gaps": {}}


def test_short_response_revision_is_stored_before_settling(source):
    fake, storage, download, _ = source
    day = "2024-02-29"
    bars_v1 = session(day, 42)
    fake.rows["AAA"] = {day: bars_v1}
    assert download(day, day) == {"downloaded_files": 1, "gaps": {"AAA": [[day, day]]}}
    # Identical short retry does not upload another file.
    assert download(day, day) == {"downloaded_files": 0, "gaps": {"AAA": [[day, day]]}}

    # Same row count and final timestamp, revised volume on an open retry: must be stored.
    bars_v2 = [dict(r) for r in bars_v1]
    bars_v2[10]["v"] = 250
    fake.rows["AAA"][day] = bars_v2
    assert download(day, day) == {"downloaded_files": 1, "gaps": {"AAA": [[day, day]]}}
    assert download(day, day) == {"downloaded_files": 0, "gaps": {"AAA": [[day, day]]}}

    # Revise again on a later run where 2024-02-29 qualifies for settling (> RECENT_DAYS behind end):
    # must store the revised bars under a new key before settling, never discard them.
    bars_v3 = [dict(r) for r in bars_v1]
    bars_v3[10]["v"] = 375
    fake.rows["AAA"][day] = bars_v3
    r = download(day, "2024-03-15")
    assert r["downloaded_files"] == 2  # revised 2024-02-29 (settled) + empty 2024-03-01..15 (open)
    assert r["gaps"] == {"AAA": [["2024-03-01", "2024-03-15"]]}

    # Subsequent run does not re-request the settled February day.
    fake.requests.clear()
    download(day, "2024-03-15")
    assert fake.requests == [("AAA", "2024-03-01", "2024-03-15", 0)]

    build_curated(storage)
    bars = read_dataset(storage, "bars_5m")
    assert len(bars) == 42 and bars.volume.iloc[10] == 375


def test_overnight_spillover_only_response_deduplicates_without_claiming_coverage(source):
    fake, storage, download, _ = source
    march = "2027-03-31"
    fake.rows["AAA"] = {march: [bar(march, "21:00", volume=100)]}

    assert download(march, march) == {"downloaded_files": 1, "gaps": {"AAA": [[march, march]]}}
    assert json.loads(storage.get(MANIFEST_KEY))["bars_5m"]["AAA"]["covered_to"] is None
    keys = storage.list("raw/funds/bars_5m")

    # Repeated unchanged spillover-only answer does not create extra retry files and keeps March 31 open.
    for _ in range(2):
        assert download(march, march) == {"downloaded_files": 0, "gaps": {"AAA": [[march, march]]}}
        assert storage.list("raw/funds/bars_5m") == keys

    # Revised spillover bar uploads a new file; March 31 still remains uncovered until its own bars arrive.
    fake.rows["AAA"][march] = [bar(march, "21:00", volume=225)]
    assert download(march, march) == {"downloaded_files": 1, "gaps": {"AAA": [[march, march]]}}
    assert json.loads(storage.get(MANIFEST_KEY))["bars_5m"]["AAA"]["covered_to"] is None

    fake.rows["AAA"][march] = [*session(march), bar(march, "21:00", volume=225)]
    assert download(march, march) == {"downloaded_files": 1, "gaps": {}}
    assert json.loads(storage.get(MANIFEST_KEY))["bars_5m"]["AAA"]["covered_to"] == march
    build_curated(storage, extended_hours=True)
    bars = read_dataset(storage, "bars_5m")
    april_overnight = bars[bars.date == date(2027, 4, 1)]
    assert len(april_overnight) == 1 and april_overnight.volume.iloc[0] == 225


def test_curated_revision_order_prefers_newer_upload_over_requested_dates(source):
    fake, storage, download, _ = source
    # Path 1: later run uses an earlier --to (2024-02-01..02 after open 2024-02-01..05).
    partial_feb1 = session("2024-02-01", 42)
    fake.rows["AAA"] = {"2024-02-01": partial_feb1}
    assert download("2024-02-01", "2024-02-05") == {"downloaded_files": 1, "gaps": {"AAA": [["2024-02-01", "2024-02-05"]]}}
    saved = storage.get(MANIFEST_KEY)

    revised_feb1 = session("2024-02-01")
    revised_feb1[0]["v"] = 300
    fake.rows["AAA"] = {"2024-02-01": revised_feb1, "2024-02-02": session("2024-02-02")}
    assert download("2024-02-01", "2024-02-02") == {"downloaded_files": 1, "gaps": {}}
    build_curated(storage)
    aaa = read_dataset(storage, "bars_5m")
    feb1_open = aaa[(aaa.ticker == "AAA") & (aaa.date == date(2024, 2, 1)) & (aaa.bar_start.dt.strftime("%H:%M") == "09:30")]
    assert len(feb1_open) == 1 and feb1_open.volume.iloc[0] == 300

    # Also verify crash-recovery preserves revision precedence when the newer earlier-`to` file is unlisted.
    storage.put(MANIFEST_KEY, saved)
    fake.requests.clear()
    assert download("2024-02-01", "2024-02-02") == {"downloaded_files": 0, "gaps": {}} and not fake.requests
    build_curated(storage, full=True)
    aaa = read_dataset(storage, "bars_5m")
    feb1_open = aaa[(aaa.ticker == "AAA") & (aaa.date == date(2024, 2, 1)) & (aaa.bar_start.dt.strftime("%H:%M") == "09:30")]
    assert len(feb1_open) == 1 and feb1_open.volume.iloc[0] == 300

    # Path 2: later run uses an earlier history_start (2024-02-01..05 after open 2024-02-02..05).
    fake.rows["BBB"] = {"2024-02-02": session("2024-02-02", 42)}
    assert download("2024-02-02", "2024-02-05", symbols=("BBB",)) == {
        "downloaded_files": 1, "gaps": {"BBB": [["2024-02-02", "2024-02-05"]]},
    }
    revised_feb2 = session("2024-02-02")
    revised_feb2[0]["v"] = 450
    fake.rows["BBB"] = {
        "2024-02-01": session("2024-02-01"),
        "2024-02-02": revised_feb2,
        "2024-02-05": session("2024-02-05"),
    }
    assert download("2024-02-01", "2024-02-05", symbols=("BBB",)) == {"downloaded_files": 1, "gaps": {}}
    build_curated(storage)
    bbb = read_dataset(storage, "bars_5m")
    feb2_open = bbb[(bbb.ticker == "BBB") & (bbb.date == date(2024, 2, 2)) & (bbb.bar_start.dt.strftime("%H:%M") == "09:30")]
    assert len(feb2_open) == 1 and feb2_open.volume.iloc[0] == 450
