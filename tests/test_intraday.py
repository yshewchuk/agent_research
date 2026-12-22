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
from engine.ingest.intraday import MANIFEST_KEY, ingest_intraday
from engine.ingest.massive import HttpResponse, MassiveAuthError, MassiveClient, MassiveError
from engine.ingest.yahoo import YahooClient
from engine.quality import Report, check_intraday
from engine.storage import LocalStorage, open_storage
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
    fake.rows["AAA"] = {first: session(first, 3), last: [bar(last)]}
    fake.page_size = 2
    fake.fail[first, 0] = [429, 503]
    assert download(first, last)["downloaded_files"] == 3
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
    assert download(first, last)["downloaded_files"] == 0 and not fake.requests
    storage.delete(MANIFEST_KEY)
    download("2024-01-29", "2024-03-05")
    assert fake.requests == [("AAA", "2024-01-29", "2024-01-30", 0),
                             ("AAA", "2024-03-05", "2024-03-05", 0)]
    assert all(storage.get(k) == data for k, data in before.items())


def test_interrupted_page_does_not_claim_coverage(source):
    fake, storage, download, _ = source
    fake.rows["AAA"] = {"2024-02-01": session("2024-02-01", 3)}
    fake.page_size = 2
    fake.fail["2024-02-01", 2] = [403]
    with pytest.raises(MassiveAuthError):
        download("2024-01-01", "2024-02-01")
    assert json.loads(storage.get(MANIFEST_KEY))["bars_5m"]["AAA"]["covered_to"] == "2024-01-31"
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
    monkeypatch.setattr(storage, "get", lambda k: reads.append(k) or get(k))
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
    fake.rows["AAA"] = {march: [bar(march), overnight, bar(march, "21:05")], april: [overnight, bar(april)]}
    download(april, april)
    build_curated(storage, extended_hours=True)
    assert len(read_dataset(storage, "bars_5m")) == 2
    download(march, april)
    assert build_curated(storage, extended_hours=True)["bars_5m"] == 2
    files = load_index(storage)["files"]
    assert [(e["partition"], e["rows"]) for e in files] == [("month=2027-03", 1), ("month=2027-04", 3)]
    storage.delete(MANIFEST_KEY)
    assert download(march, april)["downloaded_files"] == 0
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
