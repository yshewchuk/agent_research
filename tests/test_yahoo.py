"""Yahoo as a source of fund history: prices put back as traded, ingestion, the curated build,
the source setting, the comparison of sources, and fund history older than the market-days data.
Offline: every answer comes from tests.fakes.FakeYahoo, built from made-up numbers."""
import gzip
import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
import yaml

from engine import cli
from engine.cache import Cache
from engine.config import Instance
from engine.curated import build_curated, load_index, read_dataset
from engine.ingest import yahoo
from engine.ingest import compare
from engine.ingest.compare import compare_fund, format_result
from engine.ingest.massive import MassiveClient
from engine.ingest.yahoo import YahooClient, YahooError, chart_frames, ingest_yahoo_funds
from engine.instance import init_instance
from engine.runs import matches_calendar
from engine.sandbox.market import build_market
from engine.storage import LocalStorage
from engine.util import pretty_json, weekdays
from tests.fakes import FakeMassive, FakeYahoo
from tests.helpers import populate

TODAY = date(2022, 3, 1)


def client(fake, sleeps=None):
    sleeps = [] if sleeps is None else sleeps
    return YahooClient(fake, sleep=sleeps.append, clock=lambda: 0.0)


def days(start: date, n: int) -> list[date]:
    out = []
    for d in weekdays(start, start + timedelta(days=3 * n)):
        out.append(d)
        if len(out) == n:
            break
    return out


def inverse_fund() -> dict:
    """An inverse fund as traded: prices drift down, then two reverse splits (4 old shares into 1,
    then 5 into 1) and a forward split (1 into 2); dividends before and after them."""
    ds = days(date(2021, 1, 4), 40)
    closes = [round(10.0 * 0.99 ** i, 2) for i in range(40)]
    splits = [(ds[10], 4.0, 1.0), (ds[20], 5.0, 1.0), (ds[30], 1.0, 2.0)]
    ratio = 1.0
    bars = []
    for i, (d, c) in enumerate(zip(ds, closes)):
        for sd, f, t in splits:
            if sd == d:
                ratio *= f / t
        p = round(c * ratio, 2)
        bars.append((d, round(p * 1.01, 2), round(p * 1.02, 2), round(p * 0.98, 2), p, 20_000_000 // int(ratio * 2)))
    dividends = [(ds[5], 0.03), (ds[15], 0.11), (ds[25], 0.37), (ds[35], 0.2)]
    return {"bars": bars, "splits": splits, "dividends": dividends}


# ---------- putting prices back as traded ----------

def test_undoing_split_adjustment_including_reverse_splits():
    fund = inverse_fund()
    fake = FakeYahoo({"SQX": fund})
    doc = fake.chart("SQX", date(2021, 1, 1), date(2021, 6, 1))
    # what Yahoo sends is adjusted: the first close is 10 * 4 * 5 / 2 = 100 in today's shares
    assert doc["chart"]["result"][0]["indicators"]["quote"][0]["close"][0] == pytest.approx(100.0)
    bars, splits, _ = chart_frames(doc, "SQX")
    assert [b[0] for b in fund["bars"]] == list(bars["date"])
    for k, name in enumerate(("open", "high", "low", "close"), start=1):
        assert list(bars[name]) == [b[k] for b in fund["bars"]]          # exactly as traded
    assert list(bars["volume"]) == [float(b[5]) for b in fund["bars"]]
    assert bars["vwap"].isna().all() and bars["trades"].isna().all()
    assert [(r.known_date, r.split_from, r.split_to) for r in splits.itertuples()] == fund["splits"]
    # the curated rule then gives a smooth total-return series across all three splits
    market = build_market(bars, splits, pd.DataFrame(columns=["ticker", "known_date", "cash_amount"]))
    close = market.column("SQX", "close")
    assert np.allclose(close[1:] / close[:-1], 0.99, atol=2e-3)


def test_dividends_are_put_back_in_units_of_their_day():
    fund = inverse_fund()
    doc = FakeYahoo({"SQX": fund}).chart("SQX", date(2021, 1, 1), date(2021, 6, 1))
    sent = sorted(v["amount"] for v in doc["chart"]["result"][0]["events"]["dividends"].values())
    assert sent[-1] == pytest.approx(0.03 * 20 / 2)                    # Yahoo's figure is in today's shares
    _, _, dividends = chart_frames(doc, "SQX")
    assert [(r.known_date, r.cash_amount) for r in dividends.itertuples()] == fund["dividends"]
    assert set(dividends["currency"]) == {"USD"}


def test_a_split_after_the_window_still_moves_yahoos_prices():
    """Yahoo adjusts for splits it does not list when the request ends before them; asking only
    for an early window would leave the prices in the wrong units."""
    fund = inverse_fund()
    early = FakeYahoo({"SQX": fund}).chart("SQX", date(2021, 1, 1), fund["bars"][5][0])
    assert "events" not in early["chart"]["result"][0]
    bars, _, _ = chart_frames(early, "SQX")
    assert bars["close"].iloc[0] == pytest.approx(100.0)                # not 10: this is why ingestion asks to today
    url = client(FakeYahoo({})).url("SQX", date(2021, 1, 1), date(2021, 2, 1))
    assert "period1=1609459200" in url and "period2=1612137600" in url and "interval=1d" in url


def test_bars_after_the_last_day_are_left_out_but_events_kept():
    fund = inverse_fund()
    doc = FakeYahoo({"SQX": fund}).chart("SQX", date(2021, 1, 1), date(2021, 6, 1))
    through = fund["bars"][12][0]
    bars, splits, dividends = chart_frames(doc, "SQX", through=through)
    assert bars["date"].max() == through and len(bars) == 13
    assert len(splits) == 3 and len(dividends) == 4


def test_unusable_rows_and_answers():
    fund = inverse_fund()
    doc = FakeYahoo({"SQX": fund}).chart("SQX", date(2021, 1, 1), date(2021, 6, 1))
    res = doc["chart"]["result"][0]
    res["indicators"]["quote"][0]["close"][3] = None                    # a day without a close
    res["timestamp"].append(res["timestamp"][-1] + 3600)                # the last day sent twice
    for k in res["indicators"]["quote"][0]:
        res["indicators"]["quote"][0][k].append(1.0)
    bars, _, _ = chart_frames(doc, "SQX")
    assert len(bars) == 39 and bars["date"].is_unique and bars["close"].iloc[-1] == fund["bars"][-1][4]
    with pytest.raises(YahooError, match="answered for"):
        chart_frames(doc, "OTHER")
    with pytest.raises(YahooError, match="no data"):
        chart_frames({"chart": {"result": None, "error": {"description": "No data found"}}}, "SQX")


# ---------- the client ----------

def test_client_paces_retries_and_reports_unknown_symbols():
    fake = FakeYahoo({"SQX": inverse_fund()})
    fake.failures = [("SQX", 429), ("SQX", 503)]
    fake.network_failures = ["SQX"]
    sleeps = []
    c = client(fake, sleeps)
    doc = c.chart("SQX", date(2021, 1, 1), date(2021, 6, 1))
    assert doc["chart"]["result"][0]["meta"]["symbol"] == "SQX"
    assert fake.count("SQX") == 4
    assert [s for s in sleeps if s > 1.0] == [2.0, 4.0, 8.0]           # backoff after each failure
    assert sleeps.count(1.0) == 3                                         # and one second between requests
    assert all(h["User-Agent"] and "Authorization" not in h for _, h in fake.requests)
    with pytest.raises(YahooError, match="No data found"):
        c.chart("NOPE", date(2021, 1, 1), date(2021, 6, 1))
    fake.failures = [("SQX", 403)]
    with pytest.raises(YahooError, match="HTTP 403"):
        c.chart("SQX", date(2021, 1, 1), date(2021, 6, 1))
    fake.failures = [("SQX", 500)] * 5
    with pytest.raises(YahooError, match="giving up"):
        c.chart("SQX", date(2021, 1, 1), date(2021, 6, 1))


# ---------- ingestion ----------

def lake(research_instance, tmp_path):
    return LocalStorage(tmp_path / "lake"), Cache(research_instance)


def test_ingest_is_idempotent_and_resumable(research_instance, tmp_path):
    fake = FakeYahoo.from_massive(FakeMassive(), ["AAA", "BBB"], date(2020, 1, 1), date(2022, 2, 28))
    storage, cache = lake(research_instance, tmp_path)
    c = client(fake)
    args = (c, storage, cache, ["AAA", "BBB"], date(2020, 1, 1))
    s = ingest_yahoo_funds(*args, date(2021, 12, 31), today=TODAY)
    assert s["downloaded_files"] == 2 and fake.count("chart/AAA") == 1
    key = "raw/funds/yahoo/AAA/2022-03-01_2020-01-01_2021-12-31.json.gz"
    raw = json.loads(gzip.decompress(storage.get(key)))
    assert raw["source"] == "yahoo" and raw["kind"] == "yahoo_chart" and raw["request"]["until"] == "2022-03-03"
    manifest = json.loads(storage.get(yahoo.MANIFEST_KEY))
    assert manifest["source"] == "yahoo"
    entry = manifest["funds"]["AAA"]["files"][0]
    assert entry["source"] == "yahoo" and entry["to"] == "2021-12-31" and entry["from"] == "2020-01-01"
    assert not [p for p in research_instance.cache_dir.rglob("*") if p.is_file()]

    before = {k: storage.get(k) for k in storage.list()}
    assert ingest_yahoo_funds(*args, date(2021, 12, 31), today=TODAY)["downloaded_files"] == 0
    assert ingest_yahoo_funds(*args, date(2021, 6, 30), today=date(2022, 3, 2))["downloaded_files"] == 0
    assert len(fake.requests) == 2                                        # nothing asked again
    # a later last day: the whole history again, as a new file; the old file is untouched
    ingest_yahoo_funds(*args, date(2022, 2, 25), today=date(2022, 3, 2))
    assert fake.count("chart/AAA") == 2
    for k, v in before.items():
        if k != yahoo.MANIFEST_KEY:
            assert storage.get(k) == v
    files = json.loads(storage.get(yahoo.MANIFEST_KEY))["funds"]["AAA"]["files"]
    assert [f["to"] for f in files] == ["2021-12-31", "2022-02-25"]
    # an earlier history_start asks again, the same day and for the same end; the build uses the new file
    ingest_yahoo_funds(c, storage, cache, ["AAA"], date(2019, 1, 1), date(2022, 2, 25), today=date(2022, 3, 2))
    assert fake.count("chart/AAA") == 3 and "period1=1546300800" in fake.requests[-1][0]

    def selected():
        return dict(yahoo.latest_files(json.loads(storage.get(yahoo.MANIFEST_KEY))))["AAA"]

    assert (selected()["from"], selected()["to"]) == ("2019-01-01", "2022-02-25")
    assert selected()["key"] == "raw/funds/yahoo/AAA/2022-03-02_2019-01-01_2022-02-25.json.gz"
    assert ingest_yahoo_funds(c, storage, cache, ["AAA"], date(2019, 1, 1), date(2022, 2, 25),
                              today=date(2022, 3, 2))["downloaded_files"] == 0      # unchanged: nothing asked
    assert fake.count("chart/AAA") == 3
    # a later start with a later end: the new download still covers everything before it
    ingest_yahoo_funds(c, storage, cache, ["AAA"], date(2021, 1, 1), date(2022, 2, 28), today=date(2022, 3, 3))
    assert fake.count("chart/AAA") == 4 and "period1=1546300800" in fake.requests[-1][0]
    assert (selected()["from"], selected()["to"]) == ("2019-01-01", "2022-02-28")
    # a refresh asks again once a day
    for _ in range(2):
        ingest_yahoo_funds(c, storage, cache, ["AAA"], date(2019, 1, 1), date(2022, 2, 28), refresh=True,
                           today=date(2022, 3, 4))
    assert fake.count("chart/AAA") == 5 and selected()["fetched_on"] == "2022-03-04"


def test_ingest_resumes_after_a_failure_and_a_lost_manifest(research_instance, tmp_path):
    fake = FakeYahoo.from_massive(FakeMassive(), ["AAA", "BBB"], date(2020, 1, 1), date(2021, 12, 31))
    fake.failures = [("chart/AAA", 403)]
    storage, cache = lake(research_instance, tmp_path)
    c = client(fake)
    with pytest.raises(YahooError):
        ingest_yahoo_funds(c, storage, cache, ["AAA", "BBB"], date(2020, 1, 1), date(2021, 12, 31), today=TODAY)
    manifest = json.loads(storage.get(yahoo.MANIFEST_KEY))
    assert list(manifest["funds"]) == ["BBB"]                             # BBB was kept
    ingest_yahoo_funds(c, storage, cache, ["AAA", "BBB"], date(2020, 1, 1), date(2021, 12, 31), today=TODAY)
    assert fake.count("chart/BBB") == 1 and fake.count("chart/AAA") == 2
    # a run that uploaded its files and died before saving the manifest: the files are picked up
    storage.delete(yahoo.MANIFEST_KEY)
    ingest_yahoo_funds(c, storage, cache, ["AAA", "BBB"], date(2020, 1, 1), date(2021, 12, 31), today=TODAY)
    assert fake.count("chart/BBB") == 1 and fake.count("chart/AAA") == 2
    assert sorted(json.loads(storage.get(yahoo.MANIFEST_KEY))["funds"]) == ["AAA", "BBB"]


def test_a_fund_launched_after_history_start_starts_at_its_first_bar(research_instance, tmp_path):
    fund = inverse_fund()
    fake = FakeYahoo({"SQX": fund, **FakeYahoo.from_massive(FakeMassive(), ["BBB"], date(2020, 1, 1),
                                                             date(2021, 12, 31)).funds})
    storage, cache = lake(research_instance, tmp_path)
    ingest_yahoo_funds(client(fake), storage, cache, ["BBB", "SQX"], date(2015, 1, 1), date(2021, 12, 31),
                       today=TODAY)
    build_curated(storage, funds_source="yahoo")
    bars = read_dataset(storage, "bars_daily")
    first = bars.groupby("ticker")["date"].min()
    assert first["SQX"] == fund["bars"][0][0] and first["BBB"] == date(2020, 1, 1)


# ---------- the curated build ----------

def test_a_curated_build_from_yahoo_gives_the_same_adjusted_returns_as_from_massive(research_instance, tmp_path):
    funds = ["AAA", "BBB", "CCC"]
    massive = populate(research_instance, tmp_path / "massive", funds=funds, market=None)
    fake = FakeYahoo.from_massive(FakeMassive(), funds, date(2020, 1, 1), date(2022, 2, 28))  # more than is kept
    storage = LocalStorage(tmp_path / "yahoo")
    ingest_yahoo_funds(client(fake), storage, Cache(research_instance), funds, date(2020, 1, 1), date(2021, 12, 31),
                       today=TODAY)
    report = build_curated(storage, funds_source="yahoo")
    assert report["bars_daily"] > 0
    assert {e["source"] for e in load_index(storage)["files"] if e["dataset"] == "bars_daily"} == {"yahoo"}

    m = {ds: read_dataset(massive, ds) for ds in ("bars_daily", "splits", "dividends")}
    y = {ds: read_dataset(storage, ds) for ds in ("bars_daily", "splits", "dividends")}
    assert len(m["bars_daily"]) == len(y["bars_daily"])
    assert list(m["bars_daily"]["date"]) == list(y["bars_daily"]["date"])
    assert np.allclose(m["bars_daily"]["close"], y["bars_daily"]["close"], rtol=1e-7, atol=0)
    assert np.allclose(m["bars_daily"]["volume"], y["bars_daily"]["volume"])
    pd.testing.assert_frame_equal(m["splits"], y["splits"])
    assert list(m["dividends"]["known_date"]) == list(y["dividends"]["known_date"])
    assert np.allclose(m["dividends"]["cash_amount"], y["dividends"]["cash_amount"], rtol=1e-7, atol=0)

    mk = build_market(m["bars_daily"], m["splits"], m["dividends"])
    yk = build_market(y["bars_daily"], y["splits"], y["dividends"])
    assert np.array_equal(mk.keys, yk.keys) and mk.symbols == yk.symbols
    for f in ("open", "high", "low", "close", "volume"):
        a, b = mk.arrays[f], yk.arrays[f]
        assert np.allclose(a[1:] / a[:-1], b[1:] / b[:-1], rtol=1e-6, equal_nan=True), f

    # unchanged inputs: nothing rebuilt; the other source's datasets are never mixed in
    assert build_curated(storage, funds_source="yahoo").keys() == {"market_daily"}
    assert build_curated(storage, funds_source="massive")["bars_daily"] == 0      # this lake has no Massive files
    with pytest.raises(ValueError, match="unknown funds source"):
        build_curated(storage, funds_source="other")


def test_an_unchanged_build_with_empty_datasets_is_left_alone(research_instance, tmp_path):
    """A fund with no splits and no dividends builds those datasets empty; the next build with the
    same inputs must see them as current, for either source."""
    fake = FakeYahoo.from_massive(FakeMassive(), ["BBB"], date(2020, 1, 1), date(2021, 12, 31))
    storage = LocalStorage(tmp_path / "yahoo")
    ingest_yahoo_funds(client(fake), storage, Cache(research_instance), ["BBB"], date(2020, 1, 1),
                       date(2021, 12, 31), today=TODAY)
    first = build_curated(storage, funds_source="yahoo")
    assert first["splits"] == 0 and first["dividends"] == 0 and first["bars_daily"] > 0
    assert set(load_index(storage)["empty"]) == {"splits", "dividends"}
    assert build_curated(storage, funds_source="yahoo").keys() == {"market_daily"}
    massive = populate(research_instance, tmp_path / "massive", funds=["BBB"], market=None)
    assert build_curated(massive).keys() == {"market_daily"}
    # once a dataset has rows, its "empty" record goes
    fake.funds["BBB"]["dividends"] = [(date(2021, 3, 1), 0.1)]
    ingest_yahoo_funds(client(fake), storage, Cache(research_instance), ["BBB"], date(2020, 1, 1),
                       date(2021, 12, 31), refresh=True, today=date(2022, 3, 2))
    assert build_curated(storage, funds_source="yahoo")["dividends"] == 1
    assert set(load_index(storage)["empty"]) == {"splits"}


# ---------- the source setting ----------

def new_instance(tmp_path, **data) -> Instance:
    inst = Instance(init_instance(tmp_path / "inst", "research"))
    (inst.path / ".env").write_text("MASSIVE_API_KEY=" + "test-key-not-real\n")
    (inst.config_dir / "universe.yaml").write_text("tradeable: [AAA, BBB]\nnon_traded: [CCC]\n")
    f = inst.config_dir / "data.yaml"
    settings = yaml.safe_load(f.read_text())
    settings.update(data)
    f.write_text(yaml.safe_dump(settings))
    return inst


@pytest.fixture
def fakes(monkeypatch):
    massive = FakeMassive()
    yfake = FakeYahoo.from_massive(massive, ["AAA", "BBB", "CCC"], date(2020, 1, 1), date(2022, 2, 28))
    monkeypatch.setattr(cli, "make_client", lambda inst: MassiveClient("test-key-not-real", massive, sleep=lambda s: None))
    monkeypatch.setattr(cli, "make_yahoo_client", lambda inst: client(yfake))
    return massive, yfake


def test_the_source_setting_chooses_where_funds_come_from(tmp_path, fakes, capsys):
    massive, yfake = fakes
    inst = new_instance(tmp_path, funds_source="yahoo", history_start="2015-01-01")
    I = ["--instance", str(inst.path)]
    assert cli.main(["ingest", "funds", *I, "--to", "2021-12-31"]) == 0
    assert "from yahoo" in capsys.readouterr().out
    assert yfake.count("chart/") == 3 and massive.requests == []
    assert cli.main(["build-curated", *I]) == 0
    index = load_index(LocalStorage(inst.path / "lake"))
    assert {e["source"] for e in index["files"] if e["dataset"] == "bars_daily"} == {"yahoo"}

    inst2 = Instance(init_instance(tmp_path / "plain", "research"))
    assert cli.funds_source(inst2) == "massive"                         # existing behaviour by default
    (inst2.config_dir / "data.yaml").write_text(yaml.safe_dump({"history_start": "2020-01-01"}))
    assert cli.funds_source(inst2) == "massive"                         # and when the setting is absent

    inst3 = new_instance(tmp_path / "y", funds_source="bloomberg")
    assert cli.main(["ingest", "funds", "--instance", str(inst3.path)]) == 2
    assert "funds_source" in capsys.readouterr().err


def test_market_days_start_at_the_later_of_history_start_and_the_plan(tmp_path, fakes):
    massive, _ = fakes
    inst = new_instance(tmp_path, funds_source="yahoo", history_start="1993-01-01", market_days_start="2021-12-20")
    assert cli.main(["ingest", "market-days", "--instance", str(inst.path), "--to", "2021-12-22"]) == 0
    asked = sorted(u.rsplit("/", 1)[-1].split("?")[0] for u, _ in massive.requests)
    assert asked == ["2021-12-20", "2021-12-21", "2021-12-22"]


# ---------- the comparison of sources ----------

def frames_of(fund: dict, ticker: str):
    doc = FakeYahoo({ticker: fund}).chart(ticker, date(2021, 1, 1), date(2021, 6, 1))
    return chart_frames(doc, ticker)


def test_the_overlap_check_verdicts():
    fund = inverse_fund()
    span = (date(2021, 1, 1), date(2021, 6, 1))
    same = compare_fund("SQX", frames_of(fund, "SQX"), frames_of(fund, "SQX"), *span)
    assert same["ok"] and same["days_compared"] == 40 and same["return_diff_max"] < 1e-9
    assert same["splits"] == (3, 3) and same["dividends"] == (4, 4)

    def changed(**edit):
        f = json.loads(json.dumps(fund, default=str))
        f = {"bars": [(date.fromisoformat(b[0]), *b[1:]) for b in f["bars"]],
             "splits": [(date.fromisoformat(s[0]), *s[1:]) for s in f["splits"]],
             "dividends": [(date.fromisoformat(d[0]), d[1]) for d in f["dividends"]]}
        for k, v in edit.items():
            f[k] = v(f[k])
        return compare_fund("SQX", frames_of(fund, "SQX"), frames_of(f, "SQX"), *span)

    # a few days a little off: within tolerance; many days: not
    def nudge(n):
        return lambda bars: [(b[0], b[1], b[2], b[3], b[4] * (1.002 if i % 2 and i < 2 * n else 1), b[5])
                             for i, b in enumerate(bars)]
    assert changed(bars=nudge(2))["ok"]
    r = changed(bars=nudge(8))
    assert not r["ok"] and len(r["return_days"]) > 5 and any("daily returns" in x for x in r["reasons"])
    # closes as traded far apart on many days (a missed split, say), returns unaffected
    r = changed(bars=lambda bars: [(b[0], *[x * 1.5 for x in b[1:5]], b[5]) for b in bars],
                dividends=lambda d: [(x[0], x[1] * 1.5) for x in d])
    assert not r["ok"] and any("closes" in x for x in r["reasons"]) and not r["return_days"]
    assert len(r["dividend_mismatches"]) == 4
    r = changed(splits=lambda s: s[:2] + [(s[2][0] + timedelta(days=1), 1.0, 2.0)])
    assert not r["ok"] and len(r["split_mismatches"]) == 2
    r = changed(dividends=lambda d: d[:3] + [(d[3][0], 0.25)])
    assert not r["ok"] and r["dividend_mismatches"] == [(fund["dividends"][3][0], 0.2, 0.25)]
    assert changed(dividends=lambda d: d[:3] + [(d[3][0], 0.2004)])["ok"]          # within 0.0005
    r = changed(bars=lambda bars: bars[:3] + bars[7:])
    assert not r["ok"] and len(r["missing_in_yahoo"]) == 4
    assert changed(bars=lambda bars: bars[:3] + bars[5:])["ok"]                     # two days: tolerated


def steady_fund(start: date, years: float) -> dict:
    """A quiet fund with a small dividend each quarter (0.04 on a price near 100, so a missing one
    moves that day's return by less than the daily-return tolerance)."""
    ds = [d for d in weekdays(start, start + timedelta(days=int(years * 365.25)))]
    bars = [(d, 100.0, 100.5, 99.5, round(100.0 + (i % 7) * 0.1, 2), 1_000_000) for i, d in enumerate(ds)]
    dividends = [(d, 0.04) for i, d in enumerate(ds) if i % 63 == 30]
    return {"bars": bars, "splits": [], "dividends": dividends}


def frames_over(fund: dict, ticker: str, start: date, until: date):
    return chart_frames(FakeYahoo({ticker: fund}).chart(ticker, start, until), ticker)


def test_only_splits_inside_the_span_are_compared():
    fund = inverse_fund()
    ds = [b[0] for b in fund["bars"]]
    span = (ds[15], ds[34])
    massive = frames_over(fund, "SQX", date(2021, 1, 1), date(2022, 1, 1))     # every split of the fund's life
    yahoo_ = frames_over(fund, "SQX", ds[15], ds[39] + timedelta(days=1))      # only those from the span's start
    assert len(massive[1]) == 3 and len(yahoo_[1]) == 2
    massive[1]["split_from"] = massive[1]["split_from"].astype("int64")        # Massive's whole numbers
    massive[1]["split_to"] = massive[1]["split_to"].astype("int64")
    r = compare_fund("SQX", massive, yahoo_, *span)
    assert r["verdict"] == "ok" and r["splits"] == (2, 2) and not r["split_mismatches"]
    # a split inside the span that differs still fails, and both ratios are printed
    other = (yahoo_[0], yahoo_[1].assign(split_from=[5.0, 1.0], split_to=[2.0, 2.0]), yahoo_[2])
    r = compare_fund("SQX", massive, other, *span)
    assert r["verdict"] == "DIFFERS" and len(r["split_mismatches"]) == 1
    text = format_result(r)
    assert f"split {ds[20].isoformat()}: Massive 5:1, Yahoo 5:2" in text and "nan" not in text


def test_dividends_are_summed_per_day_before_they_are_compared():
    fund = steady_fund(date(2015, 1, 5), 2)
    one = frames_over(fund, "DIV", date(2015, 1, 1), date(2018, 1, 1))
    first = fund["dividends"][0][0]
    divs = one[2]
    parts = pd.concat([divs.iloc[:1].assign(cash_amount=0.01), divs.iloc[:1].assign(cash_amount=0.03),  # regular
                       divs.iloc[1:]], ignore_index=True)                                            # and special
    two = (one[0], one[1], parts)
    assert (two[2]["known_date"] == first).sum() == 2
    r = compare_fund("DIV", two, one, date(2015, 1, 1), date(2016, 12, 31))
    assert r["verdict"] == "ok" and not r["dividend_mismatches"]


def test_repeated_dates_are_combined_before_they_are_compared():
    fund = inverse_fund()
    ds = [b[0] for b in fund["bars"]]
    span = (ds[0], ds[39])
    base = frames_over(fund, "SQX", date(2021, 1, 1), date(2022, 1, 1))
    bars, splits, divs = base
    # two 1:2 rows on one day are one 1:4 split; the same 4:1 row listed twice is not one 4:1 split
    two_rows = splits.iloc[[0, 0]].assign(split_from=[2.0, 2.0], split_to=[1.0, 1.0])
    one_row = splits.iloc[[0]].assign(split_from=[4.0], split_to=[1.0])
    rest = splits.iloc[1:]
    r = compare_fund("SQX", (bars, pd.concat([two_rows, rest]), divs), (bars, pd.concat([one_row, rest]), divs), *span)
    assert not r["split_mismatches"]
    twice = pd.concat([splits.iloc[[0, 0]], rest])
    r = compare_fund("SQX", (bars, twice, divs), base, *span)
    assert r["verdict"] == "DIFFERS" and [d for d, *_ in r["split_mismatches"]] == [ds[10]]
    # two dividends on one day on one side, only the larger on the other: a mismatch, not hidden
    pair = pd.concat([divs.iloc[[0]].assign(cash_amount=0.02), divs.iloc[[0]].assign(cash_amount=0.3), divs.iloc[1:]])
    larger = pd.concat([divs.iloc[[0]].assign(cash_amount=0.3), divs.iloc[1:]])
    r = compare_fund("SQX", (bars, splits, pair), (bars, splits, larger), *span)
    assert len(r["dividend_mismatches"]) == 1
    d, m, y = r["dividend_mismatches"][0]
    assert d == ds[5] and m == pytest.approx(0.32) and y == pytest.approx(0.3)


def test_a_few_dividend_differences_are_warnings_scaled_with_the_span():
    fund = steady_fund(date(2010, 1, 4), 10.6)
    span = (date(2010, 1, 1), date(2020, 8, 1))
    full = frames_over(fund, "DIV", *span)

    def without(*k):
        divs = [d for i, d in enumerate(fund["dividends"]) if i not in k]
        return frames_over(dict(fund, dividends=divs), "DIV", *span)

    r = compare_fund("DIV", full, without(3, 20), *span)                     # one missing on each side would do too
    assert r["verdict"] == "ok with warnings" and r["ok"] and len(r["dividend_mismatches"]) == 2
    assert 2.0 <= r["dividend_allowance"] < 2.2 and not r["return_days"]
    assert "warning: 2 dividend(s)" in format_result(r)
    r = compare_fund("DIV", without(5), without(3, 20), *span)              # in both directions
    assert r["verdict"] == "DIFFERS" and len(r["dividend_mismatches"]) == 3
    assert any("dividend" in x for x in r["reasons"])
    # over about five years the allowance is about one
    half = (date(2010, 1, 1), date(2015, 3, 1))
    r = compare_fund("DIV", full, without(3), *half)
    assert r["verdict"] == "ok with warnings"
    assert compare_fund("DIV", full, without(3, 15), *half)["verdict"] == "DIFFERS"


def test_compare_sources_command(tmp_path, fakes, capsys, monkeypatch):
    massive, yfake = fakes
    inst = new_instance(tmp_path)
    I = ["--instance", str(inst.path), "--from", "2020-06-01", "--to", "2021-12-31"]
    assert cli.main(["compare-sources", *I]) == 0
    out = capsys.readouterr().out
    assert "AAA: ok" in out and "days compared" in out and "Tolerances:" in out
    assert "splits                Massive 1, Yahoo 1, mismatched 0" in out
    # Yahoo missing a dividend: the fund differs and the command fails
    d = yfake.funds["AAA"]["dividends"]
    yfake.funds["AAA"]["dividends"] = d[:2] + d[3:]
    assert cli.main(["compare-sources", *I, "--ticker", "AAA"]) == 1
    captured = capsys.readouterr()
    assert "AAA: DIFFERS" in captured.out and "dividend" in captured.out and "AAA" in captured.err
    # with a wider allowance the same difference is a warning, and the command succeeds
    monkeypatch.setattr(compare, "TOLERANCES", compare.Tolerances(dividends_per_10y=20))
    assert cli.main(["compare-sources", *I, "--ticker", "AAA"]) == 0
    out = capsys.readouterr().out
    assert "AAA: ok with warnings" in out and "Agree, with warnings listed above: AAA" in out
    assert all("test-key" not in u for u, _ in massive.requests)


# ---------- fund history older than the market-days calendar ----------

def test_bars_older_than_the_market_days_calendar_still_match_it():
    cal = days(date(2021, 1, 4), 30)
    bars = days(date(2020, 1, 6), 300)
    bars = [d for d in bars if d < cal[0]] + cal[:20]
    assert matches_calendar(cal, bars, cal[19])
    assert not matches_calendar(cal, bars[:-1], cal[19])                 # a day missing at the end
    assert not matches_calendar(cal[:5] + cal[6:], bars, cal[19])        # or a calendar day missing
    assert not matches_calendar(cal[25:], bars, cal[19])                 # a calendar that starts too late
    assert not matches_calendar([], bars, cal[19])


def test_a_real_store_with_history_older_than_the_calendar(tmp_path):
    """Finder runs that hold bars back and evaluations count trading days in the market-days
    calendar; fund history from Yahoo begins long before it."""
    from engine.evaluation import holdout_span
    from engine.runs import end_run, start_run
    from engine.storage import open_storage
    from tests.synth import bars_frame, dividends_frame, splits_frame, trading_days
    from tests.stores import write_store

    inst = Instance(init_instance(tmp_path / "inst", "research"))
    all_days = trading_days(400)
    rng = np.random.default_rng(5)
    closes = {s: 30.0 * np.cumprod(1 + rng.normal(0.0004, 0.01, 400)) for s in ("SPY", "BIL")}
    write_store(inst, "curated", bars_frame(closes, calendar=True), splits_frame(), dividends_frame(),
                cap=all_days[349], finder_unseen_bars=30)
    storage = open_storage(inst)
    calendar = all_days[250:]                                            # the download starts 250 days later
    storage.put("raw/manifests/market_days.json",
                pretty_json({"days": {d.isoformat(): {"status": "ok"} for d in calendar}}))
    record = start_run(inst, storage, "finder", "curated")
    assert record["cap"] == all_days[319].isoformat()
    end_run(inst, record["id"])

    class Dev:
        keys = np.array([(d - date(1970, 1, 1)).days for d in all_days[:350]], dtype=np.int64)

    assert holdout_span(inst, storage, "curated", all_days[349].isoformat(), all_days[399].isoformat(), Dev) == (
        all_days[399].isoformat(), 50)
