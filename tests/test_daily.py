"""The daily command with fake vendors, a local lake and real paper records on made-up funds."""
import gzip
import io
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta, timezone
from threading import Event
from types import SimpleNamespace

import pytest

from engine import cli, ledger_copies, paper, registered, series
from engine.cache import Cache
from engine.curated import load_index, read_dataset
from engine.daily import Daily
from engine.ingest import treasury, yahoo
from engine.ingest.massive import MassiveClient
from engine.instance import TEMPLATES
from engine.ledger import read_ledger
from engine.sessions import closes, next_session, sessions_between
from engine.storage import LocalStorage, open_storage
from engine.util import weekdays
from tests import test_more_series as more
from tests import test_paper_intraday as five_minutes
from tests.fakes import FakeMassive, FakeYahoo
from tests.paperkit import CASH, FUNDS, HOLD, HOLDOUT, SEEN, START, SWITCH, World
from tests.stores import set_config
from tests.test_eodhd_daily import Lake, Market
from tests.test_intraday import Aggregates, NY, session
from tests.test_paper_follow import follow, record
from tests.test_series_ingest import FakeSource, answer, cboe_client, orats_client, prices, summary
from tests.test_treasury import FakeTreasury, client as treasury_client, table


@pytest.fixture
def world(tmp_path, monkeypatch):
    # Only configuration and a private test ledger. No credentials or real transports.
    shutil.copytree(TEMPLATES / "config", tmp_path / "config")
    (tmp_path / "config" / "instance.yaml").write_text("kind: research\n")
    subprocess.run(["git", "init", "-q", str(tmp_path / "ledger")], check=True)
    w = World(tmp_path, monkeypatch)
    set_config(w.inst, "universe", tradeable=list(FUNDS[:3]), non_traded=["DDD"], benchmark_fund="CCC")
    set_config(w.inst, "costs", cash_rate_source=None)
    set_config(w.inst, "runner", runtime_dir="")
    set_config(w.inst, "data", history_start=str(SEEN), market_days_start=str(START), disk_free_warn_gb=0,
               intraday={"history_start": str(START)}, series={"events": True, "cboe": {"indices": ["VIX"]}})
    w.massive = FakeMassive(holidays=set(weekdays(SEEN, START)) - set(sessions_between(SEEN, START)))
    w.minutes = Aggregates()
    w.cboe = FakeSource({})
    w.orats = FakeSource({})
    w.treasury = FakeTreasury()
    w.yahoo = FakeYahoo.from_massive(w.massive, FUNDS, SEEN, START)
    w.at(START)
    w.minutes.rows = {t: {str(START): session(START)} for t in FUNDS}
    w.latest = w.inst.reports_dir / "daily" / "latest.md"

    def get(url, headers):
        source = w.minutes if "/5/minute/" in url else w.massive
        return source.get(url, headers)

    client = MassiveClient("test-key-not-real", max_attempts=1)
    monkeypatch.setattr(client.transport, "get", get)
    monkeypatch.setattr(cli, "make_client", lambda inst: client)
    monkeypatch.setattr(cli, "make_yahoo_client", lambda inst: w.yahoo)
    monkeypatch.setattr(cli, "make_cboe_client", lambda inst: cboe_client(w.cboe))
    monkeypatch.setattr(cli, "make_orats_client", lambda inst: orats_client(w.orats))
    monkeypatch.setattr(cli, "make_treasury_client", lambda inst: treasury_client(w.treasury))
    monkeypatch.setattr(paper, "runner_for", lambda inst: w.runner)
    monkeypatch.setattr(paper, "now", lambda: w.now)
    monkeypatch.setenv("RESEARCH_INSTANCE", str(w.inst.path))
    return w


def daily(*args):
    return cli.main(["daily", *args])


def data(storage):
    """The lake but for the copies of the ledger, of which every update adds one."""
    return {k: storage.get(k) for k in storage.list() if not k.startswith(f"{ledger_copies.FOLDER}/")}


def test_evening_then_before_open(world, capsys):
    sid = world.untested()
    follow(world, sid)
    world.at(START)
    set_config(world.inst, "universe", series=["VIX", "events"])
    world.cboe.answers["VIX"] = prices((START, 20))
    assert daily("--instance", str(world.inst.path)) == 0
    page = world.latest.read_text()
    assert capsys.readouterr().out == page
    assert "Current through" in page and str(START) in page and "ORATS" not in page
    assert "**Kept files**  0 MB of at most 4.0 GB" in page and "**Session reports**  0 MB; deleted 0 MB" in page and "**Downloaded**  0 MB in 24 hours" in page and "**Disk**  " in page
    assert "Forward tracking" in (world.inst.reports_dir / "paper/latest.md").read_text()
    assert (world.inst.reports_dir / "data_quality_curated.md").exists()
    assert record(world, sid).days[0]["in_time"]
    assert not world.ledger.holdout_releases() and len(world.ledger.evaluations()) == 1
    assert world.massive.count("reference/") and world.massive.count("/grouped/") == 1
    assert len(world.minutes.requests) == len(FUNDS) and not world.orats.urls
    store = open_storage(world.inst)
    assert {"VIX", "OPEX.TO"} <= load_index(store)["series"].keys()
    saved = data(store)
    files = world.files()
    world.massive.requests.clear()
    world.minutes.requests.clear()
    world.now = datetime(2026, 2, 3, 8, tzinfo=NY)
    assert daily() == 0 and "nothing to add" in world.latest.read_text()
    assert not world.massive.requests and not world.minutes.requests and len(world.cboe.urls) == 1
    assert world.files() == files and saved == data(store)


@pytest.mark.parametrize("hour", [10, 16, 19])
def test_too_early_changes_nothing(world, hour, capsys):
    world.now = datetime(2026, 2, 2, hour, 59, tzinfo=NY)
    assert daily() != 0 and "Too early" in capsys.readouterr().out
    assert not world.massive.requests and not world.minutes.requests
    assert not (world.inst.path / "lake").exists() and not world.inst.reports_dir.exists()


def test_dry_run_has_no_side_effects(world, capsys):
    set_config(world.inst, "universe", series=["cboe"])
    before = set(world.inst.path.rglob("*"))
    assert daily("--dry-run") != 0
    plan = capsys.readouterr().out
    assert "Dry run" in plan and str(START) in plan and "Cboe" in plan and "ORATS" not in plan
    assert before == set(world.inst.path.rglob("*"))
    assert not world.massive.requests and not world.minutes.requests and not world.cboe.urls


def test_summer_cutoff_and_optional_sources(world):
    day = date(2026, 7, 1)
    (world.inst.config_dir / "data.yaml").write_text(f'history_start: "{day}"\n')
    set_config(world.inst, "universe", series=["orats"])  # no permission to download
    world.now = datetime(2026, 7, 1, 23, 59, tzinfo=timezone.utc)
    assert daily() == 1 and not world.massive.requests
    world.now += timedelta(minutes=1)
    assert daily() == 0 and str(day) in world.latest.read_text()
    assert not world.minutes.requests and not world.cboe.urls and not world.orats.urls and not world.treasury.asked


def test_every_downloadable_series_source_has_a_daily_step(world):
    sources = series.series_settings(world.inst)
    sources["orats"]["download"] = sources["prices"]["download"] = True
    set_config(world.inst, "data", series=sources)
    set_config(world.inst, "universe", series=list(sources))
    steps = dict(Daily(world.inst, START, START).optional_sources())
    # Some are computed by the curated build. Every other source needs a download.
    assert {name.lower() for name in steps if name != "Five-minute bars"} == set(sources) - set(series.COMPUTED)
    assert all(callable(step) for step in steps.values())


def test_mixed_cboe_selection_checks_extra_indices_once(world):
    set_config(world.inst, "universe", series=["VVIX", "cboe", "VIX"])
    world.cboe.answers.update(VIX=prices((START, 20)), VVIX=prices((HOLDOUT, 90)))
    assert daily() == 1 and "Cboe behind" in world.latest.read_text()
    assert len(world.cboe.urls) == 2
    world.cboe.answers["VVIX"] = prices((START, 91))
    assert daily() == 0 and len(world.cboe.urls) == 3
    assert "VVIX" in world.cboe.urls[-1]


def test_treasury_retries_only_the_late_curve_on_the_same_utc_day(world, capsys):
    set_config(world.inst, "universe", series=["treasury", "UST.10Y"])
    assert daily("--dry-run") == 1 and "Treasury" in capsys.readouterr().out
    assert not world.treasury.asked
    world.treasury.answers["nominal", 2026] = table("Date,10 Yr", "02/02/2026,3")
    world.treasury.answers["real", 2026] = table("Date,5 YR", "01/30/2026,1")
    assert daily() == 1 and "Treasury behind" in world.latest.read_text()
    assert "through 2026-01-30" in world.latest.read_text()
    world.treasury.asked.clear()
    world.treasury.answers["real", 2026] = table("Date,5 YR", "02/02/2026,2", "01/30/2026,1")
    world.now = datetime(2026, 2, 3, 8, tzinfo=NY)
    assert daily() == 0 and world.treasury.asked == [("real", 2026)]
    assert daily() == 0 and world.treasury.asked == [("real", 2026)]
    assert {"UST.10Y", "TIPS.5Y"} <= load_index(open_storage(world.inst))["series"].keys()


def test_treasury_explicit_maturity_missing_from_a_current_curve(world):
    set_config(world.inst, "universe", series=["treasury", "UST.10Y"])
    world.treasury.answers["nominal", 2026] = table("Date,5 Yr,10 Yr", "02/02/2026,3,", "01/30/2026,2,4")
    world.treasury.answers["real", 2026] = table("Date,5 YR", "02/02/2026,1")
    assert daily() == 1 and "Treasury behind" in world.latest.read_text()
    assert "through 2026-01-30" in world.latest.read_text()


@pytest.mark.parametrize("day, due", [(date(2026, 10, 12), date(2026, 10, 9)),
                                     (date(2026, 11, 11), date(2026, 11, 10)),
                                     (date(2026, 12, 31), date(2026, 12, 31))])
def test_named_treasury_rate_on_bond_holidays_and_at_year_end(world, day, due):
    set_config(world.inst, "universe", series=["TIPS.5Y"])
    (world.inst.config_dir / "data.yaml").write_text(f'history_start: "{day}"\n')
    world.at(day)
    world.treasury.answers["real", day.year] = table("Date,5 YR", f"{due:%m/%d/%Y},1")
    assert daily() == 0
    assert "Treasury" in world.latest.read_text() and f"through {due}" in world.latest.read_text()
    assert set(world.treasury.asked) == {("real", y) for y in range(treasury.CURVES["real"]["first_year"], 2027)}


def test_pre_open_run_keeps_its_session_but_writes_the_actual_time(world, monkeypatch):
    world.strategy(HOLD)
    world.now = datetime(2026, 2, 3, 8, tzinfo=NY)
    build = cli.build_store

    def slow_build(*args):
        world.now = datetime(2026, 2, 3, 17, tzinfo=NY)
        return build(*args)

    monkeypatch.setattr(cli, "build_store", slow_build)
    assert daily() == 0 and "Current through**  2026-02-02" in world.latest.read_text()
    day, = world.record().days
    assert day["day"] == str(START) and day["written"] == "2026-02-03T22:00:00Z" and not day["in_time"]


def test_holiday_and_early_close(world, capsys):
    # Thanksgiving, then a 13:00 close. A closed exchange does not move the target forward.
    first, holiday, short = date(2025, 11, 25), date(2025, 11, 27), SEEN
    set_config(world.inst, "data", history_start=str(first), market_days_start=str(first),
               intraday={"history_start": str(first)})
    world.massive.holidays.add(holiday)
    world.minutes.rows = {t: {str(d): session(d, 42 if d == short else 78)
                              for d in sessions_between(first, short)} for t in FUNDS}
    world.now = datetime(2025, 11, 27, 21, tzinfo=NY)
    assert daily() == 0 and "2025-11-26" in world.latest.read_text()
    capsys.readouterr()
    world.now = closes(short) + timedelta(hours=1)
    assert daily() != 0 and "Too early" in capsys.readouterr().out
    world.now = datetime(2025, 11, 28, 20, 5, tzinfo=NY)
    assert daily() == 0 and str(short) in world.latest.read_text()
    assert world.massive.count("/grouped/") == 3 and not world.massive.count(f"/stocks/{holiday}")
    assert world.massive.count("/reference/splits") == 2 * len(FUNDS)
    assert all(last <= str(short) for _, _, last, _ in world.minutes.requests)
    report = json.loads((world.inst.reports_dir / "data_quality_curated.json").read_text())
    assert not report["findings"]["intraday_short_sessions"]
    world.massive.requests.clear()
    world.now = datetime(2025, 12, 1, 8, tzinfo=NY)
    assert daily() == 0 and not world.massive.requests  # Monday before the open


def test_missed_week(world):
    world.strategy(HOLD)
    last = date(2026, 2, 9)
    days = sessions_between(START, last)
    world.at(last)
    world.minutes.rows = {t: {str(d): session(d) for d in days} for t in FUNDS}
    assert daily() == 0
    assert [row["day"] for row in world.record().days] == list(map(str, days))
    assert [row["in_time"] for row in world.record().days] == [False] * 5 + [True]
    assert world.massive.count("/grouped/") == len(days)


def test_a_five_minute_account_goes_one_session_forward_with_the_day_s_bars(world):
    first, after = date(2025, 11, 24), next_session(START)
    rows = {t: {str(d): session(d) for d in sessions_between(first, after)} for t in FUNDS}
    set_config(world.inst, "data", intraday={"history_start": str(first), "discovery_start": str(first),
                                             "signal_test_start": "2025-11-26", "strategy_test_start": "2025-12-01"})
    sid = five_minutes.approve(world, five_minutes.DAILY.replace("FABLE-01", "AAA"), seen=SEEN, test_end=HOLDOUT, fund="AAA")
    follow(world, sid)
    world.at(START)
    # the evening: that day's five-minute bars are late, and the account says so
    world.minutes.rows = {t: {d: bars for d, bars in days.items() if d < str(START)} for t, days in rows.items()}
    assert daily() == 1 and "1 paper account incomplete" in world.latest.read_text()
    assert not record(world, sid).days and "waits for them" in (world.inst.reports_dir / "paper/latest.md").read_text()
    # before the next open they are there
    world.minutes.rows = rows
    world.now = datetime.combine(after, time(8), tzinfo=NY)
    assert daily() == 0
    (day,) = record(world, sid).days
    assert day["day"] == str(START) and day["in_time"] and len(day["fills"]) == 2
    world.at(after)
    assert daily() == 0 and [d["day"] for d in record(world, sid).days] == [str(START), str(after)]


def test_failure_is_local_and_private(world, capsys):
    world.strategy(HOLD)
    set_config(world.inst, "universe", series=["cboe", "orats"])
    set_config(world.inst, "data", series={"cboe": {"indices": ["VIX"]}, "orats": {"download": True}})
    world.cboe.answers["VIX"] = RuntimeError("https://fake.invalid?token=never-print-this")
    world.orats.answers = {t: answer(*(summary(d, t) for d in sessions_between(SEEN, START))) for t in FUNDS}
    assert daily() != 0
    out = capsys.readouterr()
    assert out.out == world.latest.read_text() and "Cboe failed" in out.out
    assert "never-print-this" not in out.out + out.err and str(world.inst.path) not in out.out
    assert len(world.orats.urls) == len(FUNDS) and "AAA.IV30" in load_index(open_storage(world.inst))["series"]
    assert world.record().days[0]["day"] == str(START)
    world.cboe.answers["VIX"] = prices((START, 20))
    assert daily() == 0 and len(world.orats.urls) == len(FUNDS)


def test_stock_prices_need_a_sample_and_a_key_and_fail_alone(world, monkeypatch, capsys):
    world.strategy(HOLD)
    monkeypatch.setenv("EODHD_API_KEY", "")
    market = Market()
    for s in market.stocks.values():
        s["last"] = date(2026, 12, 31)
    market.at(HOLDOUT)
    assert daily("--dry-run") and "Stocks" not in capsys.readouterr().out       # neither a sample nor a key
    lake = Lake(market, open_storage(world.inst).root, world.inst, year=2026)
    assert daily("--dry-run") and "Stocks" not in capsys.readouterr().out
    monkeypatch.setenv("EODHD_API_KEY", "never-print-this")
    monkeypatch.setattr(cli, "_eodhd", lambda inst: (lake.client(), {}))
    files = {k: lake.storage.get(k) for k in lake.storage.list()}
    assert daily("--dry-run") and "Stocks" in capsys.readouterr().out
    assert not market.requests and files == {k: lake.storage.get(k) for k in lake.storage.list()}

    market.at(START)
    market.fail["eod-bulk-last-day"] = [RuntimeError("https://fake.invalid?api_token=never-print-this")]
    assert daily() == 1
    out = capsys.readouterr()
    assert "Stocks failed" in out.out and "never-print-this" not in out.out + out.err
    assert world.record().days[0]["day"] == str(START)                          # the rest went on
    assert daily() == 0
    page = world.latest.read_text()
    assert f"through {START} for 20 of 20" in page and "Current through" in page
    assert str(read_dataset(lake.storage, "stocks_daily").date.max()) == str(START)
    assert (world.inst.reports_dir / "eodhd_daily.md").exists()


def test_failed_reference_download_keeps_other_sources_and_stops_recording(world):
    world.strategy(HOLD)
    world.massive.status_override["/reference/splits"] = 503
    assert daily() == 1 and not world.files()
    assert "Funds failed" in world.latest.read_text() and "paper update skipped" in world.latest.read_text()
    assert world.massive.count("/grouped/") and world.minutes.requests
    world.massive.status_override.clear()
    assert daily() == 0 and len(world.record().days) == 1


def test_late_series_only_holds_the_strategy_that_reads_it(world):
    world.signal('def signal(data):\n    return data.ref("VIX")\n')
    waits, ready = world.strategy(SWITCH), world.strategy(CASH)
    set_config(world.inst, "universe", series=["VIX"])
    rows = [(day, 20) for day in sessions_between(SEEN, HOLDOUT)]
    world.cboe.answers["VIX"] = prices(*rows)
    assert daily() != 0 and "1 paper account incomplete" in world.latest.read_text()
    assert not world.record(waits).days and len(world.record(ready).days) == 1
    world.now = datetime(2026, 2, 3, 8, tzinfo=NY)
    world.cboe.answers["VIX"] = prices(*rows, (START, 21))
    assert daily() == 0 and len(world.cboe.urls) == 2
    assert world.record(waits).days[0]["in_time"] and len(world.record(ready).days) == 1


def test_more_series_are_refreshed_fail_alone_and_reach_the_account_that_reads_them(world, monkeypatch, capsys):
    """Listed for a share of the sessions only (`more_series`), they are there for every registered signal all the same."""
    world.signal('def signal(data):\n    return data.ref("STRESS").ffill() + data.ref("GOLD").ffill()\n')
    reads, other = world.strategy(SWITCH), world.strategy(CASH)
    set_config(world.inst, "universe", series=[], more_series=["stress", "prices", "AUCTION.10Y.TO", "foreign_holidays"])
    set_config(world.inst, "data", series={"foreign_holidays": True, "prices": {"download": True, "codes": {"GOLD": "GLD.US"}}})
    days = sessions_between(SEEN, START)
    fake = more.Fake({"GLD.US": more.eod(*((d, 50.0) for d in days)), "fsi.csv": more.fsi(*((d, 1.0) for d in days)),
                      "auctions_query": more.history(more.past("2025-12-04", "2025-12-10")),
                      "Schedule": RuntimeError("https://fake.invalid?token=never-print-this")})
    monkeypatch.setattr(cli, "make_files_client", lambda inst: more.files_client(fake))
    monkeypatch.setattr(cli, "_eodhd", lambda inst: (more.eodhd_client(fake), {}))
    assert daily() != 0
    page = world.latest.read_text()
    assert "Auctions failed" in page and all(f"**{name}**  1 new file, through {START}" in page for name in ("Prices", "Stress"))
    assert "never-print-this" not in page + "".join(capsys.readouterr())
    held = load_index(open_storage(world.inst))["series"]
    assert {"GOLD", "STRESS.EM", "AUCTION.10Y.SINCE", "TOKYO_CLOSED.TO"} <= held.keys()
    assert [len(world.record(sid).days) for sid in (reads, other)] == [1, 1] and world.record(reads).days[0]["signals"]["sig-0001"] == 101
    # mended: only the one that failed is asked for again
    fake.answers["Schedule"], fake.asked = more.calendar("2025-11-05", "2026-06-30", more.planned("2026-01-29", "2026-02-04")), []
    assert daily() == 0 and [a["path"] for a in fake.asked] == ["Tentative-Auction-Schedule.xml"]
    assert "AUCTION.10Y.TO" in load_index(open_storage(world.inst))["series"]


def test_late_yahoo_bar_retried_the_same_utc_day(world):
    world.strategy(HOLD)
    set_config(world.inst, "data", funds_source="yahoo")
    bars = world.yahoo.funds["BBB"]["bars"]
    late = bars.pop()
    assert daily() != 0 and "Funds behind" in world.latest.read_text()
    assert not world.record().days and not world.massive.count("/1/day/")
    assert world.massive.count("/grouped/") and world.minutes.requests
    bars.append(late)
    world.now = datetime(2026, 2, 3, 8, tzinfo=NY)
    assert daily() == 0 and world.record().days[0]["in_time"]
    assert daily() == 0 and len(world.record().days) == 1


def test_unreadable_yahoo_chart_does_not_stop_later_funds(world):
    storage = open_storage(world.inst)
    args = world.yahoo, storage, Cache(world.inst)
    yahoo.ingest_yahoo_funds(*args, ["AAA", "BBB"], SEEN, START, today=START)
    key, = storage.list("raw/funds/yahoo/AAA/")
    storage.put(key, b"broken chart")
    with pytest.raises(gzip.BadGzipFile):
        yahoo.ingest_yahoo_funds(*args, list(FUNDS), SEEN, START, today=START, retry_short=True)
    slots = json.loads(storage.get(yahoo.MANIFEST_KEY))["funds"]
    assert set(slots) == set(FUNDS) and all(len(v["files"]) == 1 for v in slots.values())


def test_partial_market_and_five_minute_answers_are_retried(world, monkeypatch):
    world.strategy(HOLD)
    get = world.massive.get

    def pending(url, headers):
        if "/grouped/" in url:
            return FakeMassive(holidays={START}).get(url, headers)
        return get(url, headers)

    monkeypatch.setattr(world.massive, "get", pending)
    bars = world.minutes.rows["AAA"][str(START)]
    last = bars.pop()
    assert daily() == 1
    assert "Market days behind" in world.latest.read_text() and "five-minute gaps" in world.latest.read_text()
    assert len(world.record().days) == 1  # neither source is an input to this account
    monkeypatch.setattr(world.massive, "get", get)
    bars.append(last)
    world.minutes.requests.clear()
    assert daily() == 0
    assert world.minutes.requests == [("AAA", str(START), str(START), 0)]
    assert len(world.record().days) == 1


def test_hard_error_stops_paper(world, monkeypatch):
    world.strategy(HOLD)
    get = world.massive.get

    def bad_price(url, headers):
        reply = get(url, headers)
        if "/1/day/" in url:
            data = json.loads(reply.body)
            data["results"][-1]["c"] = -1
            reply.body = json.dumps(data).encode()
        return reply

    monkeypatch.setattr(world.massive, "get", bad_price)
    assert daily() == 1 and not world.files()
    assert "4 hard errors" in world.latest.read_text() and "paper update skipped" in world.latest.read_text()


def test_the_update_ends_with_a_copy_of_the_ledger(world, tmp_path_factory):
    world.strategy(HOLD)
    assert daily() == 0
    page, store = world.latest.read_text(), open_storage(world.inst)
    first, = ledger_copies.own_good(world.inst, store)
    assert f"Last good ledger copy**  {first.when}, 1 kept on this machine (local storage)" in page
    folder, _ = ledger_copies.unpack(world.inst, store, first.name, tmp_path_factory.mktemp("out"))
    with read_ledger(folder / "ledger") as ledger:
        assert (ledger.path / "paper").is_dir() and ledger.commit_messages() == world.ledger.commit_messages()
    assert daily() == 0 and len(ledger_copies.own_good(world.inst, store)) == 1      # the newest of the day
    assert ledger_copies.own_good(world.inst, store) != [first]


def test_a_failed_copy_does_not_stop_the_update(world, monkeypatch, capsys):
    world.strategy(HOLD)
    put = LocalStorage._put

    def full(self, key, *a):
        if key.startswith(ledger_copies.FOLDER):
            raise OSError("never-print-this")
        put(self, key, *a)

    monkeypatch.setattr(LocalStorage, "_put", full)
    assert daily() == 1 and len(world.record().days) == 1
    page = world.latest.read_text()
    assert "Needs attention**  Ledger copy failed" in page and "Last good ledger copy**  none" in page
    out = capsys.readouterr()
    assert "never-print-this" not in out.out + out.err + page
    monkeypatch.setattr(LocalStorage, "_put", put)
    assert daily() == 0
    good = ledger_copies.own_good(world.inst, open_storage(world.inst))
    world.now += timedelta(hours=1)
    monkeypatch.setattr(LocalStorage, "_open", lambda self, key: io.BytesIO(b"not what was written"))
    assert daily() == 1
    page = world.latest.read_text()
    assert "Ledger copy failed" in page and f"Last good ledger copy**  {good[-1].when}, 1 kept" in page


def test_the_copy_is_made_when_nothing_else_works(world, monkeypatch):
    monkeypatch.setattr(Daily, "run", lambda self, clock: 1 / 0)
    assert daily() == 1 and "Needs attention**  Daily update failed" in world.latest.read_text()
    assert len(ledger_copies.own_good(world.inst, open_storage(world.inst))) == 1


def test_what_sessions_registered_is_checked_last_and_blocks_no_other_update(world, monkeypatch, capsys):
    world.strategy(HOLD)
    assert daily() == 0 and "Strength at registration" not in world.latest.read_text()          # off without the line
    set_config(world.inst, "data", strength_at_registration={"since": str(SEEN)})

    order, copy_ledger = [], Daily.copy_ledger

    def copy(self, clock):
        copy_ledger(self, clock)
        order.append("copied")                                   # this update's own copy is done

    def step(inst):
        with inst.alone():                                       # raises where the update still held the lock
            order.append("checks started")
        return SimpleNamespace(wait=lambda: 0)

    monkeypatch.setattr(Daily, "copy_ledger", copy)
    monkeypatch.setattr(registered, "start", step)
    assert daily("--dry-run") == 1 and "then check the new strategies that wait" in capsys.readouterr().out
    assert not order and daily() == 0 and order == ["copied", "checks started"]
    assert "Strength at registration**  0 strategies checked and 0 signals scored in the last 24 hours, 1 and 0 waiting" in world.latest.read_text()
    monkeypatch.setattr(registered, "start", lambda inst: 1 / 0)
    assert daily() == 1 and "Needs attention**  Strength at registration failed" in world.latest.read_text()


def test_two_at_once(world, monkeypatch, capsys):
    started, resume = Event(), Event()
    original = world.massive.get

    def blocked(url, headers):
        if "/1/day/" in url:
            started.set()
            assert resume.wait(20)
        return original(url, headers)

    monkeypatch.setattr(world.massive, "get", blocked)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(daily)
        try:
            assert started.wait(20)
            assert daily() != 0 and "already running" in capsys.readouterr().out
            assert not world.latest.exists()
        finally:
            resume.set()
        assert first.result() == 0
    assert world.massive.count("/1/day/") == len(FUNDS)
