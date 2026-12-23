import json
from datetime import date

import pytest

from engine.cache import Cache, CacheLimitExceeded
from engine.curated import build_curated, read_dataset
from engine.ingest.funds import MANIFEST_KEY as FUNDS_MANIFEST, _bar_span, envelope, ingest_funds
from engine.ingest.market_days import ingest_market_days
from engine.ingest.massive import MassiveAuthError, MassiveClient, MassiveError
from engine.storage import LocalStorage
from engine.util import gzip_bytes, sha256_hex, weekdays
from tests.fakes import HOLIDAYS, FakeMassive, bar

TODAY = date(2022, 3, 1)


def make(research_instance, fake, tmp_path):
    storage = LocalStorage(tmp_path / "lake")
    cache = Cache(research_instance)
    sleeps = []
    client = MassiveClient("test-key-not-real", fake, sleep=sleeps.append)
    return client, storage, cache, sleeps


def staged_files(inst):
    return [p for p in inst.cache_dir.rglob("*") if p.is_file()]


def test_funds_ingest_pagination_and_manifest(research_instance, tmp_path):
    fake = FakeMassive()
    client, storage, cache, _ = make(research_instance, fake, tmp_path)
    ingest_funds(client, storage, cache, ["AAA", "BBB"], date(2020, 1, 1), date(2021, 12, 31), today=TODAY)
    keys = storage.list("raw/funds")
    assert "raw/funds/bars/AAA/2020-01-01_2021-12-31.json.gz" in keys
    assert "raw/funds/splits/BBB/2022-03-01.json.gz" in keys  # empty split list still recorded
    assert "raw/manifests/funds.json" in storage.list("raw")
    # AAA has 5 dividends at page size 2: three requests
    assert sum(1 for u, _ in fake.requests if "dividends" in u and "AAA" in u) == 3
    assert staged_files(research_instance) == []
    # the key travels only in the header
    assert all("test-key" not in u for u, _ in fake.requests)
    assert all(h["Authorization"] == "Bearer test-key-not-real" for _, h in fake.requests)


def test_funds_ingest_idempotent_and_resumable(research_instance, tmp_path):
    fake = FakeMassive()
    client, storage, cache, _ = make(research_instance, fake, tmp_path)
    args = (client, storage, cache, ["AAA", "BBB"], date(2020, 1, 1))
    ingest_funds(*args, date(2021, 12, 31), today=TODAY)
    before = {k: storage.get(k) for k in storage.list()}
    n = len(fake.requests)
    ingest_funds(*args, date(2021, 12, 31), today=TODAY)
    assert len(fake.requests) == n  # nothing re-downloaded
    # extend the range: only the new window is fetched, old raw files untouched
    ingest_funds(*args, date(2022, 2, 28), today=TODAY)
    after = {k: storage.get(k) for k in storage.list()}
    assert "raw/funds/bars/AAA/2022-01-01_2022-02-28.json.gz" in after
    for k, v in before.items():
        if k != "raw/manifests/funds.json":
            assert after[k] == v
    assert staged_files(research_instance) == []


def test_funds_ingest_resumes_after_failure(research_instance, tmp_path):
    fake = FakeMassive()
    fake.status_override["BBB/range"] = 403
    client, storage, cache, _ = make(research_instance, fake, tmp_path)
    with pytest.raises(MassiveAuthError):
        ingest_funds(client, storage, cache, ["AAA", "BBB"], date(2020, 1, 1), date(2021, 12, 31), today=TODAY)
    assert any("AAA/2020-01-01" in k for k in storage.list("raw/funds/bars"))
    fake.status_override.clear()
    before = fake.count("AAA/range")
    ingest_funds(client, storage, cache, ["AAA", "BBB"], date(2020, 1, 1), date(2021, 12, 31), today=TODAY)
    assert fake.count("AAA/range") == before  # AAA was not fetched again
    assert any("BBB/2020-01-01" in k for k in storage.list("raw/funds/bars"))
    assert staged_files(research_instance) == []


def test_daily_coverage_uses_the_first_and_last_bars_across_all_pages():
    assert _bar_span([{"results": [bar("AAA", date(2022, 2, 2))]},
                      {"results": [bar("AAA", date(2022, 2, 1))]}, {}]) == ("2022-02-01", "2022-02-02")
    assert _bar_span([{}]) == (None, None)
    with pytest.raises(MassiveError, match="timestamp"):
        _bar_span([{"results": [{}]}])


def test_funds_retry_the_missing_tail_and_recover_an_interrupted_retry(research_instance, tmp_path):
    first, late, last = (date(2022, 2, day) for day in (1, 2, 3))
    fake = FakeMassive(holidays={late, last})
    client, storage, cache, _ = make(research_instance, fake, tmp_path)
    args = (client, storage, cache, ["AAA"], first, last)

    def slot():
        return json.loads(storage.get(FUNDS_MANIFEST))["bars"]["AAA"]

    ingest_funds(*args)
    assert slot()["covered_to"] == str(first)
    ingest_funds(*args)
    assert fake.count(f"day/{late}/{last}") == 1
    assert slot()["covered_to"] == str(first)
    before = {key: storage.get(key) for key in storage.list("raw/funds/bars")}
    saved = storage.get(FUNDS_MANIFEST)
    fake.holidays.clear()
    ingest_funds(*args)
    assert fake.count(f"day/{late}/{last}") == 2
    assert slot()["covered_to"] == str(last)
    assert all(storage.get(key) == content for key, content in before.items())
    assert sum(f["rows"] for f in slot()["files"]) == 3

    # The upload survived, but its manifest write did not. Resume with a later end.
    storage.put(FUNDS_MANIFEST, saved)
    ingest_funds(*args[:-1], date(2022, 2, 4))
    assert fake.count("day/2022-02-04/2022-02-04") == 1
    assert sum(f["rows"] for f in slot()["files"]) == 4
    assert slot()["covered_to"] == "2022-02-04"


@pytest.mark.parametrize("listed_end, orphans, expected_end, adopted", [
    (4, [(1, 8)], 4, []),              # overlap extending past the listed file
    (10, [(1, 4)], 10, []),            # overlap contained in the listed file
    (4, [(5, 10)], 10, [(5, 10)]),     # a clean extension
    (None, [(1, 4), (1, 10)], 4, [(1, 4)]),  # two interrupted uploads overlap
])
def test_recovery_keeps_daily_bars_unique(research_instance, tmp_path, listed_end, orphans, expected_end, adopted):
    def day(n):
        return date(2022, 2, n)

    fake = FakeMassive()
    client, storage, cache, _ = make(research_instance, fake, tmp_path)
    args = (client, storage, cache, ["AAA"], day(1))
    if listed_end:
        ingest_funds(*args, day(listed_end))
    for start, end in orphans:
        key = f"raw/funds/bars/AAA/{day(start)}_{day(end)}.json.gz"
        pages = [{"results": [bar("AAA", d) for d in weekdays(day(start), day(end))]}]
        storage.put(key, gzip_bytes(envelope("AAA", "bars", key, pages)))
    fake.requests.clear()
    ingest_funds(*args, day(expected_end))
    assert fake.count("AAA/range") == 0
    slot = json.loads(storage.get(FUNDS_MANIFEST))["bars"]["AAA"]
    assert slot["covered_to"] == str(day(expected_end))
    ranges = ([(1, listed_end)] if listed_end else []) + adopted
    assert [(f["from"], f["to"]) for f in slot["files"]] == [(str(day(a)), str(day(b))) for a, b in ranges]

    # Retry the uncovered tail. A skipped upload must still be skipped on the next run.
    ingest_funds(*args, day(11))
    assert fake.count(f"day/{day(expected_end + 1)}/{day(11)}") == 1
    build_curated(storage)
    bars = read_dataset(storage, "bars_daily")
    assert not bars.duplicated(["ticker", "date"]).any()
    assert list(bars.date) == list(weekdays(day(1), day(11)))


@pytest.mark.parametrize("listed", [True, False])
def test_recovery_cannot_jump_over_an_unreadable_download(research_instance, tmp_path, listed):
    fake = FakeMassive()
    client, storage, cache, _ = make(research_instance, fake, tmp_path)
    first = date(2022, 2, 1)
    args = (client, storage, cache, ["AAA"], first)
    if listed:
        ingest_funds(*args, date(2022, 2, 4))
    start = date(2022, 2, 5) if listed else first
    broken = f"raw/funds/bars/AAA/{start}_2022-02-08.json.gz"
    storage.put(broken, b"unreadable")
    later = "raw/funds/bars/AAA/2022-02-09_2022-02-10.json.gz"
    pages = [{"results": [bar("AAA", date(2022, 2, n)) for n in (9, 10)]}]
    storage.put(later, gzip_bytes(envelope("AAA", "bars", later, pages)))
    end = date(2022, 2, 10)
    ingest_funds(*args, end)
    assert fake.count(f"day/{start}/{end}") == 1
    slot = json.loads(storage.get(FUNDS_MANIFEST))["bars"]["AAA"]
    assert slot["covered_to"] == str(end)
    assert not {broken, later}.intersection(f["key"] for f in slot["files"])
    assert storage.get(broken) == b"unreadable"
    build_curated(storage)
    assert list(read_dataset(storage, "bars_daily").date) == list(weekdays(first, end))


@pytest.mark.parametrize("rows", [[{"t": "bad"}], [{"t": 10**30}], [None], 1])
def test_malformed_unlisted_daily_bars_get_a_fresh_retry_key(research_instance, tmp_path, rows):
    fake = FakeMassive()
    client, storage, cache, _ = make(research_instance, fake, tmp_path)
    day = date(2022, 2, 1)
    args = (client, storage, cache, ["AAA"], day, day)
    key = f"raw/funds/bars/AAA/{day}_{day}.json.gz"
    invalid = gzip_bytes(envelope("AAA", "bars", key, [{"results": rows}]))
    storage.put(key, invalid)
    ingest_funds(*args)
    assert storage.get(key) == invalid
    slot = json.loads(storage.get(FUNDS_MANIFEST))["bars"]["AAA"]
    entry, = slot["files"]
    assert entry["key"].endswith("_retry1.json.gz") and slot["covered_to"] == str(day)
    storage.delete(FUNDS_MANIFEST)
    ingest_funds(*args)
    assert fake.count("AAA/range") == 1
    assert json.loads(storage.get(FUNDS_MANIFEST))["bars"]["AAA"] == slot


def test_malformed_listed_daily_bars_stop_legacy_migration(research_instance, tmp_path):
    fake = FakeMassive()
    client, storage, cache, _ = make(research_instance, fake, tmp_path)
    day = date(2022, 2, 1)
    key = f"raw/funds/bars/AAA/{day}_{day}.json.gz"
    invalid = gzip_bytes(envelope("AAA", "bars", key, [{"results": [{"t": "bad"}]}]))
    storage.put(key, invalid)
    entry = {"key": key, "sha256": sha256_hex(invalid), "from": str(day), "to": str(day), "rows": 1}
    slot = {"covered_to": str(day), "files": [entry]}
    storage.put(FUNDS_MANIFEST, json.dumps({"bars": {"AAA": slot}, "splits": {}, "dividends": {}}).encode())
    with pytest.raises(MassiveError, match="timestamp"):
        ingest_funds(client, storage, cache, ["AAA"], day, day)
    assert not fake.requests and storage.get(key) == invalid
    assert json.loads(storage.get(FUNDS_MANIFEST))["bars"]["AAA"] == slot


def test_an_empty_fund_retries_without_accumulating_files(research_instance, tmp_path):
    first = date(2022, 2, 1)
    fake = FakeMassive(holidays={date(2022, 2, day) for day in range(1, 6)})
    client, storage, cache, _ = make(research_instance, fake, tmp_path)
    args = (client, storage, cache, ["AAA"], first)
    ingest_funds(*args, first)
    keys = storage.list("raw/funds/bars")
    for end in (first, date(2022, 2, 3), date(2022, 2, 4)):
        ingest_funds(*args, end)
        assert storage.list("raw/funds/bars") == keys
    assert fake.count("day/2022-02-01/") == 4
    fake.holidays.clear()
    ingest_funds(*args, first)
    assert json.loads(storage.get(FUNDS_MANIFEST))["bars"]["AAA"]["covered_to"] == str(first)


def test_an_old_manifest_does_not_hide_a_late_bar(research_instance, tmp_path):
    first, last = date(2022, 2, 1), date(2022, 2, 2)
    fake = FakeMassive(holidays={last})
    client, storage, cache, _ = make(research_instance, fake, tmp_path)
    args = (client, storage, cache, ["AAA"], first, last)
    ingest_funds(*args)
    old = json.loads(storage.get(FUNDS_MANIFEST))
    entry, = old["bars"]["AAA"]["files"]
    old["bars"]["AAA"] = {"covered_to": str(last), "files": [
        {k: entry[k] for k in ("key", "rows", "sha256", "from", "to")}]}
    storage.put(FUNDS_MANIFEST, json.dumps(old).encode())
    fake.holidays.clear()
    ingest_funds(*args)
    assert fake.count(f"day/{last}/{last}") == 1


def test_retry_on_429_and_5xx_with_backoff(research_instance, tmp_path):
    fake = FakeMassive()
    fake.failures = [("AAA/range", 429), ("AAA/range", 503)]
    client, storage, cache, sleeps = make(research_instance, fake, tmp_path)
    ingest_funds(client, storage, cache, ["AAA"], date(2020, 1, 1), date(2020, 3, 31), today=TODAY)
    assert fake.count("AAA/range") == 3
    assert sleeps == [1.0, 2.0]


def test_retry_gives_up_and_auth_errors_are_clear(research_instance, tmp_path):
    fake = FakeMassive()
    client, *_ = make(research_instance, fake, tmp_path)
    fake.status_override["AAA"] = 500
    with pytest.raises(MassiveError, match="giving up"):
        client.get(client.url("/v2/aggs/ticker/AAA/range/1/day/2020-01-01/2020-01-31", adjusted="false"))
    fake.status_override["AAA"] = 401
    with pytest.raises(MassiveAuthError, match="MASSIVE_API_KEY"):
        client.get(client.url("/v2/aggs/ticker/AAA/range/1/day/2020-01-01/2020-01-31", adjusted="false"))


def test_network_error_is_retried(research_instance, tmp_path):
    fake = FakeMassive()
    fake.network_failures = ["AAA"]
    client, *_ = make(research_instance, fake, tmp_path)
    assert client.get(client.url("/v2/aggs/ticker/AAA/range/1/day/2020-01-01/2020-01-31", adjusted="false"))


def test_client_will_not_send_key_to_other_host(research_instance, tmp_path):
    client, *_ = make(research_instance, FakeMassive(), tmp_path)
    fake = client.transport
    for bad in ("https://evil.example/v3/reference/splits?ticker=AAA",
                "http://api.massive.com/v3/reference/splits?ticker=AAA"):
        with pytest.raises(MassiveError):
            client.get(bad)
    assert fake.requests == []  # nothing was sent, so the key never left


def test_market_days_holidays_recorded_and_resumable(research_instance, tmp_path):
    fake = FakeMassive()
    client, storage, cache, _ = make(research_instance, fake, tmp_path)
    s = ingest_market_days(client, storage, cache, date(2021, 12, 20), date(2022, 1, 21), today=TODAY)
    assert s["holidays"] == 2 and s["downloaded"] == 23
    manifest = json.loads(storage.get("raw/manifests/market_days.json"))["days"]
    for h in HOLIDAYS:
        assert manifest[h.isoformat()]["status"] == "empty"
        assert not storage.exists(f"raw/market_days/{h.year}/{h.isoformat()}.json.gz")
    assert storage.exists("raw/market_days/2021/2021-12-20.json.gz")
    n = len(fake.requests)
    ingest_market_days(client, storage, cache, date(2021, 12, 20), date(2022, 1, 21), today=TODAY)
    assert len(fake.requests) == n  # holidays are not retried
    ingest_market_days(client, storage, cache, date(2021, 12, 20), date(2022, 1, 21), retry_empty=True, today=TODAY)
    assert len(fake.requests) == n + 2
    assert staged_files(research_instance) == []


def test_market_days_recent_empty_not_recorded_as_holiday(research_instance, tmp_path):
    fake = FakeMassive(holidays={date(2022, 2, 28)})
    client, storage, cache, _ = make(research_instance, fake, tmp_path)
    ingest_market_days(client, storage, cache, date(2022, 2, 28), date(2022, 2, 28), today=date(2022, 3, 1))
    assert json.loads(storage.get("raw/manifests/market_days.json"))["days"] == {}


def test_market_days_recovers_file_missing_from_manifest(research_instance, tmp_path):
    fake = FakeMassive()
    client, storage, cache, _ = make(research_instance, fake, tmp_path)
    ingest_market_days(client, storage, cache, date(2022, 1, 3), date(2022, 1, 7), today=TODAY)
    storage.delete("raw/manifests/market_days.json")
    n = len(fake.requests)
    ingest_market_days(client, storage, cache, date(2022, 1, 3), date(2022, 1, 7), today=TODAY)
    assert len(fake.requests) == n


def test_cache_limit_blocks_staging(research_instance, tmp_path):
    (research_instance.config_dir / "data.yaml").write_text(
        (research_instance.config_dir / "data.yaml").read_text().replace("cache_limit_mb: 2048", "cache_limit_mb: 0.0001")
    )
    from engine.config import Instance
    inst = Instance(research_instance.path)
    client, storage, _, _ = make(inst, FakeMassive(), tmp_path)
    with pytest.raises(CacheLimitExceeded):
        ingest_funds(client, storage, Cache(inst), ["AAA"], date(2020, 1, 1), date(2021, 12, 31), today=TODAY)
    assert staged_files(inst) == []


def test_funds_recover_uploaded_files_when_manifest_was_lost(research_instance, tmp_path):
    fake = FakeMassive()
    client, storage, cache, _ = make(research_instance, fake, tmp_path)
    args = (client, storage, cache, ["AAA"], date(2020, 1, 1), date(2021, 12, 31))
    ingest_funds(*args, today=TODAY)
    before = {k: storage.get(k) for k in storage.list("raw/funds")}
    storage.delete("raw/manifests/funds.json")
    n = len(fake.requests)
    ingest_funds(*args, today=TODAY)
    assert len(fake.requests) == n  # nothing downloaded or rewritten
    assert {k: storage.get(k) for k in storage.list("raw/funds")} == before
    assert json.loads(storage.get("raw/manifests/funds.json"))["bars"]["AAA"]["covered_to"] == "2021-12-31"


def test_market_days_invalid_orphan_does_not_block(research_instance, tmp_path):
    fake = FakeMassive()
    client, storage, cache, _ = make(research_instance, fake, tmp_path)
    storage.put("raw/market_days/2022/2022-01-03.json.gz", b"not gzip")
    s = ingest_market_days(client, storage, cache, date(2022, 1, 3), date(2022, 1, 4), today=TODAY)
    assert s["downloaded"] == 2
    assert storage.get("raw/market_days/2022/2022-01-03.json.gz") != b"not gzip"


def test_zero_concurrency_rejected(research_instance, tmp_path):
    with pytest.raises(MassiveError):
        MassiveClient("k", FakeMassive(), max_concurrent=0)
    from engine import cli
    cfg = research_instance.config_dir / "data.yaml"
    cfg.write_text(cfg.read_text().replace("max_concurrent_requests: 5", "max_concurrent_requests: 0"))
    from engine.config import ConfigError, Instance
    with pytest.raises(ConfigError):
        cli.make_client(Instance(research_instance.path))


def test_cache_capacity_check_and_write_are_one_step(research_instance, tmp_path, monkeypatch):
    import threading
    import time
    cfg = research_instance.config_dir / "data.yaml"
    cfg.write_text(cfg.read_text().replace("cache_limit_mb: 2048", "cache_limit_mb: 0.001"))  # ~1 KiB
    from engine.config import Instance
    cache = Cache(Instance(research_instance.path))
    storage = LocalStorage(tmp_path / "lake")
    release = threading.Event()
    real_put, real_check = storage.put_file, cache.check

    def slow_put(key, path):
        release.wait(5)  # the staged file stays on disk until released
        return real_put(key, path)

    def slow_check(extra=0):
        real_check(extra)
        time.sleep(0.3)  # widen the window between the check and the write

    storage.put_file = slow_put
    monkeypatch.setattr(cache, "check", slow_check)
    results = []

    def go(name):
        try:
            cache.stage_and_upload(storage, name, b"x" * 700)
            results.append("ok")
        except CacheLimitExceeded:
            results.append("refused")

    threads = [threading.Thread(target=go, args=(n,)) for n in ("a", "b")]
    for t in threads:
        t.start()
    time.sleep(1.0)
    release.set()
    for t in threads:
        t.join(5)
    assert sorted(results) == ["ok", "refused"]  # without the lock both pass the check
    assert staged_files(research_instance) == []


def test_corrupt_gzip_orphans_do_not_block(research_instance, tmp_path):
    import gzip
    corrupt = gzip.compress(b"x" * 5000)[:-30] + b"\x00" * 30  # valid header, damaged body
    fake = FakeMassive()
    client, storage, cache, _ = make(research_instance, fake, tmp_path)
    storage.put("raw/market_days/2022/2022-01-03.json.gz", corrupt)
    storage.put("raw/funds/bars/AAA/2020-01-01_2020-03-31.json.gz", corrupt)
    ingest_market_days(client, storage, cache, date(2022, 1, 3), date(2022, 1, 3), today=TODAY)
    ingest_funds(client, storage, cache, ["AAA"], date(2020, 1, 1), date(2020, 3, 31), today=TODAY)
    assert storage.get("raw/funds/bars/AAA/2020-01-01_2020-03-31.json.gz") == corrupt
    entry, = json.loads(storage.get(FUNDS_MANIFEST))["bars"]["AAA"]["files"]
    assert gzip.decompress(storage.get(entry["key"]))


def test_transport_does_not_follow_redirects():
    import http.server
    import threading
    from engine.ingest.massive import UrllibTransport

    seen = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.path, self.headers.get("Authorization")))
            if self.path == "/start":
                self.send_response(302)
                self.send_header("Location", "/elsewhere")
                self.end_headers()
            else:
                self.send_response(200)
                self.end_headers()

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        r = UrllibTransport().get(f"http://127.0.0.1:{srv.server_port}/start", {"Authorization": "Bearer x"})
    finally:
        srv.shutdown()
    assert r.status == 302
    assert [p for p, _ in seen] == ["/start"]
