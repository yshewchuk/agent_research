import json
from datetime import date

import pandas as pd

from engine.curated import build_curated, load_index, read_dataset
from tests.helpers import populate


def snapshot(storage):
    return {k: storage.get(k) for k in storage.list("curated")}


def test_curated_tables_and_known_date(research_instance, tmp_path):
    s = populate(research_instance, tmp_path / "lake")
    idx = load_index(s)
    datasets = {e["dataset"] for e in idx["files"]}
    assert datasets == {"bars_daily", "splits", "dividends", "market_daily"}
    bars = read_dataset(s, "bars_daily")
    assert (bars["known_date"] == bars["date"]).all()
    assert set(bars["ticker"]) == {"AAA", "BBB", "CCC"}
    assert "adj_close" not in bars.columns and not any("adj" in c for c in bars.columns)
    # unadjusted: AAA's price halves on the split date
    aaa = bars[bars.ticker == "AAA"].set_index("date")["close"]
    assert aaa[date(2021, 6, 15)] < 0.6 * aaa[date(2021, 6, 14)]
    splits = read_dataset(s, "splits")
    assert list(splits["known_date"]) == [date(2021, 6, 15)]
    div = read_dataset(s, "dividends")
    assert len(div) == 5 and div["known_date"].min() == date(2020, 3, 1)
    mk = read_dataset(s, "market_daily")
    assert set(mk["ticker"]) >= {"MKT1", "MKT2"} and (mk["known_date"] == mk["date"]).all()
    assert date(2021, 12, 24) not in set(mk["date"])  # holiday


def test_partition_grain_and_index_fields(research_instance, tmp_path):
    s = populate(research_instance, tmp_path / "lake")
    idx = load_index(s)
    parts = {(e["dataset"], e["partition"]) for e in idx["files"]}
    assert ("bars_daily", "year=2020") in parts and ("bars_daily", "year=2021") in parts
    assert ("market_daily", "month=2021-12") in parts and ("market_daily", "month=2022-01") in parts
    assert ("dividends", "year=2020") in parts and ("splits", "year=2021") in parts
    for e in idx["files"]:
        assert {"dataset", "partition", "rows", "date_min", "date_max", "source", "sha256"} <= set(e)
        assert e["sha256"] and e["source"] == "massive"
        assert len(s.get(e["key"])) == e["bytes"]
    e = next(e for e in idx["files"] if e["partition"] == "year=2021" and e["dataset"] == "bars_daily")
    assert e["date_min"] == "2021-01-01" and e["date_max"] == "2021-12-31"


def test_build_is_deterministic(research_instance, tmp_path):
    s = populate(research_instance, tmp_path / "lake")
    first = snapshot(s)
    # full rebuild into the same lake
    build_curated(s, full=True)
    assert snapshot(s) == first
    # a second, independent lake built from the same raw files
    for k in list(first):
        s.delete(k)
    build_curated(s)
    second = snapshot(s)
    assert second.keys() == first.keys()
    for k in first:
        assert first[k] == second[k], k
    assert json.loads(first["curated/index.json"]) == json.loads(second["curated/index.json"])


def test_incremental_build_skips_unchanged_inputs(research_instance, tmp_path):
    s = populate(research_instance, tmp_path / "lake")
    before = snapshot(s)
    report = build_curated(s)
    assert report.get("market_daily") == 0 and "bars_daily" not in report
    assert snapshot(s) == before


def test_empty_lake_builds_empty_index(research_instance, tmp_path):
    from engine.storage import LocalStorage
    s = LocalStorage(tmp_path / "empty")
    build_curated(s)
    assert load_index(s)["files"] == []
    assert read_dataset(s, "bars_daily").empty


def test_build_version_change_forces_rebuild(research_instance, tmp_path):
    from engine.curated import save_index
    s = populate(research_instance, tmp_path / "lake")
    idx = load_index(s)
    idx["build_version"] = "0"
    save_index(s, idx)
    report = build_curated(s)
    assert "bars_daily" in report and report["market_daily"] > 0
    assert load_index(s)["build_version"] == "1"
