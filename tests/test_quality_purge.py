from datetime import date, timedelta

import pandas as pd
import pytest

from engine.curated import SORT_KEYS, schema_for
from engine.purge import purge_data
from engine.quality import run_checks, write_report
from engine.storage import LocalStorage
from tests.helpers import populate


def bars(ticker, n=30, start=date(2021, 3, 1), price=100.0):
    days = [d for d in (start + timedelta(days=i) for i in range(n * 2)) if d.weekday() < 5][:n]
    return pd.DataFrame({"ticker": ticker, "date": days, "known_date": days, "open": price, "high": price + 1,
                         "low": price - 1, "close": [price + 0.1 * i for i in range(n)], "volume": 1000.0,
                         "vwap": price, "trades": 10})


def empty(ds):
    return schema_for(ds).empty_table().to_pandas()


def splits_df(*rows):
    return pd.DataFrame(rows, columns=["ticker", "known_date", "split_from", "split_to"]) if rows else empty("splits")


def test_clean_data_has_no_findings():
    r = run_checks(pd.concat([bars("AAA"), bars("BBB")]), empty("splits"), empty("dividends"), 0.25)
    assert r.hard_errors == 0 and all(not v for v in r.findings.values())


def test_planted_missing_day_flagged():
    a, b = bars("AAA"), bars("BBB")
    gone = a["date"].iloc[10]
    a = a[a["date"] != gone]
    r = run_checks(pd.concat([a, b]), empty("splits"), empty("dividends"), 0.25)
    assert any("AAA" in x and gone.isoformat() in x for x in r.findings["missing_trading_days"])
    assert not any("BBB" in x for x in r.findings["missing_trading_days"])
    assert r.hard_errors == 0


def test_late_listing_is_not_a_missing_day():
    r = run_checks(pd.concat([bars("AAA", 30), bars("BBB", 10, start=date(2021, 3, 15))]),
                   empty("splits"), empty("dividends"), 0.25)
    assert r.findings["missing_trading_days"] == []


def test_planted_duplicate_is_hard_error():
    a = bars("AAA")
    r = run_checks(pd.concat([a, a.iloc[[5]]]), empty("splits"), empty("dividends"), 0.25)
    assert r.hard_errors >= 1 and r.findings["duplicate_rows"]


def test_non_positive_price_is_hard_error():
    a = bars("AAA")
    a.loc[3, "close"] = 0.0
    r = run_checks(a, empty("splits"), empty("dividends"), 0.25)
    assert r.hard_errors == 1


def test_jump_flagged_unless_split_on_that_date():
    a = bars("AAA")
    jump_day = a["date"].iloc[12]
    a.loc[12:, "close"] = a.loc[12:, "close"] / 2
    r = run_checks(a, empty("splits"), empty("dividends"), 0.25)
    assert len(r.findings["price_jumps_without_split"]) == 1
    assert jump_day.isoformat() in r.findings["price_jumps_without_split"][0]
    assert r.hard_errors == 0
    r2 = run_checks(a, splits_df(("AAA", jump_day, 1.0, 2.0)), empty("dividends"), 0.25)
    assert r2.findings["price_jumps_without_split"] == []
    r3 = run_checks(a, splits_df(("AAA", jump_day + timedelta(days=1), 1.0, 2.0)), empty("dividends"), 0.25)
    assert len(r3.findings["price_jumps_without_split"]) == 1


def test_zero_volume_and_bad_dividends_listed_not_hard():
    a = bars("AAA")
    a.loc[2, "volume"] = 0.0
    div = pd.DataFrame([("AAA", a["date"].iloc[4], -0.5, "USD", "CD", 4)], columns=list(empty("dividends").columns))
    r = run_checks(a, empty("splits"), div, 0.25)
    assert r.findings["zero_volume"] and r.findings["non_positive_dividends"]
    assert r.hard_errors == 0


def test_report_written(tmp_path):
    r = run_checks(bars("AAA"), empty("splits"), empty("dividends"), 0.25)
    p = write_report(r, tmp_path / "reports", "curated")
    assert p.is_file() and "Hard errors: 0" in p.read_text()


def test_purge_empties_lake_and_cache_only(research_instance, tmp_path):
    inst = research_instance
    storage = populate(inst, tmp_path / "lake")
    (inst.cache_dir / "workingcopy-x").mkdir()
    (inst.cache_dir / "workingcopy-x" / "f").write_text("1")
    (inst.cache_dir / "loose").write_text("1")
    (inst.ledger_dir / "entry.json").write_text("{}")
    (inst.reports_dir / "r.md").write_text("report")
    outside = tmp_path / "neighbour.txt"
    outside.write_text("keep")
    sibling = tmp_path / "lake2"
    sibling.mkdir()
    (sibling / "x").write_text("keep")
    config_before = {p.name: p.read_text() for p in inst.config_dir.iterdir()}
    n = purge_data(inst, storage)
    assert n["lake_objects"] > 0 and storage.list() == []
    assert list(inst.cache_dir.iterdir()) == []
    assert inst.cache_dir.is_dir() and (tmp_path / "lake").is_dir()
    assert (inst.ledger_dir / "entry.json").exists() and (inst.ledger_dir / ".git").is_dir()
    assert (inst.reports_dir / "r.md").read_text() == "report"
    assert {p.name: p.read_text() for p in inst.config_dir.iterdir()} == config_before
    assert (inst.path / ".env").exists()
    assert outside.read_text() == "keep" and (sibling / "x").read_text() == "keep"


def test_purge_does_not_follow_symlink_in_cache(research_instance, tmp_path):
    target = tmp_path / "precious"
    target.mkdir()
    (target / "f").write_text("keep")
    (research_instance.cache_dir / "link").symlink_to(target)
    purge_data(research_instance, LocalStorage(tmp_path / "lake"))
    assert (target / "f").read_text() == "keep"
    assert not (research_instance.cache_dir / "link").exists()


def test_purge_checks_cache_path_before_deleting_lake(research_instance, tmp_path):
    storage = populate(research_instance, tmp_path / "lake")
    import shutil
    shutil.rmtree(research_instance.cache_dir)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    research_instance.cache_dir.symlink_to(elsewhere)
    before = storage.list()
    with pytest.raises(RuntimeError):
        purge_data(research_instance, storage)
    assert storage.list() == before  # the lake was not emptied
