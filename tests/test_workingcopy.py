from datetime import date

import pytest

from engine.cache import Cache, CacheLimitExceeded, dir_size
from engine.config import Instance
from engine.workingcopy import build_working_copy, working_copy
from tests.helpers import populate

CAP = date(2021, 6, 30)


@pytest.fixture
def lake(research_instance, tmp_path):
    return populate(research_instance, tmp_path / "lake")


def test_cap_applies_to_every_table(research_instance, lake):
    with working_copy(research_instance, lake, "2021-06-30",
                      datasets=("bars_daily", "splits", "dividends", "market_daily")) as wc:
        assert wc.path.is_dir() and wc.path.parent == research_instance.cache_dir
        for ds in ("bars_daily", "splits", "dividends", "market_daily"):
            t = wc.table(ds)
            if len(t):
                assert t["known_date"].max() <= CAP
        assert len(wc.table("bars_daily")) > 0
        assert wc.table("bars_daily")["known_date"].max() == date(2021, 6, 30)
        assert len(wc.table("splits")) == 1  # split on 2021-06-15 is before the cap
        assert wc.table("market_daily").empty  # whole-market data starts after the cap
        assert wc.table("dividends")["known_date"].max() <= CAP and len(wc.table("dividends")) >= 3
    assert not wc.path.exists()


def test_cap_before_split_excludes_it(research_instance, lake):
    with working_copy(research_instance, lake, "2021-06-14") as wc:
        assert wc.table("splits").empty
        assert wc.table("bars_daily")["known_date"].max() <= date(2021, 6, 14)


def test_folder_deleted_even_on_error_and_kept_on_request(research_instance, lake):
    with pytest.raises(RuntimeError):
        with working_copy(research_instance, lake, CAP) as wc:
            path = wc.path
            raise RuntimeError("boom")
    assert not path.exists()
    with working_copy(research_instance, lake, CAP, keep=True) as wc:
        kept = wc.path
    assert kept.is_dir()
    assert list(research_instance.cache_dir.iterdir()) == [kept]


def test_cache_limit_enforced(research_instance, lake):
    cfg = research_instance.config_dir / "data.yaml"
    cfg.write_text(cfg.read_text().replace("cache_limit_mb: 2048", "cache_limit_mb: 0.0001"))
    inst = Instance(research_instance.path)
    with pytest.raises(CacheLimitExceeded):
        build_working_copy(lake, Cache(inst), CAP)
    assert list(inst.cache_dir.iterdir()) == []  # failed copy cleaned up


def test_cap_type_must_match_store(research_instance, lake):
    with pytest.raises(ValueError):
        build_working_copy(lake, Cache(research_instance), 500)


def test_the_size_of_the_cache_counts_every_file_once_and_no_link(tmp_path):
    (tmp_path / "in" / "deep").mkdir(parents=True)
    (tmp_path / "a").write_bytes(b"1" * 100)
    (tmp_path / "in" / "deep" / "b").write_bytes(b"1" * 20)
    (tmp_path / "link").symlink_to(tmp_path / "a")
    (tmp_path / "in" / "up").symlink_to(tmp_path)            # followed, it would never end
    (tmp_path / "in" / "gone").symlink_to(tmp_path / "nothing")
    assert dir_size(tmp_path) == 120 and dir_size(tmp_path / "nothing") == 0
