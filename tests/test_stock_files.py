"""The files of the stock table that this machine keeps after their first fetch (engine/stock_files.py). Everything here is made up."""
import json
import os
import shutil
import stat
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from engine import stock_files
from engine.cache import Cache
from engine.config import Instance
from engine.curated import load_index_document
from engine.purge import purge_data
from engine.runner import Runner, RunnerConfig
from engine.runnercheck import Probe, run_probe
from engine.stock_files import INDEX, YEAR, StockFiles, index_of, read_year
from engine.stock_groups import GroupError
from engine.storage import open_storage
from engine.util import sha256_hex
from tests.remote_lake import remote, room_on_the_disk  # noqa: F401 - a fixture
from tests.stores import set_config
from tests.test_kept_groups import MEAN, MEDIAN, SLOW, built, correct, same, session  # noqa: F401 - a fixture
from tests.test_stock_groups import needs_sandbox

YEARS = [f"curated/stocks_daily/year={y}/part.parquet" for y in (2019, 2020, 2021)]


@pytest.fixture
def inst(built, tmp_path):  # noqa: F811
    shutil.copytree(built, tmp_path / "inst")
    return Instance(tmp_path / "inst")


@pytest.fixture
def line(inst, monkeypatch):
    return remote(inst, monkeypatch)


def kept(inst) -> dict:
    """{name: file} of what is kept."""
    folder = inst.cache_dir / stock_files.STOCK_FILES
    return {f.name: f for f in folder.iterdir()} if folder.is_dir() else {}


def named(inst) -> dict:
    """{year: the name its file is kept under} by the store's index."""
    index, sha = load_index_document(open_storage(inst))
    return {"index": sha + INDEX, **{e["partition"][5:]: e["sha256"] + YEAR for e in index["files"] if e["dataset"] == "stocks_daily"}}


def test_the_first_call_fetches_and_every_later_one_of_any_session_reads_it_here_also_without_a_connection(inst, monkeypatch):
    with session(inst) as local:
        expected = local.read(MEAN, MEDIAN, SLOW, fresh=True)
    assert not kept(inst)                                     # a lake on this machine is read where it lies
    line = remote(inst, monkeypatch)
    with session(inst) as first, session(inst) as second:
        assert same(first.read(MEAN), expected[:1]) and line.stocks() == YEARS[:2]
        line.down = True
        assert same(first.read(MEDIAN), expected[1:2]) and same(second.read(SLOW, fresh=True), expected[2:])
    line.down = False
    names = named(inst)
    assert set(kept(inst)) == {names["index"], names["2019"], names["2020"]}


def test_it_is_private_named_by_checksum_and_checked_at_every_read(inst, line):
    with session(inst) as s:
        before = s.read(MEAN)
        line.stocks()
        names, files = named(inst), kept(inst)
        assert all(sha256_hex(f.read_bytes()) == f.stem for f in files.values())
        assert {stat.S_IMODE(f.stat().st_mode) for f in files.values()} == {0o600}
        assert stat.S_IMODE((inst.cache_dir / stock_files.STOCK_FILES).stat().st_mode) == 0o700
        damaged = bytearray(files[names["2019"]].read_bytes())
        damaged[len(damaged) // 2] ^= 1
        files[names["2019"]].write_bytes(damaged)
        files[names["2020"]].write_bytes(files[names["2020"]].read_bytes()[:1000])
        (files[names["2020"]].parent / ("0" * 64 + YEAR + ".part")).write_bytes(b"half")      # a machine stopped while it wrote
        assert same(s.read(MEAN, fresh=True), before) and line.stocks() == YEARS[:2]
        assert set(kept(inst)) == set(files) and all(sha256_hex(f.read_bytes()) == f.stem for f in kept(inst).values())


def test_of_two_sessions_that_need_the_same_file_one_fetches_and_the_other_waits(inst, line, monkeypatch):
    get, began = type(line).get_object, threading.Barrier(4)
    monkeypatch.setattr(line, "get_object", lambda **k: time.sleep(0.2) or get(line, **k), raising=False)
    index, sha = load_index_document(open_storage(inst))
    entries = [e for e in index["files"] if e["dataset"] == "stocks_daily"]
    line.got.clear()

    def reader(_):
        storage = open_storage(inst)
        began.wait()
        return [index_of(storage, sha)["files"] == index["files"], *(len(read_year(storage, e)) for e in entries)]

    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(reader, range(4)))
    assert found == [found[0]] * 4 and found[0][0]
    assert sorted(line.got) == ["curated/index.json", *YEARS]


def test_a_new_version_takes_away_what_neither_it_nor_an_open_run_names(inst, line):
    with session(inst) as old:
        before, first = old.read(MEAN), named(inst)
        correct(inst, 2020)
        second = named(inst)
        assert second["2020"] != first["2020"] and second["2019"] == first["2019"]
        with session(inst) as new:
            assert not same(new.read(MEAN), before)
            assert set(kept(inst)) == {first["index"], first["2019"], first["2020"], second["index"], second["2020"]}
            line.down = True
            assert same(old.read(MEAN, fresh=True), before)          # it goes on with the table it began with
            line.down = False
    correct(inst, 2020)
    third = named(inst)
    with session(inst) as s:
        s.read(MEAN)
    assert set(kept(inst)) == {third["index"], third["2019"], third["2020"]}


def test_a_new_version_before_the_first_read_matters_only_for_files_that_changed(inst, monkeypatch):
    with session(inst) as local:
        expected = local.read(MEAN, fresh=True)
    line = remote(inst, monkeypatch)
    with session(inst) as s, session(inst) as late:
        assert set(kept(inst)) == {named(inst)["index"]} and not line.stocks()
        correct(inst, 2021)                                       # a year after the days that the sessions see
        assert same(s.read(MEAN), expected)
        shutil.rmtree(inst.cache_dir / stock_files.STOCK_FILES)
        with pytest.raises(GroupError):                           # the index it began with is nowhere any more
            late.read(MEAN, fresh=True)
    with session(inst) as s:
        correct(inst, 2020)
        with pytest.raises(GroupError):                           # and here the file
            s.read(MEAN, fresh=True)


def test_a_run_that_a_stopped_machine_left_open_holds_nothing(inst, line, monkeypatch):
    s = session(inst)
    s.read(MEAN)
    correct(inst, 2020)
    monkeypatch.setattr(stock_files, "OPEN_FOR", -stock_files.OPEN_FOR)          # so it started too long ago
    with session(inst) as new:
        new.read(MEAN)
    names = named(inst)
    assert set(kept(inst)) == {names["index"], names["2019"], names["2020"]}


def files_of(tmp_path, runs=()) -> StockFiles:
    (tmp_path / "ledger" / "runs").mkdir(parents=True, exist_ok=True)
    for n, index in enumerate(runs):
        (tmp_path / "ledger" / "runs" / f"{n}.json").write_text(json.dumps(
            {"status": "open", "started": "9999-01-01T00:00:00Z", "measured_with": {"store_index_sha256": index}}))
    return StockFiles(tmp_path / "cache", tmp_path / "ledger")


def test_the_longest_unused_go_first_and_none_that_an_open_run_may_read(tmp_path, monkeypatch):
    contents = [bytes([n]) * 1000 for n in range(6)]
    names = [sha256_hex(c) + YEAR for c in contents]
    index = json.dumps({"files": [{"sha256": sha256_hex(contents[1])}]}).encode()
    monkeypatch.setattr(stock_files, "LIMIT", 3000 + len(index))
    files = files_of(tmp_path, [sha256_hex(index)])

    def keep(n):
        files.get(names[n], lambda: contents[n])
        return [names.index(f.name) for f in sorted(files.folder.iterdir()) if f.suffix == YEAR]

    def used(n, ago):
        os.utime(files.folder / names[n], (time.time() - ago,) * 2)

    files.get(sha256_hex(index) + INDEX, lambda: index)
    for n in range(3):
        keep(n)
        used(n, 100 - n)
    files.read(names[0])                                      # used again, so 1 is now the oldest, and a run may read it
    assert sorted(keep(3)) == [0, 1, 3]
    monkeypatch.setattr(stock_files, "LIMIT", 1500 + len(index))
    assert sorted(keep(4)) == [1]                             # no room is left beside it: read, and not kept
    monkeypatch.setattr(stock_files.shutil, "disk_usage", lambda _: SimpleNamespace(free=stock_files.LEAST_FREE + 999))
    monkeypatch.setattr(stock_files, "LIMIT", 10 ** 6)
    assert sorted(keep(5)) == [1]
    assert files.get(names[5], lambda: contents[5]) == contents[5]


def test_what_is_not_what_the_index_says_is_refused_and_not_kept(tmp_path):
    files = files_of(tmp_path)
    with pytest.raises(ValueError, match="changed"):
        files.get("0" * 64 + YEAR, lambda: b"another")
    assert not list(files.folder.iterdir())
    (tmp_path / "cache" / stock_files.STOCK_FILES).rmdir()
    (tmp_path / "cache" / stock_files.STOCK_FILES).write_text("")          # no folder can be made there
    assert files.get(sha256_hex(b"a") + YEAR, lambda: b"a") == b"a"


def test_purge_takes_it_along_it_is_no_part_of_the_caches_limit_and_a_trials_copy_keeps_none(inst, line):
    with session(inst) as s:
        s.read(MEAN)
        size = sum(f.stat().st_size for f in kept(inst).values())
        everything = sum(f.stat().st_size for f in inst.cache_dir.rglob("*") if f.is_file())
        assert size > 0 and Cache(inst).size() == everything - size
    purge_data(inst, open_storage(inst))
    assert not any(inst.cache_dir.iterdir())
    set_config(inst, "instance", trial_copy_of="another")
    assert open_storage(Instance(inst.path)).kept is None


@needs_sandbox
@pytest.mark.parametrize("opened", [False, True])
def test_no_job_of_the_sandbox_can_read_it(inst, line, tmp_path, opened):
    """`opened`: with ordinary permissions that would let anyone in, so that only the sandbox itself can refuse."""
    with session(inst) as s:
        s.read(MEAN)
    file = kept(inst)[named(inst)["2019"]]
    if opened:
        file.chmod(0o666)
        for folder in (file.parent, *file.parent.parents):
            if folder.stat().st_uid == os.getuid() and folder != folder.parent and tmp_path.parent in (folder, *folder.parents):
                folder.chmod(0o777)
    runner = Runner(RunnerConfig.from_instance(inst))
    for what, body in (("read", "open(SECRET, 'rb').read()"), ("list", "os.listdir(os.path.dirname(SECRET))")):
        found = run_probe(runner, Probe(f"{what}_stock_files", what, f"def attempt():\n    {body}\n"), file, tmp_path)
        assert found["blocked"], found
