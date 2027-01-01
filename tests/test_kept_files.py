"""The files of a remote lake that this machine keeps (engine/kept_files.py). Everything here is made up."""
import gzip
import io
import json
import os
import shutil
import stat
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from engine import kept_files, runs, tools, workingcopy
from engine.cache import KEPT_FILES, Cache
from engine.config import Instance
from engine.curated import build_curated, load_index, load_index_document, read_dataset, save_index
from engine.kept_files import KeptFiles
from engine.purge import purge_data
from engine.runner import Runner, RunnerConfig
from engine.runnercheck import Probe, run_probe
from engine.stock_files import index_of, read_year
from engine.stock_groups import GroupError
from engine.storage import BeingRebuilt, open_storage
from engine.util import sha256_hex
from engine.workingcopy import build_working_copy
from tests.remote_lake import remote, room_on_the_disk  # noqa: F401 - a fixture
from tests.stores import set_config
from tests.test_kept_groups import MEAN, MEDIAN, SLOW, built, correct, same, session  # noqa: F401 - a fixture
from tests.test_stock_groups import needs_sandbox

INDEX = "curated/index.json"
YEARS = [f"curated/stocks_daily/year={y}/part.parquet" for y in (2019, 2020, 2021)]
HOUR = 3600


@pytest.fixture
def inst(built, tmp_path):  # noqa: F811
    shutil.copytree(built, tmp_path / "inst")
    return Instance(tmp_path / "inst")


@pytest.fixture
def line(inst, monkeypatch):
    return remote(inst, monkeypatch)


def kept(inst, *keys) -> dict:
    """{key: the versions that are kept of it}, of these keys or of all."""
    folder, found = inst.cache_dir / KEPT_FILES, {}
    for f in folder.rglob("*"):
        if f.is_file() and f.parent != folder:
            found.setdefault(str(f.parent.relative_to(folder)), set()).add(f.name)
    return {k: found.get(k, set()) for k in keys} if keys else found


def version(inst, key) -> str:
    return sha256_hex((inst.path / "lake" / key).read_bytes())


def age(inst, seconds, *keys):
    """As if what is kept, and the last clean-up, were older."""
    folder = inst.cache_dir / KEPT_FILES
    for f in folder.rglob("*"):
        if f.is_file() and (not keys or str(f.parent.relative_to(folder)) in keys):
            os.utime(f, (f.stat().st_atime - seconds, f.stat().st_mtime - seconds))


# ---------- reading ----------

def test_the_first_call_fetches_and_every_later_one_of_any_session_reads_it_here_also_without_a_connection(inst, monkeypatch):
    with session(inst) as local:
        expected = local.read(MEAN, MEDIAN, SLOW, fresh=True)
    assert not kept(inst)                                     # a lake on this machine is read where it lies
    line = remote(inst, monkeypatch)
    with session(inst) as first, session(inst) as second:
        assert same(first.read(MEAN), expected[:1]) and line.stocks() == YEARS[:2]
        line.asked.clear()
        line.down = True
        assert same(first.read(MEDIAN), expected[1:2]) and same(second.read(SLOW, fresh=True), expected[2:])
        assert not line.asked                                 # the index names their checksums
    assert kept(inst, INDEX, *YEARS) == {**{k: {version(inst, k)} for k in (INDEX, *YEARS[:2])}, YEARS[2]: set()}


def test_a_session_starts_with_small_requests_alone_once_the_files_are_here(inst, line):
    with session(inst):
        fetched = set(line.got)
    line.got.clear()
    with session(inst):
        pass
    assert any(k.startswith("curated/bars_daily/") for k in fetched) and not line.got


def test_a_file_without_a_known_checksum_is_used_only_when_the_lake_confirms_it(inst, line):
    storage, key = open_storage(inst), "raw/manifests/market_days.json"
    first = storage.get(key)
    line.got.clear()
    line.asked.clear()
    assert storage.get(key) == first and not line.got and line.asked == [key]
    (inst.path / "lake" / key).write_bytes(b"{}")             # by another machine
    assert storage.get(key) == b"{}" and line.got == [key] and kept(inst, key) == {key: {sha256_hex(b"{}")}}
    (inst.path / "lake" / key).unlink()
    with pytest.raises(FileNotFoundError):
        storage.get(key)


def test_a_version_that_is_not_here_gives_what_the_lake_holds_now(inst, line):
    """As without a copy: whoever depends on the version compares."""
    storage = open_storage(inst)
    assert storage.get(YEARS[0], "0" * 64) == (inst.path / "lake" / YEARS[0]).read_bytes()
    line.got.clear()
    storage.get(YEARS[0], "0" * 64)
    assert not line.got


def test_a_backend_that_gives_no_checksum_is_always_asked(inst, line):
    storage = open_storage(inst)
    storage.use_sha256 = False
    storage.get(INDEX)
    storage.get(INDEX)
    assert line.got == [INDEX, INDEX] and not kept(inst)


def test_what_is_written_is_kept_and_what_is_read_once_never_is(inst, line):
    storage = open_storage(inst)
    for key in ("raw/market_days/2021/2021-01-04.json.gz", "curated/x/part.parquet", "raw/external/big.zip", "raw/eodhd/intraday_1m/A/b.csv.gz",
                "ledger_copies/a/note.json"):
        storage.put(key, key.encode())
        again = storage.get(key)
        assert again == key.encode() and bool(line.got) == key.startswith(("raw/external", "raw/eodhd", "ledger")), key
        line.got.clear()
    storage.put("raw/market_days/2021/2021-01-04.json.gz", b"new")
    assert kept(inst) == {"raw/market_days/2021/2021-01-04.json.gz": {sha256_hex(b"new")},      # no run reads the old one
                          "curated/x/part.parquet": {sha256_hex(b"curated/x/part.parquet")}}


def test_the_daily_build_reads_nothing_back_that_it_has(inst, line):
    """The same store as without copies, and the raw files that it is built from are fetched once."""
    days = {"days": {}}
    storage = open_storage(inst)
    for day in ("2021-01-04", "2021-01-05"):
        key = f"raw/market_days/2021/{day}.json.gz"
        raw = gzip.compress(json.dumps({"results": [dict(T="AAA", o=1, h=1, l=1, c=1, v=1, t=0)]}).encode(), mtime=0)
        (inst.path / "lake" / key).parent.mkdir(parents=True, exist_ok=True)
        (inst.path / "lake" / key).write_bytes(raw)
        days["days"][day] = {"status": "ok", "key": key, "sha256": sha256_hex(raw)}
    storage.put("raw/manifests/market_days.json", json.dumps(days).encode())
    line.got.clear()
    build_curated(storage)
    assert sorted(k for k in line.got if k.startswith("raw/market_days")) == sorted(d["key"] for d in days["days"].values())
    first = {f: f.read_bytes() for f in (inst.path / "lake" / "curated").rglob("*.parquet")}
    line.got.clear()
    build_curated(storage, full=True)
    assert not line.got and {f: f.read_bytes() for f in (inst.path / "lake" / "curated").rglob("*.parquet")} == first


def test_it_is_private_named_by_checksum_and_checked_at_every_read(inst, line):
    with session(inst) as s:
        before = s.read(MEAN)
        line.stocks()
        folder, versions = inst.cache_dir / KEPT_FILES, kept(inst)
        files = [folder / k / name for k, names in versions.items() for name in names]
        assert all(sha256_hex(f.read_bytes()) == f.name for f in files) and {stat.S_IMODE(f.stat().st_mode) for f in files} == {0o600}
        assert stat.S_IMODE(folder.stat().st_mode) == 0o700
        one, other = (folder / k / version(inst, k) for k in YEARS[:2])
        damaged = bytearray(one.read_bytes())
        damaged[len(damaged) // 2] ^= 1
        one.write_bytes(damaged)
        other.write_bytes(other.read_bytes()[:1000])          # a machine stopped while it wrote
        assert same(s.read(MEAN, fresh=True), before) and line.stocks() == YEARS[:2]
        assert kept(inst) == versions and all(sha256_hex(f.read_bytes()) == f.name for f in files)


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
    assert sorted(line.got) == YEARS


# ---------- a new version ----------

def test_a_new_version_takes_away_what_neither_it_nor_an_open_run_names(inst, line):
    with session(inst) as old:
        before, first = old.read(MEAN), {k: version(inst, k) for k in (INDEX, *YEARS[:2])}
        correct(inst, 2020)
        second = {k: version(inst, k) for k in (INDEX, *YEARS[:2])}
        assert second[YEARS[1]] != first[YEARS[1]] and second[YEARS[0]] == first[YEARS[0]]
        age(inst, 2 * HOUR)
        with session(inst) as new:                                   # asks for the index, and the clean-up is due
            assert not same(new.read(MEAN), before)
            assert kept(inst, INDEX, *YEARS[:2]) == {k: {first[k], second[k]} for k in first}
            line.down = True
            assert same(old.read(MEAN, fresh=True), before)          # it goes on with the table it began with
            line.down = False
    age(inst, 2 * HOUR)
    open_storage(inst).kept.tidy()
    assert kept(inst, INDEX, *YEARS[:2]) == {k: {second[k]} for k in first}


def test_a_run_that_is_starting_keeps_its_index_and_files_through_a_rebuild(inst, line, monkeypatch):
    """Between its look at the index and its record, nothing says yet that the run needs them."""
    with session(inst) as s:
        before = s.read(MEAN)
    first, build = {k: version(inst, k) for k in (INDEX, *YEARS[:2])}, runs.build_working_copy

    def rebuilt_meanwhile(*args, **more):
        made = build(*args, **more)
        correct(inst, 2020)
        age(inst, 24 * HOUR, *YEARS)
        open_storage(inst).get(INDEX)
        open_storage(inst).kept.tidy()
        return made

    age(inst, 2 * HOUR)
    with monkeypatch.context() as m:
        m.setattr(runs, "build_working_copy", rebuilt_meanwhile)
        s = session(inst)
    line.down = True
    with s:
        assert kept(inst, *first) == {k: {first[k], version(inst, k)} for k in first}
        assert same(s.read(MEAN, fresh=True), before)
        line.down = False


def test_while_a_build_writes_the_files_of_the_last_index_stay(inst, line):
    """Also after a build that broke off. The index comes last, and until then the store is what it was."""
    with session(inst) as s:
        before = s.read(MEAN)
    first = {k: version(inst, k) for k in (INDEX, *YEARS[:2])}
    correct(inst, 2020, index_too=False)                             # kept as it is written: a newer version of its key
    open_storage(inst).get(YEARS[1])
    age(inst, 2 * HOUR, INDEX)
    open_storage(inst).kept.tidy()
    assert kept(inst, YEARS[1]) == {YEARS[1]: {first[YEARS[1]], version(inst, YEARS[1])}}
    with session(inst) as s:
        assert same(s.read(MEAN, fresh=True), before)


def bars(storage, move: float):
    """Every price of the bars is another one, as after a correction."""
    index = load_index(storage)
    for e in [e for e in index["files"] if e["dataset"] == "bars_daily"]:
        table = pq.read_table(io.BytesIO(storage.get(e["key"])))
        at, out = table.schema.get_field_index("close"), io.BytesIO()
        pq.write_table(table.set_column(at, table.schema.field(at), pc.add(table["close"], move)), out)
        e.update(sha256=storage.put(e["key"], out.getvalue()), bytes=len(out.getvalue()))
    save_index(storage, index)


def closes(wc) -> float:
    return float(wc.table("bars_daily")["close"].sum())


@pytest.mark.parametrize("remotely", [False, True])
def test_a_working_copy_never_mixes_the_files_of_two_builds(inst, monkeypatch, remotely):
    """A build between the index and the files, some of them kept and others not."""
    local = open_storage(inst)
    index = load_index(local)
    files = [e["key"] for e in index["files"] if e["dataset"] == "bars_daily"]
    assert len(files) > 1
    if remotely:
        remote(inst, monkeypatch)
    storage, cap = open_storage(inst), date(2021, 1, 4)
    old = build_working_copy(storage, Cache(inst), cap)
    if remotely:
        shutil.rmtree(inst.cache_dir / KEPT_FILES / files[-1])
    real, builds = workingcopy.load_index_document, []

    def rebuilt_after(*args):
        found = real(*args)
        if builds:
            bars(local, builds.pop())
        return found

    monkeypatch.setattr(workingcopy, "load_index_document", rebuilt_after)
    builds[:] = [100.0]
    new = build_working_copy(storage, Cache(inst), cap)
    rows = new.rows["bars_daily"]
    assert closes(new) == pytest.approx(closes(old) + 100 * rows)                 # all of the new build and nothing of the old
    assert new.index_sha256 == version(inst, INDEX) != old.index_sha256
    if remotely:
        shutil.rmtree(inst.cache_dir / KEPT_FILES)
    builds[:] = [1.0, 1.0]
    folders = set(inst.cache_dir.glob("workingcopy-*"))
    with pytest.raises(BeingRebuilt, match="^the data store is being rebuilt; try again in a few minutes$"):
        build_working_copy(storage, Cache(inst), cap)
    assert set(inst.cache_dir.glob("workingcopy-*")) == folders and not builds    # twice, and nothing left behind
    (inst.path / "lake" / files[0]).unlink()                                      # a build that replaces a file under another name
    with pytest.raises(BeingRebuilt):
        read_dataset(local, "bars_daily")


def test_a_file_that_changed_before_anybody_fetched_it_is_gone(inst, line):
    with session(inst) as s:
        correct(inst, 2020)
        shutil.rmtree(inst.cache_dir / KEPT_FILES / YEARS[1])    # as if another machine had built the new one
        with pytest.raises(GroupError):
            s.read(MEAN, fresh=True)


def test_a_run_that_a_stopped_machine_left_open_holds_nothing(inst, line, monkeypatch):
    s = session(inst)
    s.read(MEAN)
    correct(inst, 2020)
    monkeypatch.setattr(kept_files, "OPEN_FOR", -kept_files.OPEN_FOR)          # so it started too long ago
    age(inst, 2 * HOUR)
    with session(inst) as new:
        new.read(MEAN)
        assert all(len(names) == 1 for names in kept(inst, INDEX, *YEARS[:2]).values())


# ---------- room ----------

def files_of(tmp_path, runs=(), limit=10 ** 6) -> KeptFiles:
    (tmp_path / "ledger" / "runs").mkdir(parents=True, exist_ok=True)
    for n, index in enumerate(runs):
        (tmp_path / "ledger" / "runs" / f"{n}.json").write_text(json.dumps(
            {"status": "open", "started": "9999-01-01T00:00:00Z", "measured_with": {"store_index_sha256": index}}))
    return KeptFiles(tmp_path / "cache", tmp_path / "ledger", limit)


def test_the_longest_unused_go_first_and_none_that_an_open_run_may_read(tmp_path, monkeypatch):
    contents = [bytes([n]) * 1000 for n in range(7)]
    index = json.dumps({"files": [{"key": "curated/1", "sha256": sha256_hex(contents[1])}]}).encode()
    files = files_of(tmp_path, [sha256_hex(index)], 3000 + len(index))

    def keep(n):
        assert files.get(f"curated/{n}", sha256_hex(contents[n]), lambda: contents[n]) == contents[n]
        return sorted(int(f.parent.name) for f in files.folder.glob("curated/[0-9]/*"))

    def used(key, ago):
        for f in (files.folder / key).iterdir():
            os.utime(f, (time.time() - ago,) * 2)

    files.get(INDEX, sha256_hex(index), lambda: index)
    used(INDEX, 2 * HOUR)
    for n in range(3):
        keep(n)
        used(f"curated/{n}", 100 - n)
    files.read("curated/0", sha256_hex(contents[0]))          # used again, so 1 is now the oldest, and a run may read it
    assert keep(3) == [0, 1, 3]
    files.limit = 1500 + len(index)
    assert keep(4) == [1]                                     # no room is left beside it: read, and not kept
    monkeypatch.setattr(kept_files.shutil, "disk_usage", lambda _: SimpleNamespace(free=kept_files.LEAST_FREE + 999))
    files.limit = 10 ** 6
    assert keep(5) == [1]
    monkeypatch.setattr(kept_files.shutil, "disk_usage", lambda _: SimpleNamespace(free=10 ** 12))
    files.limit = 999
    assert keep(6) == [1]                                     # larger than the limit: nothing makes way for it


def test_the_clean_up_takes_what_is_unused_or_half_written_and_says_what_is_left(tmp_path):
    files, told = files_of(tmp_path), []
    files._count = lambda *what: told.append(what)
    for n, content in enumerate((b"old", b"used", b"new")):
        files.get(f"curated/{n}", sha256_hex(content), lambda: content)
    unused = files.folder / "curated/0" / sha256_hex(b"old")
    os.utime(unused, (time.time() - 15 * 24 * HOUR,) * 2)
    os.utime(files.folder / "curated/1" / sha256_hex(b"used"), (time.time(), time.time() - 15 * 24 * HOUR))
    (files.folder / "curated/2" / "0.part").write_bytes(b"half")
    assert files.tidy() == 7
    assert sorted(f.name for f in files.folder.rglob("*") if f.is_file()) == sorted([kept_files.TIDIED, sha256_hex(b"used"), sha256_hex(b"new")])
    assert sorted(told) == [("removed", 3), ("removed", 4)] and not (files.folder / "curated/0").exists()


def test_a_smaller_limit_shows_in_what_is_left(tmp_path):
    for n in range(2):
        files_of(tmp_path).get(f"curated/{n}", sha256_hex(bytes([n]) * 400), lambda: bytes([n]) * 400)
    assert files_of(tmp_path).tidy() == 800 and files_of(tmp_path, limit=500).tidy() == 400


def test_what_is_damaged_is_never_given_back_also_where_it_cannot_be_removed(tmp_path, monkeypatch):
    files, sha = files_of(tmp_path), sha256_hex(b"right")
    files.get("curated/a", sha, lambda: b"right")
    (files.folder / "curated/a" / sha).write_bytes(b"wrong")
    monkeypatch.setattr(Path, "unlink", lambda *_, **__: (_ for _ in ()).throw(PermissionError()))
    assert files.read("curated/a", sha) is None and files.get("curated/a", sha, lambda: b"right") == b"right"


def test_only_a_checksum_names_a_file(inst, line, tmp_path):
    """An index is data: what it gives as a checksum leads to no other file."""
    other = tmp_path / "other"
    other.write_bytes(b"something else")
    storage = open_storage(inst)
    storage.get(INDEX)
    for given in (str(other), "../index.json/" + version(inst, INDEX), "", "0" * 63, "g" * 64, 5, None):
        assert storage.get(INDEX, given) == (inst.path / "lake" / INDEX).read_bytes()
        assert storage.kept.read(INDEX, given) is None
    assert other.read_bytes() == b"something else"


def test_a_disk_that_fails_costs_a_download_and_no_result(tmp_path):
    files = files_of(tmp_path)
    files.folder.parent.mkdir()
    files.folder.write_text("")                               # no folder can be made there
    assert files.get("curated/a", sha256_hex(b"a"), lambda: b"a") == b"a" and files.tidy() == 0
    files.keep("curated/a", sha256_hex(b"a"), b"a")


def test_purge_takes_it_along_it_is_no_part_of_the_caches_limit_and_a_trials_copy_keeps_none(inst, line):
    with session(inst) as s:
        s.read(MEAN)
        size = sum(f.stat().st_size for f in (inst.cache_dir / KEPT_FILES).rglob("*") if f.is_file())
        everything = sum(f.stat().st_size for f in inst.cache_dir.rglob("*") if f.is_file())
        assert size > 0 and Cache(inst).size() == everything - size
    purge_data(inst, open_storage(inst))
    assert not any(inst.cache_dir.iterdir())
    set_config(inst, "instance", trial_copy_of="another")
    assert open_storage(Instance(inst.path)).kept is None


# ---------- agents ----------

@needs_sandbox
@pytest.mark.parametrize("opened", [False, True])
def test_no_job_of_the_sandbox_can_read_it(inst, line, tmp_path, opened):
    """`opened`: with ordinary permissions that would let anyone in, so that only the sandbox itself can refuse."""
    with session(inst) as s:
        s.read(MEAN)
    file = inst.cache_dir / KEPT_FILES / YEARS[0] / version(inst, YEARS[0])
    if opened:
        file.chmod(0o666)
        for folder in file.parents:
            if folder.stat().st_uid == os.getuid() and folder != folder.parent and tmp_path.parent in (folder, *folder.parents):
                folder.chmod(0o777)
    runner = Runner(RunnerConfig.from_instance(inst))
    for what, body in (("read", "open(SECRET, 'rb').read()"), ("list", "os.listdir(os.path.dirname(SECRET))")):
        found = run_probe(runner, Probe(f"{what}_kept_files", what, f"def attempt():\n    {body}\n"), file, tmp_path)
        assert found["blocked"], found


def test_a_run_sees_no_day_after_its_cap_though_later_ones_are_kept(inst, line):
    with session(inst) as s:
        days = s.ctx.market.keys
        cap = s.ctx.record["cap"]
        folder = inst.cache_dir / KEPT_FILES
        assert any("year=2021" in k for k in kept(inst)) or str(cap) < "2021"
        assert str(days[-1].astype("datetime64[D]") if days.dtype.kind == "M" else days[-1]) <= str(cap)
        copy = s.ctx.workdir
        assert folder not in copy.parents and not [f for f in copy.rglob("*") if f.is_symlink()]
        for tool, args in (("list_universe", {}), ("explore", {"code": "def explore(data):\n    raise ValueError(open)"})):
            said = json.dumps(tools.call_tool(inst, s.id, tool, args))
            assert KEPT_FILES not in said and str(inst.path) not in said
