"""Room on this machine and bytes over the line: what `research daily` cleans up and reports (engine/housekeeping.py, engine/downloads.py)."""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from engine import cli, downloads, housekeeping
from engine.cache import KEPT_FILES
from engine.config import Instance
from engine.downloads import Downloads, counted_as, of_command
from engine.instance import init_instance
from engine.ledger import Ledger
from engine.storage import open_storage
from tests.remote_lake import BUCKET, remote, room_on_the_disk  # noqa: F401 - a fixture
from tests.stores import set_config

NOW = datetime(2027, 1, 20, 12, 30, tzinfo=timezone.utc)
GB = 1024 ** 3


@pytest.fixture
def inst(tmp_path, monkeypatch):
    monkeypatch.setattr(downloads, "_kind", downloads.OTHER)
    made = Instance(init_instance(tmp_path / "inst", "research"))
    set_config(made, "runner", runtime_dir="")
    return made


# ---------- downloads ----------

def test_every_byte_is_counted_once_by_kind_also_of_a_try_that_broke_off(inst, monkeypatch):
    line = remote(inst, monkeypatch)
    storage, counts = open_storage(inst), Downloads(inst.reports_dir)
    (inst.path / "lake" / "curated").mkdir(parents=True)
    (inst.path / "lake" / "curated" / "a").write_bytes(b"x" * 3_000_000)
    monkeypatch.setattr("engine.storage.s3.time.sleep", lambda _: None)
    get, half = line.get_object, [True]

    def breaks_off_once(**asked):
        body = get(**asked)["Body"]
        if half.pop() if half else False:
            whole = body.read

            def read(size):
                if body.tell() >= 2 << 20:
                    raise ConnectionResetError
                return whole(size)
            monkeypatch.setattr("engine.storage.s3._of_the_line", lambda e: isinstance(e, ConnectionResetError))
            return {"Body": SimpleNamespace(read=read, close=body.close)}
        return {"Body": body}

    monkeypatch.setattr(line, "get_object", breaks_off_once)
    of_command("agent")
    assert len(storage.get("curated/a")) == 3_000_000
    with counted_as("check"):
        storage.get("curated/a")
        storage.put("curated/b", b"12345")
        storage.get("curated/b")
    of_command("no-such-command")
    storage.put("raw/external/c", b"123")
    storage.get("raw/external/c")
    assert counts.since("fetched", "2000") == {"session": (2 << 20) + 3_000_000, "other": 3}
    assert counts.since("read", "2000") == {"check": 3_000_005}
    text = counts.file.read_text()
    assert BUCKET not in text and "curated" not in text and "external" not in text


def test_every_command_has_a_kind_that_exists():
    parser = cli.build_parser()
    commands = next(a for a in parser._actions if a.dest == "command").choices
    assert {c for names in downloads.KINDS.values() for c in names} <= set(commands)


def _adds(folder):
    for _ in range(50):
        Downloads(folder).add("fetched", 2)


def test_several_processes_can_add_and_trouble_stops_no_read(tmp_path):
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(_adds, [tmp_path] * 3))
    counts = Downloads(tmp_path)
    assert sum(counts.since("fetched", "2000").values()) == 300
    for damaged in ("{half", "[1]"):
        counts.file.write_text(damaged)
        counts.add("fetched", 5)
        assert sum(counts.since("fetched", "2000").values()) == 5
    Downloads(tmp_path / "nowhere").add("fetched", 1)


def test_hours_become_days_and_go_after_two_months(tmp_path, monkeypatch):
    monkeypatch.setattr(downloads, "_kind", downloads.OTHER)             # a test before this one may have run a command
    counts = Downloads(tmp_path)
    for back in (70 * 24, 80, 79, 30, 0):
        counts.add("fetched", 10, NOW - timedelta(hours=back))
    counts.add("fetched", 1, NOW)
    assert json.loads(counts.file.read_text()) == {
        "2027-01-17": {"fetched": {"other": 20}}, "2027-01-19T06": {"fetched": {"other": 10}}, "2027-01-20T12": {"fetched": {"other": 11}}}


def test_the_line_on_downloads_names_the_largest_kind_and_warns_above_the_limit(inst):
    counts = Downloads(inst.reports_dir)
    with counted_as("session"):
        counts.add("fetched", 3 * GB, NOW - timedelta(hours=5))
        counts.add("read", 40 * GB, NOW - timedelta(hours=5))
    with counted_as("update"):
        counts.add("fetched", GB, NOW)
        counts.add("fetched", 6 * GB, NOW - timedelta(days=4))
        counts.add("fetched", 50 * GB, NOW - timedelta(days=25))             # last month
    text, warning = housekeeping.downloads(inst, NOW)
    assert text == "4.0 GB in 24 hours (most by session: 3.0 GB), 10.0 GB this month; 40.0 GB read from this machine's copies" and warning is None
    counts.add("fetched", 2 * GB, NOW)
    assert housekeeping.downloads(inst, NOW)[1] == "more than 5 GB downloaded in 24 hours"
    set_config(inst, "data", downloads_warn_gb=7)
    assert housekeeping.downloads(inst, NOW)[1] is None


# ---------- leftovers ----------

def test_leftovers_go_and_nothing_of_an_open_run(inst):
    ledger, old = Ledger(inst.ledger_dir), time.time() - 2 * 24 * 3600
    for name, status in (("open", "open"), ("ended", "closed")):
        ledger.write_run({"id": f"run-{name}", "role": "finder", "store": "curated", "status": status, "working_copy": f"workingcopy-{name}"})
    made = {name: inst.cache_dir / name for name in ("workingcopy-open", "workingcopy-ended", "workingcopy-check", "workingcopy-old", "ledger-copy-old",
                                                     "signal_values", "jobs")}
    for name, folder in made.items():
        (folder / "bars_daily").mkdir(parents=True)
        (folder / "bars_daily" / "x").write_bytes(b"x" * 100)
        if name in ("workingcopy-open", "workingcopy-old", "ledger-copy-old", "signal_values", "jobs"):
            for path in (folder / "bars_daily", folder):
                os.utime(path, (old, old))
    (inst.cache_dir / "staging").mkdir()
    for name, when in (("new.part", time.time()), ("old.part", old)):
        (inst.cache_dir / "staging" / name).write_bytes(b"x" * 10)
        os.utime(inst.cache_dir / "staging" / name, (when, when))
    assert housekeeping.remove_leftovers(inst) == 310
    assert sorted(p.name for p in inst.cache_dir.iterdir() if p.name in made) == ["jobs", "signal_values", "workingcopy-check", "workingcopy-open"]
    assert [p.name for p in (inst.cache_dir / "staging").iterdir()] == ["new.part"]


def test_what_the_reports_of_sessions_take_is_said(inst):
    assert housekeeping.session_reports(inst, NOW) == "0 MB; deleted 0 MB of sessions that are over and had not used them for 14 days"
    for name, days, size in (("run-a", 15, 3_000_000), ("run-b", 2, 2_000_000)):
        folder = inst.reports_dir / "runs" / name / "reply_reports"
        folder.mkdir(parents=True)
        (folder / "r1.json").write_bytes(b"x" * size)
        for path in (folder / "r1.json", folder):
            os.utime(path, ((NOW - timedelta(days=days)).timestamp(),) * 2)
    assert housekeeping.session_reports(inst, NOW) == "2 MB; deleted 3 MB of sessions that are over and had not used them for 14 days"
    set_config(inst, "data", kept_reports_days=1.5)
    assert housekeeping.session_reports(inst, NOW) == "0 MB; deleted 2 MB of sessions that are over and had not used them for 1.5 days"


def test_what_is_kept_and_removed_is_said(inst, monkeypatch):
    remote(inst, monkeypatch)
    storage = open_storage(inst)
    (inst.cache_dir / "stock_files").mkdir(parents=True)                       # of the version before
    (inst.cache_dir / "stock_files" / "x").write_bytes(b"x")
    storage.put("raw/a", b"x" * 2_000_000)
    storage.put("raw/a", b"y" * 3_000_000)
    assert housekeeping.tidy(inst, storage, datetime.now(timezone.utc)) == \
        "3 MB of at most 4.0 GB; removed 2 MB of them in 24 hours and 0 MB of leftovers"
    assert (inst.cache_dir / "stock_files").exists() and (inst.cache_dir / KEPT_FILES).is_dir()
    os.utime(inst.cache_dir / "stock_files", (time.time() - 3 * 24 * 3600,) * 2)
    housekeeping.tidy(inst, storage, datetime.now(timezone.utc))
    assert not (inst.cache_dir / "stock_files").exists()


# ---------- disk ----------

def test_the_line_on_the_disk_says_what_grew_and_warns_and_removes_nothing(inst, monkeypatch):
    free = [60 * GB]
    monkeypatch.setattr(housekeeping.shutil, "disk_usage", lambda _: SimpleNamespace(free=free[0]))
    sizes = {KEPT_FILES: 3 * GB, "reports": 2 * GB}
    monkeypatch.setattr(housekeeping, "dir_size", lambda path, but=None: sizes.get(path.name, 0))
    text, warnings = housekeeping.disk_use(inst, NOW)
    assert text == "5.0 GB (kept files 3.0 GB, other cache 0 MB, ledger 0 MB, reports 2.0 GB); 60.0 GB free" and not warnings
    sizes["reports"] = 3 * GB
    text, warnings = housekeeping.disk_use(inst, NOW + timedelta(hours=11))
    assert "since" not in text and not warnings                                 # the other update of the same day
    text, warnings = housekeeping.disk_use(inst, NOW + timedelta(hours=24))
    assert text.startswith("6.0 GB, +1.0 GB since 2027-01-20 (") and not warnings
    sizes["reports"], free[0] = 6 * GB, 40 * GB
    text, warnings = housekeeping.disk_use(inst, NOW + timedelta(hours=35))
    assert text.startswith("9.0 GB, +3.0 GB since 2027-01-20 (")
    assert warnings == ["less than 50 GB free on the disk", "the instance grew by more than 2 GB"]
    sizes["reports"] = GB
    assert housekeeping.disk_use(inst, NOW + timedelta(hours=60))[0].startswith("4.0 GB, -5.0 GB since 2027-01-21 (")
    (inst.reports_dir / housekeeping.FILE).write_text("{half")
    assert "since" not in housekeeping.disk_use(inst, NOW + timedelta(hours=85))[0]


def test_prepared_sandboxes_are_measured_apart_from_the_instance(inst, tmp_path):
    assert "sandboxes" not in housekeeping.disk_use(inst, NOW)[0]
    (tmp_path / "made-up").mkdir()
    (tmp_path / "made-up" / "x").write_bytes(b"x" * 3 * 1024 ** 2)
    set_config(inst, "runner", runtime_dir="auto", user="nobody", automatic={"root": str(tmp_path / "made-up")})
    text, _ = housekeeping.disk_use(inst, NOW)
    assert text.startswith("0 MB (") and "); prepared sandboxes 3 MB; " in text


def test_it_measures_what_is_there_and_leaves_reports_and_ledger_alone(inst):
    def everything():
        return {p: p.read_bytes() for folder in (inst.ledger_dir, inst.reports_dir) for p in folder.rglob("*") if p.is_file()}

    (inst.reports_dir / "runs" / "run-1").mkdir(parents=True)
    (inst.reports_dir / "runs" / "run-1" / "transcript.jsonl").write_bytes(b"x" * 2 * 1024 ** 2)
    os.utime(inst.reports_dir / "runs" / "run-1" / "transcript.jsonl", (0, 0))
    before = everything()
    housekeeping.tidy(inst, SimpleNamespace(kept=None), NOW)
    text, _ = housekeeping.disk_use(inst, NOW)
    assert "reports 2 MB" in text and before.items() <= everything().items()
