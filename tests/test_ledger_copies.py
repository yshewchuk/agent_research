"""Copies of the ledger on made-up records, in a local folder and in moto's S3. No network."""
import hashlib
import json
import shutil
import tarfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Event

import boto3
import pytest
import yaml
from moto import mock_aws

from engine import cli, ledger_copies
from engine.config import ConfigError, Instance
from engine.instance import init_instance
from engine.ledger import Ledger, read_ledger
from engine.ledger_copies import FOLDER, CopyError, copies, make, own_good, own_mark, settings, tidy, unpack
from engine.purge import purge_data
from engine.storage import ChecksumMismatch, LocalStorage, OutsideLakeError, S3Storage, open_storage

AT = datetime(2026, 2, 3, 1, 30, tzinfo=timezone.utc)


@pytest.fixture(params=["local", "s3"])
def store(request, tmp_path):
    if request.param == "local":
        yield LocalStorage(tmp_path / "shared")
    else:
        with mock_aws():
            client = boto3.client("s3", region_name="us-east-1")
            client.create_bucket(Bucket="test-bucket")
            yield S3Storage(client, "test-bucket", "lake")


@pytest.fixture
def lake(tmp_path):
    return LocalStorage(tmp_path / "shared")


@pytest.fixture(scope="module")
def record(tmp_path_factory):
    path = tmp_path_factory.mktemp("record") / "ledger"
    path.mkdir()
    ledger = Ledger(path)
    ledger.write_run({"id": "run-1", "status": "open"})
    for i in range(3):
        ledger.append_trial("run-1", {"tool": "explore", "status": "ok", "trials": 1}, code=f"x = {i}\n", output={"n": i})
    ledger.write_signal({"title": "made up", "trial_id": "run-1-t0001"}, "x = 0\n")
    return path


@pytest.fixture
def new_instance(tmp_path, record):
    def new(name) -> Instance:
        inst = Instance(init_instance(tmp_path / name))
        shutil.copytree(record, inst.ledger_dir, dirs_exist_ok=True)
        return inst
    return new


@pytest.fixture
def inst(new_instance):
    return new_instance("one")


def content(folder):
    """Every file but the locks, which only a writer needs."""
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file() and p.suffix != ".lock"}


def set_copies(inst, **values):
    f = inst.config_dir / "storage.yaml"
    cfg = yaml.safe_load(f.read_text())
    cfg["ledger_copies"].update(values)
    f.write_text(yaml.safe_dump(cfg))


def test_a_copy_unpacks_to_the_same_ledger(inst, store, tmp_path):
    (inst.ledger_dir / ".git" / "index.lock").touch()                     # left by a killed writer
    copy = make(inst, store, AT)
    assert copy.checked and own_good(inst, store) == [copy] and copy.name == f"{own_mark(inst)}-20260203T013000Z"
    note = json.loads(store.get(copy.note))
    packed = store.get(copy.packed)
    assert note["size"] == len(packed) and note["sha256"] == hashlib.sha256(packed).hexdigest()
    folder, files = unpack(inst, store, copy.name, tmp_path / "out")
    assert content(folder / "ledger") == content(inst.ledger_dir) and files == note["files"] == len(content(inst.ledger_dir))
    assert folder.stat().st_mode & 0o777 == 0o700 and list(inst.cache_dir.iterdir()) == []
    before = Ledger(inst.ledger_dir)
    with read_ledger(folder / "ledger") as ledger:
        assert ledger.signals() == before.signals() and ledger.trials("run-1") == before.trials("run-1")
        assert ledger.commit_messages() == before.commit_messages() and not ledger._git("status", "--porcelain")
    Ledger(folder / "ledger").write_run({"id": "run-2"})                  # and it can be gone on with


def test_agents_write_on_after_the_packing_and_never_into_it(inst, lake, tmp_path, monkeypatch):
    packing, go_on, add = Event(), Event(), tarfile.TarFile.addfile

    def slow(tar, info, *a):
        if info.name == "ledger/runs":
            packing.set()
            assert go_on.wait(20)
        add(tar, info, *a)

    monkeypatch.setattr(tarfile.TarFile, "addfile", slow)
    with ThreadPoolExecutor(2) as pool:
        copying = pool.submit(make, inst, lake, AT)
        assert packing.wait(20)
        writing = pool.submit(Ledger(inst.ledger_dir).append_trial, "run-1", {"tool": "explore", "status": "ok"}, "late = 1\n")
        with pytest.raises(TimeoutError):
            writing.result(0.5)
        go_on.set()
        copy = copying.result(20)
        assert writing.result(20)["id"] == "run-1-t0004"
    folder, _ = unpack(inst, lake, copy.name, tmp_path / "out")
    with read_ledger(folder / "ledger") as ledger:                        # the late call is not in it; the run is still open
        assert len(ledger.trials("run-1")) == 3 and not ledger._git("status", "--porcelain")
        assert ledger.read_run("run-1")["status"] == "open"


@pytest.mark.parametrize("bad", [b"cut", None])
def test_a_broken_upload_does_not_count(inst, store, monkeypatch, bad):
    good = make(inst, store, AT)
    put = store._put

    def breaks(key, data, sha):
        if key.endswith(".tar.gz"):
            if bad is None:
                raise OSError("connection lost")
            size = len(data.read())
            data, sha = (bad + b"\0" * size)[:size], hashlib.sha256((bad + b"\0" * size)[:size]).hexdigest()   # the same size
        put(key, data, sha)

    monkeypatch.setattr(store, "_put", breaks)
    with pytest.raises(ChecksumMismatch if bad else OSError):
        make(inst, store, AT + timedelta(days=1))
    assert own_good(inst, store) == [good] and list(inst.cache_dir.iterdir()) == []
    assert [c.checked for c in copies(store)] == ([True, False] if bad else [True])
    assert tidy(inst, store) == 0                                         # no good copy has followed it yet
    monkeypatch.setattr(store, "_put", put)
    later = make(inst, store, AT + timedelta(days=2))
    assert tidy(inst, store) == bool(bad) and copies(store) == [good, later]


@pytest.mark.parametrize("stays", [False, True])
def test_a_note_that_was_stored_wrong_does_not_count(inst, store, monkeypatch, stays):
    good = make(inst, store, AT)
    put, delete = store._put, store._delete

    def breaks(key, data, sha):
        if key.endswith(".json"):
            data = b"{" + data[1:-3] + b"!!"
            sha = hashlib.sha256(data).hexdigest()
        put(key, data, sha)

    def refuses(key):
        raise OSError("connection lost")

    monkeypatch.setattr(store, "_put", breaks)
    if stays:                                                             # and it cannot be taken away again
        monkeypatch.setattr(store, "_delete", refuses)
    with pytest.raises(ChecksumMismatch):
        make(inst, store, AT + timedelta(days=1))
    assert [c.checked for c in copies(store)] == [True, stays] and own_good(inst, store) == [good]
    monkeypatch.setattr(store, "_put", put)
    monkeypatch.setattr(store, "_delete", delete)
    later = make(inst, store, AT + timedelta(days=2))
    assert tidy(inst, store) == 1 and copies(store) == [good, later]


def test_a_copy_that_changed_in_the_storage_is_not_unpacked(inst, store, tmp_path):
    copy = make(inst, store, AT)
    store.put(copy.packed, store.get(copy.packed)[:-1])
    with pytest.raises(CopyError, match="no longer what was stored"):
        unpack(inst, store, copy.name, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_tidying_keeps_days_months_and_the_newest(research_instance, lake):
    inst = research_instance
    set_copies(inst, keep_daily=3, keep_monthly=2)
    mark = own_mark(inst, create=True)
    other = [f"{FOLDER}/notes.txt", f"{FOLDER}/{mark}-20200101T000000Z.zip", f"{FOLDER}/{mark}-20209999T000000Z.tar.gz",
             f"{FOLDER}/{mark}-20200101T000000Z", f"{FOLDER}/older/{mark}-20200101T000000Z.tar.gz",
             f"{FOLDER}/000000000000-20200101T000000Z.tar.gz", f"{FOLDER}/000000000000-20200101T000000Z.json", "raw/a"]
    for key in other:
        lake.put(key, b"not this instance's")

    def stamps():
        return [f"{c.made:%m-%d %H}" for c in own_good(inst, lake)]

    def put(*times):
        for month, day, hour in times:
            copy = ledger_copies.Copy(mark, datetime(2026, month, day, hour, tzinfo=timezone.utc))
            lake.put(copy.packed, b"packed")
            lake.put(copy.note, b'{"sha256": "", "size": 0, "files": 0}')

    put((1, 5, 1), (1, 31, 1), (1, 31, 13), (2, 1, 1), (2, 27, 1), (3, 2, 1), (3, 2, 13), (3, 9, 1), (3, 10, 1))
    assert tidy(inst, lake) == 5 and stamps() == ["02-27 01", "03-02 13", "03-09 01", "03-10 01"]
    assert tidy(inst, lake) == 0
    set_copies(inst, keep_daily=0, keep_monthly=0)
    assert tidy(inst, lake) == 3 and stamps() == ["03-10 01"] and tidy(inst, lake) == 0
    assert set(other) <= set(lake.list()) and len(lake.list()) == len(other) + 2


def test_two_instances_on_one_storage(inst, store, new_instance):
    second = new_instance("two")
    # a duplicate of the whole folder has the first one's settings, but is not it
    own_mark(inst, create=True)
    (second.config_dir / "copies_mark").write_bytes((inst.config_dir / "copies_mark").read_bytes())
    for i in (inst, second):
        set_copies(i, keep_daily=1, keep_monthly=1)
    theirs = make(second, store, AT)
    mine = [make(inst, store, AT + timedelta(days=d)) for d in (0, 0, 1)]
    assert len({c.name for c in (theirs, *mine)}) == 4                    # the same second twice: no copy is written over
    assert tidy(inst, store) == 2
    assert own_good(inst, store) == mine[-1:] and own_good(second, store) == [theirs]
    n = purge_data(inst, store, ledger_copies=True)
    assert n["copies_removed"] == 1 and n["copies_kept"] == 1 and copies(store) == [theirs]


def test_purge_leaves_the_copies_unless_asked(inst, store):
    copy = make(inst, store, AT)
    store.put("raw/a", b"market data")
    store.put(f"{FOLDER}-of-something-else/a", b"market data")
    n = purge_data(inst, store)
    assert n["lake_objects"] == 2 and n["copies_kept"] == 1 and store.list() == [copy.note, copy.packed]
    assert purge_data(inst, store, ledger_copies=True)["copies_removed"] == 1 and store.list() == []
    assert Ledger(inst.ledger_dir).signals()


@pytest.mark.parametrize("folders", [["ledger", "secrets"], ["ledger", ".env"], ["ledger", "Secrets"], ["ledger", "./secrets"],
                                     ["ledger", "."], ["ledger", ".."], ["ledger", "secrets/"], ["ledger", "cache"], ["ledger", "lake"],
                                     ["ledger", "way-in"], ["ledger", "way-out"], ["ledger", "elsewhere"], ["ledger", "ledger"], ["config"], [], "ledger", ["ledger", 1]])
def test_folders_that_are_refused(research_instance, lake, folders, tmp_path):
    inst = research_instance
    (tmp_path / "not the instance's").mkdir()
    (inst.path / "elsewhere").symlink_to(tmp_path / "not the instance's")
    inst.secrets_dir.mkdir()
    (inst.path / "way-in").symlink_to(inst.secrets_dir)
    (inst.path / "way-out").symlink_to(inst.path)
    set_copies(inst, folders=folders)
    with pytest.raises(ConfigError, match="ledger_copies.folders"):
        make(inst, lake, AT)
    assert lake.list() == []


def test_more_folders_and_the_lake_under_another_name(inst, tmp_path):
    set_copies(inst, folders=["ledger", "config"])
    (inst.config_dir / "link").symlink_to("/etc/hostname")                # a link would not unpack; it is left out
    lake = LocalStorage(inst.path / "elsewhere")
    folder, _ = unpack(inst, lake, make(inst, lake, AT).name, tmp_path / "out")
    assert sorted(p.name for p in folder.iterdir()) == ["config", "ledger"]
    assert (folder / "config" / "storage.yaml").read_bytes() == (inst.config_dir / "storage.yaml").read_bytes()
    assert not (folder / "config" / "link").exists()
    set_copies(inst, folders=["ledger", "elsewhere"])
    with pytest.raises(ConfigError, match="names the lake"):
        make(inst, lake, AT)


@pytest.mark.parametrize("values", [{"keep_daily": -1}, {"keep_monthly": 1.5}, {"keep_daily": True}])
def test_numbers_that_are_refused(research_instance, values):
    set_copies(research_instance, **values)
    with pytest.raises(ConfigError, match="whole number"):
        settings(research_instance)


def test_an_instance_from_before_has_the_defaults(research_instance):
    inst = research_instance
    f = inst.config_dir / "storage.yaml"
    cfg = yaml.safe_load(f.read_text())
    assert cfg.pop("ledger_copies") == ledger_copies.DEFAULTS             # the template says what the engine does without it
    f.write_text(yaml.safe_dump(cfg))
    assert settings(inst) == ledger_copies.DEFAULTS


def test_unpacking_only_into_an_empty_folder_outside_the_instance(inst, lake, tmp_path, monkeypatch):
    name, before = make(inst, lake, AT).name, content(inst.ledger_dir)
    full = tmp_path / "full"
    full.mkdir()
    (full / "note").write_text("mine")
    for target in (full, full / "note", inst.path, inst.ledger_dir, inst.ledger_dir / "new"):
        with pytest.raises(CopyError, match="nothing was unpacked"):
            unpack(inst, lake, name, target)
    assert content(inst.ledger_dir) == before and content(full) == {"note": b"mine"}
    for unknown in ("nothing", "../" + name, name.replace("20260203", "20260204")):
        with pytest.raises((CopyError, OutsideLakeError)):
            unpack(inst, lake, unknown, tmp_path / "out")

    extract = tarfile.TarFile.extractall

    def stops(tar, path, **k):
        extract(tar, path, **k)
        raise OSError("disk full")

    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(tarfile.TarFile, "extractall", stops)
    for target in (empty, tmp_path / "out"):
        with pytest.raises(OSError, match="disk full"):
            unpack(inst, lake, name, target)
    assert list(empty.iterdir()) == [] and not (tmp_path / "out").exists()
    monkeypatch.undo()
    assert unpack(inst, lake, name, empty)[0] == empty


def test_an_unpacking_has_its_folder_to_itself_and_a_copy_leaves_it_alone(inst, lake, tmp_path, monkeypatch):
    name, out = make(inst, lake, AT).name, tmp_path / "out"
    fetching, go_on, get = Event(), Event(), LocalStorage.get_large

    def slow(self, key, path):
        found = get(self, key, path)
        fetching.set()
        assert go_on.wait(20)
        return found

    monkeypatch.setattr(LocalStorage, "get_large", slow)
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(unpack, inst, lake, name, out)
        try:
            assert fetching.wait(20)
            before = content(out)
            with pytest.raises(CopyError, match="nothing was unpacked"):
                unpack(inst, lake, name, out)
            make(inst, lake, AT + timedelta(days=1))
            assert content(out) == before and list(before) == [".unpacking/packed"]
        finally:
            go_on.set()
        assert first.result(20)[0] == out
    assert [p.name for p in out.iterdir()] == ["ledger"] and content(out / "ledger") == content(inst.ledger_dir)


@pytest.mark.parametrize("claimed", [False, True])
def test_a_second_unpacking_that_looked_before_the_first_began(inst, lake, tmp_path, monkeypatch, claimed):
    name, out = make(inst, lake, AT).name, tmp_path / "out"
    read = ledger_copies._read_note

    def first_comes_in(*a):                                               # after the look into the folder, before the claim
        (out / (".unpacking" if claimed else "ledger")).mkdir(parents=True)
        return read(*a)

    monkeypatch.setattr(ledger_copies, "_read_note", first_comes_in)
    with pytest.raises(CopyError, match="nothing was unpacked"):
        unpack(inst, lake, name, out)
    assert [p.name for p in out.iterdir()] == [".unpacking" if claimed else "ledger"]


def test_a_failed_unpacking_removes_only_its_own(inst, lake, tmp_path, monkeypatch):
    set_copies(inst, folders=["ledger", "config"])
    name, out, extract = make(inst, lake, AT).name, tmp_path / "out", tarfile.TarFile.extractall

    def meanwhile(tar, path, **k):
        extract(tar, path, **k)
        (out / "ledger").mkdir()
        (out / "ledger" / "mine").write_text("somebody else's")

    monkeypatch.setattr(tarfile.TarFile, "extractall", meanwhile)
    with pytest.raises(OSError):
        unpack(inst, lake, name, out)
    assert content(out) == {"ledger/mine": b"somebody else's"} and [p.name for p in out.iterdir()] == ["ledger"]


def test_purging_the_copies_waits_for_nobody_and_removes_nothing_beside_a_copy(inst, lake):
    lake.put("raw/a", b"market data")
    copy = make(inst, lake, AT)
    with inst.alone():
        with pytest.raises(CopyError, match="at work for this instance; nothing was removed"):
            purge_data(inst, lake, ledger_copies=True)
        assert lake.list() == [copy.note, copy.packed, "raw/a"]
        assert purge_data(inst, lake)["copies_kept"] == 1                 # the copies are not touched: no need to be alone
    assert purge_data(inst, lake, ledger_copies=True)["copies_removed"] == 1


def test_a_trial_copy_puts_nothing_in_its_source_s_storage(inst, lake):
    (inst.config_dir / "instance.yaml").write_text("kind: research\ntrial_copy_of: /somewhere\n")
    with pytest.raises(ConfigError, match="trial copy"):
        make(inst, lake, AT)


def test_the_commands(inst, tmp_path, capsys):
    I = ["--instance", str(inst.path)]
    assert cli.main(["ledger-copies", "list", *I]) == 0 and "Copies on this machine (local storage), the oldest first: 0" in capsys.readouterr().out
    assert cli.main(["ledger-copies", "make", *I]) == 0
    name, _, rest = capsys.readouterr().out.partition(":")
    assert "on this machine (local storage), read back and checked" in rest
    storage = open_storage(inst)
    storage.put(f"{FOLDER}/000000000000-20200101T000000Z.tar.gz", b"half")
    assert cli.main(["ledger-copies", "list", *I]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "another instance  not checked" in lines[1] and name in lines[2] and "this instance" in lines[2]
    assert cli.main(["ledger-copies", "unpack", *I, name, str(tmp_path / "out")]) == 0
    assert str(tmp_path / "out" / "ledger") in capsys.readouterr().out
    assert cli.main(["ledger-copies", "unpack", *I, name, str(tmp_path / "out")]) == 2
    assert "not an empty folder" in capsys.readouterr().err
    with inst.alone():
        assert cli.main(["ledger-copies", "make", *I]) == 2 and "at work" in capsys.readouterr().err
    assert cli.main(["purge-data", *I]) == 2 and "copies of the ledger stay" in capsys.readouterr().err
    assert cli.main(["purge-data", *I, "--yes"]) == 0 and "Copies of the ledger kept: 2. They hold measurements" in capsys.readouterr().out
    assert cli.main(["purge-data", *I, "--yes", "--ledger-copies"]) == 0
    out = capsys.readouterr().out
    assert "this instance's ledger removed: 1." in out and "other instances' ledgers kept: 1." in out
