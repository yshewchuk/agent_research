"""The sandbox the engine prepares itself (engine/runtimes.py).

As in test_runner_setup.py, a stand-in answers for the machine: nothing is installed, no user is
made, no probe runs, and every folder is pytest's own. The locks, the files and the processes are
real. One test at the end builds and proves a real runtime in a temporary folder; it needs root.
"""
import ast
import fcntl
import json
import multiprocessing
import os
import pwd
import re
import shutil
import signal
import stat
import tempfile
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest
import yaml

import engine.instance
from engine import daily, paper, runner_setup, runs, runtimes
from engine.agents import bench, trial
from engine.cli import main
from engine.config import Instance
from engine.instance import TEMPLATES, init_instance
from engine.runner import (ENGINE_SIDE, REPO_ROOT, JobData, Runner, RunnerConfig, RunnerError, NotReady, runner_for)
from engine.runner_setup import SetupError, blocked_for_others, setup_runner
from engine.sandbox import lockdown
from engine.storage import open_storage
from engine.tools import call_tool
from engine.tools.redaction import Scrubber
from tests.agentkit import MODEL, make_instance
from tests.stores import set_config
from tests.test_runner_setup import FakeSystem
from tests.synth import two_fund_market

fork = multiprocessing.get_context("fork")
SITE = "venv/lib/python3.14/site-packages"


class Machine(FakeSystem):
    """The stand-in for the machine, with what a runtime's proof asks of it."""

    root_uid = os.getuid()               # whoever runs the tests owns what they make

    def __init__(self, notes: Path):
        super().__init__(users={"research-runner": (990, 990)})
        self.notes = notes
        self.proofs: list[RunnerConfig] = []
        self.kernel_now = {"release": "6.1", "support": {"ok": True, "landlock_abi": 6}}
        self.python_now = "3.14.1 (main)"
        self.escapes: str | None = None              # what a probe that got through is called
        self.while_proving = lambda config: None

    # who was given a folder, noted by its inode, since a runtime is renamed when it is finished, and in
    # files, since other processes ask too
    def chown(self, path, uid, gid):
        (self.notes / str(os.stat(path).st_ino)).write_text(json.dumps([uid, gid]))

    def owner(self, path):
        note = self.notes / str(os.stat(path).st_ino)
        return tuple(json.loads(note.read_text())) if note.exists() else (12345, 12345)

    def kernel(self):
        return dict(self.kernel_now)

    def interpreter(self, python):
        return {"path": python, "real": python, "version": self.python_now}

    def prove(self, runner):
        self.proofs.append(runner.config)
        self.while_proving(runner.config)
        probes = [{"name": "read", "what": "read a system file", "blocked": self.escapes is None,
                   "how": self.escapes or "refused: PermissionError"}]
        return {"probes": probes, "ok": self.escapes is None}


@pytest.fixture(autouse=True)
def fresh_process(monkeypatch):
    """Each test starts like a new process: it holds no runtime yet."""
    monkeypatch.setattr(runtimes, "_HELD", {})
    monkeypatch.setattr(runtimes, "_READ", {})
    yield
    let_go()


@pytest.fixture
def machine(monkeypatch, tmp_path_factory):
    m = Machine(tmp_path_factory.mktemp("owners"))
    monkeypatch.setattr(runtimes, "SYSTEM", m)
    return m


@pytest.fixture
def root(tmp_path):
    return tmp_path / "runtimes"


def settings(root, **changes) -> dict:
    automatic = {"root": str(root), **changes.pop("automatic", {})}
    return {"runtime_dir": "auto", "user": "research-runner", "automatic": automatic, **changes}


def config(root, **changes) -> RunnerConfig:
    return RunnerConfig.from_mapping(settings(root, **changes), root / "unused")


def finished(root) -> list[str]:
    return sorted(p.name for p in root.iterdir() if re.fullmatch(runtimes.NAME, p.name))


def unfinished(root) -> list[str]:
    return sorted(p.name for p in root.iterdir() if p.name.startswith("unfinished-"))


def new_code(monkeypatch, tmp_path, text="# another version\n") -> None:
    """What a process sees that starts after a sandbox file was changed."""
    copy = Path(tempfile.mkdtemp(dir=tmp_path)) / "sandbox"
    shutil.copytree(REPO_ROOT / "engine" / "sandbox", copy)
    with open(copy / "ta.py", "a") as fh:
        fh.write(text)
    monkeypatch.setattr(runner_setup, "SANDBOX_SOURCE", copy)
    from engine.runner import _contents
    monkeypatch.setattr(runtimes, "SANDBOX_FILES", _contents(*copy.glob("*.py")))


def let_go() -> None:
    """End this process's use of every runtime, as its end would."""
    while runtimes._HELD:
        os.close(runtimes._HELD.popitem()[1])


def snapshot(folder: Path) -> dict:
    return {str(p.relative_to(folder)): (p.lstat().st_mode, p.lstat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
            for p in folder.rglob("*")}


# ---------- one folder for each version ----------

def test_the_same_code_twice_builds_once(root, machine, capsys):
    first = runtimes.resolve(config(root))
    name, = finished(root)
    assert first.runtime_dir == root / name and first.jobs_dir == root / name / "jobs" and first.user == "research-runner"
    assert len(machine.proofs) == 1 and "Preparing the sandbox" in capsys.readouterr().err
    before, commands = snapshot(root / name), len(machine.commands)

    assert runtimes.resolve(config(root)) == first
    let_go()
    assert runtimes.resolve(config(root)) == first
    assert len(machine.proofs) == 1 and len(machine.commands) == commands        # nothing built, nothing proven again
    out = capsys.readouterr()
    assert snapshot(root / name) == before and out.err == out.out == ""

    marker = json.loads((root / name / "runtime.json").read_text())
    assert marker["name"] == name and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", marker["proven"])
    assert marker["holds"]["sandbox"] == {f.name: runtimes.hashlib.sha256(f.read_bytes()).hexdigest()
                                          for f in (REPO_ROOT / "engine" / "sandbox").glob("*.py")}
    assert stat.S_IMODE((root / "locks").stat().st_mode) == stat.S_IMODE((root / "runs").stat().st_mode) == 0o700


def test_a_changed_sandbox_file_builds_a_new_one_and_leaves_the_old(root, machine, monkeypatch, tmp_path):
    old = runtimes.resolve(config(root)).runtime_dir
    before = snapshot(old)
    new_code(monkeypatch, tmp_path)
    new = runtimes.resolve(config(root)).runtime_dir
    assert new != old and finished(root) == sorted([old.name, new.name]) and len(machine.proofs) == 2
    assert snapshot(old) == before
    assert (new / SITE / "research_sandbox" / "ta.py").read_text().endswith("# another version\n")


@pytest.mark.parametrize("what", ["python", "packages", "copied", "layout"])
def test_whatever_else_shapes_a_runtime_builds_a_new_one(root, machine, monkeypatch, what):
    first = runtimes.resolve(config(root)).runtime_dir.name
    settings = {}
    if what == "python":
        machine.python_now = "3.14.2 (main)"
    elif what == "packages":
        pinned = dict(runtimes._pinned(), tzdata=[("1999.1", [])])
        monkeypatch.setattr(runtimes, "_pinned", lambda: pinned)
        monkeypatch.setattr(runner_setup, "runtime_packages", lambda lock: pinned)
        machine.installed["tzdata"] = "1999.1"
    elif what == "copied":
        monkeypatch.setattr(runner_setup, "_copy_from_engine", lambda names, site: [])
        machine.installed = {n: v for n in runtimes._pinned() if (v := runtimes._engine_version(n))}
        monkeypatch.setattr(runner_setup.sys, "version_info", (3, 14, 0))
        settings = {"automatic": {"copy_from_engine": True}}
    else:
        monkeypatch.setattr(runtimes, "LAYOUT", 2)
    second = runtimes.resolve(config(root, **settings)).runtime_dir.name
    assert second[:16] != first[:16] and second[17:] == first[17:] and finished(root) == sorted([first, second])


@pytest.mark.parametrize("what", ["kernel", "lockdown", "user id", "limits", "jobs folder", "engine"])
def test_what_the_probes_depend_on_leads_to_a_new_proof(root, machine, monkeypatch, tmp_path, what):
    first = runtimes.resolve(config(root)).runtime_dir.name
    settings = {}
    if what == "kernel":
        machine.kernel_now["release"] = "6.2"
    elif what == "lockdown":
        machine.kernel_now["support"] = {"ok": True, "landlock_abi": 3}
    elif what == "user id":
        machine.users["research-runner"] = (991, 990)
    elif what == "limits":
        settings = {"limits": {"memory_mb": 2048}}
    elif what == "jobs folder":
        settings = {"jobs_dir": str(tmp_path / "jobs")}
    else:
        monkeypatch.setattr(runtimes, "ENGINE_SIDE", dict(ENGINE_SIDE, **{"runner.py": "0" * 64}))
    second = runtimes.resolve(config(root, **settings))
    assert second.runtime_dir.name[:16] == first[:16] and second.runtime_dir.name[17:] != first[17:]
    assert len(machine.proofs) == 2 and machine.proofs[1].limits == second.limits


def test_what_changes_no_result_of_a_probe_leads_to_nothing(root, machine):
    first = runtimes.resolve(config(root))
    again = runtimes.resolve(config(root, parallel_simulations=9, automatic={"remove_after_days": 3}))
    assert again.runtime_dir == first.runtime_dir and again.parallel == 9 and len(machine.proofs) == 1


@pytest.mark.parametrize("umask", [0o000, 0o002, 0o077])
def test_the_callers_umask_does_not_reach_a_runtime(tmp_path, machine, umask):
    os.chmod(tmp_path, 0o755)
    before = os.umask(umask)
    try:
        folder = runtimes.resolve(config(tmp_path / "new" / "runtimes")).runtime_dir
        let_go()
        assert runtimes.resolve(config(tmp_path / "new" / "runtimes")).runtime_dir == folder
        assert os.umask(umask) == umask
    finally:
        os.umask(before)
    assert all(stat.S_IMODE(p.lstat().st_mode) == 0o755 for p in (tmp_path / "new", tmp_path / "new" / "runtimes", folder))


# ---------- never a half-made or unproven one ----------

def test_it_is_proven_under_another_name_and_only_then_put_in_place(root, machine):
    seen = []

    def look(config):
        seen.append((config.runtime_dir.name, finished(root), json.loads((config.runtime_dir / "runtime.json").read_text())["proven"]))
        assert (config.runtime_dir / SITE / "research_sandbox" / "child.py").is_file()
        assert config.jobs_dir == config.runtime_dir / "jobs"

    machine.while_proving = look
    name = runtimes.resolve(config(root)).runtime_dir.name
    (probed, there, proven), = seen
    assert probed.startswith(f"unfinished-{name}-") and there == [] and proven is None
    assert unfinished(root) == []


def test_a_probe_that_gets_through_leaves_nothing_usable(root, machine):
    machine.escapes = "THE ATTEMPT SUCCEEDED"
    for attempt in (1, 2):
        with pytest.raises(NotReady, match="read a system file: THE ATTEMPT SUCCEEDED") as e:
            runtimes.resolve(config(root))
        assert "nothing was started" in str(e.value) and "must not be run" in str(e.value)
        assert finished(root) == unfinished(root) == [] and len(machine.proofs) == attempt
    machine.escapes = None
    assert runtimes.resolve(config(root)).runtime_dir.is_dir()


def test_probes_that_cannot_run_leave_nothing_usable(root, machine):
    def fail(config):
        raise RunnerError("a harmless job did not run")

    machine.while_proving = fail
    with pytest.raises(NotReady, match="a harmless job did not run"):
        runtimes.resolve(config(root))
    assert finished(root) == unfinished(root) == []


def test_what_is_recorded_is_what_was_proven(root, machine):
    machine.while_proving = lambda config: (config.runtime_dir / SITE / "research_sandbox" / "ta.py").write_text("# swapped\n")
    with pytest.raises(NotReady, match="changed while it was being proven"):
        runtimes.resolve(config(root))
    assert finished(root) == unfinished(root) == []


def test_a_checkout_that_changed_after_the_process_started_is_not_built(root, machine, monkeypatch, tmp_path):
    loaded = runtimes.SANDBOX_FILES
    new_code(monkeypatch, tmp_path)
    monkeypatch.setattr(runtimes, "SANDBOX_FILES", loaded)
    with pytest.raises(NotReady, match="engine/sandbox was changed after this command started"):
        runtimes.resolve(config(root))
    assert finished(root) == unfinished(root) == [] and machine.proofs == []


def test_a_crash_halfway_frees_the_lock_and_its_folder_is_never_used(root, machine):
    machine.while_proving = lambda config: os.kill(os.getpid(), signal.SIGKILL)
    child = fork.Process(target=runtimes.resolve, args=(config(root),))
    child.start()
    child.join(30)
    assert child.exitcode == -signal.SIGKILL
    left, = unfinished(root)
    assert finished(root) == []

    machine.while_proving = lambda config: None
    name = runtimes.resolve(config(root)).runtime_dir.name          # no wait for a dead holder
    assert left.startswith(f"unfinished-{name}-") and finished(root) == [name] and unfinished(root) == []


@pytest.mark.parametrize("copy", [False, True])
def test_a_build_without_a_network_says_what_to_do(root, machine, monkeypatch, copy):
    run = machine.run

    def offline(cmd):
        if "install" in cmd:
            raise SetupError("`/fake/bin/uv pip install --python ...` failed: could not resolve host")
        return run(cmd)

    machine.run = offline
    if copy:
        monkeypatch.setattr(runner_setup, "_copy_from_engine", lambda names, site: [])
        monkeypatch.setattr(runner_setup.sys, "version_info", (3, 14, 0))
        with pytest.raises(NotReady, match="numpy and pandas are not in the runtime"):       # nothing to copy
            runtimes.resolve(config(root, automatic={"copy_from_engine": True}))
    else:
        with pytest.raises(NotReady, match="could not resolve host.*copy_from_engine: true"):
            runtimes.resolve(config(root))
    assert finished(root) == unfinished(root) == []


# ---------- what is used is what was proven ----------

def _change(path):
    path.write_text(path.read_text() + "\n")


@pytest.mark.parametrize("where, how, said", [
    (f"{SITE}/research_sandbox/lockdown.py", _change, "lockdown.py"),
    (f"{SITE}/research_sandbox/extra.py", lambda p: p.write_text("x = 1\n"), "extra.py"),
    (f"{SITE}/research_sandbox/ta.py", Path.unlink, "ta.py"),
    ("requirements.txt", _change, "requirements.txt"),
    ("venv/bin/python", lambda p: (p.unlink(), p.symlink_to("/bin/true")), "venv/bin/python"),
    (f"{SITE}/research_sandbox/market.py", lambda p: p.chmod(0o666), "market.py can be written by other users"),
    (f"{SITE}", lambda p: p.chmod(0o777), "can be written by other users"),
    ("runtime.json", lambda p: p.write_text("{}"), "no usable runtime.json"),
    ("runtime.json", Path.unlink, "no usable runtime.json"),
    ("runtime.json", lambda p: p.write_text(json.dumps(dict(json.loads(p.read_text()), proven=None))), "no usable runtime.json"),
    ("jobs", lambda p: p.chmod(0o777), "jobs folder"),
])
def test_a_file_changed_after_the_proof_is_refused_and_not_repaired(root, machine, where, how, said):
    folder = runtimes.resolve(config(root)).runtime_dir
    how(folder / where)
    after = snapshot(folder)
    for _again in range(2):
        with pytest.raises(NotReady) as e:
            runtimes.resolve(config(root))
        assert said in str(e.value) and "Nothing was started" in str(e.value)
        let_go()
    assert snapshot(folder) == after and len(machine.proofs) == 1 and finished(root) == [folder.name]


def test_a_runtime_or_a_root_folder_of_another_owner_is_refused(root, machine):
    folder = runtimes.resolve(config(root)).runtime_dir
    machine.root_uid = os.getuid() + 1
    with pytest.raises(NotReady, match="does not belong to root|not root's alone"):
        runtimes._marker(folder, machine)
    with pytest.raises(NotReady):
        runtimes.resolve(config(root))
    machine.root_uid = os.getuid()
    os.chmod(root, 0o777)
    with pytest.raises(NotReady, match="can be written by other users"):
        runtimes.resolve(config(root))


def test_the_root_folder_must_be_out_of_other_users_reach(tmp_path, machine):
    open_to_all = tmp_path / "shared"
    open_to_all.mkdir()
    os.chmod(open_to_all, 0o777)
    with pytest.raises(NotReady, match="not root's alone"):
        runtimes.resolve(config(open_to_all / "runtimes"))
    assert list(open_to_all.iterdir()) == []
    with pytest.raises(NotReady, match="outside the repository"):
        runtimes.resolve(config(REPO_ROOT / "runtimes"))
    assert not (REPO_ROOT / "runtimes").exists() and machine.commands == []


# ---------- many starts at once ----------

def _start(configs, barrier, answers, done):
    let_go()
    barrier.wait(30)
    answers.put([str(runtimes.resolve(c).runtime_dir) for c in configs])
    done.wait(60)                                  # and it lives on, as a benchmark does, with what it holds


def test_starts_at_the_same_time_build_once_and_none_waits_for_another_to_end(root, machine, tmp_path):
    """Four processes that need the same two versions, two of them in the other order. Each keeps what
    it uses until all have started."""
    log = tmp_path / "proofs"

    def slowly(config):
        with open(log, "a") as fh:
            fh.write("one\n")
        time.sleep(0.2)

    machine.while_proving = slowly
    for round_ in range(5):
        here = root / str(round_)
        two = [config(here), config(here, limits={"memory_mb": 2048})]
        barrier, answers, done = fork.Barrier(4), fork.Queue(), fork.Event()
        workers = [fork.Process(target=_start, args=(two[::-1] if i % 2 else two, barrier, answers, done)) for i in range(4)]
        try:
            for w in workers:
                w.start()
            folders = [answers.get(timeout=20) for _ in workers]
        finally:
            done.set()
            for w in workers:
                w.join(5)
                w.kill()
        assert {f for got in folders for f in got} == {str(here / n) for n in finished(here)} and len(finished(here)) == 2
        assert log.read_text() == "one\n" * 2 * (round_ + 1)


def _late(cfg, looked, go, answers):
    """A start that finds no runtime, and comes to the lock only after another process has built it."""
    let_go()
    alone = runtimes._alone

    def after_the_other(*lock):
        looked.set()
        go.wait(30)
        return alone(*lock)

    runtimes._alone = after_the_other
    answers.put(str(runtimes.resolve(cfg).runtime_dir))


def test_a_start_does_not_wait_until_the_process_that_built_its_runtime_ends(root, machine):
    looked, go, answers = fork.Event(), fork.Event(), fork.Queue()
    late = fork.Process(target=_late, args=(config(root), looked, go, answers))
    late.start()
    try:
        assert looked.wait(30)
        folder = runtimes.resolve(config(root)).runtime_dir          # this process keeps it, as a benchmark does
        go.set()
        assert answers.get(timeout=20) == str(folder) and len(machine.proofs) == 1
    finally:
        late.join(5)
        late.kill()


def test_threads_that_start_at_the_same_time_build_once_and_none_waits_for_ever(root, machine):
    before = os.umask(0o027)
    try:
        for round_ in range(30):
            here, barrier, answers = root / str(round_), threading.Barrier(4), []

            def start(cfg):
                barrier.wait(30)
                answers.append(runtimes.resolve(cfg).runtime_dir)

            workers = [threading.Thread(target=start, args=(config(here),), daemon=True) for _ in range(4)]
            for w in workers:
                w.start()
            until = time.monotonic() + 20
            for w in workers:
                w.join(max(0.0, until - time.monotonic()))
            stuck = sum(w.is_alive() for w in workers)
            assert not stuck, f"round {round_}: {stuck} of 4 threads wait for ever"
            assert answers == [here / n for n in finished(here)] * 4 and len(machine.proofs) == round_ + 1
        assert os.umask(0o027) == 0o027                       # threads that take turns put it back in order
    finally:
        os.umask(before)


def test_a_runtime_deleted_by_hand_while_in_use_is_built_again_without_waiting(root, machine):
    folder = runtimes.resolve(config(root)).runtime_dir
    ready, done, answers = fork.Event(), fork.Event(), fork.Queue()
    user = fork.Process(target=_use, args=(config(root), ready, done))
    user.start()
    try:
        assert ready.wait(30)
        shutil.rmtree(folder)
        other = fork.Process(target=_start, args=([config(root)], fork.Barrier(1), answers, done))
        other.start()
        assert answers.get(timeout=20) == [str(folder)] and folder.is_dir()
        assert runtimes.resolve(config(root)).runtime_dir == folder           # and by this one, which held it before
    finally:
        done.set()
        for w in (user, other):
            w.join(5)
            w.kill()


# ---------- rights ----------

def test_without_root_it_refuses_with_the_command_to_run(root, machine, monkeypatch):
    monkeypatch.setattr(runtimes.sys, "orig_argv", ["python3", "/x/bin/research", "run", "start", "--assignment", "my file"])
    monkeypatch.setenv("RESEARCH_INSTANCE", "/some/instance")
    machine.root = False
    with pytest.raises(NotReady) as e:
        runtimes.resolve(config(root))
    assert (f"sudo env \"PATH=$PATH\" RESEARCH_INSTANCE=/some/instance {runtimes.sys.executable} /x/bin/research run start "
            "--assignment 'my file'") in str(e.value)
    assert not root.exists() and machine.commands == []


def test_instances_without_a_runtime_are_left_alone(tmp_path, machine):
    machine.root = False
    plain = RunnerConfig.from_mapping({"runtime_dir": "", "user": ""}, tmp_path / "jobs")
    assert runtimes.resolve(plain) is plain and runtimes.resolve(plain, {"id": "run-1"}) is plain
    assert list(tmp_path.iterdir()) == []


# ---------- a folder installed by hand ----------

@pytest.fixture
def installed(tmp_path, machine):
    folder = tmp_path / "by-hand"
    setup_runner(folder, "research-runner", system=machine, say=lambda _line: None)
    for name, version in machine.installed.items():
        (folder / SITE / f"{name.replace('-', '_')}-{version}.dist-info").mkdir()
    return folder, RunnerConfig.from_mapping({"runtime_dir": str(folder), "user": "research-runner"}, tmp_path / "unused")


def test_a_folder_installed_by_hand_that_fits_is_used_as_it_is(installed, machine):
    folder, cfg = installed
    before, commands = snapshot(folder), len(machine.commands)
    assert runtimes.resolve(cfg) is cfg
    assert snapshot(folder) == before and len(machine.commands) == commands and machine.proofs == []


@pytest.mark.parametrize("how, said", [
    (lambda site: _change(site / "research_sandbox" / "study.py"), "study.py is another version"),
    (lambda site: (site / "research_sandbox" / "later.py").unlink(), "later.py is missing"),
    (lambda site: (site / "research_sandbox" / "old.py").write_text(""), "old.py is not in engine/sandbox"),
    (lambda site: next(site.glob("numpy-*")).rename(site / "numpy-1.0.dist-info"), "numpy is 1.0, not "),
    (lambda site: next(site.glob("pandas-*")).rmdir(), "pandas is missing, not "),
])
def test_a_folder_installed_by_hand_that_does_not_fit_is_refused(installed, machine, how, said):
    folder, cfg = installed
    how(folder / SITE)
    before, commands = snapshot(folder), len(machine.commands)
    with pytest.raises(NotReady) as e:
        runtimes.resolve(cfg)
    text = str(e.value)
    assert said in text and "Nothing was started" in text
    assert f"research setup-runner --dir {folder} --user research-runner" in text and "runtime_dir: auto" in text
    assert snapshot(folder) == before and len(machine.commands) == commands        # never built, never repaired


def test_a_folder_installed_by_hand_must_be_roots_alone(installed, machine):
    folder, cfg = installed
    (folder / SITE / "numpy-anything.so").write_text("")
    os.chmod(folder / SITE / "numpy-anything.so", 0o666)
    with pytest.raises(NotReady, match="numpy-anything.so can be written by other users.*setup-runner.*runtime_dir: auto"):
        runtimes.resolve(cfg)
    os.chmod(folder / SITE / "numpy-anything.so", 0o644)
    runtimes.resolve(cfg)
    os.chmod(folder, 0o777)
    with pytest.raises(NotReady, match="by-hand can be written by other users"):
        runtimes.resolve(cfg)
    os.chmod(folder, 0o755)
    with pytest.raises(NotReady, match="no runtime at .*setup-runner"):
        runtimes.resolve(replace(cfg, runtime_dir=folder / "absent"))


# ---------- a run keeps its own ----------

@pytest.fixture
def inst(tmp_path, root):
    inst = make_instance(tmp_path / "inst")
    set_config(inst, "runner", **settings(root))
    return inst


def test_a_run_keeps_its_runtime_and_limits_to_its_end(inst, root, machine, monkeypatch, tmp_path):
    record = runs.start_run(inst, open_storage(inst), "finder", "disguised")
    first = Path(record["runtime"])
    assert finished(root) == [first.name]
    note, = (root / "runs").iterdir()
    assert json.loads(note.read_text()) == {"runtime": first.name, "instance": str(inst.path), "run": record["id"]}

    # the code and the settings change while the run is open: another run gets a new sandbox, this one does not
    new_code(monkeypatch, tmp_path)
    set_config(inst, "runner", limits={"memory_mb": 4096})
    other = runs.start_run(inst, open_storage(inst), "finder", "disguised")
    assert other["runtime"] != record["runtime"] and len(machine.proofs) == 2
    mine, theirs = (runs.open_run(inst, r["id"]).runner.config for r in (record, other))
    assert mine.runtime_dir == first and mine.jobs_dir == first / "jobs" and mine.limits.memory_mb == 1024
    assert str(theirs.runtime_dir) == other["runtime"] and theirs.limits.memory_mb == 4096
    set_config(inst, "runner", runtime_dir="", user="")
    kept = runs.open_run(inst, record["id"]).runner.config
    assert kept.runtime_dir == first and kept.user == "research-runner"

    (first / "jobs" / f"job-{record['id']}-left").mkdir()
    runs.end_run(inst, record["id"])
    assert not list((first / "jobs").iterdir()) and [n.stem for n in (root / "runs").iterdir()] == [other["id"]]


def test_a_tool_call_never_builds_and_refuses_what_no_longer_holds(inst, root, machine, monkeypatch, tmp_path):
    record = runs.start_run(inst, open_storage(inst), "finder", "disguised")
    monkeypatch.setattr(runtimes, "_build", lambda *a: pytest.fail("a tool call built a sandbox"))
    new_code(monkeypatch, tmp_path)
    call = {"code": "def explore(data):\n    return pd.DataFrame({'x': [1]})\n"}

    machine.kernel_now["release"] = "6.2"
    doc = call_tool(inst, record["id"], "explore", call)
    assert doc["error"]["type"] == "RunnerError" and "kernel changed" in doc["error"]["message"] and doc["trials"] == 0
    machine.kernel_now["release"] = "6.1"
    let_go()
    shutil.rmtree(record["runtime"])
    assert "is gone" in call_tool(inst, record["id"], "explore", call)["error"]["message"]

    # a run from before the automatic mode was set has none to keep
    ledger = runs.Ledger(inst.ledger_dir)
    ledger.update_run(record["id"], "as if started earlier", runtime=None)
    assert "started before" in call_tool(inst, record["id"], "explore", call)["error"]["message"]


def _same_size_and_time(path):
    before, text = path.stat(), path.read_bytes()
    path.write_bytes(text[:-1] + b" ")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert (path.stat().st_size, path.stat().st_mtime_ns) == (before.st_size, before.st_mtime_ns)


def _put_in_its_place(path):
    shutil.copy2(path, path.with_name("other"))
    _same_size_and_time(path.with_name("other"))
    os.replace(path.with_name("other"), path)


@pytest.fixture
def opened(inst, root, machine, monkeypatch):
    """An open run whose runtime this process has read in full. Returns (open its tools again, its folder, the readings)."""
    record = runs.start_run(inst, open_storage(inst), "finder", "disguised")
    monkeypatch.setattr(runtimes, "SETTLED", 0.0)
    time.sleep(0.05)                            # the clock behind a file's times is coarser than `time.time`
    readings, read = [], runtimes._files
    monkeypatch.setattr(runtimes, "_files", lambda *a: readings.append(1) or read(*a))
    assert runs.open_run(inst, record["id"]).runner and len(readings) == 1
    return lambda: runs.open_run(inst, record["id"]).runner, Path(record["runtime"]), readings


def test_later_calls_of_a_process_read_the_files_only_when_something_changed(opened, inst, root):
    again, folder, readings = opened
    (folder / "jobs" / "job-x").mkdir()          # every simulation makes one
    for _call in range(3):
        assert again().config.runtime_dir == folder
    assert len(readings) == 1
    path = folder / SITE / "research_sandbox" / "ta.py"
    os.utime(path)                               # touched, and still what was proven
    again()
    assert len(readings) == 2
    runtimes._READ.clear()                       # another process
    time.sleep(0.05)
    again()
    again()
    assert len(readings) == 3
    runtimes.resolve(config(root))               # one that prepares a runtime always reads
    runtimes.resolve(config(root))
    assert len(readings) == 5


@pytest.mark.parametrize("where, how, said", [
    (f"{SITE}/research_sandbox/lockdown.py", _same_size_and_time, "lockdown.py"),
    (f"{SITE}/research_sandbox/lockdown.py", _put_in_its_place, "lockdown.py"),
    (f"{SITE}/research_sandbox/extra.py", lambda p: p.write_text("x = 1\n"), "extra.py"),
    (f"{SITE}/research_sandbox/ta.py", Path.unlink, "ta.py"),
    ("venv/bin/python", lambda p: (p.unlink(), p.symlink_to("/bin/true")), "venv/bin/python"),
    (f"{SITE}/research_sandbox/market.py", lambda p: p.chmod(0o666), "market.py can be written by other users"),
    (f"{SITE}/research_sandbox/market.py", lambda p: p.chmod(0o600), "market.py"),
    (f"{SITE}", lambda p: p.chmod(0o777), "can be written by other users"),
    ("runtime.json", Path.unlink, "no usable runtime.json"),
    ("jobs", lambda p: p.chmod(0o777), "jobs folder"),
])
def test_a_change_between_two_calls_of_a_process_is_refused(opened, where, how, said):
    again, folder, _readings = opened
    again()
    how(folder / where)
    for _call in range(2):
        with pytest.raises(NotReady) as e:
            again()
        assert said in str(e.value) and "Nothing was started" in str(e.value)


def test_a_reading_too_close_to_a_change_or_with_one_during_it_is_not_relied_on(opened, monkeypatch):
    again, folder, readings = opened
    path = folder / SITE / "research_sandbox" / "ta.py"
    monkeypatch.setattr(runtimes, "SETTLED", 60.0)
    os.utime(path)
    again()
    again()
    assert len(readings) == 3                    # changed a moment ago: each call reads
    monkeypatch.setattr(runtimes, "SETTLED", 0.0)
    counted = runtimes._files

    def changed_meanwhile(*args):
        found = counted(*args)
        os.utime(path)
        return found

    time.sleep(0.05)
    monkeypatch.setattr(runtimes, "_files", changed_meanwhile)
    again()
    assert not runtimes._READ and len(readings) == 4


@pytest.mark.parametrize("mode", ["auto", ""])
@pytest.mark.parametrize("later", ["", "elsewhere"])
def test_a_runs_leftover_jobs_go_wherever_the_setting_points_at_its_end(inst, root, machine, tmp_path, mode, later):
    if not mode:
        set_config(inst, "runner", runtime_dir="", user="")
    first, second = tmp_path / "first", tmp_path / "elsewhere"
    set_config(inst, "runner", jobs_dir=str(first))
    record = runs.start_run(inst, open_storage(inst), "finder", "disguised")
    set_config(inst, "runner", jobs_dir=str(second) if later else "")
    for folder in (first, second):
        for job in (f"job-{record['id']}-left", "job-of-another-run"):
            (folder / job).mkdir(parents=True)
    runs.end_run(inst, record["id"])
    assert [p.name for p in first.iterdir()] == ["job-of-another-run"]
    assert (second / "job-of-another-run").is_dir() and (second / f"job-{record['id']}-left").exists() == (not later)


def test_a_run_that_cannot_start_keeps_nothing(inst, root, machine, monkeypatch):
    monkeypatch.setattr(runs.Ledger, "write_run", lambda *a: (_ for _ in ()).throw(runs.RunError("disk full")))
    with pytest.raises(runs.RunError, match="disk full"):
        runs.start_run(inst, open_storage(inst), "finder", "disguised")
    assert list((root / "runs").iterdir()) == [] and not list(inst.cache_dir.glob("workingcopy-*"))


def test_no_reply_to_an_agent_shows_where_the_runtimes_are(inst, root):
    assert Scrubber(inst).text(f"see {root}/0123/venv/x.py") == "see [hidden]"


# ---------- clean-up ----------

def _age(root, name, days):
    then = time.time() - days * 86400
    os.utime(root / "locks" / name, (then, then))


def _use(cfg, ready, done):
    let_go()
    runtimes.resolve(cfg)
    ready.set()
    done.wait(60)


def test_cleanup_removes_only_what_nothing_uses(inst, root, machine, monkeypatch, tmp_path, capsys):
    """Five older versions: unused for long, used lately, in use by another process, kept by an open run, kept by
    a run that has ended. Then what is not the engine's: a folder without its marker, a link."""
    names = {}
    for i, what in enumerate(["unused", "recent", "in use", "open run", "ended run"]):
        new_code(monkeypatch, tmp_path, f"# {i}\n")
        if what.endswith("run"):
            record = runs.start_run(inst, open_storage(inst), "finder", "disguised")
            names[what] = Path(record["runtime"]).name
            if what == "ended run":
                note = (root / "runs" / f"{record['id']}.json").read_text()
                runs.end_run(inst, record["id"])
                (root / "runs" / f"{record['id']}.json").write_text(note)       # as if its end had not been noted
        else:
            names[what] = runtimes.resolve(config(root)).runtime_dir.name
        if what == "in use":
            ready, done = fork.Event(), fork.Event()
            user = fork.Process(target=_use, args=(config(root), ready, done))
            user.start()
            assert ready.wait(30)
    let_go()
    for what, name in names.items():
        _age(root, name, 13 if what == "recent" else 15)
    precious = tmp_path / "precious"
    precious.mkdir()
    (precious / "file").write_text("x")
    foreign, link = "0" * 16 + "-" + "0" * 8, "1" * 16 + "-" + "1" * 8
    (root / foreign).mkdir()
    (root / foreign / "file").write_text("x")
    (root / link).symlink_to(precious)
    (root / "notes.txt").write_text("x")
    for name in (foreign, link):
        os.close(runtimes._open_lock(root, name))
        _age(root, name, 100)
    dead = root / f"unfinished-{names['unused']}-abc"
    dead.mkdir()
    (dead / "runtime.json").write_text(json.dumps({"made_by": runtimes.MADE_BY}))
    (dead / "elsewhere").symlink_to(precious)
    building = root / ("unfinished-" + "2" * 16 + "-" + "2" * 8 + "-abc")           # by a process at work on it
    building.mkdir()
    (building / "runtime.json").write_text(json.dumps({"made_by": runtimes.MADE_BY}))
    lock = runtimes._open_lock(root, "2" * 16 + "-" + "2" * 8 + ".build")
    fcntl.flock(lock, fcntl.LOCK_EX)
    not_ours = root / f"unfinished-{names['unused']}-xyz"
    not_ours.mkdir()
    (not_ours / "file").write_text("x")

    capsys.readouterr()
    new_code(monkeypatch, tmp_path, "# the newest\n")
    current = runtimes.resolve(config(root)).runtime_dir.name
    said = capsys.readouterr().err
    try:
        assert finished(root) == sorted([names["recent"], names["in use"], names["open run"], current, foreign, link])
        assert not dead.exists() and building.is_dir() and not_ours.is_dir() and (precious / "file").is_file() and (root / "notes.txt").is_file()
        removed = re.findall(r"Removed the sandbox (\S+),", said)
        assert sorted(removed) == sorted(str(root / names[n]) for n in ("unused", "ended run"))
        assert said.count("was left where it is") == 3                         # the two folders and the link
    finally:
        done.set()
        user.join(30)
        os.close(lock)
    # and once that process has ended
    new_code(monkeypatch, tmp_path, "# newer still\n")
    _age(root, names["in use"], 15)
    runtimes.resolve(config(root))
    assert names["in use"] not in finished(root) and names["open run"] in finished(root)


def test_a_process_keeps_what_it_uses_however_long_it_runs(root, machine, monkeypatch, tmp_path):
    first = runtimes.resolve(config(root)).runtime_dir.name            # a benchmark, say
    _age(root, first, 100)
    new_code(monkeypatch, tmp_path)
    second = runtimes.resolve(config(root)).runtime_dir.name
    assert finished(root) == sorted([first, second])


# ---------- every way in ----------

def test_the_engine_opens_a_runner_in_one_place():
    """Whatever runs submitted code gets its runner from `runner_for`. Nothing else makes one, but for the
    proof of a new runtime."""
    made, opened = {}, set()
    for f in (REPO_ROOT / "engine").rglob("*.py"):
        name = str(f.relative_to(REPO_ROOT / "engine"))
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.Call):
                called = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", None)
                if called == "Runner":
                    made[name] = made.get(name, 0) + 1
                elif called == "runner_for":
                    opened.add(name)
    assert made == {"runner.py": 1, "runtimes.py": 1}
    assert opened == {"cli.py", "evaluation.py", "paper.py", "runs.py", "agents/bench.py", "agents/developer_scoring.py",
                      "agents/rows.py", "agents/scoring.py", "agents/session_digest.py", "agents/trial.py"}


def test_a_runner_without_a_chosen_runtime_cannot_be_made(root):
    with pytest.raises(RunnerError, match="runner_for"):
        Runner(config(root))


def test_nothing_starts_without_a_sandbox_that_is_ready(inst, root, machine, monkeypatch, tmp_path, capsys):
    machine.escapes = "THE ATTEMPT SUCCEEDED"
    monkeypatch.setattr(trial, "run_agent", lambda *a, **k: pytest.fail("an agent was started"))
    with pytest.raises(NotReady):
        runner_for(inst)
    with pytest.raises(NotReady):
        runs.start_run(inst, open_storage(inst), "finder", "disguised")
    assert runs.list_runs(inst) == [] and not list(inst.cache_dir.glob("workingcopy-*"))
    with pytest.raises(NotReady):
        trial.run_trial(inst, tmp_path / "trial", "disguised", model=MODEL)
    assert not (tmp_path / "trial").exists()
    assert main(["check-runner", "--instance", str(inst.path)]) == 2
    assert "THE ATTEMPT SUCCEEDED" in capsys.readouterr().err

    setup = tmp_path / "setup"
    (setup / "config").mkdir(parents=True)
    (setup / "config" / "runner.yaml").write_text(yaml.safe_dump(settings(root)))
    with pytest.raises(NotReady):
        bench.run_bench(tmp_path / "bench", [bench.read_setup(f"mine={setup}")], model=MODEL, samples=1)
    assert not (tmp_path / "bench").exists()
    assert finished(root) == unfinished(root) == []


def test_a_bench_prepares_its_sandbox_once_before_its_sessions(root, machine, monkeypatch, tmp_path):
    seen = []

    def session(source, *args, **kwargs):
        seen.append((len(machine.proofs), runner_for(source).config.runtime_dir))
        raise KeyboardInterrupt if len(seen) == 2 else trial.AgentError("enough")

    monkeypatch.setattr(bench, "run_trial", session)
    setup = tmp_path / "setup"
    (setup / "config").mkdir(parents=True)
    (setup / "config" / "runner.yaml").write_text(yaml.safe_dump(settings(root)))
    with pytest.raises(trial.AgentError, match="enough"):
        bench.run_bench(tmp_path / "bench", [bench.read_setup(f"mine={setup}")], model=MODEL, samples=1)
    name, = finished(root)
    assert seen == [(1, root / name)] and (str(root), name) in runtimes._HELD       # held until the bench ends


def _built_apart(job) -> dict:
    """Stands for one market of the earlier-work suite, built in a process of its own."""
    out, name, *_ = job
    inst = Instance(init_instance(out / "markets" / name, "calibration"))
    return {"instance": inst, "runtime": runner_for(inst).config.runtime_dir, "proofs": len(runtimes.SYSTEM.proofs)}


def test_markets_built_side_by_side_share_one_sandbox_that_is_ready_before_them(root, machine, monkeypatch, tmp_path):
    templates = tmp_path / "templates"
    shutil.copytree(engine.instance.TEMPLATES, templates)
    (templates / "config" / "runner.yaml").write_text(yaml.safe_dump(settings(root)))
    monkeypatch.setattr(engine.instance, "TEMPLATES", templates)
    monkeypatch.setattr(bench, "ProcessPoolExecutor", partial(ProcessPoolExecutor, mp_context=fork))
    monkeypatch.setattr(bench, "_build_earlier_market", _built_apart)

    built = bench.build_markets(tmp_path / "bench", 0, earlier_markets=2, workers=2, say=lambda text: None)
    name, = finished(root)
    assert [(m["runtime"], m["proofs"]) for m in built.values()] == [(root / name, 1)] * 4       # the parent's one proof
    assert len(machine.proofs) == 1 and (str(root), name) in runtimes._HELD
    assert sorted(p.name for p in (tmp_path / "bench").iterdir()) == ["markets"]

    # where there can be none, that is found once and no market is begun
    let_go()
    shutil.rmtree(root)
    machine.escapes = "THE ATTEMPT SUCCEEDED"
    monkeypatch.setattr(bench, "ProcessPoolExecutor", lambda *a, **k: pytest.fail("a market was begun"))
    with pytest.raises(NotReady):
        bench.run_bench(tmp_path / "refused", [bench.Setup("mine", None)], suite="earlier-work", model=MODEL, markets=1, say=lambda text: None)
    assert len(machine.proofs) == 2 and not (tmp_path / "refused").exists()


def test_the_daily_refresh_says_that_the_sandbox_is_not_ready(inst, monkeypatch):
    update = daily.Daily(inst, *[daily.date(2026, 1, 2)] * 2)

    def refuse():
        raise NotReady("a long text")

    update.step("Paper update", refuse)
    assert update.attention == ["Paper update stopped: the sandbox is not ready (research check-runner says why)"]


# ---------- settings ----------

def test_the_automatic_mode_is_the_default_of_new_instances(tmp_path):
    text = (TEMPLATES / "config" / "runner.yaml").read_text()
    made = RunnerConfig.from_mapping(yaml.safe_load(text), tmp_path)
    assert made.automatic.root == Path("/opt/research-runtimes") and made.user == "research-runner"
    assert made.automatic.python == "/usr/bin/python3" and made.automatic.remove_after_days == 14
    assert made.runtime_dir is None and not made.automatic.copy_from_engine


@pytest.mark.parametrize("changes, said", [
    ({"user": ""}, "needs a user"),
    ({"automatic": {"root": "here"}}, "absolute"),
    ({"automatic": {"python": "python3"}}, "absolute"),
    ({"automatic": {"remove_after_days": 0}}, "at least 1"),
    ({"automatic": {"remove_after_days": True}}, "at least 1"),
    ({"automatic": {"copy_from_engine": "yes"}}, "true or false"),
    ({"automatic": {"keep": 1}}, "may hold"),
])
def test_settings_that_make_no_sense_are_refused(root, changes, said):
    with pytest.raises(RunnerError, match=said):
        config(root, **changes)


# ---------- the real thing ----------

def test_a_real_runtime_is_built_proven_and_used():
    """A new instance's first and second start, and one tool call, with the real probes, as the user `nobody`."""
    support = lockdown.support()
    if not support["ok"] or os.geteuid() != 0:
        pytest.skip("building and proving a runtime needs root, Landlock and seccomp")
    base = Path(tempfile.mkdtemp(prefix="research-runtimes-test-"))
    try:
        os.chmod(base, 0o755)
        if blocked_for_others(base) or blocked_for_others(Path("/usr/bin/python3")):
            pytest.skip("no readable runtime can be built here")
        pwd.getpwnam("nobody")
        inst = make_instance(base / "inst")
        set_config(inst, "runner", **dict(settings(base / "runtimes", automatic={"copy_from_engine": True}), user="nobody"))
        try:
            record = runs.start_run(inst, open_storage(inst), "finder", "disguised")
        except NotReady as e:
            if "cannot copy packages" in str(e):
                pytest.skip(str(e))
            raise
        doc = call_tool(inst, record["id"], "explore",
                        {"code": "def explore(data):\n    return pd.DataFrame({'x': [float(len(data.days))]})\n"})
        assert doc["status"] == "ok", doc
        started = time.monotonic()
        runner = runner_for(inst)
        took = time.monotonic() - started
        assert str(runner.config.runtime_dir) == record["runtime"] and took < 5
        data = JobData.from_frames(*two_fund_market(60, calendar=False), "disguised")
        ran = runner.run("probe", "import os\ndef probe(data):\n    return os.getuid()\n", data)
        assert ran.payload["value"] == pwd.getpwnam("nobody").pw_uid
        runs.end_run(inst, record["id"])
        assert runner_for(inst).config == runner.config                  # running code changed nothing in it
    finally:
        shutil.rmtree(base, ignore_errors=True)
