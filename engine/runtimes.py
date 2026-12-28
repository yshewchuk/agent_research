"""The sandbox's runtime: the one that fits the code in use, or a refusal.

`runner_for` (runner.py) asks `resolve` for a runtime before any submitted code runs. What that
does depends on `runtime_dir` in config/runner.yaml:

    auto        the engine keeps one runtime for each version of the sandbox. It uses the one that
                fits, or builds it, proves it with every probe of `research check-runner`, and only
                then uses it.
    a folder    one installed by hand with `research setup-runner`. It is compared with this
                engine's code and never changed.
    ""          none: nothing is prepared or checked.

In automatic mode the root folder holds:

    <name>/                 a finished runtime, as runner_setup.py lays it out. Never changed, only
        runtime.json        removed. The marker: what it holds, what its proof depends on, when it
                            was proven, and the content of every file
    unfinished-<name>-*/    one being built, proven or removed. Never used
    locks/<name>            shared by every process that uses the runtime, until it ends. Its time is
                            when the runtime was last used
    locks/<name>.build      held by the one that builds or removes the runtime, only while it does
    runs/<run>.json         the open runs, each with the runtime it started with

A name has two parts, both checksums. The first stands for what the runtime holds: the files of
engine/sandbox/, the pinned packages, the interpreter, and how it is laid out. The second stands for
what else the probes' result depends on: the kernel, the user, the limits, where jobs are made, and
the engine's side of the isolation. When either changes the name does, so there is no runtime of that
name, and one is built and proven.

Nobody waits for ever. The system frees a lock when its holder ends, however it ends. A lock that a
process keeps for its life is only ever shared: whoever wants such a lock alone (clean-up) tries once
and does not wait. What is waited for, a build or a removal, ends by itself, and takes no lock that it
would have to wait for. Within a process one thread at a time chooses or builds a runtime.

A runtime is checked by reading every file of it, about a second of work: whenever a process prepares
one, and at the first call of a run's tools in each process. At its later calls the process only asks
the system whether any file is another one, or was written, renamed, given away or given another mode
since that reading (`_state`). If so, everything is read again, and refused as before if it differs.
What this quick look cannot notice, and another reading would: content that changes without the system
noting a change of the file. That takes a fault of the disk, or root writing to the disk itself,
setting the clock back, or writing through a memory map made before the reading. Root can change the
engine as well. Submitted code runs as another user, who may write to none of these files.
"""
from __future__ import annotations

import contextlib
import fcntl
import functools
import hashlib
import json
import os
import re
import shlex
import shutil
import stat
import sys
import tempfile
import threading
import time
from dataclasses import replace
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from .config import ENV_VAR, ConfigError, Instance
from .runner import (ENGINE_SIDE, REPO_ROOT, RUNTIME_PACKAGE, SANDBOX_FILES, Automatic, Limits, NotReady, Runner,
                     RunnerConfig, RunnerError, _contents)
from .runner_setup import (JOBS_MODE, RUNTIME_ROOTS, SetupError, System, _project, ensure_user, requirement_lines,
                           runtime_packages, setup_runner)

LAYOUT = 1                     # raise it when a runtime or its marker is laid out differently
MARKER, MADE_BY = "runtime.json", "agent-research sandbox runtime"
NAME = r"[0-9a-f]{16}-[0-9a-f]{8}"
UNFINISHED = "unfinished-"
SYSTEM = System()
SETTLED = 2.0                  # seconds since a file's last change, before its times can tell a later one apart
_HELD: dict[tuple[str, str], int] = {}          # the locks of the runtimes this process uses, until it ends
_READ: dict[str, tuple[list, dict]] = {}        # {runtime: (its state, what `_files` found)}, as this process read it
_ONE = threading.RLock()                        # one thread at a time: see the end of the module text


def _say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)      # standard output may belong to a protocol, or hold a run's id


def resolve(config: RunnerConfig, run: dict | None = None, system: System | None = None) -> RunnerConfig:
    """The configuration to run submitted code with: `config`, with the runtime that fits (see the
    module text). Raises NotReady. With `run`, an open run's record, it is the runtime that run
    started with, under the settings that runtime was proven with, and nothing is ever built."""
    system = system or SYSTEM
    try:
        if run is not None and run.get("runtime"):
            return _kept(config, Path(run["runtime"]), system)
        if config.automatic is None:
            if config.runtime_dir is not None:
                _check_installed(config, system)
            return config
        if run is not None:
            raise NotReady("this run started before `runtime_dir: auto` was set in config/runner.yaml, so it has no "
                           "sandbox to keep. End the run and start a new one")
        with _ONE:
            return _prepared(config, system)
    except (OSError, SetupError) as e:
        raise NotReady(f"the sandbox could not be checked or prepared, and nothing was started: {e}") from None


@contextlib.contextmanager
def _own_umask():
    """What is made here is root's to write and everyone's to read, whatever the caller's umask. It is
    the whole process's, so it is set only while something is made, by one thread at a time."""
    before = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(before)


# ---------- automatic mode ----------

def _need_root(system: System) -> None:
    """Building a runtime needs root, and so does starting code as another user. A proof also holds
    only for an engine that runs as the user it was made by, so there is no use for one without root."""
    if system.is_root():
        return
    instance = os.environ.get(ENV_VAR)
    again = shlex.join([*([f"{ENV_VAR}={instance}"] if instance else []), sys.executable, *sys.orig_argv[1:]])
    raise NotReady(
        "with `runtime_dir: auto` (config/runner.yaml) the engine prepares the sandbox itself and runs submitted code as "
        "another user, and both need root. Nothing was started. Run the same command as root:\n"
        f"  sudo env \"PATH=$PATH\" {again}\n"
        "Or, to run submitted code as your own user with the engine's own interpreter, set `runtime_dir: \"\"` and "
        "`user: \"\"` there")


def _prepared(config: RunnerConfig, system: System) -> RunnerConfig:
    _need_root(system)
    root = _root(config.automatic, system)
    config = replace(config, automatic=replace(config.automatic, root=root))
    if system.find_user(config.user) is None:
        with _alone(root, "user"):
            ensure_user(config.user, system, _say)
    holds, proof = _holds(config.automatic, system), _proof(config, system)
    name = _name(holds, proof)
    folder = root / name
    while True:
        _hold(root, name)
        if os.path.lexists(folder):
            _check(folder, _marker(folder, system), holds, proof, system)
            return _using(config, folder, proof)
        with _alone(root, f"{name}.build"):       # it is not there: build it, unless another process just has
            if not os.path.lexists(folder):
                with _own_umask():
                    _build(config, folder, holds, proof, system)
        _clean(config.automatic, name, system)


def _kept(config: RunnerConfig, folder: Path, system: System) -> RunnerConfig:
    """The runtime an open run started with. The machine must still be as it was proven on; this
    checkout's own code may have changed since, and is not compared."""
    _need_root(system)
    if not re.fullmatch(NAME, folder.name) or not folder.is_dir():
        raise NotReady(f"the sandbox this run started with is gone ({folder}). End the run and start a new one")
    _guarded(folder.parent, system)
    _hold(folder.parent, folder.name)
    marker = _marker(folder, system)
    holds, proof = marker["holds"], marker["proof"]
    uid, gid = system.find_user(proof["user"]) or (None, None)
    _check(folder, marker, dict(holds, python=system.interpreter(holds["python"]["path"])),
           dict(proof, kernel=system.kernel(), uid=uid, gid=gid), system, again=True)
    return _using(config, folder, proof)


def _using(config: RunnerConfig, folder: Path, proof: dict) -> RunnerConfig:
    return replace(config, runtime_dir=folder, jobs_dir=Path(proof["jobs_dir"]) if proof["jobs_dir"] else folder / "jobs",
                   user=proof["user"], limits=Limits.from_mapping(proof["limits"]))


def _holds(automatic: Automatic, system: System) -> dict:
    """What a runtime of this process's code holds."""
    pinned = _pinned()
    if automatic.copy_from_engine:
        packages = [f"{n}=={v}" for n in pinned if (v := _engine_version(n))]
    else:
        packages = requirement_lines(pinned)
    return {"layout": [LAYOUT, ENGINE_SIDE["runner_setup.py"]], "sandbox": dict(SANDBOX_FILES), "packages": packages,
            "copied_from_engine": automatic.copy_from_engine, "python": system.interpreter(automatic.python)}


def _proof(config: RunnerConfig, system: System) -> dict:
    """What the result of the probes depends on, besides what the runtime holds."""
    uid, gid = system.find_user(config.user)
    return {"kernel": system.kernel(), "user": config.user, "uid": uid, "gid": gid, "limits": config.limits.as_dict(),
            "jobs_dir": str(config.automatic.jobs_dir or ""), "engine": dict(ENGINE_SIDE)}


def _name(holds: dict, proof: dict) -> str:
    first, second = (hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest() for d in (holds, proof))
    return f"{first[:16]}-{second[:8]}"


@functools.cache
def _pinned() -> dict:
    """The packages of a runtime, as uv.lock pins them. Read once, like the code itself."""
    return runtime_packages(REPO_ROOT / "uv.lock")


def _engine_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None                               # not needed on this platform


# ---------- the root folder and its locks ----------

def _guarded(path: Path, system: System) -> os.stat_result:
    """`path` itself, never what a link points to: root's, and not writable by anyone else."""
    st = os.lstat(path)
    if st.st_uid != system.root_uid:
        raise NotReady(f"{path} does not belong to root. Nothing was started")
    if not stat.S_ISLNK(st.st_mode) and st.st_mode & 0o022:
        raise NotReady(f"{path} can be written by other users than root. Nothing was started")
    return st


def _root(automatic: Automatic, system: System) -> Path:
    root = Path(os.path.realpath(automatic.root))
    if root == Path("/") or root == REPO_ROOT or REPO_ROOT in root.parents:
        raise NotReady(f"automatic.root in config/runner.yaml cannot be {root}: it needs a folder of its own, outside "
                       "the repository")
    for parent in root.parents:                   # whoever may rename a folder on the way could swap the root
        if not parent.exists():
            continue
        st = os.stat(parent)
        if st.st_uid not in (0, system.root_uid) or (st.st_mode & 0o022 and not st.st_mode & stat.S_ISVTX):
            raise NotReady(f"the sandbox cannot be kept in {root}: {parent} is not root's alone. Choose another "
                           "automatic.root in config/runner.yaml")
    if not root.is_dir():
        with _own_umask():
            root.mkdir(parents=True, exist_ok=True)
    _guarded(root, system)
    for private in ("locks", "runs"):
        with contextlib.suppress(FileExistsError):
            os.mkdir(root / private, 0o700)
        if not stat.S_ISDIR(_guarded(root / private, system).st_mode):
            raise NotReady(f"{root / private} is not a folder")
    return root


def _open_lock(root: Path, name: str) -> int:
    return os.open(root / "locks" / name, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)


def _wait_for(fd: int, how: int) -> None:
    try:
        fcntl.flock(fd, how | fcntl.LOCK_NB)
    except BlockingIOError:
        _say("Waiting for another process that is preparing or removing this sandbox.")
        fcntl.flock(fd, how)


def _hold(root: Path, name: str) -> None:
    """Use a runtime until this process ends: nobody removes it meanwhile. Waits only while one is removed."""
    with _ONE:
        key = (str(root), name)
        if key not in _HELD:
            fd = _open_lock(root, name)
            try:
                _wait_for(fd, fcntl.LOCK_SH)
            except BaseException:
                os.close(fd)
                raise
            _HELD[key] = fd
        os.utime(_HELD[key])


@contextlib.contextmanager
def _alone(root: Path, name: str):
    """Hold a lock alone, waiting for it. Only for locks that nobody keeps: never a runtime's own."""
    fd = _open_lock(root, name)
    try:
        _wait_for(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


# ---------- checking a runtime ----------

def _files(folder: Path, system: System) -> dict[str, str]:
    """Every file of a runtime but its marker and its jobs: kind, mode and content. Each must be
    root's and closed to other writers; links are recorded and not followed."""
    found: dict[str, str] = {}

    def look(where: Path, inside: str) -> None:
        with os.scandir(where) as listing:
            entries = sorted(listing, key=lambda e: e.name)
        for e in entries:
            name = inside + e.name
            if name in (MARKER, "jobs"):
                continue
            st = _guarded(Path(e.path), system)
            if stat.S_ISLNK(st.st_mode):
                found[name] = "link " + os.readlink(e.path)
            elif stat.S_ISDIR(st.st_mode):
                found[name] = f"folder {stat.S_IMODE(st.st_mode):o}"
                look(Path(e.path), name + "/")
            elif stat.S_ISREG(st.st_mode):
                with open(e.path, "rb") as fh:
                    found[name] = f"file {stat.S_IMODE(st.st_mode):o} {hashlib.file_digest(fh, 'sha256').hexdigest()}"
            else:
                raise NotReady(f"{e.path} is not a file, a folder or a link. Nothing was started")

    look(folder, "")
    return found


def _state(folder: Path) -> list[tuple]:
    """What the system notes of each entry that `_files` reads, without its content. The last number is the
    time of the entry's last change of any kind, which no program can set."""
    found: list[tuple] = []

    def look(where: str, inside: str) -> None:
        with os.scandir(where) as listing:
            entries = sorted(listing, key=lambda e: e.name)
        for e in entries:
            name = inside + e.name
            if name in (MARKER, "jobs"):
                continue
            st = e.stat(follow_symlinks=False)
            found.append((name, st.st_dev, st.st_ino, st.st_mode, st.st_uid, st.st_gid, st.st_nlink, st.st_size,
                          st.st_mtime_ns, st.st_ctime_ns))
            if stat.S_ISDIR(st.st_mode):
                look(e.path, name + "/")

    look(str(folder), "")
    return found


def _files_again(folder: Path, system: System) -> dict[str, str]:
    """What `_files` finds, read anew unless this process has read it and nothing has changed since."""
    before, key = _state(folder), str(folder)
    if key in _READ and _READ[key][0] == before:
        return _READ[key][1]
    _READ.pop(key, None)
    began = time.time()
    found = _files(folder, system)
    # A change in the same instant as the last one, or while it was read, would not show in the times
    if _state(folder) == before and all(entry[-1] < (began - SETTLED) * 1e9 for entry in before):
        _READ[key] = (before, found)
    return found


def _marker(folder: Path, system: System) -> dict:
    """The marker of a finished runtime."""
    st = _guarded(folder, system)
    try:
        if not stat.S_ISDIR(st.st_mode) or not stat.S_ISREG(_guarded(folder / MARKER, system).st_mode):
            raise ValueError
        marker = json.loads((folder / MARKER).read_text())
        if marker["made_by"] != MADE_BY or marker["name"] != folder.name or not marker["proven"] or not (
                {"holds", "proof", "files", "package"} <= marker.keys()):
            raise ValueError
        return marker
    except (OSError, ValueError, KeyError, TypeError):
        raise _altered(folder, f"it has no usable {MARKER}") from None


def _altered(folder: Path, what: str) -> NotReady:
    return NotReady(f"the sandbox in {folder} is not the one that was proven: {what}. Nothing was started. Find out who "
                    f"changed it. Then remove it, as root, with `rm -r {folder}`: the next start builds and proves a new one")


def _check(folder: Path, marker: dict, holds: dict, proof: dict, system: System, again: bool = False) -> None:
    """Refuse a runtime unless it is, to the last file, the one that was proven for these inputs. With `again`,
    files that this process has read, and that have not changed since, are not read again."""
    if marker["holds"] != holds or marker["proof"] != proof:
        old, new = {**marker["holds"], **marker["proof"]}, {**holds, **proof}
        differ = sorted(k for k in new if old.get(k) != new[k])
        raise NotReady(f"the sandbox in {folder} was proven under other conditions ({', '.join(differ)} changed since). "
                       "Nothing was started. If this is an open run, end it and start a new one")
    found, proven = (_files_again if again else _files)(folder, system), marker["files"]
    if found != proven:
        differ = sorted(n for n in found.keys() | proven.keys() if found.get(n) != proven.get(n))
        raise _altered(folder, f"{', '.join(differ[:3])}{' and more' if len(differ) > 3 else ''} changed, added or gone")
    if _sandbox_in(found, marker["package"]) != holds["sandbox"]:
        raise _altered(folder, f"its {RUNTIME_PACKAGE} is not engine/sandbox")
    jobs = folder / "jobs"
    if (not stat.S_ISDIR(os.lstat(jobs).st_mode) or system.owner(jobs) != (0, proof["gid"])
            or stat.S_IMODE(os.lstat(jobs).st_mode) != JOBS_MODE):
        raise _altered(folder, "its jobs folder has another owner or mode")


def _sandbox_in(files: dict[str, str], package: str) -> dict[str, str]:
    """The sandbox's own files as a runtime holds them: {name: checksum}."""
    return {n.removeprefix(package): v.split()[-1] for n, v in files.items()
            if n.startswith(package) and n.endswith(".py") and v.startswith("file ")}


# ---------- building and proving ----------

def _build(config: RunnerConfig, folder: Path, holds: dict, proof: dict, system: System) -> None:
    """Build a runtime under another name, prove it, and only then give it its own name. Called with
    its build lock held. Whatever goes wrong, nothing usable is left."""
    root, name, started = folder.parent, folder.name, time.monotonic()
    for left in root.glob(f"{UNFINISHED}{name}-*"):       # its builder is dead: it would hold the lock
        _remove(left, system)
    _say(f"Preparing the sandbox for this version of the code, once: {folder}")
    here = Path(tempfile.mkdtemp(prefix=f"{UNFINISHED}{name}-", dir=root))
    try:
        marker = {"made_by": MADE_BY, "name": name, "proven": None, "holds": holds, "proof": proof}
        _write(here / MARKER, marker)
        try:
            made = setup_runner(here, config.user, holds["python"]["path"], holds["copied_from_engine"], system,
                                lambda _line: None)
        except SetupError as e:
            hint = (". numpy and pandas are downloaded at the versions in uv.lock; without a network, set "
                    "`copy_from_engine: true` under `automatic` in config/runner.yaml" if " pip install" in str(e) else "")
            raise NotReady(f"the sandbox could not be built, and nothing was started: {e}{hint}") from None
        files = _files(here, system)
        package = next(n for n in files if n.endswith(f"/{RUNTIME_PACKAGE}")) + "/"
        if _sandbox_in(files, package) != holds["sandbox"]:
            raise NotReady("engine/sandbox was changed after this command started. Nothing was started. Start it again")
        wrong = [f"{n} {v}" for n, v in made["packages"].items()
                 if not any(line.split(" ;")[0] == f"{n}=={v}" for line in holds["packages"])]
        if wrong or (made["uid"], made["gid"]) != (proof["uid"], proof["gid"]):
            raise NotReady(f"the sandbox was not built as asked ({', '.join(wrong) or 'another user'}). Nothing was started")
        _prove(_using(config, here, proof), system)
        if _files(here, system) != files:
            raise NotReady("the sandbox changed while it was being proven. Nothing was started")
        marker.update(proven=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), package=package, files=files)
        _write(here / MARKER, marker)
        os.rename(here, folder)
    except BaseException:
        _remove(here, system)
        raise
    _say(f"The sandbox is ready: every probe was blocked ({time.monotonic() - started:.0f} s).")


def _write(path: Path, doc: dict) -> None:
    """Whole, or not at all."""
    new = path.with_name(f"{path.name}.new")
    new.write_text(json.dumps(doc, indent=1) + "\n")
    os.chmod(new, 0o644)
    os.replace(new, path)


def _prove(config: RunnerConfig, system: System) -> None:
    try:
        report = system.prove(Runner(config))
        failed = [f"{p['what']}: {p['how']}" for p in report["probes"] if not p["blocked"]]
        if report["ok"] and not failed:
            return
        why = "; ".join(failed) or "a probe failed"
    except RunnerError as e:
        why = str(e)
    raise NotReady(f"the new sandbox did not pass the probes of `research check-runner`, so it was removed and nothing "
                   f"was started: {why}. If the machine was very busy, start again. Otherwise submitted code is not "
                   "safely contained here, and must not be run")


# ---------- the runs that keep a runtime, and clean-up ----------

def keep_for(record: dict, inst: Instance, config: RunnerConfig) -> None:
    """Note in a new run's record where its jobs are made and, in automatic mode, there and beside the
    runtimes, that the run keeps this one to its end."""
    record["jobs_dir"] = str(config.jobs_dir)
    if config.automatic is None:
        return
    record["runtime"] = str(config.runtime_dir)
    _write(config.runtime_dir.parent / "runs" / f"{record['id']}.json",
           {"runtime": config.runtime_dir.name, "instance": str(inst.path), "run": record["id"]})


def ended(record: dict) -> None:
    """The run has ended, or never began: it keeps its runtime no longer."""
    if record.get("runtime"):
        with contextlib.suppress(OSError):
            (Path(record["runtime"]).parent / "runs" / f"{record['id']}.json").unlink(missing_ok=True)


def identity(config: RunnerConfig) -> list:
    """What tells the sandbox of this configuration from every other: its interpreter, its packages and its own code.
    What the engine keeps of a job's result is kept for this sandbox only (tools/kept_values.py)."""
    folder = config.runtime_dir
    if config.automatic is not None:
        return [folder.name]                       # checksums of all it holds, and its files were checked against them
    if folder is None:                             # the engine's own interpreter and packages, and its files as they are now
        return [SYSTEM.interpreter(sys.executable), _contents(*(REPO_ROOT / "engine" / "sandbox").glob("*.py")),
                sorted(f"{d.name} {d.version}" for d in metadata.distributions())]
    state = json.dumps(_state(folder)).encode()    # installed by hand: a file written again makes it another one
    return [SYSTEM.interpreter(str(folder / "venv" / "bin" / "python")), hashlib.sha256(state).hexdigest()]


def jobs_of(record: dict, config: RunnerConfig) -> set[Path]:
    """Where a run's jobs may lie: where they were made when it started and, since a run without a
    runtime to keep follows config/runner.yaml, where they are made now."""
    return {config.jobs_dir, Path(record.get("jobs_dir") or config.jobs_dir)}


def _open_runs(root: Path) -> set[str]:
    """The runtimes that open runs started with. A run that ended without saying so, or whose instance
    is gone, keeps none; one whose record cannot be read keeps its runtime."""
    names = set()
    for note in (root / "runs").glob("*.json"):
        doc = json.loads(note.read_text())
        try:
            record = Instance(doc["instance"]).ledger_dir / "runs" / f"{doc['run']}.json"
            is_open = record.is_file() and json.loads(record.read_text()).get("status") != "closed"
        except ConfigError:
            is_open = False
        except (OSError, ValueError):
            is_open = True
        if is_open:
            names.add(doc["runtime"])
    return names


def _clean(automatic: Automatic, current: str, system: System) -> None:
    """Remove the runtimes nobody has used for `remove_after_days`, and what interrupted builds left.
    Only folders in the root folder with the engine's own marker; never one that a process or an
    open run uses. Trouble here is said and does not stop the start."""
    root, limit = automatic.root, time.time() - automatic.remove_after_days * 86400
    for folder in sorted(root.iterdir()):
        found = re.fullmatch(rf"({UNFINISHED})?({NAME})(-\w+)?", folder.name)
        if not found or bool(found[1]) != bool(found[3]) or found[2] == current:
            continue
        name, held = found[2], []
        try:
            for lock in [f"{name}.build"] if found[1] else [f"{name}.build", name]:
                held.append(fd := _open_lock(root, lock))
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)      # being built, or in use: leave it
            if found[1]:
                _remove(folder, system)
            elif os.fstat(fd).st_mtime < limit and name not in _open_runs(root):
                _marker(folder, system)
                used = datetime.fromtimestamp(os.fstat(fd).st_mtime, timezone.utc).date()
                away = Path(tempfile.mkdtemp(prefix=f"{UNFINISHED}{name}-", dir=root))
                os.rename(folder, away)                             # never a half-removed one under its own name
                _remove(away, system)
                _say(f"Removed the sandbox {folder}, last used on {used}.")
        except BlockingIOError:
            continue
        except (OSError, ValueError, KeyError, RunnerError) as e:
            _say(f"The old sandbox {folder} was left where it is: {e}")
        finally:
            for fd in held:
                os.close(fd)


def _remove(folder: Path, system: System) -> None:
    """Remove a folder this module made, and nothing else: it holds the marker, which goes last, so
    that a removal cut short can be finished. (It is empty just after it is made.)"""
    if not stat.S_ISDIR(_guarded(folder, system).st_mode):
        raise NotReady(f"{folder} is not a folder")
    held = set(os.listdir(folder))
    if held - {f"{MARKER}.new"}:
        if json.loads((folder / MARKER).read_text())["made_by"] != MADE_BY:
            raise NotReady(f"{folder} was not made by the engine")
    for name in sorted(held, key=lambda n: n == MARKER):
        path = folder / name
        if stat.S_ISDIR(os.lstat(path).st_mode):
            shutil.rmtree(path)
        else:
            path.unlink()
    folder.rmdir()


# ---------- a folder installed by hand ----------

def _check_installed(config: RunnerConfig, system: System) -> None:
    """Compare a runtime installed with `research setup-runner` with this process's code. It is
    never built or changed here."""
    folder = config.runtime_dir
    install = f"research setup-runner --dir {folder}" + (f" --user {config.user}" if config.user else "")
    sites = list((folder / "venv" / "lib").glob("python*/site-packages"))
    if len(sites) != 1 or not (folder / "venv" / "bin" / "python").exists():
        raise NotReady(f"no runtime at {folder}: run `{install}` as root, or set `runtime_dir: auto` in config/runner.yaml "
                       "and let the engine prepare it. Nothing was started")
    package = f"{sites[0].relative_to(folder)}/{RUNTIME_PACKAGE}/"
    differ = []
    here = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in (folder / package).glob("*.py")}
    for name in sorted(here.keys() | SANDBOX_FILES.keys()):
        if here.get(name) != SANDBOX_FILES.get(name):
            differ.append(f"{name} is " + ("missing" if name not in here else "not in engine/sandbox"
                                           if name not in SANDBOX_FILES else "another version"))
    held = {_project(p): v for p, v in (d.name.removesuffix(".dist-info").rsplit("-", 1)
                                        for d in sites[0].glob("*.dist-info"))}
    for name, versions in _pinned().items():
        version = held.get(_project(name))
        wanted = {v for v, _markers in versions} | {_engine_version(name)}
        if version not in wanted and (version or name in RUNTIME_ROOTS):
            differ.append(f"{name} is {version or 'missing'}, not {' or '.join(sorted(v for v in wanted if v))}")
    if differ:
        raise NotReady(
            f"the sandbox in {folder} is not the one this engine's code needs: {'; '.join(differ)}. Nothing was started. "
            f"Either update it, as root and while nothing uses it, with `{install}` (and the options it was installed "
            "with), or set `runtime_dir: auto` in config/runner.yaml: the engine then keeps one for each version of its code")
    try:
        _guarded(folder.resolve(), system)
        for where, dirs, names in os.walk(folder / "venv"):
            for entry in ("", *dirs, *names):
                _guarded(Path(where) / entry, system)
    except NotReady as e:
        raise NotReady(f"{e}. A runtime must be root's alone to change. Either remove {folder} and install it again, as "
                       f"root, with `{install}`, or set `runtime_dir: auto` in config/runner.yaml") from None
