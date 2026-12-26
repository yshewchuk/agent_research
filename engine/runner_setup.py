"""`research setup-runner`: build what the runner needs to start its child as another user.

An unprivileged user cannot read the engine's own virtual environment when it sits under a
private home directory, so the child gets a runtime of its own:

    <dir>/venv/     a virtual environment made from a world-readable interpreter, holding only
                    numpy and pandas (and what they need) at the versions in uv.lock, plus the
                    package `research_sandbox`: the data interface, `ta`, the lockdown and the
                    child entry point. Nothing in it touches storage, credentials or the ledger.
    <dir>/jobs/     where job directories are made: owned by root, mode 0710, group = the
                    runner user's group, so that user can reach a job it is handed and nothing else.

and a system user (default `research-runner`) with no login and no home.

pyarrow is deliberately not installed: importing it starts a background thread, and the child
must have exactly one thread when it locks itself down. Input tables reach the child as plain
numpy files instead.

The engine calls the same code for the runtimes it prepares itself (runtimes.py).

Everything this module does to the machine goes through `System`, so that tests can build a
runtime in a temporary directory without creating users or touching system paths. Running it
again changes nothing that is already in place, and says so.
"""
from __future__ import annotations

import filecmp
import json
import os
import pwd
import re
import shutil
import stat
import subprocess
import sys
import tomllib
from importlib import metadata
from pathlib import Path
from typing import Callable

from .runner import REPO_ROOT, RUNTIME_PACKAGE
from .sandbox import lockdown

DEFAULT_DIR = "/opt/research-runner"
COMMAND_SECONDS = 900         # no one command of a setup takes longer: others may be waiting for it
DEFAULT_USER = "research-runner"
DEFAULT_PYTHON = "/usr/bin/python3"
RUNTIME_ROOTS = ("numpy", "pandas")           # what the runtime holds, with whatever these need
SANDBOX_SOURCE = Path(__file__).resolve().parent / "sandbox"
JOBS_MODE = 0o710

# What a runtime holds, asked of its own interpreter: the version each package's metadata gives,
# and whether numpy and pandas can in fact be imported (metadata can be there without the files).
_REPORT = ("import importlib, json, sys, sysconfig\n"
           "from importlib import metadata\n"
           "def v(n):\n"
           "    try:\n        return metadata.version(n)\n"
           "    except metadata.PackageNotFoundError:\n        return None\n"
           "def imports(n):\n"
           "    try:\n        importlib.import_module(n)\n"
           "    except BaseException as e:\n        return (type(e).__name__ + ': ' + str(e))[:300]\n"
           "    return None\n"
           "print(json.dumps({'python': '%d.%d' % sys.version_info[:2], 'purelib': sysconfig.get_paths()['purelib'],\n"
           "                  'packages': {n: v(n) for n in sys.argv[1:]},\n"
           f"                  'imports': {{n: imports(n) for n in {RUNTIME_ROOTS!r}}}}}))\n")


class SetupError(Exception):
    pass


class System:
    """The few things setup, and the runtimes the engine prepares itself (runtimes.py), do to the
    machine or ask of it."""

    root_uid = 0                    # who must own a runtime

    def run(self, cmd: list[str]) -> str:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=COMMAND_SECONDS)
        except subprocess.TimeoutExpired:
            raise SetupError(f"`{' '.join(cmd[:4])} ...` did not end within {COMMAND_SECONDS} seconds") from None
        except OSError as e:
            raise SetupError(f"could not run {cmd[0]}: {e}") from None
        if r.returncode != 0:
            raise SetupError(f"`{' '.join(cmd[:4])} ...` failed: {(r.stderr or r.stdout).strip()[-400:]}")
        return r.stdout

    def is_root(self) -> bool:
        return os.geteuid() == 0

    def find_user(self, name: str) -> tuple[int, int] | None:
        try:
            pw = pwd.getpwnam(name)
        except KeyError:
            return None
        return pw.pw_uid, pw.pw_gid

    def chown(self, path: Path, uid: int, gid: int) -> None:
        os.chown(path, uid, gid)

    def owner(self, path: Path) -> tuple[int, int]:
        st = os.stat(path)
        return st.st_uid, st.st_gid

    def blocked_for_others(self, path: Path) -> str | None:
        """Why a user other than the owner could not reach `path`, or None if they can."""
        return blocked_for_others(path)

    def which(self, name: str) -> str | None:
        return shutil.which(name)

    def interpreter(self, python: str) -> dict:
        """Which interpreter this is: where it lies and its own full version text."""
        version = self.run([python, "-I", "-S", "-c", "import sys; print(sys.version)"]).strip()
        return {"path": python, "real": os.path.realpath(python), "version": version}

    def kernel(self) -> dict:
        """The kernel, and what the lockdown can rely on in it."""
        u = os.uname()
        return {"system": u.sysname, "release": u.release, "version": u.version, "machine": u.machine,
                "support": lockdown.support()}

    def prove(self, runner) -> dict:
        """The full probes of `research check-runner`."""
        from .runnercheck import check_runner

        return check_runner(runner)


# ---------- what goes into the runtime ----------

def runtime_packages(lock_file: Path) -> dict[str, list[tuple[str, list[str]]]]:
    """Packages the runtime needs, from uv.lock: {name: [(version, markers)]} for numpy, pandas
    and everything they depend on. A name has several versions when the lock pins different
    ones for different Python versions; each then carries the markers that select it."""
    if not lock_file.is_file():
        raise SetupError(f"{lock_file} not found: run setup-runner from a checkout of the repository")
    entries: dict[str, list[dict]] = {}
    for p in tomllib.loads(lock_file.read_text())["package"]:
        entries.setdefault(p["name"], []).append(p)
    wanted, queue = {}, list(RUNTIME_ROOTS)
    while queue:
        name = queue.pop()
        if name in wanted:
            continue
        if name not in entries:
            raise SetupError(f"uv.lock does not pin {name}")
        wanted[name] = [(p["version"], list(p.get("resolution-markers") or [])) for p in entries[name]]
        for p in entries[name]:
            queue.extend(d["name"] for d in p.get("dependencies", []))
    return dict(sorted(wanted.items()))


def requirement_lines(packages: dict[str, list[tuple[str, list[str]]]]) -> list[str]:
    lines = []
    for name, versions in packages.items():
        for version, markers in versions:
            marker = " or ".join(f"({m})" for m in markers)
            lines.append(f"{name}=={version}" + (f" ; {marker}" if marker else ""))
    return lines


def blocked_for_others(path: Path) -> str | None:
    """Why a user other than the owner could not reach `path`, or None if they can."""
    path = Path(os.path.realpath(path))
    for parent in reversed(path.parents):
        if not parent.stat().st_mode & stat.S_IXOTH:
            return f"{parent} cannot be entered by other users"
    mode = path.stat().st_mode
    if not mode & stat.S_IROTH or (stat.S_ISDIR(mode) and not mode & stat.S_IXOTH):
        return f"{path} cannot be read by other users"
    return None


def _make_readable(root: Path) -> int:
    """Give every file and folder under `root` read access for others (and enter or execute
    where the owner has it). Returns how many entries were changed."""
    changed = 0
    for folder, dirs, files in os.walk(root):
        for name in [""] + dirs + files:
            p = Path(folder) / name if name else Path(folder)
            if p.is_symlink():
                continue
            mode = stat.S_IMODE(p.stat().st_mode)
            want = mode | 0o444 | (0o111 if (mode & 0o100 or p.is_dir()) else 0)
            want &= ~0o022
            if want != mode:
                os.chmod(p, want)
                changed += 1
    return changed


def _copy_sandbox(site: Path) -> str:
    target = site / RUNTIME_PACKAGE
    sources = sorted(SANDBOX_SOURCE.glob("*.py"))
    if not sources:
        raise SetupError(f"no sandbox package found at {SANDBOX_SOURCE}")
    existed = target.is_dir()
    target.mkdir(exist_ok=True)
    changed = False
    for stale in set(p.name for p in target.glob("*.py")) - set(p.name for p in sources):
        (target / stale).unlink()
        changed = True
    for src in sources:
        dst = target / src.name
        if not dst.is_file() or not filecmp.cmp(src, dst, shallow=False):
            shutil.copyfile(src, dst)
            changed = True
    shutil.rmtree(target / "__pycache__", ignore_errors=True)
    return "installed" if not existed else ("updated" if changed else "unchanged")


def _project(name: str) -> str:
    """A package name in the one spelling it is compared in (numpy, python-dateutil)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _remove_metadata(name: str, site: Path) -> None:
    """Remove every `<name>-<version>.dist-info` of a package from `site`. With two of them
    (an old version's left beside the new one) the runtime would report either version."""
    for found in site.glob("*.dist-info"):
        project = found.name[:-len(".dist-info")].rsplit("-", 1)[0]
        if found.is_dir() and _project(project) == _project(name):
            shutil.rmtree(found)


def _copy_from_engine(names: list[str], site: Path) -> list[str]:
    """Copy installed packages from the engine's own environment (no download). The metadata of
    whatever version of a package the runtime held before is removed first."""
    copied = []
    for name in names:
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue                                   # not needed on this platform
        if not dist.files:
            raise SetupError(f"cannot copy {name}: the engine's environment has no list of its files")
        _remove_metadata(name, site)
        for f in dist.files:
            src = Path(dist.locate_file(f))
            rel = Path(str(f))
            if rel.is_absolute() or ".." in rel.parts or rel.parts[0] in ("bin", "share") or "__pycache__" in rel.parts:
                continue
            if src.is_file():
                dst = site / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
        copied.append(f"{name} {dist.version}")
    return copied


def _not_importable(report: dict) -> str:
    """Which of numpy and pandas the runtime's interpreter could not import, with the error, as
    text; empty when both import. (A runtime's metadata can name a version whose files are
    incomplete: setup would pass on the metadata alone, and every job would then fail to start.)"""
    failed = {n: e for n, e in (report.get("imports") or {}).items() if e}
    return "; ".join(f"{n} cannot be imported ({e})" for n, e in sorted(failed.items()))


def check_user_name(user: str) -> None:
    if not user or not user.replace("-", "").replace("_", "").isalnum():
        raise SetupError("the runner user needs a plain name such as research-runner")


def ensure_user(user: str, system: System, say: Callable[[str], None]) -> tuple[int, int]:
    """The runner user's (uid, gid), after creating the user if there is none."""
    check_user_name(user)
    ident = system.find_user(user)
    if ident is None:
        system.run(["useradd", "--system", "--no-create-home", "--home-dir", "/nonexistent",
                    "--shell", "/usr/sbin/nologin", "--user-group", user])
        ident = system.find_user(user)
        if ident is None:
            raise SetupError(f"user {user} could not be created")
        say(f"user {user}: created (uid {ident[0]}, gid {ident[1]})")
    else:
        say(f"user {user}: already exists (uid {ident[0]}, gid {ident[1]})")
    if ident[0] == 0:
        raise SetupError("the runner user must not be root")
    return ident


# ---------- the command ----------

def setup_runner(directory: str | Path = DEFAULT_DIR, user: str = DEFAULT_USER, python: str = DEFAULT_PYTHON,
                 copy_from_engine: bool = False, system: System | None = None,
                 say: Callable[[str], None] = print, lock_file: Path | None = None) -> dict:
    """Build or complete the runtime at `directory` for `user`. Returns
    {"runtime_dir", "user", "uid", "gid", "jobs_dir", "python", "packages"}.

    copy_from_engine: take numpy and pandas from the engine's own environment instead of
    downloading them (needs the same Python version as the engine's).
    """
    system = system or System()
    directory = Path(directory).expanduser().resolve()
    if directory == REPO_ROOT or REPO_ROOT in directory.parents:
        raise SetupError("the runtime must live outside the repository")
    check_user_name(user)
    if not system.is_root():
        raise SetupError("setup-runner must be run as root: it creates a system user and hands the jobs "
                         "directory to that user's group")
    base = Path(python)
    if not base.is_file():
        raise SetupError(f"no interpreter at {base}; choose one with --python")
    blocked = system.blocked_for_others(base)
    if blocked:
        raise SetupError(f"the interpreter must be readable by the runner user, but {blocked}; choose another with --python")
    packages = runtime_packages(lock_file or REPO_ROOT / "uv.lock")

    # 1. the folder and the virtual environment
    if directory.is_dir():
        say(f"folder {directory}: already present")
    else:
        directory.mkdir(parents=True)
        say(f"folder {directory}: created")
    os.chmod(directory, 0o755)
    blocked = system.blocked_for_others(directory)
    if blocked:
        raise SetupError(f"the runtime must be reachable by the runner user, but {blocked}")
    venv = directory / "venv"
    venv_python = venv / "bin" / "python"
    if venv_python.exists():
        say(f"virtual environment {venv}: already present")
    else:
        system.run([str(base), "-m", "venv", "--without-pip", str(venv)])
        say(f"virtual environment {venv}: created from {base}")

    # 2. numpy and pandas at the locked versions
    def report() -> dict:
        return json.loads(system.run([str(venv_python), "-I", "-c", _REPORT, *packages]))

    before = report()
    site = Path(before["purelib"])
    if venv not in site.parents:
        raise SetupError(f"the virtual environment reports packages outside itself ({site})")
    if copy_from_engine:
        mine = "%d.%d" % sys.version_info[:2]
        if before["python"] != mine:
            raise SetupError(f"cannot copy packages: the engine runs Python {mine}, {base} is Python {before['python']}")
        engine_versions = {}
        for name in packages:
            try:
                engine_versions[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                engine_versions[name] = None
        broken = _not_importable(before)
        if before["packages"] == engine_versions and not broken:
            say("packages: already present (" + ", ".join(f"{n} {v}" for n, v in engine_versions.items() if v) + ")")
        else:
            # also when the versions are right and an import fails: the files are incomplete
            why = f" again, because {broken} " if before["packages"] == engine_versions else " "
            say(f"packages: copied from the engine's environment{why}("
                + ", ".join(_copy_from_engine(list(packages), site)) + ")")
        after = report()
    else:
        uv = system.which("uv")
        if not uv:
            raise SetupError("uv was not found on PATH; it is needed to install the locked packages")
        requirements = directory / "requirements.txt"
        requirements.write_text("\n".join(requirement_lines(packages)) + "\n")
        # copies: a file linked from uv's cache could be changed through the cache
        install = [uv, "pip", "install", "--python", str(venv_python), "--no-deps", "--only-binary", ":all:",
                   "--link-mode", "copy", "-r", str(requirements)]
        system.run(install)
        after = report()
        shown = ", ".join(f"{n} {v}" for n, v in after["packages"].items() if v)
        broken = _not_importable(after)
        if broken and all(after["packages"].get(n) for n in RUNTIME_ROOTS):
            # the metadata says installed and the files say otherwise, so the installer saw nothing to do
            system.run(install + ["--reinstall"])
            after = report()
            say(f"packages: installed again, because {broken} ({shown})")
        else:
            say(f"packages: {'already present' if after['packages'] == before['packages'] else 'installed'} ({shown})")
    if not all(after["packages"].get(n) for n in RUNTIME_ROOTS):
        raise SetupError("numpy and pandas are not in the runtime after installation")
    broken = _not_importable(after)
    if broken:
        raise SetupError(f"the runtime holds numpy and pandas, but {broken}; remove {venv} and run setup-runner again")

    # 3. the sandbox-side package
    say(f"package {RUNTIME_PACKAGE}: {_copy_sandbox(site)}")

    # compiled once here, because the child never writes bytecode
    system.run([str(venv_python), "-I", "-m", "compileall", "-q", str(site)])

    # 4. readable by a user that owns nothing
    changed = _make_readable(venv)
    say(f"permissions under {venv}: {'opened for reading on ' + str(changed) + ' entries' if changed else 'already readable'}")

    # 5. the user
    uid, gid = ensure_user(user, system, say)

    # 6. the jobs directory: root's, with the runner's group allowed to pass through
    jobs = directory / "jobs"
    made = not jobs.is_dir()
    jobs.mkdir(exist_ok=True)
    if made or system.owner(jobs) != (0, gid) or stat.S_IMODE(jobs.stat().st_mode) != JOBS_MODE:
        system.chown(jobs, 0, gid)
        os.chmod(jobs, JOBS_MODE)
        say(f"jobs directory {jobs}: {'created' if made else 'corrected'} (owner root, group {gid}, mode {JOBS_MODE:o})")
    else:
        say(f"jobs directory {jobs}: already in place")

    say("Now set in the instance's config/runner.yaml:")
    say(f"  runtime_dir: {directory}")
    say(f"  user: {user}")
    say("and prove the isolation with: research check-runner")
    return {"runtime_dir": str(directory), "user": user, "uid": uid, "gid": gid, "jobs_dir": str(jobs),
            "python": after["python"], "packages": {n: v for n, v in after["packages"].items() if v}}
