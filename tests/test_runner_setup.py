"""setup-runner: building the runtime the unprivileged child runs from.

The unit tests stand in for the machine (no user is created, nothing is installed, nothing
outside pytest's temporary directory is touched). One test builds a real runtime in a temporary
directory and runs jobs as the existing unprivileged user `nobody`; it needs root, and is
skipped with the reason shown where a readable runtime cannot be built.
"""
import json
import os
import pwd
import shutil
import stat
import sys
import tempfile
from pathlib import Path

import pytest

from engine import runner_setup
from engine.runner import REPO_ROOT, JobData, Runner, RunnerConfig, RunnerError
from engine.runner_setup import (SetupError, System, _copy_from_engine, blocked_for_others, requirement_lines,
                                 runtime_packages, setup_runner)
from engine.runnercheck import check_runner
from engine.sandbox import lockdown
from tests.synth import two_fund_market

LOCK = REPO_ROOT / "uv.lock"


class FakeSystem(System):
    """Stands in for the machine: records what setup asks for and pretends it happened."""

    def __init__(self, root=True, users=None, uv="/fake/bin/uv", blocked=None):
        self.root, self.users, self.uv, self.blocked = root, dict(users or {}), uv, blocked or {}
        self.commands: list[list[str]] = []
        self.owners: dict[str, tuple[int, int]] = {}
        self.installed: dict[str, str] = {}
        self.requirements: list[str] = []
        self.broken: dict[str, str] = {}             # packages whose files are incomplete: name -> the import error
        self.reinstall_repairs = True

    def run(self, cmd):
        self.commands.append([str(c) for c in cmd])
        if cmd[1:3] == ["-m", "venv"]:
            venv = Path(cmd[-1])
            (venv / "bin").mkdir(parents=True)
            (venv / "bin" / "python").write_text("#!/bin/sh\n")
            (venv / "lib" / "python3.14" / "site-packages").mkdir(parents=True)
            os.chmod(venv / "bin" / "python", 0o700)                 # as a root umask of 077 would leave it
            return ""
        if "-c" in cmd:                                              # the report of what the runtime holds
            venv = Path(cmd[0]).parent.parent
            imports = {n: self.broken.get(n) if n in self.installed else f"ModuleNotFoundError: No module named '{n}'"
                       for n in ("numpy", "pandas")}
            return json.dumps({"python": "3.14", "purelib": str(venv / "lib" / "python3.14" / "site-packages"),
                               "packages": {n: self.installed.get(n) for n in cmd[cmd.index("-c") + 2:]},
                               "imports": imports})
        if cmd[1:3] == ["pip", "install"]:
            if "--reinstall" in cmd and self.reinstall_repairs:
                self.broken.clear()
            self.requirements = Path(cmd[cmd.index("-r") + 1]).read_text().splitlines()
            for line in self.requirements:
                name, version = line.split(";")[0].strip().split("==")
                if "< '3.12'" not in line:                           # the pin for the Python this runtime has
                    self.installed[name] = version
            return ""
        if cmd[0] == "useradd":
            self.users[cmd[-1]] = (990, 990)
            return ""
        if "compileall" in cmd:
            return ""
        raise AssertionError(f"unexpected command: {cmd}")

    def is_root(self):
        return self.root

    def find_user(self, name):
        return self.users.get(name)

    def chown(self, path, uid, gid):
        self.owners[str(path)] = (uid, gid)

    def owner(self, path):
        return self.owners.get(str(path), (12345, 12345))

    def blocked_for_others(self, path):
        return self.blocked.get(str(path))

    def which(self, name):
        return self.uv


def started(system, what):
    return [c for c in system.commands if what in c]


def test_locked_packages_are_numpy_and_pandas_with_what_they_need_and_nothing_else():
    packages = runtime_packages(LOCK)
    assert {"numpy", "pandas"} <= set(packages) and "python-dateutil" in packages
    assert not {"pyarrow", "boto3", "botocore", "matplotlib", "pyyaml", "requests"} & set(packages)
    import tomllib
    locked = {}
    for p in tomllib.loads(LOCK.read_text())["package"]:
        locked.setdefault(p["name"], set()).add(p["version"])
    assert all({v for v, _m in versions} == locked[name] for name, versions in packages.items())
    lines = requirement_lines(packages)
    assert all("==" in line for line in lines) and any(line.startswith("pandas==") for line in lines)
    numpy_lines = [line for line in lines if line.startswith("numpy==")]
    if len(numpy_lines) > 1:                         # two pins: each must say which Python it is for
        assert all(" ; " in line and "python_full_version" in line for line in numpy_lines)
    with pytest.raises(SetupError, match="checkout"):
        runtime_packages(LOCK.parent / "no-such.lock")


def test_setup_builds_the_runtime_creates_the_user_and_says_what_it_did(tmp_path):
    system, said = FakeSystem(), []
    target = tmp_path / "runtime"
    info = setup_runner(target, "research-runner", python="/usr/bin/python3", system=system, say=said.append)

    venv, site = target / "venv", target / "venv" / "lib" / "python3.14" / "site-packages"
    assert started(system, "venv") == [["/usr/bin/python3", "-m", "venv", "--without-pip", str(venv)]]
    install, = started(system, "install")
    assert install[:5] == ["/fake/bin/uv", "pip", "install", "--python", str(venv / "bin" / "python")]
    assert "--no-deps" in install and install[install.index("--only-binary") + 1] == ":all:"
    assert system.requirements == requirement_lines(runtime_packages(LOCK))
    assert not any("pyarrow" in line for line in system.requirements)
    assert started(system, "useradd") == [["useradd", "--system", "--no-create-home", "--home-dir", "/nonexistent",
                                           "--shell", "/usr/sbin/nologin", "--user-group", "research-runner"]]
    assert len(started(system, "compileall")) == 1

    # the sandbox-side package, and only that, is copied from the engine
    package = site / "research_sandbox"
    assert sorted(p.name for p in package.iterdir()) == [
        "__init__.py", "child.py", "exchange_days.py", "fills.py", "later.py", "lockdown.py", "market.py",
        "stock_groups.py", "strategy.py", "study.py", "ta.py", "tables.py", "yardstick.py"]
    for f in package.iterdir():
        assert f.read_text() == (REPO_ROOT / "engine" / "sandbox" / f.name).read_text()
        assert "from .." not in f.read_text() and "import engine" not in f.read_text()    # it stands alone
    assert not (site / "engine").exists()

    # jobs directory: root's, the runner's group may pass through, nobody else
    jobs = target / "jobs"
    assert system.owners[str(jobs)] == (0, 990) and stat.S_IMODE(jobs.stat().st_mode) == 0o710
    assert stat.S_IMODE(target.stat().st_mode) == 0o755
    assert stat.S_IMODE((venv / "bin" / "python").stat().st_mode) == 0o755       # opened for the runner user
    assert info == {"runtime_dir": str(target), "user": "research-runner", "uid": 990, "gid": 990,
                    "jobs_dir": str(jobs), "python": "3.14", "packages": system.installed}
    text = "\n".join(said)
    for expected in (f"folder {target}: created", f"virtual environment {venv}: created from /usr/bin/python3",
                     "packages: installed (", "package research_sandbox: installed", "user research-runner: created (uid 990, gid 990)",
                     f"jobs directory {jobs}: created (owner root, group 990, mode 710)",
                     f"runtime_dir: {target}", "user: research-runner", "research check-runner"):
        assert expected in text, expected


def test_setup_is_idempotent(tmp_path):
    system, first, second = FakeSystem(), [], []
    target = tmp_path / "runtime"
    setup_runner(target, "research-runner", system=system, say=first.append)
    before = {str(p): (p.stat().st_mtime_ns if p.is_file() else None) for p in sorted(target.rglob("*"))
              if p.name != "requirements.txt"}
    commands = len(system.commands)
    again = setup_runner(target, "research-runner", system=system, say=second.append)
    after = {str(p): (p.stat().st_mtime_ns if p.is_file() else None) for p in sorted(target.rglob("*"))
             if p.name != "requirements.txt"}
    assert after == before                                         # nothing rebuilt, nothing rewritten
    new = system.commands[commands:]
    assert not [c for c in new if "venv" in c or c[0] == "useradd"]
    assert again["uid"] == 990
    text = "\n".join(second)
    for expected in ("already present", "packages: already present (", "package research_sandbox: unchanged",
                     "already readable", "user research-runner: already exists (uid 990, gid 990)", "already in place"):
        assert expected in text, expected
    assert not [line for line in second if "created" in line or ": installed" in line or "copied" in line]

    # a changed sandbox file, a loosened jobs directory: put right, and said
    (target / "venv" / "lib" / "python3.14" / "site-packages" / "research_sandbox" / "ta.py").write_text("# old\n")
    os.chmod(target / "jobs", 0o777)
    third = []
    setup_runner(target, "research-runner", system=system, say=third.append)
    assert "package research_sandbox: updated" in third and any("jobs: corrected" in line for line in third)
    assert stat.S_IMODE((target / "jobs").stat().st_mode) == 0o710


def test_a_runtime_whose_packages_do_not_import_is_repaired_or_refused(tmp_path):
    """Metadata can say numpy and pandas are installed while their files are incomplete. Setup
    asks the runtime's own interpreter to import them, installs again over what is there, and
    fails if they still do not import: better here than at the start of every job."""
    system, said = FakeSystem(), []
    target = tmp_path / "runtime"
    setup_runner(target, "research-runner", system=system, say=said.append)
    assert len(started(system, "install")) == 1 and not started(system, "--reinstall")

    system.broken = {"pandas": "ImportError: cannot import name 'lib' from 'pandas._libs'"}
    again = []
    info = setup_runner(target, "research-runner", system=system, say=again.append)
    assert len(started(system, "--reinstall")) == 1 and started(system, "--reinstall")[0][-1] == "--reinstall"
    line, = [t for t in again if t.startswith("packages:")]
    assert line.startswith("packages: installed again, because pandas cannot be imported (ImportError: cannot import name 'lib'")
    assert info["packages"] == system.installed and system.broken == {}

    # an ordinary run afterwards installs nothing again
    setup_runner(target, "research-runner", system=system, say=lambda _line: None)
    assert len(started(system, "--reinstall")) == 1

    # still broken after installing again: setup fails and names the import
    system.broken = {"numpy": "ImportError: libopenblas.so: cannot open shared object file", "pandas": "ImportError: numpy"}
    system.reinstall_repairs = False
    with pytest.raises(SetupError) as e:
        setup_runner(target, "research-runner", system=system, say=lambda _line: None)
    text = str(e.value)
    assert "numpy cannot be imported (ImportError: libopenblas.so" in text and "pandas cannot be imported" in text
    assert f"remove {target / 'venv'} and run setup-runner again" in text
    assert len(started(system, "--reinstall")) == 2
    assert not started(system, "useradd")[1:]                    # and it stopped there: no later step ran again


def test_copying_a_package_removes_the_metadata_of_the_version_that_was_there(tmp_path):
    """Copy mode adds the engine's `<name>-<version>.dist-info`. If an older version's stayed
    beside it, the runtime could report either version. (Tried on two small packages the
    engine's environment always holds: one the runtime needs, one that comes with pytest.)"""
    from importlib import metadata

    def stale(folder, name, version):
        d = site / folder
        d.mkdir(parents=True)
        (d / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
        return d

    site = tmp_path / "site-packages"
    old = stale("iniconfig-0.0.1.dist-info", "iniconfig", "0.0.1")
    other_spelling = stale("Python.Dateutil-0.1.dist-info", "python-dateutil", "0.1")     # the same project, spelt another way
    unrelated = stale("iniconfigs-1.0.dist-info", "iniconfigs", "1.0")                    # another project: not touched

    copied = _copy_from_engine(["iniconfig", "python-dateutil", "no-such-package"], site)
    assert copied == [f"iniconfig {metadata.version('iniconfig')}", f"python-dateutil {metadata.version('python-dateutil')}"]
    assert not old.exists() and not other_spelling.exists() and unrelated.is_dir()
    found = sorted((d.metadata["Name"].lower().replace("_", "-"), d.version) for d in metadata.distributions(path=[str(site)]))
    assert found == [("iniconfig", metadata.version("iniconfig")), ("iniconfigs", "1.0"),
                     ("python-dateutil", metadata.version("python-dateutil"))]
    assert (site / "iniconfig" / "__init__.py").is_file() and (site / "dateutil" / "__init__.py").is_file()
    # copying again changes nothing
    assert _copy_from_engine(["iniconfig"], site) == copied[:1]
    assert len(list(site.glob("iniconfig-*.dist-info"))) == 1


def test_an_existing_user_is_used_and_never_recreated(tmp_path):
    system = FakeSystem(users={"sandbox": (4242, 4343)})
    info = setup_runner(tmp_path / "rt", "sandbox", system=system, say=lambda _line: None)
    assert not started(system, "useradd") and (info["uid"], info["gid"]) == (4242, 4343)
    assert system.owners[str(tmp_path / "rt" / "jobs")] == (0, 4343)


def test_setup_refuses_what_it_should(tmp_path):
    quiet = lambda _line: None  # noqa: E731
    with pytest.raises(SetupError, match="must be run as root"):
        setup_runner(tmp_path / "a", "research-runner", system=FakeSystem(root=False), say=quiet)
    assert not (tmp_path / "a").exists()
    with pytest.raises(SetupError, match="outside the repository"):
        setup_runner(REPO_ROOT / "runtime", "research-runner", system=FakeSystem(), say=quiet)
    assert not (REPO_ROOT / "runtime").exists()
    with pytest.raises(SetupError, match="must not be root"):
        setup_runner(tmp_path / "b", "root", system=FakeSystem(users={"root": (0, 0)}), say=quiet)
    with pytest.raises(SetupError, match="plain name"):
        setup_runner(tmp_path / "c", "bad name; rm", system=FakeSystem(), say=quiet)
    with pytest.raises(SetupError, match="no interpreter"):
        setup_runner(tmp_path / "d", "research-runner", python=str(tmp_path / "absent"), system=FakeSystem(), say=quiet)
    hidden = FakeSystem(blocked={os.path.realpath("/usr/bin/python3"): "/usr cannot be entered by other users",
                                 "/usr/bin/python3": "/usr cannot be entered by other users"})
    with pytest.raises(SetupError, match="readable by the runner user"):
        setup_runner(tmp_path / "e", "research-runner", system=hidden, say=quiet)
    with pytest.raises(SetupError, match="uv was not found"):
        setup_runner(tmp_path / "f", "research-runner", system=FakeSystem(uv=None), say=quiet)
    private = FakeSystem(blocked={str(tmp_path / "g"): f"{tmp_path} cannot be entered by other users"})
    with pytest.raises(SetupError, match="reachable by the runner user"):
        setup_runner(tmp_path / "g", "research-runner", system=private, say=quiet)
    assert not [c for c in private.commands if "venv" in c]          # refused before anything was built


def test_blocked_for_others_follows_ordinary_permissions(tmp_path):
    assert blocked_for_others(Path("/")) is None
    private = tmp_path / "private"
    private.mkdir(mode=0o700)
    (private / "file").write_text("x")
    os.chmod(private / "file", 0o644)
    assert "cannot be entered by other users" in blocked_for_others(private / "file")
    assert blocked_for_others(Path("/usr/bin/python3")) is None or not Path("/usr/bin/python3").exists()


# ---------- the real thing: a runtime in a temporary directory, jobs run as `nobody` ----------

@pytest.fixture(scope="module")
def unprivileged_runtime():
    """A real runtime built from the system interpreter with the engine's own numpy and pandas
    copied in, for the existing user `nobody`. No user is created and nothing is downloaded."""
    support = lockdown.support()
    if not support["ok"]:
        pytest.skip("runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(support["missing"]))
    if os.geteuid() != 0:
        pytest.skip("switching to an unprivileged user needs root")
    try:
        pwd.getpwnam("nobody")
    except KeyError:
        pytest.skip("this machine has no user named nobody")
    base = Path(tempfile.mkdtemp(prefix="research-runner-test-"))
    try:
        os.chmod(base, 0o755)
        blocked = blocked_for_others(base)
        if blocked:
            pytest.skip(f"no readable runtime can be built: {blocked}")
        said = []
        try:
            info = setup_runner(base / "runtime", "nobody", copy_from_engine=True, say=said.append)
        except SetupError as e:
            pytest.skip(f"no readable runtime can be built: {e}")
        yield base, info, said
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_child_runs_as_the_configured_unprivileged_user(unprivileged_runtime):
    base, info, said = unprivileged_runtime
    nobody = pwd.getpwnam("nobody")
    assert (info["uid"], info["gid"]) == (nobody.pw_uid, nobody.pw_gid) and nobody.pw_uid != 0
    assert "user nobody: already exists" in "\n".join(said) and "packages: copied from the engine's environment" in "\n".join(said)
    runtime = Path(info["runtime_dir"])
    site = next((runtime / "venv" / "lib").glob("python*/site-packages"))
    held = {p.name for p in site.iterdir()}
    assert {"numpy", "pandas", "research_sandbox"} <= held
    assert not {"pyarrow", "engine", "boto3", "botocore", "yaml", "matplotlib"} & held

    config = RunnerConfig.from_mapping({"runtime_dir": str(runtime), "user": "nobody"}, base / "unused")
    assert config.jobs_dir == runtime / "jobs"
    runner = Runner(config)
    data = JobData.from_frames(*two_fund_market(60, calendar=False), "disguised")

    # a root-only file beside the runtime: ordinary permissions already keep `nobody` out of it
    secret = base / "root-only.txt"
    secret.write_text("for root's eyes\n")
    os.chmod(secret, 0o600)
    probe = ("import os\n"
             "def probe(data):\n"
             "    out = {'uid': os.getuid(), 'euid': os.geteuid(), 'gid': os.getgid(), 'groups': os.getgroups()}\n"
             "    for name, attempt in (('setuid', lambda: os.setuid(0)), ('setgid', lambda: os.setgid(0)),\n"
             f"                          ('read', lambda: open({str(secret)!r}).read())):\n"
             "        try:\n            attempt()\n            out[name] = 'worked'\n"
             "        except OSError as e:\n            out[name] = type(e).__name__\n"
             "    return out\n")
    result = runner.run("probe", probe, data)
    assert result.ok, result.error
    assert result.payload["value"] == {"uid": nobody.pw_uid, "euid": nobody.pw_uid, "gid": nobody.pw_gid, "groups": [],
                                       "setuid": "PermissionError", "setgid": "PermissionError", "read": "PermissionError"}
    assert result.lockdown["uid"] == nobody.pw_uid and result.lockdown["gid"] == nobody.pw_gid and result.lockdown["groups"] == []
    assert result.lockdown["landlock_files"] and result.lockdown["seccomp"] and result.lockdown["no_new_privs"]

    # ordinary work still runs, from the runtime's own interpreter
    signal = runner.run("signal", "def signal(data):\n    return ta.sma(data.series('AAA'), 5)\n", data)
    assert signal.ok and signal.arrays["signal"].shape == (60,), signal.error
    assert runner.describe()["interpreter"] == str(runtime / "venv" / "bin" / "python")

    # every hostile probe is blocked in this configuration too, and no job directory is left behind
    report = check_runner(runner)
    assert report["ok"], [p for p in report["probes"] if not p["blocked"]]
    assert report["layers"]["uid"] == nobody.pw_uid
    jobs = runtime / "jobs"
    assert list(jobs.iterdir()) == []
    st = jobs.stat()
    assert (st.st_uid, st.st_gid, stat.S_IMODE(st.st_mode)) == (0, nobody.pw_gid, 0o710)

    # without the runtime, the engine's private interpreter is not offered to another user
    with pytest.raises(RunnerError, match="needs a runtime"):
        Runner(RunnerConfig(jobs_dir=jobs, user="nobody")).run("signal", "def signal(data):\n    return 1\n", data)
    assert sys.version_info[:2] == tuple(int(x) for x in info["python"].split("."))


def test_a_command_that_never_ends_is_stopped(monkeypatch):
    monkeypatch.setattr(runner_setup, "COMMAND_SECONDS", 0.2)
    with pytest.raises(SetupError, match="did not end within 0.2 seconds"):
        System().run(["sleep", "60"])
