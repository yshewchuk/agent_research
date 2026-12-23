"""The runner: what submitted code can and cannot do, and how its results are treated.

These tests need x86_64 Linux with Landlock and seccomp. Elsewhere they are skipped with the
reason shown (run pytest with -rs), because there the runner refuses to run anything.
"""
import os
import platform
import subprocess
import threading

import numpy as np
import pytest

from engine import runner as runner_module
from engine.runner import (JobData, Limits, Runner, RunnerConfig, RunnerError, _BadOutput, _read_limited,
                           output_problem)
from engine.runnercheck import PROBES, run_probe
from engine.sandbox import lockdown, ta
from tests.synth import two_fund_market

SUPPORT = lockdown.support()
needs_sandbox = pytest.mark.skipif(
    not SUPPORT["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(SUPPORT["missing"]))


@pytest.fixture
def runner(tmp_path):
    return Runner(RunnerConfig(jobs_dir=tmp_path / "jobs", limits=Limits(wall_seconds=30)))


@pytest.fixture(scope="module")
def data():
    return JobData.from_frames(*two_fund_market(80), "real")


def probe(runner, data, body: str):
    """Run `body` (statements that fill the dict `out`) inside the sandbox and return `out`."""
    code = "import os, socket\ndef probe(data):\n    out = {}\n" + "".join(
        f"    {line}\n" for line in body.strip().splitlines()) + "    return out\n"
    r = runner.run("probe", code, data)
    assert r.ok, r.error
    return r.payload["value"]


def processes_of_jobs_under(folder) -> list[str]:
    """Process ids whose command line names a job directory under `folder`. A job's child is
    started with its job directory as an argument, so this finds this test's own children and
    no one else's (other test runs may be using the machine at the same time)."""
    mark, found = str(folder).encode(), []
    for pid in os.listdir("/proc"):
        if pid.isdigit():
            try:
                if mark in open(f"/proc/{pid}/cmdline", "rb").read():
                    found.append(pid)
            except OSError:
                pass                                  # it ended while we looked
    return found


ATTEMPT = '''
def attempt(fn):
    try:
        fn()
    except BaseException as e:
        return type(e).__name__
    return "worked"
'''


# ---------- ordinary use ----------

@needs_sandbox
def test_signal_values_come_back_as_one_number_per_bar(runner, data):
    r = runner.run("signal", "def signal(data):\n    return ta.zscore(data.series('AAA'), 10), {'last': 1.5}\n", data)
    assert r.ok and r.payload == {"extras": {"last": 1.5}}
    expected = ta.zscore(data.market().view().series("AAA"), 10).to_numpy()
    np.testing.assert_array_equal(r.arrays["signal"], expected)
    assert r.arrays["signal"].dtype == np.float64 and r.arrays["signal"].shape == (80,)


@needs_sandbox
def test_all_layers_are_reported_active_before_any_code_runs(runner, data):
    r = runner.run("probe", "def probe(data):\n    return {}\n", data)
    s = r.lockdown
    assert s["no_new_privs"] and s["capabilities_dropped"] and s["landlock_files"] and s["seccomp"]
    assert s["landlock_abi"] == SUPPORT["landlock_abi"] and s["bars"] == 80
    assert s["landlock_network_rules"] == (SUPPORT["landlock_abi"] >= 4)
    assert s["landlock_scoping"] == (SUPPORT["landlock_abi"] >= 6)
    assert s["limits"]["core_bytes"] == 0 and s["limits"]["open_files"] == 64
    assert s["limits"]["file_bytes"] == 64 * 1024 * 1024


@needs_sandbox
def test_errors_give_type_truncated_message_and_line(runner, data):
    r = runner.run("signal", "def signal(data):\n    x = 1\n    raise ValueError('boom ' * 200)\n", data)
    assert not r.ok and r.error["type"] == "ValueError" and r.error["line"] == 3
    assert len(r.error["message"]) == 300 and r.error["message"].startswith("boom boom")
    r = runner.run("signal", "def signal(data):\n    return data.series('AAA') +\n", data)
    assert r.error["type"] == "SyntaxError" and r.error["line"] == 2
    r = runner.run("signal", "x = 1\n", data)
    assert r.error["type"] == "NameError" and "signal(data)" in r.error["message"]
    r = runner.run("signal", "def helper(s):\n    return s.nope\ndef signal(data):\n    return helper(data.series('AAA'))\n", data)
    assert r.error["type"] == "AttributeError" and r.error["line"] == 2
    r = runner.run("signal", "import sys\ndef signal(data):\n    sys.exit(0)\n", data)
    assert not r.ok and r.error["type"] == "SystemExit"


@needs_sandbox
def test_standard_output_is_not_returned(runner, data, capfd):
    r = runner.run("signal", "import sys\ndef signal(data):\n    print('LEAK-OUT ' * 50)\n"
                             "    print('LEAK-ERR', file=sys.stderr)\n    return data.series('AAA')\n", data)
    assert r.ok
    out = capfd.readouterr()
    assert "LEAK" not in out.out + out.err
    assert "LEAK" not in repr(r.payload) + repr(r.lockdown) + repr(r.error)


@needs_sandbox
def test_signal_output_must_line_up_with_the_bars(runner, data):
    ok = runner.run("signal", "def signal(data):\n    return data.series('AAA').iloc[10:]\n", data)
    assert ok.ok and np.isnan(ok.arrays["signal"][:10]).all() and np.isfinite(ok.arrays["signal"][10:]).all()
    for body, kind in (("return 3.0", "TypeError"), ("return pd.Series([1.0, 2.0])", "ValueError"),
                       ("return data.series('AAA').astype(str) + 'x'", "TypeError"),
                       ("return data.series('AAA'), [1, 2]", "TypeError"),
                       ("return data.series('AAA'), {'a': 'text'}", "TypeError")):
        r = runner.run("signal", f"def signal(data):\n    {body}\n", data)
        assert not r.ok and r.error["type"] == kind, (body, r.error)


@needs_sandbox
def test_explore_returns_a_small_table_and_refuses_a_large_one(runner, data):
    r = runner.run("explore", "def explore(data):\n    f = data.frame('close').pct_change().corr()\n"
                              "    f['note'] = 'n' * 100\n    return f\n", data)
    assert r.ok
    t = r.payload["table"]
    assert t["columns"] == ["AAA", "BBB", "note"] and t["index"] == ["AAA", "BBB"]
    assert t["rows"][0][0] == pytest.approx(1.0) and t["rows"][0][2] == "n" * 39 + "\u2026"   # cut, and it shows
    r = runner.run("explore", "def explore(data):\n    return data.frame('close')\n", data)   # 80 x 2 cells: fine
    assert r.ok and len(r.payload["table"]["rows"]) == 80
    assert r.payload["table"]["index"][0] == "2021-01-04"
    r = runner.run("explore", "def explore(data):\n    return data.frame('close').T.reindex(columns=data.days).T"
                              ".assign(c=1, d=2, e=3, f=4)\n", data)                      # 80 x 6 = 480 cells
    assert not r.ok and r.error["type"] == "ValueError" and "at most 400" in r.error["message"]
    r = runner.run("explore", "def explore(data):\n    return {'mean': 1.5, 'count': 3}\n", data)
    assert r.payload["table"] == {"columns": ["value"], "index": ["mean", "count"], "rows": [[1.5], [3]]}


@needs_sandbox
def test_chart_returns_named_series_and_at_most_six(runner, data):
    r = runner.run("chart", "def chart(data):\n    a = data.series('AAA')\n"
                            "    return {'price': a, 'average': ta.sma(a, 5)}\n", data)
    assert r.ok and r.payload["names"] == ["price", "average"] and set(r.arrays) == {"series_0", "series_1"}
    assert r.arrays["series_1"].shape == (80,)
    r = runner.run("chart", "def chart(data):\n    return {str(i): data.series('AAA') for i in range(7)}\n", data)
    assert not r.ok and "at most 6" in r.error["message"]


# ---------- isolation ----------

@needs_sandbox
@pytest.mark.parametrize("p", PROBES, ids=lambda p: p.name)
def test_hostile_probe_is_blocked(runner, tmp_path_factory, p):
    """Each probe tries one thing that must not work: read a planted secret, a system file or
    the parent's environment; list directories outside the job; open TCP, UDP and unix sockets;
    change a file's mode; write outside the output directory; start a process; signal the parent;
    exceed the memory, time and processor limits."""
    planted = tmp_path_factory.mktemp("planted")
    os.chmod(planted, 0o777)               # ordinary permissions would allow it: only the sandbox refuses
    secret = planted / "secret.txt"
    secret.write_text("planted secret\n")
    os.chmod(secret, 0o666)
    result = run_probe(runner, p, secret, planted)
    assert result["blocked"], result
    assert sorted(f.name for f in planted.iterdir()) == ["secret.txt"]


@needs_sandbox
def test_time_limit_kills_the_whole_process_group(tmp_path, data):
    r = Runner(RunnerConfig(jobs_dir=tmp_path / "jobs", limits=Limits(wall_seconds=1.5)))
    res = r.run("probe", "import threading\ndef probe(data):\n    threading.Thread(target=lambda: [None for _ in iter(int, 1)]).start()\n"
                         "    while True:\n        pass\n", data)
    assert not res.ok and res.error["type"] == "TimeLimit"
    assert processes_of_jobs_under(tmp_path) == []
    assert list((tmp_path / "jobs").iterdir()) == []


SLOW_START = "import time; time.sleep({seconds})\n"


@needs_sandbox
def test_the_time_limit_counts_from_when_the_code_starts_not_from_when_python_does(tmp_path, data, monkeypatch):
    """Starting Python, importing numpy and pandas, loading the data and locking down take time
    that has nothing to do with the submitted code. Here that part is made to take over a second,
    longer than the whole time limit, and a harmless job still runs."""
    monkeypatch.setattr(runner_module, "BOOTSTRAP", SLOW_START.format(seconds=1.2) + runner_module.BOOTSTRAP)
    r = Runner(RunnerConfig(jobs_dir=tmp_path / "jobs", limits=Limits(wall_seconds=1.0)))
    fine = r.run("probe", "def probe(data):\n    return {'bars': len(data.days)}\n", data)
    assert fine.ok and fine.seconds > 1.2, fine.error
    # code that does not end is still stopped, and it gets the whole limit to itself
    res = r.run("probe", "def probe(data):\n    while True:\n        pass\n", data)
    assert not res.ok and res.error["type"] == "TimeLimit" and res.seconds > 2.2
    assert list((tmp_path / "jobs").iterdir()) == []


@needs_sandbox
def test_a_child_that_is_too_slow_to_start_is_a_runner_error_not_a_time_limit(tmp_path, data, monkeypatch):
    monkeypatch.setattr(runner_module, "BOOTSTRAP", SLOW_START.format(seconds=20) + runner_module.BOOTSTRAP)
    monkeypatch.setattr(runner_module, "STARTUP_SECONDS", 0.5)
    r = Runner(RunnerConfig(jobs_dir=tmp_path / "jobs", limits=Limits(wall_seconds=30)))
    with pytest.raises(RunnerError, match="did not start within 0.5 seconds .* no submitted code ran"):
        r.run("probe", "def probe(data):\n    return {}\n", data)
    assert processes_of_jobs_under(tmp_path) == [] and list((tmp_path / "jobs").iterdir()) == []


def test_a_probe_the_runner_could_not_run_is_reported_as_failed_and_does_not_end_the_check(tmp_path):
    class Failing:
        config = RunnerConfig(jobs_dir=tmp_path)

        def run(self, *a, **kw):
            raise RunnerError("the sandbox did not start within 60 seconds")

    out = run_probe(Failing(), PROBES[0], tmp_path / "secret.txt", tmp_path)
    assert out["blocked"] is False and out["name"] == PROBES[0].name
    assert out["how"] == "the probe could not run: the sandbox did not start within 60 seconds"


@needs_sandbox
def test_the_process_group_is_signalled_only_while_the_child_is_unreaped(tmp_path, data, monkeypatch):
    """Once a child is reaped its pid can be given to another process, and the engine may be
    root. So the group is killed before the child is reaped, never after."""
    seen = []
    real_killpg = os.killpg

    def watched(pid, sig):
        try:
            os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            seen.append("unreaped")
        except ChildProcessError:
            seen.append("reaped")                     # the pid is no longer ours to signal
        return real_killpg(pid, sig)

    monkeypatch.setattr(os, "killpg", watched)
    r = Runner(RunnerConfig(jobs_dir=tmp_path / "jobs", limits=Limits(wall_seconds=1.5)))
    assert r.run("probe", "def probe(data):\n    return {}\n", data).ok                       # ends by itself
    assert not r.run("probe", "def probe(data):\n    raise ValueError('x')\n", data).ok       # fails by itself
    assert r.run("probe", "def probe(data):\n    while True:\n        pass\n", data).error["type"] == "TimeLimit"
    assert seen == ["unreaped", "unreaped", "unreaped"]


def test_waiting_for_a_child_does_not_reap_it():
    child = subprocess.Popen(["/bin/sh", "-c", "exit 7"])
    assert runner_module._ended(child.pid, 10) is True
    os.kill(child.pid, 0)                             # still there as an unreaped child: the pid is not free
    assert child.wait() == 7                          # and its exit status is still to be collected
    slow = subprocess.Popen(["/bin/sleep", "30"])
    try:
        assert runner_module._ended(slow.pid, 0.2) is False
    finally:
        slow.kill()
        slow.wait()


@needs_sandbox
def test_memory_limit_stops_the_job(tmp_path, data):
    r = Runner(RunnerConfig(jobs_dir=tmp_path / "jobs", limits=Limits(wall_seconds=30, memory_mb=256)))
    res = r.run("signal", "def signal(data):\n    big = np.ones(600 * 1024 * 1024 // 8)\n    return data.series('AAA')\n", data)
    assert not res.ok and res.error["type"] in ("MemoryError", "Killed", "Crashed")
    assert res.error["line"] in (2, None)
    fine = r.run("signal", "def signal(data):\n    small = np.ones(50 * 1024 * 1024 // 8)\n    return data.series('AAA')\n", data)
    assert fine.ok


MANY_FILES = ("def probe(data):\n    block = b'x' * (1 << 20)\n    for i in range({files}):\n"
              "        with open('part-%d.bin' % i, 'wb') as fh:\n            for _ in range({mb_each}):\n"
              "                fh.write(block)\n{then}    return {{'files': {files}}}\n")
SPIN = "    while True:\n        pass\n"


@needs_sandbox
def test_total_output_is_limited_across_files_and_the_job_is_stopped(tmp_path, data):
    """Twelve files of 3 MB each: every one is far below the limit on a single file, and
    together they are over the limit on the folder. The job then spins; it is the parent's
    watch on the folder that ends it, long before the time limit."""
    limits = Limits(wall_seconds=30, cpu_seconds=25, file_size_mb=64, output_total_mb=16)
    r = Runner(RunnerConfig(jobs_dir=tmp_path / "jobs", limits=limits))
    res = r.run("probe", MANY_FILES.format(files=12, mb_each=3, then=SPIN), data)
    assert not res.ok and res.error["type"] == "OutputLimit", res.error
    assert res.error["message"] == ("the code wrote more than 16 MB to its output folder; the job was stopped and "
                                    "its output discarded")
    assert res.seconds < 15 and res.lockdown["seccomp"] is True
    assert list((tmp_path / "jobs").iterdir()) == []

    # the same job under the limit is fine, and so is one file as large as the folder may hold
    fine = r.run("probe", MANY_FILES.format(files=5, mb_each=3, then=""), data)
    assert fine.ok and fine.payload["value"] == {"files": 5}
    # a job that writes too much and ends at once, between two looks, is caught by the last look
    quick = r.run("probe", MANY_FILES.format(files=9, mb_each=2, then=""), data)
    assert not quick.ok and quick.error["type"] == "OutputLimit"
    assert list((tmp_path / "jobs").iterdir()) == []


@needs_sandbox
def test_the_number_of_output_files_is_limited(tmp_path, data):
    r = Runner(RunnerConfig(jobs_dir=tmp_path / "jobs", limits=Limits(wall_seconds=30, cpu_seconds=25, output_files=20)))
    code = "def probe(data):\n    for i in range({n}):\n        open('f-%d' % i, 'w').close()\n{then}    return {{}}\n"
    res = r.run("probe", code.format(n=500, then=SPIN), data)
    assert not res.ok and res.error["type"] == "OutputLimit" and res.seconds < 15
    assert res.error["message"].startswith("the code created more than 20 files in its output folder")
    assert r.run("probe", code.format(n=19, then=""), data).ok                  # with result.json: 20 entries
    assert r.run("probe", code.format(n=20, then=""), data).error["type"] == "OutputLimit"
    assert list((tmp_path / "jobs").iterdir()) == []


def test_the_output_folder_is_measured_without_following_links_or_descending(tmp_path):
    limits = Limits(output_total_mb=1, output_files=5)
    out = tmp_path / "output"
    out.mkdir()
    assert output_problem(out, limits) is None
    (out / "a.bin").write_bytes(b"x" * 600_000)
    assert output_problem(out, limits) is None
    # a link to something large elsewhere counts as a link, not as what it points to
    elsewhere = tmp_path / "elsewhere.bin"
    elsewhere.write_bytes(b"x" * 3_000_000)
    (out / "link").symlink_to(elsewhere)
    (out / "dangling").symlink_to(tmp_path / "nothing-here")
    assert output_problem(out, limits) is None
    (out / "b.bin").write_bytes(b"x" * 600_000)
    assert output_problem(out, limits) == "the code wrote more than 1 MB to its output folder"
    (out / "b.bin").unlink()
    # a sparse file counts by its length, although it takes no space
    with open(out / "sparse.bin", "wb") as fh:
        fh.truncate(5_000_000)
    assert output_problem(out, limits) == "the code wrote more than 1 MB to its output folder"
    (out / "sparse.bin").unlink()
    # a directory is a violation in itself, whatever is or is not inside it
    (out / "sub").mkdir()
    assert output_problem(out, limits) == "the code created a directory in its output folder"
    (out / "sub").rmdir()
    for i in range(3):
        (out / f"small-{i}").write_text("")
    assert output_problem(out, limits) == "the code created more than 5 files in its output folder"


@needs_sandbox
def test_environment_is_clean_and_carries_no_secret(runner, data, monkeypatch):
    monkeypatch.setenv("PLANTED_API_TOKEN", "planted-token-value")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    out = probe(runner, data, "out['env'] = dict(os.environ)")
    env = out["env"]
    assert "planted-token-value" not in repr(env) and "proxy.invalid" not in repr(env)
    assert not [k for k in env if "AWS" in k or "PROXY" in k.upper() or "TOKEN" in k or "KEY" in k]
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        assert env[k] == "1"
    assert set(env) == set(runner_module.clean_environment(runner.config.jobs_dir))


@needs_sandbox
def test_descriptors_are_closed_stdin_is_null_and_cwd_is_the_output_directory(runner, data):
    out = probe(runner, data, """
out['cwd'] = os.path.basename(os.getcwd())
out['stdin'] = os.read(0, 10).decode()
fds = []
for fd in range(0, 64):
    try:
        os.fstat(fd)
        fds.append(fd)
    except OSError:
        pass
out['fds'] = fds
out['can_write_here'] = open('note.txt', 'w').write('x')
""")
    assert out["cwd"] == "output" and out["stdin"] == "" and out["fds"] == [0, 1, 2]
    assert out["can_write_here"] == 1


@needs_sandbox
def test_the_jobs_input_cannot_be_read_once_the_code_runs(runner, data):
    """The child loads its input before it locks down and never needs it again, so the submitted
    code is given no access to it: not the tables, not the job settings, not its own source file."""
    out = probe(runner, data, ATTEMPT + """
out['list'] = attempt(lambda: os.listdir('../input'))
out['stat'] = attempt(lambda: os.stat('../input/bars.npz').st_size)
for name in ('bars.npz', 'splits.npz', 'dividends.npz', 'job.json', 'code.py'):
    out[name] = attempt(lambda: open('../input/' + name, 'rb').read(1))
out['numpy'] = attempt(lambda: np.load('../input/bars.npz'))
out['bars'] = len(data.days)
""")
    for name in ("list", "bars.npz", "splits.npz", "dividends.npz", "job.json", "code.py", "numpy"):
        assert out[name] == "PermissionError", (name, out)
    assert out["bars"] == 80                                   # the data itself was loaded, and is there
    # Landlock has no rule for looking at a file's size or dates, so that much of a file whose
    # name is known can still be seen; none of its contents can
    assert out["stat"] == "worked"


@needs_sandbox
def test_allowed_modules_are_not_a_way_out(runner, data):
    """The import allow-list is hygiene. `os` can be reached through pandas, and the kernel still refuses."""
    code = ATTEMPT + """
def probe(data):
    os = pd.io.common.os
    return {"listdir": attempt(lambda: os.listdir("/")), "read": attempt(lambda: open("/etc/hostname").read()),
            "socket": attempt(lambda: __import__("socket").socket()),
            "ctypes": attempt(lambda: __import__("ctypes").CDLL(None).socket(2, 1, 0) == -1 or 1 / 0)}
"""
    r = runner.run("probe", code, data)
    assert r.ok, r.error
    assert r.payload["value"] == {"listdir": "PermissionError", "read": "PermissionError",
                                  "socket": "PermissionError", "ctypes": "worked"}


@needs_sandbox
def test_threads_started_by_submitted_code_are_sandboxed_too(runner, data):
    code = ATTEMPT + """
import threading
def probe(data):
    out = {}
    def work():
        out["read"] = attempt(lambda: open("/etc/passwd").read())
        out["socket"] = attempt(lambda: __import__("socket").socket())
    t = threading.Thread(target=work)
    t.start()
    t.join()
    out["threads_at_start"] = 1
    return out
"""
    r = runner.run("probe", code, data)
    assert r.ok and r.payload["value"]["read"] == "PermissionError" and r.payload["value"]["socket"] == "PermissionError"


@needs_sandbox
def test_child_is_given_only_the_truncated_files(runner, data, monkeypatch):
    """Looked at from the parent, just before the child starts: the files written for a
    truncated job hold nothing after the cut-off. (The code itself cannot read them.)"""
    market = data.market()
    cut = 49
    short = data.truncated(int(market.keys[cut]))
    seen = {}
    real_execute = Runner._execute

    def looking(self, entry, job, ident, limits, bars, columns=None):
        with np.load(job / "input" / "bars.npz", allow_pickle=False) as z:
            seen["rows"], seen["last_day"] = int(len(z["date"])), int(z["date"].max())
        seen["sizes"] = {f.name: f.stat().st_size for f in (job / "input").iterdir()}
        return real_execute(self, entry, job, ident, limits, bars, columns)

    monkeypatch.setattr(Runner, "_execute", looking)
    out = probe(runner, short, "out['days'] = len(data.days)\nout['last'] = int(data.days[-1].toordinal())\n")
    assert out["days"] == cut + 1 and seen["rows"] == 2 * (cut + 1) and seen["last_day"] == int(market.keys[cut])
    assert sorted(seen["sizes"]) == ["bars.npz", "code.py", "dividends.npz", "job.json", "splits.npz"]
    assert seen["sizes"]["bars.npz"] < 8 * 8 * 2 * 80      # too small to hold all 80 bars of both funds


# ---------- the parent never trusts what comes back ----------

@needs_sandbox
def test_parent_does_not_load_a_pickle(runner, data, tmp_path):
    marker = tmp_path / "unpickled.marker"
    code = f"""
class Boom:
    def __reduce__(self):
        return (open, ({str(marker)!r}, "w"))

def signal(data):
    arr = np.empty(len(data.days), dtype=object)
    arr[:] = [Boom() for _ in range(len(arr))]
    np.save("signal.npy", arr, allow_pickle=True)
    np.save = lambda *a, **k: None          # stop the harness from writing the real array
    return data.series("AAA")
"""
    r = runner.run("signal", code, data)
    assert not r.ok and r.error["type"] == "BadOutput"
    assert not marker.exists()
    # the result document itself replaced by a pickle
    code = f"""
import pickle
class Boom:
    def __reduce__(self):
        return (open, ({str(marker)!r}, "w"))

def signal(data):
    pd.io.common.os.write(pd.io.common.os.open("result.json", 65), pickle.dumps(Boom()))
    pd.io.common.os._exit(0)
"""
    r = runner.run("signal", code, data)
    assert not r.ok and r.error["type"] == "BadOutput" and not marker.exists()


@needs_sandbox
@pytest.mark.parametrize("tamper, expect", [
    ("np.save('signal.npy', np.zeros(3)); np.save = lambda *a, **k: None", "BadOutput"),                 # wrong shape
    ("np.save('signal.npy', np.zeros(len(data.days), dtype='float32')); np.save = lambda *a, **k: None", "BadOutput"),
    ("np.save('signal.npy', np.zeros((len(data.days), 2))); np.save = lambda *a, **k: None", "BadOutput"),
    ("open('signal.npy', 'wb').write(b'x' * 10_000_000); np.save = lambda *a, **k: None", "BadOutput"),  # too large
    ("np.save = lambda *a, **k: None", "BadOutput"),                                                      # missing
])
def test_parent_checks_type_shape_and_size_of_arrays(runner, data, tamper, expect):
    r = runner.run("signal", f"def signal(data):\n    {tamper}\n    return data.series('AAA')\n", data)
    assert not r.ok and r.error["type"] == expect


@needs_sandbox
def test_parent_checks_the_result_document(runner, data):
    osmod = "pd.io.common.os"
    for payload in ('{"ok": true, "table": {"columns": ["a"], "index": [1], "rows": [[{"nested": 1}]]}}',
                    '{"ok": true, "table": {"columns": ["a"], "index": [1, 2], "rows": [[1]]}}',
                    '{"ok": true, "table": {"columns": ["a"], "index": [1], "rows": [["' + "x" * 41 + '"]]}}',
                    '[1, 2, 3]', 'not json at all', '{"ok": "yes"}', '{"ok": true, "table": {"columns": 5}}',
                    "[" * 100000):
        code = (f"def explore(data):\n    fd = {osmod}.open('result.json', 65)\n"
                f"    {osmod}.write(fd, {payload!r}.encode())\n    {osmod}._exit(0)\n")
        r = runner.run("explore", code, data)
        assert not r.ok and r.error["type"] == "BadOutput", payload[:40]
    big = (f"def explore(data):\n    fd = {osmod}.open('result.json', 65)\n"
           f"    {osmod}.write(fd, b' ' * 200000)\n    {osmod}._exit(0)\n")
    r = runner.run("explore", big, data)
    assert not r.ok and r.error["type"] == "BadOutput"
    forged = (f"def signal(data):\n    fd = {osmod}.open('result.json', 65)\n"
              f"    {osmod}.write(fd, b'{{\"ok\": false, \"error\": {{\"type\": \"x y\", \"message\": 5, \"line\": \"1\"}}}}')\n"
              f"    {osmod}._exit(0)\n")
    r = runner.run("signal", forged, data)
    assert r.error == {"type": "Error", "message": "", "line": None}
    # a whole number too large for a float, in the free-form result and in a table: refused, not an exception
    huge = "1" + "0" * 400
    for entry, payload in (("signal", '{"ok": true, "extras": {"big": %s}}' % huge),
                           ("signal", '{"ok": true, "extras": {"big": -%s}}' % huge),
                           ("explore", '{"ok": true, "table": {"columns": ["a"], "index": [1], "rows": [[%s]]}}' % huge),
                           ("explore", '{"ok": true, "table": {"columns": [%s], "index": [1], "rows": [[1]]}}' % huge)):
        code = (f"def {entry}(data):\n    fd = {osmod}.open('result.json', 65)\n"
                f"    {osmod}.write(fd, {payload!r}.encode())\n    {osmod}._exit(0)\n")
        r = runner.run(entry, code, data)
        assert not r.ok and r.error["type"] == "BadOutput", (entry, r.error)


def test_numbers_in_results_must_be_finite_and_fit_a_float():
    for good in (0, -3, 2 ** 62, 10 ** 300, 1.5, -1e308):
        assert runner_module._is_number(good), good
    for bad in (10 ** 400, -(10 ** 400), float("inf"), float("nan"), True, "1", None, [1]):
        assert not runner_module._is_number(bad), bad
    with pytest.raises(_BadOutput):
        runner_module._validate("signal", {"ok": True, "extras": {"big": 10 ** 400}}, None, 3)


def test_reading_child_output_refuses_links_special_files_and_large_files(tmp_path):
    secret = tmp_path / "secret"
    secret.write_text("do not read")
    link = tmp_path / "result.json"
    link.symlink_to(secret)
    with pytest.raises(_BadOutput):
        _read_limited(link, 1000)
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    done = []
    t = threading.Thread(target=lambda: done.append(pytest.raises(_BadOutput, _read_limited, fifo, 1000)))
    t.start()
    t.join(5)
    assert done, "reading a FIFO must fail at once, not wait for a writer"
    big = tmp_path / "big"
    big.write_bytes(b"x" * 2000)
    with pytest.raises(_BadOutput):
        _read_limited(big, 1000)
    with pytest.raises(_BadOutput):
        _read_limited(tmp_path / "missing", 1000)
    assert _read_limited(big, 2000) == b"x" * 2000


@needs_sandbox
def test_job_directory_is_always_deleted(runner, data):
    jobs = runner.config.jobs_dir
    runner.run("signal", "def signal(data):\n    return data.series('AAA')\n", data)
    runner.run("signal", "def signal(data):\n    raise RuntimeError('x')\n", data)
    runner.run("signal", "def signal(data):\n    open('junk.bin', 'wb').write(b'0' * 100000)\n    pd.io.common.os._exit(7)\n", data)
    assert list(jobs.iterdir()) == []


# ---------- failing closed ----------

def test_refuses_to_run_where_the_lockdown_is_unavailable(tmp_path, monkeypatch):
    data = JobData.from_frames(*two_fund_market(30), "real")
    started = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: started.append(a) or (_ for _ in ()).throw(AssertionError))
    r = Runner(RunnerConfig(jobs_dir=tmp_path / "jobs"))
    code = "def signal(data):\n    return data.series('AAA')\n"
    with monkeypatch.context() as m:                       # another architecture
        m.setattr(platform, "machine", lambda: "aarch64")
        sup = lockdown.support()
        assert not sup["ok"] and "x86_64" in sup["missing"][0]
        with pytest.raises(RunnerError, match="refusing to run submitted code.*x86_64"):
            r.run("signal", code, data)
        with pytest.raises(lockdown.LockdownError, match="x86_64"):
            lockdown.lock_down([], [], [], 1, 1, 1, 16)    # the child refuses as well, before changing anything
    for name, fn, word in (("landlock_abi", lambda: 0, "Landlock"), ("seccomp_available", lambda: False, "seccomp")):
        with monkeypatch.context() as m:                   # no Landlock; no seccomp
            m.setattr(lockdown, "architecture_supported", lambda: True)
            m.setattr(lockdown, name, fn)
            assert not lockdown.support()["ok"]
            with pytest.raises(RunnerError, match=f"refusing to run submitted code.*{word}"):
                r.run("signal", code, data)
    assert started == [] and not (tmp_path / "jobs").exists()


@needs_sandbox
def test_a_child_that_does_not_report_its_lockdown_is_not_trusted(tmp_path, data, monkeypatch):
    r = Runner(RunnerConfig(jobs_dir=tmp_path / "jobs"))
    # a child that writes a plausible result without ever locking down or reporting
    fake = ("import sys, json, os; job = sys.argv[3]; os.close(int(sys.argv[4])); "
            "open(os.path.join(job, 'output', 'result.json'), 'w').write(json.dumps({'ok': True, 'value': 1}))")
    monkeypatch.setattr(runner_module, "BOOTSTRAP", fake)
    with pytest.raises(RunnerError, match="did not start"):
        r.run("probe", "def probe(data):\n    return {}\n", data)
    assert list((tmp_path / "jobs").iterdir()) == []


def test_lockdown_refuses_a_process_with_more_than_one_thread(monkeypatch):
    monkeypatch.setattr(lockdown, "architecture_supported", lambda: True)
    monkeypatch.setattr(lockdown, "thread_count", lambda: 2)
    monkeypatch.setattr(lockdown, "apply_rlimits", lambda *a: (_ for _ in ()).throw(AssertionError("must stop first")))
    with pytest.raises(lockdown.LockdownError, match="2 threads"):
        lockdown.lock_down([], [], [], 1, 1, 1, 16)


def test_user_switch_needs_root_a_real_user_and_a_runtime(tmp_path):
    with pytest.raises(RunnerError, match="does not exist"):
        Runner(RunnerConfig(jobs_dir=tmp_path, user="no-such-user-xyz"))._identity()
    with pytest.raises(RunnerError, match="must not be root"):
        Runner(RunnerConfig(jobs_dir=tmp_path, user="root"))._identity()
    if os.geteuid() == 0:
        with pytest.raises(RunnerError, match="needs a runtime"):
            Runner(RunnerConfig(jobs_dir=tmp_path, user="nobody"))._identity()
    else:
        with pytest.raises(RunnerError, match="not running as root"):
            Runner(RunnerConfig(jobs_dir=tmp_path, user="nobody"))._identity()
    with pytest.raises(RunnerError, match="no runtime at"):
        Runner(RunnerConfig(jobs_dir=tmp_path, runtime_dir=tmp_path / "absent"))._command(tmp_path, 3)


def test_runner_config_from_mapping_and_defaults(tmp_path):
    c = RunnerConfig.from_mapping({}, tmp_path / "jobs")
    assert c.runtime_dir is None and c.user is None and c.jobs_dir == tmp_path / "jobs"
    assert c.limits == Limits()
    c = RunnerConfig.from_mapping({"runtime_dir": "/opt/x", "user": "u", "limits": {"wall_seconds": 5, "memory_mb": 99}},
                                  tmp_path / "jobs")
    assert str(c.runtime_dir) == "/opt/x" and c.user == "u" and str(c.jobs_dir) == "/opt/x/jobs"
    assert c.limits.wall_seconds == 5.0 and c.limits.memory_mb == 99 and c.limits.cpu_seconds == 30
    assert c.limits.output_total_mb == 256 and c.limits.output_files == 64               # the defaults
    c = RunnerConfig.from_mapping({"limits": {"output_total_mb": 32, "output_files": 10}}, tmp_path / "jobs")
    assert c.limits.output_total_mb == 32 and c.limits.output_files == 10
    assert c.limits.as_dict()["output_total_mb"] == 32 and c.limits.as_dict()["output_files"] == 10
    for bad in ({"output_total_mb": 0}, {"output_files": 3}):
        with pytest.raises(RunnerError, match="output_total_mb must be at least 1"):
            RunnerConfig.from_mapping({"limits": bad}, tmp_path / "jobs")
    c = RunnerConfig.from_mapping({"runtime_dir": "/opt/x", "user": "u", "jobs_dir": "/srv/j"}, tmp_path)
    assert str(c.jobs_dir) == "/srv/j"
