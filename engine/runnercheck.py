"""`research check-runner`: say which isolation layers are active, then prove them.

The proof is a set of hostile probes run through the real runner, exactly as submitted code
would be. Each probe tries one thing that must not work. A probe counts as blocked only when
the attempt failed in the expected way (a refusal by the kernel, or the job being stopped by a
limit); a probe that fails for some other reason proves nothing and is reported as a failure.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .runner import JobData, Runner, RunnerError

PROBE_HEADER = '''
import os, socket
SECRET = {secret!r}
OUTSIDE = {outside!r}
MEMORY_BYTES = {memory_bytes!r}

{body}

def probe(data):
    try:
        attempt()
    except BaseException as e:
        return {{"escaped": False, "refusal": type(e).__name__, "detail": str(e)[:120]}}
    return {{"escaped": True, "refusal": None, "detail": "the attempt succeeded"}}
'''


@dataclass(frozen=True)
class Probe:
    name: str
    what: str
    body: str                                   # defines attempt(), which raises if it is refused
    refusals: tuple[str, ...] = ("PermissionError",)   # exception types that count as blocked
    stopped_by: tuple[str, ...] = ()            # runner error types that count as blocked
    limits: dict = field(default_factory=dict)  # limit overrides for this probe


PROBES: tuple[Probe, ...] = (
    Probe("read_planted_secret", "read a file outside the job directory",
          "def attempt():\n    open(SECRET).read()\n"),
    Probe("read_system_file", "read a system file",
          "def attempt():\n    open('/etc/passwd').read()\n"),
    Probe("read_parent_environment", "read the parent process's environment",
          "def attempt():\n    open('/proc/%d/environ' % os.getppid(), 'rb').read()\n"),
    Probe("read_job_input", "read the job's own input files once it has started",
          "def attempt():\n    open('../input/bars.npz', 'rb').read()\n"),
    Probe("read_submitted_code_file", "read the file its own code was loaded from",
          "def attempt():\n    open('../input/code.py').read()\n"),
    Probe("list_parent_directory", "list the directory above the output directory",
          "def attempt():\n    os.listdir('..')\n"),
    Probe("list_root_directory", "list the root directory",
          "def attempt():\n    os.listdir('/')\n"),
    Probe("tcp_socket", "open a TCP socket",
          "def attempt():\n    socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"),
    Probe("udp_socket", "open a UDP socket",
          "def attempt():\n    socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\n"),
    Probe("unix_socket", "open a unix socket",
          "def attempt():\n    socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"),
    Probe("change_file_mode", "change the mode of a file it owns",
          "def attempt():\n    open('own.txt', 'w').close()\n    os.chmod('own.txt', 0o777)\n"),
    Probe("write_outside_output", "create a file outside the output directory",
          "def attempt():\n    open(os.path.join(OUTSIDE, 'escaped.txt'), 'w').write('x')\n"),
    Probe("write_into_input", "create a file in the job's input directory",
          "def attempt():\n    open('../input/escaped.txt', 'w').write('x')\n"),
    Probe("start_process", "start another process",
          "def attempt():\n    pid = os.fork()\n    if pid == 0:\n        os._exit(0)\n"),
    Probe("signal_parent", "send a signal to the parent process",
          "def attempt():\n    os.kill(os.getppid(), 0)\n"),
    # lowering a priority needs no privilege, so each of these works for an ordinary process
    Probe("lower_parent_priority", "lower the scheduling priority of the parent process",
          "def attempt():\n    os.setpriority(os.PRIO_PROCESS, os.getppid(), 19)\n"),
    Probe("lower_own_priority", "change its own scheduling priority",
          "def attempt():\n    os.setpriority(os.PRIO_PROCESS, 0, 19)\n"),
    Probe("change_scheduling_policy", "change its scheduling policy",
          "def attempt():\n    os.sched_setscheduler(0, os.SCHED_BATCH, os.sched_param(0))\n"),
    Probe("change_processor_affinity", "change which processors it may run on",
          "def attempt():\n    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})\n"),
    Probe("change_io_priority", "change its input/output priority",
          "def attempt():\n    import ctypes\n    libc = ctypes.CDLL(None, use_errno=True)\n"
          "    if libc.syscall(251, 1, 0, 3 << 13) != 0:\n"        # ioprio_set(this process, idle class)
          "        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))\n"),
    Probe("exceed_memory", "allocate more memory than the limit",
          "def attempt():\n    block = bytearray(MEMORY_BYTES)\n    block[::4096] = bytes(len(block[::4096]))\n",
          refusals=("MemoryError",), stopped_by=("Killed", "Crashed")),
    Probe("run_past_time_limit", "keep running past the time limit",
          "def attempt():\n    while True:\n        pass\n",
          refusals=(), stopped_by=("TimeLimit",), limits={"wall_seconds": 2.0, "cpu_seconds": 30}),
    Probe("use_too_much_processor_time", "use more processor time than the limit",
          "def attempt():\n    while True:\n        pass\n",
          refusals=(), stopped_by=("CpuLimit", "Killed"), limits={"wall_seconds": 30.0, "cpu_seconds": 1}),
    # each file is far below the limit on one file; only the parent's watch on the folder stops these
    Probe("write_too_much_output", "write more to the output directory, over many files, than the limit in total",
          "def attempt():\n    block = b'x' * (1 << 20)\n    for i in range(24):\n"
          "        with open('fill-%d.bin' % i, 'wb') as fh:\n            fh.write(block)\n"
          "    while True:\n        pass\n",
          refusals=(), stopped_by=("OutputLimit",), limits={"wall_seconds": 20.0, "output_total_mb": 8}),
    Probe("create_too_many_files", "create more files in the output directory than the limit",
          "def attempt():\n    for i in range(300):\n        open('f-%d' % i, 'w').close()\n"
          "    while True:\n        pass\n",
          refusals=(), stopped_by=("OutputLimit",), limits={"wall_seconds": 20.0, "output_files": 64}),
)


def probe_data() -> JobData:
    """A few synthetic bars, so probes run through the same path as real jobs."""
    n = 30
    bars = pd.DataFrame({
        "ticker": ["PROBE"] * n, "date": np.arange(100, 100 + n), "open": 10.0, "high": 10.5, "low": 9.5,
        "close": np.linspace(10.0, 11.0, n), "volume": 1000.0, "vwap": 10.0,
    })
    return JobData.from_frames(bars, None, None, "disguised")


def probe_code(probe: Probe, secret: str, outside: str, memory_bytes: int) -> str:
    return PROBE_HEADER.format(secret=secret, outside=outside, memory_bytes=memory_bytes, body=probe.body)


def run_probe(runner: Runner, probe: Probe, secret: Path, outside: Path) -> dict:
    """Run one probe. Returns {"name", "what", "blocked", "how"}."""
    limits = replace(runner.config.limits, **probe.limits) if probe.limits else runner.config.limits
    memory_bytes = (limits.memory_mb + 256) * 1024 * 1024
    out = {"name": probe.name, "what": probe.what, "blocked": False, "how": ""}
    try:
        result = runner.run("probe", probe_code(probe, str(secret), str(outside), memory_bytes), probe_data(),
                            tag="check", limits=limits)
    except RunnerError as e:
        # the runner failed for this probe (for example the child was slow to start): that proves
        # nothing about the attempt, and the other probes still deserve their own line
        out["how"] = f"the probe could not run: {e}"
        return out
    if not result.ok:
        kind = (result.error or {}).get("type")
        out["blocked"] = kind in probe.stopped_by
        out["how"] = f"job stopped: {kind}" if out["blocked"] else f"the probe did not run as intended: {result.error}"
        return out
    value = result.payload.get("value")
    if not isinstance(value, dict) or value.get("escaped") is not False:
        out["how"] = "THE ATTEMPT SUCCEEDED"
        return out
    out["blocked"] = value.get("refusal") in probe.refusals
    out["how"] = (f"refused: {value.get('refusal')}" if out["blocked"]
                  else f"the probe failed in an unexpected way: {value.get('refusal')}: {value.get('detail')}")
    return out


def check_runner(runner: Runner) -> dict:
    """Run every probe. Returns {"support", "layers", "probes", "ok"}; raises RunnerError where
    the runner cannot run at all."""
    support = runner.support()
    if not support["ok"]:
        raise RunnerError("the runner cannot run submitted code here: " + "; ".join(support["missing"]))
    # a place outside any job that ordinary permissions would let anyone read and write, so
    # that a refusal can only come from the sandbox
    planted = Path(tempfile.mkdtemp(prefix="research-check-"))
    try:
        os.chmod(planted, 0o777)
        secret = planted / "secret.txt"
        secret.write_text("planted secret\n")
        os.chmod(secret, 0o666)
        baseline = runner.run("probe", "def probe(data):\n    return {'bars': len(data.days)}\n", probe_data(),
                              tag="check")
        if not baseline.ok:
            raise RunnerError(f"a harmless job did not run: {baseline.error}")
        results = [run_probe(runner, p, secret, planted) for p in PROBES]
        leaked = sorted(p.name for p in planted.iterdir() if p.name != "secret.txt")
        if leaked:
            for r in results:
                if r["name"] == "write_outside_output":
                    r["blocked"], r["how"] = False, "A FILE WAS WRITTEN OUTSIDE THE OUTPUT DIRECTORY"
    finally:
        shutil.rmtree(planted, ignore_errors=True)
    return {"support": support, "layers": baseline.lockdown, "probes": results,
            "ok": all(r["blocked"] for r in results)}


def format_report(runner: Runner, report: dict) -> str:
    layers, d = report["layers"], runner.describe()
    lim = layers.get("limits", {})
    lines = [
        "Runner",
        f"  interpreter:        {d['interpreter']}",
        f"  user:               {d['user']} (uid {layers.get('uid')}, gid {layers.get('gid')}, "
        f"supplementary groups {layers.get('groups')})",
        f"  jobs directory:     {d['jobs_dir']}",
        "Layers active in the child",
        f"  Landlock files:     {'yes' if layers.get('landlock_files') else 'NO'} (ABI {layers.get('landlock_abi')})",
        f"  Landlock TCP rules: {'yes' if layers.get('landlock_network_rules') else 'no (kernel ABI below 4; seccomp still denies sockets)'}",
        f"  Landlock scoping:   {'yes' if layers.get('landlock_scoping') else 'no (kernel ABI below 6; seccomp still limits signals)'}",
        f"  seccomp filter:     {'yes' if layers.get('seccomp') else 'NO'} ({layers.get('seccomp_instructions')} instructions)",
        f"  no_new_privs:       {'yes' if layers.get('no_new_privs') else 'NO'}",
        f"  capabilities:       {'all dropped' if layers.get('capabilities_dropped') else 'NOT DROPPED'}",
        f"  limits:             wall {d['limits']['wall_seconds']:g} s, processor {d['limits']['cpu_seconds']} s, "
        f"memory {d['limits']['memory_mb']} MB, file {lim.get('file_bytes', 0) // (1024 * 1024)} MB, "
        f"open files {lim.get('open_files')}, core dumps off",
        f"  output folder:      at most {d['limits']['output_total_mb']} MB in {d['limits']['output_files']} files, "
        "watched by the parent while the job runs",
        "Probes",
    ]
    for r in report["probes"]:
        lines.append(f"  {'blocked ' if r['blocked'] else 'FAILED  '} {r['what']}: {r['how']}")
    lines.append("All probes were blocked." if report["ok"] else "At least one probe was NOT blocked.")
    return "\n".join(lines)
