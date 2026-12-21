"""The seccomp filter: the right numbers, the right logic, and each denial shown live.

Three kinds of proof:
1. every system call number is compared with the kernel's own header for x86_64;
2. the filter program is executed by a small interpreter written here, for every denied call
   and for calls that must stay allowed;
3. inside a real sandboxed job, every denied call is made by number and must fail with EPERM.
"""
import errno
import os
import re
from pathlib import Path

import pytest

from engine.runner import JobData, Limits, Runner, RunnerConfig
from engine.sandbox import lockdown
from engine.sandbox.lockdown import (AUDIT_ARCH_X86_64, CLONE_THREAD, DENIED_SYSCALLS, DENY, NOT_IMPLEMENTED,
                                     SECCOMP_RET_ALLOW, SECCOMP_RET_KILL_PROCESS, build_seccomp_filter)
from tests.synth import two_fund_market

SUPPORT = lockdown.support()
needs_sandbox = pytest.mark.skipif(
    not SUPPORT["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(SUPPORT["missing"]))

REQUIRED = [
    "socket", "socketpair", "io_uring_setup", "ptrace", "process_vm_readv", "process_vm_writev", "mount", "umount2",
    "pivot_root", "chroot", "setns", "unshare", "bpf", "perf_event_open", "keyctl", "add_key", "request_key",
    "open_by_handle_at", "name_to_handle_at", "chmod", "fchmod", "fchmodat", "fchmodat2", "chown", "fchown",
    "lchown", "fchownat", "setxattr", "lsetxattr", "fsetxattr", "removexattr", "lremovexattr", "fremovexattr",
    "setpriority", "sched_setparam", "sched_setscheduler", "sched_setaffinity", "sched_setattr", "ioprio_set",
]
CONDITIONAL = {"clone": lockdown.SYS_CLONE, "clone3": lockdown.SYS_CLONE3, "kill": lockdown.SYS_KILL,
               "tgkill": lockdown.SYS_TGKILL, "rt_sigqueueinfo": lockdown.SYS_RT_SIGQUEUEINFO,
               "rt_tgsigqueueinfo": lockdown.SYS_RT_TGSIGQUEUEINFO, "prlimit64": lockdown.SYS_PRLIMIT64,
               "capget": lockdown.SYS_CAPGET, "capset": lockdown.SYS_CAPSET,
               "landlock_create_ruleset": lockdown.SYS_LANDLOCK_CREATE_RULESET,
               "landlock_add_rule": lockdown.SYS_LANDLOCK_ADD_RULE,
               "landlock_restrict_self": lockdown.SYS_LANDLOCK_RESTRICT_SELF}
HEADER = Path("/usr/include/x86_64-linux-gnu/asm/unistd_64.h")
PID = 4242


def test_every_required_call_is_in_the_deny_list():
    assert set(REQUIRED) <= set(DENIED_SYSCALLS)
    assert len(set(DENIED_SYSCALLS.values())) == len(DENIED_SYSCALLS)      # no number listed twice


@pytest.mark.skipif(not HEADER.is_file(), reason=f"kernel header {HEADER} is not installed, so numbers cannot be compared with it")
def test_numbers_match_the_kernel_header_for_x86_64():
    official = {m.group(1): int(m.group(2)) for m in re.finditer(r"#define __NR_(\w+) (\d+)", HEADER.read_text())}
    for name, nr in {**DENIED_SYSCALLS, **CONDITIONAL}.items():
        if name in official:            # an older header may not know the newest calls
            assert official[name] == nr, name
    for name in REQUIRED:
        if name != "fchmodat2":         # added in Linux 6.6
            assert name in official, name


def test_numbers_of_the_required_calls():
    """The x86_64 numbers, written out independently of the engine's table."""
    expected = {
        "socket": 41, "socketpair": 53, "io_uring_setup": 425, "ptrace": 101, "process_vm_readv": 310,
        "process_vm_writev": 311, "mount": 165, "umount2": 166, "pivot_root": 155, "chroot": 161, "setns": 308,
        "unshare": 272, "bpf": 321, "perf_event_open": 298, "keyctl": 250, "add_key": 248, "request_key": 249,
        "open_by_handle_at": 304, "name_to_handle_at": 303, "chmod": 90, "fchmod": 91, "fchmodat": 268,
        "fchmodat2": 452, "chown": 92, "fchown": 93, "lchown": 94, "fchownat": 260, "setxattr": 188,
        "lsetxattr": 189, "fsetxattr": 190, "removexattr": 197, "lremovexattr": 198, "fremovexattr": 199,
        "setpriority": 141, "sched_setparam": 142, "sched_setscheduler": 144, "sched_setaffinity": 203,
        "sched_setattr": 314, "ioprio_set": 251,
    }
    assert {k: DENIED_SYSCALLS[k] for k in expected} == expected


# ---------- 2. the filter, executed by an interpreter ----------

def run_filter(program, nr, arch=AUDIT_ARCH_X86_64, args=(0, 0, 0, 0, 0, 0)):
    """A minimal classic-BPF interpreter for the instructions the filter uses."""
    words = {0: nr & 0xFFFFFFFF, 4: arch}
    for i, a in enumerate(args):
        words[16 + 8 * i] = a & 0xFFFFFFFF
        words[20 + 8 * i] = (a >> 32) & 0xFFFFFFFF
    acc, pc = 0, 0
    for _ in range(10_000):
        code, jt, jf, k = program[pc]
        pc += 1
        if code == 0x20:
            acc = words[k]
        elif code == 0x15:
            pc += jt if acc == k else jf
        elif code == 0x35:
            pc += jt if acc >= k else jf
        elif code == 0x45:
            pc += jt if acc & k else jf
        elif code == 0x06:
            return k
        else:
            raise AssertionError(f"unexpected instruction {code:#x}")
    raise AssertionError("the filter did not return")


PROGRAM = build_seccomp_filter(PID)


def test_filter_is_well_formed():
    assert len(PROGRAM) < 4096
    for i, (code, jt, jf, k) in enumerate(PROGRAM):
        assert 0 <= jt < 256 and 0 <= jf < 256 and 0 <= k < 2 ** 32
        if code in (0x15, 0x35, 0x45):
            assert i + 1 + max(jt, jf) < len(PROGRAM)       # no jump leaves the program
    assert PROGRAM[-1] == (0x06, 0, 0, SECCOMP_RET_ALLOW)


@pytest.mark.parametrize("name", sorted(DENIED_SYSCALLS))
def test_filter_denies_with_eperm(name):
    assert DENY == 0x00050000 | errno.EPERM
    for args in ((0,) * 6, (1, 2, 3, 4, 5, 6), (2 ** 64 - 1,) * 6):
        assert run_filter(PROGRAM, DENIED_SYSCALLS[name], args=args) == DENY


def test_filter_checks_the_architecture_of_every_call():
    for arch in (0x40000003, 0xC00000B7, 0):                 # i386, aarch64, nonsense
        for nr in (0, 1, 41, 59):
            assert run_filter(PROGRAM, nr, arch=arch) == SECCOMP_RET_KILL_PROCESS
    for nr in (0x40000000, 0x40000000 + 41, 0x40000000 + 520):   # the x32 numbering
        assert run_filter(PROGRAM, nr) == DENY


def test_filter_allows_ordinary_work():
    ordinary = {"read": 0, "write": 1, "close": 3, "mmap": 9, "munmap": 11, "brk": 12, "rt_sigaction": 13,
                "exit": 60, "futex": 202, "openat": 257, "exit_group": 231, "getrandom": 318, "getpid": 39,
                "fstat": 5, "lseek": 8, "unlink": 87, "getrlimit": 97,
                # reading scheduling settings stays allowed (numpy counts processors with sched_getaffinity)
                "getpriority": 140, "sched_getparam": 143, "sched_getscheduler": 145, "sched_getaffinity": 204,
                "sched_yield": 24, "sched_getattr": 315, "ioprio_get": 252}
    assert not set(ordinary.values()) & set(DENIED_SYSCALLS.values())
    for nr in ordinary.values():
        assert run_filter(PROGRAM, nr, args=(7, 7, 7, 7, 7, 7)) == SECCOMP_RET_ALLOW


def test_filter_allows_threads_but_no_processes_or_namespaces():
    thread_flags = 0x3D0F00                                   # what the C library passes for a new thread
    assert thread_flags & CLONE_THREAD
    assert run_filter(PROGRAM, lockdown.SYS_CLONE, args=(thread_flags, 0, 0, 0, 0, 0)) == SECCOMP_RET_ALLOW
    assert run_filter(PROGRAM, lockdown.SYS_CLONE, args=(17, 0, 0, 0, 0, 0)) == DENY               # fork by clone
    assert run_filter(PROGRAM, lockdown.SYS_CLONE, args=(0, 0, 0, 0, 0, 0)) == DENY
    for namespace in (0x00020000, 0x02000000, 0x04000000, 0x08000000, 0x10000000, 0x20000000, 0x40000000):
        assert run_filter(PROGRAM, lockdown.SYS_CLONE, args=(thread_flags | namespace, 0, 0, 0, 0, 0)) == DENY
    assert run_filter(PROGRAM, lockdown.SYS_CLONE3) == NOT_IMPLEMENTED == 0x00050000 | errno.ENOSYS
    assert run_filter(PROGRAM, DENIED_SYSCALLS["fork"]) == DENY and run_filter(PROGRAM, DENIED_SYSCALLS["vfork"]) == DENY


def test_filter_lets_signals_reach_only_the_process_itself():
    for nr in (lockdown.SYS_KILL, lockdown.SYS_TGKILL, lockdown.SYS_RT_SIGQUEUEINFO, lockdown.SYS_RT_TGSIGQUEUEINFO):
        assert run_filter(PROGRAM, nr, args=(PID, 0, 0, 0, 0, 0)) == SECCOMP_RET_ALLOW
        for other in (1, 0, PID + 1, PID - 1, 2 ** 32 - 1, 2 ** 64 - 1):     # init, the group, others, everyone
            assert run_filter(PROGRAM, nr, args=(other, 0, 0, 0, 0, 0)) == DENY
    assert run_filter(PROGRAM, DENIED_SYSCALLS["tkill"], args=(PID, 0, 0, 0, 0, 0)) == DENY


def test_filter_lets_limits_be_read_but_not_changed():
    nr = lockdown.SYS_PRLIMIT64
    assert run_filter(PROGRAM, nr, args=(0, 7, 0, 0x7FFF12345678, 0, 0)) == SECCOMP_RET_ALLOW    # new_limit NULL
    assert run_filter(PROGRAM, nr, args=(0, 7, 0x1000, 0, 0, 0)) == DENY
    assert run_filter(PROGRAM, nr, args=(0, 7, 0x7FFF00000000, 0, 0, 0)) == DENY                 # only high bits set
    assert run_filter(PROGRAM, DENIED_SYSCALLS["setrlimit"]) == DENY


# ---------- 3. live, inside a sandboxed job ----------

LIVE = '''
import ctypes, os, resource, socket, signal
libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long

def call(nr, *args):
    ctypes.set_errno(0)
    a = [ctypes.c_long(x) for x in (list(args) + [0] * 6)[:6]]
    r = libc.syscall(ctypes.c_long(nr), *a)
    return [int(r), ctypes.get_errno()]

def named(fn):
    try:
        fn()
    except BaseException as e:
        return type(e).__name__ + ":" + str(getattr(e, "errno", ""))
    return "worked"

def probe(data):
    out = {"by_number": {name: call(nr) for name, nr in DENIED.items()}}
    open("mine.txt", "w").close()
    fd = os.open("mine.txt", os.O_RDWR)
    out["python"] = {
        "socket_tcp": named(lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM)),
        "socket_udp": named(lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM)),
        "socket_unix": named(lambda: socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)),
        "socket_netlink": named(lambda: socket.socket(socket.AF_NETLINK, socket.SOCK_RAW)),
        "socketpair": named(socket.socketpair),
        "chmod": named(lambda: os.chmod("mine.txt", 0o777)),
        "fchmod": named(lambda: os.fchmod(fd, 0o777)),
        "chown": named(lambda: os.chown("mine.txt", os.getuid(), os.getgid())),
        "fchown": named(lambda: os.fchown(fd, os.getuid(), os.getgid())),
        "lchown": named(lambda: os.lchown("mine.txt", os.getuid(), os.getgid())),
        "setxattr": named(lambda: os.setxattr("mine.txt", "user.note", b"x")),
        "removexattr": named(lambda: os.removexattr("mine.txt", "user.note")),
        "utime": named(lambda: os.utime("mine.txt", (0, 0))),
        "chroot": named(lambda: os.chroot(".")),
        "fork": named(os.fork),
        "execv": named(lambda: os.execv("/bin/true", ["true"])),
        "setrlimit_lower": named(lambda: resource.setrlimit(resource.RLIMIT_NOFILE, (16, 16))),
        "setrlimit_raise": named(lambda: resource.setrlimit(resource.RLIMIT_AS, (resource.RLIM_INFINITY,) * 2)),
        "getrlimit": named(lambda: resource.getrlimit(resource.RLIMIT_NOFILE)),
        "kill_parent": named(lambda: os.kill(os.getppid(), 0)),
        "kill_init": named(lambda: os.kill(1, 0)),
        "kill_group": named(lambda: os.kill(0, 0)),
        "kill_self": named(lambda: os.kill(os.getpid(), 0)),
        "raise_signal_self": named(lambda: signal.raise_signal(signal.SIGCHLD)),
        "stat_own_file": named(lambda: os.stat("mine.txt")),
        "setpriority_self": named(lambda: os.setpriority(os.PRIO_PROCESS, 0, 19)),
        "setpriority_parent": named(lambda: os.setpriority(os.PRIO_PROCESS, os.getppid(), 19)),
        "setpriority_user": named(lambda: os.setpriority(os.PRIO_USER, os.getuid(), 19)),
        "nice": named(lambda: os.nice(1)),
        "sched_setscheduler": named(lambda: os.sched_setscheduler(0, os.SCHED_BATCH, os.sched_param(0))),
        "sched_setparam": named(lambda: os.sched_setparam(0, os.sched_param(0))),
        "sched_setaffinity": named(lambda: os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})),
        "getpriority": named(lambda: os.getpriority(os.PRIO_PROCESS, 0)),
        "sched_getaffinity": named(lambda: os.sched_getaffinity(0)),
        "sched_getscheduler": named(lambda: os.sched_getscheduler(0)),
        "sched_yield": named(os.sched_yield),
        "cpu_count": named(lambda: os.process_cpu_count() + os.cpu_count()),
    }
    # numpy and pandas at work after the lockdown, with the scheduling calls denied
    frame = pd.DataFrame(np.random.default_rng(0).normal(size=(400, 6)))
    out["numpy_pandas"] = [float(np.linalg.eigvalsh(frame.cov().to_numpy()).min() > 0),
                           float(np.linalg.lstsq(frame.to_numpy(), frame[0].to_numpy(), rcond=None)[0][0]),
                           float(frame.rolling(20).corr(frame[1]).iloc[-1, 1]), int(np.sort(frame.to_numpy(), axis=0).shape[0])]
    out["priority"] = os.getpriority(os.PRIO_PROCESS, 0)
    out["clone3"] = call(CLONE3)
    out["unshare_user_namespace"] = call(DENIED["unshare"], 0x10000000)
    out["mode"] = oct(os.stat("mine.txt").st_mode & 0o777)
    return out
'''


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    runner = Runner(RunnerConfig(jobs_dir=tmp_path_factory.mktemp("jobs"), limits=Limits(wall_seconds=30)))
    data = JobData.from_frames(*two_fund_market(30), "real")
    code = f"DENIED = {DENIED_SYSCALLS!r}\nCLONE3 = {lockdown.SYS_CLONE3}\n" + LIVE
    r = runner.run("probe", code, data)
    assert r.ok, r.error
    return r.payload["value"]


@needs_sandbox
@pytest.mark.parametrize("name", sorted(DENIED_SYSCALLS))
def test_live_call_fails_with_eperm(live, name):
    """Made by number with empty arguments: without the filter these give other errors (EFAULT,
    EINVAL, ENOENT ...) or succeed; with it, each is refused before the kernel looks at them."""
    assert live["by_number"][name] == [-1, errno.EPERM]


@needs_sandbox
def test_live_python_level_denials(live):
    p = live["python"]
    refused = f"PermissionError:{errno.EPERM}"
    for name in ("socket_tcp", "socket_udp", "socket_unix", "socket_netlink", "socketpair", "chmod", "fchmod",
                 "chown", "fchown", "lchown", "setxattr", "removexattr", "utime", "chroot", "fork", "execv",
                 "kill_parent", "kill_init", "kill_group"):
        assert p[name] == refused, name
    assert p["setrlimit_lower"].startswith(("PermissionError", "ValueError", "OSError"))
    assert p["setrlimit_raise"].startswith(("PermissionError", "ValueError", "OSError"))
    for name in ("setpriority_self", "setpriority_parent", "setpriority_user", "nice", "sched_setscheduler",
                 "sched_setparam", "sched_setaffinity"):
        assert p[name] == refused, name
    for name in ("getrlimit", "kill_self", "raise_signal_self", "stat_own_file", "getpriority", "sched_getaffinity",
                 "sched_getscheduler", "sched_yield", "cpu_count"):
        assert p[name] == "worked", name                    # ordinary things still work
    # numpy and pandas need none of the denied scheduling calls: linear algebra, rolling windows and sorting ran
    assert live["numpy_pandas"][0] == 1.0 and live["numpy_pandas"][1] == pytest.approx(1.0)
    assert live["numpy_pandas"][2] == pytest.approx(1.0) and live["numpy_pandas"][3] == 400
    assert live["priority"] == os.getpriority(os.PRIO_PROCESS, 0)      # and the priority really did not change
    assert live["clone3"] == [-1, errno.ENOSYS]
    assert live["unshare_user_namespace"] == [-1, errno.EPERM]
    assert live["mode"] == "0o644"                          # the mode really did not change


@needs_sandbox
def test_same_calls_work_outside_the_sandbox(tmp_path):
    """The control: here, with no filter of ours, a socket opens and a mode changes."""
    import socket
    socket.socket(socket.AF_UNIX, socket.SOCK_STREAM).close()
    f = tmp_path / "f"
    f.write_text("x")
    os.chmod(f, 0o600)
    assert (f.stat().st_mode & 0o777) == 0o600
