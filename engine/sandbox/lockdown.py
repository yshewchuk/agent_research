"""Locking a process down before it runs submitted code.

Layers, applied in this order by `lock_down`, each of which must succeed or nothing runs:

0. a check that the process has a single thread (the layers below are per thread);
1. resource limits: CPU seconds, address space, file size, open files, no core dumps;
2. `no_new_privs`, so no later exec can gain privileges;
3. every capability dropped, and the process made non-dumpable;
4. Landlock: a file allow-list (read and execute on the Python runtime, read on the job's
   input, read and write on the job's output, nothing else), no TCP bind or connect where the
   kernel's Landlock has network rules (ABI 4), and no signals or abstract unix sockets
   reaching outside the sandbox where it has scoping (ABI 6);
5. a seccomp filter that fails the system calls listed below with EPERM.

Everything is done with `ctypes` against the C library; there is no extra dependency. Only
x86_64 Linux is supported: the system call numbers below are that architecture's, the filter
checks the architecture of every call, and `lock_down` refuses to continue anywhere else.
"""
from __future__ import annotations

import ctypes
import errno
import math
import os
import platform
import resource
import struct
import sys
import time

SUPPORTED_MACHINE = "x86_64"
AUDIT_ARCH_X86_64 = 0xC000003E
X32_SYSCALL_BIT = 0x40000000


class LockdownError(Exception):
    """A layer could not be applied. Submitted code must not run."""


# ---------- system call numbers (x86_64) ----------

SYS_CAPGET = 125
SYS_CAPSET = 126
SYS_LANDLOCK_CREATE_RULESET = 444
SYS_LANDLOCK_ADD_RULE = 445
SYS_LANDLOCK_RESTRICT_SELF = 446

# Failed with EPERM whatever their arguments.
DENIED_SYSCALLS: dict[str, int] = {
    # network and other sockets
    "socket": 41, "socketpair": 53,
    # io_uring (can do file and network work outside the calls filtered here)
    "io_uring_setup": 425, "io_uring_enter": 426, "io_uring_register": 427,
    # other processes
    "ptrace": 101, "process_vm_readv": 310, "process_vm_writev": 311, "kcmp": 312,
    "pidfd_open": 434, "pidfd_getfd": 438, "pidfd_send_signal": 424, "process_madvise": 440,
    "process_mrelease": 448, "tkill": 200,
    # new programs and new processes (threads are still allowed, see `clone`)
    "execve": 59, "execveat": 322, "fork": 57, "vfork": 58,
    # mounts, roots and namespaces
    "mount": 165, "umount2": 166, "pivot_root": 155, "chroot": 161, "setns": 308, "unshare": 272,
    "open_tree": 428, "move_mount": 429, "fsopen": 430, "fsconfig": 431, "fsmount": 432, "fspick": 433,
    "mount_setattr": 442, "open_tree_attr": 467,
    # kernel interfaces with a history of escapes
    "bpf": 321, "perf_event_open": 298, "userfaultfd": 323,
    "keyctl": 250, "add_key": 248, "request_key": 249,
    "kexec_load": 246, "kexec_file_load": 320, "init_module": 175, "finit_module": 313, "delete_module": 176,
    # file handles (a way round path-based rules)
    "open_by_handle_at": 304, "name_to_handle_at": 303,
    # file metadata, which Landlock does not cover
    "chmod": 90, "fchmod": 91, "fchmodat": 268, "fchmodat2": 452,
    "chown": 92, "fchown": 93, "lchown": 94, "fchownat": 260,
    "setxattr": 188, "lsetxattr": 189, "fsetxattr": 190, "setxattrat": 463,
    "removexattr": 197, "lremovexattr": 198, "fremovexattr": 199, "removexattrat": 466,
    "file_setattr": 469,
    "utime": 132, "utimes": 235, "futimesat": 261, "utimensat": 280,
    # shared memory, semaphores and message queues that outlive or leave the process
    "shmget": 29, "semget": 64, "msgget": 68, "mq_open": 240,
    # raising the resource limits set above
    "setrlimit": 160,
    # scheduling: lowering the priority of the engine or of its user's other processes needs no
    # privilege and cannot be undone by them, and nothing here needs to change its own. Reading
    # (getpriority, sched_getaffinity, which numpy uses to count processors) stays allowed.
    "setpriority": 141, "sched_setparam": 142, "sched_setscheduler": 144, "sched_setaffinity": 203,
    "sched_setattr": 314, "ioprio_set": 251,
}

# Failed with EPERM depending on an argument.
SYS_CLONE = 56            # allowed only to start a thread, and never with a new namespace
SYS_CLONE3 = 435          # ENOSYS, so the C library falls back to `clone`, which can be inspected
SYS_KILL = 62             # allowed only on the process itself
SYS_TGKILL = 234          # allowed only on the process itself
SYS_RT_SIGQUEUEINFO = 129     # allowed only on the process itself
SYS_RT_TGSIGQUEUEINFO = 297   # allowed only on the process itself
SYS_PRLIMIT64 = 302       # allowed only to read limits

CLONE_THREAD = 0x00010000
CLONE_NEW_NAMESPACES = (0x00020000 | 0x02000000 | 0x04000000 | 0x08000000
                        | 0x10000000 | 0x20000000 | 0x40000000)

SECCOMP_RET_KILL_PROCESS = 0x80000000
SECCOMP_RET_ERRNO = 0x00050000
SECCOMP_RET_ALLOW = 0x7FFF0000
DENY = SECCOMP_RET_ERRNO | errno.EPERM
NOT_IMPLEMENTED = SECCOMP_RET_ERRNO | errno.ENOSYS

# classic BPF
_LD_ABS = 0x20   # load a 32-bit word of the seccomp data
_JEQ = 0x15
_JGE = 0x35
_JSET = 0x45
_RET = 0x06
_OFF_NR = 0
_OFF_ARCH = 4


def _arg_low(i: int) -> int:
    return 16 + 8 * i


def _arg_high(i: int) -> int:
    return 20 + 8 * i


def build_seccomp_filter(own_pid: int) -> list[tuple[int, int, int, int]]:
    """The filter as (code, jump-if-true, jump-if-false, k) instructions.

    Jumps are relative to the next instruction. Every block either returns or leaves the
    accumulator holding the system call number, so blocks can follow one another.
    """
    p: list[tuple[int, int, int, int]] = []
    # the architecture of this call must be x86_64 (this also stops 32-bit entry points)
    p.append((_LD_ABS, 0, 0, _OFF_ARCH))
    p.append((_JEQ, 1, 0, AUDIT_ARCH_X86_64))
    p.append((_RET, 0, 0, SECCOMP_RET_KILL_PROCESS))
    p.append((_LD_ABS, 0, 0, _OFF_NR))
    # the x32 numbering reaches the same calls under other numbers
    p.append((_JGE, 0, 1, X32_SYSCALL_BIT))
    p.append((_RET, 0, 0, DENY))
    for nr in sorted(DENIED_SYSCALLS.values()):
        p.append((_JEQ, 0, 1, nr))
        p.append((_RET, 0, 0, DENY))
    p.append((_JEQ, 0, 1, SYS_CLONE3))
    p.append((_RET, 0, 0, NOT_IMPLEMENTED))
    # clone(flags, ...): a thread only, and no new namespace
    p.append((_JEQ, 0, 6, SYS_CLONE))
    p.append((_LD_ABS, 0, 0, _arg_low(0)))
    p.append((_JSET, 1, 0, CLONE_THREAD))
    p.append((_RET, 0, 0, DENY))
    p.append((_JSET, 0, 1, CLONE_NEW_NAMESPACES))
    p.append((_RET, 0, 0, DENY))
    p.append((_RET, 0, 0, SECCOMP_RET_ALLOW))
    # signals: the first argument must be this process
    for nr in (SYS_KILL, SYS_TGKILL, SYS_RT_SIGQUEUEINFO, SYS_RT_TGSIGQUEUEINFO):
        p.append((_JEQ, 0, 4, nr))
        p.append((_LD_ABS, 0, 0, _arg_low(0)))
        p.append((_JEQ, 1, 0, own_pid & 0xFFFFFFFF))
        p.append((_RET, 0, 0, DENY))
        p.append((_RET, 0, 0, SECCOMP_RET_ALLOW))
    # prlimit64(pid, resource, new_limit, old_limit): new_limit must be NULL
    p.append((_JEQ, 0, 6, SYS_PRLIMIT64))
    p.append((_LD_ABS, 0, 0, _arg_low(2)))
    p.append((_JEQ, 0, 2, 0))
    p.append((_LD_ABS, 0, 0, _arg_high(2)))
    p.append((_JEQ, 1, 0, 0))
    p.append((_RET, 0, 0, DENY))
    p.append((_RET, 0, 0, SECCOMP_RET_ALLOW))
    p.append((_RET, 0, 0, SECCOMP_RET_ALLOW))
    return p


# ---------- C library access ----------

_libc = None


def _c():
    global _libc
    if _libc is None:
        _libc = ctypes.CDLL(None, use_errno=True)
        _libc.syscall.restype = ctypes.c_long
        _libc.prctl.restype = ctypes.c_int
    return _libc


def _syscall(nr: int, *args) -> int:
    r = _c().syscall(ctypes.c_long(nr), *args)
    if r < 0:
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e))
    return r


def _prctl(option: int, a2=0, a3=0, a4=0, a5=0) -> int:
    r = _c().prctl(ctypes.c_int(option), ctypes.c_ulong(a2), ctypes.c_ulong(a3), ctypes.c_ulong(a4),
                   ctypes.c_ulong(a5))
    if r < 0:
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e))
    return r


PR_SET_DUMPABLE = 4
PR_GET_SECCOMP = 21
PR_SET_SECCOMP = 22
PR_CAPBSET_DROP = 24
PR_SET_NO_NEW_PRIVS = 38
PR_GET_NO_NEW_PRIVS = 39
PR_CAP_AMBIENT = 47
PR_CAP_AMBIENT_CLEAR_ALL = 4
SECCOMP_MODE_FILTER = 2


# ---------- what this machine offers ----------

def architecture_supported() -> bool:
    return sys.platform == "linux" and platform.machine() == SUPPORTED_MACHINE and sys.maxsize > 2 ** 32


def landlock_abi() -> int:
    """The kernel's Landlock ABI version, or 0 when Landlock is absent or switched off."""
    if not architecture_supported():
        return 0
    r = _c().syscall(ctypes.c_long(SYS_LANDLOCK_CREATE_RULESET), ctypes.c_void_p(0), ctypes.c_size_t(0),
                     ctypes.c_uint(1))
    return int(r) if r > 0 else 0


def seccomp_available() -> bool:
    if not architecture_supported():
        return False
    try:
        _prctl(PR_GET_SECCOMP)
    except OSError:
        return False
    return True


def support() -> dict:
    """What `lock_down` can rely on here. `ok` is False where submitted code must not be run."""
    arch = architecture_supported()
    abi = landlock_abi()
    seccomp = seccomp_available()
    missing = []
    if not arch:
        missing.append(f"only {SUPPORTED_MACHINE} Linux is supported (this is {platform.machine()} {sys.platform})")
    if arch and abi < 1:
        missing.append("Landlock is not available in this kernel")
    if arch and not seccomp:
        missing.append("seccomp is not available in this kernel")
    return {
        "ok": not missing, "missing": missing, "machine": platform.machine(), "landlock_abi": abi,
        "landlock_network_rules": abi >= 4, "landlock_scoping": abi >= 6, "seccomp": seccomp,
    }


# ---------- the layers ----------

def thread_count() -> int:
    return len(os.listdir("/proc/self/task"))


def address_space_now() -> int:
    with open("/proc/self/statm") as fh:
        return int(fh.read().split()[0]) * os.sysconf("SC_PAGE_SIZE")


def apply_rlimits(cpu_seconds: int, memory_bytes: int, file_bytes: int, open_files: int) -> dict:
    """CPU and memory are allowances for the submitted code, on top of what loading already used."""
    cpu = int(cpu_seconds) + math.ceil(time.process_time())
    space = address_space_now() + int(memory_bytes)
    limits = {
        "cpu_seconds": (resource.RLIMIT_CPU, cpu, cpu + 1),
        "address_space_bytes": (resource.RLIMIT_AS, space, space),
        "file_bytes": (resource.RLIMIT_FSIZE, int(file_bytes), int(file_bytes)),
        "open_files": (resource.RLIMIT_NOFILE, int(open_files), int(open_files)),
        "core_bytes": (resource.RLIMIT_CORE, 0, 0),
    }
    for name, (which, soft, hard) in limits.items():
        resource.setrlimit(which, (soft, hard))
        if resource.getrlimit(which) != (soft, hard):
            raise LockdownError(f"resource limit {name} was not applied")
    return {name: soft for name, (_w, soft, _h) in limits.items()}


def set_no_new_privs() -> None:
    _prctl(PR_SET_NO_NEW_PRIVS, 1)
    if _prctl(PR_GET_NO_NEW_PRIVS) != 1:
        raise LockdownError("no_new_privs was not set")


def drop_capabilities() -> None:
    for cap in range(64):
        try:
            _prctl(PR_CAPBSET_DROP, cap)
        except OSError:
            pass  # not in the bounding set, or no right to change it: the sets below still go
    try:
        _prctl(PR_CAP_AMBIENT, PR_CAP_AMBIENT_CLEAR_ALL)
    except OSError:
        pass
    header = ctypes.create_string_buffer(struct.pack("=Ii", 0x20080522, 0))
    _syscall(SYS_CAPSET, header, ctypes.create_string_buffer(24))
    held = ctypes.create_string_buffer(24)
    _syscall(SYS_CAPGET, header, held)
    if any(held.raw):
        raise LockdownError("capabilities were not dropped")
    _prctl(PR_SET_DUMPABLE, 0)


_FS_EXECUTE = 1 << 0
_FS_WRITE_FILE = 1 << 1
_FS_READ_FILE = 1 << 2
_FS_READ_DIR = 1 << 3
_FS_REMOVE_FILE = 1 << 5
_FS_MAKE_REG = 1 << 8
_FS_REFER = 1 << 13
_FS_TRUNCATE = 1 << 14
_FS_IOCTL_DEV = 1 << 15
_FS_ABI1 = (1 << 13) - 1
_NET_TCP = (1 << 0) | (1 << 1)             # bind, connect
_SCOPE_ALL = (1 << 0) | (1 << 1)           # abstract unix sockets, signals
_FILE_RIGHTS = _FS_EXECUTE | _FS_WRITE_FILE | _FS_READ_FILE | _FS_TRUNCATE | _FS_IOCTL_DEV
_RULE_PATH_BENEATH = 1


def apply_landlock(read_execute: list[str], read_only: list[str], read_write: list[str]) -> dict:
    """Allow only the listed trees. Uses everything the kernel's ABI offers."""
    abi = landlock_abi()
    if abi < 1:
        raise LockdownError("Landlock is not available")
    handled_fs = _FS_ABI1
    if abi >= 2:
        handled_fs |= _FS_REFER
    if abi >= 3:
        handled_fs |= _FS_TRUNCATE
    if abi >= 5:
        handled_fs |= _FS_IOCTL_DEV
    handled_net = _NET_TCP if abi >= 4 else 0
    scoped = _SCOPE_ALL if abi >= 6 else 0
    attr = ctypes.create_string_buffer(struct.pack("=QQQ", handled_fs, handled_net, scoped), 24)
    ruleset = _syscall(SYS_LANDLOCK_CREATE_RULESET, attr, ctypes.c_size_t(24), ctypes.c_uint(0))
    try:
        rules = (
            (read_execute, _FS_EXECUTE | _FS_READ_FILE | _FS_READ_DIR),
            (read_only, _FS_READ_FILE | _FS_READ_DIR),
            (read_write, _FS_READ_FILE | _FS_READ_DIR | _FS_WRITE_FILE | _FS_MAKE_REG | _FS_REMOVE_FILE | _FS_TRUNCATE),
        )
        for paths, access in rules:
            for path in paths:
                fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
                try:
                    allowed = access & handled_fs
                    if not os.path.isdir(path):
                        allowed &= _FILE_RIGHTS
                    rule = ctypes.create_string_buffer(struct.pack("=Qi", allowed, fd), 12)
                    _syscall(SYS_LANDLOCK_ADD_RULE, ctypes.c_int(ruleset), ctypes.c_int(_RULE_PATH_BENEATH),
                             rule, ctypes.c_uint(0))
                finally:
                    os.close(fd)
        _syscall(SYS_LANDLOCK_RESTRICT_SELF, ctypes.c_int(ruleset), ctypes.c_uint(0))
    finally:
        os.close(ruleset)
    return {"landlock_abi": abi, "landlock_files": True, "landlock_network_rules": bool(handled_net),
            "landlock_scoping": bool(scoped)}


class _SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]


def apply_seccomp() -> int:
    """Install the filter. Returns the number of instructions."""
    program = build_seccomp_filter(os.getpid())
    raw = b"".join(struct.pack("=HBBI", *ins) for ins in program)
    buf = ctypes.create_string_buffer(raw, len(raw))
    prog = _SockFprog(len(program), ctypes.cast(buf, ctypes.c_void_p))
    r = _c().prctl(ctypes.c_int(PR_SET_SECCOMP), ctypes.c_ulong(SECCOMP_MODE_FILTER), ctypes.byref(prog),
                   ctypes.c_ulong(0), ctypes.c_ulong(0))
    if r != 0:
        e = ctypes.get_errno()
        raise LockdownError(f"the seccomp filter was not installed: {os.strerror(e)}")
    return len(program)


def lock_down(read_execute: list[str], read_only: list[str], read_write: list[str], cpu_seconds: int,
              memory_bytes: int, file_bytes: int, open_files: int) -> dict:
    """Apply every layer, in order. Raises LockdownError if any cannot be applied; the caller
    must then exit without running submitted code. Returns a report of what is active."""
    if not architecture_supported():
        raise LockdownError(f"only {SUPPORTED_MACHINE} Linux is supported; refusing to run submitted code")
    report: dict = {"machine": platform.machine()}
    try:
        # Landlock, seccomp, no_new_privs and capabilities belong to a thread and are inherited by
        # the threads it starts. A thread that already exists would stay outside all of them.
        threads = thread_count()
        if threads != 1:
            raise LockdownError(f"the process has {threads} threads; it must have one when it locks down")
        report["limits"] = apply_rlimits(cpu_seconds, memory_bytes, file_bytes, open_files)
        set_no_new_privs()
        report["no_new_privs"] = True
        drop_capabilities()
        report["capabilities_dropped"] = True
        report.update(apply_landlock(read_execute, read_only, read_write))
        report["seccomp_instructions"] = apply_seccomp()
        report["seccomp"] = True
    except LockdownError:
        raise
    except (OSError, ValueError) as e:
        raise LockdownError(f"lockdown failed: {e}") from e
    report.update(uid=os.getuid(), gid=os.getgid(), groups=sorted(os.getgroups()))
    return report
