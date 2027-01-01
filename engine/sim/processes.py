"""The simulations of one tool call in engine processes of their own, so that they use several processors.

The engine's side of a simulation is Python, of which a process runs one thread at a time. So a call
that has many to run opens `Processes`:

    tool call                 one helper process            one process for each simulation
    `Processes(work)`   -->   takes in the work once   -->  a fork of the helper: it has the work
    calls it from its                                       already, runs one task with its own
    threads, one task                                       sandbox, answers the call directly
    a thread                                                and ends

The helper is a new Python and not a fork of the tool server, which has other threads that may hold a
lock at that moment. How many tasks run at once is up to the caller (`_Pool` in walkforward.py). The
sandbox, its limits and what it is sent are the same as in the caller's own process.

What a task raises is raised in the caller. When the call ends, or its process does, however that
happens, the helper sees its connection close, tells the processes that still run to stop, which ends
their sandboxes and removes their job folders, and ends itself. A process that dies fails its own
simulation with a RunnerError, and its job folder goes when the call ends; if the helper dies,
simulations under way still finish.
"""
from __future__ import annotations

import contextlib
import gc
import os
import pickle
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from typing import BinaryIO

from engine.runner import REPO_ROOT, Runner, RunnerError
from .accounting import Inputs
from .decisions import Params, SourceFactory
from .funds import FundRecord
from .sandboxed import sandbox_factory

COMMAND = (sys.executable, "-m", "engine.sim.processes")
STOP_SECONDS = 10.0          # what a simulation that is told to stop gets to end its sandbox before it is killed
ENDED = "an engine process that ran a simulation ended early, perhaps for lack of memory; it says nothing about the strategy"


def changeable(factory: Callable[[Mapping], tuple[SourceFactory, Params]], signals: Mapping) -> tuple[Callable, Params]:
    """What `factory(signals)` gives, (make_source, declared), where make_source(params, change) starts a source with the values
    change(signals) under the same names. For runs that ask what the signals are worth (engine/tools/time_shift.py)."""
    plain, declared = factory(signals)
    return (lambda params, change=None: (plain if change is None else factory(change(signals))[0])(params)), declared


@dataclass(frozen=True)
class Work:
    """What every simulation of a call starts from: the inputs, the submitted code with the values of its signals,
    the call's own runner, whose sandbox was checked when it was opened, and the funds the code may hold (None for no
    such rule)."""
    inputs: Inputs
    code: str
    signals: Mapping
    runner: Runner
    tag: str
    allowed: frozenset[str] | None = None

    def sources(self, on_start: Callable[[], None]) -> tuple[SourceFactory, FundRecord | None]:
        make, _declared = changeable(lambda signals: sandbox_factory(self.runner, self.code, self.inputs.market, signals, tag=self.tag,
                                                                     on_start=on_start), self.signals)
        if self.allowed is None:
            return make, None
        funds = FundRecord(self.allowed)
        return (lambda *given: funds.guard(make(*given))), funds


class Processes:
    """`processes(task, *args)` is `task(inputs, make_source, *args)`, run in a process of its own. A task is a
    function of a module. It may be called from several threads at once, of which `at_once` have a task running and the
    others wait for a place (None: no limit). `on_start` is called when a sandbox has
    locked down, and `funds` takes in what each simulation's guard saw, as if it had run here."""

    def __init__(self, work: Work, on_start: Callable[[], None], funds: FundRecord | None = None, at_once: int | None = None):
        self._on_start, self._funds, self._lock = on_start, funds, threading.Lock()
        self._places = contextlib.nullcontext() if at_once is None else threading.Semaphore(at_once)
        # a name of its own for the job folders of this call, behind the run's, by which the run removes what is left
        work = replace(work, tag=f"{work.tag}-{secrets.token_hex(4)}")
        self._jobs, self._left = work.runner.config.jobs_dir, f"job-{work.tag}-*"
        self._control, theirs = socket.socketpair()
        try:
            with theirs:
                self._helper = subprocess.Popen(
                    [*COMMAND, str(theirs.fileno())], pass_fds=(theirs.fileno(),), cwd=str(REPO_ROOT),
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        except OSError as exc:
            self._control.close()
            raise RunnerError(f"cannot start an engine process for the simulations: {exc}") from exc
        # The work is taken down here, before the caller goes on: a simulation it runs itself adds to what the market
        # keeps. The arrays, which nothing changes, are not copied. Sending can take its time: the helper has to start.
        arrays: list[pickle.PickleBuffer] = []
        try:
            text = pickle.dumps(work, protocol=5, buffer_callback=arrays.append)
        except BaseException:
            self._control.close()                    # which ends the helper
            self._helper.wait()
            raise
        starter = ThreadPoolExecutor(max_workers=1)
        self._ready = starter.submit(self._hand_over, text, [a.raw() for a in arrays])
        starter.shutdown(wait=False)

    def _hand_over(self, text: bytes, arrays: list[memoryview]) -> None:
        with self._control.makefile("wb") as stream:
            pickle.dump((text, [a.nbytes for a in arrays]), stream)
            for a in arrays:
                stream.write(a)
        if not self._control.recv(1):
            raise EOFError

    def __call__(self, task: Callable, *args):
        return self._run(self._funds, task, args)

    def aside(self, task: Callable, *args):
        """The same for a run that says nothing about which funds the strategy holds: `funds` does not take it in."""
        return self._run(None, task, args)

    def _run(self, funds: FundRecord | None, task: Callable, args: tuple):
        with self._places:
            found, error, targeted, breach = self._answer(task, args)
        if funds is not None:
            with self._lock:
                funds.targeted |= targeted
                funds.breach = funds.breach or breach
        if error is not None:
            raise error
        return found

    def _answer(self, task: Callable, args: tuple) -> tuple:
        try:
            self._ready.result()
            ours, theirs = Pipe()
            with ours:
                with theirs, self._lock:
                    socket.send_fds(self._control, [b"+"], [theirs.fileno()])
                ours.send((task, args))
                while (answer := ours.recv()) is None:
                    self._on_start()
                return answer
        except (OSError, EOFError) as exc:
            raise RunnerError(ENDED) from exc

    def close(self) -> None:
        if not self._ready.done():                   # it has run nothing yet
            self._helper.kill()
        with contextlib.suppress(OSError):
            self._control.shutdown(socket.SHUT_RDWR)
        try:
            self._helper.wait(2 * STOP_SECONDS)
        except subprocess.TimeoutExpired:            # not reaped yet, so the group's id is still its own
            os.killpg(self._helper.pid, signal.SIGKILL)
            self._helper.wait()
        self._control.close()
        for job in self._jobs.glob(self._left):      # of a process that was killed
            shutil.rmtree(job, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ---------- in the helper and its forks ----------

def _crosses(exc: Exception) -> Exception:
    """The exception as the caller can take it in, with where it was raised as a note."""
    exc.add_note(traceback.format_exc())
    try:
        pickle.loads(pickle.dumps(exc))
        return exc
    except Exception:  # noqa: BLE001 - one that cannot be sent still says what it was
        return RuntimeError(f"{type(exc).__name__}: {exc}")


def _one(work: Work, caller: Connection) -> None:
    """One task, in a process of its own."""
    found = error = funds = None
    try:
        task, args = caller.recv()
        make_source, funds = work.sources(lambda: caller.send(None))
        found = task(work.inputs, make_source, *args)
    except Exception as exc:  # noqa: BLE001 - raised again in the caller
        error = _crosses(exc)
    caller.send((found, error, funds.targeted if funds else set(), funds.breach if funds else None))


def _taken_in(stream: BinaryIO) -> Work:
    """The work as `Processes._hand_over` sends it: written by the engine itself, its arrays after it."""
    text, sizes = pickle.load(stream)
    arrays = [bytearray(size) for size in sizes]     # which can be written to, as the caller's can
    for a in arrays:
        view = memoryview(a)
        while view:
            if not (got := stream.readinto(view)):
                raise EOFError
            view = view[got:]
    return pickle.loads(text, buffers=arrays)


def _still(running: set[int]) -> set[int]:
    return {pid for pid in running if os.waitpid(pid, os.WNOHANG)[0] == 0}


def _stop(running: set[int]) -> None:
    for sig, seconds in ((signal.SIGTERM, STOP_SECONDS), (signal.SIGKILL, float("inf"))):
        running = _still(running)
        for pid in running:                          # not reaped yet, so the id is still its own
            os.kill(pid, sig)
        until = time.monotonic() + seconds
        while running and time.monotonic() < until:
            time.sleep(0.02)
            running = _still(running)


def main() -> int:
    def stop(_signum, _frame):
        raise SystemExit(1)                          # so that what is open is closed on the way out

    signal.signal(signal.SIGTERM, stop)
    control = socket.socket(fileno=int(sys.argv[1]))
    with control.makefile("rb") as stream:
        work = _taken_in(stream)
    gc.collect()
    gc.freeze()                                      # what every fork shares stays shared
    control.sendall(b"+")
    running: set[int] = set()
    try:
        while True:
            message, given, _flags, _address = socket.recv_fds(control, 1, 1)
            if not message:
                return 0
            running = _still(running)
            pid = os.fork()
            if pid == 0:
                status = 1
                try:
                    control.close()
                    _one(work, Connection(given[0]))
                    status = 0
                finally:
                    os._exit(status)
            running.add(pid)
            os.close(given[0])
    finally:
        _stop(running)


if __name__ == "__main__":
    from engine.sim import processes                 # so that the work's classes are those that were sent
    raise SystemExit(processes.main())
