"""Scoring jobs: the strategies a developer bench has to score, each in a process of its own, several at
a time, while the sessions of the next market run.

Two things are limited by one number (`research agent bench --score-parallel`): the scoring processes
alive at once, which is what memory depends on, and the places among them. A place stands for one
processor. A scoring process holds one while it works by itself. For the stress replays of the gates,
which are most of the work and do not depend on each other, it gives its place back and forks a process
for each replay, which holds a place until it ends. So one strategy scored alone uses every place, and
several share them.

A place is a lock on a file. The system lets go of it when its holder ends, however it ends, so a
process that crashes never leaves a place taken.

Each job works on its own copy of the session's instance and ledger. What it is asked, with the path of
the market's private answers, goes through its standard input and never stands on a command line.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import multiprocessing
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from multiprocessing.connection import wait
from pathlib import Path

from ..config import Instance
from ..instance import REPO_ROOT
from .launcher import terminate_as_interrupt

POLL_SECONDS = 0.05          # how often a process that waits for a place looks again
STOP_SECONDS = 10.0          # what a stopped job gets to end its sandboxes before it is killed
COMMAND = (sys.executable, "-m", "engine.agents.scoring_jobs")


def default_limit() -> int:
    """A third of the processors: the sessions, their backtests and other work need the rest."""
    return max(1, (os.cpu_count() or 1) // 3)


class ScoringJobFailed(Exception):
    """A scoring job failed or its process ended early. The message is what the scorecard says of the session."""


@contextlib.contextmanager
def _of_the_machine(doing: str):
    """What the system refuses here (no memory, too many processes or files) says nothing of the strategy."""
    try:
        yield
    except OSError as exc:
        raise ScoringJobFailed(f"{doing} failed ({type(exc).__name__}: {exc})"[:300]) from exc


class Places:
    """`count` places shared by every process that is given the same folder."""

    def __init__(self, folder: str | Path, count: int):
        self.folder, self.count = Path(folder), count

    def try_take(self) -> int | None:
        """The descriptor that holds a free place, or None. Closing it, or ending, gives the place back."""
        with _of_the_machine("taking a place"):
            for i in range(self.count):
                fd = os.open(self.folder / f"place-{i}", os.O_CREAT | os.O_RDWR, 0o600)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return fd
                except BlockingIOError:
                    os.close(fd)
        return None

    def take(self) -> int:
        while (fd := self.try_take()) is None:
            time.sleep(POLL_SECONDS)
        return fd


# ---------- inside a scoring process ----------

def forked(function: Callable, items: list, places: Places) -> list:
    """[function(item) for item in items], each in a forked process that holds a place while it runs."""
    fork = multiprocessing.get_context("fork")
    results: list = [None] * len(items)
    running: dict = {}                             # {the end its answer comes from: (index, process)}

    def one(answer, item) -> None:
        try:
            found = (None, function(item))
        except Exception as exc:  # noqa: BLE001 - raised again in the process that asked
            found = (exc, None)
        answer.send(found)

    def collect(seconds: float | None) -> None:
        for answer in wait(list(running), seconds):
            index, process = running.pop(answer)
            try:
                error, results[index] = answer.recv()
            except EOFError:
                process.join()
                raise ScoringJobFailed(f"a replay's process ended early (status {process.exitcode})") from None
            finally:
                answer.close()
            process.join()
            if error is not None:
                raise error

    try:
        for index, item in enumerate(items):
            while (place := places.try_take()) is None:
                collect(POLL_SECONDS)
            try:
                with _of_the_machine("starting a replay's process"), warnings.catch_warnings():
                    ours, theirs = fork.Pipe(duplex=False)
                    process = fork.Process(target=one, args=(theirs, item))
                    # Python warns of a fork beside other threads. The only ones here are idle ones of pyarrow.
                    warnings.filterwarnings("ignore", message=".*use of fork", category=DeprecationWarning)
                    process.start()
                running[ours] = (index, process)
                theirs.close()
            finally:
                os.close(place)                    # the child has it too, and keeps it until it ends
        while running:
            collect(None)
    finally:
        for _, process in running.values():
            process.terminate()
        for _, process in running.values():
            process.join()
    return results


def _score(request: dict) -> dict:
    from .developer_scoring import score_strategy_alone

    places = Places(request["places"], request["limit"])
    place = places.take()

    def side_by_side(function, items):
        nonlocal place
        os.close(place)
        results = forked(function, items, places)
        place = places.take()
        return results

    work = Path(request["work"])
    shutil.copytree(request["instance"], work, symlinks=True)
    return score_strategy_alone(Instance(work), request["strategy"], request["answers"], side_by_side)


def main() -> int:
    answer = os.fdopen(os.dup(1), "w")             # nothing else may write into the answer
    os.dup2(2, 1)
    with terminate_as_interrupt():
        request = json.load(sys.stdin)
        try:
            found = {"row": _score(request)}
        except Exception as exc:  # noqa: BLE001 - reported, and it costs only this session
            found = {"problem": f"{type(exc).__name__}: {exc}"[:300]}
    with answer:
        json.dump(found, answer)
    return 0


# ---------- in the bench ----------

class ScoringJobs:
    """The scoring of one bench. `later` starts work in the background, `map` and `score` are what that
    work calls, and `finish` or `stop` ends it."""

    def __init__(self, limit: int | None = None):
        self.limit = default_limit() if limit is None else limit
        self._places = tempfile.TemporaryDirectory(prefix="bench-scoring-")
        self._alive = threading.Semaphore(self.limit)
        self._lock = threading.Lock()
        self._running: set[subprocess.Popen] = set()
        self._stopped = False
        self._later: list[Future] = []
        self._threads = ThreadPoolExecutor(max_workers=256)       # they only wait for the processes

    def later(self, function: Callable, *args, **kwargs) -> None:
        """Call the function in the background."""
        self._later.append(self._threads.submit(function, *args, **kwargs))

    def check(self) -> None:
        """Raise what background work that has ended raised, if any did."""
        for future in self._later:
            if future.done():
                future.result()

    def waiting(self) -> int:
        """How many pieces of background work have not ended."""
        return sum(not future.done() for future in self._later)

    def finish(self, *, quietly: bool = False) -> None:
        """Wait for all background work, then raise what the first piece that failed raised, unless `quietly`."""
        for future in self._later:
            future.exception()
        if not quietly:
            self.check()

    def stop(self) -> None:
        """Stop every job and wait until none is left. It may be called again, and after `finish`."""
        with self._lock:
            self._stopped = True
            running = list(self._running)
        # A job that is told to stop ends its replays and sandboxes itself. If it does not, its whole group goes.
        for send, sig, seconds in ((os.kill, signal.SIGTERM, STOP_SECONDS), (os.killpg, signal.SIGKILL, None)):
            for process in running:
                if process.returncode is None:     # not reaped yet, so the id is still its own
                    with contextlib.suppress(ProcessLookupError, PermissionError):
                        send(process.pid, sig)
            until = None if seconds is None else time.monotonic() + seconds
            while any(process.returncode is None for process in running) and (until is None or time.monotonic() < until):
                time.sleep(POLL_SECONDS)
        self._threads.shutdown(wait=True)
        self._places.cleanup()

    def map(self, function: Callable, items: list) -> list:
        """[function(item) for item in items], each in a thread. For work that waits for `score`."""
        with ThreadPoolExecutor(max_workers=max(1, len(items))) as threads:
            return list(threads.map(function, items))

    def score(self, instance: Instance, strategy_ids: list[str], answers: str | Path) -> list[dict]:
        """The scored rows of these strategies of one session. Nothing is written to `instance`: every job
        makes its own copy beside it. Raises ScoringJobFailed for the first that could not be scored."""
        return self.map(lambda sid: self._one(instance, sid, answers), strategy_ids)

    def _one(self, instance: Instance, strategy_id: str, answers: str | Path) -> dict:
        request = json.dumps({"instance": str(instance.path), "work": str(instance.path.parent / f"job-{strategy_id}"),
                              "strategy": strategy_id, "answers": str(answers), "places": self._places.name,
                              "limit": self.limit})
        # one thread for each job's arithmetic: the places count processors
        env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        with self._alive:
            with self._lock:
                if self._stopped:
                    raise KeyboardInterrupt
                process = subprocess.Popen(COMMAND, cwd=str(REPO_ROOT), env=env, stdin=subprocess.PIPE,
                                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                           start_new_session=True)
                self._running.add(process)
            try:
                out, errors = process.communicate(request)
            finally:
                with self._lock:
                    self._running.discard(process)
        if self._stopped:
            raise KeyboardInterrupt
        try:
            found = json.loads(out)
        except ValueError:
            said = " ".join(errors.split()[-20:])
            raise ScoringJobFailed(f"the scoring process ended early (status {process.returncode})"
                                   + (f": {said}" if said else "")) from None
        if "row" not in found:
            raise ScoringJobFailed(found["problem"])
        return found["row"]


if __name__ == "__main__":
    # through the package, so that ScoringJobFailed is the class developer_scoring knows
    from engine.agents import scoring_jobs
    try:
        status = scoring_jobs.main()
    except KeyboardInterrupt:
        # Sandboxes and replays have ended by now. Python's own shutdown is skipped: it can hang when pyarrow
        # was stopped in the middle of reading a file.
        os._exit(1)
    sys.exit(status)
