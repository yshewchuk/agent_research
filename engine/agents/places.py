"""The places of a benchmark: how many sessions run at once, whichever market they are on.

A part is one trial: the sessions of one set-up on one market. Parts begin in their order, and the next one
begins as soon as those begun before it leave a place free. So every place is taken while sessions are left,
and few parts are open at a time.
"""
from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, wait


def run_parts(parts: list[tuple[int, Callable]], places: int, stop: threading.Event) -> None:
    """Run every part, given as (its number of sessions, function). The function is called in a thread of its own with
    a gate: each of its sessions runs inside `with gate:`.

    When a part fails no other begins. Those already begun are finished, and then the first failure is raised. When
    this is interrupted (Ctrl-C) `stop` is set, which the sessions look at, and it returns once all have ended."""
    free, changed = threading.Semaphore(places), threading.Condition()
    left, failed = [0] * len(parts), threading.Event()

    class Gate:
        def __init__(self, at: int):
            self.at = at

        def __enter__(self) -> None:
            free.acquire()

        def __exit__(self, *_) -> None:
            free.release()
            with changed:
                left[self.at] -= 1
                changed.notify_all()

    def run(at: int, part: Callable) -> None:
        try:
            part(Gate(at))
        except BaseException as e:
            failed.set()
            if not isinstance(e, Exception):
                stop.set()
            raise
        finally:
            with changed:                         # also the sessions that never came to the gate
                left[at] = 0
                changed.notify_all()

    begun = []
    with ThreadPoolExecutor(max_workers=max(1, len(parts))) as pool:
        try:
            for at, (sessions, part) in enumerate(parts):
                with changed:
                    changed.wait_for(lambda: failed.is_set() or sum(left) < places)
                    if failed.is_set():
                        break
                    left[at] = max(1, sessions)
                begun.append(pool.submit(run, at, part))
            wait(begun)
        except BaseException:
            stop.set()
            raise
    for part in begun:
        part.result()
