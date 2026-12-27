"""The places of a benchmark: how many sessions run at once, whichever market they are on, and whose turn it is.

A part is one trial: the sessions of one set-up on one market. The parts of a market make a group and begin together,
and the next group begins as soon as those before it leave a place free. So every place is taken while sessions are left,
and few parts are open at a time.

**The set-ups take turns.** Within a group places are given one at a time in a fixed order: a session of each part, then
again one of each, the first part going last in the next round, and the next group starting one part further on. For two
set-ups that is A B, B A, A B on one market and B A, A B, B A on the next. So all set-ups meet the same hours and the same
load on the machine. A place waits for the session whose turn it is, which is a matter of seconds.
"""
from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, wait


def turns(sizes: list[int], first: int) -> list[int]:
    """The order in which parts with these numbers of sessions get their places; part `first` (modulo) begins."""
    n = len(sizes)
    return [at for k in range(max(sizes, default=0)) for i in range(n) if k < sizes[at := (first + k + i) % n]]


def run_parts(groups: list[list[tuple[int, Callable]]], places: int, stop: threading.Event) -> None:
    """Run every part, given as (its number of sessions, function). The function is called in a thread of its own with
    a gate: each of its sessions runs inside `with gate:`.

    When a part fails no other group begins. Those already begun are finished, and then the first failure is raised. When
    this is interrupted (Ctrl-C) `stop` is set, which the sessions look at, and it returns once all have ended."""
    changed, failed = threading.Condition(), threading.Event()
    free, queue, left = places, [], {}         # `queue`: whose turn it is, a part for each place still to be given

    class Gate:
        def __init__(self, part: tuple):
            self.part = part

        def __enter__(self) -> None:
            nonlocal free
            with changed:                         # a session more than its part named is let in without a turn
                changed.wait_for(lambda: free > 0 and (self.part not in queue or queue[0] == self.part))
                if self.part in queue:
                    queue.pop(0)
                free -= 1
                changed.notify_all()

        def __exit__(self, *_) -> None:
            nonlocal free
            with changed:
                free += 1
                left[self.part] -= 1
                changed.notify_all()

    def run(part: tuple, does: Callable) -> None:
        try:
            does(Gate(part))
        except BaseException as e:
            failed.set()
            if not isinstance(e, Exception):
                stop.set()
            raise
        finally:
            with changed:                         # also the sessions that never came to the gate
                left[part] = 0
                queue[:] = [other for other in queue if other != part]
                changed.notify_all()

    begun = []
    with ThreadPoolExecutor(max_workers=max(1, sum(map(len, groups)))) as pool:
        try:
            for g, group in enumerate(groups):
                with changed:
                    changed.wait_for(lambda: failed.is_set() or sum(left.values()) < places)
                    if failed.is_set():
                        break
                    left.update({(g, at): max(1, sessions) for at, (sessions, _) in enumerate(group)})
                    queue += [(g, at) for at in turns([sessions for sessions, _ in group], g)]
                begun += [pool.submit(run, (g, at), does) for at, (_, does) in enumerate(group)]
            wait(begun)
        except BaseException:
            stop.set()
            with changed:                         # no turn is waited for that a part not begun would have had
                queue.clear()
                changed.notify_all()
            raise
    for part in begun:
        part.result()
