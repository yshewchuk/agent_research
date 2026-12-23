"""When an order placed by hand fills on five-minute bars, and so where a window can be entered and
left. The one place that says it: the simulator trades by it (engine/sim/accounting.py), outcomes
are measured by it (engine/outcomes.py), and `study` shows the same outcomes (later.py).

An order is decided at the end of a bar, when its values are known. It is entered by hand over the
next `placement_bars` bars and fills at the open of the bar after them. An order still being
entered when the session ends waits for the next session's first open. A fund has one order at a
time, so an exit is decided at the earliest at the end of the bar in which the entry filled.

Bars are counted as everywhere on this track: positions in the schedule, the first bar of a
session following the last bar of the one before. Fills outside the regular session, when they
come, belong in `fill_bar` and `last_fill`; `window` and everything that calls it follow.
"""
from __future__ import annotations

import numpy as np

DEFAULT_PLACEMENT_BARS = 1


def fill_bar(decided, session_last, placement_bars: int):
    """The bar at whose open an order decided at the end of bar `decided` fills. `session_last`: the
    last bar of the session `decided` lies in. A result beyond it is the next session's first bar.
    Numbers, or arrays of them."""
    due = decided + 1 + placement_bars
    return due + (due > session_last) * (session_last + 1 - due)


def last_fill(session_last):
    """The last bar of a session at whose open an order can fill."""
    return session_last


def shortest_hold(placement_bars: int) -> int:
    """The fewest bars between an entry and the exit that can follow it."""
    return placement_bars + 1


def entry(kind: str, to_close: np.ndarray, waited: int) -> np.ndarray:
    """For a signal known at the end of each bar: the bar at whose open a window of this kind is
    entered when `waited` whole bars pass first, -1 where the session no longer allows it. An
    overnight window has one entry, the session's last fill, and the wait decides who can still get it."""
    t = np.arange(len(to_close))
    last = t + to_close
    due = fill_bar(t, last, waited)
    if kind == "bars":
        return due
    return np.where(due <= last_fill(last), last_fill(last) if kind == "overnight" else due, -1)


def window(kind: str, to_close: np.ndarray, horizon: int | None, placement_bars: int) -> tuple[np.ndarray, np.ndarray]:
    """For a signal known at the end of each bar: the bar at whose open the window is entered and the
    bar at whose open it is left, -1 for both where it cannot be entered.

        bars       enter at the first fill, leave `horizon` bars later. An exit due in the first bars
                   of a session, where no order can fill yet, was decided the day before and fills at
                   that session's first open
        to_close   enter at the first fill, leave at the session's last one
        overnight  enter at the session's last fill, leave at the next session's first open

    A position at or past the end of the data means its bar is not there: such a window has no
    outcome either. `horizon` must be at least `shortest_hold`."""
    t = np.arange(len(to_close))
    last = t + to_close
    enter = fill_bar(t, last, placement_bars)
    if kind == "bars":
        decided = enter + horizon - 1 - placement_bars             # the bar whose end the exit is decided at
        inside = decided < len(t)
        leave = np.full(len(t), len(t))
        leave[inside] = fill_bar(decided[inside], last[decided[inside]], placement_bars)
        return enter, leave
    if kind == "to_close":
        leave = last_fill(last)
        possible = enter + shortest_hold(placement_bars) <= leave
    elif kind == "overnight":
        possible = enter <= last_fill(last)
        enter, leave = last_fill(last), last + 1
    else:
        raise ValueError(f"unknown window {kind!r}")
    return np.where(possible, enter, -1), np.where(possible, leave, -1)
