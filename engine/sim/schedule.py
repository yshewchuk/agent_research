"""Decision schedules for five-minute simulations.

A strategy declares when during a session it wants to be asked to decide, and optionally whether
it ends every session flat. Parsed here in its own module so `engine/sim/declared.py` stays
untouched until the second half wires schedules into strategy declarations.

Literal forms:

    DECISIONS = "every"                      # ask on every five-minute bar
    DECISIONS = ["open+6", "close-4"]        # offsets from the open (1..78) and close (0..77)
    DECISIONS = ["10:00", "15:40"]           # New York wall-clock bar-end times (09:35..16:00)
    DECISIONS = ["open+6", "close"]          # "close" is shorthand for "close-0"
    FLAT = True                              # optional (default False): strategy ends each session flat

On a short session (such as a 13:00 early close, 42 bars), any declared slot that does not exist
in that session is skipped, and two declarations that resolve to the same bar are asked once.
"""
from __future__ import annotations

import ast
import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from engine.sandbox.market import MarketData

OPEN_RE = re.compile(r"^open\+([1-9]\d*)$")
CLOSE_RE = re.compile(r"^close-(0|[1-9]\d*)$")
TIME_RE = re.compile(r"^(\d{2}):(\d{2})$")

MAX_OPEN_OFFSET = 78        # regular XNYS session: 09:30 to 16:00 = 78 five-minute bars
MAX_CLOSE_OFFSET = 77       # to_close runs 77 down to 0
MIN_BAR_END_MINUTE = 9 * 60 + 35   # 09:35 (first completed regular bar)
MAX_BAR_END_MINUTE = 16 * 60       # 16:00 (last completed regular bar)
MAX_SLOTS = 78


class ScheduleError(ValueError):
    """A decision schedule declaration is malformed or out of range."""


@dataclass(frozen=True)
class Schedule:
    """A parsed five-minute decision schedule."""

    every: bool = False
    from_open: tuple[int, ...] = ()     # 1-based bar offsets from session open (since_open)
    from_close: tuple[int, ...] = ()    # 0-based bar offsets before session close (to_close)
    times: tuple[int, ...] = ()         # New York wall-clock bar-end minutes since midnight
    flat: bool = False                  # True when the strategy declares it ends each session flat
    slots: tuple[str, ...] = ()         # canonical slot strings in declaration order (empty when every)

    def mask(self, market: MarketData, start: int = 0, stop: int | None = None) -> np.ndarray:
        """Boolean mask over bars [start, stop) that are decision bars under this schedule.

        Slots that do not occur on a short session are skipped; slots resolving to the same bar
        produce a single True entry.
        """
        if market.clock is None:
            raise ValueError("a decision schedule requires a five-minute market with a clock")
        stop = len(market) if stop is None else stop
        if not 0 <= start <= stop <= len(market):
            raise ValueError("expected a valid range of market bars")
        n = stop - start
        if self.every:
            return np.ones(n, dtype=bool)
        selected = np.zeros(n, dtype=bool)
        if self.from_open:
            selected |= np.isin(market.clock["since_open"][start:stop], self.from_open)
        if self.from_close:
            selected |= np.isin(market.clock["to_close"][start:stop], self.from_close)
        if self.times:
            selected |= np.isin(market.keys[start:stop] % 1440, self.times)
        return selected

    def resolve(self, market: MarketData, start: int = 0, stop: int | None = None) -> np.ndarray:
        """Sorted unique market bar indices in [start, stop) where decisions are requested."""
        return np.flatnonzero(self.mask(market, start, stop)).astype(np.int64) + start

    def as_dict(self) -> dict:
        return {"decisions": "every" if self.every else list(self.slots), "flat": self.flat}


def _parse_slot(raw) -> tuple[str, int, str]:
    """Return (kind, value, canonical_label) where kind is 'open', 'close' or 'time'."""
    if not isinstance(raw, str):
        raise ScheduleError("each schedule entry must be a string such as 'open+6', 'close-4' or '10:00'")
    if raw == "close":
        return "close", 0, "close-0"
    if m := OPEN_RE.match(raw):
        offset = int(m.group(1))
        if not 1 <= offset <= MAX_OPEN_OFFSET:
            raise ScheduleError(f"{raw!r}: offset from open must be between 1 and {MAX_OPEN_OFFSET}")
        return "open", offset, f"open+{offset}"
    if m := CLOSE_RE.match(raw):
        offset = int(m.group(1))
        if not 0 <= offset <= MAX_CLOSE_OFFSET:
            raise ScheduleError(f"{raw!r}: offset from close must be between 0 and {MAX_CLOSE_OFFSET}")
        return "close", offset, f"close-{offset}"
    if m := TIME_RE.match(raw):
        hour, minute = int(m.group(1)), int(m.group(2))
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ScheduleError(f"{raw!r}: not a valid clock time")
        total = hour * 60 + minute
        if total % 5 != 0 or not MIN_BAR_END_MINUTE <= total <= MAX_BAR_END_MINUTE:
            raise ScheduleError(
                f"{raw!r}: bar-end time must be a five-minute boundary between 09:35 and 16:00 New York time"
            )
        return "time", total, f"{hour:02d}:{minute:02d}"
    raise ScheduleError(
        f"unrecognised schedule slot {raw!r}; expected 'open+N', 'close-N', 'close' or 'HH:MM'"
    )


def parse_schedule(spec: Schedule | str | Sequence[str], *, flat: bool | None = None) -> Schedule:
    """Parse a schedule literal ('every' or a sequence of slot strings) or validate a Schedule."""
    if flat is not None and not isinstance(flat, bool):
        raise ScheduleError("flat must be True or False")
    if isinstance(spec, Schedule):
        if flat is not None and flat != spec.flat:
            raise ScheduleError("flat argument conflicts with Schedule.flat")
        return spec
    use_flat = bool(flat)
    if spec == "every":
        return Schedule(every=True, flat=use_flat)
    if isinstance(spec, (str, bytes)) or not isinstance(spec, Sequence):
        raise ScheduleError("DECISIONS must be 'every' or a non-empty list of times such as ['open+6', 'close-4']")
    if len(spec) == 0:
        raise ScheduleError("DECISIONS must name at least one decision time, or 'every'")
    if len(spec) > MAX_SLOTS:
        raise ScheduleError(f"DECISIONS lists {len(spec)} times; at most {MAX_SLOTS} are allowed (or use 'every')")
    from_open: list[int] = []
    from_close: list[int] = []
    times: list[int] = []
    slots: list[str] = []
    seen: set[str] = set()
    for item in spec:
        kind, value, label = _parse_slot(item)
        if label in seen:
            raise ScheduleError(f"DECISIONS names {label!r} more than once")
        seen.add(label)
        slots.append(label)
        if kind == "open":
            from_open.append(value)
        elif kind == "close":
            from_close.append(value)
        else:
            times.append(value)
    return Schedule(
        every=False,
        from_open=tuple(sorted(from_open)),
        from_close=tuple(sorted(from_close)),
        times=tuple(sorted(times)),
        flat=use_flat,
        slots=tuple(slots),
    )


def _top_level(tree: ast.Module, name: str) -> ast.expr | None:
    found = []
    for statement in tree.body:
        targets = (statement.targets if isinstance(statement, ast.Assign) else
                   [statement.target] if isinstance(statement, ast.AnnAssign) else [])
        if any(isinstance(t, ast.Name) and t.id == name for t in targets):
            if len(targets) != 1 or statement.value is None:
                raise ScheduleError(f"{name} must be assigned on its own, as `{name} = ...`")
            found.append(statement.value)
    if len(found) > 1:
        raise ScheduleError(f"{name} is assigned more than once at the top level; declare it once")
    return found[0] if found else None


def read_schedule(text: str) -> Schedule:
    """Read DECISIONS (required) and FLAT (optional, default False) from strategy source text
    without executing it."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
        raise ScheduleError(f"the code does not parse: {getattr(e, 'msg', type(e).__name__)}") from None
    node = _top_level(tree, "DECISIONS")
    if node is None:
        raise ScheduleError("the code must declare its decision schedule at the top level as "
                            "DECISIONS = ['open+6', 'close-4'] or DECISIONS = 'every'")
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        spec: str | list[str] = node.value
    elif isinstance(node, (ast.List, ast.Tuple)):
        items: list[str] = []
        for elt in node.elts:
            if not isinstance(elt, ast.Constant) or not isinstance(elt.value, str):
                raise ScheduleError("DECISIONS entries must be string literals such as 'open+6' or 'close-4'")
            items.append(elt.value)
        spec = items
    else:
        raise ScheduleError("DECISIONS must be 'every' or a literal list of times such as ['open+6', 'close-4']")

    flat = False
    flat_node = _top_level(tree, "FLAT")
    if flat_node is not None:
        if not isinstance(flat_node, ast.Constant) or not isinstance(flat_node.value, bool):
            raise ScheduleError("FLAT must be written out as True or False")
        flat = flat_node.value

    return parse_schedule(spec, flat=flat)
