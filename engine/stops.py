"""Runs that the machine stopped, which say nothing certain about a strategy.

A time limit, a killed process and a sandbox that does not start can all come from a machine that is too busy. In gates 1
to 5 such a run is tried once more, alone, and `NotFinished` ends the evaluation if it is stopped again: no verdict and no
record. After the release of the holdout nothing is tried again. What the strategy's own code raises is no such stop.
docs/evaluation.md, "A run stopped by the machine", explains the rule.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from .runner import RunnerError, StrategyError

LIMITS = ("TimeLimit", "CpuLimit", "Killed")     # the runner's names for a time limit and for a killed process
MESSAGE = "not finished: the machine was too busy, or the strategy is too slow"
# the same in the texts that older records kept: of a strategy's run, of the runner's own failure, and of a signal's job
_RECORDED = re.compile(rf"^(StrategyError: ({'|'.join(LIMITS)}):|RunnerError:|NotReady:)"
                       r"|the code ran past the time limit of |seconds of processor time and was stopped|the process was killed \(")


class NotFinished(Exception):
    """The machine stopped a run of gates 1 to 5 twice. There is no verdict."""

    def __init__(self, why: str):
        super().__init__(f"{MESSAGE} ({why})")
        self.why = why

    def __reduce__(self):
        return type(self), (self.why,)


@dataclass(frozen=True)
class Stopped:
    """What a replay gives in place of its result when the machine stopped it."""
    why: str


def is_limit(error: Mapping | None) -> bool:
    """Whether the error of a sandbox job is a stop by the machine. An error that the submitted code raised names its line,
    whatever the code called it."""
    return (error or {}).get("type") in LIMITS and error.get("line") is None


def stopped(exc: BaseException) -> str | None:
    """What stopped the run, in words, or None for an error of the strategy itself. An error that stands for a job of the
    sandbox says it in `stopped`."""
    if isinstance(exc, RunnerError) or isinstance(exc, StrategyError) and is_limit(exc.error):
        return f"{type(exc).__name__}: {exc}"[:300]
    return getattr(exc, "stopped", None)


def was_stopped(text) -> bool:
    """`stopped` for the text of an error in a record."""
    return isinstance(text, str) and _RECORDED.search(text) is not None


def unless_stopped(run: Callable, *args):
    """`run(*args)`, or `Stopped` where the machine stopped it."""
    try:
        return run(*args)
    except Exception as exc:
        if (why := stopped(exc)) is None:
            raise
        return Stopped(why)


def last_try(run: Callable, *args):
    """`run(*args)` for a run that was stopped once. NotFinished if it is stopped again."""
    found = unless_stopped(run, *args)
    if isinstance(found, Stopped):
        raise NotFinished(found.why)
    return found


def twice(run: Callable, *args):
    """`run(*args)`, and once more if the machine stopped it."""
    found = unless_stopped(run, *args)
    return last_try(run, *args) if isinstance(found, Stopped) else found
