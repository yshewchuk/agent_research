"""Runs that the machine stopped, which say nothing certain about a strategy.

A time limit, a killed process and a sandbox that does not start can all come from a machine that is too busy. In gates 1
to 5 such a run is tried once more, alone, and `NotFinished` ends the evaluation if it is stopped again: no verdict and no
record. After the release of the holdout nothing is tried again. What the strategy's own code raises is no such stop. Scores of
single stocks over more years than one job may write are one (GroupError in engine/stock_groups.py).
docs/evaluation.md, "A run stopped by the machine", explains the rule.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from .runner import RunnerError, StrategyError

LIMITS = ("TimeLimit", "CpuLimit", "Killed")     # the runner's names for a time limit and for a killed process
MESSAGE = "not finished: the machine was too busy, or the strategy is too slow"
# The same in the texts of older records, which hold no origin: the whole text has to be one that the engine wrote. It is that of a
# strategy's run, of the runner's own failure, or of a signal's job, whose name the error of its evaluation can carry in front.
_N = r"[\d.e+-]+"
_JOB = (rf"the code ran past the time limit of {_N} seconds and was stopped"
        rf"|the code used more than {_N} seconds of processor time and was stopped|the process was killed \(processor time or memory limit\)")
_RUN = (rf"TimeLimit: the strategy (ran past the time limit of {_N} seconds for one simulation|took more than {_N} seconds to (decide on one bar"
        rf"|take the next bar)) and was stopped|({'|'.join(LIMITS)}): ({_JOB})")
_RECORDED = re.compile(rf"StrategyError: ({_RUN})|(RunnerError|NotReady): .*"
                       rf"|((ValueError|SignalFailed): )?sig-\d+ could not be recomputed: ({_JOB})", re.S)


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
    """`stopped` for the text of an error in a record from before 30 December 2026, which says nothing else of its origin. A newer
    record says it in a field of its own, `stopped`, and its texts are never asked: the submitted code can raise any words."""
    return isinstance(text, str) and _RECORDED.fullmatch(text) is not None


def by_machine(evaluation: Mapping) -> Callable[[object], bool]:
    """Which error texts of an evaluation stand for a stop by the machine. None where its record says so in `stopped`: what the
    machine stops in gates 1 to 5 leaves no record, and what it stops in the final test is kept in that field alone."""
    newer = "stopped" in evaluation or "stopped" in (evaluation.get("report") or {})
    return (lambda text: False) if newer else was_stopped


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
