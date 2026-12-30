"""What counts as a stop by the machine, and the jobs of signals that it stopped (engine/stops.py)."""
from types import SimpleNamespace

import numpy as np
import pytest

from engine import stock_groups
from engine.evaluation import SignalFailed, _holdout_changes
from engine.runner import JobResult, RunnerError, StrategyError
from engine.stops import NotFinished, stopped, twice, was_stopped
from tests.test_stock_groups import definition, lake  # noqa: F401 - a fixture

TIME = {"type": "TimeLimit", "message": "the code ran past the time limit of 10 s"}
CODE = {"type": "ZeroDivisionError", "message": "division by zero"}


@pytest.mark.parametrize("exc, machine", [
    (RunnerError("the sandbox did not start within 60 seconds"), True), (StrategyError(TIME), True),
    (StrategyError({"type": "CpuLimit", "message": "30 s"}), True), (StrategyError({"type": "Killed", "message": "signal 9"}), True),
    (SignalFailed("sig-0001 could not be recomputed", TIME), True), (stock_groups.GroupError("TimeLimit"), True),
    (StrategyError({**TIME, "line": 12}), False),            # an exception of its own, by the same name
    (StrategyError(CODE), False), (StrategyError({"type": "BadDecision", "message": "no such fund"}), False),
    (SignalFailed("sig-0001 could not be recomputed", CODE), False), (stock_groups.GroupError(), False), (ValueError("x"), False)])
def test_only_a_limit_or_a_sandbox_that_fails_is_a_stop_by_the_machine(exc, machine):
    assert (stopped(exc) is not None) is machine
    if isinstance(exc, (RunnerError, StrategyError)) and "line" not in getattr(exc, "error", {}):
        assert was_stopped(f"{type(exc).__name__}: {exc}") is machine              # as older records keep it


def test_a_run_is_tried_twice_and_no_more():
    calls = []

    def run(times):
        calls.append(1)
        if len(calls) <= times:
            raise RunnerError("busy")
        return "done"

    assert twice(run, 1) == "done" and len(calls) == 2
    calls.clear()
    with pytest.raises(NotFinished, match="not finished: the machine was too busy, or the strategy is too slow"):
        twice(run, 5)
    assert len(calls) == 2


class Bars:
    """Stands for the days a signal is recomputed on."""
    def __init__(self, n):
        self.keys, self.n = np.arange(n), n

    def __len__(self):
        return self.n

    def market(self):
        return self

    def truncated(self, key):
        return Bars(key + 1)

    def label(self, i):
        return f"day {i}"


def recomputed(errors, late=False, **options):
    """`_holdout_changes` over cuts at 3, 5 and 7 of ten days; `errors` maps a cut to what its jobs end with, in turn."""
    asked = []

    def run(kind, code, data, tag, group):
        asked.append(data.n - 1)
        if left := errors.get(data.n - 1):
            return JobResult(ok=False, error=left.pop(0))
        return JobResult(ok=True, arrays={"signal": np.arange(data.n) + (data.n if late else 0.0)})

    changes = _holdout_changes(SimpleNamespace(run=run), {"sig-0001": "code"}, Bars(10), "tag", {}, {"sig-0001": np.arange(10.0)}, [3, 5, 7], **options)
    return changes, asked


def test_a_shortened_history_that_the_machine_stopped_is_tried_once_more_after_the_others():
    changes, asked = recomputed({5: [TIME]}, again=True)
    assert changes == {} and sorted(asked) == [3, 5, 5, 7] and asked[-1] == 5
    changes, asked = recomputed({5: [TIME]}, late=True, again=True)
    assert changes["sig-0001"]["bars_differing"] == 8                              # the second try is compared as well
    with pytest.raises(NotFinished):
        recomputed({5: [TIME, TIME]}, again=True)
    # an error of the signal's code is the signal's own, and in the final test nothing is tried again
    for errors, options, machine in (({5: [CODE]}, {"again": True}, False), ({5: [TIME]}, {}, True)):
        with pytest.raises(SignalFailed) as caught:
            recomputed(errors, **options)
        assert (stopped(caught.value) is not None) is machine


@pytest.mark.parametrize("error, machine", [(TIME, True), (CODE, False)])
def test_a_series_over_many_stocks_says_whether_the_machine_stopped_it(lake, error, machine):  # noqa: F811
    storage, keys = lake
    digest = stock_groups.load_index_document(storage)[1]
    runner = SimpleNamespace(stock_group=lambda *a: JobResult(ok=False, error=error))
    with pytest.raises(stock_groups.GroupError) as caught:
        stock_groups.compute(storage, digest, runner, "check", keys, definition(), 5)
    assert (stopped(caught.value) is not None) is machine and error["message"] not in str(caught.value)
