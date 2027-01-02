"""What counts as a stop by the machine, and the jobs of signals that it stopped (engine/stops.py)."""
import signal
from types import SimpleNamespace

import numpy as np
import pytest

from engine import stock_groups
from engine.curated import load_index_document
from engine.evaluation import SignalFailed, _holdout_changes, _signal_values
from engine.runner import (OUTPUT_LIMIT, STOPS, JobData, JobResult, Limits, Runner, RunnerConfig, RunnerError, StrategyError, _check_error,
                           _signal_error, _validate)
from engine.sim.accounting import simulate
from engine.sim.sandboxed import interpret, sandbox_factory
from engine.stock_ranking import compute_scores
from engine.stops import NotFinished, by_machine, is_limit, stopped, twice, was_stopped
from tests.synth import two_fund_market
from tests.test_sim_sandboxed import random_market
from tests.test_stock_groups import definition, lake, needs_sandbox  # noqa: F401 - a fixture

TIME = {"type": "TimeLimit", "message": "the code ran past the time limit of 10 seconds and was stopped"}
KILLED, CPU = _signal_error(signal.SIGKILL, Limits()), _signal_error(signal.SIGXCPU, Limits())
CODE = {"type": "ZeroDivisionError", "message": "division by zero"}


@pytest.mark.parametrize("exc, machine", [
    (RunnerError("the sandbox did not start within 60 seconds"), True), (StrategyError(TIME), True),
    (StrategyError(CPU), True), (StrategyError(KILLED), True),
    (SignalFailed("sig-0001 could not be recomputed", TIME), True), (stock_groups.GroupError("TimeLimit"), True),
    (StrategyError({**TIME, "line": 12}), False),            # an exception of its own, by the same name
    (StrategyError(CODE), False), (StrategyError({"type": "BadDecision", "message": "no such fund"}), False),
    (SignalFailed("sig-0001 could not be recomputed", CODE), False), (stock_groups.GroupError(), False), (ValueError("x"), False)])
def test_only_a_limit_or_a_sandbox_that_fails_is_a_stop_by_the_machine(exc, machine):
    assert (stopped(exc) is not None) is machine
    if isinstance(exc, (RunnerError, StrategyError)) and "line" not in getattr(exc, "error", {}):
        assert was_stopped(f"{type(exc).__name__}: {exc}") is machine              # as older records keep it


JOB = "sig-0001 could not be recomputed: "


@pytest.mark.parametrize("text", [
    "StrategyError: TimeLimit: the strategy ran past the time limit of 300 seconds for one simulation and was stopped",
    "StrategyError: TimeLimit: the strategy took more than 0.5 seconds to decide on one bar and was stopped",
    "StrategyError: TimeLimit: the strategy took more than 10 seconds to take the next bar and was stopped",
    "RunnerError: the sandbox did not start within 60 seconds", "NotReady: the sandbox is not set up",
    f"{JOB}{TIME['message']}", f"{JOB}{CPU['message']}", f"ValueError: {JOB}{KILLED['message']}"])
def test_an_older_record_is_read_by_the_whole_text_of_a_stop(text):
    assert was_stopped(text) and by_machine({"report": {}})(text)
    # the same words around or inside another text, or raised by another name, are the strategy's own
    for other in (f"{text.replace('NotReady', 'Error').replace('RunnerError', 'Error')}, it seems", f"StrategyError: ValueError: {text}",
                  f"{JOB}no luck: {text}"):
        assert not was_stopped(other), other
    # and a newer record says it in a field of its own
    assert not by_machine({"report": {"stopped": None}})(text) and not by_machine({"stopped": None, "report": None})(text)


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
    changes, asked = recomputed({7: [TIME]}, late=True, again=True)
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
    digest = load_index_document(storage)[1]
    runner = SimpleNamespace(stock_group=lambda *a: JobResult(ok=False, error=error))
    with pytest.raises(stock_groups.GroupError) as caught:
        stock_groups.compute(storage, digest, runner, "check", keys, definition(), 5)
    assert (stopped(caught.value) is not None) is machine and error["message"] not in str(caught.value)


# ---------- the name of a stop, from the process itself ----------

OWN = (*STOPS, OUTPUT_LIMIT)
RAISES = """Made = type("{name}", (Exception,), {{"__traceback__": None}})


def {entry}:
    raise Made("the code ran past the time limit of 10 seconds and was stopped")
"""
WORDS = TIME["message"]


def test_the_names_of_a_stop_are_those_the_runner_gives():
    assert {CPU["type"], KILLED["type"], TIME["type"]} == set(STOPS) and all(is_limit({"type": name, "line": None}) for name in STOPS)


@pytest.mark.parametrize("name", OWN)
def test_an_error_that_a_process_reports_under_the_name_of_a_stop_is_the_codes_own(lake, tmp_path, name):  # noqa: F811
    for line in (None, 12):
        told = {"type": name, "message": WORDS, "line": line}
        assert _check_error(told) == {"type": "Error", "message": WORDS, "line": line}
        # a strategy's answer for a bar, and the one result of any other job
        with pytest.raises(StrategyError) as caught:
            interpret(3, {"e": told}, 2)
        assert stopped(caught.value) is None and str(caught.value) == f"Error: {WORDS}"
        for entry in ("signal", "explore", "chart", "stock_group"):
            result = _validate(entry, {"ok": False, "error": told}, tmp_path, 5)
            assert not result.ok and result.error["type"] == "Error" and stopped(SignalFailed("sig-0001", result.error)) is None
        # a group of stocks, and the scores of single ones
        storage, keys = lake
        args = storage, load_index_document(storage)[1], SimpleNamespace(stock_group=lambda *a: result), "check", keys
        for work_out, rest in ((stock_groups.compute, (definition(), 5)), (compute_scores, ("def select(s): return s.close > 0\n"
                                                                                           "def score(s): return s.close", (0.0, 1.0)))):
            with pytest.raises(stock_groups.GroupError) as caught:
                work_out(*args, *rest)
            assert stopped(caught.value) is None and not caught.value.too_long


@needs_sandbox
@pytest.mark.parametrize("name", OWN)
def test_a_class_that_hides_its_line_is_no_stop_from_the_sandbox(tmp_path, name):
    runner = Runner(RunnerConfig(tmp_path / "jobs"))
    data = JobData.from_frames(*two_fund_market(80), "real")
    with pytest.raises(SignalFailed, match="sig-0001 could not be recomputed: the code ran past") as caught:
        _signal_values(runner, {"sig-0001": RAISES.format(name=name, entry="signal(data)")}, data, "check")
    assert stopped(caught.value) is None
    for entry in ("explore", "chart"):
        result = runner.run(entry, RAISES.format(name=name, entry=f"{entry}(data)"), data)
        assert result.error == {"type": "Error", "message": WORDS, "line": None}
    inputs, _ = random_market(9, n=60)
    at_once = f"PARAMS = {{}}\n{RAISES.format(name=name, entry='decide(data, state, params)')}"
    while_loading = f"{at_once}\n\nraise Made('{WORDS}')\n"
    for code in (at_once, while_loading):
        with pytest.raises(StrategyError) as caught:
            simulate(inputs, sandbox_factory(runner, code, inputs.market)[0]({}), starting_cash=1000)
        assert caught.value.error == {"type": "Error", "message": WORDS, "line": None} and stopped(caught.value) is None


@needs_sandbox
def test_what_the_runner_stops_is_still_a_stop(tmp_path):
    runner = Runner(RunnerConfig(tmp_path / "jobs", limits=Limits(wall_seconds=1, decision_seconds=0.5, simulation_seconds=5)))
    with pytest.raises(SignalFailed) as caught:
        _signal_values(runner, {"sig-0001": "def signal(data):\n    while True:\n        pass\n"}, JobData.from_frames(*two_fund_market(80), "real"), "check")
    assert "time limit of 1 seconds" in stopped(caught.value)
    inputs, _ = random_market(9, n=60)
    code = "PARAMS = {}\ndef decide(data, state, params):\n    while True:\n        pass\n"
    with pytest.raises(StrategyError) as caught:
        simulate(inputs, sandbox_factory(runner, code, inputs.market)[0]({}), starting_cash=1000)
    assert caught.value.error["type"] == "TimeLimit" and "more than 0.5 seconds" in stopped(caught.value)
