"""Tasks for tests/test_processes.py, in a module that a new process can import (it knows the test files by no name)."""
import os
import signal
import time

from engine.runner import StrategyError
from engine.sim.accounting import RuleBreach
from engine.sim.decisions import Holdings, close_source

HANGS = '''PARAMS = {}


def decide(data, state, params):
    while True:
        pass
'''


HOLDINGS = Holdings({"AAA": 0, "BBB": 0}, 1000.0, 1000.0, {"AAA": 0.0, "BBB": 0.0})


def where(inputs, make_source):
    return os.getpid(), len(inputs.market)


def waits(inputs, make_source, seconds):
    """When it ran, by the clock that all processes of the machine share."""
    begun = time.monotonic()
    time.sleep(seconds)
    return begun, time.monotonic()


def one_decision(inputs, make_source, params):
    source = make_source(params)
    try:
        source.decide(50, HOLDINGS)
    finally:
        close_source(source)


def fails(inputs, make_source, kind):
    raise {"breach": RuleBreach(7, "no_margin", "too much"), "key": KeyError("absent"),
           "strategy": StrategyError({"type": "ValueError", "line": 3, "message": "late"})}[kind]


def fails_in_a_way_that_cannot_be_sent(inputs, make_source):
    class Local(Exception):
        pass
    raise Local("only here")


def killed(inputs, make_source, params=None):
    if params is not None:                       # with a sandbox under way
        source = make_source(params)
        source.decide(50, HOLDINGS)
    os.kill(os.getpid(), signal.SIGKILL)
