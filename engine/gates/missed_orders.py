"""The first of the stress checks' replays with missed orders (core.py), for a developer before the hand-in: does the strategy still keep
to the account's rules when an order now and then is not filled? A replay says where it broke off and nothing else, so no figure of it can
reach a reply or a record."""
from __future__ import annotations

import builtins
import dataclasses
from collections.abc import Callable, Mapping

from engine.runner import StrategyError
from engine.sim.accounting import Inputs, RuleBreach
from engine.sim.decisions import DecisionSource, Params, close_source
from engine.sim.funds import FUND_RULE
from engine.stops import is_limit
from .core import Subject, Timing, _Run, with_missed_orders

CODE_FAILED = "code_failed"              # in the place of a rule: the strategy's own code raised, a break-off in the stress checks as well


def strategy_of(declared: Mapping, *, settings: Mapping, starting_cash: float, start: int, timing: Timing | None = None) -> _Run:
    """What a replay needs to know of the strategy. It holds no market and no code, so it can be sent to another process."""
    return _Run(Subject(None, dict(declared), timing=timing), None, settings, {}, starting_cash, "", limit=0, start=start)


class _Asked:
    """A decision source that remembers the bar it was last asked about."""

    def __init__(self, source: DecisionSource):
        self.source, self.bar = source, None

    def decide(self, bar, holdings):
        self.bar = bar
        return self.source.decide(bar, holdings)

    def close(self) -> None:
        close_source(self.source)


def break_off(inputs: Inputs, make_source: Callable[[Params], DecisionSource], strategy: _Run, i: int) -> tuple[int, str, str] | None:
    """A task of engine/sim/processes.py: (bar, rule, detail) of where the `i`-th replay broke off, or None for one that ran to its end.
    What the machine stopped is raised."""
    asked = []

    def source(params, _market):
        asked.append(_Asked(make_source(params)))
        return asked[-1]

    run = dataclasses.replace(strategy, subject=dataclasses.replace(strategy.subject, make_source=source), development=inputs)
    try:
        run.run(**with_missed_orders(run.settings["stress"], i))
    except RuleBreach as exc:
        detail = exc.detail
        if exc.rule in ("unknown_fund", FUND_RULE) and not detail.startswith(tuple(map(repr, inputs.market.symbols))):
            detail = "a weight for a name that is no fund of this data"       # the code made the name up, and could write a figure into it
        return exc.bar, exc.rule, detail
    except StrategyError as exc:
        if is_limit(exc.error):
            raise
        # its message is the code's own text, and so is the name of an error that Python does not have
        kind, line = exc.error.get("type"), exc.error.get("line")
        return asked[-1].bar, CODE_FAILED, (f"the code raised {kind if kind in vars(builtins) else 'an error'} on line {line}" if line else
                                            "the code failed, or gave an answer that the engine does not accept")
    return None
