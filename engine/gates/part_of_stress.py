"""The part of the stress checks that says what is expected of a strategy, for a backtest: the dearer costs, the late fills
and the nearby settings, by the gate's own replays (core.py). The owner's ranking reads the same three of an evaluation
(engine/ranking/strategy_evidence.py), so a backtest's figure is the one its evaluation will give. Nothing is judged here."""
from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping

from engine.sim.accounting import Inputs, Simulation
from engine.stops import NotFinished, Stopped
from .core import Subject, Timing, _neighbours, _Run, apart


def strategy_of(run: Simulation, block: int, *, claim: str, declared: Mapping, settings: Mapping, starting_cash: float, benchmark_fund: str,
                timing: Timing | None = None) -> _Run:
    """What a replay needs to know of the strategy that a backtest has just run as `run`. `block`: the block length of its edge.
    It holds no market and no code, so it can be sent to another process."""
    return _Run(Subject(None, dict(declared), claim=claim, timing=timing), None, settings, {}, starting_cash, benchmark_fund, limit=0,
                block=block, start=run.start)


def measured_nearby(strategy: _Run, run: Simulation, inputs: Inputs) -> dict:
    """The figures of a nearby setting that the backtest has run anyway, as the stress checks take them; none where they cannot
    be worked out, which counts there as a run that broke off."""
    try:
        return dataclasses.replace(strategy, development=inputs).reading_of(run).numbers
    except Exception:  # noqa: BLE001
        return {}


def part_of_stress(strategy: _Run, submit: Callable, nearby: Mapping[tuple, dict]) -> dict:
    """The stress gate's three checks in its own shape, without their verdicts. `submit`: a Pool's (engine/sim/walkforward.py).
    `nearby`: {(parameter, value): figures} of the settings that the backtest has run (`measured_nearby`); any other that the
    gate tries is run here. Raises NotFinished when the machine stops a replay."""
    st = strategy.settings["stress"]
    dear, late = st["cost_pass_multiple"], st["fill_delay_bars"]
    near = [(name, value) for name, value, _ in _neighbours(strategy.subject.declared, st["nearby_steps"])]
    plan = [("costs", dear), ("late", late[0] if strategy.intraday else late), *(("nearby", item) for item in near if item not in nearby)]
    found = {}
    for item, future in [(item, submit(apart, strategy, item)) for item in plan]:
        found[item] = future.result()[0]
        if isinstance(found[item], Stopped):
            raise NotFinished(found[item].why)
    (_, costs), (_, delayed) = found[plan[0]], found[plan[1]]
    # (reading, figures, permitted) of a nearby setting: one that breaks an account rule is no neighbour
    rows = [{"parameter": item[0], "value": item[1], "permitted": found["nearby", item][2], **found["nearby", item][1]} if item not in nearby
            else {"parameter": item[0], "value": item[1], "permitted": True, **nearby[item]} for item in near]
    checks = {"costs": {"runs": [{"multiple": dear, **costs}]}, "late_fills": {"delays": [delayed]} if strategy.intraday else delayed,
              "nearby_parameters": {"neighbours": rows}}
    return {"name": "stress", "checks": [{"name": name, "numbers": numbers} for name, numbers in checks.items()]}
