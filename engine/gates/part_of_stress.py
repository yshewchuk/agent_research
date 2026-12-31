"""The part of the stress checks that says what is expected of a strategy, for a backtest: the dearer costs, the late fills
and the nearby settings, by the gate's own replays (core.py). The owner's ranking reads the same three of an evaluation
(engine/ranking/strategy_evidence.py), so a backtest's figure is the one its evaluation will give. Nothing is judged here."""
from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence

from engine.sim.accounting import Inputs, Simulation
from engine.stops import NotFinished, Stopped
from .core import NOT_ALLOWED, Subject, Timing, _neighbours, _Run, apart

ORDER_LIMIT = "max_orders_per_week"      # ends a backtest's run of a nearby setting, and no replay of the gate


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


def known_nearby(rows: Sequence[Mapping]) -> dict[tuple, dict]:
    """{(parameter, value): its row in the gate} of the nearby settings that the backtest has run, from the rows of `nearby_parameters`.
    One that broke a rule breaks it in the gate too, but for the limit of orders, which only a backtest holds it to: that one is left out."""
    out = {}
    for row in rows:
        if "measured" in row:
            out[row["parameter"], row["value"]] = {"permitted": True, **row["measured"]}
        elif (breach := row.get("breach")) and breach["rule"] != ORDER_LIMIT:
            out[row["parameter"], row["value"]] = {"permitted": breach["rule"] not in NOT_ALLOWED, "breach": dict(breach)}
    return out


def replays(strategy: _Run, nearby: Mapping[tuple, dict]) -> list[tuple]:
    """What has to be run for `part_of_stress`, each the length of the strategy's own run: the dearer costs, one late fill, and the
    settings that the gate tries and that `nearby` does not hold."""
    st = strategy.settings["stress"]
    late = st["fill_delay_bars"]
    near = _neighbours(strategy.subject.declared, st["nearby_steps"])
    return [("costs", st["cost_pass_multiple"]), ("late", late[0] if strategy.intraday else late),
            *(("nearby", (name, value)) for name, value, _ in near if (name, value) not in nearby)]


def part_of_stress(strategy: _Run, submit: Callable, nearby: Mapping[tuple, dict]) -> dict:
    """The stress gate's three checks in its own shape, without their verdicts. `submit`: a Pool's (engine/sim/walkforward.py).
    `nearby`: from `known_nearby`. Raises NotFinished when the machine stops a replay."""
    found, plan = {}, replays(strategy, nearby)
    for item, future in [(item, submit(apart, strategy, item)) for item in plan]:
        found[item] = future.result()[0]
        if isinstance(found[item], Stopped):
            raise NotFinished(found[item].why)
    (_, costs), (_, delayed) = found[plan[0]], found[plan[1]]
    rows = []
    for name, value, _ in _neighbours(strategy.subject.declared, strategy.settings["stress"]["nearby_steps"]):
        known = nearby.get((name, value))
        if known is None:
            _, numbers, permitted = found["nearby", (name, value)]
            known = {"permitted": permitted, **numbers}
        rows.append({"parameter": name, "value": value, **known})
    checks = {"costs": {"runs": [{"multiple": plan[0][1], **costs}]}, "late_fills": {"delays": [delayed]} if strategy.intraday else delayed,
              "nearby_parameters": {"neighbours": rows}}
    return {"name": "stress", "checks": [{"name": name, "numbers": numbers} for name, numbers in checks.items()]}
