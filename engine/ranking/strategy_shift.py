"""`research strategies shift --strategy ID`: how much of the strategy's edge is left without the timing of its signals?

Owner only. The strategy is run again on a new copy of its own session's data, which ends at its cap, with its signals late,
all together and one by one (engine/tools/time_shift.py). So nothing of a final test or of paper is read, and nothing of an evaluation. The result is a line in
`time_shifts/` of the ledger, with every delayed version of every view. No tool reads it, and neither the ranking nor a gate does: it says
nothing that they do not count already (docs/ranking-strategies.md, "The time shift").
"""
from __future__ import annotations

import time
from collections.abc import Iterator, Mapping

from ..config import Instance
from ..evaluation import checked_spec, evaluation_config, signal_codes
from ..gates import claim_of
from ..gates.settings import for_sessions, in_store
from ..ledger import Ledger
from ..sim.schedule import read_schedule
from ..similar import _replay
from ..tools.signals import values_of
from ..tools.strategies import _apart, _factory, account, fund_record, measured_bar
from ..tools.time_shift import CAVEATS, SAYS, answers, longest_horizon, time_shift
from ..tools.universe import store_names


class Refused(Exception):
    """Why there is no answer for this strategy."""


def _measured(ctx, sid: str) -> dict:
    """The time shift of a recorded strategy on this run's data and account, from its own first measured day."""
    spec, code = checked_spec(ctx.ledger, sid)
    signal_codes(ctx.ledger, spec)                               # check the hashes and the store before anything runs
    horizon = longest_horizon((ctx.ledger.read_signal(s) for s in spec["signals"]), ctx.interval)
    signals, funds = values_of(ctx, spec["signals"]), fund_record(ctx, spec["signals"])
    start, _ = measured_bar(ctx, signals, spec.get("stand_ins"), funds)
    inputs, local = account(ctx)
    make_source, _ = _factory(ctx, code, inputs, signals, funds)
    settings = in_store(evaluation_config(ctx.inst, ctx.store)[0], store_names(ctx))
    options = {k: local[k] for k in ("starting_cash", "max_orders_per_week")}
    if ctx.interval == "5m":
        settings = for_sessions(settings)
        options.update(schedule=read_schedule(code), placement_bars=spec["placement_bars"])
    clock = time.monotonic()
    with _apart(ctx, code, inputs, signals, funds) as apart:
        found = time_shift(inputs, make_source, spec["params"], signals=spec["signals"], claim=claim_of(spec), start=start, horizon=horizon,
                           settings=settings, options=options, parallel=ctx.runner.config.parallel, apart=apart)
    return {"strategy_id": sid, "checksum": spec["checksum"], "seen_through": spec["seen_through"], **found, "seconds": round(time.monotonic() - clock, 1)}


def shift(inst: Instance, sid: str) -> dict:
    """Measure one strategy and keep the result."""
    ledger = Ledger(inst.ledger_dir)
    spec = ledger.read_strategy(sid)
    found, errors = _replay(inst, ledger, {sid: spec}, spec["store"], True, _measured)
    if sid in errors:
        raise Refused(errors[sid])
    ledger.add_time_shift(found[sid])
    return found[sid]


def report(r: Mapping) -> Iterator[str]:
    def percent(x: float) -> str:
        return f"{100 * x:+.1f}"

    unit = "points a year" if r["measure"] == "annual_edge" else "percent"
    days, at, says = "days", "", SAYS[r["claim"]]
    if r.get("interval") == "5m":
        days, at, says = "sessions", ", at the same time of day,", says.replace("fixed mix", "mix by time of day")
    yield f"{r['strategy_id']}: how much is left when its signals are read late. For you only, and it decides nothing."
    for line in answers(r):
        yield f"  {line}"
    yield f"  {CAVEATS}"
    yield (f"  Measured: {says}, in {unit}, from {r['measured_from']} to {r['measured_to']}, the last three quarters of its "
           f"development {days}. Its own result there: {percent(r['own'])}, {r['orders_a_year']:.0f} orders a year, {r['average_invested']:.0%} invested.")
    yield f"  The same {len(r['delays'])} delays of {min(r['delays'])} to {max(r['delays'])} {days}{at} in each row:"
    for v in r["views"]:
        if "unavailable" in v:
            continue
        low, high = v["range_90"]
        behind = "the same result every time" if v["strength"] is None else f"its own lies {v['strength']:+.1f} of their standard deviations above the average"
        yield (f"    {v['late']} late: {percent(v['result'])} on average ({percent(low)} to {percent(high)}), {v['orders_a_year']:.0f} orders a year, "
               f"{v['average_invested']:.0%} invested; {behind}" + (f"; {v['failed']} more broke a rule or failed" if v["failed"] else "")
               + ("" if r["measure"] == "annual_edge" else f"; yearly return beyond the mix {percent(v['annual_edge'])}, its own {percent(r['annual_edge'])}") + ".")
