"""`research strategies shift --strategy ID`: does the strategy's money come from when its signals speak?

Owner only. The strategy is run again on a new copy of its own session's data, which ends at its cap, with its signals moved
in time (engine/tools/time_shift.py). So nothing of a final test or of paper is read, and nothing of an evaluation. The result is a line in
`time_shifts/` of the ledger, with every moved version. No tool reads it, and neither the ranking nor a gate does: what
the strength is worth beside what they count already is in docs/ranking-strategies.md, "The time shift".
"""
from __future__ import annotations

import time
from collections.abc import Iterator, Mapping

from .. import intraday
from ..config import Instance
from ..evaluation import checked_spec, evaluation_config, signal_codes
from ..gates import claim_of
from ..gates.settings import in_store
from ..ledger import Ledger
from ..similar import _replay
from ..tools.signals import values_of
from ..tools.strategies import _apart, _factory, account, fund_record, measured_bar
from ..tools.time_shift import SAYS, longest_horizon, time_shift
from ..tools.universe import store_names


class Refused(Exception):
    """Why there is no strength for this strategy."""


def _measured(ctx, sid: str) -> dict:
    """The time shift of a recorded strategy on this run's data and account, from its own first measured day."""
    spec, code = checked_spec(ctx.ledger, sid)
    signal_codes(ctx.ledger, spec)                               # check the hashes and the store before anything runs
    horizon = longest_horizon(ctx.ledger.read_signal(s) for s in spec["signals"])
    signals, funds = values_of(ctx, spec["signals"]), fund_record(ctx, spec["signals"])
    start, _ = measured_bar(ctx, signals, spec.get("stand_ins"), funds)
    inputs, local = account(ctx)
    make_source, _ = _factory(ctx, code, inputs, signals, funds)
    settings = in_store(evaluation_config(ctx.inst, ctx.store)[0], store_names(ctx))
    clock = time.monotonic()
    with _apart(ctx, code, inputs, signals, funds) as apart:
        found = time_shift(inputs, make_source, spec["params"], claim=claim_of(spec), start=start, horizon=horizon, settings=settings,
                           options={k: local[k] for k in ("starting_cash", "max_orders_per_week")}, parallel=ctx.runner.config.parallel, apart=apart)
    return {"strategy_id": sid, "checksum": spec["checksum"], "seen_through": spec["seen_through"], **found, "seconds": round(time.monotonic() - clock, 1)}


def shift(inst: Instance, sid: str) -> dict:
    """Measure one strategy and keep the result."""
    ledger = Ledger(inst.ledger_dir)
    spec = ledger.read_strategy(sid)
    if spec.get("store") == intraday.TRACK:
        raise Refused("five-minute strategies are not measured yet: their signals would have to move by whole sessions")
    found, errors = _replay(inst, ledger, {sid: spec}, spec["store"], True, _measured)
    if sid in errors:
        raise Refused(errors[sid])
    ledger.add_time_shift(found[sid])
    return found[sid]


def report(r: Mapping) -> Iterator[str]:
    def percent(x: float) -> str:
        return f"{100 * x:+.1f}"

    unit = "points a year" if r["measure"] == "annual_edge" else "percent"
    yield f"{r['strategy_id']}: strength of its signals' timing {r['strength']:+.1f}. For you only, and it decides nothing."
    yield (f"  Measured: {SAYS[r['claim']]}, in {unit}, from {r['measured_from']} to {r['measured_to']}, the last three quarters of its "
           "development days.")
    yield f"  Its own result there: {percent(r['own'])}."
    yield (f"  With all its signals {r['shortest_move']} to {r['longest_move']} days late, the rest unchanged: {percent(r['moved_mean'])} on average, "
           f"usually within {100 * r['moved_spread']:.1f} of that, over {r['moved']} versions" + (f" ({r['failed']} more broke a rule or failed)" if r["failed"] else "")
           + f". {r['share_better']:.0%} of them did better than its own.")
    if "annual_edge" in r:
        yield f"  Yearly return beyond the fixed mix: {percent(r['annual_edge'])}, moved {percent(r['moved_annual_edge'])} on average."
    yield (f"  It had {r['average_invested']:.0%} of the account invested and gave {r['orders_a_year']:.0f} orders a year, the moved versions "
           f"{r['moved_average_invested']:.0%} and {r['moved_orders_a_year']:.0f}.")
    yield ("  What the moved versions earn comes from how the rule holds and from prices it reads itself; what is above that, from when its signals "
           "speak. This does not prove the edge: signals and rule were chosen on these same years, and a lucky fit beats its moved versions too. "
           "On made-up markets four in five strategies on lucky signals reached a strength of 2.")
