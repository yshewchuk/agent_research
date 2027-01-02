"""What check_constraints and submit_strategy say of a strategy when an order now and then is not filled: the first replays with missed
orders of the stress checks (engine/gates/missed_orders.py), before the hand-in and not only after it.

Only break-offs come out: how many replays ran, how many broke off, and of the first the day, the rule and the detail. They show no result,
so they count no trial. What the time, an outage or the machine kept from running says nothing about the strategy. The trial log keeps what
became of each replay under `missed_orders`; for code handed in once more after such a reply, `told_in` names the call that had it.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import partial

from ..config import ConfigError
from ..gates.core import Timing
from ..gates.missed_orders import break_off, strategy_of
from ..gates.settings import default_settings, for_sessions
from ..runs import RunContext
from ..sim.processes import Processes, Work
from ..stops import Stopped

CHECK = "missed_orders"          # the field of a reply and of the trial log, and the check that a hand-in is refused with
REPLAYS = 8                      # the first of the stress checks' own; docs/evaluation.md, "Before the hand-in", has what so many find
SECONDS = 60.0                   # after so many no further replay is started
NO_TIME = "the time for these replays was used up"

WHY = ("An order that is not filled leaves the old position in place: a fund that was to be sold is still held, and one that was to be bought "
       "is not. `state.weights` and `state.shares` show what the account really holds. Work out the whole set of target weights from them, with "
       "what is still held counted in, and not from the orders you expected to be filled.")
NOT_RUN = "A run that did not take place or did not finish says nothing about the strategy."


def settings_of(ctx: RunContext) -> dict:
    """The evaluator's settings for the run's track."""
    from ..evaluation import evaluation_config       # here: that module imports the tools

    try:
        settings = evaluation_config(ctx.inst)[0]
    except ConfigError:                              # the evaluator says so when it is asked to run
        settings = default_settings()
    return for_sessions(settings) if ctx.interval == "5m" else settings


def replayed(ctx: RunContext, code: str, prepare: Callable[[], tuple]) -> dict:
    """Run them, several at once as the instance allows, and give what the trial log keeps. `prepare` gives what the checks before any code
    runs leave behind, the simulator's inputs and its settings (strategies.py). What goes wrong with them is in the result and not raised."""
    began, settings = time.monotonic(), settings_of(ctx)
    count = min(REPLAYS, settings["stress"]["missed_order_seeds"])
    try:
        p, inputs, local = prepare()
        timing = Timing(p.schedule, ctx.placement_bars) if p.schedule else None
        strategy = strategy_of(p.declared, settings=settings, starting_cash=local["starting_cash"], start=p.start, timing=timing)
        work = Work(inputs, code, p.signals, ctx.runner, ctx.run_id, None if p.funds is None else p.funds.allowed)
        parallel = ctx.runner.config.parallel
        # a sandbox that starts is not noted on the call (`_started` in strategies.py): that would count a trial
        if parallel > 1:
            apart = Processes(work, lambda: None)
        else:
            make_source, _funds = work.sources(lambda: None)
            apart = nullcontext(lambda task, *args: task(inputs, make_source, *args))

        def one(run, i: int):
            if time.monotonic() - began >= SECONDS:
                return Stopped(NO_TIME)
            try:
                return run(break_off, strategy, i)
            except Exception as exc:  # noqa: BLE001 - whatever this is, it is no finding against the strategy
                return Stopped(f"{type(exc).__name__}: {exc}"[:300])

        with apart as run, ThreadPoolExecutor(parallel) as pool:
            found = list(pool.map(partial(one, run), range(count)))
        label = inputs.market.label
        runs = [{"stopped": f.why} if isinstance(f, Stopped) else {} if f is None else
                {"breach": {"day": label(f[0]), "rule": f[1], "detail": f[2][:300]}} for f in found]
    except Exception as exc:  # noqa: BLE001 - such as data that cannot be loaded: the call goes on without the replays
        runs = [{"stopped": f"{type(exc).__name__}: {exc}"[:300]}] * count
    broke = [row["breach"] for row in runs if "breach" in row]
    left = sum("stopped" in row for row in runs)
    return {"ran": count - left, "broke_off": len(broke), "not_run": left, "first": broke[0] if broke else None, "runs": runs,
            "seconds": round(time.monotonic() - began, 3)}


def shown(found: dict) -> dict:
    """What check_constraints replies of them."""
    said = [f"The strategy keeps to the rules when every order is filled, and breaks off when one now and then is not. {WHY}"] * bool(found["broke_off"])
    said += [NOT_RUN] * bool(found["not_run"])
    return {**{k: found[k] for k in ("ran", "broke_off", "not_run", "first")}, **({"note": " ".join(said)} if said else {})}


def refusal(found: dict) -> str:
    """What a hand-in is told whose replays broke off."""
    first, ran, broke = found["first"], found["ran"], found["broke_off"]
    return (f"not recorded yet, because the strategy breaks off when an order now and then is not filled. It was run {ran} time{'s' * (ran != 1)} over "
            f"this run's data, each time with some orders left unfilled at random, and {broke} of these runs broke off. The first did so on "
            f"{'day ' * isinstance(first['day'], int)}{first['day']}: {first['rule']}: {first['detail']}. {WHY} You can correct the strategy, backtest it "
            "and hand it in again. If you hand in this same code once more, it is recorded as it is.")
