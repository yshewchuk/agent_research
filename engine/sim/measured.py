"""Where a strategy's measurement starts: the first bar on which its pieces exist.

A strategy cannot act on a signal that has no value yet, or hold a fund that has no price yet.
On those bars it sits in cash, and a benchmark that held its funds throughout credits it with
every fall it had no means to avoid and charges it with every rise it had no means to earn. So a
strategy is measured from its **first measured bar**: the first bar by which

- every signal it reads has had a value, or the signal's stand-in has, and
- every fund it holds has had a price.

Every simulation that measures the strategy starts there, from cash, and so does every benchmark
it is compared with: the developer's backtest, its four benchmarks, its walk-forward test, its
nearby values and its outlook, and the evaluator's gates. The earlier bars stay visible to the
strategy as history. They are left out of its returns and of every benchmark's.

How the two parts are read:

- A signal counts from its first value on, and a fund from its first price on. A gap later in
  the series does not move the start.
- The funds are those the strategy holds when it is run with its declared values. A fund it may
  hold and never does (an inverse fund listed years after the fund it mirrors, say) costs it no
  bars. They are found by running it: from the signals' bar first, and again from a later bar
  for as long as the run holds a fund whose first price came after its start.

**Stand-ins.** A strategy may name, for a signal with a late start, another registered signal
that it reads while the first has no value: `STAND_INS = {"sig-0002": "sig-0001"}` beside
`SIGNALS` (engine/sim/declared.py). The signal then counts from the first bar on which it or
its stand-in has a value. A stand-in is listed in SIGNALS and is a signal like any other.

When some signal never has a value on the data, and no stand-in covers it, no bar qualifies:
`signals_from` returns None, the developer's tools refuse the strategy and the evaluation
rejects it with the failure category NO_MEASURED_BAR.

The same rule gives the first bar of the holdout run: the holdout's first bar, or a later one
when the run there holds a fund that is first priced inside the holdout.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping

import numpy as np

from .accounting import Inputs, Simulation

NO_MEASURED_BAR = "no_measured_bar"        # the developer tools' check and the evaluation's failure category


def first_value(values) -> int | None:
    """The first bar with a finite value, or None when there is none."""
    found = np.flatnonzero(np.isfinite(np.asarray(values, dtype=float)))
    return int(found[0]) if len(found) else None


def signal_starts(signals: Mapping[str, np.ndarray],
                  stand_ins: Mapping[str, str] | None = None) -> dict[str, int | None]:
    """{signal id: the first bar on which it, or its stand-in, has a value; None for never}."""
    own = {sid: first_value(values) for sid, values in signals.items()}
    starts = {}
    for sid, first in own.items():
        other = own.get((stand_ins or {}).get(sid))
        starts[sid] = first if other is None else other if first is None else min(first, other)
    return starts


def signals_from(signals: Mapping[str, np.ndarray], stand_ins: Mapping[str, str] | None = None) -> int | None:
    """The first bar by which every signal, or its stand-in, has had a value: bar 0 for a
    strategy that reads no signal, and None when some signal never has one."""
    starts = signal_starts(signals, stand_ins).values()
    if any(start is None for start in starts):
        return None
    return max(starts, default=0)


def without_value(signals: Mapping[str, np.ndarray], stand_ins: Mapping[str, str] | None = None) -> list[str]:
    """The signals that never have a value, their stand-ins included."""
    return [sid for sid, start in signal_starts(signals, stand_ins).items() if start is None]


def first_prices(market, funds: Iterable[str]) -> dict[str, int | None]:
    """{fund: the first bar on which it has a closing price; None for never}."""
    return {fund: first_value(market.column(fund, "raw_close")) for fund in funds}


def funds_held(run: Simulation) -> list[str]:
    """The funds the run held shares of at any close."""
    return [fund for fund in run.shares.columns if (run.shares[fund] != 0).any()]


def held_from(run: Simulation, market) -> int:
    """The first bar by which every fund the run holds has had a price, and no earlier than the
    run's own start."""
    firsts = first_prices(market, funds_held(run)).values()
    return max([run.start, *(first for first in firsts if first is not None)])


def measured_run(market, run_from: Callable[[int], Simulation], floor: int = 0) -> Simulation:
    """The strategy's run from its first measured bar; the run's `start` is that bar.

    `run_from(start)` simulates the strategy with its declared values from cash at `start`, on
    a fresh source. `floor` is the bar its signals allow (`signals_from`). The run is made again
    from a later bar for as long as it holds a fund whose first price came after its start. Each
    new start is some fund's first bar, so there are at most as many runs as funds, plus one."""
    start = floor
    while True:
        run = run_from(start)
        later = held_from(run, market)
        if later <= start:
            return run
        start = later


def first_measured_bar(inputs: Inputs, run_from: Callable[[int], Simulation], floor: int = 0) -> int:
    """The first measured bar alone. When every tradeable fund has a price by `floor`, that is
    the answer and nothing runs; otherwise it is the start of `measured_run`."""
    late = [first for first in first_prices(inputs.market, inputs.tradeable).values()
            if first is not None and first > floor]
    return measured_run(inputs.market, run_from, floor).start if late else floor


def last_to_start(market, start: int, signals: Mapping[str, np.ndarray], stand_ins: Mapping[str, str] | None,
                  run: Simulation) -> list[str]:
    """The signals and held funds that first exist on the first measured bar itself: the pieces
    that set it. Empty when the measurement starts at bar 0."""
    if start == 0:
        return []
    found = [sid for sid, first in signal_starts(signals, stand_ins).items() if first == start]
    return found + [fund for fund, first in first_prices(market, funds_held(run)).items() if first == start]


def described(market, run: Simulation, signals: Mapping[str, np.ndarray] | None = None,
              stand_ins: Mapping[str, str] | None = None) -> dict:
    """What is recorded with a result: {"day", "bar", "bars" (the measured bars), and
    "last_to_start" (the signals and funds that set the day; empty at bar 0)}."""
    return {"day": market.label(run.start), "bar": int(run.start), "bars": len(run.equity),
            "last_to_start": last_to_start(market, run.start, signals or {}, stand_ins, run)}
