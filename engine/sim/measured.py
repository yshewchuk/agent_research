"""Where a strategy's measurement starts: the first bar on which its pieces exist.

A strategy cannot act on a signal that has no value yet, or hold a fund that has no price yet.
On those bars it sits in cash, and a benchmark that held its funds throughout credits it with
every fall it had no means to avoid and charges it with every rise it had no means to earn. So a
strategy is measured from its **first measured bar**: the first bar by which

- every signal it reads has had a value, or the signal's stand-in has, and
- every fund it may hold has had a price.

Every simulation that measures the strategy starts there, from cash, and so does every benchmark
it is compared with: the developer's backtest, its four benchmarks, its walk-forward test, its
nearby values and its outlook, and the evaluator's gates. The earlier bars stay visible to the
strategy as history. They are left out of its returns and of every benchmark's.

How the two parts are read:

- A signal counts from its first value on (one that ranks a group of funds, from the first bar
  with enough of them to rank), and a fund from its first price on. A gap later in
  the series does not move the start.
- The funds a strategy may hold are those the funds rule allows it (engine/sim/funds.py): the
  funds its signals' cards name and their inverse funds, whether or not it ever holds them. Where
  that rule is off they are all the tradeable funds. A fund with no price anywhere on the data is
  left out, since nothing on that data could hold it.

The bar follows from the data and the declarations alone, so it is known before any of the
strategy's code runs.

**Stand-ins.** A strategy may name, for a signal with a late start, another registered signal
that it reads while the first has no value: `STAND_INS = {"sig-0002": "sig-0001"}` beside
`SIGNALS` (engine/sim/declared.py). The signal then counts from the first bar on which it or
its stand-in has a value. A stand-in is listed in SIGNALS and is a signal like any other: its own
values must have started too.

When some signal never has a value on the data and no stand-in covers it, or none of the funds
has a price, no bar qualifies: `measured_start` returns None, the developer's tools refuse the
strategy and the evaluation rejects it with the failure category NO_MEASURED_BAR.

The same rule gives the first bar of the holdout run: the holdout's first bar, or a later one
when a fund the strategy may hold is first priced inside the holdout.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np

from engine.groups import first_day

NO_MEASURED_BAR = "no_measured_bar"        # the evaluation's failure category


def first_value(values) -> int | None:
    """The first bar with a finite value, or None when there is none. For a signal that ranks a
    group of funds, the first with values for enough of them to rank (engine/groups.py)."""
    return first_day(values)


def signal_starts(signals: Mapping[str, np.ndarray],
                  stand_ins: Mapping[str, str] | None = None) -> dict[str, int | None]:
    """{signal id: the first bar on which it, or its stand-in, has a value; None for never}."""
    own = {sid: first_value(values) for sid, values in signals.items()}
    starts = {}
    for sid, first in own.items():
        other = own.get((stand_ins or {}).get(sid))
        starts[sid] = min((bar for bar in (first, other) if bar is not None), default=None)
    return starts


def signals_from(signals: Mapping[str, np.ndarray], stand_ins: Mapping[str, str] | None = None) -> int | None:
    """The first bar by which every signal, or its stand-in, has had a value: bar 0 for a
    strategy that reads no signal, and None when some signal never has one."""
    starts = signal_starts(signals, stand_ins).values()
    return None if None in starts else max(starts, default=0)


def without_value(signals: Mapping[str, np.ndarray], stand_ins: Mapping[str, str] | None = None) -> list[str]:
    """The signals that never have a value, their stand-ins included."""
    return [sid for sid, start in signal_starts(signals, stand_ins).items() if start is None]


def may_hold(tradeable: Iterable[str], allowed: Iterable[str] | None) -> list[str]:
    """The funds a strategy may hold: the tradeable ones the funds rule allows it, or all of them
    where the rule is off (`allowed` is None)."""
    return [fund for fund in tradeable if allowed is None or fund in allowed]


def fund_starts(market, funds: Iterable[str]) -> dict[str, int]:
    """{fund: the first bar on which it has a closing price}, without the funds that never have one."""
    starts = {fund: first_value(market.column(fund, "raw_close")) for fund in funds}
    return {fund: start for fund, start in starts.items() if start is not None}


def funds_from(market, funds: Iterable[str]) -> int | None:
    """The first bar by which every one of `funds` has had a price: bar 0 when there are none
    (a strategy that may hold only cash), and None when none of them ever has one."""
    funds = list(funds)
    starts = fund_starts(market, funds)
    if funds and not starts:
        return None
    return max(starts.values(), default=0)


def measured_start(market, signals: Mapping[str, np.ndarray], stand_ins: Mapping[str, str] | None,
                   funds: Iterable[str]) -> int | None:
    """The first measured bar, or None when no bar qualifies."""
    parts = signals_from(signals, stand_ins), funds_from(market, funds)
    return None if None in parts else max(parts)


def described(market, start: int, signals: Mapping[str, np.ndarray], stand_ins: Mapping[str, str] | None,
              funds: Iterable[str]) -> dict:
    """What is recorded with a result: {"day", "bar", "bars" (the measured bars), and
    "last_to_start" (the signals and funds that first exist on that very day, and so set it;
    empty at bar 0)}."""
    starts = {**signal_starts(signals, stand_ins), **fund_starts(market, funds)}
    last = [name for name, first in starts.items() if first == start] if start else []
    return {"day": market.label(start), "bar": int(start), "bars": len(market) - int(start), "last_to_start": last}
