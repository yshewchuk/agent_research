"""Which fund an account's result came from.

A day's return is taken apart into what each fund added to the account and the interest on idle cash. A fund's part is
the change in its value, the dividends and split fractions it paid, and what was paid or received for its shares, costs
included. So the parts of a day add up to the account's return of that day, to rounding, and the parts of a strategy
less those of its fixed mix add up to its edge. On five-minute bars a day is a session.
"""
from __future__ import annotations

import numpy as np

from .accounting import Inputs, Simulation
from .time_of_day import Comparison, parts_of_mix

Parts = tuple[dict[str, np.ndarray], np.ndarray]          # {fund: its part of each daily return}, and that of cash


def parts_of(inputs: Inputs, run: Simulation) -> Parts:
    """The parts of an account's daily returns, with an entry for each fund it ever held."""
    market, start, equity = inputs.market, run.start, run.equity.to_numpy(float)
    span, bars = slice(start, start + len(equity)), len(equity)
    funds = [fund for fund in run.shares if run.shares[fund].to_numpy().any()]
    bought, gains = {fund: np.zeros(bars) for fund in funds}, {}
    received = {fund: np.zeros(bars) for fund in funds}
    opens = {fund: market.column(fund, "raw_open") for fund in funds}
    for fill in run.fills:
        bought[fill.fund][fill.bar - start] += fill.shares
        received[fill.fund][fill.bar - start] -= fill.shares * opens[fill.fund][fill.bar] + fill.cost
    for fund in funds:
        shares, value = run.shares[fund].to_numpy(float), run.weights[fund].to_numpy(float) * equity
        carried = shares - bought[fund]                      # into the bar, after a split and before any order
        priced = np.isfinite(market.column(fund, "raw_close")[span])
        paid = received[fund] + np.where(priced, carried * np.nan_to_num(market.column(fund, "dividend")[span]), 0.0)
        for bar, splits in inputs.splits.items():
            if start < bar < span.stop and fund in splits:
                i = bar - start
                paid[i] += (shares[i - 1] * float(splits[fund]) - carried[i]) * opens[fund][bar]        # the fraction, in cash
        gains[fund] = np.diff(value, prepend=0.0) + paid
    interest = run.interest.to_numpy(float)
    if run.interval == "5m":
        clock = market.clock["session"][span]
        firsts = np.r_[0, np.flatnonzero(np.diff(clock)) + 1]
        before = np.r_[run.starting_cash, run.session_equity.to_numpy(float)[:-1]]

        def daily(gain):
            return np.add.reduceat(gain, firsts)
    else:
        before = equity[:-1]

        def daily(gain):
            return gain[1:]

    def share(gain):
        return np.divide(daily(gain), before, out=np.zeros_like(before), where=before > 0)

    return {fund: share(gain) for fund, gain in gains.items()}, share(interest)


def parts_beyond(inputs: Inputs, run: Simulation, mix: Simulation | Comparison) -> Parts:
    """The parts of `run`'s daily returns less those of its fixed mix, which holds the same funds."""
    own, cash = parts_of(inputs, run)
    other, other_cash = parts_of(inputs, mix) if isinstance(mix, Simulation) else parts_of_mix(inputs, run, mix)
    nothing = np.zeros(len(cash))
    return {fund: own.get(fund, nothing) - other.get(fund, nothing) for fund in {**own, **other}}, cash - other_cash
