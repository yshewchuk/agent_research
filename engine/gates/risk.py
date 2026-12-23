"""Maximum risk: what the account would lose if every fund it holds had a terrible day at once.

It is worked out at every close from the holdings at that close. A fund's terrible day is the
worse of its worst day so far in the data and a floor for its kind of fund (`maximum_risk` in the
settings). A fund whose kind is not given gets the cautious floor `otherwise`, and is named.
Nothing is taken off for spreading over several funds, because in a crash they fall together, or
for stops, which cannot act overnight. An inverse fund has a terrible day of its own: a sharp rise.

It is reported for every strategy and rejects none, unless the strategy declared the most it
would risk. docs/evaluation.md, "Maximum risk", has the details.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from engine.sim.accounting import Inputs, Simulation
from .edge import daily_returns

ROUNDING = 1e-9


def worst_so_far(close: np.ndarray) -> np.ndarray:
    """The largest one-day loss up to each bar, as a positive share; 0 before there is one. A day without a
    price carries the last one, so a fall over missing days counts on the day the price returns."""
    have = np.isfinite(close) & (close > 0)
    last = np.maximum.accumulate(np.where(have, np.arange(len(close)), -1))
    price = np.where(last >= 0, close[np.maximum(last, 0)], np.nan)
    change = np.zeros(len(close))
    change[1:] = np.nan_to_num(price[1:] / price[:-1] - 1)
    return np.maximum.accumulate(np.maximum(-change, 0.0))


def maximum_risk(run: Simulation, inputs: Inputs, settings: Mapping) -> dict:
    """{"highest", "highest_bar", "usual", "average", "return_per_highest", "funds"}, each risk as a share of the
    account. `usual` is the median day and `return_per_highest` the yearly return above cash for each
    unit of the highest. `funds` gives, for each fund ever held, the largest terrible day used, its
    floor, and whether that is the cautious one for a fund without an entry."""
    limits, market = settings["maximum_risk"], inputs.market
    total, funds = np.zeros(len(run.equity)), {}
    for fund in run.weights:
        weight = run.weights[fund].to_numpy(float)
        if not weight.any():
            continue
        kind = limits["kind_of_fund"].get(fund)
        floor = limits["otherwise"] if kind is None else limits["terrible_day"][kind]
        seen = worst_so_far(market.column(fund, "close")[:run.start + len(weight)])[run.start:]
        day = np.maximum(seen, floor)
        total += weight * day
        funds[fund] = {"terrible_day": float(day.max()), "floor": float(floor), "worst_in_data": float(seen.max()),
                       "no_entry": kind is None}
    returns = daily_returns(run)
    highest, per = float(total.max()), None
    if highest > 0 and len(returns):
        above = np.log1p(np.maximum(returns, -0.999)) - np.log1p(run.cash_returns.to_numpy(float)[1:])
        per = float(np.expm1(above.mean() * settings["bars_per_year"]) / highest)
        per = per if np.isfinite(per) else None
    return {"highest": highest, "highest_bar": int(run.start + total.argmax()), "usual": float(np.median(total)),
            "average": float(total.mean()), "return_per_highest": per, "funds": funds}


def within(found: Mapping, declared: float) -> bool:
    return found["highest"] <= declared + ROUNDING


def checked(value) -> float | None:
    """A declared maximum risk: None, or a share of the account above 0 and up to 1. Raises ValueError."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
        raise ValueError("max_risk must be a number above 0 and at most 1, a share of the account, such as 0.15")
    return float(value)


def lines(found: Mapping, declared: float | None = None) -> list[str]:
    """`maximum_risk` as lines of text."""
    per = found["return_per_highest"]
    named = [fund for fund, f in found["funds"].items() if f["no_entry"]]
    day = found.get("highest_day")
    text = [f"  maximum risk, if every holding had a terrible day at once: highest {found['highest']:.1%}"
            f"{'' if day is None else f' (day {day})'}, usual {found['usual']:.1%}, average {found['average']:.1%}; "
            + ("none declared" if declared is None else f"declared {declared:.1%}"),
            f"  yearly return above cash for each unit of the highest: {'-' if per is None else f'{per:.2f}'}"]
    if named:
        text.append(f"  no entry in the settings, so the cautious terrible day was used: {', '.join(named)}")
    return text
