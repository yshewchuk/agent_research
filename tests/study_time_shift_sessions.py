"""Does the time shift on five-minute bars (engine/tools/time_shift.py) show the signal that did nothing?

    uv run python -m tests.study_time_shift_sessions make OUT [--markets N] [--workers N] [--minutes M]
    uv run python -m tests.study_time_shift_sessions read OUT

No model is called and no instance is read. `make` goes on where an earlier call for the same folder stopped; a part is one strategy of one market.

THE PLAN, written before the first run (31 December 2026). A small trial, to see that moving by whole sessions does what moving by days does. The larger study of
daily strategies (tests/study_which_signal.py) is not repeated.

Markets.  One fund and cash, on the exchange's own schedule of 2017 to 2022 (1,510 sessions, half days among them). A strategy decides at 10:00 and at 13:30
and is out two bars before the close, with costs. Four kinds of signal, all without any memory from one session to the next:

    each_bar    useful: a new value on every bar. That of 10:00 knows part of the morning, that of 13:30 part of the afternoon
    all_day     useful: one value a session, the same on all its bars, that knows part of both
    by_time     useful as each_bar is, but its level falls from the open to the close, and the rule compares it with the level of that time of day
    idle        a new value on every bar that says nothing

Strategies.  `four` holds a quarter of the account for each of the four that is above its level. The pairs hold half for each: idle beside one of the others.
20 markets for each strategy. Nothing is chosen on these years, neither signals nor settings, so this is easier than a real strategy is. The effects were
set on other seeds, so that the own result has a t of about 3 in the middle. That makes each useful signal of `four` weak: a t of less than 2 by itself.

The check.  The engine's own function, with its 20 delays, every version a simulation (in this process, without the sandbox).

Read.  NAMED: of the signals of a strategy, idle is the one with the largest share left. DISPENSABLE: 100% lies inside or below the 90% range of its delayed
versions. Strategies whose own t is below 1 get no share; they are counted and left out. Ranges are 90%, from drawing the markets again.

IT WORKS if idle is NAMED in more than two thirds of the pairs of each kind, by the lower end of the range, and in more than a quarter of `four`,
which is what a toss names, by the lower end too. I expect about 90% of the pairs and 60% of `four`; that the three useful kinds do alike; and that with all signals late nothing
is left (between -15% and 15% on average).
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from engine.gates import default_settings
from engine.gates.settings import for_sessions
from engine.intraday import session_schedule
from engine.sim.accounting import build_inputs
from engine.sim.schedule import parse_schedule
from engine.tools.time_shift import above_zero, time_shift
from tests.study_time_shift import in_parts

FIRST, LAST = date(2017, 1, 1), date(2022, 12, 31)
MORNING, AFTERNOON = 6, 48                             # the bars since the open of the two decisions: 10:00 and 13:30
WAIT = 2                                               # bars from a decision to its fill, at the open of the second
KINDS = {"four": ("each_bar", "all_day", "by_time", "idle"), "pair_each_bar": ("each_bar", "idle"), "pair_all_day": ("all_day", "idle"), "pair_by_time": ("by_time", "idle")}
EFFECT = {kind: 0.0003 if kind == "four" else 0.0009 for kind in KINDS}      # of each useful signal, in log return over the morning and over the afternoon
OPTIONS = {"starting_cash": 50_000, "max_orders_per_week": 100, "placement_bars": 1, "schedule": parse_schedule(["open+6", "13:30", "close-2"], flat=True)}


def level(place: np.ndarray) -> np.ndarray:
    """What by_time says on average at each bar of the day, a good deal more than what it says beyond that."""
    return 6.0 * (1 - place / 40.0)


def market(seed: int, names: tuple[str, ...], effect: float, first: date = FIRST, last: date = LAST):
    """(the inputs, {signal: its values}). Only the signals in `names` move the price, and all of them are drawn."""
    rng, clock = np.random.default_rng(seed), session_schedule(first, last)
    which, place, bars = np.unique(clock["session"], return_inverse=True)[1], clock["since_open"], len(clock["key"])
    signals = {name: rng.normal(size=bars) for name in ("each_bar", "by_time", "idle")}
    signals["all_day"] = rng.normal(size=which[-1] + 1)[which]
    returns = rng.normal(0, 0.0008, bars)
    for asked, until in ((MORNING, AFTERNOON + WAIT), (AFTERNOON, 78)):
        window = (place >= asked + WAIT) & (place < until)
        at = np.zeros(which[-1] + 1, dtype=int)
        at[which[place == asked]] = np.flatnonzero(place == asked)               # a half day has no afternoon
        for name in set(names) - {"idle"}:
            returns += np.where(window, effect / (until - asked - WAIT) * np.sign(signals[name][at[which]]), 0.0)
    signals["by_time"] = signals["by_time"] + level(place)
    close = np.exp(np.log(100) + np.cumsum(returns + np.where(place == 1, rng.normal(0, 0.004, bars), 0.0)))
    opening = close * np.exp(-returns)
    frame = pd.DataFrame({"ticker": "AAA", "date": clock["key"], "open": opening, "high": np.maximum(opening, close), "low": np.minimum(opening, close),
                          "close": close, "volume": 1e6, "vwap": (opening + close) / 2})
    return build_inputs(frame, clock=clock, costs={"spread_bps": 1, "slippage_bps": 0.5}), {name: signals[name] for name in names}


class Votes:
    """An equal part for each signal above its level, in the morning and again in the afternoon, and out before the close."""

    def __init__(self, signals: dict, clock: dict):
        self.signals, self.place, self.to_close = signals, clock["since_open"], clock["to_close"]

    def decide(self, bar, holdings):
        if self.to_close[bar] == 2:
            return {}
        above = [values[bar] > (level(self.place[bar]) if name == "by_time" else 0.0) for name, values in self.signals.items()]
        return {"AAA": 0.95 * float(np.mean(above))}


def shifted(inputs, signals: dict, **more) -> dict:
    make = lambda params, change=None: Votes(change(signals) if change else signals, inputs.market.clock)      # noqa: E731
    return time_shift(inputs, make, {}, signals=list(signals), claim="return", start=0, horizon=1, settings=for_sessions(default_settings()), options=OPTIONS, **more)


def _file(job: tuple) -> Path:
    out, kind, seed = job
    return Path(out) / f"{kind}-{seed:03d}-{EFFECT[kind]:g}.json"


def _part(job: tuple) -> None:
    _, kind, seed = job
    file = _file(job)
    file.with_suffix(".new").write_text(json.dumps(shifted(*market(seed, KINDS[kind], EFFECT[kind]))))
    file.with_suffix(".new").rename(file)


def _again(rows: np.ndarray) -> str:
    """A mean and the ends of its 90% range, in percent."""
    drawn = rows[np.random.default_rng(1).integers(len(rows), size=(4000, len(rows)))].mean(axis=1)
    return "{:.0f}% ({:.0f} to {:.0f})".format(*(100 * x for x in (rows.mean(), *np.quantile(drawn, (0.05, 0.95)))))


def read(out: str) -> None:
    for kind, names in KINDS.items():
        found = [json.loads(f.read_text()) for f in sorted(Path(out).glob(f"{kind}-*-{EFFECT[kind]:g}.json"))]
        used = [r for r in found if above_zero(r["own"], r["own_t"])]
        if not used:
            continue
        views = [{v["late"]: v for v in r["views"]} for r in used]
        named = np.array([max(names, key=lambda n: v[n]["left"]) == "idle" for v in views], dtype=float)
        print(f"{kind}: {len(used)} of {len(found)} markets, the middle own t {np.median([r['own_t'] for r in used]):.1f}; idle NAMED in {_again(named)}")
        for name in ("all signals", *names):
            left = np.array([v[name]["left"] for v in views])
            without = np.array([v[name]["left_range_90"][1] >= 1 for v in views], dtype=float)
            print(f"    {name:12} late: {_again(left)} left; DISPENSABLE in {_again(without)}")


if __name__ == "__main__":
    ask = argparse.ArgumentParser()
    ask.add_argument("what", choices=("make", "read"))
    ask.add_argument("out")
    ask.add_argument("--markets", type=int, default=20)
    ask.add_argument("--workers", type=int, default=1)
    ask.add_argument("--minutes", type=float, default=1)
    given = ask.parse_args()
    if given.what == "make":
        Path(given.out).mkdir(parents=True, exist_ok=True)
        in_parts(_part, [(given.out, kind, seed) for seed in range(given.markets) for kind in KINDS], lambda job: _file(job).exists(), given.workers, given.minutes)
    else:
        read(given.out)
