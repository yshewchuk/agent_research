"""Paper trading on five-minute bars: the account engine/paper.py steps forward, one record a session.

A session's bars come after its close, so its decisions, orders and fills are written down together that
evening, with their times in New York time. None of its trades was written down before it was filled. What the
record shows is what the frozen strategy would have done on bars nobody had when it was fixed.

The rest is the daily account's: a replay from its first session at every update, in which the recorded
decisions and orders stand. Beside it run the same account with every fill one bar later, the evaluation's
comparison (the same funds at the same times of day, in the average sizes of development, without costs), the same
holding spread over the whole day, buy and hold, and cash. The spread holding was added on 30 December 2026: a day recorded
before that lacks it and stays as written, and the next one holds its equity since the account opened.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .paper import FAIR_MIX, _Asked, _number, _Paper, _Stopped
from .sim.accounting import RuleBreach, simulate
from .sim.measured import may_hold
from .sim.sandboxed import sandbox_factory
from .sim.schedule import read_schedule
from .sim.time_of_day import Sizes, buy_hold, time_of_day

CASH = "cash"
# the average holding of that comparison spread evenly (engine/gates/whole_day.py says what for): it decides nothing
SESSION, DAY_AND_NIGHT = "spread_over_session", "spread_over_day_and_night"


@dataclass
class FiveMinutePaper(_Paper):
    """`fair` holds the average sizes by time of day that the evaluation measured in development."""
    late = "bar"

    def __post_init__(self):
        clock = self.inputs.market.clock
        self.schedule = read_schedule(self.code)
        self.ends = np.flatnonzero(clock["to_close"] == 0)
        self.ends = self.ends[(self.ends >= self.first) & (self.ends < self.stop)]
        self.starts = np.r_[self.first, self.ends[:-1] + 1]
        self.bar_at = {self.inputs.market.label(b): b for b in range(self.first, self.stop)}

    def end_of(self, days: int) -> int:
        return int(self.ends[days - 1]) + 1

    def ran(self, run) -> int:
        return len(run.session_equity)

    def _money(self) -> dict:
        return {"starting_cash": self.local["starting_cash"], "start": self.first}

    def _whole_sessions(self, run: Callable, stop: int) -> tuple:
        """(run(stop), None), or when it breaks inside a session, (what it did in those before, the error)."""
        try:
            return run(stop), None
        except (RuleBreach, _Stopped) as e:
            before = self.starts[self.starts <= e.bar]
            return (run(int(before[-1])) if len(before) > 1 else None), e

    def strategy(self, past: list[dict | None], delay: int = 0, stop: int | None = None):
        entries = [entry for entry in past if entry is not None]
        # an order the record shows as not filled for want of a price stays so if the price comes later
        unpriced = {(u["decided"], u["fund"]) for e in entries for u in e["unfilled"] if u["reason"] == "missing_bar"}
        done, placed = {}, {}
        for entry in entries:
            for at, decision in entry["decision"].items():
                bar = self.bar_at[at]
                done[bar] = {"decision": decision}
                placed[bar] = {f: n for f, n in entry["orders"].get(at, {}).items() if (at, f) not in unpriced}

        def run(stop):
            make, _ = sandbox_factory(self.runner, self.code, self.inputs.market, self.signals, tag=self.tag)
            source = make(dict(self.spec["params"]))
            asked = _Asked(source, self.allowed, done)
            try:
                # as in the evaluator, the weekly limit and the promise to end flat bind the account and not its late copy
                limit = None if delay else self.local["max_orders_per_week"]
                return simulate(self.inputs, asked, stop=stop, max_orders_per_week=limit, schedule=self.schedule,
                                placement_bars=self.spec["placement_bars"] + delay, enforce_flat=not delay, placed=placed,
                                **self._money()), asked.answers
            finally:
                source.close()

        return self._whole_sessions(run, self.stop if stop is None else stop)

    def comparisons(self, reinvest: bool) -> dict[str, list[float]]:
        fund = self.local["benchmark_fund"]

        class Nothing:
            def decide(self, bar, holdings):
                return None

        idle = simulate(self.inputs, Nothing(), stop=self.stop, schedule=self.schedule, **self._money())
        sizes = Sizes.from_dict(self.fair["sizes"])
        mixes = {FAIR_MIX: sizes, SESSION: sizes.spread(), **({DAY_AND_NIGHT: sizes.spread(night=True)} if sizes.over_night else {})}
        held, _ = self._whole_sessions(lambda stop: buy_hold(self.inputs, fund, stop=stop, **self._money()), self.stop)
        return {**{name: time_of_day(self.inputs, idle, held).frame["equity"].tolist() for name, held in mixes.items()},
                CASH: idle.session_equity.tolist(),
                "buy_and_hold": [] if held is None else held.session_equity.tolist()}

    def days(self, main, late, comparisons: dict, prints: list[str]) -> list[dict]:
        m, (run, answers) = self.inputs.market, main
        funds = sorted({*may_hold(self.inputs.tradeable, self.allowed), self.local["benchmark_fund"]})
        opened, closed, paid = ({f: m.column(f, name) for f in funds} for name in ("raw_open", "raw_close", "dividend"))

        def order(o) -> dict:
            return {"fund": o.fund, "shares": int(o.shares), "time": f"{o.time:%Y-%m-%d %H:%M}", "decided": m.label(o.decision_bar)}

        def entry(simulation, decisions, first, last):
            i, asked = last - self.first, [b for b in sorted(decisions) if first <= b <= last]
            return {"shares": {f: int(n) for f, n in simulation.shares.iloc[i].items() if n},
                    "cash": float(simulation.cash.iloc[i]), "equity": float(simulation.equity.iloc[i]),
                    "adjustment": 0.0, "decision": {m.label(b): decisions[b] for b in asked},
                    "orders": {m.label(b): dict(simulation.ordered_at[b]) for b in asked if b in simulation.ordered_at},
                    "fills": [{**order(f), "price": f.price, "cost": f.cost} for f in simulation.fills if first <= f.bar <= last],
                    "unfilled": [{**order(u), "reason": u.reason} for u in simulation.unfilled if first <= u.bar <= last]}

        def prices(fund, first, last, bars):
            """The session's own, and the opens the account and its late copy traded at."""
            seen = [np.flatnonzero(np.isfinite(v[fund][first:last + 1])) for v in (opened, closed)]
            splits = [self.inputs.splits[b][fund] for b in range(first, last + 1) if fund in self.inputs.splits.get(b, {})]
            return {"open": _number(opened[fund][first + seen[0][0]]) if len(seen[0]) else None,
                    "close": _number(closed[fund][first + seen[1][-1]]) if len(seen[1]) else None,
                    "dividend": float(np.nansum(paid[fund][first:last + 1])), "split": float(np.prod([float(s) for s in splits])) if splits else None,
                    **{f"open of the bar to {m.label(b)}": _number(opened[fund][b]) for b in bars}}

        def at(values, bar):
            return {f: _number(v[bar]) for f, v in values.items()} if isinstance(values, dict) else _number(values[bar])

        out = []
        for i in range(self.ran(run)):
            first, last = int(self.starts[i]), int(self.ends[i])
            span, today = slice(first - self.first, last - self.first + 1), entry(run, answers, first, last)
            dealt = [*run.fills, *(late[0].fills if late is not None else ())]       # the late copy trades at opens of its own
            traded = {f: sorted({x.bar for x in dealt if x.fund == f and first <= x.bar <= last}) for f in funds}
            out.append({
                "strategy_id": self.spec["strategy_id"], "checksum": self.spec["checksum"], "interval": "5m",
                "day": m.label(last)[:10], **today,
                "dividends": float(run.dividends.iloc[span].sum()), "interest": float(run.interest.iloc[span].sum()),
                "late": entry(*late, first, last) if late is not None and i < self.ran(late[0]) else None,
                "comparisons": {name: {"equity": equity[i], "adjustment": 0.0} if i < len(equity) else None
                                for name, equity in comparisons.items()},
                "prices": {f: prices(f, first, last, traded[f]) for f in funds},
                "cash_return": float(self.inputs.cash_returns[first]),
                "signals": {f"{sid} at {when}": at(values, self.bar_at[when]) for sid, values in self.signals.items()
                            for when in today["decision"]},
                "fingerprint": prints[i],
            })
        return out
