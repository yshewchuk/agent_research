"""Paper trading: approved strategies and separate owner-only forward observations, written
down one session at a time (`research paper update`). docs/paper-trading.md explains it for the
owner; engine/paper_page.py writes the page.

The account is the evaluator's: its loading, its signals, its simulator (engine/evaluation.py,
engine/sim). It is replayed from its first session at every update, because a strategy may keep
state of its own, and the sessions not yet recorded are added. A followed strategy on five-minute
bars is stepped by session in the same way (engine/paper_intraday.py). In the ledger, for the owner
only (no agent tool reads the folder):

    paper/<strategy id>/account.json       when it starts, its funds, and the account settings it
                                           keeps, written with its first session
    paper/<strategy id>/days/<day>.json    one per session
    paper/<strategy id>/notes/<n>.json     data revised under recorded days, and what kept a
                                           session from being recorded

    paper/forward/<strategy id>/<n>/       one period, with follow.json, optionally unfollow.json,
                                           and the same account, days and notes as above

A file is created whole, once, and never written again; the ledger's history shows any later
change. When data under a recorded day is revised, the trades already recorded stand and the
prices, dividends and splits behind them are the corrected ones: the next new session starts from
the corrected account, and the step is its `adjustment`.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import math
import os
import secrets
from collections.abc import Callable, Collection
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from itertools import zip_longest
from numbers import Real

import numpy as np

from .config import Instance
from .curated import _bars_span, load_index
from .evaluation import (EvaluationError, _account, _load, _remove_jobs, _signal_values, checked_spec, signal_codes,
                         signal_data)
from .gates import PASSED, RETURN, claim_of
from .gates.edge import fair_benchmark
from .groups import table
from .intraday import TRACK
from .ledger import Ledger, _dump, read_ledger
from .outcomes import group_of
from .paper_follow import FORWARD, Period, development_weights, eligible, local_day, periods
from .runner import Runner, runner_for, series_named
from .sandbox.market import FIELDS
from .series import COMPUTED, SOURCES, catalogue
from .sessions import last_completed, next_session, opens, sessions_between
from .sim.accounting import RuleBreach, simulate
from .sim.benchmarks import buy_and_hold, moving_average, volatility_target
from .sim.decisions import InProcessSource
from .sim.funds import FundRecord
from .sim.measured import may_hold
from .sim.sandboxed import sandbox_factory
from .simconfig import simulator_settings
from .storage import Storage, open_storage
from .util import parse_date

STORE = "curated"
FOLDER = "paper"
FAIR_MIX = "fair_mix"
# Two readings of one value are the same within a millionth: less than a cent on any fund, and more
# than the rounding left when Yahoo's prices are put back as traded after a later split.
TOLERANCE = 1e-6
LAST_BARS = 6                   # the last half hour of a session
DAILY = 5                       # a series with a value on each of so many sessions running has one every session,
                                # and one that then has none for longer than so many has stopped
FIVE_MINUTE = "it trades on five-minute bars, and paper trading covers only the claim `return` there"
FOLLOWED_ONLY = "it trades on five-minute bars, and such a strategy can be followed and not approved"
MADE_UP = "it was developed on made-up day numbers, which have no next session to wait for"


@dataclass(frozen=True)
class Record:
    """What is written down for one strategy."""
    account: dict | None
    days: list[dict]
    notes: list[dict]


@dataclass(frozen=True)
class Outcome:
    strategy_id: str
    text: str
    failed: bool = False
    forward: bool = False
    added: int = 0
    through: date | None = None
    waiting: bool = False


@dataclass(frozen=True)
class Account:
    spec: dict
    evaluation: dict
    record: Record
    start: date
    period: Period | None = None

    @property
    def folder(self) -> str:
        return self.period.folder if self.period else self.spec["strategy_id"]


# ---------- which strategies, and what is recorded ----------

def passed(ledger: Ledger) -> list[tuple[dict, dict]]:
    """(spec, evaluation) of each strategy whose latest evaluation has the older verdict `passed`, from when a final test
    approved a strategy. It is read as it was written, so that the accounts opened then go on. No evaluation gets that
    verdict now: a test alone approves nothing, and a tested strategy can be followed (engine/paper_follow.py)."""
    latest = {e.get("strategy_id"): e for e in ledger.evaluations()}
    return [(s, latest[s["strategy_id"]]) for s in ledger.strategies()
            if latest.get(s["strategy_id"], {}).get("verdict") == PASSED]


def refused(spec: dict) -> str | None:
    """Why a strategy can have no paper account, or None."""
    if spec.get("store") == TRACK:
        return None if claim_of(spec) == RETURN and spec.get("max_risk") is None else FIVE_MINUTE
    return None if spec.get("store") == STORE else MADE_UP


def kept_out(ledger: Ledger, spec: dict, folder: str | None = None) -> str | None:
    """What in the ledger itself stops a strategy: a kind paper trading does not cover, code or
    signals that are not as they were frozen, or a paper record that was changed or cannot be read."""
    if why := refused(spec):
        return why
    try:
        frozen, _ = checked_spec(ledger, spec["strategy_id"])
        signal_codes(ledger, frozen)
    except Exception as e:  # noqa: BLE001 - whatever is wrong with one strategy must not stop the others
        return f"{e}" or type(e).__name__
    try:
        changed = altered(ledger, folder or spec["strategy_id"])
        if folder is None:
            read_record(ledger, spec["strategy_id"])
    except Exception as e:  # noqa: BLE001 - not text, not JSON, or not a record
        return f"its paper record cannot be read: {e}"
    if changed:
        return (f"its paper record was changed after it was written ({', '.join(changed[:3])}"
                f"{', ...' if len(changed) > 3 else ''}), so nothing is added to it or shown from it; the ledger's "
                "history holds the original")
    return None


def first_session(spec: dict, evaluation: dict) -> date:
    """The first session after both the day the specification was fixed (in New York) and the
    last day of the evaluation's holdout."""
    fixed = local_day(spec["submitted"])
    return next_session(max(fixed, parse_date(evaluation["holdout"]["last_day"])))


# What `_Update` writes in every file of a kind. A file without them was not written by it.
DAY_FIELDS = {"day", "shares", "cash", "equity", "adjustment", "decision", "orders", "fills", "unfilled", "dividends",
              "interest", "late", "comparisons", "prices", "cash_return", "signals", "fingerprint", "written",
              "next_open", "in_time"}
NOTE_FIELDS = {"problem": {"kind", "after", "message", "written"},
               "revision": {"kind", "through", "changes", "equity", "written"}}


def read_record(ledger: Ledger, sid: str) -> Record:
    folder = ledger.path / FOLDER / sid

    def read(what):
        return [json.loads(f.read_text()) for f in sorted((folder / what).glob("*.json"))]

    f = folder / "account.json"
    record = Record(json.loads(f.read_text()) if f.is_file() else None, read("days"), read("notes"))
    account = record.account
    if (account is not None or record.days) and not (
            isinstance(account, dict) and isinstance(account.get("start"), str)
            and isinstance(account.get("simulator"), dict)
            and isinstance(account["simulator"].get("starting_cash"), Real)):
        raise ValueError("account.json is missing, or lacks its start or starting cash")
    if not all(isinstance(d, dict) and DAY_FIELDS <= d.keys() for d in record.days):
        raise ValueError("a file in days lacks fields every session has")
    if not all(isinstance(n, dict) and n.get("kind") in list(NOTE_FIELDS)
               and NOTE_FIELDS[n["kind"]] <= n.keys() for n in record.notes):
        raise ValueError("a file in notes lacks fields every note has")
    return record


def _status(ledger: Ledger, *args: str) -> str:
    """`git status`, without the index lock it would take to save what it saw: another process may be
    writing to the ledger, and would lose its write to that lock."""
    return ledger._git("--no-optional-locks", "status", "--porcelain", *args)


def altered(ledger: Ledger, sid: str) -> list[str]:
    """The strategy's paper files that no longer read as they did when they were first committed."""
    where = ("--", f"{FOLDER}/{sid}")
    touched = set(ledger._git("log", "--no-renames", "--diff-filter=MD", "--format=", "--name-only", *where).split())
    touched.update(line[3:] for line in _status(ledger, "--no-renames", *where).splitlines() if not line.startswith("??"))

    def now(relative):
        f = ledger.path / relative
        return f.read_text() if f.is_file() else None

    return sorted(r for r in touched if now(r) != ledger.first_committed(r))


def store_end(index: dict, store: str = STORE) -> date | None:
    """The last day of the store's daily bars, or of its five-minute bars, from its index."""
    if store == TRACK:
        return max((parse_date(e["date_max"]) for e in index["files"] if e["dataset"] == "bars_5m"), default=None)
    span = _bars_span(index)
    return span[1] if span else None


def refresh_steps(inst: Instance, index: dict) -> list[str]:
    """The commands that bring the store up to date. Massive's splits and dividends are asked for
    once unless told otherwise, and an account needs the new ones."""
    massive = (inst.data_settings.get("funds_source") or "massive") == "massive"
    sources = {e.get("source") for e in catalogue(index).values()}
    return ["research ingest funds" + (" --refresh-reference" if massive else ""),
            *(f"research ingest {s}" for s in SOURCES if s not in COMPUTED and s in sources), "research build-curated"]


# ---------- values, and whether two of them are the same ----------

def _number(value) -> float | None:
    return float(value) if math.isfinite(value) else None


def _plain(decision) -> dict | None:
    """A decision as it is recorded. A weight the account would refuse is kept as text."""
    if decision is None:
        return None
    return {str(fund): float(w) if isinstance(w, Real) and not isinstance(w, bool) and math.isfinite(w) else str(w)
            for fund, w in decision.items()}


def _same(a, b) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=TOLERANCE, abs_tol=1e-9)
    return a == b


def _facts(day: dict) -> dict:
    """What a day's record rests on, by name: the values a later reading is compared with."""
    out = {f"{fund} {what}": v for fund, prices in day["prices"].items() for what, v in prices.items()}
    for sid, value in day["signals"].items():
        out.update({f"{sid} for {fund}": v for fund, v in value.items()} if isinstance(value, dict) else {sid: value})
    return {**out, "interest rate on cash": day["cash_return"], "decision": day["decision"]}


def changes(record: Record, today: list[dict]) -> list[dict]:
    """How the recorded days read on today's data, where that is new: {"day", "what", "was",
    "now"}, leaving out what an earlier note already says."""
    noted = {(c["day"], c["what"]): c["now"] for note in record.notes for c in note.get("changes", ())}
    found = []
    for old, new in zip(record.days, today):
        before = _facts(old)
        for what, now in _facts(new).items():
            was = noted.get((old["day"], what), before.get(what))
            if not _same(was, now):
                found.append({"day": old["day"], "what": what, "was": was, "now": now})
    return found


def _fingerprints(market, signals: dict, first: int, ends: np.ndarray) -> list[str]:
    """For each day that ends on one of the bars `ends`, the first of them starting on bar `first`, one hash of every
    fund's bars and every signal's values from the first bar of the store to that day's last."""
    columns = [market.arrays[f] for f in FIELDS] + [table(v).reshape(len(market), -1) for v in signals.values()]
    rows = np.hstack([market.keys[:, None].astype(float), *columns])
    rows[np.isnan(rows)] = np.nan
    digest = hashlib.sha256(json.dumps([market.symbols, list(signals)]).encode())
    digest.update(rows[:first].tobytes())
    out = []
    for start, end in zip([first, *(ends[:-1] + 1)], ends):
        digest.update(rows[start:end + 1].tobytes())
        out.append(digest.hexdigest())
    return out


# ---------- running the account ----------

class _Stopped(Exception):
    """The strategy's own code failed on a bar."""

    def __init__(self, bar: int, error: Exception):
        super().__init__(str(error))
        self.bar = bar


class _Asked:
    """The strategy, as an account that is already running asks it. On a recorded bar it is still
    asked, because it may keep state of its own and to see whether it would decide the same
    again, but the recorded decision stands."""

    def __init__(self, source, allowed, past: dict[int, dict]):
        self.source, self.past = source, past
        self.guarded = source if allowed is None else FundRecord(frozenset(allowed)).guard(source)
        self.answers: dict[int, dict | None] = {}

    def decide(self, bar, holdings):
        try:
            decision = (self.source if bar in self.past else self.guarded).decide(bar, holdings)
        except RuleBreach:
            raise
        except Exception as e:
            raise _Stopped(bar, e) from e
        self.answers[bar] = _plain(decision)
        return self.past[bar]["decision"] if bar in self.past else decision


def _as_far(run: Callable, first: int, stop: int) -> tuple:
    """(run(stop), None), or when it breaks on a bar, (what it did on the bars before, the error)."""
    try:
        return run(stop), None
    except (RuleBreach, _Stopped) as e:
        return (run(e.bar) if e.bar > first else None), e


@dataclass
class _Paper:
    """One strategy's account on today's data. engine/paper_intraday.py has the one on five-minute bars."""
    runner: Runner
    tag: str
    spec: dict
    code: str
    allowed: list[str] | None
    inputs: object
    local: dict
    signals: dict
    first: int                          # the account's first bar
    stop: int                           # the bar after the last that can be recorded
    fair: dict                          # {"weights", "every"}: the fixed comparison mix

    late = "session"                    # what the late copy of the account fills later by

    def end_of(self, days: int) -> int:
        """The bar after the last of the account's first `days` days."""
        return self.first + days

    def ran(self, run) -> int:
        """How many days a simulation covers."""
        return len(run.equity)

    def strategy(self, past: list[dict | None], delay: int = 0, stop: int | None = None):
        """((simulation, the strategy's answers by bar) or None, the error that stopped it or None).
        `past` holds this account's entry for each recorded day (none: decide everything afresh)."""
        done = {self.first + i: entry for i, entry in enumerate(past) if entry is not None}
        placed = {}
        for bar, entry in done.items():
            # an order the record shows as not filled for want of a price stays so if the price comes later
            unpriced = {u["fund"] for u in done.get(bar + 1, {}).get("unfilled", ()) if u["reason"] == "missing_bar"}
            placed[bar] = {fund: n for fund, n in entry["orders"].items() if fund not in unpriced}

        def run(stop):
            make, _ = sandbox_factory(self.runner, self.code, self.inputs.market, self.signals, tag=self.tag)
            source = make(dict(self.spec["params"]))
            asked = _Asked(source, self.allowed, done)
            try:
                # as in the evaluator, the weekly limit binds the account and not its late copy
                limit = None if delay else self.local["max_orders_per_week"]
                return simulate(self.inputs, asked, starting_cash=self.local["starting_cash"], start=self.first,
                                stop=stop, max_orders_per_week=limit, fill_delay=delay, placed=placed), asked.answers
            finally:
                source.close()

        return _as_far(run, self.first, self.stop if stop is None else stop)

    def comparisons(self, reinvest: bool) -> dict[str, list[float]]:
        """The closing equity of each of the evaluator's benchmarks, as far as it runs."""
        fund, market = self.local["benchmark_fund"], self.inputs.market
        money = {"starting_cash": self.local["starting_cash"], "start": self.first}

        def simple(function):
            return lambda stop: simulate(self.inputs, InProcessSource(market, function), stop=stop,
                                         max_orders_per_week=self.local["max_orders_per_week"], **money)

        runs = {
            FAIR_MIX: lambda stop: fair_benchmark(self.inputs, self.fair["weights"], stop=stop,
                                                  every=self.fair["every"], **money),
            "buy_and_hold": simple(buy_and_hold(fund, self.first, reinvest=reinvest)),
            "moving_average": simple(moving_average(fund)),
            "volatility_target": simple(volatility_target(fund, self.first)),
        }
        out = {}
        for name, run in runs.items():
            done, _ = _as_far(run, self.first, self.stop)
            out[name] = [] if done is None else [float(e) for e in done.equity]
        return out

    def days(self, main, late, comparisons: dict, prints: list[str]) -> list[dict]:
        """A record for each bar the account ran, on today's data."""
        m, (run, answers) = self.inputs.market, main
        priced = {f: {w: m.column(f, field) for w, field in
                      (("open", "raw_open"), ("close", "raw_close"), ("dividend", "dividend"))}
                  for f in sorted({*may_hold(self.inputs.tradeable, self.allowed), self.local["benchmark_fund"]})}

        def entry(simulation, decisions, i):
            bar = self.first + i
            return {"shares": {f: int(n) for f, n in simulation.shares.iloc[i].items() if n},
                    "cash": float(simulation.cash.iloc[i]), "equity": float(simulation.equity.iloc[i]),
                    "adjustment": 0.0, "decision": decisions[bar],
                    "orders": {f: int(n) for f, n in simulation.orders[i].items() if n},
                    "fills": [{"fund": f.fund, "shares": int(f.shares), "price": f.price, "cost": f.cost}
                              for f in simulation.fills if f.bar == bar],
                    "unfilled": [{"fund": u.fund, "shares": int(u.shares), "reason": u.reason}
                                 for u in simulation.unfilled if u.bar == bar]}

        def at(values, bar):
            return {f: _number(v[bar]) for f, v in values.items()} if isinstance(values, dict) else _number(values[bar])

        out = []
        for i in range(len(run.equity)):
            bar = self.first + i
            splits = self.inputs.splits.get(bar, {})
            out.append({
                "strategy_id": self.spec["strategy_id"], "checksum": self.spec["checksum"], "day": m.label(bar),
                **entry(run, answers, i),
                "dividends": float(run.dividends.iloc[i]), "interest": float(run.interest.iloc[i]),
                "late": entry(*late, i) if late is not None and i < len(late[0].equity) else None,
                "comparisons": {name: {"equity": equity[i], "adjustment": 0.0} if i < len(equity) else None
                                for name, equity in comparisons.items()},
                "prices": {f: {**{w: _number(v[bar]) for w, v in columns.items()},
                               "split": float(splits[f]) if f in splits else None} for f, columns in priced.items()},
                "cash_return": float(self.inputs.cash_returns[bar]),
                "signals": {sid: at(values, bar) for sid, values in self.signals.items()},
                "fingerprint": prints[i],
            })
        return out


def _accounts(day: dict) -> dict[str, dict]:
    """The day's entry for every account it records: the strategy's, the late one, the benchmarks."""
    entries = {"strategy": day, "late": day["late"], **day["comparisons"]}
    return {name: e for name, e in entries.items() if e is not None}


# ---------- adding the missing days ----------

def _day(key: int) -> date:
    return date(1970, 1, 1) + timedelta(days=int(key))


def _late(has: np.ndarray) -> bool:
    """Whether a series, given on which days it has a value, has one every session but not on the
    newest: it had one on each of the DAILY sessions up to its last, and that is at most DAILY
    sessions ago."""
    known = np.flatnonzero(has)
    if not len(known) or has[-1]:
        return False
    end = known[-1] + 1
    return bool(len(has) - end <= DAILY <= end and has[end - DAILY:end].all())


def _day_ends(market) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(the last bar of each day of the market, the number of that day, whether any fund has a bar on it). On daily bars
    every bar is a day. A five-minute market holds every scheduled session, those without a bar too: the
    ones after its last bar have not arrived and are left out."""
    if market.clock is None:
        return np.arange(len(market)), market.keys, np.ones(len(market), dtype=bool)
    ends = np.flatnonzero(market.clock["to_close"] == 0)
    traded = np.logical_or.reduceat(np.isfinite(market.arrays["raw_close"]).any(axis=1), np.r_[0, ends[:-1] + 1])
    arrived = slice(0, int(np.flatnonzero(traded)[-1]) + 1)
    return ends[arrived], market.clock["session"][ends][arrived], traded[arrived]


def _absent(market, ends: np.ndarray) -> list[str]:
    """The funds that had a bar on the day before the newest and have none on it. On five-minute bars one that stops
    more than half an hour before the close is not there yet either: a file cut short must not be recorded."""
    if len(ends) < 2:
        return []
    out, (before, last) = [], (int(e) for e in ends[-2:])
    first_before = int(ends[-3]) + 1 if len(ends) > 2 else 0
    from_ = last if market.clock is None else max(last - LAST_BARS + 1, before + 1)
    for f in market.symbols:
        there = np.isfinite(market.column(f, "raw_close"))
        if there[first_before:before + 1].any() and not there[from_:last + 1].any():
            out.append(f)
    return out


def _recordable(market, start: date, series: list[str], worked_out: dict[str, date] | None = None) -> tuple[int, str | None, bool]:
    """(how many of the days from `start` can be recorded, what stops the
    next one, whether that is a fault). A record is never changed, so a day is written only on data
    that looks complete: every earlier session is there, and on the newest day so is each fund that
    had a bar the day before (any of them: code can read a fund it does not name), and each of
    `series` that `_late` finds behind. Once a later session is in the store, what is missing is
    taken as such. worked_out: for the series that pause by definition (series.entry), the day up to
    which they were worked out: they are behind when that is not the newest day."""
    ends, numbers, traded = _day_ends(market)
    days = [day for day in map(_day, numbers[traded]) if day >= start]
    for i, (have, due) in enumerate(zip_longest(days, sessions_between(start, days[-1]))):
        if have == due:
            continue
        if due is None or (have is not None and have < due):
            return i, f"the store holds bars for {have}, when the exchange was closed", True
        return i, (f"the store has no bar of any fund for the session of {due}, and holds later ones; complete the "
                   "download"), True
    absent = _absent(market, ends)
    worked_out = worked_out or {}
    silent = [s for s in series if (worked_out[s] < _day(numbers[-1]) if s in worked_out else
                                    _late(np.isfinite(market.reference[s][ends])))]
    if absent or silent:
        what = [f"no {kind} for {', '.join(names)}" for kind, names in (("bar", absent), ("value", silent)) if names]
        return len(days) - 1, (f"{' and '.join(what)} on {days[-1]} yet: the day is recorded once it arrives, or the next "
                               "session's data does"), False
    return len(days), None, False


@dataclass
class _Update:
    inst: Instance
    storage: Storage
    ledger: Ledger
    runner: Runner
    clock: Callable[[], datetime]
    completed: date                                  # the last session whose close has passed
    loaded: dict = field(default_factory=dict)

    def load(self, cap, symbols: tuple | None = None, store: str = STORE):
        key = str(cap), symbols, store
        if key not in self.loaded:
            if store == TRACK:                       # ten years of them take a gigabyte: never two at once
                self.loaded = {k: v for k, v in self.loaded.items() if k[2] != store}
            self.loaded[key] = _load(self.inst, self.storage, store, cap, None if symbols is None else list(symbols))
        return self.loaded[key]

    def opened(self, spec: dict, evaluation: dict, start: date) -> dict:
        """A new account: the evaluator's funds, and the instance's settings as they are today."""
        return {"strategy_id": spec["strategy_id"], "checksum": spec["checksum"],
                "evaluation_id": evaluation["evaluation_id"], "start": start.isoformat(),
                "reinvest_dividends": True,
                "symbols": self.load(spec["seen_through"], store=spec["store"]).market.symbols,
                "simulator": simulator_settings(self.inst)}

    def advance(self, item: Account) -> Outcome:
        """Record the strategy's missing sessions, and what changed under the recorded ones."""
        spec, evaluation, record = item.spec, item.evaluation, item.record
        sid, start = spec["strategy_id"], item.start
        if self.completed < start:
            return Outcome(sid, f"starts on {start}; no session to record yet")
        account = record.account or self.opened(spec, evaluation, start)
        data, five = self.load(self.completed, tuple(account["symbols"]), spec["store"]), spec["store"] == TRACK
        if lost := sorted(set(account["symbols"]) - set(data.market.symbols)):
            raise EvaluationError(f"the store no longer holds {', '.join(lost)}, which the account was opened with")
        inputs, local = _account(self.inst, spec["store"], data, account["simulator"])
        market, known = inputs.market, len(record.days)
        ends, numbers, _ = _day_ends(market)
        at = int(np.searchsorted(numbers, (start - date(1970, 1, 1)).days))       # the account's first day
        first, ends = int(ends[at - 1]) + 1 if at else 0, ends[at:]
        if [d["day"] for d in record.days] != [str(_day(n)) for n in numbers[at:at + known]]:
            raise EvaluationError("the store does not hold every session already recorded, so the account cannot go on")
        if not len(ends):
            return Outcome(sid, f"starts on {start}; the store's data ends on {_day(numbers[-1])}", waiting=True)

        codes = signal_codes(self.ledger, spec)
        code = self.ledger.read_strategy_code(sid)
        groups = {s: group for s in codes if (group := group_of(self.ledger.read_signal(s).get("outcome")))}
        reads = sorted({name for text in codes.values() for name in series_named(text, data.data.series_names)})
        entries = catalogue(load_index(self.storage)) if reads else {}
        pausing = {name: parse_date(entries[name]["last_day"]) for name in reads if entries.get(name, {}).get("pauses")}
        count, why, fault = _recordable(data.market, start, reads, pausing)
        count = max(count, known)
        tag = f"paper-{sid}-{secrets.token_hex(4)}"
        prepared, last_stock = signal_data(self.ledger, codes, data, self.storage, self.runner, tag)
        if five and why is None and (newest := _day(numbers[-1])) < self.completed:
            waits = f"waiting for the five-minute bars of {next_session(newest)}"
        else:
            waits = None
        if last_stock is not None and count > known and last_stock < market.keys[first + count - 1]:
            count = max(known, int(np.searchsorted(market.keys, last_stock, side="right")) - first)
            why = f"waiting for daily stock observations after {_day(last_stock)}"
        if (item.period or last_stock is not None) and not count:
            self.save(item, None, [], [why])
            return Outcome(sid, why, fault, waiting=True)
        try:
            signals = _signal_values(self.runner, codes, prepared, tag, groups)
            prints = _fingerprints(market, signals, first, ends[:count])
            troubles = [why] if why else []
            if known == count and prints[-1:] == [d["fingerprint"] for d in record.days[-1:]]:
                self.save(item, None, [], troubles)
                through = parse_date(record.days[-1]["day"]) if known else None
                return Outcome(sid, why or "; ".join(filter(None, [f"nothing to add, recorded through {through}", waits])), fault,
                               through=through, waiting=through != self.completed)
            # Only the return test carries the development mix into its first check.
            # The other tests fit a fresh mix on the test itself.
            if item.period or claim_of(spec) != RETURN:
                weights = development_weights(evaluation)
            else:
                holdout = next(g for g in evaluation["report"]["gates"] if g["name"] == "holdout")
                weights = holdout["checks"][0]["numbers"]["fair_benchmark_weights"]
            allowed = (evaluation.get("funds") or {}).get("allowed")
            if five:
                from .paper_intraday import FiveMinutePaper as kind
                fair = {"sizes": evaluation["sizes_by_time_of_day"]}
            else:
                kind = _Paper
                fair = {"weights": weights, "every": evaluation["thresholds"]["edge"]["fixed_mix_every_bars"]}
            paper = kind(self.runner, tag, spec, code, allowed, inputs, local, signals, first, int(ends[count - 1]) + 1, fair)
            main, error = paper.strategy(record.days)
            if error is not None:
                fault = True
                detail = "" if item.period else f": {error}"
                troubles.insert(0, f"it stopped on {market.label(error.bar)}{detail}")
            if main is None or paper.ran(main[0]) < known:
                raise EvaluationError(troubles[0])
            late, late_error = paper.strategy([d["late"] for d in record.days], delay=1)
            if late_error is not None and error is None:
                detail = "" if item.period else f": {late_error}"
                troubles.append(f"with every fill one {paper.late} late it stopped on {market.label(late_error.bar)}{detail}")
            # Accounts opened before reinvestment keep the original rule on every replay.
            comparisons = paper.comparisons(account.get("reinvest_dividends", False))
            today = paper.days(main, late, comparisons, prints)
            new, notes = today[known:], []
            if known and new:
                recorded, replayed, following = (_accounts(d) for d in (record.days[-1], today[known - 1], new[0]))
                for name in recorded.keys() & replayed.keys() & following.keys():
                    following[name]["adjustment"] = replayed[name]["equity"] - recorded[name]["equity"]
            if found := changes(record, today):
                again, _ = paper.strategy([], stop=paper.end_of(known))
                notes.append({"kind": "revision", "through": record.days[-1]["day"], "changes": found, "equity": {
                    "recorded": record.days[-1]["equity"], "corrected": today[known - 1]["equity"],
                    "decided_again": float(again[0].equity.iloc[-1]) if again and paper.ran(again[0]) == known else None}})
        finally:
            _remove_jobs(self.runner, tag)
        self.save(item, None if record.account else account, new, troubles, notes)
        said = [f"{len(new)} session{'s' if len(new) != 1 else ''} added, through {new[-1]['day']}"] if new else []
        said += [f"{len(found)} value{'s' if len(found) != 1 else ''} revised under recorded sessions"] if found else []
        through = parse_date(today[-1]["day"])
        said += [waits] if waits else []
        return Outcome(sid, "; ".join(said + troubles) or f"nothing to add, recorded through {through}", fault,
                       added=len(new), through=through, waiting=through != self.completed)

    def save(self, item: Account, account: dict | None, new: list[dict], troubles: list[str], notes: list[dict] = ()) -> None:
        """Create the files of one update in one commit, or none of them. A trouble already noted since
        the last recorded session is not noted again."""
        record = item.record
        after = (new or record.days or [{"day": None}])[-1]["day"]
        noted = {n["message"] for n in record.notes if n["kind"] == "problem" and n["after"] == after}
        notes = [*notes, *({"kind": "problem", "after": after, "message": t} for t in troubles if t not in noted)]
        if not (new or notes):
            return
        folder = f"{FOLDER}/{item.folder}"
        with self.ledger._writing(f"paper: {item.folder}: {len(new)} sessions" + (f" to {after}" if new else "")
                                  + (f", {len(notes)} notes" if notes else "")):
            # An evaluator can finish while this update is running. Check again under the write lock.
            if item.period and eligible(self.ledger, item.spec) != item.evaluation:
                raise EvaluationError("the strategy has a new evaluation")
            if account is not None and new:
                self.create(f"{folder}/account.json", account)
            # the notes first: a revision is measured on the last day recorded before it was seen
            for i, note in enumerate(notes, start=len(record.notes) + 1):
                self.create(f"{folder}/notes/{i:04d}.json", {**note, "written": _utc(self.clock())})
            for day in new:
                written, opening = self.clock(), opens(next_session(parse_date(day["day"])))
                self.create(f"{folder}/days/{day['day']}.json", {
                    **day, "written": _utc(written), "next_open": _utc(opening), "in_time": written < opening})

    def create(self, relative: str, doc: dict) -> None:
        _create(self.ledger, relative, doc)


def _create(ledger: Ledger, relative: str, doc: dict) -> None:
    """A new file, whole or not at all, and never in the place of another."""
    final, draft = ledger.path / relative, ledger.path / ".git" / "research-paper.draft"
    final.parent.mkdir(parents=True, exist_ok=True)
    draft.unlink(missing_ok=True)       # a killed update may have left it, as a second name of a finished file
    with open(draft, "x") as fh:
        fh.write(_dump(doc))
        fh.flush()
        os.fsync(fh.fileno())
    os.link(draft, final)               # fails if there is one
    draft.unlink()


def _utc(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def now() -> datetime:
    return datetime.now(timezone.utc)


@contextlib.contextmanager
def _one_at_a_time(ledger: Ledger):
    """Held for a whole update, so that a second one starts from what the first wrote. It ends with
    the process, however that ends. The ledger's own lock is taken only to write."""
    lock = os.open(ledger.path / ".git" / "research-paper.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield
    finally:
        os.close(lock)


def follow(inst: Instance, sid: str, reason: str, *, stop: bool = False,
           clock: Callable[[], datetime] = now) -> dict:
    """Append an owner decision. There is deliberately no date argument on the command line."""
    if not reason.strip():
        raise EvaluationError("give a written reason")
    ledger = Ledger(inst.ledger_dir)
    action = "unfollow" if stop else "follow"
    with _one_at_a_time(ledger):
        spec = ledger.read_strategy(sid)
        if why := kept_out(ledger, spec, f"{FORWARD}/{sid}"):
            raise EvaluationError(why)
        try:
            history = periods(ledger, FOLDER, spec)
        except Exception:
            raise EvaluationError("the forward record cannot be read") from None
        active = bool(history) and history[-1].ended is None
        if stop and not active:
            raise EvaluationError(f"{sid} is not being followed")
        if not stop and active:
            raise EvaluationError(f"{sid} is already being followed")
        if not stop:
            eligible(ledger, spec)  # refuse before entering the ledger's write/rollback block
        with ledger._writing(f"paper: {action} {sid}"):
            evaluation = history[-1].evaluation if stop else eligible(ledger, spec)
            folder = history[-1].folder if stop else f"{FORWARD}/{sid}/{len(history) + 1:04d}"
            event = {"action": action, "strategy_id": sid, "checksum": spec["checksum"],
                     "evaluation_id": evaluation["evaluation_id"], "reason": reason.strip(), "written": _utc(clock())}
            _create(ledger, f"{FOLDER}/{folder}/{action}.json", event)
    return event


def _forward_accounts(ledger: Ledger, sid: str) -> list[Account | Outcome]:
    spec = ledger.read_strategy(sid)
    if why := kept_out(ledger, spec, f"{FORWARD}/{sid}"):
        raise EvaluationError(why)
    accounts = []
    for period in periods(ledger, FOLDER, spec):
        if period.overlaps:
            # Suppress even the notes and totals, but leave a fresh, later period usable.
            accounts.append(Outcome(sid, "a later holdout overlaps this forward period", forward=True))
            continue
        record = read_record(ledger, period.folder)
        if record.account and (record.account["start"] != str(period.start)
                               or record.account["checksum"] != spec["checksum"]
                               or record.account["evaluation_id"] != period.evaluation["evaluation_id"]):
            raise EvaluationError("the forward account does not match the owner decision")
        if any(parse_date(d["day"]) < period.start or d["checksum"] != spec["checksum"] for d in record.days):
            raise EvaluationError("invalid forward day")
        accounts.append(Account(spec, period.evaluation, record, period.start, period))
    return accounts


def accounts(ledger: Ledger, only: Collection[str] | None = None) -> tuple[list[Account | Outcome], list[Account | Outcome]]:
    """Independent approved and forward accounts, or a problem confined to the affected strategy. only: of these strategies."""
    approved, forward = [], []
    last_followed = {}
    for folder in sorted((ledger.path / FOLDER / FORWARD).glob("*")):
        sid = folder.name
        if only is not None and sid not in only:
            continue
        last_followed[sid] = date.min
        try:
            history = _forward_accounts(ledger, sid)
            last_followed[sid] = max((parse_date(a.record.days[-1]["day"]) for a in history
                                      if isinstance(a, Account) and a.record.days), default=date.min)
            forward.extend(history)
        except Exception as e:  # a damaged forward record must not take down the page
            why = str(e) if isinstance(e, EvaluationError) else "its forward record cannot be read"
            forward.append(Outcome(sid, why, True, True))
    for spec, evaluation in passed(ledger):
        sid = spec["strategy_id"]
        if only is not None and sid not in only:
            continue
        if spec.get("store") == TRACK:
            approved.append(Outcome(sid, FOLLOWED_ONLY))
            continue
        if why := kept_out(ledger, spec):
            approved.append(Outcome(sid, why, refused(spec) is None))
            continue
        try:
            record = read_record(ledger, sid)
            start = first_session(spec, evaluation)
            if sid in last_followed:
                # Approval opens a new cash account. Never backfill the followed days as approved.
                start = max(start, next_session(max(local_day(evaluation["recorded"]), last_followed[sid])))
            if record.account:
                start = parse_date(record.account["start"])
            approved.append(Account(spec, evaluation, record, start))
        except Exception:  # one damaged account
            approved.append(Outcome(sid, "its paper record cannot be read", True))
    return approved, forward


def update(inst: Instance, *, storage: Storage | None = None, runner: Runner | None = None,
           clock: Callable[[], datetime] = now, through: date | None = None) -> list[Outcome]:
    """Record up to the last completed session or the earlier one selected by a daily run.
    Always use the actual write time to decide whether a record was in time."""
    ledger = Ledger(inst.ledger_dir)
    out = []
    with _one_at_a_time(ledger):
        if _status(ledger, "-uall", "--", FOLDER).strip():
            with ledger._writing("paper: finish an interrupted update"):   # its files are whole, and they stand
                pass
        with read_ledger(inst.ledger_dir) as snapshot:
            approved, forward = accounts(snapshot)
        if not approved and not forward:
            return []
        completed = last_completed(clock())
        up = _Update(inst, storage or open_storage(inst), ledger, runner or runner_for(inst), clock,
                     min(completed, through) if through else completed)
        for item in [*approved, *forward]:
            if isinstance(item, Outcome):
                out.append(item)
                continue
            sid = item.spec["strategy_id"]
            if item.period and item.period.ended:
                out.append(Outcome(sid, item.period.ended, forward=True))
                continue
            try:
                result = up.advance(item)
                out.append(replace(result, forward=bool(item.period)))
            except Exception as e:  # whatever stops this strategy must not stop the next
                # A signal or strategy exception can echo arbitrary history. Keep it out of the
                # forward record, console and page, including on a failure before the first day.
                text = ("forward recording failed" if item.period else
                        " ".join(f"{e}".split())[:500] or type(e).__name__)
                out.append(Outcome(sid, text, True, bool(item.period)))
                with contextlib.suppress(Exception):
                    up.save(item, None, [], [text])
    return out
