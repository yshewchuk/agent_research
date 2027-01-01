"""A made-up instance with passed strategies, for the tests of paper trading: real-looking dates, made-up
funds, and an engine that runs their code in this process (the sandboxed runs are in
tests/test_paper_sandboxed.py, and tests/test_sim_sandboxed.py holds the two ways to the same result)."""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd

from engine import ledger as ledger_module
from engine import paper, paper_page
from engine.config import Instance
from engine.groups import columns
from engine.instance import init_instance
from engine.ledger import Ledger
from engine.runner import JobResult
from engine.sandbox.strategy import namespace
from engine.sessions import closes, next_session, sessions_between
from engine.sim.decisions import trusted_factory
from engine.tools.strategies import code_checksum
from tests.stores import set_config, write_store
from tests.synth import bars_frame, dividends_frame, random_walk, splits_frame

FIRST = date(2025, 6, 2)                     # the store's first session
SEEN = date(2025, 11, 28)                    # the strategies' seen-through day
HOLDOUT = date(2026, 1, 30)                  # the evaluation's last holdout day
FIXED = "2025-12-01T20:00:00Z"               # when the specifications were submitted
START = next_session(HOLDOUT)                # Monday 2026-02-02
FUNDS = ("AAA", "BBB", "CCC", "DDD")

HOLD = '''PARAMS = {"weight": 0.5}
def decide(data, state, params):
    if not state.shares["AAA"]:
        return {"AAA": params["weight"]}
    return None
'''
CASH = '''PARAMS = {}
def decide(data, state, params):
    return {}
'''
# trades every few bars, on its own memory as well as on the signal's values
SWITCH = '''PARAMS = {"high": 0.7, "low": 0.2}
SIGNALS = ["sig-0001"]
SEEN = []
def decide(data, state, params):
    SEEN.append(state.signal("sig-0001").iloc[-1])
    if len(SEEN) % 3:
        return None
    up = sum(SEEN[-3:]) > 0
    return {"AAA": params["high"] if up else params["low"], "BBB": params["low"] if up else params["high"]}
'''
MOMENTUM = '''def signal(data):
    return data.series("AAA").pct_change(3) - data.series("BBB").pct_change(3)
'''


class InProcess:
    """Stands for the runner: a signal's code, run here."""
    config = SimpleNamespace(jobs_dir=SimpleNamespace(is_dir=lambda: False))

    def run(self, entry, code, data, tag="", limits=None, group=None):
        names = namespace()
        exec(compile(code, "<signal>", "exec"), names)
        out = names["signal"](data.market().view())
        return JobResult(True, arrays={"signal": (out[list(group)] if group else out).to_numpy(float)})


class _Source:
    def __init__(self, source):
        self.decide = source.decide

    def close(self):
        pass


def in_process(monkeypatch) -> InProcess:
    """Run strategy code in this process too."""
    def factory(runner, code, market, signals=None, *, tag=""):
        make, declared = trusted_factory(market, code, columns(signals))
        return lambda params: _Source(make(params)), declared

    monkeypatch.setattr(paper, "sandbox_factory", factory)
    return InProcess()


def closes_of(last: date, seeds: dict[str, int] | None = None) -> dict[str, np.ndarray]:
    n = len(sessions_between(FIRST, last))
    return {f: np.round(random_walk(n, seed, vol=0.012), 2) for f, seed in (seeds or dict(zip(FUNDS, range(1, 9)))).items()}


def bars(last: date, closes_by_fund=None, opens_by_fund=None) -> pd.DataFrame:
    """Bars on every session from FIRST to `last`; opens lie between the closes unless given."""
    prices = closes_by_fund or closes_of(last)
    first = {f: np.round((np.concatenate(([c[0]], c[:-1])) + c) / 2, 2) for f, c in prices.items()}
    frame = bars_frame(prices, opens={**first, **(opens_by_fund or {})})
    days = sessions_between(FIRST, last)
    order = {d: days[i] for i, d in enumerate(sorted(frame["date"].unique()))}
    return frame.assign(date=frame["date"].map(order), known_date=frame["known_date"].map(order))


def revised(frame: pd.DataFrame, fund: str, day: date, **values) -> pd.DataFrame:
    """The same bars with one of them changed; no values: without that bar."""
    row = (frame["ticker"] == fund) & (frame["date"] == day)
    assert row.sum() == 1
    if not values:
        return frame[~row].reset_index(drop=True)
    out = frame.copy()
    for name, value in values.items():
        out.loc[row, name] = value
    return out


class World:
    """One instance: put a store in it, let strategies pass, move the clock, update. A folder that is
    already there is used as it stands (for a second process)."""

    def __init__(self, folder, monkeypatch, runner=None):
        there = folder.exists()
        self.inst = Instance(folder if there else init_instance(folder, "research"))
        self.ledger = Ledger(self.inst.ledger_dir)
        self.monkeypatch = monkeypatch
        self.runner = in_process(monkeypatch) if runner is None else runner
        self.now = None
        if not there:
            self.store(HOLDOUT)

    def store(self, last: date, frame=None, splits=(), dividends=(), series=None, catalogue=None):
        frame = bars(last) if frame is None else frame
        frame = frame[frame["date"] <= last]
        write_store(self.inst, "curated", frame, splits_frame([s for s in splits if s[1] <= last]),
                    dividends_frame([d for d in dividends if d[1] <= last]), cap=SEEN,
                    series=series, catalogue=catalogue)
        set_config(self.inst, "universe", tradeable=list(FUNDS), non_traded=[], benchmark_fund="CCC", inverse_of={},
                   series=[] if series is None else sorted(set(series["ticker"])))
        set_config(self.inst, "costs", cash_rate_source=None, cash_rate_flat_annual=0.0, spread_bps=0.0,
                   slippage_bps=0.0, commission_per_order=1.0)

    def signal(self, code=MOMENTUM, outcome=None) -> str:
        return self.ledger.write_signal({"title": "made up", "store": "curated", "seen_through": SEEN.isoformat(),
                                         "outcome": outcome or {"kind": "forward_return", "symbol": "AAA", "horizon": 1}},
                                        code)["signal_id"]

    def strategy(self, code, title="made up", verdict="passed", allowed=None, holdout=HOLDOUT, **spec) -> str:
        """A submitted strategy with an evaluation, as the engine records them. verdict None: not evaluated."""
        names = {}
        exec(compile(code, "<strategy>", "exec"), names)
        params, signals = names["PARAMS"], names.get("SIGNALS", [])
        self.monkeypatch.setattr(ledger_module, "now_utc", lambda: FIXED)
        sid = self.ledger.write_strategy({
            "title": title, "store": "curated", "seen_through": SEEN.isoformat(), "params": params, "signals": signals,
            "status": "submitted", "checksum": code_checksum(code, params, signals), **spec}, code)[0]["strategy_id"]
        if verdict:
            self.evaluated(sid, verdict, allowed, holdout)
        return sid

    def evaluated(self, sid, verdict, allowed=None, holdout=HOLDOUT):
        edge = {"annual_edge": 0.06, "annual_edge_volatility": 0.08, "t": 2.1, "returns": 1900, "block_bars": 10}
        weights = {"AAA": 0.5, "BBB": 0.1, "CCC": 0.0, "DDD": 0.0}
        self.ledger.write_evaluation({
            "strategy_id": sid, "checksum": self.ledger.read_strategy(sid)["checksum"], "verdict": verdict,
            "holdout": {"last_day": holdout.isoformat(), "bars": 40},
            "funds": {"rule": allowed is not None, "allowed": allowed},
            "thresholds": {"bars_per_year": 252, "edge": {"fixed_mix_every_bars": 21}, "evidence": {"edge_share": 0.5}},
            "measured_with": {}, "report": {"gates": [
                {"name": "audit", "numbers": {"edge": edge}, "checks": []},
                {"name": "stress", "checks": [{"name": "benchmarks", "numbers": {"report": {"strategy": {
                    "annualised_return": 0.09, "annualised_volatility": 0.12}}}}]},
                {"name": "holdout", "checks": [{"name": "edge_t", "numbers": {**edge, "fair_benchmark_weights": weights}}]},
            ]}})

    def untested(self, code=HOLD, *, exhausted=False, **spec) -> str:
        """Through all five development gates, with no holdout run."""
        sid = self.strategy(code, verdict=None, **spec)
        verdict = "insufficient_evidence" if exhausted else "holdout_not_released"
        gates = [{"name": name, "passed": True, "checks": [], "numbers": {}}
                 for name in ("account_fit", "audit", "stress", "screen", "evidence")]
        gates[1]["numbers"] = {"average_weights": {"BBB": 0.5},
                               "edge": {"annual_edge": 0.05, "t": 2.0, "returns": 1600}}
        gates[2]["checks"] = [{"name": "benchmarks", "numbers": {}}]
        claim = spec.get("claim", "return")
        if claim != "return":
            gates[4]["checks"] = [{"name": "claim_shows", "numbers": {"share": 0.35, "holdout_bars": 40}}]
        gates.append({"name": "holdout", "passed": False if exhausted else None,
                      "checks": [{"name": "tests_left", "passed": False}] if exhausted else []})
        self.ledger.write_evaluation({
            "strategy_id": sid, "checksum": self.ledger.read_strategy(sid)["checksum"], "verdict": verdict,
            "claim": claim, "holdout_released": False, "failure_category": "no_tests_left" if exhausted else None,
            "holdout": {"last_day": str(HOLDOUT), "bars": 40},
            "thresholds": {"bars_per_year": 252, "edge": {"fixed_mix_every_bars": 21}, "evidence": {"edge_share": 0.5}},
            "report": {"gates": gates, "verdict": verdict, "holdout_released": False}})
        return sid

    def at(self, day: date, after=timedelta(hours=4)) -> datetime:
        """The clock some hours after the close of `day`."""
        self.now = closes(day).astimezone(timezone.utc) + after
        return self.now

    def update(self):
        return paper.update(self.inst, runner=self.runner, clock=lambda: self.now)

    def evening(self, day: date, frame=None, **events):
        """An evening of the daily routine: the store ends on `day`, and the update runs before the next open."""
        self.store(day, frame, **events)
        self.at(day)
        return self.update()

    def page(self) -> str:
        return "\n".join(map(str, paper_page.build(self.inst, clock=lambda: self.now).lines))

    def record(self, sid="str-0001"):
        return paper.read_record(self.ledger, sid)

    def files(self) -> dict[str, bytes]:
        base = self.ledger.path / paper.FOLDER
        return {str(f.relative_to(base)): f.read_bytes() for f in sorted(base.rglob("*.json"))}


def timeless(files: dict[str, bytes]) -> dict:
    """The records without the time they were written, and what follows from it."""
    return {name: {k: v for k, v in json.loads(text).items() if k not in ("written", "in_time")}
            for name, text in files.items()}
