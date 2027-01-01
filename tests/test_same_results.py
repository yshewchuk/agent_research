"""The engine's quicker ways give the results of the plain ones, to the last digit, on many made-up strategies.

`plain_simulate` is the daily account loop as it was before it was made quicker, and `PlainSource` the decision
source that copied the whole history for every decision. The tool calls are compared between one simulation at
a time, which runs in the caller's process, and several, which run in processes of their own.
"""
import contextlib
import json
import math
import threading
from collections import deque
from datetime import date
from decimal import Decimal
from random import Random

import numpy as np
import pandas as pd
import pytest

from engine import tools
from engine.config import Instance
from engine.instance import init_instance
from engine.intraday_market import Fund, make_market, write_market
from engine.ledger import Ledger
from engine.runner import Runner, RunnerConfig, RunnerError, StrategyError
from engine.runs import end_run, start_run
from engine.sandbox import lockdown
from engine.sandbox.market import MarketData
from engine.sim.accounting import (RuleBreach, Simulation, Unfilled, _decimal, _orders, _targets, _trade, build_inputs,
                                   simulate)
from engine.sim.decisions import Holdings, InProcessSource, State, trusted_factory
from engine.sim.funds import FundRecord
from engine.sim.sandboxed import sandbox_factory
from engine.sim.stats import stats
from engine.sim.walkforward import _points, walk_forward
from engine.storage import open_storage
from engine.tools import strategies
from tests.agentkit import make_instance
from tests.stores import set_config
from tests.synth import bars_frame, dividends_frame, splits_frame, trading_days
from tests.tasks import waits

SUPPORT = lockdown.support()
sandbox = pytest.mark.skipif(not SUPPORT["ok"], reason="needs the sandbox: " + "; ".join(SUPPORT["missing"]))
FUNDS = ["AAA", "BBB", "CCC"]


# ---------- the plain ways ----------

class PlainSource(InProcessSource):
    def decide(self, bar, holdings):
        m, end = self.market, bar + 1
        signals = {k: v[:end].copy() for k, v in self.signals.items()}
        past = MarketData(m.keys[:end].copy(), m.calendar, m.symbols, {k: v[:end].copy() for k, v in m.arrays.items()},
                          m.store_kind, signals)
        state = State(holdings.shares.copy(), holdings.cash, holdings.equity, holdings.weights.copy(), past.days,
                      {k: v.copy() for k, v in signals.items()})
        return self.function(past.view(), state, self.params.copy())


def plain_simulate(inputs, source, *, starting_cash, start=0, stop=None, max_orders_per_week=None, fill_delay=0, miss=None):
    market, funds, limit = inputs.market, inputs.tradeable, max_orders_per_week
    stop = len(market) if stop is None else stop
    pending = deque()
    opens = {s: market.column(s, "raw_open") for s in funds}
    closes = {s: market.column(s, "raw_close") for s in funds}
    dividends = {s: market.column(s, "dividend") for s in funds}
    cash = _decimal(starting_cash)
    shares = dict.fromkeys(funds, 0)
    last = dict.fromkeys(funds, Decimal(0))
    orders = {}
    fills, unfilled, ordered = [], [], []
    positions, weights, balances, equities, income, interest = [], [], [], [], [], []
    rates = inputs.cash_returns[start:stop].copy()
    rates[0] = 0.0
    for bar in range(start, stop):
        earned = cash * _decimal(rates[bar - start])
        interest.append(float(earned))
        cash += earned
        for fund, ratio in inputs.splits.get(bar, {}).items():
            if fund not in shares:
                continue
            whole, fraction = divmod(shares[fund] * ratio, 1)
            shares[fund] = whole
            if fraction:
                cash += _decimal(opens[fund][bar]) * fraction.numerator / fraction.denominator
            if fund in orders:
                orders[fund] = int(orders[fund] * ratio)
        paid = sum(shares[s] * _decimal(dividends[s][bar]) for s in funds
                   if shares[s] and math.isfinite(closes[s][bar]) and dividends[s][bar])
        income.append(float(paid))
        cash += paid
        if miss is not None:
            for fund, quantity in list(orders.items()):
                if quantity and math.isfinite(opens[fund][bar]) and miss(bar, fund, quantity):
                    unfilled.append(Unfilled(bar, fund, quantity, "missed"))
                    del orders[fund]
        cash = _trade(bar, orders, shares, cash, opens, inputs.costs, fills, unfilled)
        if limit is not None and len(fills) > limit and fills[-limit - 1].bar >= bar - 4:
            raise RuleBreach(bar, "max_orders_per_week", f"more than {limit} fills in five bars")
        for fund in funds:
            close = closes[fund][bar]
            if math.isfinite(close):
                last[fund] = _decimal(close)
        values = {s: shares[s] * last[s] for s in funds}
        equity = cash + sum(values.values())
        weight = {s: float(value / equity) if equity else 0.0 for s, value in values.items()}
        positions.append(shares.copy())
        weights.append(weight)
        balances.append(float(cash))
        equities.append(float(equity))
        holdings = Holdings(shares.copy(), float(cash), float(equity), weight.copy())
        targets = _targets(bar, source.decide(bar, holdings), inputs, shares)
        if fill_delay:
            pending.append(targets)
            targets = pending.popleft() if len(pending) > fill_delay else None
        orders = _orders(bar, targets, closes, shares, equity)
        ordered.append(dict(orders))
    days = market.index(stop, start)
    return Simulation(start, pd.DataFrame(positions, index=days), pd.DataFrame(weights, index=days),
                      pd.Series(balances, index=days), pd.Series(equities, index=days), fills, unfilled,
                      pd.Series(income, index=days), pd.Series(interest, index=days), pd.Series(rates, index=days),
                      orders=ordered)


# ---------- made-up strategies ----------

RULES = ['''    s = data.series({a}, bars=params["window"])
    if len(s) < params["window"]:
        return None
    return {{{a}: params["weight"]}} if s.iloc[-1] > s.mean() else {{{b}: 0.3}}
''', '''    z = ta.zscore(np.log(data.series({a}) / data.series({b})), params["window"]).iloc[-1]
    if not math.isfinite(z):
        return None
    return {{{a}: params["weight"]}} if z < 0 else {{{b}: params["weight"], {c}: 0.1}}
''', '''    if len(data.days) % params["window"]:
        return None
    rest = 1 - params["weight"]
    return {{{a}: params["weight"], {b}: rest / 2, {c}: rest / 3}}
''', '''    if state.shares[{a}] > 0 and abs(state.weights[{a}] - params["weight"]) < 0.02:
        return None
    return {{}} if state.cash / state.equity < 0.01 else {{{a}: params["weight"]}}
''']
FAULTS = [""] * 6 + ['''    if len(data.days) > {at}:
        raise ValueError("trouble on a late day")
''', '''    if len(data.days) == {at}:
        return {{{a}: 0.9, {b}: 0.9}}
''', '''    if len(data.days) == {at}:
        return {{{a}: float("nan")}}
''', '''    if len(data.days) > {at} and params["weight"] > 0.6:
        return {{"NOPE": 0.1}}
''', '''    if len(data.days) % 2:
        return {{}}
''']


def strategy(draw: Random, funds: list[str], bars: int, declared: str = "") -> str:
    a, b, c = (json.dumps(f) for f in draw.sample(funds, 3))
    fill = dict(a=a, b=b, c=c, at=draw.randrange(40, bars))
    params = {"window": draw.randrange(5, 30), "weight": round(draw.uniform(0.2, 0.9), 2)}
    return (f"PARAMS = {json.dumps(params)}\n{declared}\n\ndef decide(data, state, params):\n"
            + (draw.choice(FAULTS) + draw.choice(RULES)).format(**fill))


def daily_market(seed: int, n: int = 160):
    """Funds with missing bars and a late start, splits, dividends, commissions and interest on cash."""
    rng = np.random.default_rng(seed)
    closes = {f: rng.uniform(5, 200) * np.exp(np.cumsum(rng.normal(0, rng.uniform(0.004, 0.02), n))) for f in FUNDS}
    bars, days = bars_frame(closes, start=date(2021, 1, 4)), trading_days(n)
    bars = bars[(rng.random(len(bars)) > 0.02) & ~((bars.ticker == "CCC") & (bars.date < days[25]))]
    m = bars.date.nunique()                      # a day may have lost every fund's bar
    on = sorted(rng.choice(np.arange(30, n - 5), 10, replace=False).tolist())
    ratios = [(1, 2), (3, 2), (10, 1), (7, 3)]
    return build_inputs(
        bars, splits_frame([(FUNDS[i % 3], days[d], *ratios[i]) for i, d in enumerate(on[:4])]),
        dividends_frame([(FUNDS[i % 3], days[d], round(float(rng.uniform(0.01, 2)), 4)) for i, d in enumerate(on[4:])]),
        costs={"spread_bps": 7, "slippage_bps": 3, "commission_per_order": float(rng.choice([0, 1])),
               "commission_per_share": float(rng.choice([0, 0.005]))},
        cash_returns=np.where(rng.random(m) < 0.7, rng.uniform(0, 2e-4, m), 0.0))


def outcome(run, *args, **kwargs):
    """What a simulation came to, in full, or how it failed."""
    try:
        r = run(*args, **kwargs)
    except (RuleBreach, StrategyError, ValueError) as exc:
        return type(exc).__name__, str(exc)
    frames = [getattr(r, name) for name in ("shares", "weights", "cash", "equity", "dividends", "interest", "cash_returns")]
    return ([(f.index.tolist(), f.to_numpy().tolist()) for f in frames], [str(f.dtypes) for f in frames],
            r.fills, r.unfilled, r.orders, r.start)


def test_the_account_and_the_history_are_the_plain_ones():
    ends = set()
    for seed in range(60):
        draw, inputs = Random(seed), daily_market(seed)
        text = strategy(draw, FUNDS, len(inputs.market))
        make, declared = trusted_factory(inputs.market, text)
        options = dict(starting_cash=draw.choice([1_000, 25_000.55, 100_000]), start=draw.choice([0, 26, 26]),
                       stop=draw.choice([None, 130]), max_orders_per_week=draw.choice([None, 4, 20]))
        more = draw.choice([{}, {}, {"fill_delay": 1}])
        missed = draw.choice([None, None, lambda bar, fund, quantity: (bar + len(fund)) % 7 == 0])
        new = outcome(simulate, inputs, make(declared), missed_orders=missed, **options, **more)
        assert new == outcome(plain_simulate, inputs, PlainSource(inputs.market, text), miss=missed, **options, **more), text
        ends.add("ran" if len(new) > 2 else new[1].split(": ")[1] if new[0] == "RuleBreach" else new[0])
    assert {"ran", "max_orders_per_week"} <= ends and len(ends) > 4, ends


def plain_walk(inputs, make, declared, *, starting_cash, train_bars, test_bars, gap, grid, max_orders_per_week, start):
    """The walk-forward test with a training run for each window and point, as it was before one run gave all of a point's scores."""
    points, n, blocks = _points(declared, grid), len(inputs.market), []
    windows = [(test, min(test + test_bars, n), test - gap) for test in range(start + train_bars, n, test_bars)]
    options = dict(starting_cash=starting_cash, max_orders_per_week=max_orders_per_week)
    scores = [[stats(simulate(inputs, make(dict(point)), start=start, stop=stop, **options))["sharpe"] for point in points]
              for _, _, stop in windows]
    for (first, stop, _), row in zip(windows, scores):
        known = [score for score in row if score is not None]
        best = max(known) if known else None
        chosen = points[row.index(best)] if known else points[0]
        blocks.append((chosen, best, simulate(inputs, make(dict(chosen)), start=first, stop=stop, **options)))
    return [(chosen, best, outcome(lambda: run)) for chosen, best, run in blocks]      # noqa: B023


class AsInASandbox:
    """A source whose strategy's own errors come as the sandbox reports them."""

    def __init__(self, source):
        self.source = source

    def decide(self, bar, holdings):
        try:
            return self.source.decide(bar, holdings)
        except ValueError as exc:
            raise StrategyError({"type": "ValueError", "message": str(exc), "line": None}) from None


def test_one_run_of_a_setting_gives_what_a_run_for_each_window_gave():
    ends = set()
    for seed in range(200, 224):
        draw, inputs = Random(seed), daily_market(seed)
        text, first = strategy(draw, FUNDS, len(inputs.market)), "def decide(data, state, params):\n"
        if seed % 2:                         # a setting that fails after the last day of training, some of them on a fund it may not hold
            late = draw.choice(['raise ValueError("late")', 'return {"AAA": 2.0}', 'return {"CCC": 0.1}'])
            text = text.replace(first, f"{first}    if params['weight'] > 0.6 and len(data.days) > {len(inputs.market) - 6}:\n        {late}\n")
        make, declared = trusted_factory(inputs.market, text)
        allowed = frozenset(draw.choice([FUNDS, FUNDS, [*FUNDS, "NOPE"], FUNDS[:2]]))
        grid = {"weight": draw.sample([declared["weight"], 0.35, 0.61, 0.9], 3), "window": draw.choice([[declared["window"]], [12, 25]])}
        run = dict(starting_cash=25_000, max_orders_per_week=draw.choice([None, 4, 20]), start=draw.choice([0, 26]))
        options, found = dict(run, train_bars=60, test_bars=30, gap=2, grid=grid), []
        for walk in (plain_walk, walk_forward):
            funds = FundRecord(allowed)
            guarded = lambda params: funds.guard(AsInASandbox(make(params)))      # noqa: B023, E731
            try:
                full = simulate(inputs, guarded(declared), **run)                 # first, as in a backtest
            except (RuleBreach, StrategyError):
                break
            try:
                if walk is plain_walk:
                    blocks = walk(inputs, guarded, declared, **options)
                else:
                    done = walk(inputs, guarded, declared, **options, funds=funds, full=full if seed % 4 else None)
                    blocks = [(b.params, b.train_sharpe, outcome(lambda: b.run)) for b in done.blocks]      # noqa: B023
                found.append((blocks, funds.targeted, funds.breach))
            except (RuleBreach, StrategyError) as exc:
                found.append((type(exc).__name__, str(exc), funds.targeted, funds.breach))
                ends.add("refused")
        if not found:
            continue
        assert found[0] == found[1], text
        if len(found[0]) == 3:
            points = _points(declared, grid)
            assert [*done.whole] == [repr(point) for point in points]
            for point, whole in zip(points, done.whole.values()):
                failed = isinstance(whole, Exception)
                alone = outcome(simulate, inputs, FundRecord(allowed).guard(AsInASandbox(make(point))), **run)
                assert alone == ((type(whole).__name__, str(whole)) if failed else outcome(lambda: whole)), text      # noqa: B023
                ends.add("fails late" if failed else "runs through")
    assert ends == {"runs through", "fails late", "refused"}


@sandbox
def test_what_a_sandbox_is_sent_leads_to_the_plain_results(tmp_path):
    runner = Runner(RunnerConfig(jobs_dir=tmp_path / "jobs"))
    for seed in range(100, 108):
        inputs = daily_market(seed)
        text = strategy(Random(seed), FUNDS, len(inputs.market))
        make, declared = sandbox_factory(runner, text, inputs.market)
        options = dict(starting_cash=25_000, start=26, max_orders_per_week=100)
        with make(declared) as source:
            new = outcome(simulate, inputs, source, **options)
        old = outcome(plain_simulate, inputs, PlainSource(inputs.market, text), **options)
        assert new == old or (new[0] == "StrategyError" and old == ("ValueError", "trouble on a late day")), text


# ---------- whole calls: in this process, and in several ----------

def _daily(folder) -> tuple[Instance, str, list[str], str]:
    inst = make_instance(folder)
    set_config(inst, "research", walk_forward_train_bars=200, walk_forward_test_bars=100, walk_forward_gap=2)
    set_config(inst, "costs", spread_bps_by_fund={"QQQ": 7.0}, commission_per_order=1.0, cash_rate_flat_annual=0.02)
    return inst, "disguised", ["AAA", "BBB", "CCC"], ""


def _five_minute(folder) -> tuple[Instance, str, list[str], str]:
    inst = Instance(init_instance(folder, "research"))
    set_config(inst, "research", strategy_funds_from_signals=False, finder_unseen_bars=0)
    funds = {"A": Fund(splits=[(date(2024, 1, 24), 1, 2)]), "B": Fund(start=20.0, missing=0.02, dividends=[(date(2024, 1, 17), 0.31)]),
             "C": Fund(start=90.0)}
    write_market(inst, *make_market(funds, date(2024, 1, 2), date(2024, 2, 16), 5), blocks=dict(
        discovery_start="2024-01-02", signal_test_start="2024-01-10", strategy_test_start="2024-02-15",
        walk_forward_train_sessions=8, walk_forward_test_sessions=8))
    return inst, "intraday", ["A", "B", "C"], 'DECISIONS = ["open+6", "close-7"]\n'


LATE = '''PARAMS = {"window": 5, "weight": 0.5}


def decide(data, state, params):
    if params["weight"] > 0.55 and len(data.days) > 250:
        raise ValueError("only at a higher weight")
    return {"AAA": params["weight"], "BBB": 0.2}
'''


# keeps the rules with its declared value, and breaks one in the first run of the grid's other value
BREAKS = '''PARAMS = {"weight": 0.5}


def decide(data, state, params):
    return {"AAA": params["weight"], "BBB": 0.2 if params["weight"] < 0.55 else 0.9}
'''


@sandbox
def test_a_refusal_of_the_walk_ends_the_cost_search_beside_it(tmp_path, monkeypatch):
    """Whatever the cost search is doing by then: the refusal is the one that a call with one simulation at a time gives."""
    inst, store, _funds, _declared = _daily(tmp_path / "inst")
    begun, ended = threading.Event(), []

    def endless(*args, submit, **kwargs):
        try:
            while True:
                submit(waits, 0.05).result()
                begun.set()
        except RunnerError as exc:
            ended.append(str(exc))
            raise

    walk = strategies.walk_forward
    found = []
    for parallel in (1, 3):
        set_config(inst, "runner", runtime_dir="", user="", parallel_simulations=parallel)
        if parallel > 1:
            monkeypatch.setattr(strategies, "break_even_cost", endless)
            monkeypatch.setattr(strategies, "walk_forward", lambda *a, **k: (begun.wait(60), walk(*a, **k))[1])
        run = start_run(inst, open_storage(inst), "developer", store)["id"]
        try:
            reply = tools.run_research_backtest(inst, run, {"code": BREAKS, "grid": {"weight": [0.5, 0.6]}})
            assert not list((inst.cache_dir / "jobs").glob("*"))
        finally:
            end_run(inst, run)
        found.append(json.dumps([_without_times(x) for x in (reply, Ledger(inst.ledger_dir).trials(run))], sort_keys=True))
    assert reply["status"] == "rejected" and "in a walk-forward simulation" in found[0]
    assert found[0] == found[1] and len(ended) == 1


@sandbox
@pytest.mark.heavy
@pytest.mark.parametrize("track", [_daily, _five_minute])
def test_a_call_gives_the_same_reply_and_record_however_many_simulations_run_at_once(tmp_path, track):
    inst, store, funds, declared = track(tmp_path / "inst")
    calls = [{"code": strategy(Random(4), funds, 2000 if declared else 300, declared), "grid": {"weight": [0.4, 0.7]}},
             {"code": strategy(Random(0), funds, 2000 if declared else 300, declared)}]
    if store != "intraday":
        calls = [{**calls[0], "claim": "lower_risk"}, calls[1], {"code": LATE, "grid": {"weight": [0.4, 0.6]}}]
    found = []
    for parallel in (1, 3):
        set_config(inst, "runner", runtime_dir="", user="", parallel_simulations=parallel)
        run = start_run(inst, open_storage(inst), "developer", store)["id"]
        try:
            replies = [tools.run_research_backtest(inst, run, call) for call in calls]
            assert not list((inst.cache_dir / "jobs").glob("*"))        # by the calls: the end of the run removes any left
        finally:
            end_run(inst, run)
        logged = [t for t in Ledger(inst.ledger_dir).trials(run)]
        assert [t["id"] for t in logged] == [r["trial_id"] for r in replies]
        found.append(json.dumps([_without_times(x) for x in (replies, logged)], sort_keys=True))
    assert found[0] == found[1]
    assert {r["status"] for r in replies} >= ({"ok", "error"} if store != "intraday" else {"ok"})


def _without_times(found):
    if isinstance(found, dict):
        return {k: _without_times(v) for k, v in found.items()
                if k not in ("run", "trial_id", "id", "time", "traceback") and not k.endswith("seconds")}
    return [_without_times(v) for v in found] if isinstance(found, list) else found
