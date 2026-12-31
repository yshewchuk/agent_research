"""A strategy run again with its signals moved in time (engine/tools/time_shift.py): nothing later gets in, a rule that lives by its
signals is told from one that lives by prices, and only the owner and a developer who may ask see it."""
import json
import math
import re
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from engine import cli, tools
from engine.agents.toolserver import tool_definitions
from engine.config import ConfigError
from engine.gates import resolve_settings
from engine.ledger import Ledger
from engine.ranking import shuffle, strategy_shift
from engine.runs import check_settings, end_run, open_run
from engine.sim.accounting import RuleBreach, build_inputs, simulate
from engine.sim.decisions import trusted_factory
from engine.sim.declared import read_declarations
from engine.sim.processes import changeable
from engine.tools import strategies
from engine.tools import time_shift as module
from engine.tools.records import _full
from engine.tools.strategies import account
from engine.tools.time_shift import LEAST_DAYS, MOVES, Late, NotMeasured, moves, time_shift
from tests.paperkit import SEEN, SWITCH, bars, closes_of
from tests.stores import set_config
from tests.synth import bars_frame
from tests.test_rank_strategies import add, world  # noqa: F401 - the fixture
from tests.test_tools_developer import STRATEGY, inst, new_run, pytestmark  # noqa: F401 - the instance is a fixture

SETTINGS = resolve_settings()
OPTIONS = {"starting_cash": 50_000, "max_orders_per_week": 20}
DAYS = 1000


# ---------- nothing later gets in ----------

def test_a_value_is_only_used_later_than_it_was_known():
    values = np.random.default_rng(0).normal(size=300)
    for days in (0, 1, 20, 75):
        out = Late(75, days)({"a": values, "b": -values})
        assert np.isnan(out["a"][:75]).all() and np.array_equal(out["a"][75:], values[75 - days:300 - days])
        np.testing.assert_array_equal(out["b"], -out["a"])                       # all of them by the same number of days
        ranked = Late(75, days)({"g": {"AAA": values, "BBB": -values}})["g"]     # and one that ranks a group, fund by fund
        np.testing.assert_array_equal(ranked["BBB"], out["b"])
        later = Late(75, days)({"a": np.where(np.arange(300) < 200, values, 99.0)})["a"]
        np.testing.assert_array_equal(later[:200], out["a"][:200])
    for days in (-1, 76):
        with pytest.raises(ValueError, match="only speak later"):
            Late(75, days)({"a": values})


def test_a_signal_with_a_long_memory_earns_nothing_by_being_moved():
    """On prices without any pattern, a rule that is in while the price is high in its last year, or since the first day. Where it is
    moved round, as a single signal is in the ranking's shuffle, days act on values made of the prices to come, and it earns by that."""
    first, days = moves(DAYS)
    rng, late, round_ = np.random.default_rng(4), [], []
    for _ in range(150):
        returns = rng.normal(0, 0.01, DAYS)
        price = pd.Series(np.cumsum(returns))
        for signal in (price - price.rolling(250, min_periods=1).mean(), price - price.expanding().mean()):
            values = signal.to_numpy()

            def earned(moved, since):
                return float(((moved > 0)[since:-1] * returns[since + 1:]).mean())

            late.append(np.mean([earned(Late(first, k)({"x": values})["x"], first) for k in days]))
            round_.append(np.mean([earned(np.roll(values, DAYS - ahead), 0) for ahead in days]))    # moved on nearly once round: a value from `ahead` days later

    def t(x):
        each = np.mean(np.reshape(x, (-1, 2)), axis=1)                        # the two signals of a path share its prices
        return each.mean() / each.std(ddof=1) * math.sqrt(len(each))

    assert t(round_) > 10 and abs(t(late)) < 3


class ByValue:
    """Holds AAA while the signal is above 0, and BBB otherwise. `prices`: goes by the prices of the last days instead for that share."""

    def __init__(self, values, market=None, prices=0.0):
        self.values, self.prices = values, prices
        self.close = None if market is None else market.column("AAA", "close")

    def decide(self, bar, holdings):
        weight = 0.9 * (1 - self.prices) * float(self.values[bar] > 0)
        if self.prices:
            weight += 0.9 * self.prices * float(self.close[bar] < self.close[bar - 1])
        return {"AAA": weight, "BBB": 0.9 - weight}


def market(returns, seed=1):
    other = np.random.default_rng(seed).normal(0, 0.004, len(returns))
    return build_inputs(bars_frame({"AAA": 50 * np.exp(np.cumsum(returns)), "BBB": 50 * np.exp(np.cumsum(other))}),
                        costs={"spread_bps": 1, "slippage_bps": 1, "commission_per_order": 0, "commission_per_share": 0})


def rule(values, inputs, prices=0.0):
    return lambda params, change=None: ByValue((change({"x": values}) if change else {"x": values})["x"], inputs.market, prices)


def test_no_moved_version_trades_on_a_later_price():
    rng = np.random.default_rng(3)
    returns, cut, first = rng.normal(0, 0.01, 400), 250, 100
    other = np.where(np.arange(400) < cut, returns, rng.normal(0, 0.03, 400))
    worlds = []
    for r in (returns, other):
        price = pd.Series(np.cumsum(r))
        worlds.append((market(r), (price - price.expanding().mean()).to_numpy()))
    for days in (0, 20, 100):
        accounts = [simulate(inputs, rule(values, inputs)({}, Late(first, days)), start=first, **OPTIONS).weights.iloc[:cut - first - 1]
                    for inputs, values in worlds]
        pd.testing.assert_frame_equal(*accounts, check_exact=True)
    moved_round = [np.roll(values, 300)[:cut] for _, values in worlds]
    assert not np.array_equal(*moved_round)                                      # as the shuffle moves them, they differ


# ---------- the moves ----------

def test_the_moves_are_spread_out_and_always_the_same():
    left_out, days = moves(2400)
    assert module.LEAST_MOVE == shuffle.LEAST_MOVE == 20
    assert left_out == 600 and len(days) == MOVES == len(set(days)) and days == sorted(days) == moves(2400)[1]
    assert 20 <= days[0] and days[-1] <= 600 and max(np.diff(days)) <= 2 * 15 and days != moves(2400, seed=1)[1]
    assert min(moves(2400, horizon=60)[1]) >= 60
    assert len(set(moves(LEAST_DAYS)[1])) == MOVES
    for few in ((LEAST_DAYS - 1, 0), (LEAST_DAYS, 170)):
        with pytest.raises(NotMeasured, match="too few to move its signals"):
            moves(*few)


# ---------- what it tells apart ----------

def measured(make, inputs, claim="return", count=12, **more):
    return time_shift(inputs, make, {}, claim=claim, start=0, horizon=1, settings=SETTINGS, options=OPTIONS, count=count, **more)


@pytest.fixture(scope="module")
def pattern():
    """A signal that knows a part of the next day, on a fund that also rises after each fall."""
    rng = np.random.default_rng(11)
    values, returns = rng.normal(size=DAYS), rng.normal(0, 0.01, DAYS)
    for day in range(1, DAYS):
        returns[day] += 0.003 * np.sign(values[day - 1]) - 0.004 * np.sign(returns[day - 1])
    return market(returns), values


def test_a_rule_that_lives_by_its_signal_and_one_that_lives_by_prices(pattern):
    inputs, values = pattern
    by_signal, by_price = measured(rule(values, inputs), inputs), measured(rule(values, inputs, prices=0.9), inputs)
    assert by_signal["strength"] > 4 and by_signal["share_better"] == 0 and abs(by_signal["moved_mean"]) < 0.3 * by_signal["own"]
    # nearly all of its money stays when the signal is moved. What little the signal adds is still found, for the strength says how surely and not how much
    assert by_price["own"] > 0.2 and by_price["moved_mean"] > 0.8 * by_price["own"] and by_price["strength"] > 2
    assert (by_signal["moved"], by_signal["failed"], len(by_signal["versions"])) == (12, 0, 12)
    assert by_signal["bars"] == 750 and by_signal["measured_from"] == inputs.market.label(250) and by_signal["measure"] == "annual_edge"
    # the rest stays as it was
    assert by_signal["moved_average_invested"] == pytest.approx(by_signal["average_invested"], abs=0.02)
    assert by_signal["moved_orders_a_year"] == pytest.approx(by_signal["orders_a_year"], rel=0.1)
    found = [v["result"] for v in by_signal["versions"]]
    assert by_signal["strength"] == pytest.approx((by_signal["own"] - np.mean(found)) / np.std(found, ddof=1))


def test_the_own_result_is_the_strategy_from_the_later_day_on(pattern):
    from engine.gates.outlook import development_edge
    inputs, values = pattern
    run = simulate(inputs, ByValue(values), start=250, **OPTIONS)
    found = measured(rule(values, inputs), inputs)
    assert found["own"] == development_edge(run, inputs, starting_cash=50_000, settings=SETTINGS).edge.annual_mean


def test_lower_risk_is_read_by_its_smaller_falling_days():
    rng = np.random.default_rng(5)
    wild = np.repeat(rng.random(DAYS // 20) < 0.3, 20)
    values = np.where(np.roll(wild, -1), -1.0, 1.0)                              # known at the close before
    inputs = market(np.where(wild, 0.03, 0.006) * rng.normal(size=DAYS))
    found = measured(rule(values, inputs), inputs, "lower_risk")
    assert found["measure"] == "downside_reduction" and found["own"] > 0.2 and found["moved_mean"] < 0.05 and found["strength"] > 3
    assert {"annual_edge", "moved_annual_edge"} <= set(found)
    assert "falling days are than its own fixed mix's" in "\n".join(strategy_shift.report({"strategy_id": "str-0001", **found}))


def test_there_is_no_strength_where_it_would_mean_nothing(pattern):
    inputs, values = pattern
    with pytest.raises(NotMeasured, match="its signals do not change what it earns"):
        measured(rule(np.ones(DAYS), inputs), inputs)
    with pytest.raises(NotMeasured, match="a few long stretches"):
        measured(rule(values, inputs), inputs, "falling_markets")
    with pytest.raises(NotMeasured, match="reads no signal"):
        module.longest_horizon([])
    assert module.longest_horizon([{"outcome": {"horizon": 5}}, {"outcome": {"horizon": 20}}, {}]) == 20


def test_a_moved_version_that_breaks_a_rule_is_counted_and_many_of_them_leave_no_strength(pattern):
    inputs, values = pattern

    def breaking(from_day):
        def make(params, change=None):
            if change is not None and change.days >= from_day:
                raise RuleBreach(5, "orders", "made up")
            return rule(values, inputs)(params, change)
        return make

    last = moves(DAYS, count=40)[1][-1]
    found = measured(breaking(last), inputs, count=40)
    assert (found["moved"], found["failed"]) == (39, 1) and "(1 more broke a rule or failed)" in "\n".join(
        strategy_shift.report({"strategy_id": "str-0001", **found}))
    with pytest.raises(NotMeasured, match="the strategy itself breaks a rule of the account: orders"):
        measured(breaking(0), inputs, count=40)
    with pytest.raises(NotMeasured, match="39 of the 40 moved versions broke a rule"):
        measured(breaking(moves(DAYS, count=40)[1][1]), inputs, count=40)


# ---------- the developer's option ----------

def test_the_setting_is_off_and_leaves_no_trace_until_it_is_on():
    plain = check_settings({}, "x")
    assert check_settings({"backtest_time_shift": False}, "x") == plain and "backtest_time_shift" not in plain
    assert check_settings({"backtest_time_shift": True}, "x") == {**plain, "backtest_time_shift": True}
    with pytest.raises(ConfigError, match="backtest_time_shift must be true or false"):
        check_settings({"backtest_time_shift": "yes"}, "x")

    def offered(store, **settings):
        (tool,) = [t for t in tool_definitions("developer", store, {"store": store, "measured_with": {"settings": settings}}) if t.name == "run_research_backtest"]
        return tool

    (before,) = [t for t in tool_definitions("developer", "curated") if t.name == "run_research_backtest"]
    assert offered("curated") == before and "time_shift" not in json.dumps(before.input_schema) + before.description
    assert offered("intraday", backtest_time_shift=True) == offered("intraday")
    on = offered("curated", backtest_time_shift=True)
    assert "time_shift" in on.input_schema["properties"] and on.description == before.description + module.OFFERED


def test_a_backtest_gives_it_when_asked_and_counts_one_trial(inst, monkeypatch):  # noqa: F811
    rid = new_run(inst)
    refused = tools.run_research_backtest(inst, rid, {"code": STRATEGY, "time_shift": True})
    end_run(inst, rid)
    assert refused["status"] == "rejected" and "unknown input field(s): time_shift" in refused["rejection"]["message"] and refused["trials"] == 0

    set_config(inst, "research", backtest_time_shift=True)
    monkeypatch.setattr(strategies, "time_shift", partial(time_shift, count=6))
    monkeypatch.setattr(module, "LEAST_DAYS", 100)
    try:
        rid = new_run(inst)
        plain = tools.run_research_backtest(inst, rid, {"code": STRATEGY})
        doc = tools.run_research_backtest(inst, rid, {"code": STRATEGY, "time_shift": True})
        assert doc["status"] == "ok" and doc["trials"] == plain["trials"] == 1 and "time_shift" not in plain["result"]
        found = doc["result"].pop("time_shift")
        assert {k for k, v in doc["result"].items() if v != plain["result"][k]} <= {"overlap"}
        ctx = open_run(inst, rid)
        (trial,) = [t for t in Ledger(inst.ledger_dir).trials(rid) if t["id"] == doc["trial_id"]]
        assert trial["time_shift_seconds"] > 0 and trial["backtest"]["time_shift"] == found
        # side by side in processes of their own, they are what they are one after another in this one
        inputs, local = account(ctx)
        ids = read_declarations(STRATEGY)[1]
        signals = strategies.values_of(ctx, ids)
        make, declared = changeable(lambda signals: trusted_factory(inputs.market, STRATEGY, signals), signals)

        again = time_shift(inputs, make, declared, claim="return", start=doc["result"]["measured_from"]["bar"], count=6,
                           horizon=module.longest_horizon(map(ctx.ledger.read_signal, ids)), options={k: local[k] for k in OPTIONS},
                           settings=strategies_settings(ctx))
        assert module.section(again) == found and found["moved"] == 6 and "versions" not in found
        assert len(json.dumps(found)) < 2_000
        spec = {"strategy_id": "str-0001", "store": ctx.store, "seen_through": ctx.cap, "development": {"time_shift": found, "full_period": {}}}
        assert _full(ctx, "strategy", "str-0001", spec)["development"] == {"full_period": {}}            # kept for the owner
        end_run(inst, rid)
    finally:
        set_config(inst, "research", backtest_time_shift=False)


def test_a_backtest_stands_whatever_happens_to_it(monkeypatch):
    ctx, prepared = SimpleNamespace(ledger=SimpleNamespace(read_signal=lambda sid: {})), SimpleNamespace(declared={}, start=0, ids=["sig-0001"])

    def section(ids=("sig-0001",), measures=SimpleNamespace(settings=SETTINGS)):
        prepared.ids = list(ids)
        return strategies._time_shift(ctx, prepared, None, None, "return", measures, OPTIONS, 1, None)

    monkeypatch.setattr(strategies, "time_shift", lambda *a, **k: 1 / 0)
    assert section() == {"unavailable": "the time shift could not be worked out (ZeroDivisionError)"}
    assert section(ids=()) == {"unavailable": "it reads no signal, so there is nothing to move"}
    assert section(measures=None) == {"unavailable": "it is measured as the outlook is, and the outlook is unavailable"}


def strategies_settings(ctx):
    from engine.evaluation import evaluation_config
    from engine.gates.settings import in_store
    from engine.tools.universe import store_names
    return in_store(evaluation_config(ctx.inst)[0], store_names(ctx))


# ---------- the owner's command ----------

@pytest.fixture
def owner(world, monkeypatch):  # noqa: F811
    """The made-up instance of the ranking's tests, whose strategies run in this process. Its half year is short, and so are the moves."""
    monkeypatch.setattr(strategies, "sandbox_factory", lambda runner, code, market, signals, **_: trusted_factory(market, code, signals))
    monkeypatch.setattr(world.runner, "config", SimpleNamespace(**vars(world.runner.config), parallel=1))
    monkeypatch.setattr(module, "LEAST_DAYS", 100)
    monkeypatch.setattr(strategy_shift, "time_shift", partial(time_shift, count=8))
    world.signal()
    return world


def test_the_owner_gets_a_report_and_the_ledger_a_line(owner, capsys):
    sid = add(owner, SWITCH)
    for n in (1, 2):
        assert cli.main(["strategies", "shift", "--strategy", sid, "--instance", str(owner.inst.path)]) == 0
        assert len(owner.ledger.time_shifts(sid)) == n
    one, two = owner.ledger.time_shifts(sid)
    assert {k: v for k, v in one.items() if k not in ("seconds", "written")} == {k: v for k, v in two.items() if k not in ("seconds", "written")}
    assert len(one["versions"]) == 8 and one["measured_to"] == SEEN.isoformat() and one["checksum"] == owner.ledger.read_strategy(sid)["checksum"]
    out = capsys.readouterr().out
    assert f"{sid}: strength of its signals' timing {one['strength']:+.1f}" in out and "a lucky fit beats its moved versions too" in out
    assert not list(owner.inst.cache_dir.glob("workingcopy-*")) and owner.ledger.time_shifts("str-0099") == []


def test_no_day_after_the_cap_changes_it(owner):
    sid = add(owner, SWITCH)                                                     # the fixture refuses a copy that reaches further than the cap
    before = strategy_shift.shift(owner.inst, sid)
    frame = bars(max(bars(SEEN)["date"]), closes_of(SEEN))
    from tests.paperkit import HOLDOUT
    later = bars(HOLDOUT, {f: np.r_[c, c[-1] * np.linspace(1.5, 3, len(closes_of(HOLDOUT)[f]) - len(c))] for f, c in closes_of(SEEN).items()})
    assert len(later) > len(frame)
    owner.store(HOLDOUT, later)
    after = strategy_shift.shift(owner.inst, sid)
    assert {k: v for k, v in after.items() if k != "seconds"} == {k: v for k, v in before.items() if k != "seconds"}


def test_what_cannot_be_measured_is_said_and_not_kept(owner, capsys):
    from tests.paperkit import HOLD
    no_signal, other = add(owner), add(owner, SWITCH, claim="steady_growth")
    for sid, why in ((no_signal, "it reads no signal"), (other, "the claim steady_growth rests on")):
        assert cli.main(["strategies", "shift", "--strategy", sid, "--instance", str(owner.inst.path)]) == 1
        assert f"Not measured: {why}" in capsys.readouterr().out and owner.ledger.time_shifts(sid) == []
    five = owner.ledger.write_strategy({"title": "x", "status": "submitted", "store": "intraday", "checksum": "9", "signals": [], "params": {}}, HOLD)[0]["strategy_id"]
    assert cli.main(["strategies", "shift", "--strategy", five, "--instance", str(owner.inst.path)]) == 1
    assert "five-minute strategies are not measured yet" in capsys.readouterr().out


def test_no_tool_and_no_text_for_agents_reads_what_the_owner_keeps():
    root = Path(module.__file__).resolve().parents[2]
    words = re.compile(r"time_shifts|strategy_shift|strategies shift")
    assert not [f for folder in ("engine/tools", "engine/agents", "engine/sandbox", "engine/gates", "templates") for f in (root / folder).rglob("*")
                if f.is_file() and f.suffix in (".py", ".md", ".yaml") and words.search(f.read_text())]
