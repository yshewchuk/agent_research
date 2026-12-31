"""A strategy run again with its signals late, together and one by one (engine/tools/time_shift.py): nothing later gets in, a signal that
the strategy rests on is told from one that it can do without, and only the owner and a developer who may ask see it."""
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
        alone = Late(75, days, "b")({"a": values, "b": -values, "g": {"AAA": values}})      # one by itself: the others on time, from the same day on
        np.testing.assert_array_equal(alone["b"], out["b"])
        for column in (alone["a"], alone["g"]["AAA"]):
            assert np.isnan(column[:75]).all() and np.array_equal(column[75:], values[75:])
        later = Late(75, days)({"a": np.where(np.arange(300) < 200, values, 99.0)})["a"]
        np.testing.assert_array_equal(later[:200], out["a"][:200])
    for days in (-1, 76):
        with pytest.raises(ValueError, match="only speak later"):
            Late(75, days)({"a": values})
    with pytest.raises(ValueError, match="no signal c"):
        Late(75, 20, "c")({"a": values})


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
    assert 20 <= days[0] and days[-1] <= 600 and max(np.diff(days)) <= 2 * 29 and days != moves(2400, seed=1)[1]
    assert min(moves(2400, horizon=60)[1]) >= 60
    assert len(set(moves(LEAST_DAYS)[1])) == MOVES
    for few in ((LEAST_DAYS - 1, 0), (LEAST_DAYS, 171)):
        with pytest.raises(NotMeasured, match="too few to move its signals"):
            moves(*few)


# ---------- what it tells apart ----------

def measured(make, inputs, claim="return", count=20, signals=("x",), **more):
    return time_shift(inputs, make, {}, signals=signals, claim=claim, start=0, horizon=1, settings=SETTINGS, options=OPTIONS, count=count, **more)


def by(found) -> dict:
    return {v["late"]: v for v in found["views"]}


@pytest.fixture(scope="module")
def pattern():
    """Signals that know a part of the next day, on a fund that also rises after each fall: `x` and `y` each know something of their
    own, `copy` says nearly what x says, and `idle` nothing."""
    rng = np.random.default_rng(11)
    x, y, idle, returns = rng.normal(size=DAYS), rng.normal(size=DAYS), rng.normal(size=DAYS), rng.normal(0, 0.01, DAYS)
    for day in range(1, DAYS):
        returns[day] += 0.003 * np.sign(x[day - 1]) + 0.003 * np.sign(y[day - 1]) - 0.004 * np.sign(returns[day - 1])
    return market(returns), {"x": x, "y": y, "idle": idle, "copy": x + 0.1 * rng.normal(size=DAYS)}


class ByVotes:
    """Holds AAA in equal parts for each of its signals that is above 0."""

    def __init__(self, signals):
        self.signals = list(signals.values())

    def decide(self, bar, holdings):
        weight = 0.9 * float(np.mean([s[bar] > 0 for s in self.signals]))
        return {"AAA": weight, "BBB": 0.9 - weight}


def votes(signals, *names):
    own = {name: signals[name] for name in names}
    return lambda params, change=None: ByVotes(change(own) if change else own)


def test_a_rule_that_lives_by_its_signal_and_one_that_lives_by_prices(pattern):
    inputs, signals = pattern
    by_signal, by_price = (measured(rule(signals["x"], inputs, prices=p), inputs) for p in (0.0, 0.9))
    (one,), (other,) = by_signal["views"], by_price["views"]
    assert abs(one["left"]) < 0.3 and one["left_range_90"][1] < 0.6 and one["strength"] > 3 and one["share_better"] == 0
    assert by_price["own"] > 0.2 and other["left"] > 0.8
    assert (one["late"], one["versions"], one["failed"], len(one["each"])) == ("all signals", 20, 0, 20)          # with one signal there is one view
    assert by_signal["bars"] == 750 and by_signal["measured_from"] == inputs.market.label(250) and by_signal["measure"] == "annual_edge"
    # the rest stays as it was
    assert one["average_invested"] == pytest.approx(by_signal["average_invested"], abs=0.02)
    assert one["orders_a_year"] == pytest.approx(by_signal["orders_a_year"], rel=0.1)
    results = [v["result"] for v in one["each"]]
    assert one["left"] == pytest.approx(np.mean(results) / by_signal["own"]) and one["range_90"] == pytest.approx(list(np.quantile(results, (0.05, 0.95))))


def test_it_points_at_the_signal_that_does_nothing(pattern):
    inputs, signals = pattern
    found = measured(votes(signals, "x", "idle"), inputs, signals=("x", "idle"))
    views = by(found)
    assert list(views) == ["all signals", "x", "idle"] and views["idle"]["left"] > 0.85 and views["x"]["left"] < 0.4 and views["all signals"]["left"] < 0.4
    assert [[v["days"] for v in view["each"]] for view in found["views"]] == [found["delays"]] * 3              # the same delays, so that they compare
    all_late, x, idle = module.answers(found)
    low, high = views["idle"]["left_range_90"]
    assert idle == (f"Without the timing of idle, the edge is no smaller: {views['idle']['left']:.0%} of it is left "
                    f"(90% of the delayed versions lie between {low:.0%} and {high:.0%}).")
    assert module.answers(measured(rule(signals["x"], inputs, prices=0.9), inputs))[0].startswith("Without the timing of all signals, 9")      # and in the usual words
    assert all_late.startswith("Without the timing of all signals, ") and x.startswith("Without the timing of x, ")


def test_two_that_differ_both_look_needed_and_where_either_is_enough_the_other_steps_in(pattern):
    inputs, signals = pattern
    differ = by(measured(votes(signals, "x", "y"), inputs, signals=("x", "y")))
    assert all(0.2 < differ[name]["left"] < 0.8 and differ[name]["left_range_90"][1] < 1 for name in "xy")

    class Either(ByVotes):
        def decide(self, bar, holdings):                                         # in while either says so: with a copy late, the first is still there
            weight = 0.9 * float(any(s[bar] > 0 for s in self.signals))
            return {"AAA": weight, "BBB": 0.9 - weight}

    own = {"x": signals["x"], "copy": signals["copy"]}
    alike = by(measured(lambda params, change=None: Either(change(own) if change else own), inputs, signals=("x", "copy")))
    assert min(alike["x"]["left"], alike["copy"]["left"]) > alike["all signals"]["left"] + 0.2


def test_more_signals_than_the_limit_are_only_late_together(pattern):
    inputs, signals = pattern
    names = [f"s{k}" for k in range(module.MAX_ALONE + 1)]
    many = {name: signals["x"] for name in names}
    found = measured(votes(many, *names), inputs, signals=names, count=4)
    assert list(by(found)) == ["all signals"] and module.answers(found)[-1] == "It reads 5 signals; each one by itself is only looked at up to 4."


def test_the_own_result_is_the_strategy_from_the_later_day_on(pattern):
    from engine.gates.outlook import development_edge
    inputs, signals = pattern
    run = simulate(inputs, ByValue(signals["x"]), start=250, **OPTIONS)
    found, edge = measured(rule(signals["x"], inputs), inputs, count=2), development_edge(run, inputs, starting_cash=50_000, settings=SETTINGS).edge
    assert (found["own"], found["own_t"]) == (edge.annual_mean, edge.t)


def test_lower_risk_is_read_by_its_smaller_falling_days():
    rng = np.random.default_rng(5)
    wild = np.repeat(rng.random(DAYS // 20) < 0.3, 20)
    values = np.where(np.roll(wild, -1), -1.0, 1.0)                              # known at the close before
    inputs = market(np.where(wild, 0.03, 0.006) * rng.normal(size=DAYS))
    found = measured(rule(values, inputs), inputs, "lower_risk")
    (view,) = found["views"]
    assert found["measure"] == "downside_reduction" and found["own"] > 0.2 and found["own_t"] > 1 and view["left"] < 0.3 and view["strength"] > 3
    lines = "\n".join(strategy_shift.report({"strategy_id": "str-0001", **found}))
    assert "falling days are than its own fixed mix's" in lines and "of what it takes off the falling days is left" in lines and "yearly return beyond the mix" in lines


def test_a_share_of_nothing_is_not_given(pattern):
    inputs, signals = pattern
    for values in (signals["idle"], -signals["x"]):                              # an edge near zero, and one below it
        found = measured(rule(values, inputs), inputs, count=4)
        assert not module.above_zero(found["own"], found["own_t"]) and found["views"][0]["left"] is found["views"][0]["left_range_90"] is None
        (line,) = module.answers(found)
        assert "too near zero or below it, so how much of it is left without a signal's timing means nothing" in line and f"{100 * found['own']:+.1f} points a year" in line
        assert found["views"][0]["range_90"][0] <= found["views"][0]["result"]   # the results themselves are still there
    assert [module.above_zero(*x) for x in ((0.01, 1.0), (0.01, 0.99), (-0.01, 2.0), (0.01, None))] == [True, False, False, False]


def test_a_signal_that_the_rule_does_not_use_changes_nothing(pattern):
    inputs, signals = pattern

    def make(params, change=None):
        return ByValue((change(signals) if change else signals)["x"], inputs.market)

    found = measured(make, inputs, signals=("x", "idle"), count=4)
    assert by(found)["idle"]["strength"] is None and by(found)["idle"]["left"] == 1
    assert module.answers(found)[2] == "Without the timing of idle nothing changes: all of the edge is left in every delayed version."


def test_there_is_no_answer_where_it_would_mean_nothing(pattern):
    inputs, signals = pattern
    with pytest.raises(NotMeasured, match="a few long stretches"):
        measured(rule(signals["x"], inputs), inputs, "falling_markets")
    with pytest.raises(NotMeasured, match="reads no signal"):
        module.longest_horizon([])
    assert module.longest_horizon([{"outcome": {"horizon": 5}}, {"outcome": {"horizon": 20}}, {}]) == 20


def test_a_delayed_version_that_breaks_a_rule_is_counted_and_many_of_them_leave_no_answer(pattern):
    inputs, signals = pattern
    own = {"x": signals["x"], "y": signals["y"]}

    def breaking(from_day, only):
        def make(params, change=None):
            if change.days >= from_day and change.only in only:
                raise RuleBreach(5, "orders", "made up")
            return ByVotes(change(own))
        return make

    days = moves(DAYS)[1]
    found = by(measured(breaking(days[-1], ("x",)), inputs, signals=("x", "y")))
    assert (found["x"]["versions"], found["x"]["failed"], found["y"]["failed"]) == (19, 1, 0)
    found = measured(breaking(days[1], ("x",)), inputs, signals=("x", "y"))
    assert "19 of the 20 delayed versions broke a rule" in by(found)["x"]["unavailable"] and "left" in by(found)["y"]
    assert module.answers(found)[1].startswith("Without the timing of x: not measured, 19 of the 20") and "x late:" not in "\n".join(
        strategy_shift.report({"strategy_id": "str-0001", **found}))
    with pytest.raises(NotMeasured, match="the strategy itself breaks a rule of the account: orders"):
        measured(breaking(0, (None,)), inputs, signals=("x", "y"))


def test_the_reply_leads_with_the_answer_and_never_speaks_of_strength(pattern):
    inputs, signals = pattern
    given = module.section(measured(votes(signals, "x", "idle"), inputs, signals=("x", "idle")))
    assert list(given)[:2] == ["answer", "what_it_does_not_say"] and len(given["answer"]) == 3
    assert given["what_it_does_not_say"] == module.CAVEATS
    assert not re.search("strength|standard dev|t-stat|threshold", json.dumps(given) + module.OFFERED + json.dumps(module.FIELD))
    assert [row["late"] for row in given["delayed"]] == ["all signals", "x", "idle"] and "each" not in given["delayed"][0] and len(json.dumps(given)) < 3_000


def test_the_disclaimer_stands_wherever_it_is_read_and_no_signal_gets_a_verdict(pattern):
    inputs, signals = pattern
    found = measured(votes(signals, "x", "idle"), inputs, signals=("x", "idle"))
    record = {"store": "curated", "measured_with": {"settings": {module.SETTING: True}}}
    (tool,) = [t for t in tool_definitions("developer", "curated", record) if t.name == "run_research_backtest"]
    reply, owners = json.dumps(module.section(found), ensure_ascii=False), "\n".join(strategy_shift.report({"strategy_id": "str-0001", **found}))
    for text in (reply, tool.description, owners):
        assert module.CAVEATS in text
    said = [module.CAVEATS.index(part) for part in ("cannot tell a lucky signal from a real one", "two lucky ones look like two real ones", "whether the edge will last",
                                                    "not how sure the answer is", "the other steps in", "run the strategy without it and compare")]
    assert said == sorted(said)
    for text in (reply, module.OFFERED, json.dumps(module.FIELD), owners):
        assert not re.search("dispensable|need|necessary|useless|earns? its place|redundant", text)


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

        again = time_shift(inputs, make, declared, claim="return", start=doc["result"]["measured_from"]["bar"], count=6, signals=ids,
                           horizon=module.longest_horizon(map(ctx.ledger.read_signal, ids)), options={k: local[k] for k in OPTIONS},
                           settings=strategies_settings(ctx))
        assert module.section(again) == found and [row["versions"] for row in found["delayed"]] == [6]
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
    assert [len(v["each"]) for v in one["views"]] == [8] and one["measured_to"] == SEEN.isoformat() and one["checksum"] == owner.ledger.read_strategy(sid)["checksum"]
    out = capsys.readouterr().out
    assert f"{sid}: how much is left when its signals are read late." in out and "all signals late: " in out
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
