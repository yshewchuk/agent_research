"""What a strategy did, fund by fund: `what_it_did` in the backtest's reply and `did` in check_constraints'. Made-up markets only."""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from engine import tools
from engine.agents.toolserver import tool_definitions
from engine.config import ConfigError
from engine.evaluation import evaluation_config
from engine.gates import default_settings, development_edge
from engine.gates.edge import daily_returns
from engine.gates.jobs import Judge
from engine.gates.settings import for_sessions
from engine.instance import TEMPLATES
from engine.intraday_market import Fund, make_market
from engine.ledger import Ledger
from engine.runs import check_settings, end_run, open_run
from engine.sim.accounting import build_inputs, simulate
from engine.sim.parts import parts_beyond, parts_of
from engine.sim.time_of_day import parts_of_mix, time_of_day
from engine.tools.records import _full
from engine.tools.strategies import account
from engine.tools.what_it_did import COLUMNS, LONG, MOST_ROWS, NOTE, Decisions, did, what_it_did
from tests.stores import set_config
from tests.synth import bars_frame, dividends_frame, splits_frame, trading_days
from tests.test_same_results import FUNDS, daily_market
from tests.test_sim_intraday import make_simple_5m
from tests.test_tools_developer import TREND, inst, new_run, pytestmark as sandboxed  # noqa: F401 - the instance is a fixture

DAILY, SESSIONS = default_settings(), for_sessions(default_settings())


class Drawn:
    """Now and then some funds at random weights."""

    def __init__(self, seed, funds, often=0.3):
        self.rng, self.funds, self.often = np.random.default_rng(seed), list(funds), often

    def decide(self, bar, holdings):
        if self.rng.random() > self.often:
            return None
        weights = self.rng.dirichlet(np.ones(len(self.funds) + 1))
        return {f: float(w) for f, w in zip(self.funds[:self.rng.integers(0, len(self.funds) + 1)], weights)}


class Planned:
    """{bar: decision}, and otherwise leave the holdings alone."""

    def __init__(self, plan):
        self.plan = plan

    def decide(self, bar, holdings):
        return self.plan.get(bar)


def five_minutes(seed):
    funds = {"A": Fund(), "B": Fund(start=20, missing=0.02), "C": Fund(start=200, gap=0.01)}
    bars = make_market(funds, date(2024, 1, 2), date(2024, 3, 28), seed)[0]
    days = sorted(pd.to_datetime(bars.bar_end).dt.date.unique())
    inputs = build_inputs(bars, splits_frame([("A", days[12], 1, 3), ("B", days[30], 7, 2)]),
                          dividends_frame([(f, d, 0.7) for f in funds for d in days[15:45:3]]), cash_returns=0.0002,
                          costs={"spread_bps": 3, "slippage_bps": 1, "commission_per_order": 1})
    return inputs, simulate(inputs, Drawn(seed, funds), starting_cash=50_000, start=100, flat=False,
                            schedule=["open+3", "open+30", "close-4"])


def daily(seed, start=30):
    inputs = daily_market(seed)
    return inputs, simulate(inputs, Drawn(seed, FUNDS), starting_cash=50_000, start=start)


def flat_market(funds, bars, prices=100.0):
    return build_inputs(bars_frame({f: np.full(bars, prices) for f in funds}), cash_returns=0.0)


def by_fund(found):
    return {row[0]: dict(zip(found["columns"], row)) for row in found["rows"]}


# ---------- the parts of the result ----------

@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("market, settings", [(daily, DAILY), (five_minutes, SESSIONS)])
def test_the_parts_add_up_to_each_days_return_and_to_the_edge(market, settings, seed):
    inputs, run = market(seed)
    assert inputs.splits and run.dividends.any() and run.interest.any()
    dev = development_edge(run, inputs, starting_cash=50_000, settings=settings)
    funds, cash = parts_of(inputs, run)
    np.testing.assert_allclose(sum(funds.values()) + cash, daily_returns(run), atol=1e-12)
    beyond, idle = parts_beyond(inputs, run, dev.mix)
    np.testing.assert_allclose(sum(beyond.values()) + idle, dev.edge.returns, atol=1e-12)

    found = what_it_did(run, inputs, dev)
    parts = [row[-1] for row in found["rows"]] + [found["edge_from_cash_interest"]]
    assert sum(parts) == pytest.approx(dev.edge.annual_mean, abs=5e-5 * len(parts))
    rows = by_fund(found)
    assert sum(r["orders"] for r in rows.values()) == len(run.fills)
    before = np.r_[run.starting_cash, run.session_equity[:-1]] if run.interval == "5m" else np.r_[50_000, run.equity[:-1]]
    days = len(before)
    of_day = (np.unique(inputs.market.clock["session"][run.start:], return_inverse=True)[1] if run.interval == "5m"
              else np.arange(days))
    costs = sum(f.cost / before[of_day[f.bar - run.start]] for f in run.fills) / len(dev.edge.returns) * 252
    assert sum(r["yearly_costs"] for r in rows.values()) == pytest.approx(costs, abs=5e-5 * len(rows))
    assert sum(found["share_of_days_by_funds_held_at_once"].values()) == pytest.approx(1, abs=2e-4)


def test_the_gains_of_each_fund_are_its_own():
    """A earns 10% on half the account in two days, B loses, and the mix holds both all the time."""
    prices = {"A": np.r_[np.full(10, 100.0), np.linspace(105, 110, 2), np.full(8, 110.0)], "B": np.r_[np.full(15, 50.0), np.full(5, 40.0)]}
    inputs = build_inputs(bars_frame(prices, opens=prices))
    run = simulate(inputs, Planned({5: {"A": 0.5}, 12: {"B": 1.0}}), starting_cash=10_000)
    funds, cash = parts_of(inputs, run)
    assert not cash.any() and set(funds) == {"A", "B"}
    assert funds["A"][9:11] == pytest.approx([250 / 10_000, 250 / 10_250]) and np.count_nonzero(funds["A"]) == 2
    assert funds["B"][14] == pytest.approx(-210 * 10 / 10_500) and np.count_nonzero(funds["B"]) == 1


def test_a_gap_and_a_bar_count_for_what_the_mix_had_grown_to():
    inputs, run = five_minutes(9)
    mix = time_of_day(inputs, run)
    funds, cash = parts_of_mix(inputs, run, mix)
    np.testing.assert_allclose(sum(funds.values()) + cash, mix.returns, atol=1e-12)
    held = time_of_day(inputs, run, mix.sizes)                                    # the same sizes, fixed before
    assert np.array_equal(held.returns, mix.returns)


# ---------- what is told ----------

def test_spells_days_and_waiting_are_counted_from_the_first_measured_day():
    inputs = flat_market("AB", 40)
    plan = {10: {"A": 0.5}, 12: {}, 14: {"A": 0.5, "B": 0.25}, 20: {"A": 0.5}, 30: {}}        # filled the day after
    run = simulate(inputs, Planned(plan), starting_cash=10_000, start=4)
    found, label = what_it_did(run, inputs, None), inputs.market.label
    rows = by_fund(found)
    assert list(rows) == ["A", "B"] and found["columns"] == list(COLUMNS)
    assert rows["A"] == {"fund": "A", "orders": 4, "days_held": 0.5, "weight": 0.5, "spells": 2, "spell_bars": [5.5, 9, 12.5],
                         "first_day": label(11), "last_day": label(30), "yearly_costs": 0.0, "yearly_edge": None}
    assert (rows["B"]["spells"], rows["B"]["spell_bars"], rows["B"]["days_held"]) == (1, [6, 6, 6], round(6 / 36, 4))
    assert found["first_position"] == {"day": label(11), "bars_after_start": 7}
    assert found["longest_in_cash"] == {"days": 9, "first_day": label(31), "last_day": label(39)}
    assert found["share_of_days_by_funds_held_at_once"] == {"0": 0.5, "1": round(12 / 36, 4), "2": round(6 / 36, 4), "3_or_more": 0.0}
    assert found["most_orders_in_five_days"] == 4 and found["orders_missed"] == {}
    assert found["edge_from_cash_interest"] is None and "looks_like_a_fault" not in found and "sessions_held_overnight" not in found


def test_missed_orders_are_counted_by_their_reason():
    bars = bars_frame({"A": np.full(20, 100.0), "B": np.full(20, 100.0)}, opens={"A": np.r_[np.full(6, 100.0), 110.0, np.full(13, 100.0)]})
    gone = bars[~((bars.ticker == "B") & (bars.date == trading_days(20)[11]))]
    inputs = build_inputs(gone)
    run = simulate(inputs, Planned({5: {"A": 1.0}, 10: {"B": 1.0}}), starting_cash=10_000)
    found = what_it_did(run, inputs, None)
    assert found["orders_missed"] == {"cash": 1, "missing_bar": 1} and "`cash` counts buys cut" in found["note"]


def test_on_five_minute_bars_a_day_is_a_session():
    bars, _, _, clock = make_simple_5m(date(2024, 1, 4), date(2024, 1, 9), {"A": 100.0, "B": 100.0})
    inputs = build_inputs(bars, clock=clock)
    # A from Thursday 10:05 over the weekend to Monday 15:45, B on Monday for ten bars
    run = simulate(inputs, Planned({5: {"A": 0.5}, 161: {"A": 0.5, "B": 0.5}, 171: {"A": 0.5}, 229: {}}), starting_cash=10_000,
                   schedule="every", flat=False)
    found = what_it_did(run, inputs, None)
    rows = by_fund(found)
    assert (rows["A"]["days_held"], rows["A"]["spell_bars"], rows["A"]["last_day"]) == (0.75, [224] * 3, "2024-01-08")
    assert (rows["B"]["days_held"], rows["B"]["spell_bars"], rows["B"]["first_day"]) == (0.25, [10] * 3, "2024-01-08")
    assert found["sessions_held_overnight"] == 2 and found["share_of_days_by_funds_held_at_once"] == {"0": 0.25, "1": 0.5, "2": 0.25, "3_or_more": 0.0}
    assert found["first_position"] == {"day": "2024-01-04 10:10", "bars_after_start": 7}
    assert found["longest_in_cash"] == {"days": 1, "first_day": "2024-01-09", "last_day": "2024-01-09"}
    assert "a bar is five minutes" in found["note"]


def test_funds_held_one_after_another_in_a_session_are_not_held_at_once():
    bars, _, _, clock = make_simple_5m(date(2024, 1, 4), date(2024, 1, 5), {"A": 100.0, "B": 100.0})
    run = simulate(build_inputs(bars, clock=clock), Planned({5: {"A": 0.5}, 20: {}, 40: {"B": 0.5}, 60: {}}), starting_cash=10_000,
                   schedule="every", flat=False)
    found = what_it_did(run, build_inputs(bars, clock=clock), None)
    assert {row["days_held"] for row in by_fund(found).values()} == {0.5}
    assert found["share_of_days_by_funds_held_at_once"] == {"0": 0.5, "1": 0.5, "2": 0.0, "3_or_more": 0.0}
    assert "one fund after another counts as 1" in found["note"]


def test_what_looks_like_a_fault_is_said_in_one_line():
    inputs, end = flat_market("AB", 600), 599

    def said(plan):
        return what_it_did(simulate(inputs, Planned(plan), starting_cash=10_000), inputs, None).get("looks_like_a_fault")

    label = inputs.market.label
    turns = {bar: {"A": 0.5} if bar % 40 == 0 else {} for bar in range(0, 600, 20)}
    assert said(turns) is None
    assert said({}) == "It never held a fund."
    kept = said({**turns, 0: {"A": 0.5, "B": 0.5}, **{b: {"B": 0.5, **t} for b, t in turns.items() if b}})
    assert kept.endswith(f"bought and never sold: B (since {label(1)}).") and "\n" not in kept
    stopped = {bar: d for bar, d in turns.items() if bar <= 300}
    assert f"no order after {label(301)}, {end - 301} days before the end" in said({**stopped, 300: {}})
    late = {bar: d for bar, d in turns.items() if bar >= 200}
    assert "the first position came 201 days after the start" in said(late)
    # a pause no longer than an earlier one, and a fund bought lately, are nothing to speak of
    assert said({0: {"A": 0.5}, 20: {}, 300: {"A": 0.5}, 320: {}}) is None
    assert said({**turns, 599 - LONG: {"A": 0.5, "B": 0.4}, **{b: {"B": 0.4} for b in range(480, 600, 20)}}) is None


def test_of_many_funds_the_largest_have_a_row_and_the_rest_are_summed_up():
    inputs, names = flat_market([f"F{k:02d}" for k in range(12)], 60), [f"F{k:02d}" for k in range(12)]
    run = simulate(inputs, Planned({2: {f: 0.02 + 0.005 * k for k, f in enumerate(names)}, 40: {}}), starting_cash=100_000)
    dev = development_edge(run, inputs, starting_cash=100_000, settings=DAILY)
    found = what_it_did(run, inputs, dev)
    assert [row[0] for row in found["rows"]] == [*names[:-MOST_ROWS:-1], "7 others"] and len(found["rows"]) == MOST_ROWS
    rest = by_fund(found)["7 others"]
    assert rest["orders"] == 14 and rest["yearly_edge"] == 0 and rest["spell_bars"] is None
    assert found["share_of_days_by_funds_held_at_once"]["3_or_more"] == round(38 / 60, 4)


def test_it_is_short_with_four_funds():
    names = ["AAAA", "BBBB", "CCCC", "DDDD"]
    rng = np.random.default_rng(4)
    inputs = build_inputs(bars_frame({f: 90 * np.exp(np.cumsum(rng.normal(0, 0.01, 900))) for f in names}),
                          costs={"spread_bps": 3}, cash_returns=0.0001)
    run = simulate(inputs, Drawn(4, names), starting_cash=50_000)
    found = what_it_did(run, inputs, development_edge(run, inputs, starting_cash=50_000, settings=DAILY))
    assert len(found["rows"]) == 4 and len(json.dumps(found)) < 1_500


def test_each_decline_has_a_row_and_they_add_up_to_the_claims_figures():
    rng = np.random.default_rng(8)
    closes = {f: 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 700))) for f in ("AAA", "BBB")}
    inputs = build_inputs(bars_frame(closes), cash_returns=0.0001)
    run = simulate(inputs, Drawn(8, closes, 0.1), starting_cash=50_000, start=50)
    dev = development_edge(run, inputs, starting_cash=50_000, settings=DAILY)
    judge = Judge("falling_markets", DAILY, "AAA", 50_000)
    claim = judge.measure(run, dev.mix, inputs, dev.block).numbers
    found = what_it_did(run, inputs, dev, judge)["declines"]
    rows = [dict(zip(found["columns"], row)) for row in found["rows"]]
    assert len(rows) == claim["declines"] > 2
    assert sum(r["over_cash"] for r in rows) == pytest.approx(claim["above_cash"], abs=5e-5 * len(rows))
    assert sum(r["over_mix"] for r in rows) == pytest.approx(claim["beyond_mix"], abs=5e-5 * len(rows))
    labels = inputs.market.labels()
    for r in rows:
        first, last = labels.index(r["first_day"]), labels.index(r["last_day"])
        assert r["benchmark_fund"] == pytest.approx(closes["AAA"][last] / closes["AAA"][first - 1] - 1, abs=6e-5) and r["benchmark_fund"] < -0.05
    assert "declines" not in what_it_did(run, inputs, dev)


def test_nothing_in_it_can_make_a_backtest_fail():
    inputs, run = daily(1)
    run.weights = None
    assert what_it_did(run, inputs, None) == {"unavailable": "what the strategy did could not be worked out (TypeError)"}


# ---------- check_constraints ----------

def test_a_permitted_strategy_that_does_nothing_says_so():
    inputs = flat_market("A", 50)

    def told(plan):
        source = Decisions(Planned(plan))
        return did(simulate(inputs, source, starting_cash=10_000, start=5), inputs, source)

    label = inputs.market.label
    assert told({8: {"A": 0.5}, 9: {}, 12: {"A": 0.1}}) == {
        "orders": 3, "first_fill": label(9), "decisions": 45, "decisions_with_a_target": 2}
    idle = told({8: {}, 9: {"A": 0.0}})
    assert (idle["orders"], idle["first_fill"], idle["decisions_with_a_target"]) == (0, None, 0)
    assert "does nothing: no decision gave any fund a weight above 0" in idle["warning"]
    small = told({8: {"A": 0.001}})
    assert small["decisions_with_a_target"] == 1 and "1 of 45 decisions" in small["warning"] and "one whole share" in small["warning"]
    assert "orders missed: missing_bar 1" in _missed_only()["warning"]


def _missed_only():
    bars = bars_frame({"A": np.full(20, 100.0), "B": np.full(20, 100.0)})
    inputs = build_inputs(bars[~((bars.ticker == "B") & (bars.date == trading_days(20)[11]))])
    source = Decisions(Planned({10: {"B": 1.0}}))
    return did(simulate(inputs, source, starting_cash=10_000), inputs, source)


# ---------- the setting ----------

def test_the_setting_is_off_and_leaves_no_trace_until_it_is_on():
    assert "# backtest_details: true" in (TEMPLATES / "config/research.yaml").read_text()
    plain = check_settings({}, "x")
    assert "backtest_details" not in plain and check_settings({"backtest_details": False}, "x") == plain
    assert check_settings({"backtest_details": True}, "x") == {**plain, "backtest_details": True}
    with pytest.raises(ConfigError, match="backtest_details must be true or false"):
        check_settings({"backtest_details": "yes"}, "x")


def test_the_tools_are_described_with_it_only_where_it_is_on():
    for store in ("curated", "intraday"):
        for role in ("finder", "developer", "evaluator"):
            plain, off, on = ({t.name: t.description for t in tool_definitions(role, store, {"store": store, "measured_with": {"settings": s}})}
                              for s in ({}, check_settings({}, "x"), check_settings({"backtest_details": True}, "x")))
            assert plain == off
            changed = {name for name in plain if plain[name] != on[name]}
            assert changed == ({"check_constraints", "run_research_backtest"} if role == "developer" else set())


# ---------- through the tools ----------

def without(result, *names):
    return {k: v for k, v in result.items() if k not in names}


@sandboxed
def test_the_replies_and_the_record_hold_it_and_every_other_figure_stays(inst):              # noqa: F811
    docs = {}
    for on in (False, True):
        set_config(inst, "research", backtest_details=on)
        rid = new_run(inst)
        docs[on] = [tools.check_constraints(inst, rid, {"code": TREND}),
                    tools.run_research_backtest(inst, rid, {"code": TREND, "claim": "falling_markets"})]
        assert all(doc["status"] == "ok" for doc in docs[on]), docs[on]
        if not on:
            end_run(inst, rid)
    set_config(inst, "research", backtest_details=False)              # an open run keeps the setting it started with
    (checked, tested), (plain_check, plain_test) = ([d["result"] for d in docs[on]] for on in (True, False))
    assert "did" not in plain_check and "what_it_did" not in plain_test
    assert without(checked, "did") == plain_check and without(tested, "what_it_did") == plain_test

    found, edge = tested["what_it_did"], tested["outlook"]["edge"]["annual_edge"]
    assert found["note"].startswith(NOTE) and [r[0] for r in found["rows"]] == ["AAA"]
    assert found["rows"][0][1] == tested["full_period"]["orders"] == checked["did"]["orders"]
    assert found["rows"][0][-1] + found["edge_from_cash_interest"] == pytest.approx(edge, abs=1.1e-4)
    assert found["rows"][0][-1] != 0 and len(found["declines"]["rows"]) == tested["outlook"]["figures"]["declines"]["declines"]
    assert checked["did"]["first_fill"] == found["rows"][0][6] == found["first_position"]["day"]

    ledger = Ledger(inst.ledger_dir)
    kept = {t["id"]: t for t in ledger.trials(rid)}
    assert kept[docs[True][0]["trial_id"]]["did"] == checked["did"]
    assert kept[docs[True][1]["trial_id"]]["backtest"]["what_it_did"] == found
    # another agent's view of a submitted strategy leaves it out, as it does the outlook
    sent = tools.submit_strategy(inst, rid, {"code": TREND, "claim": "falling_markets", "title": "t", "description": "d", "rationale": "r"})
    assert sent["status"] == "ok", sent
    spec = ledger.read_strategy(sent["result"]["strategy_id"])
    assert spec["development"]["what_it_did"] == found                # kept for the owner
    card = _full(open_run(inst, rid), "strategy", spec["strategy_id"], spec)
    assert "what_it_did" not in card["development"] and card["development"]["full_period"]
    end_run(inst, rid)


@sandboxed
def test_the_edge_is_the_outlooks_for_every_fund_held(inst):              # noqa: F811
    code = TREND.replace('return {"AAA": params["weight"]} if s.iloc[-1] > s.mean() else {}',
                         'return {"AAA" if s.iloc[-1] > s.mean() else "BBB": params["weight"]}')
    set_config(inst, "research", backtest_details=True)
    rid = new_run(inst)
    set_config(inst, "research", backtest_details=False)
    result = tools.run_research_backtest(inst, rid, {"code": code})["result"]
    ctx = open_run(inst, rid)
    inputs, local = account(ctx)
    assert evaluation_config(inst)[0]["bars_per_year"] == 252 and local["starting_cash"] == 50_000
    rows = by_fund(result["what_it_did"])
    assert set(rows) == {"AAA", "BBB"} and "declines" not in result["what_it_did"]
    assert sum(r["yearly_edge"] for r in rows.values()) + result["what_it_did"]["edge_from_cash_interest"] == pytest.approx(
        result["outlook"]["edge"]["annual_edge"], abs=1.6e-4)
    assert inputs.market.label(len(inputs.market) - 1) == result["last_day"] >= max(r["last_day"] for r in rows.values())
    end_run(inst, rid)
