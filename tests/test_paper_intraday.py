"""Following a five-minute strategy on paper, on a made-up five-minute store: which strategies, the step of one
session at a time, what is written down, waiting, revised data and the owner's page."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from engine import ledger as ledger_module
from engine import paper, paper_page
from engine.config import Instance
from engine.evaluation import EvaluationError
from engine.instance import init_instance
from engine.intraday_market import Fund, make_market, write_market
from engine.ledger import Ledger
from engine.paper_intraday import FiveMinutePaper
from engine.sessions import sessions_between
from engine.sim.schedule import read_schedule
from engine.tools.strategies import code_checksum
from tests import paperkit
from tests.stores import set_config

FIRST, SEEN, TEST_END, LAST = date(2026, 1, 2), date(2026, 1, 30), date(2026, 2, 13), date(2026, 3, 6)
DAYS = sessions_between(date(2026, 2, 17), LAST)             # after the evaluation's last test day
BLOCKS = {"discovery_start": "2026-01-02", "signal_test_start": "2026-01-15", "strategy_test_start": "2026-01-31"}
MARKET = make_market({"FABLE-01": Fund(beta=0.5), "FABLE-02": Fund()}, FIRST, LAST, 4)

# in from the morning to the afternoon, every day
DAILY = '''PARAMS = {"size": 0.5}
DECISIONS = ["open+3", "close-4"]
FLAT = True


def decide(data, state, params):
    return {} if state.shares["FABLE-01"] else {"FABLE-01": params["size"]}
'''
# buys before one close and sells after the next open; every other day it orders at the last bar too, which is filled the
# next morning. It keeps a count of its own.
NIGHTS = '''PARAMS = {"size": 0.8}
DECISIONS = ["open+1", "close-3", "close-0"]
SIGNALS = ["sig-0001"]
CALLS = []


def decide(data, state, params):
    CALLS.append(state.signal("sig-0001").iloc[-1])
    day, asked = divmod(len(CALLS) - 1, 3)
    if asked == 0:
        return {}
    if asked == 1:
        return {"FABLE-02": params["size"]}
    return {"FABLE-02": params["size"], "FABLE-01": 0.1} if day % 2 else None
'''
SIGNAL = '''def signal(data):
    return data.series("FABLE-01") / data.series("FABLE-02")
'''


def approve(world, code=DAILY, verdict="holdout_not_released", seen=SEEN, test_end=TEST_END, fund="FABLE-01", night=0.0, **more) -> str:
    """A submitted strategy of the track with an evaluation that went through gates 1 to 5."""
    names = {}
    exec(compile(code, "<strategy>", "exec"), names)
    signals = names.get("SIGNALS", [])
    for _ in signals:
        world.ledger.write_signal({"title": "made up", "store": "intraday", "seen_through": str(seen),
                                  "outcome": {"kind": "forward_return", "symbol": "FABLE-01", "window": "to_close"}}, SIGNAL)
    world.monkeypatch.setattr(ledger_module, "now_utc", lambda: "2026-02-01T15:00:00Z")
    spec = {"title": "made up", "store": "intraday", "seen_through": str(seen), "params": names["PARAMS"], "signals": signals,
            "status": "submitted", "interval": "5m", "schedule": read_schedule(code).as_dict(), "placement_bars": 1, **more}
    world.monkeypatch.setattr("engine.paper_intraday.sandbox_factory", paper.sandbox_factory)          # the stand-in the kit put there
    spec["checksum"] = code_checksum(code, spec["params"], signals, spec)
    sid = world.ledger.write_strategy(spec, code)[0]["strategy_id"]
    evaluate(world, sid, verdict, test_end, fund, night)
    return sid


def evaluate(world, sid, verdict="holdout_not_released", test_end=TEST_END, fund="FABLE-01", night=0.0):
    tested = verdict == "tested"
    gates = [{"name": name, "passed": True, "checks": [], "numbers": {}}
             for name in ("account_fit", "audit", "stress", "screen", "evidence")]
    gates[1]["numbers"] = {"average_weights": {fund: 0.2}, "edge": {"annual_edge": 0.05, "t": 2.0, "returns": 1500}}
    gates[2]["checks"] = [{"name": "benchmarks", "numbers": {}}]
    gates.append({"name": "holdout", "passed": True if tested else None, "checks": [{"name": "edge_t", "passed": True}] if tested else []})
    inside = [0.0] * 5 + [0.25] * 68 + [0.0] * 5
    world.ledger.write_evaluation({
        "strategy_id": sid, "checksum": world.ledger.read_strategy(sid)["checksum"], "verdict": verdict, "claim": "return",
        "store": "intraday", "holdout_released": tested, "failure_category": None,
        "holdout": {"last_day": str(test_end), "bars": 9},
        "sizes_by_time_of_day": {"78": {"inside": {fund: inside}, "carried": {fund: [0.0] * 77 + [night]}}},
        "thresholds": {"bars_per_year": 252, "edge": {"min_block_bars": 10}, "evidence": {"edge_share": 0.5}},
        "report": {"gates": gates, "verdict": verdict, "holdout_released": tested}})


class World(paperkit.World):
    def __init__(self, folder, monkeypatch):
        self.inst = Instance(init_instance(folder, "research"))
        self.ledger = Ledger(self.inst.ledger_dir)
        self.monkeypatch, self.now = monkeypatch, None
        self.runner = paperkit.in_process(monkeypatch)
        self.store(TEST_END)

    def store(self, last, bars=None):
        five, daily, splits, dividends = MARKET
        five = five if bars is None else bars
        write_market(self.inst, five[five["date"] <= last], daily[daily["date"] <= last], splits, dividends, blocks=BLOCKS)
        set_config(self.inst, "costs", cash_rate_source=None, cash_rate_flat_annual=0.05, spread_bps=2.0, slippage_bps=1.0,
                   commission_per_order=0.0)

    def evening(self, day, bars=None):
        self.store(day, bars)
        self.at(day)
        return self.update()

    def approve(self, code=DAILY, verdict="holdout_not_released", **more) -> str:
        return approve(self, code, verdict, **more)

    def evaluate(self, sid, verdict="holdout_not_released"):
        evaluate(self, sid, verdict)

    def follow(self, sid, day=TEST_END):
        paper.follow(self.inst, sid, "see how it goes", clock=lambda: self.at(day))

    def followed(self, sid, period=1):
        return self.record(f"forward/{sid}/{period:04d}")


@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path / "instance", monkeypatch)


def bars_without(day, fund=None, after=None):
    """The market's bars without those of `day`: all of them, or one fund's, or those after a time."""
    five = MARKET[0]
    gone = five["date"] == day
    if fund:
        gone &= five["ticker"] == fund
    if after:
        gone &= pd.to_datetime(five["bar_end"]).dt.strftime("%H:%M") > after
    assert gone.any()
    return five[~gone].reset_index(drop=True)


def bar_of(day, at, fund="FABLE-01"):
    five = MARKET[0]
    row = five[(five["ticker"] == fund) & (five["date"] == day) & (pd.to_datetime(five["bar_end"]).dt.strftime("%H:%M") == at)]
    assert len(row) == 1
    return row.iloc[0]


def test_a_session_is_recorded_with_its_orders_in_new_york_time(world):
    sid = world.approve()
    world.follow(sid)
    (outcome,) = world.evening(DAYS[0])
    assert outcome.forward and outcome.added == 1 and not outcome.waiting and not outcome.failed, outcome.text
    (day,) = world.followed(sid).days
    # decided when the third bar ended, 09:45; one bar to place it; filled at the open of the bar after, 09:50
    buy, sell = day["fills"]
    assert (buy["decided"][11:], buy["time"][11:]) == ("09:45", "09:50") and (sell["decided"][11:], sell["time"][11:]) == ("15:40", "15:45")
    assert day["day"] == str(DAYS[0]) and day["decision"] == {f"{DAYS[0]} 09:45": {"FABLE-01": 0.5}, f"{DAYS[0]} 15:40": {}}
    assert day["orders"] == {f"{DAYS[0]} 09:45": {"FABLE-01": buy["shares"]}, f"{DAYS[0]} 15:40": {"FABLE-01": -buy["shares"]}}
    assert buy["price"] == pytest.approx(bar_of(DAYS[0], "09:55")["open"] * (1 + buy["cost"] / buy["shares"] / bar_of(DAYS[0], "09:55")["open"]))
    assert not day["shares"] and day["equity"] == pytest.approx(100_000 - buy["shares"] * buy["price"] - sell["shares"] * sell["price"])
    # beside it: the same times of day in development's sizes, buy and hold, cash, and every fill a bar later
    assert set(day["comparisons"]) == {"fair_mix", "spread_over_session", "buy_and_hold", "cash"} and day["comparisons"]["cash"]["equity"] == 100_000
    path = 1 + 0.25 * (bar_of(DAYS[0], "15:40")["close"] / bar_of(DAYS[0], "10:00")["open"] - 1)
    assert day["comparisons"]["fair_mix"]["equity"] == pytest.approx(100_000 * path, rel=2e-4)
    assert [f["time"][11:] for f in day["late"]["fills"]] == ["09:55", "15:50"]
    assert day["in_time"] and day["interval"] == "5m"


def test_steps_one_session_at_a_time_give_the_account_of_one_run(world, tmp_path, monkeypatch):
    codes = (DAILY, NIGHTS)
    sids = [world.approve(code) for code in codes]
    other = World(tmp_path / "other", monkeypatch)
    for w in (world, other):
        if w is other:
            sids = [w.approve(code) for code in codes]
        for sid in sids:
            w.follow(sid)
    for day in DAYS[:6]:
        assert all(o.added == 1 and not o.failed for o in world.evening(day))
    assert [o.added for o in other.evening(DAYS[5])] == [6, 6]
    assert paperkit.timeless(world.files()) == paperkit.timeless(other.files())
    nights = world.followed(sids[1]).days
    assert all(d["shares"].get("FABLE-02") for d in nights) and any(d["interest"] for d in nights)
    assert any(f["decided"][:10] < d["day"] for d in nights for f in d["fills"])         # an order that waited overnight
    assert not any(n["kind"] == "revision" for n in world.followed(sids[1]).notes)
    # only days written before the next open count as recorded in time
    assert [d["in_time"] for d in nights] == [True] * 6
    assert [d["in_time"] for d in other.followed(sids[1]).days] == [False] * 5 + [True]


def test_it_starts_after_the_decision_and_adds_nothing_backwards(world):
    sid = world.approve()
    world.store(LAST)
    world.follow(sid, DAYS[3])
    world.at(DAYS[5])
    world.update()
    assert [d["day"] for d in world.followed(sid).days] == [str(d) for d in DAYS[4:6]]
    before = world.files()
    world.evaluate(sid)                                    # a new evaluation ends the period
    world.evening(DAYS[8])
    assert world.files() == before and "Ended after a new evaluation" in world.page()


@pytest.mark.parametrize("gap", [{}, {"fund": "FABLE-02"}, {"after": "13:00"}])
def test_it_waits_for_the_bars_of_a_day_and_catches_up_in_order(world, gap):
    sid = world.approve()
    world.follow(sid)
    world.evening(DAYS[0])
    (outcome,) = world.evening(DAYS[1], bars_without(DAYS[1], **gap))
    assert outcome.waiting and not outcome.added and not outcome.failed and str(DAYS[1]) in outcome.text
    assert str(DAYS[1]) in world.page() and len(world.followed(sid).days) == 1
    world.store(DAYS[2])
    world.at(DAYS[2])
    (outcome,) = world.update()
    assert outcome.added == 2 and [d["day"] for d in world.followed(sid).days] == [str(d) for d in DAYS[:3]]
    days = world.followed(sid).days
    assert [d["in_time"] for d in days] == [True, False, True] == paper_page.in_time(days).tolist()     # each by its own record


def test_a_day_without_any_bar_stops_the_account_and_is_not_skipped(world):
    sid = world.approve()
    world.follow(sid)
    world.evening(DAYS[0])
    (outcome,) = world.evening(DAYS[3], bars_without(DAYS[1]))
    assert outcome.failed and f"no bar of any fund for the session of {DAYS[1]}" in outcome.text
    assert [d["day"] for d in world.followed(sid).days] == [str(DAYS[0])]


def test_revised_bars_leave_the_record_and_its_orders_as_written(world):
    sid = world.approve(NIGHTS)
    world.follow(sid)
    for day in DAYS[:3]:
        world.evening(day)
    before = world.files()
    old = world.followed(sid).days
    fill = [f for f in old[-1]["fills"] if f["fund"] == "FABLE-02" and f["shares"] > 0][-1]
    five = MARKET[0].copy()
    end = f"{pd.Timestamp(fill['time']) + pd.Timedelta(minutes=5):%Y-%m-%d %H:%M}"
    row = (five["ticker"] == fill["fund"]) & (pd.to_datetime(five["bar_end"]).dt.strftime("%Y-%m-%d %H:%M") == end)
    assert row.sum() == 1
    # the close the order was sized at was wrong too: a new decision would buy another number of shares
    sized = (five["ticker"] == fill["fund"]) & (pd.to_datetime(five["bar_end"]).dt.strftime("%Y-%m-%d %H:%M") == fill["decided"])
    five.loc[sized, ["close", "high"]] *= 1.03
    five.loc[row, "open"] *= 1.01
    five.loc[row, "high"] = five.loc[row, ["open", "high"]].max(axis=1)
    world.evening(DAYS[3], five)
    record = world.followed(sid)
    assert {k: v for k, v in world.files().items() if k in before} == before
    (note,) = [n for n in record.notes if n["kind"] == "revision"]
    assert f"{fill['fund']} open of the bar to {end}" in [c["what"] for c in note["changes"]]
    sold = sum(f["shares"] for f in record.days[3]["fills"] if f["fund"] == "FABLE-02" and f["shares"] < 0)
    assert -sold == old[-1]["shares"]["FABLE-02"]
    # the shares bought stand, at the corrected price: the step is the shares times the difference
    step = record.days[3]["adjustment"]
    assert step == pytest.approx(note["equity"]["corrected"] - note["equity"]["recorded"]) and step != 0
    assert abs(step) == pytest.approx(abs(fill["shares"]) * fill["price"] * 0.01, rel=0.01)


def test_a_revised_open_that_only_the_late_copy_traded_at_is_noted(world):
    sid = world.approve(NIGHTS)
    world.follow(sid)
    for day in DAYS[:3]:
        world.evening(day)
    old = world.followed(sid).days
    own = {(f["fund"], f["time"]) for f in old[-1]["fills"]}
    fill = [f for f in old[-1]["late"]["fills"] if (f["fund"], f["time"]) not in own][-1]
    end = f"{pd.Timestamp(fill['time']) + pd.Timedelta(minutes=5):%Y-%m-%d %H:%M}"
    five = MARKET[0].copy()
    row = (five["ticker"] == fill["fund"]) & (pd.to_datetime(five["bar_end"]).dt.strftime("%Y-%m-%d %H:%M") == end)
    assert row.sum() == 1
    five.loc[row, "open"] *= 1.01
    five.loc[row, "high"] = five.loc[row, ["open", "high"]].max(axis=1)
    world.evening(DAYS[3], five)
    (note,) = [n for n in world.followed(sid).notes if n["kind"] == "revision"]
    assert [c["what"] for c in note["changes"]] == [f"{fill['fund']} open of the bar to {end}"]


def test_a_broken_promise_to_end_flat_stops_it_before_that_session(world):
    code = DAILY.replace('return {} if state.shares["FABLE-01"] else', 'return None if state.shares["FABLE-01"] else')
    sid = world.approve(code)
    world.follow(sid)
    (outcome,) = world.evening(DAYS[0])
    assert outcome.failed and not outcome.added and "forward recording failed" in outcome.text


def test_only_the_return_claim_and_only_by_following(world):
    refused = world.approve(NIGHTS, claim="lower_risk")
    with pytest.raises(EvaluationError, match="covers only the claim `return`"):
        world.follow(refused)
    sid = world.approve(verdict="tested")
    world.follow(sid)
    assert world.evening(DAYS[0])[0].added == 1
    # one with the older verdict `passed` would be on the approved page, with trades to place
    world.evaluate(sid, "passed")
    (outcome,) = [o for o in world.evening(DAYS[1]) if not o.forward]
    assert "can be followed and not approved" in outcome.text


def test_the_page_shows_what_was_done_and_nothing_to_place(world):
    sid = world.approve()
    world.follow(sid)
    for day in DAYS[:2]:
        world.evening(day)
    text = world.page()
    assert "not approved — no trades to place" in text and "Trades for the next open" not in text
    assert f"On paper on {DAYS[1]}, after the fact" in text and "These are not orders to place." in text
    row = next(line for line in text.splitlines() if line.startswith("| FABLE-01 | bought"))
    assert "| 09:45 | 09:50 |" in row
    for name in ("The same funds at the same times of day, without costs", "Cash", "Every fill one bar later", "Buy and hold"):
        assert f"| {name}" in text
    assert "a day's five-minute bars arrive after its close" in text and " buy |" not in text


# ---------- beside its holding spread over the whole day (engine/gates/whole_day.py) ----------

SPREAD = "The same holding spread over the session, without costs"


def growth_of(days, weight, night=0.0) -> list[float]:
    """The equity after each day of a mix that holds `weight` of FABLE-01 from each open to the close and `night` of it to the next
    open, from the lake's own bars."""
    five = MARKET[0]
    equity, out, last = 100_000.0, [], None
    for day in days:
        bars = five[(five["date"] == day) & (five["ticker"] == "FABLE-01")]
        assert len(bars) == 78
        opens, closes = bars["open"].to_numpy(), bars["close"].to_numpy()
        # the account's first session is measured from the close of its first bar
        moves = np.concatenate([closes / opens - 1, opens[1:] / closes[:-1] - 1])[1 if day == days[0] else 0:]
        equity *= np.prod(1 + weight * moves) * (1 if last is None else 1 + night * (opens[0] / last - 1))
        last = closes[-1]
        out.append(equity)
    return out


def test_the_spread_holding_is_worked_out_from_the_sizes_of_the_evaluation(world):
    """A quarter in FABLE-01 in 68 of the 78 bars is 0.25 x 68 / 78 all day."""
    sid = world.approve()
    world.follow(sid)
    for day in DAYS[:3]:
        world.evening(day)
    days = world.followed(sid).days
    by_hand = growth_of(DAYS[:3], 0.25 * 68 / 78)
    found = [d["comparisons"]["spread_over_session"]["equity"] for d in days]
    cash = [d["comparisons"]["cash"]["equity"] / 100_000 for d in days]
    assert found == pytest.approx([e * c for e, c in zip(by_hand, cash)], rel=1e-4)
    assert found != pytest.approx([d["comparisons"]["fair_mix"]["equity"] for d in days], rel=1e-6)
    assert "spread_over_day_and_night" not in days[0]["comparisons"]                 # nothing is carried over night
    row = next(line for line in world.page().splitlines() if line.startswith(f"| {SPREAD}, return"))
    assert row.count(f"{found[-1] / 100_000 - 1:+.2%}") == 2


def test_what_is_held_over_night_is_also_spread_over_day_and_night(world):
    """A quarter in FABLE-01 in 68 of the 78 bars and over the 1,050 minutes of the night is 0.25 x (5 x 68 + 1050) / 1440 all the time."""
    sid = world.approve(night=0.25)
    world.follow(sid)
    for day in DAYS[:3]:
        world.evening(day)
    size = 0.25 * (5 * 68 + 1050) / 1440
    days = world.followed(sid).days
    found = [d["comparisons"]["spread_over_day_and_night"]["equity"] for d in days]
    cash = [d["comparisons"]["cash"]["equity"] / 100_000 for d in days]
    assert found == pytest.approx([e * c for e, c in zip(growth_of(DAYS[:3], size, size), cash)], rel=2e-4)
    row = next(line for line in world.page().splitlines() if line.startswith("| The same holding spread over day and night, without costs, return"))
    assert row.count(f"{found[-1] / 100_000 - 1:+.2%}") == 2


def test_an_account_from_before_gets_it_and_its_recorded_days_stay_as_written(world, tmp_path, monkeypatch):
    """The first two days are recorded as the engine did before this comparison was there."""
    sid = world.approve()
    world.follow(sid)
    now = FiveMinutePaper.comparisons
    monkeypatch.setattr(FiveMinutePaper, "comparisons", lambda self, reinvest: {
        name: equity for name, equity in now(self, reinvest).items() if not name.startswith("spread")})
    for day in DAYS[:2]:
        world.evening(day)
    before, text = world.files(), world.page()
    assert f"| {SPREAD}, return | not recorded | not recorded |" in text and "its next session brings the spread holding" in text
    monkeypatch.setattr(FiveMinutePaper, "comparisons", now)
    world.evening(DAYS[2])
    after = world.files()
    assert {name: after[name] for name in before} == before and len(after) == len(before) + 1
    whole = World(tmp_path / "whole", monkeypatch)                                       # the same account with it from the start
    whole.approve()
    whole.follow(sid)
    whole.evening(DAYS[2])
    (first, _, last), other = world.followed(sid).days, whole.followed(sid).days[-1]
    assert "spread_over_session" not in first["comparisons"]
    assert last["comparisons"]["spread_over_session"] == other["comparisons"]["spread_over_session"]
    made = last["comparisons"]["spread_over_session"]["equity"] / 100_000 - 1
    text = world.page()
    assert f"| {SPREAD}, return | {made:+.2%} | not known |" in text
    assert f"The spread holding was added on {DAYS[2]}." in text and "stay as written" in text
    assert not any(n["kind"] == "revision" for n in world.followed(sid).notes)
