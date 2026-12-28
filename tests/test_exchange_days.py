"""`data.next_session`: the coming sessions as the exchange's rules give them, and nothing that was not known ahead."""
from __future__ import annotations

from datetime import date, timedelta

import exchange_calendars as xc
import numpy as np
import pandas as pd
import pytest

from engine import tools
from engine.lookahead import run_lookahead_test
from engine.runner import JobData, Limits, Runner, RunnerConfig
from engine.runs import end_run, start_run
from engine.sandbox import exchange_days, lockdown
from engine.sandbox.market import FIELDS, MarketData
from engine.storage import open_storage
from tests.agentkit import make_instance
from tests.synth import two_fund_market

needs_sandbox = pytest.mark.skipif(not lockdown.support()["ok"], reason="runner isolation is not available here")

# closed at short notice, or for a reason that is no rule: these are sessions as far as anyone knew before
UNFORESEEN = {"1985-09-27", "1994-04-27", "2001-09-11", "2001-09-12", "2001-09-13", "2001-09-14", "2004-06-11", "2007-01-02",
              "2012-10-29", "2012-10-30", "2018-12-05", "2025-01-09"}
NO_RULE = {"1997-12-26", "1999-12-31", "2003-12-26"}                    # early closes


def number(day) -> int:
    return (pd.Timestamp(day) - pd.Timestamp(1970, 1, 1)).days


def market(days, clock=None, keys=None) -> MarketData:
    days = np.asarray(days, dtype=np.int64)
    arrays = {f: np.ones((len(days), 1)) for f in FIELDS}
    return MarketData(days if keys is None else keys, True, ["AAA"], arrays, clock=clock)


def test_the_first_session_of_a_year_follows_a_holiday_whatever_day_the_new_year_begins_on():
    firsts = {}
    for year in range(1981, 2028):
        row = exchange_days._year(year)[0]
        day = pd.Timestamp(1970, 1, 1) + pd.Timedelta(days=int(row[0]))
        firsts[year] = (str(day.date()), bool(row[5]))
        # a New Year's Day on a Saturday closes no weekday, and the first session is an ordinary Monday
        assert bool(row[5]) == (pd.Timestamp(year, 1, 1).weekday() != 5), firsts[year]
    assert firsts[2024] == ("2024-01-02", True) and firsts[2022] == ("2022-01-03", False)


def test_the_rules_give_the_sessions_and_early_closes_of_the_engines_calendar():
    calendar = xc.get_calendar("XNYS", start="1981-01-01", end="2027-12-31")
    rows = np.concatenate([exchange_days._year(year) for year in range(1981, 2028)])
    names = rows[:, 0].astype("datetime64[D]").astype(str)
    theirs = set(calendar.sessions.strftime("%Y-%m-%d"))
    assert set(names) - theirs == UNFORESEEN and not theirs - set(names)
    short = set(calendar.early_closes.strftime("%Y-%m-%d"))
    assert short - set(names[rows[:, 6] == 1]) == NO_RULE and set(names[rows[:, 6] == 1]) <= short


def test_what_is_said_of_the_next_sessions():
    sessions = xc.get_calendar("XNYS", start="2021-11-01", end="2022-03-31").sessions
    d = market([number(s) for s in sessions]).view()
    t = d.next_session()
    assert t.index.equals(d.days) and list(t.columns) == list(exchange_days.COLUMNS)
    thursday = {"weekday": 4, "day": 26, "month": 11, "left_in_month": 2, "after_holiday": True, "short": True}
    assert t.loc["2021-11-24"].to_dict() == thursday                    # the day after Thanksgiving
    assert d.next_session(2).loc["2021-11-23"].to_dict() == thursday
    for k in (1, 3, 40):
        t = d.next_session(k).iloc[:-k]
        ahead = sessions[k:]
        assert t["weekday"].tolist() == list(ahead.day_of_week) and t["day"].tolist() == list(ahead.day) and t["month"].tolist() == list(ahead.month)
    first = d.next_session(1)
    assert (first["left_in_month"] == 0).sum() == 5                     # the last session of each month
    assert not first.loc["2021-12-30", "after_holiday"] and first.loc["2021-12-30", "day"] == 31    # no day off for a Saturday 1 January
    assert d.next_session(1, bars=3).equals(first.iloc[-3:])
    # the last bars know the sessions after the data too
    assert [int(d.next_session(k).iloc[-1]["day"]) for k in (1, 2, 11)] == [1, 4, 18] and d.next_session(11).iloc[-1]["after_holiday"]


def test_a_session_cancelled_at_short_notice_is_not_known_before():
    sessions = [number(s) for s in xc.get_calendar("XNYS", start="2001-08-01", end="2001-10-31").sessions]
    whole = market(sessions).view()
    t = whole.next_session(1)
    assert t.loc["2001-09-10", "day"] == 11 and t.loc["2001-09-17", "day"] == 18
    assert whole.next_session(5).loc["2001-09-10", "day"] == 17
    assert not whole.next_session(5).loc["2001-09-10", "after_holiday"]
    # what a bar is told does not depend on the bars after it, nor on which days have bars at all
    for k in (1, 4, 60):
        full = whole.next_session(k)
        for stop in (1, 20, len(sessions) - 1):
            assert market(sessions[:stop]).view().next_session(k).equals(full.iloc[:stop])
            assert whole._m.view(stop - 1).next_session(k).equals(full.iloc[:stop])
        assert market(sessions[::3]).view().next_session(k).equals(full.iloc[::3])


def test_every_bar_of_a_session_knows_the_same():
    days = [number(date(2024, 7, 1) + timedelta(n)) for n in range(3)]
    session = np.repeat(days, [78, 78, 42])
    place = np.concatenate([np.arange(1, n + 1) for n in (78, 78, 42)])
    clock = {"session": session, "since_open": place, "to_close": np.repeat([78, 78, 42], [78, 78, 42]) - place}
    d = market(session, clock, session * 1440 + 570 + 5 * place).view()
    t = d.next_session()
    assert t.index.equals(d.days) and t["day"].tolist() == [2] * 78 + [3] * 78 + [5] * 42
    assert t["short"].tolist() == [False] * 78 + [True] * 78 + [False] * 42 and t["after_holiday"].iloc[-1]


def test_what_cannot_be_said_is_refused():
    d = market([number("2024-07-01")]).view()
    for k in (0, -1, 61, 1.5, True):
        with pytest.raises(ValueError, match="k must be a whole number from 1"):
            d.next_session(k)
    with pytest.raises(ValueError, match="kept from 1981 on, and these bars start in 1980"):
        market([number("1980-07-01")]).view().next_session()
    hidden = MarketData(np.arange(100, 110), False, ["AAA"], {f: np.ones((10, 1)) for f in FIELDS}, store_kind="disguised")
    with pytest.raises(ValueError, match="the days of this store are numbers"):
        hidden.view().next_session()


@needs_sandbox
def test_a_signal_may_read_it_and_the_look_ahead_test_passes(tmp_path):
    runner = Runner(RunnerConfig(jobs_dir=tmp_path / "jobs", limits=Limits(wall_seconds=30)))
    data = JobData.from_frames(*two_fund_market(300), "real")
    code = "def signal(data):\n    t = data.next_session(3)\n    return (t['left_in_month'] - t['weekday'] + t['after_holiday']).astype(float)\n"
    test = run_lookahead_test(runner, code, data)
    assert test.passed and np.isfinite(test.full.arrays["signal"]).all()


def test_it_is_offered_where_days_are_dates():
    from types import SimpleNamespace

    from engine.tools.universe import DATA_INTERFACE, NEXT_SESSION, _data_interface

    for calendar in (True, False):
        offered = _data_interface(SimpleNamespace(market=SimpleNamespace(calendar=calendar)))
        assert offered == {**DATA_INTERFACE, **(NEXT_SESSION if calendar else {})}
    assert all(name in NEXT_SESSION["next_session(k=1, bars=None)"] for name in exchange_days.COLUMNS)


@needs_sandbox
def test_a_disguised_store_neither_offers_nor_gives_it(tmp_path):
    inst = make_instance(tmp_path / "inst")
    run = start_run(inst, open_storage(inst), "finder", "disguised")["id"]
    try:
        assert "next_session" not in str(tools.list_universe(inst, run))
        reply = tools.explore(inst, run, {"code": "def explore(data):\n    return data.next_session().describe()\n"})
        assert reply["status"] == "error" and "the days of this store are numbers" in reply["error"]["message"]
    finally:
        end_run(inst, run)
