"""The time shift on five-minute bars (engine/tools/time_shift.py): a signal speaks whole sessions late, at the same time of day, and nothing later gets in."""
import json
import math
import re
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from engine.agents.toolserver import tool_definitions
from engine.gates import default_settings
from engine.gates.settings import for_sessions
from engine.intraday import session_schedule
from engine.ranking import strategy_shift
from engine.sim.accounting import build_inputs, simulate
from engine.sim.schedule import parse_schedule
from engine.tools import intraday
from engine.tools import time_shift as module
from engine.tools.time_shift import LEAST_DAYS, Late, NotMeasured, longest_horizon, moves, sessions_before
from tests.study_time_shift_sessions import KINDS, OPTIONS, Votes, market, shifted

CLOCK = session_schedule(date(2023, 5, 1), date(2024, 8, 30))                    # half days on 3 July, 24 November and 3 July again
SESSION, PLACE, BARS = np.unique(CLOCK["session"], return_inverse=True)[1], CLOCK["since_open"], len(CLOCK["key"])
SHORT = np.flatnonzero(np.bincount(SESSION) == 42)


def opening(session: int) -> int:
    return int(np.flatnonzero(SESSION == session)[0])


# ---------- where a late value comes from ----------

def test_a_late_value_is_one_of_an_earlier_session_at_the_same_time_of_day():
    assert len(SHORT) == 3
    first, bar = opening(90), np.arange(BARS, dtype=float)                       # each value is the number of its own bar
    for days in (1, 20, 43, 90):
        out = Late(first, days)({"x": bar, "minus": -bar}, CLOCK)
        assert np.isnan(out["x"][:first]).all()
        spoken = np.flatnonzero(np.isfinite(out["x"]))
        came = out["x"][spoken].astype(int)
        ago = SESSION[spoken] - SESSION[came]
        assert (PLACE[came] == PLACE[spoken]).all() and ((CLOCK["key"][spoken] - CLOCK["key"][came]) % 1440 == 0).all()
        assert (ago >= days).all() and (np.isin(SESSION[spoken] - days, SHORT) & (PLACE[spoken] > 42) == (ago > days)).all()
        np.testing.assert_array_equal(out["minus"], -out["x"])
        # a day on which the earlier session closed at 13:00: the afternoon has the afternoon of the session before that
        if (reads := SHORT[SHORT + days > 90] + days).size:
            day = opening(int(reads[0]))
            assert out["x"][day + 41] == opening(reads[0] - days) + 41 and out["x"][day + 42] == opening(reads[0] - days - 1) + 42
        # what the strategy's own signal lacks, as where a bar is missing, is lacking when it is late too, and nothing else is put there
        gaps = np.random.default_rng(days).random(BARS) < 0.1
        late = Late(first, days)({"x": np.where(gaps, np.nan, bar)}, CLOCK)["x"]
        np.testing.assert_array_equal(late[spoken], np.where(gaps[came], np.nan, came))
    before = sessions_before(CLOCK, 90)
    assert (before[:first] == -1).all() and (before[first:] < np.arange(BARS)[first:]).all()


def test_a_ranked_group_one_signal_alone_and_the_own_version():
    first, values = opening(100), np.random.default_rng(0).normal(size=BARS)
    late = Late(first, 30)({"x": values}, CLOCK)["x"]
    np.testing.assert_array_equal(Late(first, 30)({"g": {"AAA": values, "BBB": -values}}, CLOCK)["g"]["BBB"], -late)
    alone = Late(first, 30, "x")({"x": values, "y": values}, CLOCK)
    np.testing.assert_array_equal(alone["x"], late)
    own = np.where(np.arange(BARS) < first, np.nan, values)
    for on_time in (alone["y"], Late(first, 0)({"x": values}, CLOCK)["x"], Late(first, 0)({"x": values})["x"]):
        np.testing.assert_array_equal(on_time, own)
    with pytest.raises(ValueError, match="only speak later"):
        Late(first, 101)({"x": values}, CLOCK)


def test_no_later_value_changes_an_earlier_one():
    first, cut = opening(80), opening(200) + 30
    values = np.random.default_rng(1).normal(size=BARS)
    for days in (0, 20, 80):
        one, other = (Late(first, days)({"x": v}, CLOCK)["x"] for v in (values, np.where(np.arange(BARS) < cut, values, 99.0)))
        np.testing.assert_array_equal(one[:cut], other[:cut])


# ---------- prices without any pattern ----------

def test_late_signals_earn_nothing_on_prices_without_a_pattern():
    """Rules that are in while the price is high in the last weeks, or since the first day. Moved round as a single signal is in the ranking's shuffle, they
    act on values made of the prices to come, and earn by that. Moved by whole sessions they earn nothing."""
    clock = session_schedule(date(2019, 1, 1), date(2022, 3, 31))
    bars, days = len(clock["key"]), len(np.unique(clock["session"]))
    left_out, delays = moves(days)
    first = int(np.flatnonzero(clock["since_open"] == 1)[left_out])
    rng, late, round_ = np.random.default_rng(7), [], []
    for _ in range(80):
        returns = rng.normal(0, 0.001, bars)
        price = np.cumsum(returns)
        for average in (pd.Series(price).rolling(40 * 78, min_periods=1).mean(), pd.Series(price).expanding().mean()):
            values = price - average.to_numpy()

            def earned(moved, since):
                return float(((moved > 0)[since:-1] * returns[since + 1:]).mean())

            late.append(np.mean([earned(Late(first, k)({"x": values}, clock)["x"], first) for k in delays[::4]]))
            round_.append(np.mean([earned(np.roll(values, bars - 78 * k), 0) for k in delays[::4]]))

    def t(x):
        each = np.mean(np.reshape(x, (-1, 2)), axis=1)                        # the two signals of a path share its prices
        return each.mean() / each.std(ddof=1) * math.sqrt(len(each))

    assert t(round_) > 5 and abs(t(late)) < 2.5, (t(round_), t(late))


def test_no_late_version_trades_on_a_later_price():
    first, last = date(2022, 9, 1), date(2023, 12, 29)
    inputs, signals = market(5, ("each_bar",), 0.001, first=first, last=last)
    clock, bars = inputs.market.clock, len(inputs.market)
    cut, since = int(np.flatnonzero(clock["since_open"] == 1)[200]) + 20, int(np.flatnonzero(clock["since_open"] == 1)[90])
    price = np.array(inputs.market.column("AAA", "raw_close"))
    other = np.where(np.arange(bars) < cut, price, price * np.linspace(1, 3, bars))
    worlds = []
    for close in (price, other):
        frame = pd.DataFrame({"ticker": "AAA", "date": inputs.market.keys, "open": close, "high": close, "low": close, "close": close, "volume": 1e6, "vwap": close})
        worlds.append((build_inputs(frame, clock={"key": inputs.market.keys, **clock}), close - pd.Series(close).expanding().mean().to_numpy()))
    for days in (0, 20, 90):
        accounts = [simulate(made, Votes(Late(since, days)({"x": values}, clock), clock), start=since, **OPTIONS).weights.iloc[:cut - since - 1] for made, values in worlds]
        assert accounts[0].to_numpy().any()
        pd.testing.assert_frame_equal(*accounts, check_exact=True)


# ---------- the whole measure ----------

@pytest.fixture(scope="module")
def pair():
    """A strategy on 1,000 sessions that reads a useful signal and one that says nothing."""
    inputs, signals = market(1001, KINDS["pair_each_bar"], 0.002, first=date(2018, 1, 2), last=date(2021, 12, 21))
    return inputs, signals, shifted(inputs, signals, count=15)


def test_it_shows_the_signal_that_does_nothing_and_counts_sessions(pair):
    inputs, signals, found = pair
    views = {v["late"]: v for v in found["views"]}
    assert list(views) == ["all signals", "each_bar", "idle"] and views["idle"]["left"] > 0.8 and max(views[n]["left"] for n in ("all signals", "each_bar")) < 0.35
    opens = np.flatnonzero(inputs.market.clock["since_open"] == 1)
    assert found["sessions"] == len(opens) - len(opens) // 4 and "bars" not in found and found["interval"] == "5m"
    assert found["measured_from"] == inputs.market.session_label(opens[len(opens) // 4]) and found["measured_to"] == "2021-12-21"
    assert found["delays"] == moves(len(opens), 1, 15)[1] and 20 <= min(found["delays"]) and max(found["delays"]) <= len(opens) // 4
    assert found["orders_a_year"] == pytest.approx(simulated(inputs, signals, int(opens[len(opens) // 4])), rel=1e-6)


def simulated(inputs, signals, first):
    run = simulate(inputs, Votes(signals, inputs.market.clock), start=first, **OPTIONS)
    return len(run.fills) / len(run.session_equity) * 252


def test_a_strategy_that_only_goes_by_the_time_of_day_loses_nothing():
    """Moved by bars, the signal would speak in the afternoon as it does in the morning. By sessions it stays what it is, and so does the account."""
    inputs, _ = market(3, (), 0.0, first=date(2018, 1, 2), last=date(2021, 12, 21))
    morning = np.where(inputs.market.clock["since_open"] < 40, 1.0, -1.0)
    found = shifted(inputs, {"morning": morning}, count=15)
    (view,) = found["views"]
    assert len({round(v["result"], 12) for v in view["each"]} | {round(found["own"], 12)}) == 1 and view["orders_a_year"] == found["orders_a_year"] > 250


class Leaves:
    """Buys at 10:00 on sessions whose `enter` is above 0, and sells before the close only where `leave` says so. It promises to end each session flat."""

    def __init__(self, signals: dict, clock: dict):
        self.signals, self.place, self.to_close = signals, clock["since_open"], clock["to_close"]

    def decide(self, bar, holdings):
        if self.to_close[bar] == 2:
            return {} if self.signals["leave"][bar] > 0 else None
        return {"AAA": 0.9} if self.place[bar] == 6 and self.signals["enter"][bar] > 0 else None


def test_a_version_that_no_longer_ends_flat_is_counted_as_failed():
    inputs, _ = market(4, (), 0.0, first=date(2018, 1, 2), last=date(2021, 3, 31))
    clock = inputs.market.clock
    session = np.unique(clock["session"], return_inverse=True)[1]
    days, count = session[-1] + 1, 17
    left_out, delays = moves(days, 1, count)

    def found(enter, leave):
        signals = {"enter": enter[session], "leave": leave[session]}
        make = lambda params, change=None: Leaves(change(signals) if change else signals, clock)      # noqa: E731
        return module.time_shift(inputs, make, {}, signals=list(signals), claim="return", start=0, horizon=1, settings=for_sessions(default_settings()),
                                 options=OPTIONS, count=count)

    # one session in the part that is left out keeps what it bought, had it bought anything: only the two longest delays bring its exit into the measured years
    enter, leave = np.ones(days), np.ones(days)
    leave[left_out - delays[-2]] = -1
    views = {v["late"]: v for v in found(enter, leave)["views"]}
    assert {name: (v["versions"], v["failed"]) for name, v in views.items()} == {"all signals": (15, 2), "enter": (17, 0), "leave": (15, 2)}
    assert [v["days"] for v in views["leave"]["each"]] == delays[:-2] and "left" in views["leave"]
    # an exit that belongs to its entry: late together they still fit, and one of them late by itself leaves something overnight each time
    enter = np.random.default_rng(0).normal(size=days)
    views = {v["late"]: v for v in found(enter, enter)["views"]}
    assert (views["all signals"]["versions"], views["all signals"]["failed"]) == (17, 0)
    for name in ("enter", "leave"):
        assert views[name]["unavailable"] == "17 of the 17 delayed versions broke a rule of the account or failed"
    leave[-5] = -1
    with pytest.raises(NotMeasured, match="the strategy itself breaks a rule of the account: flat"):
        found(np.ones(days), leave)


def test_measured_days_are_whole_sessions_from_the_first_that_begins_after_the_start(pair):
    inputs, signals, _ = pair
    opens = np.flatnonzero(inputs.market.clock["since_open"] == 1)

    def begun(start):
        make = lambda params, change=None: Votes(change(signals) if change else signals, inputs.market.clock)      # noqa: E731
        return module.time_shift(inputs, make, {}, signals=["each_bar"], claim="return", start=start, horizon=1, settings=for_sessions(default_settings()), options=OPTIONS, count=2)

    at_open, inside = begun(int(opens[1])), begun(int(opens[0]) + 30)
    assert at_open == inside and at_open["sessions"] == (len(opens) - 1) - (len(opens) - 1) // 4
    with pytest.raises(NotMeasured, match=f"it has {LEAST_DAYS - 1} measured sessions, too few"):
        begun(int(opens[len(opens) - LEAST_DAYS + 1]))


def test_a_horizon_counts_in_sessions():
    cards = [{"outcome": {"window": "bars", "horizon": h}} for h in (6, 78)] + [{"outcome": {"window": "overnight"}}]
    assert longest_horizon(cards, "5m") == 1 and longest_horizon(cards) == 78
    with pytest.raises(NotMeasured, match="reads no signal"):
        longest_horizon([], "5m")


# ---------- what is said ----------

def test_the_texts_count_in_sessions_carry_the_disclaimer_and_give_no_verdict(pair):
    _, _, found = pair
    given = module.section(found)
    record = {"store": "intraday", "measured_with": {"settings": {module.SETTING: True}}}
    (tool,) = [t for t in tool_definitions("developer", "intraday", record) if t.name == "run_research_backtest"]
    owners = "\n".join(strategy_shift.report({"strategy_id": "str-0001", **found}))
    for text in (json.dumps(given), tool.description, owners):
        assert module.CAVEATS in text
    for text in (json.dumps(given), module.SESSIONS_OFFERED, owners):
        assert "sessions" in text and "same time of day" in text and not re.search(r"\bdays\b", text)
        assert not re.search("dispensable|need|necessary|useless|earns? its place|redundant|strength|t-stat|threshold", text)
    assert given["note"].startswith(f"The declared values were run again 15 times for each row with the signals named in `late` {min(found['delays'])} to {max(found['delays'])} sessions late")
    assert given["sessions"] == found["sessions"] and len(module.SESSIONS_OFFERED) < 1.1 * len(module.OFFERED)
    daily = {k: v for k, v in module.section({**{k: v for k, v in found.items() if k not in ("interval", "sessions")}, "bars": 750}).items() if k not in ("note", "bars")}
    assert daily == {k: v for k, v in given.items() if k not in ("note", "sessions")}               # the same reply, but for what a day is


def test_a_schedule_that_asks_too_often_gets_no_answer(monkeypatch):
    inputs, _ = market(2, (), 0.0, first=date(2019, 1, 1), last=date(2019, 12, 31))
    prepared = SimpleNamespace(ids=["a", "b"], start=0, schedule=parse_schedule("every"), measured={"sessions": 252})
    monkeypatch.setattr(intraday, "_time_shift", lambda *a: "measured")
    assert intraday._late(None, prepared, inputs, None, {}, {}, 1, None) == {
        "unavailable": f"its 61 simulations would ask for up to {61 * len(inputs.market)} scheduled decisions, above the limit of 1000000: up to 65 times a session fit"}
    prepared.schedule = parse_schedule(["open+6", "close-2"])
    assert intraday._late(None, prepared, inputs, None, {}, {}, 1, None) == "measured"
