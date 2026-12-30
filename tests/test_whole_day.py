"""The second comparison of a five-minute strategy: its average holding spread over the whole day (engine/gates/whole_day.py).
Made-up markets with one fund, A, whose moves are written down, no costs and no interest, so that every gain can be worked out by hand."""
import json
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from engine.gates import core, cut_inputs, evaluate
from engine.gates.calibration import known_good
from engine.gates.outlook import development_edge
from engine.gates.settings import for_sessions, resolve_settings
from engine.gates.whole_day import lines, measure
from engine.intraday import session_schedule
from engine.runner import RunnerError
from engine.sandbox.market import FIELDS, MarketData
from engine.sim.accounting import inputs_from_market, simulate
from engine.sim.time_of_day import Sizes, time_of_day
from tests.test_intraday_gates import MORNING, every_other, follows, judge, little, odd_sessions, slots

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = for_sessions(resolve_settings())
UP = 0.001                                  # what A gains in the hours, or in the night, that pay
HOUR = ["open+5", "open+17"]                # filled at 10:00 and at 11:00, the opens of bars 7 and 19


def market(inside=None, night=0.0, first=date(2019, 1, 2), last=date(2019, 12, 31)):
    """A gains `inside(clock)` in each bar and `night` from each close to the next open."""
    clock = session_schedule(first, last)
    since = clock["since_open"]
    gains = np.zeros(len(since)) if inside is None else inside(clock)
    gaps = np.where((since == 1) & (np.arange(len(since)) > 0), night, 0.0)
    close = 50 * np.cumprod((1 + gains) * (1 + gaps))
    raw = {"raw_close": close[:, None], "raw_open": (close / (1 + gains))[:, None]}
    arrays = dict.fromkeys(FIELDS, raw["raw_close"]) | raw | {"open": raw["raw_open"], "dividend": np.zeros((len(close), 1))}
    made = MarketData(clock["key"], True, ["A"], arrays, "disguised", clock={k: clock[k] for k in ("session", "since_open", "to_close")})
    return inputs_from_market(made, costs={"spread_bps": 0.0, "slippage_bps": 0.0}, cash_returns=0.0)


def paying_hour(clock):
    return np.where(slots(clock, 7, 18), (1 + UP) ** (1 / 12) - 1, 0.0)


def beside(inputs, weights, decisions, flat=True):
    """(the two comparisons of a strategy, the sizes of the first)"""
    subject = follows(weights, decisions, flat=flat)
    run = simulate(inputs, subject.make_source({}, inputs.market), starting_cash=1e7, schedule=subject.timing.schedule, placement_bars=1)
    dev = development_edge(run, inputs, starting_cash=1e7, settings=SETTINGS)
    return measure(run, inputs, dev.mix, dev.block, 252), dev.mix.sizes


def test_a_time_of_day_that_pays_shows_over_the_holding_spread_over_the_session():
    """Half the account in A from 10:00 to 11:00 every day. The hour gains 0.1%, so the strategy makes 0.05% a day. Spread over the
    78 bars it holds 0.5 x 12 / 78, which makes 0.0077%. The mix of the same times of day makes what the strategy makes."""
    found, sizes = beside(market(paying_hour, last=date(2019, 6, 28)), lambda session, slot: {"A": 0.5} if slot < 10 else {}, HOUR)
    by_hand = 252 * UP * 0.5 * (1 - 12 / 78)
    assert found["present"]["annual_edge"] == pytest.approx(0, abs=1e-4)
    assert found["session"]["annual_edge"] == pytest.approx(by_hand, rel=2e-3) and by_hand == pytest.approx(0.1066, abs=1e-4)
    assert found["session"]["time_of_day_brought"] == pytest.approx(found["session"]["annual_edge"] - found["present"]["annual_edge"])
    assert "day_and_night" not in found and not sizes.over_night                                    # it holds nothing over night


def test_a_choice_of_days_shows_alike_in_both_when_its_hours_are_average():
    """A rises evenly all day on every other session, and those are the ones it holds A on, in one ordinary hour."""
    def evenly(clock):
        return np.where(odd_sessions(clock), 0.01 / 78, 0.0)

    full_days = market(evenly, last=date(2019, 6, 28))
    found, _ = beside(full_days, lambda session, slot: {"A": 0.5} if session % 2 and slot < 10 else {}, HOUR)
    by_hand = 252 * 0.5 * (0.5 - 0.25) * 0.01 * 12 / 78
    assert found["present"]["annual_edge"] == pytest.approx(by_hand, rel=0.02)
    assert found["session"]["annual_edge"] == pytest.approx(found["present"]["annual_edge"], rel=0.01)
    assert found["session"]["time_of_day_brought"] == pytest.approx(0, abs=5e-4)


def test_a_holding_over_night_shows_over_the_one_spread_over_day_and_night():
    """Half the account in A from the last bar to the end of the second bar, and only the nights gain. Over the 24 hours it holds
    A in 3 bars and the 1,050 minutes of the night, so in one size it is 0.5 x (15 + 1050) / 1440."""
    inputs = market(night=UP, last=date(2019, 6, 28))
    found, sizes = beside(inputs, lambda session, slot: {} if slot < 10 else {"A": 0.5}, ["open+1", "close-2"], flat=False)
    nights = (len(np.unique(inputs.market.clock["session"])) - 1) / len(np.unique(inputs.market.clock["session"]))
    by_hand = 252 * nights * UP * 0.5 * (1 - (15 + 1050) / 1440)
    assert sizes.over_night
    for name in ("present", "session"):                                 # the night is in both as it is
        assert found[name]["annual_edge"] == pytest.approx(0, abs=1e-3)
    assert found["day_and_night"]["annual_edge"] == pytest.approx(by_hand, rel=0.03) and by_hand > 0.03


def test_nothing_held_shows_no_difference():
    found, _ = beside(market(paying_hour, last=date(2019, 3, 29)), lambda session, slot: {}, HOUR)
    nothing = {"annual_edge": 0.0, "t": None, "range_90": None}
    assert found == {"present": nothing, "session": {**nothing, "time_of_day_brought": 0.0}}


def test_short_sessions_have_a_size_of_their_own():
    """A half day has 42 bars, so the same hour is a larger part of it, and its night is longer."""
    inside, carried = np.zeros(len(_table())), np.zeros(len(_table()))
    width = int(len(inside) ** 0.5)
    for length in (78, 42):
        inside[length * width + 7:length * width + 19] = 0.5
        carried[length * width + length] = 0.2
    sizes = Sizes({"A": inside}, {"A": carried})
    held = sizes.spread().as_dict()
    assert {n: set(held[n]["inside"]["A"]) for n in held} == {"78": {0.5 * 12 / 78}, "42": {0.5 * 12 / 42}}
    assert {n: held[n]["carried"]["A"][-1] for n in held} == {"78": 0.2, "42": 0.2}
    assert held["42"]["carried"]["A"][:-1] == [0.5 * 12 / 42] * 41
    held = sizes.spread(night=True).as_dict()
    for n in (78, 42):
        size = (5 * 12 * 0.5 + (1440 - 5 * n) * 0.2) / 1440
        assert held[str(n)]["inside"]["A"] == pytest.approx([size] * n) and held[str(n)]["carried"]["A"] == pytest.approx([size] * n)


def _table():
    return Sizes.from_dict({"78": {"inside": {"A": [0.0] * 78}, "carried": {"A": [0.0] * 78}}}).inside["A"]


# ---------- through the gates, and what the owner reads ----------

def test_the_final_test_uses_the_sizes_of_development_and_no_gate_reads_any_of_it():
    def moves(rng, clock):
        return rng.normal(0, 0.0003, len(clock["key"])) + np.where(odd_sessions(clock) & slots(clock, 13, 24), 0.002, 0.0)

    inputs = little(moves)
    cap = int(np.searchsorted(inputs.market.clock["session"], (date(2020, 1, 1) - date(1970, 1, 1)).days))
    first = len(np.unique(inputs.market.clock["session"][:cap]))

    def smaller(session, slot):                          # in the final test it holds half as much
        held = every_other(session, slot)
        return held if session < first else {f: w / 2 for f, w in held.items()}

    subject = follows(smaller, MORNING)
    result = judge(subject, cut_inputs(inputs, cap), inputs)
    assert result.verdict == "tested" and set(result.whole_day) == {"development", "holdout"}
    run = simulate(inputs, subject.make_source({}, inputs.market), starting_cash=100_000.0, start=cap, schedule=subject.timing.schedule, placement_bars=1)
    frozen = Sizes.from_dict(result.sizes)
    block = result.gates[1]["numbers"]["block_bars"]
    expected = measure(run, inputs, time_of_day(inputs, run, frozen), block, 252)
    assert result.whole_day["holdout"]["session"]["annual_edge"] == pytest.approx(expected["session"]["annual_edge"], abs=1e-12)
    own = measure(run, inputs, time_of_day(inputs, run), block, 252)
    assert abs(own["session"]["annual_edge"] - expected["session"]["annual_edge"]) > 1e-3
    audit = result.gates[1]["numbers"]["edge"]
    assert (result.whole_day["development"]["present"]["annual_edge"], result.whole_day["development"]["present"]["t"]) == (audit["annual_edge"], audit["t"])
    # beside the report and not in it, which is what the gates, the ranking and the evaluator's agent have
    assert "whole_day" not in json.dumps(result.as_dict()) and "time_of_day_brought" not in json.dumps([result.as_dict(), result.figures])


def test_nothing_of_it_is_kept_of_a_final_test_that_the_machine_stops(monkeypatch):
    inputs, measured, real = little(lambda rng, clock: np.zeros(len(clock["key"])), last=date(2019, 12, 31)), [], core.compare

    def stops_in_the_test(*args):                        # right after the comparison with the spread holding
        measured.append(1)
        if len(measured) == 2:
            raise RunnerError("the sandbox did not start within 60 seconds")
        return real(*args)

    monkeypatch.setattr(core, "compare", stops_in_the_test)
    cap = int(np.searchsorted(inputs.market.clock["session"], (date(2019, 10, 1) - date(1970, 1, 1)).days))
    result = judge(follows(every_other, MORNING), cut_inputs(inputs, cap), inputs)
    assert result.verdict == "not_finished" and set(result.whole_day) == {"development"}


def test_the_lines_say_what_the_time_of_day_brought():
    figures = {"annual_edge": 0.08, "t": 2.0, "range_90": [0.0142, 0.1458]}
    period = {"present": {**figures, "annual_edge": 0.01}, "session": {**figures, "time_of_day_brought": 0.07}}
    out = "\n".join(lines({"interval": "5m", "whole_day": {"development": period}}))
    assert "beyond the same funds spread over the session: +8.00% a year (90% range +1.42% to +14.58%, t 2.00)" in out
    assert "So its choice of the time of day brought +7.00% a year against the holding spread over the session, before costs." in out
    assert "day and night" not in out
    period["day_and_night"] = {**figures, "time_of_day_brought": 0.02}
    assert "and +2.00% a year against the holding spread over day and night" in "\n".join(lines({"interval": "5m", "whole_day": {"holdout": period}}))
    assert lines({"interval": "5m"}) == ["Its average holding spread over the whole day: this record has no such comparison."]
    assert lines({"verdict": "tested"}) == []                                        # a daily strategy


def test_a_daily_strategy_has_none_of_it():
    inputs, subject = known_good(1512, seed=3)
    result = evaluate(subject, cut_inputs(inputs, 1008), release_holdout=lambda: inputs, holdout_bars=504, starting_cash=100_000,
                      settings={"stress": {"missed_order_seeds": 2, "resampling_samples": 100}, "evidence": {"samples": 200}},
                      constraints={"long_only": True, "allow_shorting": False, "allow_margin": False, "max_orders_per_week": 20})
    assert result.verdict == "tested" and result.whole_day == {}


def test_no_text_or_tool_of_an_agent_speaks_of_it():
    """Showing it to developers would need a benchmark first (PLAN.md)."""
    seen = [f for folder in ("engine/agents", "engine/tools", "engine/sandbox", "templates/roles") for f in (ROOT / folder).rglob("*")
            if f.suffix in (".py", ".md", ".yaml")]
    assert len(seen) > 40
    for f in seen:
        text = f.read_text()
        assert not [w for w in ("whole_day", "time_of_day_brought", "spread over the session", "spread_over") if w in text], f
