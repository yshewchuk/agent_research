"""The outcome menu and the baseline predictors, against numbers worked by hand."""
import math

import numpy as np
import pytest

from engine.outcomes import (OUTCOME_KINDS, OutcomeSpec, baseline_values, forward_return, forward_volatility,
                             forward_volume, outcome_menu, outcome_values, parse_outcome, trailing_return,
                             trailing_volatility, trailing_volume_ratio)
from engine.sandbox import build_market
from tests.synth import bars_frame, day_labels, dividends_frame, splits_frame

NAN = float("nan")
ANNUAL = math.sqrt(252)


def test_forward_return_is_next_open_to_the_open_h_bars_later():
    o = np.array([10.0, 11.0, 12.0, 15.0, 18.0, 9.0])
    # h = 2: bar 0 -> o[3] / o[1] - 1, bar 1 -> o[4] / o[2] - 1, bar 2 -> o[5] / o[3] - 1, then no outcome
    np.testing.assert_allclose(forward_return(o, 2), [15 / 11 - 1, 18 / 12 - 1, 9 / 15 - 1, NAN, NAN, NAN])
    np.testing.assert_allclose(forward_return(o, 1), [12 / 11 - 1, 15 / 12 - 1, 18 / 15 - 1, 9 / 18 - 1, NAN, NAN])
    assert np.isnan(forward_return(o, 5)).all() and np.isnan(forward_return(o, 20)).all()


def test_forward_volatility_is_annualised_and_uses_the_absolute_return_for_one_bar():
    c = np.array([100.0, 110.0, 99.0, 108.9, 108.9])
    r = [math.log(110 / 100), math.log(99 / 110), math.log(108.9 / 99), 0.0]      # r[1] .. r[4]
    np.testing.assert_allclose(forward_volatility(c, 1), [abs(x) * ANNUAL for x in r] + [NAN], atol=1e-15)

    def sd(xs):
        m = sum(xs) / len(xs)
        return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    np.testing.assert_allclose(forward_volatility(c, 3), [sd(r[0:3]) * ANNUAL, sd(r[1:4]) * ANNUAL, NAN, NAN, NAN])
    np.testing.assert_allclose(forward_volatility(c, 2)[:3], [sd(r[0:2]) * ANNUAL, sd(r[1:3]) * ANNUAL, sd(r[2:4]) * ANNUAL])


def test_forward_volume_is_relative_to_the_trailing_twenty_bars():
    v = np.arange(1.0, 31.0)                       # 1 .. 30
    out = forward_volume(v, 3)
    assert np.isnan(out[:19]).all()                # no full trailing window yet
    assert out[19] == pytest.approx(((21 + 22 + 23) / 3) / 10.5)      # mean(v[20..22]) / mean(v[0..19])
    assert out[26] == pytest.approx(((28 + 29 + 30) / 3) / 17.5)      # mean(v[27..29]) / mean(v[7..26])
    assert np.isnan(out[27:]).all()                # the window would pass the end of the data


def test_baselines_use_only_bars_up_to_t():
    c = np.array([100.0, 110.0, 99.0, 108.9, 120.0])
    np.testing.assert_allclose(trailing_return(c, 2), [NAN, NAN, 99 / 100 - 1, 108.9 / 110 - 1, 120 / 99 - 1])
    rng = np.random.default_rng(0)
    long = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, 40)))
    vol = trailing_volatility(long)
    r = np.log(long[1:] / long[:-1])               # r[i] is the return of bar i + 1
    assert np.isnan(vol[:20]).all()
    assert vol[20] == pytest.approx(np.std(r[0:20], ddof=1) * ANNUAL)     # returns of bars 1 .. 20
    assert vol[39] == pytest.approx(np.std(r[19:39], ddof=1) * ANNUAL)    # returns of bars 20 .. 39
    v = np.arange(1.0, 31.0)
    ratio = trailing_volume_ratio(v)
    assert np.isnan(ratio[:19]).all() and ratio[19] == pytest.approx(18 / 10.5) and ratio[29] == pytest.approx(28 / 20.5)
    for fn, arg in ((trailing_return, 2), (trailing_volatility, 20)):       # a past value never changes
        np.testing.assert_array_equal(fn(long[:30], arg), fn(long, arg)[:30])


def test_outcomes_on_a_market_use_adjusted_prices_and_stop_at_the_end_of_the_data():
    days = day_labels(8, False)
    close = np.array([100.0, 102.0, 51.5, 52.0, 53.0, 54.0, 55.0, 56.0])
    opens = {"AAA": np.array([99.5, 100.5, 51.2, 51.6, 52.5, 53.5, 54.5, 55.5])}   # as traded: halved from bar 2
    bars = bars_frame({"AAA": close, "BBB": np.linspace(20, 27, 8)}, calendar=False, opens=opens)
    m = build_market(bars, splits_frame([("AAA", days[2], 1.0, 2.0)]), dividends_frame())
    out = outcome_values(m, OutcomeSpec("forward_return", "AAA", 1))
    o = m.column("AAA", "open")
    assert out[0] == pytest.approx(o[2] / o[1] - 1) and abs(out[0]) < 0.05      # no jump from the split
    assert np.isnan(out[-2:]).all() and np.isfinite(out[:-2]).all()
    rel = outcome_values(m, OutcomeSpec("forward_relative_return", "AAA", 2, "BBB"))
    ob = m.column("BBB", "open")
    assert rel[1] == pytest.approx((o[4] / o[2] - 1) - (ob[4] / ob[2] - 1))
    base = baseline_values(m, OutcomeSpec("forward_relative_return", "AAA", 2, "BBB"))
    ca, cb = m.column("AAA", "close"), m.column("BBB", "close")
    assert base[5] == pytest.approx((ca[5] / ca[3] - 1) - (cb[5] / cb[3] - 1)) and np.isnan(base[:2]).all()
    # a shorter market gives the same outcomes for the bars whose windows it still holds
    short = build_market(bars[bars["date"] <= days[5]], splits_frame([("AAA", days[2], 1.0, 2.0)]), dividends_frame())
    np.testing.assert_array_equal(outcome_values(short, OutcomeSpec("forward_return", "AAA", 1))[:4], out[:4])
    assert np.isnan(outcome_values(short, OutcomeSpec("forward_return", "AAA", 1))[4:]).all()


def test_outcome_choice_is_validated():
    syms = ["AAA", "BBB"]
    assert parse_outcome({"kind": "forward_return", "symbol": "AAA", "horizon": 5}, syms).key() == "forward_return:AAA:5"
    spec = parse_outcome({"kind": "forward_relative_return", "symbol": "AAA", "symbol_b": "BBB", "horizon": 20}, syms)
    assert spec.key() == "forward_relative_return:AAA-BBB:20" and spec.as_dict()["symbol_b"] == "BBB"
    for bad in ({"kind": "next_close", "symbol": "AAA", "horizon": 5}, {"kind": "forward_return", "symbol": "ZZZ", "horizon": 5},
                {"kind": "forward_return", "symbol": "AAA", "horizon": 0}, {"kind": "forward_return", "symbol": "AAA", "horizon": 21},
                {"kind": "forward_return", "symbol": "AAA", "horizon": 2.5}, {"kind": "forward_return", "symbol": "AAA", "horizon": True},
                {"kind": "forward_return", "symbol": "AAA", "horizon": 5, "symbol_b": "BBB"},
                {"kind": "forward_relative_return", "symbol": "AAA", "horizon": 5},
                {"kind": "forward_relative_return", "symbol": "AAA", "symbol_b": "AAA", "horizon": 5},
                {"kind": "forward_return", "symbol": "AAA", "horizon": 5, "from": "x"}, "forward_return", None):
        with pytest.raises(ValueError):
            parse_outcome(bad, syms)
    assert parse_outcome({"kind": "forward_volume", "symbol": "BBB", "horizon": 40}, syms, max_horizon=60).horizon == 40
    menu = outcome_menu(15)
    assert [k["kind"] for k in menu["kinds"]] == list(OUTCOME_KINDS) and menu["horizon"] == {"min": 1, "max": 15, "unit": "bars"}
