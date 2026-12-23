"""The yardstick for volatility and volume (engine/yardstick.py) on the made-up markets of
tests/study_yardstick.py: it takes out what only restates persistence, leaves a planted effect,
holds nothing from later bars, and copes with little history and with gaps."""
import time

import numpy as np
import pytest

from engine import yardstick
from engine.outcomes import OutcomeSpec, baseline_values, outcome_values
from engine.sandbox.market import MarketData
from tests.study_yardstick import SPEEDS, market, market_5m, study

DAILY = OutcomeSpec("forward_volatility", "AAA", 5)
FIVE = OutcomeSpec("forward_volatility", "AAA", 12, None, "bars")
KINDS = ("forward_volatility", "forward_downside_volatility", "forward_volume")


@pytest.mark.parametrize("make, spec, markets", [
    (lambda rng, p=0.0: market(rng, 2000, SPEEDS["two speeds"], p), DAILY, 6),
    (lambda rng, p=0.0: market(rng, 2000, SPEEDS["two speeds"], p), OutcomeSpec("forward_volume", "AAA", 5), 6),
    (lambda rng, p=0.0: market_5m(rng, 200, SPEEDS["two speeds"], p), FIVE, 2),
], ids=["volatility", "volume", "five-minute"])
def test_restated_persistence_adds_nothing_and_a_planted_effect_still_does(make, spec, markets):
    plain = study(make, spec, markets)
    assert plain["before"]["most"] > 0.17                               # an average of another length beat one average
    assert abs(plain["now"]["mean"]) < 0.04 and plain["now"]["most"] < 0.08 and abs(plain["now"]["value"]) < 0.05
    assert plain["now"]["yardstick"] > plain["before"]["yardstick"] + 0.02
    planted = study(lambda rng: make(rng, 0.25), spec, markets)
    assert planted["now"]["value"] > 0.12


def cut(m: MarketData, n: int) -> MarketData:
    clock = None if m.clock is None else {k: v[:n] for k, v in m.clock.items()}
    return MarketData(m.keys[:n], m.calendar, m.symbols, {k: v[:n] for k, v in m.arrays.items()}, m.store_kind, clock=clock)


def specs(m):
    for kind in KINDS:
        for window, h in (((None, 1), (None, 5), (None, 20)) if m.clock is None else
                          (("bars", 1), ("bars", 78), ("to_close", None), ("overnight", None))):
            if not (kind == "forward_volume" and window == "overnight"):
                yield OutcomeSpec(kind, "AAA", h, None, window)


@pytest.mark.parametrize("make, cuts", [(lambda r: market(r, 400, SPEEDS["one speed"])[0], (60, 201, 399)),
                                        (lambda r: market_5m(r, 40, SPEEDS["one speed"])[0], (1500, 2003, 2996))],
                         ids=["daily", "five-minute"])
def test_nothing_after_the_bar_is_in_it(make, cuts):
    m = make(np.random.default_rng(1))
    for spec in specs(m):
        whole = baseline_values(m, spec)
        for n in cuts:
            np.testing.assert_allclose(baseline_values(cut(m, n), spec), whole[:n], rtol=1e-9)


def test_with_little_history_it_is_near_an_equal_mixture():
    r = np.random.default_rng(2).normal(size=80) * 0.01
    r[0] = np.nan
    n = len(r)
    outcome = np.sqrt(252) * np.r_[np.abs(r[1:]), np.nan]
    got = yardstick.daily_volatility(r, outcome, np.arange(n) + 1)
    assert np.isnan(got[:20]).all() and np.isfinite(got[20:]).all()
    level = np.sqrt(252) * np.nanstd(r)
    assert (np.abs(got[20:] / level - 1) < 0.6).all()                    # no weight runs away
    assert np.isnan(yardstick.daily_volatility(r[:10], outcome[:10], np.arange(10) + 1)).all()


def test_days_without_volume_do_not_delay_it():
    volume = np.tile([0.0, 100.0], 30)
    got = yardstick.daily_volume(volume, np.r_[volume[1:], np.nan], np.arange(60) + 1)
    assert np.isnan(got[:19]).all() and np.isfinite(got[19:]).all()


@pytest.mark.parametrize("five", [False, True], ids=["daily", "five-minute"])
def test_gaps_a_standstill_and_a_late_start_leave_it_finite(five):
    m = (market_5m(np.random.default_rng(3), 60, SPEEDS["one speed"]) if five
         else market(np.random.default_rng(3), 700, SPEEDS["one speed"]))[0]
    n = len(m)
    for a in m.arrays.values():
        a[:n // 7] = np.nan                                             # it starts late
        a[n // 2:n // 2 + 30] = np.nan                                  # and is halted
    m.arrays["close"][-90:-30] = m.arrays["close"][-91]                  # and stands still
    m.arrays["volume"][-90:-30] = 0.0
    for spec in specs(m):
        y, b = outcome_values(m, spec), baseline_values(m, spec)
        late = np.flatnonzero(np.isfinite(y))
        late = late[late > n // 7 + (15 * 78 if five else 25)]
        assert len(late) > n / 3 and np.isfinite(b[late]).all() and (b[late] >= 0).all(), spec


def test_it_is_fast_enough_for_eight_years_of_five_minute_bars():
    m = market_5m(np.random.default_rng(4), 1000, SPEEDS["one speed"])[0]
    began = time.process_time()
    baseline_values(m, FIVE)
    assert time.process_time() - began < 10                             # about one second
