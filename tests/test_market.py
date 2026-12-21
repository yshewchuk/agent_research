"""The shared data interface: price adjustment anchored at the first bar, and the view."""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine.sandbox import FIELDS, build_market
from engine.sandbox.market import DataView
from tests.synth import bars_frame, day_labels, dividends_frame, splits_frame, two_fund_market

# One fund, six bars. A 1-for-2 split (one old share becomes two) is executed on bar 2 and a
# dividend of 1.00 goes ex on bar 4.
RAW_CLOSE = np.array([100.0, 102.0, 51.5, 52.0, 53.0, 54.0])
RAW_OPEN = np.array([99.0, 101.0, 51.0, 51.8, 52.5, 53.5])
RAW_VOLUME = np.array([1000.0, 1100.0, 2400.0, 2600.0, 2200.0, 2000.0])
# Worked by hand:
#   bar 1: 102 / 100                    -> 102
#   bar 2: 51.5 / (0.5 * 102) = 103/102 -> 103      (the split is undone: 51.5 is 103 per old share)
#   bar 3: 52 / 51.5                    -> 104
#   bar 4: (53 + 1) / 52                -> 108      (the dividend is part of the day's return)
#   bar 5: 54 / 53                      -> 108 * 54 / 53
ADJ_CLOSE = np.array([100.0, 102.0, 103.0, 104.0, 108.0, 108.0 * 54.0 / 53.0])


def tables(calendar=True, bars_kept=6, with_split=True, with_dividend=True):
    days = day_labels(6, calendar)
    bars = bars_frame({"AAA": RAW_CLOSE}, calendar, opens={"AAA": RAW_OPEN}, volumes={"AAA": RAW_VOLUME})
    bars = bars[bars["date"].isin(days[:bars_kept])]
    splits = splits_frame([("AAA", days[2], 1.0, 2.0)] if with_split else [])
    dividends = dividends_frame([("AAA", days[4], 1.0)] if with_dividend else [])
    return bars, splits, dividends


@pytest.mark.parametrize("calendar", [True, False])
def test_adjusted_close_matches_hand_computed_numbers(calendar):
    m = build_market(*tables(calendar))
    np.testing.assert_allclose(m.column("AAA", "close"), ADJ_CLOSE, rtol=1e-12)
    np.testing.assert_array_equal(m.column("AAA", "raw_close"), RAW_CLOSE)
    close = m.column("AAA", "close")
    assert close[2] / close[1] - 1 == pytest.approx(103 / 102 - 1, rel=1e-12)   # across the split day
    assert close[4] / close[3] - 1 == pytest.approx(54 / 52 - 1, rel=1e-12)     # across the ex-dividend day


def test_other_adjusted_fields_use_the_same_bars_ratio():
    bars, splits, dividends = tables()
    m = build_market(bars, splits, dividends)
    factor = ADJ_CLOSE / RAW_CLOSE
    for f in ("open", "high", "low", "vwap"):
        np.testing.assert_allclose(m.column("AAA", f), bars[f].to_numpy() * factor, rtol=1e-12)
    assert m.column("AAA", "open")[4] == pytest.approx(52.5 * 108 / 53, rel=1e-12)
    for f in ("open", "high", "low"):
        np.testing.assert_array_equal(m.column("AAA", "raw_" + f), bars[f].to_numpy())


def test_volume_is_put_back_on_the_first_bars_share_basis():
    m = build_market(*tables())
    np.testing.assert_allclose(m.column("AAA", "volume"), [1000, 1100, 1200, 1300, 1100, 1000])
    np.testing.assert_array_equal(m.column("AAA", "raw_volume"), RAW_VOLUME)


def test_dividend_field_is_the_cash_amount_on_its_day_else_zero():
    m = build_market(*tables())
    np.testing.assert_array_equal(m.column("AAA", "dividend"), [0, 0, 0, 0, 1.0, 0])


def test_reverse_split_convention_four_old_shares_become_one():
    days = day_labels(3, True)
    bars = bars_frame({"AAA": np.array([10.0, 40.4, 40.8])})
    m = build_market(bars, splits_frame([("AAA", days[1], 4.0, 1.0)]), dividends_frame())
    np.testing.assert_allclose(m.column("AAA", "close"), [10.0, 10.1, 10.2], rtol=1e-12)


@pytest.mark.parametrize("calendar", [True, False])
def test_past_values_do_not_change_when_later_bars_or_events_arrive(calendar):
    full = build_market(*tables(calendar))
    # history that stops before the dividend, and history that stops before the split
    for kept in (4, 2):
        early = build_market(*tables(calendar, bars_kept=kept, with_split=kept > 2, with_dividend=False))
        for f in FIELDS:
            np.testing.assert_array_equal(early.column("AAA", f), full.column("AAA", f)[:kept], err_msg=f)
    # the same bars, with and without the later split and dividend on file
    with_events = build_market(*tables(calendar, bars_kept=2))
    without = build_market(*tables(calendar, bars_kept=2, with_split=False, with_dividend=False))
    for f in FIELDS:
        np.testing.assert_array_equal(with_events.column("AAA", f), without.column("AAA", f), err_msg=f)


def test_adding_a_later_split_and_dividend_leaves_earlier_days_alone():
    base = build_market(*tables(with_split=False, with_dividend=False))
    full = build_market(*tables())
    for f in FIELDS:  # bars 0 and 1 come before both events
        np.testing.assert_array_equal(base.column("AAA", f)[:2], full.column("AAA", f)[:2], err_msg=f)
    assert base.column("AAA", "close")[2] != full.column("AAA", "close")[2]


def test_event_on_a_day_without_a_bar_applies_on_the_next_bar_and_events_before_the_first_bar_do_nothing():
    days = day_labels(6, False)
    bars = bars_frame({"AAA": RAW_CLOSE}, calendar=False)
    bars = bars[bars["date"] != days[4]]                       # no bar on the ex-dividend day
    m = build_market(bars, splits_frame([("AAA", days[0] - 3, 1.0, 10.0)]), dividends_frame([("AAA", days[4], 1.0)]))
    close = m.column("AAA", "close")
    assert close[0] == 100.0 and close[1] == 102.0             # the split before the first bar moved nothing
    assert m.column("AAA", "dividend")[-1] == 1.0              # applied on the next bar (the last one)
    assert close[-1] / close[-2] == pytest.approx((54.0 + 1.0) / 52.0)


def test_symbols_with_different_histories_share_one_calendar():
    bars = bars_frame({"OLD": np.linspace(10, 12, 8)}, calendar=False)
    young = bars_frame({"NEW": np.linspace(5, 6, 8)}, calendar=False)
    young = young[young["date"] >= day_labels(8, False)[3]]
    m = build_market(pd.concat([bars, young]), splits_frame(), dividends_frame())
    new = m.column("NEW", "close")
    assert np.isnan(new[:3]).all() and new[3] == young["close"].iloc[0] and len(m) == 8


# ---------- the view ----------

def test_view_exposes_nothing_after_its_as_of_bar():
    m = build_market(*two_fund_market(50))
    v = m.view(asof=19)
    assert len(v.days) == 20 and v.now == m.days[19]
    for sym in v.symbols:
        for f in v.fields:
            s = v.series(sym, f)
            assert len(s) == 20 and s.index.max() == m.days[19]
            np.testing.assert_array_equal(s.to_numpy(), m.column(sym, f)[:20])
            assert v.price(sym, f) == m.column(sym, f)[19]
    assert v.frame("close").shape == (20, 2) and v.frame("close").index.max() == m.days[19]
    assert v.series("AAA", bars=5).index.equals(m.days[15:20])
    assert v.frame("open", ["BBB"], bars=3).shape == (3, 1)
    assert v.price("AAA", back=19) == m.column("AAA", "close")[0]
    assert np.isnan(v.price("AAA", back=20))                     # before the first bar: no value
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError):
            v.price("AAA", back=bad)                             # never forward
    for bad in (0, -3, 2.0):
        with pytest.raises(ValueError):
            v.series("AAA", bars=bad)
    with pytest.raises(KeyError):
        v.series("ZZZ")
    with pytest.raises(KeyError):
        v.series("AAA", "trades")
    with pytest.raises(IndexError):
        DataView(m, asof=50)


def test_view_returns_copies_that_share_no_memory_with_later_bars():
    m = build_market(*two_fund_market(30))
    v = m.view(asof=9)
    s = v.series("AAA")
    assert not np.shares_memory(s.to_numpy(), m.arrays["close"])
    assert not np.shares_memory(v.frame("close").to_numpy(), m.arrays["close"])
    assert not np.shares_memory(np.asarray(v.days), m.keys)
    before = m.column("AAA", "close").copy()
    s.iloc[:] = -1.0
    np.testing.assert_array_equal(m.column("AAA", "close"), before)


def test_default_view_sits_at_the_last_bar_and_labels_follow_the_store():
    real = build_market(*two_fund_market(12, calendar=True), store_kind="real").view()
    assert isinstance(real.days, pd.DatetimeIndex) and real.now == real.days[-1] and real.store_kind == "real"
    assert real.fields == FIELDS and real.symbols == ["AAA", "BBB"]
    hidden = build_market(*two_fund_market(12, calendar=False), store_kind="disguised").view()
    assert hidden.days.dtype == np.int64 and hidden.now == 5011 and hidden.store_kind == "disguised"
    assert not isinstance(hidden.days, pd.DatetimeIndex)
    with pytest.raises(ValueError):
        build_market(*two_fund_market(12), store_kind="noise")   # submitted code is never told "noise"


def test_field_list_is_the_documented_one():
    assert FIELDS == ("open", "high", "low", "close", "vwap", "volume", "raw_open", "raw_high", "raw_low",
                      "raw_close", "raw_volume", "dividend")


def test_sandbox_package_is_self_contained():
    """It is copied alone into the runner's runtime, so it may import only the standard library,
    numpy and pandas, and itself by relative import."""
    import sys
    allowed = set(sys.stdlib_module_names) | {"numpy", "pandas"}
    pkg = Path(__file__).resolve().parent.parent / "engine" / "sandbox"
    for f in sorted(pkg.glob("*.py")):
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.Import):
                assert all(a.name.split(".")[0] in allowed for a in node.names), f
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                assert node.module.split(".")[0] in allowed, (f, node.module)
