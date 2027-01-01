"""The shared data interface: price adjustment anchored at the first bar, and the view."""
import ast
import gc
import types
import weakref
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine.outcomes import OutcomeSpec, outcome_values
from engine.sandbox import FIELDS, build_market
from engine.sandbox.market import DataView, MarketData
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


# The other prices of a bar are carried over from the previous bar's close, like the close itself:
#   (price + dividend that day) * previous adjusted close / (split ratio * previous raw close)
# Worked by hand for the open:
#   bar 0: the first bar                   -> 99
#   bar 1: 101 * 100 / 100                 -> 101
#   bar 2: 51 * 102 / (0.5 * 102)          -> 102     (the split is undone)
#   bar 3: 51.8 * 103 / 51.5               -> 103.6
#   bar 4: (52.5 + 1) * 104 / 52           -> 107     (the dividend belongs to whoever held at the open)
#   bar 5: 53.5 * 108 / 53                 -> 109.0188...
ADJ_OPEN = np.array([99.0, 101.0, 102.0, 103.6, 107.0, 53.5 * 108.0 / 53.0])
CARRY = np.array([1.0, 1.0, 2.0, 2.0, 2.0, 108.0 / 53.0])          # previous adjusted close / (ratio * previous raw close)
PAID = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0])


def test_other_adjusted_fields_are_carried_over_from_the_previous_close():
    bars, splits, dividends = tables()
    m = build_market(bars, splits, dividends)
    np.testing.assert_allclose(m.column("AAA", "open"), ADJ_OPEN, rtol=1e-12)
    for f in ("open", "high", "low", "vwap"):
        np.testing.assert_allclose(m.column("AAA", f), (bars[f].to_numpy() + PAID) * CARRY, rtol=1e-12)
    # on every bar without a dividend this is the price times that bar's adjusted close / raw close
    plain = PAID == 0
    for f in ("open", "high", "low", "vwap"):
        np.testing.assert_allclose(m.column("AAA", f)[plain], (bars[f].to_numpy() * ADJ_CLOSE / RAW_CLOSE)[plain], rtol=1e-12)
    # and the close fits the same rule
    np.testing.assert_allclose((RAW_CLOSE + PAID) * CARRY, ADJ_CLOSE, rtol=1e-12)
    for f in ("open", "high", "low"):
        np.testing.assert_array_equal(m.column("AAA", "raw_" + f), bars[f].to_numpy())


@pytest.mark.parametrize("close_on_the_ex_dividend_day", [90.0, 99.0, 110.0])
def test_a_return_to_an_ex_dividend_open_does_not_depend_on_that_days_close(close_on_the_ex_dividend_day):
    """Bought at an open of 100, sold at the next open of 99 with 1.00 going ex-dividend that
    morning: 99 in hand plus the 1.00, so the return is exactly nothing, wherever that day then
    closes. (Scaling the open by the day's adjusted close over raw close gave +0.10% for a close
    of 90 and -0.10% for a close of 110.)"""
    days = day_labels(4, True)
    close = np.array([100.0, 100.0, close_on_the_ex_dividend_day, 100.0])
    opens = np.array([100.0, 100.0, 99.0, 100.0])
    bars = bars_frame({"AAA": close}, opens={"AAA": opens})
    m = build_market(bars, splits_frame(), dividends_frame([("AAA", days[2], 1.0)]))
    o = m.column("AAA", "open")
    assert o[1] == 100.0 and o[2] == 100.0
    assert o[2] / o[1] - 1 == 0.0
    assert outcome_values(m, OutcomeSpec("forward_return", "AAA", 1))[0] == 0.0     # open of bar 1 to open of bar 2
    # the close-to-close return of that day is what the day did, dividend included
    c = m.column("AAA", "close")
    assert c[2] / c[1] - 1 == pytest.approx((close_on_the_ex_dividend_day + 1.0) / 100.0 - 1)
    # the old rule, for the record: the open times that day's adjusted close / raw close
    old = 99.0 * c[2] / close_on_the_ex_dividend_day
    was = {90.0: +0.001, 99.0: 0.0, 110.0: -0.001}[close_on_the_ex_dividend_day]      # 99 * 91 / 90 = 100.1, and so on
    assert old / 100.0 - 1 == pytest.approx(was, abs=1e-12)


def test_no_adjusted_price_of_a_bar_depends_on_that_bars_own_close():
    """Open, high, low and vwap of a bar are known before the bar closes; change only the close
    of one bar (here with a dividend, a split and neither) and they stay as they were."""
    bars, splits, dividends = tables()
    base = build_market(bars, splits, dividends)
    for t in range(6):
        changed = bars.copy()
        row = changed.index[t]
        changed.loc[row, "close"] = changed.loc[row, "close"] * 1.07
        m = build_market(changed, splits, dividends)
        for f in ("open", "high", "low", "vwap"):
            assert m.column("AAA", f)[t] == base.column("AAA", f)[t], (t, f)
            np.testing.assert_array_equal(m.column("AAA", f)[:t], base.column("AAA", f)[:t])
        assert m.column("AAA", "close")[t] != base.column("AAA", "close")[t]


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


def _five_minutes(asof_sessions=3):
    """Five sessions of five-minute bars, and the position of a bar inside the last but one."""
    since = np.tile(np.arange(1, 79), 5)
    session = np.repeat([19723, 19724, 19725, 19726, 19727], 78)
    clock = {"key": session * 1440 + 570 + 5 * since, "session": session, "since_open": since, "to_close": 78 - since}
    close = 50 + np.sin(np.arange(390) / 9)
    bars = pd.concat([pd.DataFrame({"ticker": name, "date": clock["key"], "open": close, "high": close + 1, "low": close - 1, "close": close * k,
                                    "volume": 100.0, "vwap": close}) for name, k in (("AAA", 1), ("BBB", 2))], ignore_index=True)
    return build_market(bars, clock=clock), 78 * asof_sessions + 40


def _markets():
    yield build_market(*two_fund_market(50, calendar=True)), 19
    yield build_market(*two_fund_market(50, calendar=False), store_kind="disguised"), 19
    yield _five_minutes()


def _given(view):
    """One of everything that a view hands out."""
    out = [view.days, view.series("AAA"), view.series("BBB", "open", bars=7), view.frame("close"), view.frame("close", ["BBB"], bars=3),
           view.signal("sig-0001"), view.signal("sig-0001", bars=4), view.ref("X")]
    if view._m.calendar:
        out.append(view.next_session(1, bars=5))
    return out + ([view.clock(), view.clock(bars=6)] if view._m.clock is not None else [])


def _saved(x):
    """A copy whose labels are a copy too: pandas shares them, even in a deep copy."""
    return x.copy(deep=True) if isinstance(x, pd.Index) else x.copy(deep=True).set_axis(x.index.copy(deep=True))


def _with_extras(market):
    n = len(market)
    market.signals["sig-0001"], market.reference["X"] = np.arange(float(n)), np.arange(float(n)) * 2
    return market


def _arrays_behind(found) -> list[np.ndarray]:
    """Every array that an object holds, was cut from, or is tied to."""
    arrays, seen, left = [], set(), [found]
    while left:
        x = left.pop()
        if id(x) in seen or isinstance(x, (type, types.ModuleType, types.FunctionType, types.BuiltinFunctionType)):
            continue
        seen.add(id(x))
        if isinstance(x, np.ndarray):
            arrays.append(x)
            left.append(x.base)
        elif isinstance(x, weakref.ref):
            left.append(x())
        else:
            left.extend(gc.get_referents(x))
    return arrays


def test_nothing_later_is_behind_anything_that_a_view_gives():
    """Not by the array it was cut from, its index, what pandas keeps with it, or what it is tied to."""
    for market, asof in map(lambda m: (_with_extras(m[0]), m[1]), _markets()):
        kept = [market.keys, *market.arrays.values(), *market.signals.values(), *market.reference.values(), *(market.clock or {}).values()]
        for found in _given(market.view(asof)):
            found.index.is_unique if hasattr(found, "index") else found.is_unique           # fills what pandas keeps
            behind = _arrays_behind(found)
            assert behind and all(max(a.shape, default=0) <= asof + 1 for a in behind)
            assert not any(np.shares_memory(a, b) for a in behind for b in kept)


def test_what_a_strategy_does_to_one_thing_reaches_no_other():
    for market, asof in map(lambda m: (_with_extras(m[0]), m[1]), _markets()):
        for which, _ in enumerate(_given(market.view(asof))):
            clean = [_saved(x) for x in _given(market.view(asof + 1))]
            others = _given(market.view(asof))
            before, spoilt = [_saved(x) for x in others], others.pop(which)
            for a in _arrays_behind(spoilt):
                a.setflags(write=a.base is None or a.flags.writeable)
                if a.flags.writeable and a.dtype.kind in "iufM":
                    a[...] = 0
            index = spoilt if isinstance(spoilt, pd.Index) else spoilt.index
            index.name = "spoilt"
            if not isinstance(spoilt, pd.Index):
                spoilt.attrs["spoilt"] = True
            before.pop(which)
            for mine, now in ((before, others), (clean, _given(market.view(asof + 1)))):
                for a, b in zip(mine, now, strict=True):
                    assert a.equals(b) and not getattr(b, "attrs", None)
                    ia, ib = (x if isinstance(x, pd.Index) else x.index for x in (a, b))
                    assert ia.identical(ib)


def test_day_labels_are_those_of_a_plain_conversion():
    """They are multiplied out from the keys: the same days, type, unit, name and no frequency."""
    days = np.arange(-25567, 84006)                            # 1900 to 2199
    minutes = np.sort(np.random.default_rng(1).integers(0, 84006 * 1440, 20_000))
    clock = {"session": minutes // 1440, "since_open": minutes % 78 + 1, "to_close": 77 - minutes % 78}
    for market, want in ((MarketData(days, True, [], {}), pd.DatetimeIndex(days.astype("datetime64[D]"), name="day")),
                         (MarketData(days, False, [], {}), pd.Index(days, name="day")),
                         (MarketData(minutes, True, [], {}, clock=clock),
                          pd.DatetimeIndex(minutes.astype("datetime64[m]").astype("datetime64[ns]"), name="bar_end"))):
        for start, stop in ((0, None), (0, 1), (700, 1300), (5, 5)):
            got = market.index(stop, start)
            assert got.identical(want[start:stop]) and got.dtype == want.dtype and type(got) is type(want)
            assert getattr(got, "freq", None) is None
    got = market.view().clock()
    assert got["bar_start"].equals(pd.Series(want - pd.Timedelta(minutes=5), index=want)) and got["bar_start"].dtype == "datetime64[ns]"
    assert got["session"].equals(pd.Series(clock["session"].astype("datetime64[D]").astype("datetime64[ns]"), index=want))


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


def test_a_symbol_with_no_bar_yet_is_a_column_of_nan_when_the_symbols_are_given():
    """On history cut off before a fund's first bar, the fund is still a known symbol."""
    days = day_labels(10, False)
    early = bars_frame({"AAA": np.linspace(10.0, 19.0, 10)}, calendar=False)
    late = bars_frame({"BBB": np.linspace(30.0, 39.0, 10)}, calendar=False)
    bars = pd.concat([early, late[late["date"] >= days[6]]], ignore_index=True)
    full = build_market(bars, splits_frame(), dividends_frame([("BBB", days[8], 0.5)]), symbols=["AAA", "BBB"])
    assert full.symbols == ["AAA", "BBB"] and np.isnan(full.column("BBB", "close")[:6]).all()
    assert np.isfinite(full.column("BBB", "close")[6:]).all()

    cut = bars[bars["date"] <= days[3]]                        # BBB has not started
    assert build_market(cut, splits_frame(), dividends_frame()).symbols == ["AAA"]          # as before, when not told
    known = build_market(cut, splits_frame(), dividends_frame([("BBB", days[8], 0.5)]), symbols=["AAA", "BBB"])
    assert known.symbols == ["AAA", "BBB"] and len(known) == 4
    for field in FIELDS:
        assert np.isnan(known.column("BBB", field)).all(), field
    np.testing.assert_array_equal(known.column("AAA", "close"), full.column("AAA", "close")[:4])
    view = known.view()
    assert view.symbols == ["AAA", "BBB"] and view.series("BBB").isna().all() and len(view.series("BBB")) == 4
    assert np.isnan(view.price("BBB")) and view.frame().columns.tolist() == ["AAA", "BBB"]
    with pytest.raises(KeyError, match="unknown symbol"):
        view.series("CCC")
    # a field asked for as if it were a fund: the refusal shows the right call, for each reader
    for ask, right in ((lambda: view.series("low"), 'data.series("<fund>", "low")'), (lambda: view.price("close"), 'data.price("<fund>", "close")'),
                       (lambda: view.frame("high", symbols=["high"]), 'data.frame("high")')):
        with pytest.raises(KeyError) as refused:
            ask()
        assert "is one of data.fields, not a fund; write " + right in str(refused.value)
    # the list must cover the bars, and name each symbol once
    for bad in (["AAA"], ["AAA", "BBB", "AAA"]):
        with pytest.raises(ValueError, match="list of symbols"):
            build_market(bars, splits_frame(), dividends_frame(), symbols=bad)
    assert build_market(bars, symbols=["BBB", "CCC", "AAA"]).symbols == ["BBB", "CCC", "AAA"]       # the order given
