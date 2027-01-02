"""The `ta` library: hand-checked values, and no function may look forward."""
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine.sandbox import ta
from tests import first_ta

# the functions registered signals may already use; the ones added since are in test_ta_functions.py
NAMES = ["sma", "ema", "wma", "stdev", "zscore", "change", "roc", "log_return", "rsi", "highest", "lowest",
         "true_range", "atr", "correlation", "beta", "percent_rank", "realized_vol"]


def series(values):
    return pd.Series(np.asarray(values, dtype=float), index=range(100, 100 + len(values)))


def test_the_first_functions_still_lead_the_library():
    assert ta.__all__[:len(NAMES)] == NAMES and all(callable(getattr(ta, n)) for n in NAMES)


def _shapes():
    """Histories with everything that trips an indicator: gaps, late starts, constants, zeros,
    infinities, huge and tiny numbers, whole numbers, and none or one bar."""
    rng = np.random.default_rng(17)
    walk = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 400)))
    gaps, late, still, wild = walk.copy(), walk.copy(), walk.copy(), walk * np.exp(rng.normal(0, 6, 400))
    gaps[rng.random(400) < 0.1], late[:150], still[100:260] = np.nan, np.nan, walk[100]
    wild[[40, 41, 300]] = [0.0, np.inf, -5.0]
    for x in (walk, gaps, late, still, wild, rng.normal(size=400) * 1e-9, np.round(walk).astype(np.int64),
              np.zeros(60), np.full(60, np.nan), walk[:1], walk[:0]):
        yield pd.Series(x, index=pd.RangeIndex(5000, 5000 + len(x)), name="AAA")


def test_the_first_functions_give_what_they_always_gave_to_the_last_digit():
    """Registered signals are recomputed with these, so not one bit of a result may change."""
    compared = 0
    for s in _shapes():
        rng = np.random.default_rng(3)
        other = pd.Series(50 + np.cumsum(rng.normal(size=len(s))), index=s.index, name="BBB")
        h, l = s + rng.random(len(s)), s - rng.random(len(s))
        for name in NAMES:
            now, then = getattr(ta, name), getattr(first_ta, name)
            assert inspect.signature(now) == inspect.signature(then)
            given = {"true_range": (h, l, s), "atr": (h, l, s), "correlation": (s, other), "beta": (s, other)}.get(name, (s,))
            for n in ((), *((k,) for k in (1, 2, 5, 14, 60, 252))):
                for more in {"stdev": ({}, {"ddof": 1}), "realized_vol": ({}, {"periods_per_year": 19656})}.get(name, ({},)):
                    results = []
                    for fn in (now, then):
                        try:
                            got = fn(*given, *n, **more)
                            assert got.index.equals(s.index)
                            results.append((got.to_numpy().tobytes(), got.dtype, got.name))
                        except (TypeError, ValueError) as e:
                            results.append(type(e).__name__)
                    assert results[0] == results[1], (name, n, more)
                    compared += not isinstance(results[0], str)
    assert compared > 900


def test_bars_that_differ_and_marks_of_the_caller_go_through_as_they_always_did():
    """high, low and close need not cover the same bars, and what a caller wrote on a series stays on what comes out of it."""
    rng = np.random.default_rng(5)
    close = pd.Series(50 + np.cumsum(rng.normal(size=90)), index=pd.date_range("2020-01-01", periods=90, name="day"), name="AAA")
    high, low = close + rng.random(90), close - rng.random(90)
    marked = [x.copy() for x in (high, low, close)]
    for x in marked:
        x.attrs["note"] = "mine"
    strict = [x.set_flags(allows_duplicate_labels=False) for x in (high, low, close)]
    named = [high, low.rename_axis("date"), close]
    compared = 0
    for given in ((high.iloc[5:], low, close.iloc[:80]), (high, low.iloc[::-1], close), (high, low.iloc[::3], close), named, marked, strict, [*marked[:2], close]):
        for name, n in (("true_range", ()), ("atr", (14,)), ("atr", (1,))):
            results = []
            for fn in (getattr(ta, name), getattr(first_ta, name)):
                try:
                    got = fn(*given, *n)
                    results.append((got.to_numpy().tobytes(), got.index.names, got.index.dtype, got.index.tolist(), got.name, got.attrs,
                                    got.flags.allows_duplicate_labels))
                    compared += 1
                except ValueError:                                # labels that must be unique: pandas' own refusal
                    results.append("refused")
            assert results[0] == results[1], name
    assert compared >= 2 * 3 * 6


def test_what_is_done_to_a_result_reaches_neither_the_input_nor_the_next_call():
    rng = np.random.default_rng(6)
    s = pd.Series(50 + np.cumsum(rng.normal(size=400)), index=pd.RangeIndex(5000, 5400), name="AAA")
    other = pd.Series(50 + np.cumsum(rng.normal(size=400)), index=s.index, name="BBB")
    given = {"s": s, "high": s + 1, "low": s - 1, "close": s, "a": s, "b": other}
    for name in NAMES:
        fn = getattr(ta, name)
        args = [given[p] for p in inspect.signature(fn).parameters if p in given]
        kept, n = [x.copy(deep=True) for x in args], () if name == "true_range" else (14,)
        first = fn(*args, *n)
        want = first.copy(deep=True)
        assert not any(np.shares_memory(first.to_numpy(), x.to_numpy()) for x in args)
        first.iloc[:] = -1.0
        first.attrs["note"], first.name = "spoilt", "spoilt"
        first.index = first.index + 1
        for x, was in zip(args, kept, strict=True):
            pd.testing.assert_series_equal(x, was, check_exact=True)
            assert not x.attrs
        pd.testing.assert_series_equal(fn(*args, *n), want, check_exact=True)


def test_the_saved_copy_of_the_first_functions_is_not_edited():
    import hashlib

    code = (Path(__file__).parent / "first_ta.py").read_text().split("import pandas as pd\n", 1)[1].strip()
    assert hashlib.sha256(code.encode()).hexdigest() == "87e1b810f686cd2a56a7aa0ea6acc1d6402bf7f13b4c62fa95d17766d00a6a57"


def test_hand_checked_values():
    s = series([1, 2, 4, 7, 11])
    assert ta.sma(s, 3).tolist()[2:] == [7 / 3, 13 / 3, 22 / 3]
    assert np.isnan(ta.sma(s, 3).iloc[:2]).all()
    assert ta.wma(s, 3).tolist()[2:] == pytest.approx([(1 + 4 + 12) / 6, (2 + 8 + 21) / 6, (4 + 14 + 33) / 6])
    # ema, alpha = 2 / (3 + 1) = 0.5, started at the first value: 1, 1.5, 2.75, 4.875, 7.9375
    assert ta.ema(s, 3).tolist()[2:] == pytest.approx([2.75, 4.875, 7.9375])
    assert ta.change(s, 2).tolist()[2:] == [3, 5, 7]
    assert ta.roc(s, 1).tolist()[1:] == pytest.approx([1.0, 1.0, 0.75, 4 / 7])
    assert ta.log_return(s, 1).iloc[1] == pytest.approx(np.log(2))
    assert ta.highest(s, 2).tolist()[1:] == [2, 4, 7, 11] and ta.lowest(s, 2).tolist()[1:] == [1, 2, 4, 7]
    assert ta.stdev(s, 3).iloc[2] == pytest.approx(np.sqrt(((1 - 7 / 3) ** 2 + (2 - 7 / 3) ** 2 + (4 - 7 / 3) ** 2) / 3))
    assert ta.stdev(s, 3, ddof=1).iloc[2] == pytest.approx(np.sqrt(((1 - 7 / 3) ** 2 + (2 - 7 / 3) ** 2 + (4 - 7 / 3) ** 2) / 2))
    assert ta.zscore(s, 3).iloc[2] == pytest.approx((4 - 7 / 3) / ta.stdev(s, 3).iloc[2])
    # percent_rank: share of the previous 3 values at or below the current one
    assert ta.percent_rank(series([5, 1, 3, 2, 9, 0]), 3).tolist()[3:] == pytest.approx([1 / 3, 1.0, 0.0])
    # rsi of a series that only rises is 100, of one that only falls is 0
    assert ta.rsi(series(range(1, 30)), 14).iloc[-1] == 100.0
    assert ta.rsi(series(range(30, 1, -1)), 14).iloc[-1] == 0.0
    high, low, close = series([10, 12, 11]), series([9, 10, 8]), series([9.5, 11, 9])
    assert ta.true_range(high, low, close).tolist() == [1.0, 2.5, 3.0]     # max(h-l, |h-pc|, |l-pc|)
    assert ta.atr(high, low, close, 1).tolist() == [1.0, 2.5, 3.0]
    a, b = series([1, 2, 3, 4, 6]), series([2, 4, 6, 8, 13])
    assert ta.correlation(a, b, 4).iloc[3] == pytest.approx(1.0)
    assert ta.beta(b, a, 4).iloc[3] == pytest.approx(2.0)
    r = np.log([2 / 1, 4 / 2, 7 / 4])
    assert ta.realized_vol(s, 3).iloc[3] == pytest.approx(np.std(r, ddof=1) * np.sqrt(252))


def _all(s, h, l, other):
    return {
        "sma": ta.sma(s, 5), "ema": ta.ema(s, 5), "wma": ta.wma(s, 5), "stdev": ta.stdev(s, 5),
        "zscore": ta.zscore(s, 5), "change": ta.change(s, 3), "roc": ta.roc(s, 3),
        "log_return": ta.log_return(s, 2), "rsi": ta.rsi(s, 7), "highest": ta.highest(s, 6),
        "lowest": ta.lowest(s, 6), "true_range": ta.true_range(h, l, s), "atr": ta.atr(h, l, s, 7),
        "correlation": ta.correlation(s, other, 10), "beta": ta.beta(s, other, 10),
        "percent_rank": ta.percent_rank(s, 8), "realized_vol": ta.realized_vol(s, 9),
    }


def test_no_indicator_looks_forward():
    """A value for a bar is the same whether or not later bars exist."""
    rng = np.random.default_rng(3)
    s = series(50 * np.exp(np.cumsum(rng.normal(0, 0.02, 120))))
    other = series(20 * np.exp(np.cumsum(rng.normal(0, 0.02, 120))))
    h, l = s * 1.01, s * 0.99
    full = _all(s, h, l, other)
    assert sorted(full) == sorted(NAMES)
    for cut in (30, 77, 119):
        part = _all(s.iloc[:cut], h.iloc[:cut], l.iloc[:cut], other.iloc[:cut])
        for name in NAMES:
            np.testing.assert_allclose(part[name].to_numpy(), full[name].to_numpy()[:cut], rtol=1e-12, atol=0,
                                       equal_nan=True, err_msg=name)
            assert part[name].index.equals(s.index[:cut])


def test_lengths_must_be_whole_numbers_of_one_or_more():
    s = series(range(1, 20))
    for fn in (ta.sma, ta.ema, ta.wma, ta.change, ta.roc, ta.log_return, ta.rsi, ta.highest, ta.lowest,
               ta.percent_rank):
        for bad in (0, -1, 2.5, True):
            with pytest.raises(ValueError):
                fn(s, bad)                     # a negative length would read ahead
    with pytest.raises(TypeError):
        ta.sma([1, 2, 3], 2)


def test_wilder_averages_start_from_the_mean_of_the_first_n_values():
    """Wilder's own definition, by hand. For closes 10, 11, 10, 12 and n = 3 the changes are
    +1, -1, +2: average gain (1 + 0 + 2) / 3 = 1, average loss (0 + 1 + 0) / 3 = 1/3, so the
    relative strength is 3 and the index is 100 - 100 / (1 + 3) = 75."""
    out = ta.rsi(series([10, 11, 10, 12]), 3)
    assert np.isnan(out.iloc[:3]).all() and out.iloc[3] == pytest.approx(75.0)
    # one more bar: the averages move 1/3 of the way to the new change, a fall of 3
    longer = ta.rsi(series([10, 11, 10, 12, 9]), 3)
    gain, loss = 1.0 + (0.0 - 1.0) / 3, 1 / 3 + (3.0 - 1 / 3) / 3
    assert longer.iloc[3] == pytest.approx(75.0) and longer.iloc[4] == pytest.approx(100 * gain / (gain + loss))

    # atr: true ranges 2, 4, 6 and n = 3 give (2 + 4 + 6) / 3 = 4, then 4 + (9 - 4) / 3
    high, low = series([12, 14, 16, 19]), series([10, 10, 10, 10])
    close = series([11, 11, 11, 11])
    assert ta.true_range(high, low, close).tolist() == [2.0, 4.0, 6.0, 9.0]
    atr = ta.atr(high, low, close, 3)
    assert np.isnan(atr.iloc[:2]).all() and atr.iloc[2] == pytest.approx(4.0)
    assert atr.iloc[3] == pytest.approx(4.0 + (9.0 - 4.0) / 3)

    # a series that starts late: the first n values counted are the first n that exist
    late = ta.atr(series([np.nan, np.nan, 12, 14, 16]), series([np.nan, np.nan, 10, 10, 10]),
                  series([np.nan, np.nan, 11, 11, 11]), 3)
    assert np.isnan(late.iloc[:4]).all() and late.iloc[4] == pytest.approx(4.0)
    assert np.isnan(ta.rsi(series([1, 2, 3]), 3)).all()                  # three closes are two changes: not enough
    # no value depends on later bars: a shorter history gives the same values
    full = ta.rsi(series([10, 11, 10, 12, 9, 13, 12, 15]), 3)
    assert ta.rsi(series([10, 11, 10, 12, 9, 13]), 3).tolist()[3:] == pytest.approx(full.tolist()[3:6])
    # ema keeps its own, documented start: the first value
    assert ta.ema(series([1, 2, 4, 7, 11]), 3).tolist()[2:] == pytest.approx([2.75, 4.875, 7.9375])
