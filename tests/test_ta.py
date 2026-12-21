"""The `ta` library: hand-checked values, and no function may look forward."""
import numpy as np
import pandas as pd
import pytest

from engine.sandbox import ta

NAMES = ["sma", "ema", "wma", "stdev", "zscore", "change", "roc", "log_return", "rsi", "highest", "lowest",
         "true_range", "atr", "correlation", "beta", "percent_rank", "realized_vol"]


def series(values):
    return pd.Series(np.asarray(values, dtype=float), index=range(100, 100 + len(values)))


def test_library_holds_exactly_the_documented_indicators():
    assert ta.__all__ == NAMES and all(callable(getattr(ta, n)) for n in NAMES)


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
