import numpy as np
import pytest

from engine.sandbox import build_market
from engine.sim.decisions import Holdings, InProcessSource
from engine.sim.declared import undeclared_numbers
from tests.synth import two_fund_market


@pytest.mark.parametrize("calendar", [True, False])
def test_nothing_later_even_behind_the_view_or_the_signal(calendar):
    def nothing_later(values, bars):
        """The array holds these bars, and the buffer it is cut from has only zeros after them."""
        assert len(values) == bars and not values.base[bars:].any()

    market = build_market(*two_fund_market(6, calendar))
    signals = np.arange(6.0)
    holdings = Holdings({"AAA": 2}, 30, 130, {"AAA": 100 / 130})
    seen = []

    def decide(data, state, params):
        t = len(seen)
        seen.append(data)
        days = market.days[:t + 1]
        assert data.days.equals(days) and data.now == days[-1]
        assert state.shares == {"AAA": 2} and state.weights == {"AAA": 100 / 130}
        assert (state.equity, state.cash) == (130, 30)
        for field in data.fields:
            frame = data.frame(field, bars=100)
            series = data.series("AAA", field)
            assert frame.index.equals(days) and series.index.equals(days)
            np.testing.assert_equal(frame.to_numpy(), market.arrays[field][:t + 1])
            assert data.price("AAA", field) == series.iloc[-1]
            with pytest.raises(ValueError):
                data.price("AAA", field, back=-1)
            with pytest.raises(IndexError):
                series.iloc[t + 1]
            nothing_later(data._m.arrays[field], t + 1)
        nothing_later(data._m.keys, t + 1)
        with pytest.raises(IndexError):
            data._m.view(t + 1)
        s = state.signal("registered")
        assert s.index.equals(days) and s.tolist() == list(range(t + 1))
        with pytest.raises(IndexError):
            s.iloc[t + 1]
        with pytest.raises(KeyError):
            state.signal("absent")
        nothing_later(state._signals["registered"], t + 1)
        s.iloc[0] = -1
        assert state.signal("registered").iloc[0] == 0
        state.shares.clear()
        state.weights.clear()
        if t == len(market) - 1:           # writing behind the view reaches this source's buffer and nothing else
            state._signals["registered"][0] = -1
            data._m.arrays["close"][:] = -1
        assert params.pop("a") == 1

    source = InProcessSource(market, decide, {"registered": signals}, {"a": 1})
    for t in range(len(market)):
        assert source.decide(t, holdings) is None
    assert [len(data.days) for data in seen] == list(range(1, 7))
    np.testing.assert_array_equal(signals, np.arange(6.0))
    assert (market.arrays["close"] > 0).all()


TEXT = """PARAMS = {"window": 2, "weight": 0.25}
def decide(data, state, params):
    average = ta.sma(data.series("AAA"), params["window"]).iloc[-1]
    if np.isfinite(average):
        return {"AAA": params["weight"]}
"""


def test_trusted_text_defaults_and_overrides():
    market = build_market(*two_fund_market(3))
    holdings = Holdings({}, 100, 100, {})
    source = InProcessSource(market, TEXT)
    assert source.decide(0, holdings) is None
    assert source.decide(1, holdings) == {"AAA": 0.25}
    assert InProcessSource(market, TEXT, params={"weight": 1}).decide(1, holdings) == {"AAA": 1}
    with pytest.raises(ValueError, match="undeclared"):
        InProcessSource(market, TEXT, params={"typo": 1})
    with pytest.raises(ValueError, match="PARAMS"):
        InProcessSource(market, TEXT.replace("0.25", "np.nan"))
    with pytest.raises(ValueError, match="one value per bar"):
        InProcessSource(market, TEXT, {"short": np.zeros(2)})


def test_report_literals_with_signs_and_lines_including_repeats():
    assert undeclared_numbers(TEXT) == []
    code = '''PARAMS: dict = {"n": 25, "cut": -1.5}
other = 9
def decide(data, state, params):
    a = [0, -0., 1, -1, True, False, "10", 3e-2, -4, +5, 5]  # 45
    PARAMS = {"local": 2}
    return {"AAA": (6 + 7) * 8}
'''
    assert undeclared_numbers(code) == [(2, 9), (4, 0.03), (4, -4), (4, 5), (4, 5),
                                        (5, 2), (6, 6), (6, 7), (6, 8)]
