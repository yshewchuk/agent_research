import numpy as np
import pytest

from engine.sandbox import build_market, ta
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


@pytest.mark.parametrize("calendar", [True, False])
def test_a_strategy_that_spoils_all_it_is_given_sees_the_same_on_the_next_bar(calendar):
    """Values, labels, names, attributes and flags; and what it keeps of a bar neither grows nor changes afterwards."""
    market = build_market(*two_fund_market(80, calendar))
    signals = {"registered": np.sin(np.arange(80.0))}
    holdings = Holdings({"AAA": 2, "BBB": 0}, 30, 130, {"AAA": 100 / 130, "BBB": 0.0})

    def things(data, state):
        s, f, g = data.series("AAA"), data.frame("close"), state.signal("registered")
        return [s, f, g, ta.sma(s, 5), ta.percent_rank(g, 7), ta.percent_rank(s, 30), ta.rsi(s, 5), ta.zscore(f, 9),
                ta.atr(data.series("AAA", "high"), data.series("AAA", "low"), s, 5), data.series("BBB", bars=3)]

    def saved(x):
        return x.copy(deep=True).set_axis(x.index.copy(deep=True))        # pandas shares the labels, even in a deep copy

    def spoil(x):
        x.attrs["spoilt"] = True
        labels = getattr(x.index._data, "_ndarray", x.index._data)
        for a in (x.to_numpy(), labels):
            if a.base is None or a.base.flags.writeable:
                a.setflags(write=True)
                a[...] = 0
        x.index.name = "spoilt"
        x.flags.allows_duplicate_labels = True

    def run(then):
        seen, kept = [], []

        def decide(data, state, params):
            found = things(data, state)
            seen.append([saved(x) for x in found] + [data.days, data.now])
            kept.append([(x, saved(x)) for x in things(data, state)])
            for x in found:
                then(x)

        source = InProcessSource(market, decide, signals, {})
        for t in range(len(market)):
            source.decide(t, holdings)
        assert all(x.equals(was) and x.index.identical(was.index) for bar in kept for x, was in bar)
        return seen

    for clean, spoilt in zip(run(lambda x: None), run(spoil), strict=True):
        assert clean[-1] == spoilt[-1] and clean[-2].identical(spoilt[-2])
        for a, b in zip(clean[:-2], spoilt[:-2], strict=True):
            assert a.equals(b) and a.index.identical(b.index) and not b.attrs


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
