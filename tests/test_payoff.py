"""The fuller reply (engine/payoff.py) worked by hand, a payoff claim and its confirmation, and how
often a claim with nothing behind it is confirmed. Everything here is made up."""
import json
import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from engine import payoff
from engine.confirmation import CHANCE_SHARE, CHANCE_SHARE_BEFORE, CONFIRMED, UNAVAILABLE, chance_summary, confirmation
from engine.gates.market import synthetic_market
from engine.ledger import Ledger
from engine.measure import independent_windows, measure_signal, spearman
from engine.outcomes import (DEFINITION, FIRST_DEFINITION, OutcomeSpec, baseline_name, baseline_values, forward_downside_volatility, forward_return,
                             outcome_menu, outcome_values, parse_outcome, return_window, session_spans, target_of,
                             trailing_volatility)
from engine.sandbox import build_market
from engine.sandbox.market import FIELDS, MarketData
from tests.synth import bars_frame, dividends_frame, random_walk, splits_frame
from tests.test_handoff import page, run
from tests.test_intraday_outcomes import at, hand_market

NAN = float("nan")


def market_of(closes: dict, opens: dict | None = None, drop: dict | None = None, lows=None, highs=None):
    """A daily market of these funds; `drop`: {fund: bars it lacks}; lows and highs of AAA."""
    bars = bars_frame({k: np.asarray(v, dtype=float) for k, v in closes.items()}, calendar=False, opens=opens)
    for field, values in (("low", lows), ("high", highs)):
        if values is not None:
            bars.loc[bars.ticker == "AAA", field] = np.asarray(values, dtype=float)
    first = bars["date"].min()
    for fund, gone in (drop or {}).items():
        bars = bars[~((bars.ticker == fund) & bars["date"].isin([first + i for i in gone]))]
    return build_market(bars, splits_frame(), dividends_frame())


def reply(market, signal, spec, start=0, **kw):
    y = outcome_values(market, spec)[start:]
    windows = int((np.isfinite(y) & np.isfinite(signal[start:])).sum()) / spec.horizon
    return payoff.fuller_reply(market, np.asarray(signal, dtype=float), spec, start, windows, 7, 200, **kw)


# ---------- high and low, and the shape ----------

def test_high_and_low_are_the_two_values_of_a_two_valued_signal_however_rare_one_is():
    for share in (0.02, 0.2, 0.5, 0.9):
        signal = (np.arange(100) < 100 * share).astype(float)
        high, low = payoff.high_and_low(signal, np.ones(100, dtype=bool))
        np.testing.assert_array_equal(high, signal == 1)
        np.testing.assert_array_equal(low, signal == 0)
    high, low = payoff.high_and_low(np.arange(10.0), np.ones(10, dtype=bool))
    assert np.flatnonzero(high).tolist() == [8, 9] and np.flatnonzero(low).tolist() == [0, 1]
    # bars that are not usable are on neither side
    usable = np.arange(10) != 9
    high, low = payoff.high_and_low(np.where(usable, np.arange(10.0), NAN), usable)
    assert not high[9] and not low[9]
    assert payoff.high_and_low(np.ones(10), np.ones(10, dtype=bool)) is None
    assert payoff.high_and_low(np.ones(3), np.zeros(3, dtype=bool)) is None


def test_the_shape_of_each_side_by_hand():
    y = np.array([0.10, -0.02, 0.01, -0.03, 0.04])
    got = payoff._side(y, np.array([0, 1, 2, 5, 6]), np.array([1, 2, 3, 6, 7]))
    assert got == {"bars": 5, "separate_windows": 3, "mean": pytest.approx(0.02), "median": 0.01,
                   "spread": pytest.approx(math.sqrt((0.08**2 + 0.04**2 + 0.01**2 + 0.05**2 + 0.02**2) / 4)),
                   "lowest_5_percent_mean": -0.03, "highest_5_percent_mean": 0.10,
                   "mean_without_best_5_percent_of_days": pytest.approx(0.0)}
    # five-minute bars: the best day is a whole session, by its summed outcome (0.05 + 0.04 > 0.06)
    y, sessions = np.array([0.05, 0.04, 0.06, -0.01]), np.array([0, 0, 1, 1])
    got = payoff._side(y, sessions, sessions)
    assert got["mean_without_best_5_percent_of_days"] == pytest.approx(0.025) and got["separate_windows"] == 2
    # 40 values: two in each tail
    got = payoff._side(np.arange(40.0), np.arange(40), np.arange(40))
    assert (got["lowest_5_percent_mean"], got["highest_5_percent_mean"]) == (0.5, 38.5)
    one = payoff._side(np.array([0.3]), np.array([4]), np.array([4]))
    assert one["spread"] is None and one["mean_without_best_5_percent_of_days"] is None and one["mean"] == 0.3


def test_the_two_sides_are_compared_on_usable_bars_only():
    opens = np.array([10.0, 10, 11, 11, 12, 12, 9, 9, 9, 10])
    signal = np.array([1.0, 0, 1, NAN, 0, 1, 0, 1, 0, 1])
    m = market_of({"AAA": opens, "BBB": np.arange(20.0, 30.0)}, opens={"AAA": opens}, drop={"AAA": [6]})
    o = m.column("AAA", "open")
    assert np.isnan(o[6])
    # one-bar returns o[t+2] / o[t+1] - 1: bars 4 and 5 read the missing open, 8 and 9 pass the end
    want = {0: 11 / 10 - 1, 1: 0.0, 2: 12 / 11 - 1, 6: 0.0, 7: 10 / 9 - 1}
    got = reply(m, signal, OutcomeSpec("forward_return", "AAA", 1))["high_low"]
    assert got["high"]["bars"] == 3 and got["low"]["bars"] == 2
    assert got["high"]["mean"] == pytest.approx((want[0] + want[2] + want[7]) / 3)
    assert got["low"]["mean"] == pytest.approx((want[1] + want[6]) / 2)
    assert got["mean_difference"] == pytest.approx(got["high"]["mean"] - got["low"]["mean"])
    assert got["mean_difference_range_90"] is None            # ten bars are fewer than two blocks


@pytest.mark.parametrize("bars", [1, 2, 3, 4, 8])
def test_a_very_short_series_gives_empty_figures_and_no_error(bars):
    m = market_of({"AAA": np.arange(10.0, 10.0 + bars), "BBB": np.arange(20.0, 20.0 + bars)})
    for doc in ({"kind": "forward_return"}, {"kind": "forward_relative_return", "symbol_b": "BBB"},
                {"kind": "forward_volume"}):
        spec = parse_outcome(dict(doc, symbol="AAA", horizon=1), m.symbols)
        got = reply(m, np.arange(float(bars)), spec, held_back=5)
        assert tuple(got) == payoff.ADDED
        json.dumps(got, allow_nan=False)
        assert bars > 3 or got["high_low"] is None or got["smallest_effect"]["your_bars"]["mean_difference"] is None


# ---------- the range ----------

def range_by_hand(y, high, low, block, seed, samples):
    """The range as the module text and docs/measurements.md define it, one resample at a time."""
    n, sides = len(y), high | low
    first, last = np.flatnonzero(sides)[[0, -1]]
    y, high, low = y[first:last + 1], high[first:last + 1], low[first:last + 1]
    n = len(y)

    def judge(blocks):
        idx = np.concatenate(blocks)
        h, w = idx[high[idx]], idx[low[idx]]
        if len(h) == 0 or len(w) == 0:
            return None
        mh, ml = y[h].mean(), y[w].mean()
        parts = [((y[b][high[b]] - mh).sum() / len(h)) - ((y[b][low[b]] - ml).sum() / len(w)) for b in blocks]
        return mh - ml, math.sqrt(sum(p * p for p in parts) * len(parts) / (len(parts) - 1))
    k = math.ceil(n / block)
    mh, ml = y[high].mean(), y[low].mean()
    every = [np.arange(s, s + block) for s in range(n - block + 1)]
    parts = [((y[b][high[b]] - mh).sum() / high.sum()) - ((y[b][low[b]] - ml).sum() / low.sum()) for b in every]
    se = math.sqrt(k * np.mean(np.square(parts)))
    far = []
    for row in np.random.default_rng(seed).integers(0, n - block + 1, size=(samples, k)):
        drawn = judge([np.arange(s, s + block) for s in row])
        far.append(math.inf if drawn is None or drawn[1] == 0 else abs(drawn[0] - (mh - ml)) / drawn[1])
    q = sorted(far)[math.ceil(0.90 * (samples - 1))]
    return None if math.isinf(q) else [mh - ml - q * se, mh - ml + q * se]


def test_the_range_follows_the_documented_procedure():
    rng = np.random.default_rng(3)
    y = np.where(np.arange(95) % 7 == 3, NAN, rng.standard_t(3, size=95))
    signal = np.where(rng.random(95) < 0.3, 1.0, 0.0)
    signal[:6] = NAN
    high, low = payoff.high_and_low(signal, np.isfinite(y) & np.isfinite(signal))
    got = payoff.difference_range(y, high, low, np.arange(95), 10, 77, 150)
    assert got == pytest.approx(range_by_hand(np.nan_to_num(y), high, low, 10, 77, 150), rel=1e-9)
    assert got[0] < y[high].mean() - y[low].mean() < got[1]
    assert payoff.difference_range(y, high, low, np.arange(95), 10, 77, 150) == got
    assert payoff.difference_range(y, high, low, np.arange(95), 45, 77, 150) is None       # not two blocks


def test_whole_sessions_are_resampled_on_five_minute_bars():
    rng = np.random.default_rng(4)
    sessions = np.repeat(np.arange(40), 6)
    y, high = rng.normal(size=240), rng.random(240) < 0.5
    got = payoff.difference_range(y, high, ~high, sessions, 10, 5, 100)
    # the same bars in another order inside their sessions give the same range; as bars they do not
    order = np.lexsort((rng.random(240), sessions))
    assert payoff.difference_range(y[order], high[order], ~high[order], sessions, 10, 5, 100) == pytest.approx(got)
    assert payoff.difference_range(y, high, ~high, np.arange(240), 10, 5, 100) != pytest.approx(got)


def test_a_side_that_rests_on_one_spell_gets_no_range():
    rng = np.random.default_rng(6)
    y, bars = rng.normal(size=500), np.arange(500)
    for spells, given in ((1, False), (8, True)):
        high = np.isin(bars // 5, np.arange(spells) * 12 + 2)
        assert (payoff.difference_range(y, high, ~high, bars, 10, 1, 1000) is not None) == given


# ---------- entered later ----------

def test_under_an_earlier_definition_delay_moves_the_whole_window():
    n = 40
    opens = random_walk(n, 5)
    m = market_of({"AAA": opens, "BBB": opens}, opens={"AAA": opens}, drop={"AAA": [12]})
    signal = (np.arange(n) % 3 == 0).astype(float)
    o = m.column("AAA", "open")
    got = reply(m, signal, OutcomeSpec("forward_return", "AAA", 2, definition=2))["delay"]
    every = [t for t in range(n - 8) if all(12 not in (t + 1 + d, t + 3 + d) for d in (0, 1, 2, 5))]
    assert got["bars"] == len(every) and [r["bars_later"] for r in got["entered"]] == [0, 1, 2, 5]
    for row in got["entered"]:
        d = row["bars_later"]
        y = {t: o[t + 3 + d] / o[t + 1 + d] - 1 for t in every}
        high = np.mean([v for t, v in y.items() if t % 3 == 0])
        assert row["mean_difference"] == pytest.approx(high - np.mean([v for t, v in y.items() if t % 3]))
        assert row["rank_correlation"] == pytest.approx(spearman(signal[every], np.array(list(y.values()))))


def test_an_earlier_definition_on_five_minute_bars_gives_the_delay_it_gave():
    m = hand_market()
    n = len(m)
    signal = (np.arange(n) % 2).astype(float)
    got = reply_5m(m, signal, "to_close", definition=2)["delay"]
    assert got["bars"] == (78 - 9) * 2 + (42 - 9)             # entered five bars later there must still be room to leave
    o = m.column("AAA", "open")
    close = np.arange(n) + m.clock["to_close"]
    bars = [t for t in range(n) if m.clock["to_close"][t] >= 9]
    y = np.array([o[close[t]] / o[t + 7] - 1 for t in bars])
    odd = np.array(bars) % 2 == 1
    assert got["entered"][3]["mean_difference"] == pytest.approx(y[odd].mean() - y[~odd].mean())
    assert reply_5m(m, signal, "overnight", definition=2)["delay"] is None


def test_delay_moves_the_entry_and_keeps_the_exit():
    n = 60
    opens = random_walk(n, 5)
    m = market_of({"AAA": opens, "BBB": opens}, opens={"AAA": opens}, drop={"AAA": [12]})
    signal = (np.arange(n) % 3 == 0).astype(float)
    o = m.column("AAA", "open")
    got = reply(m, signal, OutcomeSpec("forward_return", "AAA", 3))["delay"]
    every = [t for t in range(n - 4) if 12 not in (t + 1, t + 2, t + 3, t + 4)]
    assert got["bars"] == len(every) and [r["opens_waited"] for r in got["entered"]] == [0, 1, 2, 5]
    assert "needs_fast_action" not in got                     # on daily bars the next open is the hand-placed one
    for row in got["entered"][:3]:
        y = np.array([o[t + 4] / o[t + 1 + row["opens_waited"]] - 1 for t in every])
        yes = np.array(every) % 3 == 0
        assert row["mean_difference"] == pytest.approx(y[yes].mean() - y[~yes].mean())
        assert row["rank_correlation"] == pytest.approx(spearman(signal[every], y))
    assert got["entered"][3]["rank_correlation"] is None and got["entered"][3]["bars_that_can_enter"] == 0     # over by then


@pytest.mark.parametrize("window, horizon", [("bars", 6), ("to_close", None), ("overnight", None)])
def test_delay_on_five_minute_bars_keeps_the_exit_too(window, horizon):
    m = hand_market()
    n, (o, to_close) = len(m), (m.column("AAA", "open"), m.clock["to_close"])
    signal = np.random.default_rng(1).normal(size=n)
    for entry in ("by_hand", "next_open"):
        spec = OutcomeSpec("forward_return", "AAA", horizon, None, window, entry=entry)
        got = payoff.fuller_reply(m, signal, spec, 0, 3, 7, 50)["delay"]
        enter, leave = return_window(m, spec)
        assert [(r["opens_waited"], r["by_hand"]) for r in got["entered"]] == [(0, False), (1, True), (2, False), (5, False)]
        rows = {}
        for wait in (0, 1, 2, 5):
            for t in range(n):
                last = t + to_close[t]
                into = t + 1 + wait
                if wait == spec.placement_bars and window == "bars":
                    into = min(into, last + 1)        # by hand, no fill left today: the next session's first open
                if window != "bars" and into > last:
                    continue
                into = last if window == "overnight" else into
                if 0 <= enter[t] and leave[t] < n and into < leave[t]:
                    rows.setdefault(wait, {})[t] = o[leave[t]] / o[into] - 1
        common = sorted(set.intersection(*(set(r) for r in rows.values())))
        assert got["bars"] == len(common)
        for row in got["entered"]:
            y = [rows[row["opens_waited"]][t] for t in common]
            assert row["rank_correlation"] == pytest.approx(spearman(signal[common], np.array(y)))
            assert row["bars_that_can_enter"] == len(rows[row["opens_waited"]])


def test_waits_over_the_end_of_a_session_stay_apart():
    """A signal at a session's last bar, 77: the exit is at 81, and each wait counts its opens."""
    signal, o = quick_market(3, 0.0, 0.0)
    m = five_minutes(o)
    spec = OutcomeSpec("forward_return", "AAA", 3, None, "bars", entry="next_open")
    got = {wait: payoff._entered(m, spec, wait)[77] for wait in (0, 1, 2, 5)}
    assert got[0] == pytest.approx(o[81] / o[78] - 1) == outcome_values(m, spec)[77]
    assert got[1] == got[0]                           # by hand: the order waits for that same first open
    assert got[2] == pytest.approx(o[81] / o[80] - 1) and np.isnan(got[5])


def quick_market(sessions, first, later, seed=5):
    """Five-minute opens of whole sessions; the signal of a bar moves the price by `first` over the
    bar after the next open and by `later` over the one after that."""
    rng = np.random.default_rng(seed)
    n = 78 * sessions
    signal = rng.normal(size=n)
    move = rng.normal(0, 0.001, n)                    # from the open of bar t to the open of bar t + 1
    move[1:] += first * signal[:-1]
    move[2:] += later * signal[:-2]
    o = 100 * np.exp(np.concatenate(([0.0], np.cumsum(move)[:-1])))
    return signal, o


def five_minutes(o):
    n = len(o)
    slot, close = np.arange(n) % 78, np.append(o[1:], o[-1])
    prices = {"open": o, "close": close, "high": np.maximum(o, close), "low": np.minimum(o, close)}
    arrays = {f: prices.get(f.removeprefix("raw_"), np.ones(n))[:, None].copy() for f in FIELDS}
    return MarketData(np.arange(n), False, ["AAA"], arrays, "disguised",
                      clock={"session": np.arange(n) // 78, "since_open": slot + 1, "to_close": 77 - slot})


@pytest.mark.parametrize("first, later, claim, fast", [
    (0.0005, 0.0, None, True), (0.0005, 0.0, "payoff", True), (0.0005, 0.0005, None, False), (0.0, 0.0005, None, False),
    (0.0, 0.0, None, False)])
def test_needs_fast_action_says_that_the_effect_is_gone_by_hand(first, later, claim, fast):
    signal, o = quick_market(40, first, later)
    m = five_minutes(o)
    for entry in ("by_hand", "next_open"):
        spec = OutcomeSpec("forward_return", "AAA", 3, None, "bars", claim, entry=entry)
        got = payoff.fuller_reply(m, signal, spec, 0, 10, 7, 200)["delay"]
        assert got["needs_fast_action"] is fast
    # a window that is over before an order placed by hand could fill
    spec = OutcomeSpec("forward_return", "AAA", 1, None, "bars", claim, entry="next_open")
    got = payoff.fuller_reply(m, signal, spec, 0, 10, 7, 200)["delay"]
    assert got["needs_fast_action"] is (first > 0) and got["entered"][1]["rank_correlation"] is None


def first(*args):
    """An outcome as it was measured before returns began at a price an order can get."""
    return OutcomeSpec(*args, definition=FIRST_DEFINITION)


def reply_5m(m, signal, window, kind="forward_return", horizon=None, definition=DEFINITION):
    spec = OutcomeSpec(kind, "AAA", horizon, None, window, definition=definition)
    return payoff.fuller_reply(m, np.asarray(signal, dtype=float), spec, 0, 3, 7, 50)


# ---------- the way there ----------

def test_the_worst_drop_and_best_gain_by_hand():
    opens = [100.0, 100, 104, 90, 95, 97, 99]
    lows, highs = [99.0, 98, 80, 85, 94, 96, 98], [101.0, 105, 106, 96, 97, 100, 101]
    m = market_of({"AAA": opens, "BBB": opens}, opens={"AAA": np.array(opens)}, lows=lows, highs=highs)
    drop, gain = payoff.extremes(m, OutcomeSpec("forward_return", "AAA", 2))
    # bar 0 enters at 100 (bar 1), holds bars 1 and 2, leaves at the open of bar 3, 90
    assert drop[0] == pytest.approx(80 / 100 - 1) and gain[0] == pytest.approx(106 / 100 - 1)
    # bar 1 enters at 104, holds bars 2 and 3; bar 4's low is not in the window
    assert drop[1] == pytest.approx(80 / 104 - 1) and gain[1] == pytest.approx(106 / 104 - 1)
    # bar 2 enters at 90, holds bars 3 and 4
    assert drop[2] == pytest.approx(85 / 90 - 1) and gain[2] == pytest.approx(97 / 90 - 1)
    assert np.isnan(drop[4:]).all() and np.isnan(gain[4:]).all()       # no outcome, so neither
    # without bar 2, bar 0 sees bar 1 and its exit only; bar 1 has no entry
    m = market_of({"AAA": opens, "BBB": opens}, opens={"AAA": np.array(opens)}, lows=lows, highs=highs, drop={"AAA": [2]})
    drop, gain = payoff.extremes(m, OutcomeSpec("forward_return", "AAA", 2))
    assert drop[0] == pytest.approx(90 / 100 - 1) and gain[0] == pytest.approx(0.05) and np.isnan(drop[1])


def test_the_way_there_of_a_pair_is_the_difference_of_the_two_returns_at_each_close():
    a, b = np.array([10.0, 11, 9, 12, 12, 13]), np.array([20.0, 20, 22, 21, 20, 20])
    m = market_of({"AAA": a, "BBB": b}, opens={"AAA": a, "BBB": b})
    spec = OutcomeSpec("forward_relative_return", "AAA", 2, "BBB")
    drop, gain = payoff.extremes(m, spec)
    steps = [a[j] / a[1] - b[j] / b[1] for j in (1, 2, 3)]
    assert drop[0] == pytest.approx(min(steps)) and gain[0] == pytest.approx(max(steps))


def test_the_way_there_on_five_minute_bars_under_the_first_definition():
    m, OutcomeSpec = hand_market(), first
    o, c, low, high = (m.column("AAA", f) for f in ("open", "close", "low", "high"))
    t, close = at(1, 30), at(1, 41)
    drop, gain = payoff.extremes(m, OutcomeSpec("forward_return", "AAA", None, None, "to_close"))
    assert drop[t] == pytest.approx(low[t + 1:close + 1].min() / o[t + 1] - 1)
    assert gain[t] == pytest.approx(high[t + 1:close + 1].max() / o[t + 1] - 1) and np.isnan(gain[close])
    drop, gain = payoff.extremes(m, OutcomeSpec("forward_return", "AAA", None, None, "overnight"))
    assert drop[t] == 0.0 and gain[t] == pytest.approx(o[close + 1] / c[close] - 1)
    drop, _ = payoff.extremes(m, OutcomeSpec("forward_return", "AAA", 20, None, "bars"))        # into the next session
    assert drop[t] == pytest.approx(min(low[t + 1:t + 21].min(), o[t + 21]) / o[t + 1] - 1)


def test_the_implied_figures_are_the_line_on_trailing_volatility():
    n = 200
    m = market_of({"AAA": random_walk(n, 8, vol=0.02), "BBB": random_walk(n, 9)})
    spec = OutcomeSpec("forward_return", "AAA", 3)
    signal = np.random.default_rng(1).normal(size=n)
    got = reply(m, signal, spec)["path"]
    drop, _ = payoff.extremes(m, spec)
    vol = trailing_volatility(m.column("AAA", "close"))
    use = np.isfinite(drop) & np.isfinite(vol)
    slope, level = np.polyfit(vol[use], drop[use], 1)
    high, low = payoff.high_and_low(signal, np.isfinite(outcome_values(m, spec)))
    assert got["bars"] == use.sum() == n - 20 - 4
    assert got["high"]["worst_drop"] == pytest.approx(drop[high & use].mean())
    assert got["high"]["worst_drop_implied"] == pytest.approx((level + slope * vol[high & use]).mean())
    left = drop - level - slope * vol
    assert got["beyond_volatility"]["worst_drop"] == pytest.approx(left[high & use].mean() - left[low & use].mean())
    # a missing day leaves the known volatility of the days after it in place
    gap = market_of({"AAA": random_walk(n, 8, vol=0.02), "BBB": random_walk(n, 9)}, drop={"AAA": [100]})
    assert reply(gap, signal, spec)["path"]["bars"] == n - 20 - 4 - 2


# ---------- the smallest effect ----------

def test_the_smallest_effect_comes_from_numbers_of_windows_alone():
    got = payoff.smallest_effect(101, 25, 75, 0.02)
    assert got["windows"] == 101 and got["rank_correlation"] == pytest.approx(2.4865 / 10)
    assert got["mean_difference"] == pytest.approx(2.4865 * 0.02 * math.sqrt(1 / 25 + 1 / 75))
    assert payoff.smallest_effect(3, 1, 2, 0.02)["mean_difference"] is None
    n = 300
    m = market_of({"AAA": random_walk(n, 1), "BBB": random_walk(n, 2)})
    signal = np.arange(n) % 10 == 0
    got = reply(m, np.where(np.arange(n) < 100, NAN, signal), OutcomeSpec("forward_return", "AAA", 2), held_back=400)
    # usable from bar 100, 197 bars with an outcome; held back: 400 bars against 200 since bar 100
    own, held = got["smallest_effect"]["your_bars"], got["smallest_effect"]["held_back_bars"]
    assert own["windows"] == 98.5 and held["windows"] == 197.0
    assert held["mean_difference"] == pytest.approx(own["mean_difference"] / math.sqrt(2))
    assert "held_back_bars" not in reply(m, signal, OutcomeSpec("forward_return", "AAA", 2))["smallest_effect"]


# ---------- downside volatility ----------

def test_downside_volatility_counts_falls_only_and_is_zero_where_nothing_falls():
    c = np.array([100.0, 90, 99, 99, 110, 88])
    year = math.sqrt(252)
    f1, f5 = math.log(100 / 90), math.log(110 / 88)
    np.testing.assert_allclose(forward_downside_volatility(c, 1), [f1 * year, 0, 0, 0, f5 * year, NAN])
    np.testing.assert_allclose(forward_downside_volatility(c, 3),
                               [f1 * year / math.sqrt(3), 0, f5 * year / math.sqrt(3), NAN, NAN, NAN])
    changed = c.copy()
    changed[0] = 500.0                                         # bar 1's outcome holds nothing from before it
    assert forward_downside_volatility(changed, 3)[1] == 0 and np.isnan(forward_downside_volatility(c, 6)).all()
    m = market_of({"AAA": random_walk(60, 1), "BBB": random_walk(60, 2)}, drop={"AAA": [30]})
    spec = parse_outcome({"kind": "forward_downside_volatility", "symbol": "AAA", "horizon": 5}, m.symbols)
    got = outcome_values(m, spec)
    assert np.isnan(got[25:31]).all() and np.isfinite(got[[24, 31]]).all()                # a missing day
    old = replace(spec, definition=FIRST_DEFINITION)
    np.testing.assert_array_equal(baseline_values(m, old), trailing_volatility(m.column("AAA", "close")))
    assert baseline_name(old) == "trailing 20-bar realised volatility"
    # today's is made of moves both ways too: what volatility says, with weights of its own
    assert "both ways" in baseline_name(spec) and np.isfinite(baseline_values(m, spec)[20:]).all()


def test_downside_volatility_on_five_minute_bars():
    m = hand_market()
    c, o = m.column("AAA", "close").copy(), m.column("AAA", "open")
    fall = OutcomeSpec("forward_downside_volatility", "AAA", 6, None, "bars")
    assert (outcome_values(m, fall)[at(0, 5):at(0, 60)] == 0).all()                       # it only rises there
    m.arrays["close"][at(0, 10), m.symbols.index("AAA")] = 0.9 * c[at(0, 10)]
    r = np.diff(np.log(m.column("AAA", "close")), prepend=NAN)
    t = at(0, 7)
    want = math.sqrt(sum(min(x, 0.0) ** 2 for x in r[t + 1:t + 7]))
    assert outcome_values(m, fall)[t] == pytest.approx(want) and want > 0.1
    m.arrays["open"][at(1, 0), m.symbols.index("AAA")] = o[at(1, 0)] / 2                    # a fall overnight
    night = outcome_values(m, OutcomeSpec("forward_downside_volatility", "AAA", None, None, "overnight"))
    assert night[at(0, 3)] == pytest.approx(-math.log(m.column("AAA", "open")[at(1, 0)] / c[at(0, 77)]))
    assert night[at(1, 3)] == 0.0
    assert "forward_volatility" in baseline_name(replace(fall, definition=FIRST_DEFINITION))
    assert "both ways" in baseline_name(fall)


# ---------- the claim ----------

def test_the_claim_is_part_of_the_outcome_and_the_default_leaves_no_trace():
    doc = {"kind": "forward_return", "symbol": "AAA", "horizon": 5}
    plain = parse_outcome(doc, ["AAA", "BBB"])
    order = parse_outcome(dict(doc, claim="order"), ["AAA", "BBB"])
    paid = parse_outcome(dict(doc, claim="payoff"), ["AAA", "BBB"])
    assert plain == order and plain.as_dict() == doc and plain.key() == '["forward_return","AAA",5]'
    assert paid.as_dict() == dict(doc, claim="payoff") and paid.key() == '["forward_return","AAA",5,{"claim":"payoff"}]'
    assert target_of(paid.key()) == plain.key() == target_of(plain.key())
    assert target_of("forward_return:AAA:5") == "forward_return:AAA:5" and target_of(None) is None
    five = {"kind": "forward_relative_return", "symbol": "AAA", "symbol_b": "BBB", "window": "to_close", "claim": "payoff"}
    assert parse_outcome(five, ["AAA", "BBB"], interval="5m").as_dict() == five
    for interval, extra in (("1d", {"horizon": 5}), ("5m", {"window": "to_close"})):
        for bad in ({"kind": "forward_volatility", "claim": "payoff"}, {"kind": "forward_return", "claim": "mean"},
                    {"kind": "forward_return", "claim": None}, {"kind": "forward_return", "claim": ["payoff"]}):
            with pytest.raises(ValueError, match="claim"):
                parse_outcome({"symbol": "AAA", **extra, **bad}, ["AAA", "BBB"], interval=interval)
        assert set(outcome_menu(interval=interval)["claims"]) == {"order", "payoff"}


def card_of(claim=None, order=(0.1, [-0.1, 0.2]), paid=(0.01, [0.001, 0.02])):
    def block(own, span):
        return {"rank_correlation": order[0] if own else 0, "rank_correlation_range_90": order[1],
                "high_low": {"mean_difference": paid[0] if own else 0, "mean_difference_range_90": span}}
    outcome = {"kind": "forward_return", "symbol": "AAA", "horizon": 1, **({"claim": claim} if claim else {})}
    return {"outcome": outcome, "measurements": block(True, None), "unseen": {"measurements": block(False, paid[1])}}


def test_only_the_claimed_statistic_is_confirmed():
    assert confirmation(card_of())["status"] == confirmation(card_of("order"))["status"] == "unconfirmed"
    assert confirmation(card_of("payoff")) == {"status": CONFIRMED, "reason": None}
    strong_order = dict(order=(0.1, [0.05, 0.2]), paid=(0.01, [-0.01, 0.02]))
    assert confirmation(card_of(**strong_order))["status"] == CONFIRMED
    assert confirmation(card_of("payoff", **strong_order)) == {"status": "unconfirmed", "reason": "range includes zero"}
    assert confirmation(card_of("payoff", paid=(-0.01, [0.001, 0.02])))["reason"] == "opposite sign"
    for paid in ((0.01, None), (None, [0.001, 0.02]), (0.0, [0.001, 0.02])):
        assert confirmation(card_of("payoff", paid=paid))["reason"] == UNAVAILABLE
    empty = card_of("payoff")
    empty["unseen"]["measurements"]["high_low"] = None         # one value only on the held-back bars
    assert confirmation(empty)["reason"] == UNAVAILABLE
    assert chance_summary([card_of(), card_of("payoff"), empty]) == {
        "measured": 2, "confirmed": 1, "unavailable": 1, "expected_by_chance": sum(CHANCE_SHARE_BEFORE.values()),
        "chance_share": sum(CHANCE_SHARE_BEFORE.values()) / 2}      # cards from before rule 2


def test_the_handoff_page_shows_the_claim_and_the_statistic_it_is_judged_on(calibration_instance, capsys):
    ledger = Ledger(calibration_instance.ledger_dir)
    run(ledger, "f", unseen_through=3004, status="closed", ended="later")
    for claim, paid in (("payoff", (0.0123, [0.001, 0.02])), (None, (0.0123, [0.001, 0.02]))):
        trial = ledger.append_trial("f", dict(tool="test_signal", status="ok", trials=1), "def signal(data):\n    return 1\n")
        ledger.write_signal(dict(card_of(claim, paid=paid), run="f", store="disguised", title=str(claim), status="registered",
                                 trial_id=trial["id"], ancestry=[trial["id"]]), "def signal(data):\n    return 1\n")
    empty = card_of("payoff")
    empty["measurements"]["high_low"] = None
    ledger.write_signal(dict(empty, run="f", store="disguised", title="empty", status="registered", trial_id="t",
                             ancestry=[]), "def signal(data):\n    return 2\n")
    text = page(calibration_instance, capsys, "f")
    assert "`sig-0001` (payoff): claims a payoff, high minus low 0.0123 on finder bars, 0 on held-back bars; confirmed" in text
    assert "`sig-0002` (None): rank correlation 0.1 on finder bars, 0 on held-back bars; unconfirmed" in text
    assert "claims a payoff, high minus low null on finder bars" in text
    assert "**Claim**  payoff: the mean outcome" in text and "**Claim**  order: higher values" in text
    first, second = text.split("### sig-0001")[1].split("### sig-0002")
    assert first.index("high_low.mean_difference") < first.index("`rank_correlation`")
    assert "More measurements" not in first
    assert second.index("More measurements") < second.index("`high_low.mean_difference`")


# ---------- unchanged by default, and what is shown ----------

def test_the_standard_set_is_untouched_and_only_the_new_fields_are_rounded():
    from types import SimpleNamespace

    from engine.tools.signals import measure_on
    ctx = SimpleNamespace(cache={}, costs=None, settings={"bootstrap_seed": 1, "bootstrap_samples": 50})
    made = synthetic_market(400, seed=3)
    daily = build_market(made.bars, made.splits, made.dividends, "real")
    for m, spec in ((daily, OutcomeSpec("forward_return", "SC", 5)), (daily, OutcomeSpec("forward_volume", "SC", 5)),
                    (hand_market(), OutcomeSpec("forward_return", "AAA", None, None, "to_close"))):
        signal = np.random.default_rng(2).normal(size=len(m))
        spans = {} if m.clock is None else dict(zip(("sessions", "end_sessions"), session_spans(m, spec)))
        want = measure_signal(signal, outcome_values(m, spec), baseline_values(m, spec), m.labels(), m.calendar,
                              spec.horizon, None, seed=1, samples=50, **spans)
        got = measure_on(ctx, m, signal, spec)
        assert {k: got[k] for k in want} == want and set(got) - set(want) - {"move_size", "trading_cost"} == set(payoff.ADDED)
        assert ("move_size" in got) == ("trading_cost" in got) == (spec.kind == "forward_return")
        shown = payoff.displayed(got)
        assert {k: shown[k] for k in want} == want
        assert shown["high_low"]["high"]["mean"] == float(f"{got['high_low']['high']['mean']:.4g}")
        assert (got["path"] is None) == (spec.kind == "forward_volume")
    assert payoff.displayed(None) is None and payoff.displayed({"rank_correlation": 1 / 3}) == {"rank_correlation": 1 / 3}


# ---------- chance, power and two traps ----------

OWN, HELD = 1512, 504


def clustered(rng, n):
    """Fat-tailed returns whose volatility clusters, and that volatility."""
    level, steps = np.empty(n), rng.normal(size=n) * 0.6 * math.sqrt(1 - 0.97**2)
    level[0] = 0.6 * rng.normal()
    for i in range(1, n):
        level[i] = 0.97 * level[i - 1] + steps[i]
    return np.exp(level) * rng.standard_t(4, size=n) / math.sqrt(2), np.exp(level)


def judged(signal, y, horizon, claim="payoff", samples=1000):
    """The card's confirmation, with the finder's bars first and the held-back bars after them."""
    def measured(part, own):
        x, z = signal[part], y[part].copy()
        if own:
            z[len(z) - horizon - 1:] = NAN                    # the cap: the last windows have no outcome
        usable = np.isfinite(x) & np.isfinite(z)
        sides = payoff.high_and_low(x, usable)
        if sides is None:                                     # it never fires there
            return {"high_low": None}
        high, low = sides
        span = None if own else payoff.difference_range(z, high, low, np.arange(len(z)), max(10, 2 * horizon), 1, samples)
        out = {"high_low": {"mean_difference": z[high].mean() - z[low].mean(), "mean_difference_range_90": span}}
        if claim == "order":
            from engine.measure import bootstrap_range
            out.update(rank_correlation=spearman(x[usable], z[usable]), rank_correlation_range_90=None if own else
                       bootstrap_range(x[usable], z[usable], max(10, horizon), 1, 200))
        return out
    return confirmation({"outcome": {"claim": claim}, "measurements": measured(slice(0, OWN), True),
                         "unseen": {"measurements": measured(slice(OWN, OWN + HELD), False)}})["status"] == CONFIRMED


@pytest.mark.parametrize("horizon", [1, 5, 20])
def test_a_payoff_claim_with_nothing_behind_it_is_confirmed_about_as_often_as_chance(horizon):
    """400 markets of fat-tailed returns with clustered volatility for each horizon: a signal that
    fires on 5% of days, one that fires on the 5% of days with the highest volatility known (only
    volatility is predictable: trap 1), and that volatility itself. The wider study is in
    docs/measurements.md."""
    markets, confirmed = 400, np.zeros(3)
    for seed in range(markets):
        rng = np.random.default_rng([seed, horizon])
        r, level = clustered(rng, OWN + HELD)
        y = forward_return(50 * np.exp(0.01 * np.concatenate(([0.0], np.cumsum(r)))), horizon)[:OWN + HELD]
        known = level * np.exp(0.3 * rng.normal(size=len(level)))
        signals = (rng.random(len(r)) < 0.05).astype(float), (known > np.quantile(known, 0.95)).astype(float), known
        confirmed += [judged(s, y, horizon) for s in signals]
    bound = markets * CHANCE_SHARE + 3 * math.sqrt(markets * CHANCE_SHARE * (1 - CHANCE_SHARE))        # 33 of 400
    assert (confirmed <= bound).all() and confirmed.sum() >= 0.02 * 3 * markets, confirmed


def test_a_few_large_gains_among_many_small_losses_can_be_confirmed_as_a_payoff():
    paid = order = 0
    for seed in range(100):
        rng = np.random.default_rng(seed)
        fires = rng.random(OWN + HELD) < 0.1
        y = np.where(fires, np.where(rng.random(len(fires)) < 0.15, 4.0, -0.3), rng.normal(size=len(fires)))
        paid += judged(fires.astype(float), y, 1)
        order += judged(fires.astype(float), y, 1, "order") and spearman(fires[:OWN].astype(float), y[:OWN]) > 0
    # over 1,000 markets: 40% as a payoff. As an order about 16% are confirmed, nearly all of them for the
    # wrong side (most outcomes on these days are small losses), and under 1% for the right one
    assert paid >= 28 and order <= 3, (paid, order)


def test_trap_1_the_worst_drop_shows_nothing_beyond_volatility_where_only_volatility_is_predictable():
    raw, left, clear = [], [], 0
    for seed in range(30):
        made = synthetic_market(1512, seed=seed)
        m = build_market(made.bars, made.splits, made.dividends, "real")
        r = pd.Series(np.log(m.column("SC", "close"))).diff()
        got = reply(m, r.rolling(10).std().to_numpy(), OutcomeSpec("forward_return", "SC", 5))["path"]
        raw.append(got["high"]["worst_drop"] - got["low"]["worst_drop"])
        left.append(got["beyond_volatility"]["worst_drop"])
        low, high = got["beyond_volatility"]["worst_drop_range_90"]
        clear += low > 0 or high < 0
    assert np.mean(raw) < -0.005 and abs(np.mean(left)) < 0.15 * abs(np.mean(raw)) and clear <= 6, (raw, left, clear)


def test_trap_2_an_effect_over_before_the_next_open_shows_nothing_at_any_delay():
    rng = np.random.default_rng(12)
    n = 3000
    signal = rng.normal(size=n)
    gap = 0.01 * np.concatenate(([0.0], signal[:-1])) + rng.normal(0, 0.002, n)         # all of it by the next open
    day = rng.normal(0, 0.01, n)
    close = 50 * np.exp(np.cumsum(gap + day))
    opens = close / np.exp(day)
    m = market_of({"AAA": close, "BBB": close}, opens={"AAA": opens})
    assert spearman(signal[:-1], (opens[1:] / close[:-1])) > 0.9
    got = reply(m, signal, OutcomeSpec("forward_return", "AAA", 1))
    limit = 3 / math.sqrt(n)
    assert abs(got["delay"]["entered"][0]["rank_correlation"]) < limit
    assert all(row["rank_correlation"] is None for row in got["delay"]["entered"][1:])      # one bar: over by then
    low, high = got["high_low"]["mean_difference_range_90"]
    assert low < 0 < high


def test_windows_are_counted_on_each_side():
    bars = np.array([0, 1, 2, 10, 11, 30])
    assert payoff._side(np.arange(6.0), bars, bars + 4)["separate_windows"] == 3 == independent_windows(bars, bars + 4)
