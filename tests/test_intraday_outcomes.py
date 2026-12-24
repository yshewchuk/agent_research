"""Five-minute bars without the sandbox: the schedule, the blocks, outcomes worked out by hand at
a session boundary, on a half day and across a weekend, the session-based measurements, and how
often a search of noise is confirmed.

The hand-made market has three sessions: Wednesday 27 November 2019 (a full day), Friday 29
November (the day after Thanksgiving, a 13:00 close, so 42 bars) and Monday 2 December. Every
price is a round number made up here.
"""
import math
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from engine import intraday
from engine.config import ConfigError, Instance
from engine.confirmation import CHANCE_SHARE, CONFIRMED, confirmation
from engine.instance import init_instance
from engine.lookahead import session_cutoffs
from engine.measure import (
    bootstrap_range,
    independent_windows,
    measure_signal,
    session_bootstrap_range,
    spearman,
)
from engine.outcomes import (
    FIRST_DEFINITION,
    OutcomeSpec,
    baseline_values,
    outcome_values,
    parse_outcome,
    same_slot_baseline,
    session_spans,
)
from engine.runs import UnseenUnavailable, open_run, start_run
from engine.sessions import EXCHANGE_TZ
from engine.storage import open_storage
from engine.tools.signals import measure_on
from engine.intraday_market import Fund, make_market, write_market
from tests.stores import set_config

WED, FRI, MON = date(2019, 11, 27), date(2019, 11, 29), date(2019, 12, 2)
DIVIDEND = 0.5
FULL, HALF = 78, 42


def price(session: int, slot: int) -> tuple[float, float]:
    """(open, close) of bar `slot` (0-based) of session 0, 1 or 2, as traded."""
    o = 100.0 + 10.0 * session + 0.1 * slot
    return o, o + 0.05


def hand_bars(missing: dict[str, set] | None = None) -> pd.DataFrame:
    """AAA and BBB on the three sessions; `missing` names (session, slot) pairs a fund lacks."""
    missing = missing or {}
    rows = []
    for name, shift in (("AAA", 0.0), ("BBB", 50.0)):
        for s, (day, count) in enumerate(((WED, FULL), (FRI, HALF), (MON, FULL))):
            for i in range(count):
                if (s, i) in missing.get(name, set()):
                    continue
                o, c = price(s, i)
                end = pd.Timestamp(f"{day} 09:35", tz=EXCHANGE_TZ) + pd.Timedelta(minutes=5 * i)
                rows.append({"ticker": name, "date": day, "known_date": day, "bar_start": end - pd.Timedelta(minutes=5),
                             "bar_end": end, "regular_session": True, "open": o + shift, "high": c + shift + 0.1,
                             "low": o + shift - 0.1, "close": c + shift, "volume": 1000.0 + i, "vwap": o + shift,
                             "trades": 10})
    return pd.DataFrame(rows)


def hand_market(missing=None, dividends=()):
    div = pd.DataFrame(list(dividends), columns=["ticker", "known_date", "cash_amount"])
    splits = pd.DataFrame(columns=["ticker", "known_date", "split_from", "split_to"])
    return intraday.job_data(hand_bars(missing), splits, div).market()


def at(session: int, slot: int) -> int:
    """Position of bar `slot` of a session in the market."""
    return (0, FULL, FULL + HALF)[session] + slot


def spec(kind, window, horizon=None, symbol="AAA", symbol_b=None):
    """An outcome under the first definition, which cards registered then are still measured by.
    Returns between two fills are in tests/test_reachable_outcomes.py."""
    return OutcomeSpec(kind, symbol, horizon, symbol_b, window, definition=FIRST_DEFINITION)


# ---------- the schedule ----------

def test_the_schedule_has_78_bars_a_full_day_42_on_an_early_close_and_none_on_a_holiday():
    s = intraday.session_schedule(WED, MON)
    days = [date(1970, 1, 1) + pd.Timedelta(days=int(d)) for d in np.unique(s["session"])]
    assert days == [WED, FRI, MON]
    assert len(s["key"]) == FULL + HALF + FULL
    first = intraday.day_minutes(WED) + 9 * 60 + 35
    assert s["key"][0] == first and s["key"][FULL - 1] == intraday.day_minutes(WED) + 16 * 60
    assert s["key"][FULL + HALF - 1] == intraday.day_minutes(FRI) + 13 * 60
    assert (s["since_open"][0], s["to_close"][0]) == (1, 77)
    assert (s["since_open"][FULL], s["to_close"][FULL]) == (1, 41)
    assert (s["since_open"][FULL + HALF - 1], s["to_close"][FULL + HALF - 1]) == (42, 0)


def test_the_schedule_keeps_09_30_new_york_time_across_a_clock_change():
    s = intraday.session_schedule(date(2019, 3, 8), date(2019, 3, 11))     # the clocks went forward on the 10th
    firsts = s["key"][s["since_open"] == 1]
    assert list(firsts - np.array([intraday.day_minutes(date(2019, 3, 8)), intraday.day_minutes(date(2019, 3, 11))])) \
        == [9 * 60 + 35] * 2


def test_the_view_labels_bars_by_their_end_and_gives_the_clock():
    m = hand_market()
    view = m.view(at(1, 0))
    assert view.interval == "5m" and str(view.now) == "2019-11-29 09:35:00"
    clock = view.clock(2)
    assert list(clock["bars_since_open"]) == [78, 1] and list(clock["bars_to_close"]) == [0, 41]
    assert [str(t) for t in clock["bar_start"]] == ["2019-11-27 15:55:00", "2019-11-29 09:30:00"]
    assert [str(t.date()) for t in clock["session"]] == ["2019-11-27", "2019-11-29"]
    assert view.series("AAA", "raw_open", bars=1).iloc[0] == price(1, 0)[0]
    assert m.label(at(1, HALF - 1)) == "2019-11-29 13:00"
    assert not hasattr(m.view(0), "nothing") and type(m.view()).__name__ == "IntradayView"


def test_a_missing_bar_is_an_empty_row_and_nothing_is_filled_in():
    m = hand_market(missing={"AAA": {(2, 10)}})
    assert len(m) == FULL + HALF + FULL
    assert math.isnan(m.column("AAA", "close")[at(2, 10)]) and math.isnan(m.column("AAA", "open")[at(2, 10)])
    assert m.column("AAA", "close")[at(2, 11)] == pytest.approx(price(2, 11)[1])


# ---------- the blocks ----------

def test_the_blocks_default_to_the_template_and_must_be_in_order(tmp_path):
    inst = Instance(init_instance(tmp_path / "inst", "research"))
    b = intraday.blocks(inst)
    assert (b["discovery_start"], b["signal_test_start"], b["strategy_test_start"]) == (
        date(2017, 1, 1), date(2021, 1, 1), date(2023, 1, 1))
    assert (b["finder_cap"], b["signal_test_end"]) == (date(2020, 12, 31), date(2022, 12, 31))
    f = inst.config_dir / "data.yaml"
    f.write_text(f.read_text().replace('  discovery_start: "2017-01-01"', '').replace(
        '  signal_test_start: "2021-01-01"', '').replace('  strategy_test_start: "2023-01-01"', ''))
    assert intraday.blocks(inst)["finder_cap"] == date(2020, 12, 31)          # each optional
    set_config(inst, "data", intraday={"signal_test_start": "2016-06-01"})
    with pytest.raises(ConfigError, match="in order"):
        intraday.blocks(inst)
    set_config(inst, "data", intraday={"signal_test_start": "June 2021"})
    with pytest.raises(ConfigError, match="must be a date"):
        intraday.blocks(inst)


SHORT_BLOCKS = {"discovery_start": "2019-10-01", "signal_test_start": "2020-01-01", "strategy_test_start": "2020-04-01"}


def finder_run(tmp_path, last: date, drop_days=()):
    """A finder run on a small made-up store that ends on `last`, with every bar of `drop_days` removed."""
    inst = Instance(init_instance(tmp_path / "inst", "research"))
    bars, daily, splits, dividends = make_market({"AAA": Fund(), "THN": Fund(missing=0.2)}, date(2019, 9, 2), last,
                                                 seed=5)
    bars = bars[~bars["date"].isin(set(drop_days))]
    write_market(inst, bars, daily, splits, dividends, blocks=SHORT_BLOCKS, cap_date="2019-12-31")
    return open_run(inst, start_run(inst, open_storage(inst), "finder", "intraday")["id"])


def test_a_signal_test_block_the_store_does_not_cover_to_its_end_is_not_measured(tmp_path):
    ctx = finder_run(tmp_path, date(2020, 2, 28))
    with pytest.raises(UnseenUnavailable, match="whole signal-test block"):
        ctx.unseen_data()


def test_the_blocks_meet_at_the_cap_even_when_no_fund_traded_in_the_last_discovery_session(tmp_path):
    ctx = finder_run(tmp_path, date(2020, 3, 31), drop_days=[date(2019, 12, 31)])
    m = ctx.market
    assert m.label(len(m) - 1) == "2019-12-31 16:00" and np.isnan(m.column("AAA", "close")[-78:]).all()
    longer = ctx.unseen_data().market()
    assert np.array_equal(longer.keys[:len(m)], m.keys) and longer.session_label(len(m)) == "2020-01-02"
    assert longer.session_label(len(longer) - 1) == "2020-03-31"


# ---------- outcomes, by hand ----------

def test_next_bars_within_a_session_and_across_a_holiday_and_an_early_close():
    m = hand_market()
    y = outcome_values(m, spec("forward_return", "bars", 2))
    t = at(0, 9)
    assert y[t] == pytest.approx(price(0, 12)[0] / price(0, 10)[0] - 1)
    # the Wednesday's last bar: enter at Friday's first open, leave at Friday's second (Thursday is a holiday)
    y1 = outcome_values(m, spec("forward_return", "bars", 1))
    assert y1[at(0, 77)] == pytest.approx(price(1, 1)[0] / price(1, 0)[0] - 1)
    # entering at Wednesday's last bar and running on into Friday
    assert y[at(0, 76)] == pytest.approx(price(1, 1)[0] / price(0, 77)[0] - 1)
    # the early close: Friday's bar 40 runs into Monday, over the weekend
    assert y[at(1, 40)] == pytest.approx(price(2, 1)[0] / price(1, 41)[0] - 1)
    # windows past the end of the data have no outcome
    assert np.isnan(y[-3:]).all() and np.isfinite(y[-4])


def test_to_the_close_on_a_half_day_uses_the_last_five_minute_close():
    m = hand_market()
    y = outcome_values(m, spec("forward_return", "to_close"))
    t = at(1, 35)                      # Friday 12:30, six bars before the 13:00 close
    assert m.clock["to_close"][t] == 6
    last_close = price(1, HALF - 1)[1]
    assert y[t] == pytest.approx(last_close / price(1, 36)[0] - 1)
    # the official close (a few cents away, published after the session) is not what is measured
    assert y[t] != pytest.approx((last_close + 0.03) / price(1, 36)[0] - 1, abs=1e-6)
    assert math.isnan(y[at(1, HALF - 1)]) and math.isnan(y[at(0, FULL - 1)])     # no bar left in the session
    assert y[at(0, 0)] == pytest.approx(price(0, 77)[1] / price(0, 1)[0] - 1)


def test_overnight_across_a_holiday_and_a_weekend_with_a_dividend():
    m = hand_market(dividends=[("AAA", MON, DIVIDEND)])
    y = outcome_values(m, spec("forward_return", "overnight"))
    wed = price(1, 0)[0] / price(0, 77)[1] - 1
    assert y[at(0, 0)] == pytest.approx(wed) and y[at(0, 77)] == pytest.approx(wed)       # the same all day
    # Friday's 13:00 close to Monday's open, which went ex-dividend: the holder keeps the dividend
    assert y[at(1, 20)] == pytest.approx((price(2, 0)[0] + DIVIDEND) / price(1, 41)[1] - 1)
    assert np.isnan(y[at(2, 0):]).all()                    # no session after the last one
    vol = outcome_values(m, spec("forward_volatility", "overnight"))
    assert vol[at(1, 0)] == pytest.approx(abs(math.log((price(2, 0)[0] + DIVIDEND) / price(1, 41)[1])))
    with pytest.raises(ValueError, match="no overnight window"):
        parse_outcome({"kind": "forward_volume", "symbol": "AAA", "window": "overnight"}, ["AAA"], interval="5m")


def test_the_made_up_market_closes_and_thins_out_like_the_vendors_bars():
    """The test market reproduces two things the vendor's bars do: the official daily close is a
    few cents from the last five-minute close, and daily volume is more than the regular bars' sum;
    a thin fund misses bars on most sessions. The return to the close uses the five-minute close."""
    funds = {"LIQ": Fund(), "THN": Fund(missing=0.2)}
    bars, daily, splits, dividends = make_market(funds, date(2019, 11, 25), date(2019, 12, 6), seed=3)
    last = bars[bars["ticker"] == "LIQ"].groupby("date")["close"].last()
    official = daily[daily["ticker"] == "LIQ"].set_index("date")["close"]
    gap = (official - last).abs()
    assert (gap > 0).all() and gap.max() < 0.2
    volume = bars.groupby(["ticker", "date"])["volume"].sum()
    assert (daily.set_index(["ticker", "date"])["volume"] > volume).all()
    m = intraday.job_data(bars, splits, dividends).market()
    sessions = len(np.unique(m.clock["session"]))
    thin = np.isnan(m.column("THN", "close"))
    assert len(np.unique(m.clock["session"][thin])) == sessions and np.isnan(m.column("LIQ", "close")).sum() == 0
    y = outcome_values(m, spec("forward_return", "to_close", symbol="LIQ"))
    first = int(np.flatnonzero(m.clock["since_open"] == 1)[0])
    closing = first + int(m.clock["to_close"][first])
    assert y[first] == pytest.approx(m.column("LIQ", "close")[closing] / m.column("LIQ", "open")[first + 1] - 1)
    # a missing bar of the thin fund: no return entered there, no volatility over a window through it
    gap = int(np.flatnonzero(thin & (m.clock["since_open"] > 2))[0])
    assert np.isnan(outcome_values(m, spec("forward_return", "bars", 3, symbol="THN"))[gap - 1])
    assert np.isnan(outcome_values(m, spec("forward_volatility", "bars", 3, symbol="THN"))[gap - 2])


def test_volatility_volume_and_relative_returns_by_hand():
    m = hand_market()
    c = lambda s, i: price(s, i)[1]
    t = at(0, 76)
    vol = outcome_values(m, spec("forward_volatility", "bars", 2))
    assert vol[t] == pytest.approx(math.sqrt(math.log(c(0, 77) / c(0, 76)) ** 2 + math.log(c(1, 0) / c(0, 77)) ** 2))
    to_close = outcome_values(m, spec("forward_volatility", "to_close"))
    t = at(1, 39)
    assert to_close[t] == pytest.approx(math.sqrt(math.log(c(1, 40) / c(1, 39)) ** 2
                                                  + math.log(c(1, 41) / c(1, 40)) ** 2))
    volume = outcome_values(m, spec("forward_volume", "to_close"))
    assert volume[at(1, 38)] == pytest.approx((1039 + 1040 + 1041) / 3)
    assert outcome_values(m, spec("forward_volume", "bars", 3))[at(0, 76)] == pytest.approx((1077 + 1000 + 1001) / 3)
    rel = outcome_values(m, spec("forward_relative_return", "to_close", symbol_b="BBB"))
    t = at(2, 70)
    assert rel[t] == pytest.approx((c(2, 77) / price(2, 71)[0] - 1) - ((c(2, 77) + 50) / (price(2, 71)[0] + 50) - 1))


def test_a_missing_bar_leaves_every_window_that_reads_it_without_an_outcome():
    m = hand_market(missing={"AAA": {(2, 10)}})
    gap = at(2, 10)
    ret = outcome_values(m, spec("forward_return", "bars", 3))
    assert math.isnan(ret[gap - 1]) and math.isnan(ret[gap - 4])      # entry and exit at the missing open
    assert np.isfinite(ret[gap - 2]) and np.isfinite(ret[gap - 5]) and np.isfinite(ret[gap])
    vol = outcome_values(m, spec("forward_volume", "to_close"))
    assert np.isnan(vol[at(2, 0):gap]).all() and np.isfinite(vol[gap])
    assert np.isnan(outcome_values(m, spec("forward_volatility", "to_close"))[at(2, 0):gap + 1]).all()


def test_an_event_on_a_day_whose_first_bar_is_missing_moves_the_first_bar_observed():
    m = hand_market(missing={"BBB": {(2, 0)}}, dividends=[("BBB", MON, DIVIDEND)])
    close, raw = m.column("BBB", "close"), m.column("BBB", "raw_close")
    first = at(2, 1)
    assert close[first] / close[at(1, 41)] == pytest.approx((raw[first] + DIVIDEND) / raw[at(1, 41)])
    assert m.column("BBB", "dividend")[first] == DIVIDEND
    assert math.isnan(outcome_values(m, spec("forward_return", "overnight", symbol="BBB"))[at(1, 0)])


def test_the_same_slot_baseline_uses_only_windows_ended_by_the_bar():
    # three sessions of two bars, the outcome of each bar, and the last bar its window reads
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    since_open = np.array([1, 2, 1, 2, 1, 2])
    ends = np.array([1, 2, 3, 6, 5, 6])
    b = same_slot_baseline(values, ends, since_open, sessions=2, minimum=1)
    assert np.isnan(b[:2]).all()
    assert b[2] == 1.0 and b[3] == 2.0
    assert b[4] == 2.0                        # (1 + 3) / 2: both slot-1 windows had ended by bar 4
    assert b[5] == 2.0                        # bar 3's window ends at bar 6, after bar 5: only bar 1 counts
    assert np.isnan(same_slot_baseline(values, ends, since_open, sessions=2, minimum=2)[3])


def test_outcome_choices_on_five_minute_bars_name_a_window():
    symbols = ["AAA", "BBB"]
    s = parse_outcome({"kind": "forward_return", "symbol": "AAA", "window": "to_close"}, symbols, interval="5m")
    assert s.key() == '["forward_return","AAA",null,"to_close"]' and s.as_dict() == {
        "kind": "forward_return", "symbol": "AAA", "window": "to_close"}
    s = parse_outcome({"kind": "forward_return", "symbol": "AAA", "horizon": 6}, symbols, interval="5m")
    assert s.window == "bars" and s.key() == '["forward_return","AAA",6,"bars"]'
    assert parse_outcome({"kind": "forward_return", "symbol": "AAA", "horizon": 6}, symbols).key() == \
        '["forward_return","AAA",6]'                                        # daily keys are unchanged
    for bad, words in (({"kind": "forward_return", "symbol": "AAA", "window": "to_close", "horizon": 3}, "only used"),
                       ({"kind": "forward_return", "symbol": "AAA", "window": "bars"}, "horizon must be"),
                       ({"kind": "forward_return", "symbol": "AAA", "horizon": 79}, "from 1 to 78"),
                       ({"kind": "forward_return", "symbol": "AAA", "window": "noon"}, "window must be")):
        with pytest.raises(ValueError, match=words):
            parse_outcome(bad, symbols, interval="5m")


# ---------- measurements on sessions ----------

def test_the_session_bootstrap_is_the_block_bootstrap_of_sessions_with_every_draw_re_ranked():
    rng = np.random.default_rng(3)
    sessions = np.repeat(np.arange(30), rng.integers(1, 6, 30))
    x = np.round(rng.normal(size=len(sessions)), 1)          # ties, to check average ranks
    y = x + rng.normal(size=len(sessions))
    block, seed, samples = 4, 11, 50
    got = session_bootstrap_range(x, y, sessions, block, seed, samples)
    # by hand: draw the sessions the same way, repeat each drawn session's observations, rank again
    starts = np.random.default_rng(seed).integers(0, 30 - block + 1, size=(samples, math.ceil(30 / block)))
    values = []
    for row in starts:
        drawn = (row[:, None] + np.arange(block)).ravel()[:30]
        idx = np.concatenate([np.flatnonzero(sessions == s) for s in drawn])
        values.append(spearman(x[idx], y[idx]))
    assert got == pytest.approx(list(np.quantile(values, [0.05, 0.95])), abs=1e-12)
    assert session_bootstrap_range(x, y, sessions, 16, seed, samples) is None        # fewer than two blocks
    # with every observation its own session it is the daily bootstrap over bars
    assert session_bootstrap_range(x, y, np.arange(len(x)), 5, seed, samples) == pytest.approx(
        bootstrap_range(x, y, 5, seed, samples), abs=1e-12)


def test_independent_observations_are_windows_that_share_no_session():
    sessions = np.array([0, 0, 1, 1, 2, 3, 3, 5])
    ends = np.array([0, 0, 2, 2, 2, 4, 4, 6])
    assert independent_windows(sessions, ends) == 4          # bars 0, 2, 5 and 7


def test_measure_counts_sessions_and_years_on_five_minute_bars():
    m = hand_market()
    s = spec("forward_return", "bars", 1)
    sessions, ends = session_spans(m, s)
    assert list(np.unique(sessions)) == [0, 1, 2] and ends[at(0, 77)] == 1
    rng = np.random.default_rng(0)
    signal = rng.normal(size=len(m))
    out = measure_signal(signal, outcome_values(m, s), baseline_values(m, s), m.labels(), True, 1,
                         samples=20, sessions=sessions, end_sessions=ends)
    assert out["usable_bars"] == len(m) - 2 and out["usable_sessions"] == 3
    assert out["independent_observations"] == 3                # one window in each session
    assert out["rank_correlation_range_90"] is None             # three sessions are fewer than two blocks of ten
    assert out["bootstrap"] == {"samples": 20, "block_length": 10, "block_unit": "sessions"}
    assert out["stability"]["periods"] == [{"period": "2019", "usable_bars": len(m) - 2, "usable_sessions": 3,
                                            "rank_correlation": None, "partial_rank_correlation": None}]
    assert out["quintiles"]["counts"] and out["turnover"]["rank_autocorrelation_lag1"] is not None


def test_the_cut_offs_alternate_between_inside_a_session_and_at_its_close():
    since_open = np.array([1, 2, 3, 1, 2, 1, 2, 3, 4, 1, 2, 3])
    to_close = np.array([2, 1, 0, 1, 0, 3, 2, 1, 0, 2, 1, 0])
    # 2 is a close: moved inside; 3 is inside: moved to the close before; 7 stays inside; 8 is a
    # close and stays; 10, the second-to-last bar, always stays
    assert session_cutoffs([2, 3, 7, 8, 10], since_open, to_close) == [1, 2, 7, 8, 10]
    # in the first session there is no close before: the session's own close
    assert session_cutoffs([0, 1], since_open, to_close) == [0, 2]
    # one drawn cut-off (one band) is used for both kinds: 6 stays inside, and the close before it is 4
    assert session_cutoffs([6, 10], since_open, to_close) == [4, 6, 10]


# ---------- noise: a search confirms about as often as chance ----------

NOISE_SIGNALS = {
    # a value per bar, from what is known at the bar's end; several are constant through a session
    "previous session's return": lambda m, f: _previous_session_return(m, f),
    "return since the open": lambda m, f: _since_open(m, f),
    "last six bars": lambda m, f: np.log(m.column(f, "close")) - np.log(np.roll(m.column(f, "close"), 6)),
}


def _session_last(m, values):
    last = np.arange(len(m)) + m.clock["to_close"]
    return values[last]


def _previous_session_return(m, f):
    close = m.column(f, "close")
    day_close = _session_last(m, close)
    first = np.flatnonzero(m.clock["since_open"] == 1)
    out = np.full(len(m), np.nan)
    for a, b in zip(first[:-1], first[1:]):
        nxt = b + m.clock["to_close"][b] + 1
        if a > 0:
            out[b:nxt] = math.log(day_close[a] / close[a - 1]) if close[a - 1] > 0 else np.nan
    return out


def _since_open(m, f):
    o, c = m.column(f, "open"), m.column(f, "close")
    first = np.arange(len(m)) - m.clock["since_open"] + 1
    return c / o[first] - 1


MARKETS = 20


def test_a_search_of_noise_is_confirmed_about_as_often_as_chance():
    """Twenty made-up markets of two independent funds, with nothing to find. In each, six candidates
    predict one fund's return to the close or overnight from a signal of the other. Each is measured
    on a discovery half-year for its sign, and once on a signal-test year as register_signal
    measures it (engine/tools/signals.py, measure_on, with the template's 1,000 resamples), and
    confirmed by the rule in engine/confirmation.py. Every fund shares each session's volatility,
    and the bars of a session overlap in their outcomes, so a session's bars are far from
    independent."""
    ctx = SimpleNamespace(cache={}, costs=None, settings={"bootstrap_seed": 20240229, "bootstrap_samples": 1000})
    confirmed = naive = tried = 0
    for seed in range(MARKETS):
        funds = {"N0": Fund(beta=0.0, idio=0.0008, gap=0.004), "N1": Fund(beta=0.0, idio=0.0008, gap=0.004)}
        bars, _daily, splits, dividends = make_market(funds, date(2017, 7, 1), date(2018, 12, 31), seed=100 + seed,
                                                      session_vol=0.6)
        market = intraday.job_data(bars, splits, dividends).market()
        split = int(np.searchsorted(market.keys, intraday.day_minutes(date(2018, 1, 1))))
        for make in NOISE_SIGNALS.values():
            values = make(market, "N1")
            for window in ("to_close", "overnight"):
                s = spec("forward_return", window, symbol="N0")
                y = outcome_values(market, s)
                usable = np.isfinite(values[:split]) & np.isfinite(y[:split])
                rho = spearman(values[:split][usable], y[:split][usable])
                later = measure_on(ctx, market, values, s, start=split)
                card = {"measurements": {"rank_correlation": rho}, "unseen": {"measurements": later}}
                tried += 1
                confirmed += confirmation(card)["status"] == CONFIRMED
                # the same test with the bars taken as independent observations, ten-bar blocks
                # (each bar its own "session" makes the session bootstrap the daily one over bars)
                u = np.isfinite(values[split:]) & np.isfinite(y[split:])
                lo, hi = session_bootstrap_range(values[split:][u], y[split:][u], np.arange(u.sum()), 10,
                                                 samples=200)
                naive += (rho > 0 and lo > 0) or (rho < 0 and hi < 0)
    expected = CHANCE_SHARE * tried                             # 6 of 120
    # Over 3,000 such candidates on other seeds, 5.7% were confirmed (5% +- 0.8% by chance alone).
    # These 120 confirm 12: within three standard deviations of chance, and half as many as when
    # the bars are taken as independent (26 here).
    assert confirmed <= expected + 3 * math.sqrt(tried * CHANCE_SHARE * (1 - CHANCE_SHARE)), (confirmed, tried)
    assert naive >= 3 * expected and naive >= confirmed + 8, (naive, confirmed)
