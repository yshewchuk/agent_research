"""The finder's tools on five-minute bars, end to end, on a made-up market.

The market (engine/intraday_market.py) runs from November 2018 to January 2021 on the exchange's
real schedule, with three early closes a year. PLT carries a planted effect: the return over its
last half hour follows the return over its first half hour. THN trades thinly and misses about one
bar in five. EVT pays a dividend and splits. The blocks are shortened to fit: discovery is 2019,
the signal test 2020, and the strategy test starts in 2021; the bars before and after are there
to show that a run never gets them.

Submitted code runs in the sandbox, so these tests need Landlock and seccomp; elsewhere they are
skipped with the reason shown. The tests that use `inst` share one instance and run in order.
"""
import json
from datetime import date

import pandas as pd
import pyarrow.parquet as pq
import pytest

from engine import tools
from engine.config import Instance
from engine.confirmation import CONFIRMED
from engine.instance import init_instance
from engine.ledger import Ledger
from engine.lookahead import registration_bands, run_lookahead_test, test_bands
from engine.runs import RunError, end_run, open_run, start_run
from engine.sandbox import lockdown
from engine.storage import open_storage
from engine.intraday_market import Fund, make_market, write_market
from tests.stores import set_config

SUPPORT = lockdown.support()
pytestmark = [pytest.mark.heavy, pytest.mark.skipif(
    not SUPPORT["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(SUPPORT["missing"]))]

BLOCKS = {"discovery_start": "2019-01-01", "signal_test_start": "2020-01-01", "strategy_test_start": "2021-01-01"}
PLANTED = '''def signal(data):
    c = data.clock()
    o = data.series("PLT", "open")
    cl = data.series("PLT", "close")
    first_open = o.where(c["bars_since_open"] == 1).groupby(c["session"]).transform("first")
    at_six = cl.where(c["bars_since_open"] == 6).groupby(c["session"]).transform("first")
    return (at_six / first_open - 1).where(c["bars_to_close"] == 6)
'''
TO_CLOSE = {"kind": "forward_return", "symbol": "PLT", "window": "to_close"}
CARD = {"title": "First half hour, last half hour", "predicts": "PLT's last half hour", "reason": "made up"}
# each reads something the bar cannot know when it ends
PEEKS = {
    "the next bar": '''def signal(data):
    close = data.series("PLT", "close")
    return close.shift(-1) / close - 1
''',
    "the session's close, read during the session": '''def signal(data):
    c = data.clock()
    close = data.series("PLT", "close")
    return close.groupby(c["session"]).transform("last") / close - 1
''',
    "the next session's open, read at the close": '''def signal(data):
    c = data.clock()
    return (data.series("PLT", "open").shift(-1) / data.series("PLT", "close") - 1).where(c["bars_to_close"] == 0)
''',
    "a mean over the whole session": '''def signal(data):
    c = data.clock()
    close = data.series("PLT", "close")
    return close - close.groupby(c["session"]).transform("mean")
''',
}


@pytest.fixture(scope="module")
def inst(tmp_path_factory) -> Instance:
    inst = Instance(init_instance(tmp_path_factory.mktemp("intraday") / "inst", "research"))
    funds = {"PLT": Fund(planted=0.5), "THN": Fund(missing=0.2, start=20.0, volume=2000.0),
             "EVT": Fund(start=80.0, dividends=[(date(2019, 6, 3), 0.5), (date(2020, 6, 1), 0.5)],
                         splits=[(date(2019, 9, 3), 1, 2)])}
    bars, daily, splits, dividends = make_market(funds, date(2018, 11, 1), date(2021, 1, 29), seed=1)
    write_market(inst, bars, daily, splits, dividends, blocks=BLOCKS, cap_date="2019-12-31")
    set_config(inst, "research", bootstrap_samples=200, finder_unseen_bars=0)
    return inst


@pytest.fixture(scope="module")
def run(inst):
    record = start_run(inst, open_storage(inst), "finder", "intraday")
    yield record
    end_run(inst, record["id"])


def _bars_in(folder) -> pd.DataFrame:
    files = sorted(folder.glob("*.parquet"))
    return pd.concat([pq.read_table(f).to_pandas() for f in files], ignore_index=True)


def test_a_finder_run_holds_the_discovery_block_and_nothing_else(inst, run):
    assert run["store"] == "intraday" and run["interval"] == "5m"
    assert (run["cap"], run["unseen_through"]) == ("2019-12-31", "2020-12-31")
    assert run["blocks"] == {"discovery": ["2019-01-01", "2019-12-31"], "signal_test": ["2020-01-01", "2020-12-31"],
                             "strategy_test_start": "2021-01-01"}
    ctx = open_run(inst, run["id"])
    bars = _bars_in(ctx.workdir / "bars_5m")
    assert set(bars["date"].astype(str).str[:4]) == {"2019"}                 # cut physically, both ends
    assert not (ctx.workdir / "bars_daily").exists()
    assert ctx.market.label(len(ctx.market) - 1) == "2019-12-31 16:00"


def test_developers_see_both_blocks_but_evaluation_stays_closed(inst):
    record = start_run(inst, open_storage(inst), "developer", "intraday")
    assert record["cap"] == "2020-12-31" and record["unseen_through"] is None
    ctx = open_run(inst, record["id"])
    bars = _bars_in(ctx.workdir / "bars_5m")
    assert set(bars["date"].astype(str).str[:4]) == {"2019", "2020"}
    assert ctx.market.label(len(ctx.market) - 1) == "2020-12-31 16:00"
    end_run(inst, record["id"])
    with pytest.raises(RunError, match="not been calibrated"):
        start_run(inst, open_storage(inst), "evaluator", "intraday")


def test_list_universe_says_what_the_bars_are(inst, run):
    r = tools.list_universe(inst, run["id"])["result"]
    assert r["track"] == "intraday" and r["bars"]["interval"] == "5m" and r["bars"]["short_sessions"] == 3
    assert r["days"]["last"] == "2019-12-31 16:00" and r["cap"] == "2019-12-31"
    symbols = {s["symbol"]: s for s in r["symbols"]}
    assert symbols["PLT"]["share_of_scheduled_bars"] == 1.0
    assert 0.7 < symbols["THN"]["share_of_scheduled_bars"] < 0.9 and symbols["THN"]["sessions"] == 252
    assert "2020-01-01 to 2020-12-31" in r["blocks"]["signal_test"]
    assert "clock(bars=None)" in r["interface"]["data"]
    assert {w for k in r["outcome_menu"]["kinds"] for w in k["windows"]} == {"bars", "to_close", "overnight"}
    assert "2020-0" not in json.dumps({k: v for k, v in r.items() if k != "blocks"})


def test_explore_and_chart_work_on_the_bars(inst, run):
    e = tools.explore(inst, run["id"], {"code": "def explore(data):\n"
                                        "    c = data.clock()\n"
                                        "    thin = data.series('THN', 'close')\n"
                                        "    return {'bars': len(c), 'short': int((c['bars_to_close'] + c['bars_since_open']"
                                        " < 78).sum()), 'thin_missing': int(thin.isna().sum()), 'last': str(data.now)}\n"})
    assert e["status"] == "ok", e
    table = dict(zip(e["result"]["table"]["index"], (row[0] for row in e["result"]["table"]["rows"])))
    assert table["bars"] == 252 * 78 - 3 * 36 and table["short"] == 3 * 42 and table["thin_missing"] > 1000
    assert table["last"] == "2019-12-31 16:00:00" and "five-minute" in e["result"]["bars_are"]
    c = tools.chart(inst, run["id"], {"series": [{"symbol": "PLT"}, {"symbol": "THN"}], "rebase": True, "bars": 780})
    assert c["status"] == "ok", c
    assert c["result"]["series"][0]["last_day"] == "2019-12-31 16:00" and "five-minute" in c["result"]["bars_are"]


@pytest.mark.parametrize("what", list(PEEKS))
def test_code_that_reads_a_bar_before_it_ends_is_refused(inst, run, what):
    r = tools.test_signal(inst, run["id"], {"code": PEEKS[what], "outcome": dict(TO_CLOSE)})
    assert r["status"] == "rejected" and r["rejection"]["check"] == "look_ahead", (what, r)


@pytest.mark.parametrize("what", ["the session's close, read during the session",
                                  "the next session's open, read at the close"])
def test_the_registration_screen_catches_a_peek_within_or_past_a_session(inst, run, what):
    """The registration's denser screen, as register_signal runs it: half its cut-offs end inside
    a session and half at a session's close, so both peeks are caught."""
    ctx = open_run(inst, run["id"])
    test = run_lookahead_test(ctx.runner, PEEKS[what], ctx.data, edges=registration_bands(16))
    assert not test.passed and test.bars_differing > 0
    to_close = ctx.market.clock["to_close"]
    ends = sum(1 for c in test.cutoffs if to_close[c] == 0)
    assert ends >= 8 and len(test.cutoffs) - ends >= 8


@pytest.mark.parametrize("what", ["the session's close, read during the session",
                                  "the next session's open, read at the close"])
def test_one_band_still_has_both_kinds_of_cut_off(inst, run, what):
    """The smallest setting the engine accepts (lookahead_bands: 1) draws one cut-off. It is used
    for both kinds, so neither peek passes."""
    ctx = open_run(inst, run["id"])
    test = run_lookahead_test(ctx.runner, PEEKS[what], ctx.data, edges=test_bands(1))
    to_close = ctx.market.clock["to_close"]
    assert sum(1 for c in test.cutoffs if to_close[c] == 0) >= 1
    assert sum(1 for c in test.cutoffs[:-1] if to_close[c] > 0) >= 1
    assert not test.passed and test.bars_differing > 0


@pytest.fixture(scope="module")
def planted(inst, run):
    """The planted effect, tested and registered once: (test_signal's reply, register_signal's)."""
    tested = tools.test_signal(inst, run["id"], {"code": PLANTED, "outcome": dict(TO_CLOSE)})
    assert tested["status"] == "ok", tested
    reg = tools.register_signal(inst, run["id"], dict(CARD, trial_id=tested["trial_id"]))
    assert reg["status"] == "ok", reg
    return tested, reg


def test_the_planted_effect_is_found_and_confirmed_without_the_finder_being_told(inst, run, planted):
    tested, reg = planted
    m = tested["result"]["measurements"]
    assert m["usable_sessions"] == 252 and m["usable_bars"] == 252 and m["independent_observations"] == 252
    assert m["rank_correlation"] > 0.3 and m["rank_correlation_range_90"][0] > 0.2
    assert m["bootstrap"]["block_unit"] == "sessions" and tested["result"]["outcome"] == TO_CLOSE
    assert "time of day" in tested["result"]["baseline"]
    reply = json.dumps(reg)
    assert "confirm" not in reply and set(reg["result"]["unseen"]) == {"from", "through", "note"}
    card = Ledger(inst.ledger_dir).read_signal(reg["result"]["signal_id"])
    assert card["store"] == "intraday" and card["outcome_key"] == '["forward_return","PLT",null,"to_close"]'
    assert card["confirmation"] == {"status": CONFIRMED, "reason": None}
    later = card["unseen"]
    assert (later["first_day"], later["last_day"]) == ("2020-01-02", "2020-12-31")
    assert later["measurements"]["usable_sessions"] == 253 and later["measurements"]["rank_correlation"] > 0.15
    # the signal-test copy was cut at both ends of the blocks: nothing of 2018 or 2021 was ever copied
    ctx = open_run(inst, run["id"])
    held = _bars_in(ctx.workdir / "_unseen" / "bars_5m")
    assert held["date"].astype(str).max() == "2020-12-31" and held["date"].astype(str).min() == "2019-01-02"
    listed = tools.search_ledger(inst, run["id"])
    assert "confirm" not in json.dumps(listed) and str(later["measurements"]["rank_correlation"]) not in json.dumps(listed)


def test_the_same_signal_again_is_a_duplicate_within_the_track(inst, run, planted):
    tested = tools.test_signal(inst, run["id"], {"code": PLANTED + "\n# again\n", "outcome": dict(TO_CLOSE)})
    assert tested["result"]["measurements"]["registered"]["compared"] == 1
    reg = tools.register_signal(inst, run["id"], dict(CARD, trial_id=tested["trial_id"]))
    assert reg["result"]["status"] == "duplicate"


def test_a_signal_of_the_daily_track_is_never_compared_with_one_of_the_five_minute_track(inst, run, planted):
    daily = start_run(inst, open_storage(inst), "finder", "curated")
    try:
        code = "def signal(data):\n    return data.series('PLT').pct_change(5)\n"
        tested = tools.test_signal(inst, daily["id"], {"code": code, "outcome": {
            "kind": "forward_return", "symbol": "PLT", "horizon": 5}})
        assert tested["status"] == "ok", tested
        assert tested["result"]["measurements"]["registered"]["compared"] == 0
        reg = tools.register_signal(inst, daily["id"], dict(CARD, trial_id=tested["trial_id"]))
        assert reg["status"] == "ok" and reg["result"]["status"] == "registered"
    finally:
        end_run(inst, daily["id"])
    again = tools.test_signal(inst, run["id"], {"code": PLANTED + "\n# a third time\n", "outcome": dict(TO_CLOSE)})
    assert again["result"]["measurements"]["registered"]["compared"] == 1


LATER_ONLY = {
    "the next bar": "(close.shift(-1) / close - 1)",
    "the next session's open, at the close": "(open_.shift(-1) / close - 1).where(c['bars_to_close'] == 0)",
}


@pytest.mark.parametrize("what", list(LATER_ONLY))
def test_a_signal_that_reads_later_bars_only_in_the_signal_test_block_is_refused_at_registration(inst, run, what):
    n = len(open_run(inst, run["id"]).market)
    code = f'''def signal(data):
    c = data.clock()
    close, open_ = data.series("PLT", "close"), data.series("PLT", "open")
    s = close.pct_change(6)
    if len(close) > {n}:
        s.iloc[{n}:] = {LATER_ONLY[what]}.to_numpy()[{n}:]
    return s
'''
    tested = tools.test_signal(inst, run["id"], {"code": code, "outcome": {
        "kind": "forward_return", "symbol": "PLT", "window": "bars", "horizon": 6}})
    assert tested["status"] == "ok", tested
    reg = tools.register_signal(inst, run["id"], dict(CARD, trial_id=tested["trial_id"]))
    assert reg["status"] == "rejected" and reg["rejection"]["check"] == "read_later_data", reg


def test_a_five_minute_finder_closes_with_windows_in_its_overview(inst, planted):
    receipt = planted[1]["result"]
    assert receipt["needs_fast_action"] is False and not {"outcome", "measurements"} & set(receipt)
    set_config(inst, "research", closing_step=True, dead_ends=True)
    try:
        rid = start_run(inst, open_storage(inst), "finder", "intraday")["id"]
    finally:
        set_config(inst, "research", closing_step=False, dead_ends=False)
    try:
        code = ("def explore(data):\n    x = data.series('PLT').pct_change(6)\n"
                "    return study.screen(data, {'x': x}, {'kind': 'forward_return', 'symbol': ['PLT', 'THN'],"
                " 'window': ['bars', 'to_close'], 'horizon': 12})\n")
        assert tools.explore(inst, rid, {"code": code})["status"] == "ok"
        entry = {"tried": "The last half hour's move", "funds": ["PLT"], "outcome_kind": "forward_return", "horizon": "to_close", "seen": "No order."}
        shown = tools.close_session(inst, rid, {"dead_ends": [entry]})["result"]
        assert shown["overview"]["horizons_measured"] == {"forward_return": "12, to_close"} and shown["dead_ends_recorded"] == ["de-0001"]
        assert shown["overview"]["funds_never_read"] == "EVT" and "forward_group_return" not in json.dumps(shown)
        daily_only = tools.close_session(inst, rid, {"dead_ends": [dict(entry, outcome_kind="forward_group_return")]})
        assert "outcome_kind must be one of" in daily_only["rejection"]["message"]
        rows = tools.search_ledger(inst, rid, {"group": "dead_ends", "fund": "PLT"})["result"]["dead_ends"]["rows"]
        assert rows == [["de-0001", "forward_return PLT to_close", entry["tried"], entry["seen"]]]
    finally:
        end_run(inst, rid)
