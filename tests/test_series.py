"""Series: data that is read and never held (engine/series.py), end to end on made-up markets.

The market. Two funds on day numbers. `FOL` is a random walk, and two made-up series are built
from its own later returns, each published one trading day late (the value of day d is known on
day d + 1):

    LEAD  the value of day d is FOL's return of day d + 2, plus noise. Read honestly, the value on
          bar t is that of day t - 1, which is the return the outcome of bar t measures: the
          series leads the fund, and the lag is right.
    TRAP  the value of day d is FOL's return of day d + 1, plus noise. It would predict the
          outcome of its own day, but on that day nobody has it yet. Read honestly it says
          nothing; shifted back to its own date it is caught.

`YOUNG` is LEAD beginning late in the finder's data, and `UNBORN` begins after the finder's last
day. Submitted code runs in the sandbox, so the tests that call tools need Landlock and seccomp
and are skipped elsewhere; the tests that use the `inst` fixture share one instance and run in order.
"""
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from engine import series as series_rules
from engine import tools
from engine.agents.scoring import store_data
from engine.config import ConfigError, Instance
from engine.curated import load_index, read_dataset
from engine.instance import init_instance
from engine.ledger import Ledger
from engine.runner import JobData, runner_for, series_named
from engine.runs import DEFAULT_SETTINGS, check_settings, end_run, open_run, start_run
from engine.sandbox import lockdown
from engine.sandbox.market import place_series
from engine.storage import open_storage
from engine.tools.universe import _told_once
from engine.upgrade import validate_instance_configs
from engine.workingcopy import SERIES_DATASET
from tests.stores import made_up_entry, set_config, write_store
from tests.synth import FIRST_DAY_NUMBER, bars_frame, dividends_frame, random_walk, splits_frame

SUPPORT = lockdown.support()
needs_sandbox = pytest.mark.skipif(
    not SUPPORT["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(SUPPORT["missing"]))

BARS, CAPPED, HELD = 1400, 1200, 300
STORE_CAP = FIRST_DAY_NUMBER + CAPPED - 1           # the last 200 bars lie beyond the store's cap
FINDER_CAP = STORE_CAP - HELD
YOUNG_BARS = 120                                    # YOUNG's values inside the finder's data
YOUNG_FIRST = FINDER_CAP - YOUNG_BARS + 1
UNBORN_FIRST = FINDER_CAP + 50
AFTERWARDS = (f"values from {FIRST_DAY_NUMBER} to the day before {FIRST_DAY_NUMBER + 400} were calculated by the "
              "publisher after the fact; they can be used here, but nobody could read them at the time")
MAPPING = {"SPY": "FOL", "TLT": "OTH"}
OUTCOME = {"kind": "forward_return", "symbol": "FOL", "horizon": 1}
CARD = {"title": "The lead series", "predicts": "FOL's next bar", "reason": "made up"}
HONEST = 'def signal(data):\n    return data.ref("{name}")\n'
OWN_DATE = 'def signal(data):\n    return data.ref("{name}").shift(-1)\n'


def made_up_market():
    """(bars, splits, dividends, series, FOL's daily returns) on day numbers."""
    closes = {"FOL": random_walk(BARS, 11), "OTH": random_walk(BARS, 12, start=20.0)}
    days = np.arange(FIRST_DAY_NUMBER, FIRST_DAY_NUMBER + BARS)
    ret = np.concatenate(([np.nan], closes["FOL"][1:] / closes["FOL"][:-1] - 1))     # ret[u]: the return of day u
    rng = np.random.default_rng(5)
    noise = lambda: rng.normal(0.0, 0.01, BARS)      # as large as the returns themselves

    def rows(name, values, first=FIRST_DAY_NUMBER):
        keep = np.isfinite(values) & (days >= first)
        return pd.DataFrame({"ticker": name, "date": days[keep], "known_date": days[keep] + 1, "value": values[keep]})

    lead = np.concatenate((ret[2:], [np.nan, np.nan])) + noise()      # day d: the return of day d + 2
    trap = np.concatenate((ret[1:], [np.nan])) + noise()              # day d: the return of day d + 1
    series = pd.concat([rows("LEAD", lead), rows("TRAP", trap), rows("YOUNG", lead, YOUNG_FIRST),
                        rows("UNBORN", lead, UNBORN_FIRST)], ignore_index=True)
    return bars_frame(closes, calendar=False), splits_frame(), dividends_frame(), series, ret


def make_instance(folder, **research) -> Instance:
    inst = Instance(init_instance(folder, "calibration"))
    bars, splits, dividends, series, _ = made_up_market()
    catalogue = {"LEAD": dict(made_up_entry(series[series.ticker == "LEAD"], "the next trading day",
                                            FIRST_DAY_NUMBER + 400), what="a made-up series that leads FOL")}
    write_store(inst, "disguised", bars, splits, dividends, cap=STORE_CAP, mapping=MAPPING, finder_unseen_bars=HELD,
                series=series, catalogue=catalogue)
    set_config(inst, "universe", tradeable=["SPY", "TLT"], non_traded=[], benchmark_fund="SPY")
    set_config(inst, "costs", cash_rate_source=None, cash_rate_flat_annual=0.02)
    set_config(inst, "research", bootstrap_samples=200, **research)
    return inst


@pytest.fixture(scope="module")
def inst(tmp_path_factory) -> Instance:
    return make_instance(tmp_path_factory.mktemp("series") / "inst", min_independent_windows=30)


@pytest.fixture(scope="module")
def run_id(inst) -> str:
    return start_run(inst, open_storage(inst), "finder", "disguised")["id"]


@pytest.fixture(scope="module")
def lead_signal(inst, run_id) -> tuple[dict, dict]:
    """The honest signal on LEAD, tested and registered: the replies of the two tools."""
    tested = tools.test_signal(inst, run_id, {"code": HONEST.format(name="LEAD"), "outcome": OUTCOME})
    assert tested["status"] == "ok", tested
    reply = tools.register_signal(inst, run_id, dict(CARD, trial_id=tested["trial_id"]))
    assert reply["status"] == "ok", reply
    return tested, reply


# ---------- placement: a value sits on the first bar on or after the day it became known ----------

def test_a_value_sits_on_the_first_bar_on_or_after_its_known_day_and_nowhere_earlier():
    keys = np.array([10, 11, 12, 15, 16])
    placed = place_series(keys, known=np.array([11, 13, 16, 99]), dates=np.array([10, 12, 15, 98]),
                          values=np.array([1.0, 2.0, 3.0, 9.0]))
    # known on 11 -> bar 11; known on 13 (no bar) -> the next bar, 15; known after the last bar -> nowhere
    assert np.array_equal(placed, [np.nan, 1.0, np.nan, 2.0, 3.0], equal_nan=True)


def test_of_two_values_landing_on_one_bar_the_one_for_the_later_day_stays_whatever_the_row_order():
    keys = np.array([10, 20])
    for order in ([0, 1, 2], [2, 1, 0], [1, 2, 0]):
        known, dates, values = (np.array(a)[order] for a in ([12, 13, 14], [11, 12, 13], [1.0, 2.0, 3.0]))
        assert np.array_equal(place_series(keys, known, dates, values), [np.nan, 3.0], equal_nan=True)


def test_on_five_minute_bars_a_value_holds_for_the_session_it_lands_in_and_no_other():
    keys = np.arange(9)
    sessions = np.array([1, 1, 1, 2, 2, 2, 3, 3, 3])
    placed = place_series(keys, known=np.array([3]), dates=np.array([1]), values=np.array([7.0]), sessions=sessions)
    assert np.array_equal(placed, [np.nan] * 3 + [7.0] * 3 + [np.nan] * 3, equal_nan=True)
    # a value that lands inside a session is not carried back to the session's earlier bars
    placed = place_series(keys, known=np.array([4]), dates=np.array([1]), values=np.array([7.0]), sessions=sessions)
    assert np.array_equal(placed, [np.nan] * 4 + [7.0] * 2 + [np.nan] * 3, equal_nan=True)


# ---------- the tables a job is given ----------

def job_data() -> JobData:
    bars, splits, dividends, series, _ = made_up_market()
    return JobData.from_frames(bars, splits, dividends, "disguised", series)


def test_a_series_is_not_a_symbol_and_has_no_bars():
    data = job_data()
    market = data.market()
    assert market.symbols == ["FOL", "OTH"] and set(market.reference) == {"LEAD", "TRAP", "YOUNG", "UNBORN"}
    assert all(a.shape == (BARS, 2) for a in market.arrays.values())
    view = market.view()
    assert "LEAD" not in view.symbols
    with pytest.raises(KeyError, match="unknown symbol"):
        view.series("LEAD")
    with pytest.raises(KeyError, match="was not given to this code"):
        view.ref("FOL")


def test_read_honestly_the_value_on_a_bar_is_the_one_published_that_day():
    _, _, _, series, _ = made_up_market()
    lead = series[series.ticker == "LEAD"].set_index("date")["value"]
    view = job_data().market().view()
    got = view.ref("LEAD")
    assert list(got.index) == list(view.days) and np.isnan(got.iloc[0])
    day = FIRST_DAY_NUMBER + 500
    assert got.loc[day] == lead.loc[day - 1]            # on day d the value of day d - 1: published a day late
    assert view.ref("LEAD", bars=3).shape == (3,)


def test_cutting_the_history_removes_every_value_not_yet_known_at_the_cut():
    data = job_data()
    cut = FIRST_DAY_NUMBER + 700
    short = data.truncated(cut)
    assert short.series["known_date"].max() == cut and short.series["date"].max() == cut - 1
    assert len(short.series["value"]) < len(data.series["value"])
    # and what the shortened market shows on its last bar is what the full one shows there
    full, part = data.market(), short.market()
    assert part.reference["LEAD"][-1] == full.reference["LEAD"][len(part) - 1]
    assert np.isnan(part.reference["UNBORN"]).all()     # still known as a series, with nothing in it yet


def test_a_job_is_given_only_the_series_its_code_names_in_full(tmp_path):
    data = job_data()
    assert series_named('x = data.ref("LEAD")', data.series_names) == ["LEAD"]
    assert series_named('x = data.ref("LE" + "AD")', data.series_names) == []
    assert series_named("def broken(:", data.series_names) == []
    given = data.naming('def signal(data):\n    return data.ref("TRAP") - data.ref("LEAD")\n')
    assert given.series_names == ["LEAD", "TRAP"] and set(given.market().reference) == {"LEAD", "TRAP"}
    assert np.array_equal(given.market().reference["TRAP"], data.market().reference["TRAP"], equal_nan=True)
    given.write(tmp_path)
    with np.load(tmp_path / "series.npz") as stored:
        assert set(stored.files) == {"name", "date", "known_date", "value"} and set(stored["name"]) == {0, 1}
    nothing = data.naming("def signal(data):\n    return data.series('FOL')\n")
    nothing.write(tmp_path / "..")                                   # no series file is written at all
    assert nothing.series_names == [] and not (tmp_path / ".." / "series.npz").resolve().exists()


def test_a_series_may_not_have_the_name_of_a_fund():
    bars, splits, dividends, series, _ = made_up_market()
    clash = series.assign(ticker=series["ticker"].replace("LEAD", "FOL"))
    with pytest.raises(Exception, match="name of a fund"):
        JobData.from_frames(bars, splits, dividends, "disguised", clash)


# ---------- which series a run is offered ----------

def entry(first, last, source="made_up", fund=None):
    return series_rules.entry("what", "unit", source, first, last, fund=fund)


def test_a_series_is_offered_only_if_it_covers_the_signal_test_block_and_the_reason_is_given():
    found = {"OLD": entry(100, 1000), "LATE": entry(801, 1000), "STALE": entry(100, 990), "NEARLY": entry(100, 996)}
    chosen = series_rules.select(found, None, [], cap=800, block=(800, 1000))
    assert [e["name"] for e in chosen["offered"]] == ["NEARLY", "OLD"]
    reasons = {e["name"]: e["reason"] for e in chosen["not_offered"]}
    assert "begins on 801, after the last day a finder sees (800)" in reasons["LATE"]
    assert "ends on 990, before the signal-test block ends (1000)" in reasons["STALE"]
    # with nothing held back a series needs only a value by the cap
    chosen = series_rules.select(found, None, [], cap=800, block=None)
    assert [e["name"] for e in chosen["offered"]] == ["NEARLY", "OLD", "STALE"]
    assert "after this store's cap" in chosen["not_offered"][0]["reason"]


def test_calendar_dates_are_compared_as_dates_with_a_week_of_slack_at_the_end():
    found = {"A": entry("2010-01-04", "2024-12-24"), "B": entry("2010-01-04", "2024-12-20")}
    chosen = series_rules.select(found, None, [], cap="2022-12-30", block=("2022-12-30", "2024-12-31"))
    assert [e["name"] for e in chosen["offered"]] == ["A"] and chosen["not_offered"][0]["name"] == "B"


def test_the_universe_names_series_or_whole_sources_and_a_funds_series_follows_the_universe():
    found = {"VIX": entry(1, 9, "cboe"), "SKEW": entry(1, 9, "cboe"), "SPY.IV30": entry(1, 9, "orats", "SPY"),
             "XLE.IV30": entry(1, 9, "orats", "XLE"), "OPEX.TO": entry(1, 9, "events")}
    names, missing = series_rules.candidates(found, ["cboe", "orats", "OPEX.TO", "FOMC.TO", "fred"], ["SPY", "QQQ"])
    assert names == ["SKEW", "VIX", "SPY.IV30", "OPEX.TO"]
    assert [m["name"] for m in missing] == ["FOMC.TO", "fred"] and "no series from this source" in missing[1]["reason"]
    assert series_rules.candidates(found, None, [])[0] == sorted(found)
    assert series_rules.candidates(found, ["XLE.IV30"], ["SPY"])[0] == ["XLE.IV30"]    # named outright: offered


def test_the_universe_list_is_checked(research_instance):
    set_config(research_instance, "universe", series=["cboe", "VIX", "cboe"])
    assert series_rules.wanted(research_instance) == ["cboe", "VIX"]
    for bad in ("VIX", [1], ["Vix"], ["VIX\n"], ["cboe\n"], ["no spaces"]):
        set_config(research_instance, "universe", series=bad)
        with pytest.raises(ConfigError, match="series"):
            series_rules.wanted(research_instance)
        with pytest.raises(ConfigError, match="series"):
            validate_instance_configs(research_instance)         # an upgrade refuses it too
    f = research_instance.config_dir / "universe.yaml"
    settings = yaml.safe_load(f.read_text())
    settings.pop("series")
    f.write_text(yaml.safe_dump(settings))
    assert series_rules.wanted(research_instance) == []          # absent: none


# ---------- the registration floor ----------

def test_the_floor_is_off_in_code_30_in_the_template_and_a_whole_number_of_0_or_more():
    from pathlib import Path
    template = yaml.safe_load((Path(__file__).resolve().parent.parent / "templates" / "config" / "research.yaml").read_text())
    assert DEFAULT_SETTINGS["min_independent_windows"] == 0 and template["min_independent_windows"] == 30
    assert check_settings({"min_independent_windows": 30}, "x")["min_independent_windows"] == 30
    for bad in (-1, 2.5, "50", True):
        with pytest.raises(ConfigError, match="min_independent_windows"):
            check_settings({"min_independent_windows": bad}, "x")


# ---------- a run on the made-up market ----------

def test_the_run_is_offered_the_series_that_cover_the_block_and_copies_no_other(inst, run_id):
    record = Ledger(inst.ledger_dir).read_run(run_id)
    assert [e["name"] for e in record["series"]["offered"]] == ["LEAD", "TRAP", "YOUNG"]
    refused = record["series"]["not_offered"]
    assert [e["name"] for e in refused] == ["UNBORN"] and f"begins on {UNBORN_FIRST}" in refused[0]["reason"]
    ctx = open_run(inst, run_id)
    copied = ctx.table(SERIES_DATASET)
    assert set(copied["ticker"]) == {"LEAD", "TRAP", "YOUNG"}
    assert copied["known_date"].max() == FINDER_CAP              # cut on the known day, like the bars
    assert copied["date"].max() == FINDER_CAP - 1
    assert ctx.data.series_names == ["LEAD", "TRAP", "YOUNG"] and ctx.market.symbols == ["FOL", "OTH"]


def test_a_long_text_that_several_series_share_is_given_once():
    long, other = "known on the next session, " * 5, "a note that only one series has, however long it is " * 3
    entries = [{"name": "A", "known": long, "note": other, "published_from": None}, {"name": "B", "known": long},
               {"name": "C", "known": "the same day", "note": None}, {"name": "D", "known": "the same day"}]
    told, texts = _told_once(entries)
    assert texts == {"text 1": long}
    assert told == [{"name": "A", "known": "text 1", "note": other, "published_from": None},
                    {"name": "B", "known": "text 1"}, *entries[2:]]
    assert [{k: texts.get(v, v) for k, v in e.items()} for e in told] == entries       # nothing is lost
    assert entries[0]["known"] == long                                                 # the run's record stays as it was
    assert _told_once([]) == ([], {})


@needs_sandbox
def test_list_universe_gives_the_catalogue_and_says_why_a_series_is_not_offered(inst, run_id):
    reply = tools.list_universe(inst, run_id, {})
    section = reply["result"]["series"]
    lead = next(e for e in section["offered"] if e["name"] == "LEAD")
    assert lead == {"name": "LEAD", "what": "a made-up series that leads FOL", "unit": "points", "source": "made_up",
                    "first_day": FIRST_DAY_NUMBER + 0, "known": "the next trading day",
                    "published_from": FIRST_DAY_NUMBER + 400, "calculated_afterwards": AFTERWARDS}
    young = next(e for e in section["offered"] if e["name"] == "YOUNG")
    assert young["first_day"] == YOUNG_FIRST and young["published_from"] is None and "calculated_afterwards" not in young
    assert section["not_offered"][0]["name"] == "UNBORN" and "does not cover the signal-test block" in \
        section["not_offered"][0]["reason"]
    assert "data.ref(name" in section["how"] and "30 independent windows" in section["registration_floor"]
    assert "ref(name, bars=None)" in reply["result"]["interface"]["data"]
    assert reply["result"]["limits"]["register_signal"]["min_independent_windows"] == 30
    assert [s["symbol"] for s in reply["result"]["symbols"]] == ["FOL", "OTH"]     # a series is not a symbol
    # nothing the finder is shown reaches past its own last day
    assert not [e for e in section["offered"] if e["first_day"] > FINDER_CAP]
    assert "last_day" not in lead


@needs_sandbox
def test_with_the_right_lag_the_effect_is_found_and_confirmed_and_the_card_names_the_series(inst, lead_signal):
    tested, reply = lead_signal
    m = tested["result"]["measurements"]
    assert m["rank_correlation"] > 0.3 and m["rank_correlation_range_90"][0] > 0.2
    assert tested["result"]["series_read"] == ["LEAD"]
    assert tested["result"]["registration"]["enough"] is True
    trial = Ledger(inst.ledger_dir).find_trial(tested["trial_id"])
    assert trial["series"] == ["LEAD"]
    card = Ledger(inst.ledger_dir).read_signal(reply["result"]["signal_id"])
    assert card["series"] == [{"name": "LEAD", "what": "a made-up series that leads FOL", "unit": "points",
                               "source": "made_up", "first_day": FIRST_DAY_NUMBER, "known": "the next trading day",
                               "published_from": FIRST_DAY_NUMBER + 400, "calculated_afterwards": AFTERWARDS}]
    # measured once on the bars the finder never saw, with the series cut at their end: confirmed
    assert card["unseen"]["bars"] == HELD and card["unseen"]["measurements"]["rank_correlation"] > 0.3
    assert card["confirmation"] == {"status": "confirmed", "reason": None}
    assert "series" not in json.dumps(reply["result"].get("unseen"))


@needs_sandbox
def test_the_scorer_computes_a_signal_that_reads_a_series_again(inst, run_id):
    record = Ledger(inst.ledger_dir).read_run(run_id)
    with store_data(inst, record) as data:
        assert data.series_names == ["LEAD", "TRAP", "YOUNG"]
        ran = runner_for(inst).run("signal", HONEST.format(name="LEAD"), data)
        assert ran.ok, ran.error
        assert np.array_equal(ran.arrays["signal"], open_run(inst, run_id).market.reference["LEAD"], equal_nan=True)
    old = {k: v for k, v in record.items() if k != "series"}        # a run from before series
    with store_data(inst, old) as data:
        assert data.series_names == []


@needs_sandbox
def test_a_value_read_on_its_own_date_is_caught_and_read_honestly_it_shows_nothing(inst, run_id):
    cheat = tools.test_signal(inst, run_id, {"code": OWN_DATE.format(name="TRAP"), "outcome": OUTCOME})
    assert cheat["status"] == "rejected" and cheat["rejection"]["check"] == "look_ahead", cheat
    honest = tools.test_signal(inst, run_id, {"code": HONEST.format(name="TRAP"), "outcome": OUTCOME})
    assert honest["status"] == "ok", honest
    m = honest["result"]["measurements"]
    low, high = m["rank_correlation_range_90"]
    assert abs(m["rank_correlation"]) < 0.08 and low < 0 < high
    # the same shift on the series that does lead is caught as well: the shifted value is not known yet
    cheat = tools.test_signal(inst, run_id, {"code": OWN_DATE.format(name="LEAD"), "outcome": OUTCOME})
    assert cheat["status"] == "rejected" and cheat["rejection"]["check"] == "look_ahead"


def test_a_test_whose_look_ahead_check_breaks_off_is_still_logged_with_its_series(inst, run_id, monkeypatch):
    from engine.runner import RunnerError
    from engine.tools import signals

    def breaks(*args, **kwargs):
        raise RunnerError("no job folder could be made")

    monkeypatch.setattr(signals, "run_lookahead_test", breaks)
    reply = tools.test_signal(inst, run_id, {"code": HONEST.format(name="LEAD"), "outcome": OUTCOME})
    assert reply["status"] == "error"
    assert Ledger(inst.ledger_dir).find_trial(reply["trial_id"])["series"] == ["LEAD"]


@needs_sandbox
def test_code_gets_no_series_it_does_not_name_in_full(inst, run_id):
    hidden = 'def signal(data):\n    return data.ref("LE" + "AD")\n'
    reply = tools.test_signal(inst, run_id, {"code": hidden, "outcome": OUTCOME})
    assert reply["status"] == "error" and "was not given to this code; write every name out in full" in reply["error"]["message"]
    reply = tools.test_signal(inst, run_id, {"code": HONEST.format(name="UNBORN"), "outcome": OUTCOME})
    assert reply["status"] == "error" and "was not given to this code" in reply["error"]["message"]


@needs_sandbox
def test_explore_and_chart_read_series_and_record_which(inst, run_id):
    code = ('def explore(data):\n    s = data.ref("LEAD")\n'
            '    return {"values": int(s.notna().sum()), "given": len(data.ref_names), "first_missing": bool(s.isna().iloc[0])}\n')
    reply = tools.explore(inst, run_id, {"code": code})
    assert reply["status"] == "ok", reply
    cells = dict(zip(reply["result"]["table"]["index"], (r[0] for r in reply["result"]["table"]["rows"])))
    assert cells == {"values": CAPPED - HELD - 1, "given": 1, "first_missing": True}
    assert Ledger(inst.ledger_dir).find_trial(reply["trial_id"])["series"] == ["LEAD"]
    reply = tools.chart(inst, run_id, {"series": [{"ref": "LEAD"}, {"symbol": "FOL"}]})
    assert reply["status"] == "ok", reply
    assert reply["result"]["series"][0]["name"] == "LEAD" and reply["result"]["series"][0]["points"] == CAPPED - HELD - 1
    logged = Ledger(inst.ledger_dir).find_trial(reply["trial_id"])
    assert logged["series"] == ["LEAD"] and logged["looked_at"] == {"funds": ["FOL"], "outcomes": {}}
    # a chart that fails after its code has run is logged with the series the code named
    fails = {"nothing to plot": ('{"a": data.ref("LEAD") * np.nan}', {}),
             "no second series": ('{"a": data.ref("LEAD")}', {"ratio": True})}
    for what, (returned, options) in fails.items():
        reply = tools.chart(inst, run_id, dict(options, code=f"def chart(data):\n    return {returned}\n"))
        assert reply["status"] in ("error", "rejected") and reply["trials"] == 1, (what, reply)
        assert Ledger(inst.ledger_dir).find_trial(reply["trial_id"])["series"] == ["LEAD"], what
    reply = tools.chart(inst, run_id, {"series": [{"ref": "UNBORN"}]})
    assert reply["status"] == "rejected" and "unknown series" in reply["rejection"]["message"]


@needs_sandbox
def test_explore_and_chart_are_given_series_whose_names_the_code_puts_together(inst, run_id, monkeypatch):
    from engine.runner import Runner

    jobs, run = [], Runner.run
    monkeypatch.setattr(Runner, "run", lambda self, *a, also=(), **k: jobs.append(list(also)) or run(self, *a, also=also, **k))
    ledger = Ledger(inst.ledger_dir)

    def cells(reply):
        assert reply["status"] == "ok" and reply["trials"] == 1, reply
        return dict(zip(reply["result"]["table"]["index"], (r[0] for r in reply["result"]["table"]["rows"])))

    before = len(ledger.trials(run_id))
    built = tools.explore(inst, run_id, {"code": (
        'def explore(data):\n    parts = {"LE": "AD", "TR": "AP", "YOU": "NG"}\n'
        '    return {a + b: float(data.ref(a + b).dropna().iloc[-1]) for a, b in parts.items()}\n')})
    assert jobs == [[], ["LEAD", "TRAP", "YOUNG"]], "all three are found in one run"
    in_full = tools.explore(inst, run_id, {"code": (
        'def explore(data):\n    return {n: float(data.ref(n).dropna().iloc[-1]) for n in ("LEAD", "TRAP", "YOUNG")}\n')})
    assert cells(built) == cells(in_full) and len(ledger.trials(run_id)) == before + 2 and len(jobs) == 3
    assert ledger.find_trial(built["trial_id"])["series"] == ledger.find_trial(in_full["trial_id"])["series"] == ["LEAD", "TRAP", "YOUNG"]

    # code that takes the refusal for an answer is given the series too, and a name can depend on another series
    jobs.clear()
    chain = ('def explore(data):\n    try:\n        first = data.ref("LE" + "AD").notna().sum()\n    except KeyError:\n        return {"n": -1}\n'
             f'    return {{"n": int(data.ref("TR" + "AP").notna().sum()) if first == {CAPPED - HELD - 1} else 0}}\n')
    assert cells(tools.explore(inst, run_id, {"code": chain})) == {"n": CAPPED - HELD - 1}
    assert jobs == [[], ["LEAD"], ["LEAD", "TRAP", "YOUNG"]], "the last run is given all there are"
    # what the made-up numbers of the first run lead to is not the answer, a failure included
    jobs.clear()
    fails = 'def explore(data):\n    top = data.ref("LE" + "AD").max()\n    if top > 0.5:\n        raise ValueError(top)\n    return {"n": 1}\n'
    assert cells(tools.explore(inst, run_id, {"code": fails})) == {"n": 1} and jobs == [[], ["LEAD"]]
    # so code that stops at made-up numbers, and asks for one more each time, is given all it needs
    jobs.clear()
    loop = ('def explore(data):\n    out = {}\n    for a, b in {"LE": "AD", "TR": "AP", "YOU": "NG"}.items():\n        x = data.ref(a + b)\n'
            '        if x.notna().all():\n            raise ValueError(a)\n        out[a + b] = float(x.dropna().iloc[-1])\n    return out\n')
    reply = tools.explore(inst, run_id, {"code": loop})
    assert cells(reply) == cells(in_full) and jobs == [[], ["LEAD"], ["LEAD", "TRAP", "YOUNG"]]
    assert ledger.find_trial(reply["trial_id"])["series"] == ["LEAD", "TRAP", "YOUNG"]
    # one it was only offered is not recorded as read, also when the code fails in the end
    for end, status in (("", "ok"), ("    raise ValueError(out)\n", "error")):
        jobs.clear()
        reply = tools.explore(inst, run_id, {"code": loop.replace(', "YOU": "NG"', "").replace("    return out", end + "    return out")})
        assert reply["status"] == status and reply["trials"] == 1 and jobs[2] == ["LEAD", "TRAP", "YOUNG"]
        assert ledger.find_trial(reply["trial_id"])["series"] == ["LEAD", "TRAP"]

    # a name the run may not read is no reason to run again
    jobs.clear()
    reply = tools.explore(inst, run_id, {"code": 'def explore(data):\n    return data.ref("UN" + "BORN").describe()\n'})
    assert reply["status"] == "error" and "not among those this run may read" in reply["error"]["message"] and len(jobs) == 1

    reply = tools.chart(inst, run_id, {"code": 'def chart(data):\n    return {"a": data.ref("LE" + "AD")}\n'})
    assert reply["status"] == "ok" and reply["trials"] == 1 and reply["result"]["series"][0]["points"] == CAPPED - HELD - 1
    assert ledger.find_trial(reply["trial_id"])["series"] == ["LEAD"]


@needs_sandbox
def test_a_job_that_was_not_given_a_series_it_asked_for_has_no_result(inst, run_id):
    ctx = open_run(inst, run_id)
    ran = ctx.runner.run("explore", 'def explore(data):\n    return {"n": len(data.ref("LE" + "AD"))}\n', ctx.data)
    assert not ran.ok and ran.asked == ["LEAD"] and not ran.payload
    ran = ctx.runner.run("signal", 'def signal(data):\n    return data.ref("LE" + "AD")\n', ctx.data)
    assert not ran.ok and ran.asked == [] and ran.error["type"] == "KeyError"


@needs_sandbox
def test_a_series_that_starts_late_has_few_usable_bars_and_the_floor_stops_it_at_a_long_horizon(inst, run_id):
    ledger = Ledger(inst.ledger_dir)
    code = HONEST.format(name="YOUNG")
    # horizon 5: about 120 usable bars are 23 windows, below the floor of 30
    long_horizon = dict(OUTCOME, horizon=5)
    tested = tools.test_signal(inst, run_id, {"code": code, "outcome": long_horizon})
    assert tested["status"] == "ok", tested
    m = tested["result"]["measurements"]
    # its first value is read a day after its first day, and an outcome of bar t needs the open of t + 1 + 5
    assert m["usable_bars"] == YOUNG_BARS - 1 - 6
    assert m["coverage"]["first_usable_bar"] == YOUNG_FIRST + 1
    assert tested["result"]["registration"] == {"min_independent_windows": 30, "independent_windows": 23, "enough": False}
    assert m["independent_observations"] == pytest.approx((YOUNG_BARS - 7) / 5)
    before = len(ledger.trials(run_id))
    refused = tools.register_signal(inst, run_id, dict(CARD, title="Young", trial_id=tested["trial_id"]))
    assert refused["status"] == "rejected" and refused["rejection"]["check"] == "too_few_windows", refused
    assert "at least 30" in refused["rejection"]["message"] and refused["trials"] == 0
    assert len(ledger.trials(run_id)) == before + 1 and not [c for c in ledger.signals() if c["title"] == "Young"]
    # horizon 1: the same bars are more than 30 windows, and the card says how few bars it rests on
    tested = tools.test_signal(inst, run_id, {"code": code, "outcome": OUTCOME})
    assert tested["result"]["registration"]["enough"] is True
    reply = tools.register_signal(inst, run_id, dict(CARD, title="Young", trial_id=tested["trial_id"]))
    assert reply["status"] == "ok", reply
    card = ledger.read_signal(reply["result"]["signal_id"])
    assert card["series"][0]["name"] == "YOUNG" and card["series"][0]["first_day"] == YOUNG_FIRST
    assert card["measurements"]["usable_bars"] == YOUNG_BARS - 1 - 2
    assert card["measurements"]["coverage"]["first_usable_bar"] == YOUNG_FIRST + 1


@needs_sandbox
def test_the_floor_counts_windows_that_do_not_overlap_so_a_signal_on_event_days_is_not_shut_out(inst, run_id):
    # 38 events, as many as a finder's data has quarters: each is a window, though 38 / 5 is only 7.6
    code = ('def signal(data):\n    s = data.ref("LEAD")\n'
            '    return s.where(np.arange(len(s)) % 23 == 1).iloc[:38 * 23].reindex(data.days)\n')
    tested = tools.test_signal(inst, run_id, {"code": code, "outcome": dict(OUTCOME, horizon=5)})
    assert tested["status"] == "ok", tested
    assert tested["result"]["measurements"]["independent_observations"] == pytest.approx(38 / 5)
    assert tested["result"]["registration"] == {"min_independent_windows": 30, "independent_windows": 38, "enough": True}


@needs_sandbox
def test_a_developer_is_offered_the_same_series_and_recomputes_the_signal_with_them(inst, lead_signal):
    dev = start_run(inst, open_storage(inst), "developer", "disguised")
    try:
        assert [e["name"] for e in dev["series"]["offered"]] == ["LEAD", "TRAP", "YOUNG"]
        ctx = open_run(inst, dev["id"])
        assert ctx.table(SERIES_DATASET)["known_date"].max() == STORE_CAP
        code = ('def explore(data):\n    s = data.signal("%s")\n'
                '    return {"values": int(s.notna().sum())}\n' % lead_signal[1]["result"]["signal_id"])
        reply = tools.explore(inst, dev["id"], {"code": code})
        assert reply["status"] == "ok" and reply["result"]["table"]["rows"] == [[CAPPED - 1]], reply
        shown = tools.list_universe(inst, dev["id"], {})["result"]
        assert [e["name"] for e in shown["series"]["offered"]] == ["LEAD", "TRAP", "YOUNG"]
        assert "registration_floor" not in shown["series"]
    finally:
        end_run(inst, dev["id"])


@needs_sandbox
def test_a_series_can_be_neither_held_nor_predicted(inst, run_id):
    reply = tools.test_signal(inst, run_id, {"code": HONEST.format(name="LEAD"), "outcome": dict(OUTCOME, symbol="LEAD")})
    assert reply["status"] == "rejected" and "outcome.symbol must be one of the symbols" in \
        reply["rejection"]["message"]
    dev = start_run(inst, open_storage(inst), "developer", "disguised")
    try:
        code = "PARAMS = {}\n\n\ndef decide(data, state, params):\n    return {'LEAD': 0.5}\n"
        reply = tools.run_research_backtest(inst, dev["id"], {"code": code})
        assert reply["status"] in ("rejected", "error") and "LEAD" in json.dumps(reply), reply
        # and a strategy's code is not given a series to read
        code = "PARAMS = {}\n\n\ndef decide(data, state, params):\n    data.ref('LEAD')\n    return {'FOL': 0.5}\n"
        reply = tools.run_research_backtest(inst, dev["id"], {"code": code})
        assert reply["status"] == "error" and "was not given to this code" in reply["error"]["message"], reply
    finally:
        end_run(inst, dev["id"])


def test_ending_the_run_leaves_nothing_behind(inst, run_id):
    end_run(inst, run_id)
    assert not list(inst.cache_dir.glob("workingcopy-*"))


# ---------- the five-minute track ----------

def test_on_five_minute_bars_a_daily_value_is_read_from_the_next_session_on(tmp_path):
    from datetime import date

    from engine.curated import save_index, year_partition, write_dataset
    from engine.intraday_market import Fund, make_market, write_market

    inst = Instance(init_instance(tmp_path / "inst", "research"))
    bars, daily, splits, dividends = make_market({"PLT": Fund()}, date(2019, 11, 1), date(2020, 3, 31), seed=1)
    write_market(inst, bars, daily, splits, dividends, cap_date="2019-12-31",
                 blocks={"discovery_start": "2019-12-02", "signal_test_start": "2020-01-01", "strategy_test_start": "2020-03-01"})
    sessions = sorted(set(daily["date"]))
    rows = lambda name, days: pd.DataFrame({"ticker": name, "date": days, "known_date": days,
                                            "value": [float(d.toordinal()) for d in days]})
    series = pd.concat([rows("VIX", sessions), rows("SHORT", [d for d in sessions if d < date(2020, 2, 1)])])
    storage = open_storage(inst)
    index = load_index(storage)
    write_dataset(storage, index, "curated", "series_daily", series, year_partition, "test", source="test")
    index["series"] = {name: made_up_entry(g) for name, g in series.groupby("ticker")}
    save_index(storage, index)
    set_config(inst, "universe", series=["VIX", "SHORT"])
    set_config(inst, "research", finder_unseen_bars=0)
    record = start_run(inst, storage, "finder", "intraday")
    try:
        assert [e["name"] for e in record["series"]["offered"]] == ["VIX"]
        assert "ends on 2020-01-31" in record["series"]["not_offered"][0]["reason"]
        ctx = open_run(inst, record["id"])
        for data, last in ((ctx.data, date(2019, 12, 31)), (ctx.unseen_data(), date(2020, 2, 28))):
            market = data.market()
            session = market.clock["session"]
            values = pd.Series(market.reference["VIX"])
            by_session = values.groupby(session)
            assert (by_session.nunique(dropna=False) == 1).all()             # one value, on every bar of the session
            read = by_session.first()
            in_run = [d for d in sessions if date(2019, 12, 2) <= d <= last]
            # each session reads the value of the one before it; the first, one from before the block
            before = [d for d in sessions if d < last][-len(in_run):]
            assert before[0] == date(2019, 11, 29) and list(read) == [float(d.toordinal()) for d in before]
            assert data.series["known_date"].max() // 1440 - 1 == (last - date(1970, 1, 1)).days   # cut at the cap
        with store_data(inst, record) as again:                              # what the scorer rebuilds is the same
            assert np.array_equal(again.market().reference["VIX"], ctx.market.reference["VIX"], equal_nan=True)
            if SUPPORT["ok"]:
                ran = runner_for(inst).run("signal", HONEST.format(name="VIX"), again)
                assert ran.ok and np.array_equal(ran.arrays["signal"], ctx.market.reference["VIX"], equal_nan=True)
    finally:
        end_run(inst, record["id"])


# ---------- a store with nothing held back, and stores that hold no series ----------

def test_with_nothing_held_back_a_series_needs_only_a_value_by_the_cap(tmp_path):
    inst = make_instance(tmp_path / "inst")
    set_config(inst, "research", finder_unseen_bars=0)
    record = start_run(inst, open_storage(inst), "finder", "disguised")
    try:
        assert [e["name"] for e in record["series"]["offered"]] == ["LEAD", "TRAP", "UNBORN", "YOUNG"]
    finally:
        end_run(inst, record["id"])


def test_a_store_without_series_runs_as_before(tmp_path):
    inst = Instance(init_instance(tmp_path / "inst", "calibration"))
    bars, splits, dividends, _, _ = made_up_market()
    write_store(inst, "disguised", bars, splits, dividends, cap=STORE_CAP, mapping=MAPPING)
    set_config(inst, "universe", tradeable=["SPY", "TLT"], non_traded=[], benchmark_fund="SPY")
    record = start_run(inst, open_storage(inst), "finder", "disguised")
    try:
        assert record["series"] == {"offered": [], "not_offered": []}
        ctx = open_run(inst, record["id"])
        assert ctx.data.series_names == [] and ctx.market.reference == {}
        assert "series" not in load_index(open_storage(inst), "disguised/curated")
    finally:
        end_run(inst, record["id"])


def test_a_disguised_store_built_from_the_real_one_carries_no_series(tmp_path):
    """build-calibration copies bars, splits and dividends and nothing else: a volatility index or
    an event calendar beside disguised bars would give the hidden dates away."""
    from engine.calibration import build_calibration_store
    from tests.synth import two_fund_market

    source = Instance(init_instance(tmp_path / "research", "research"))
    cal = Instance(init_instance(tmp_path / "cal", "calibration"))
    bars, splits, dividends = two_fund_market(300)
    days = sorted(set(bars["date"]))
    series = pd.DataFrame({"ticker": "VIX", "date": days, "known_date": days, "value": np.linspace(12, 30, len(days))})
    write_store(source, "curated", bars, splits, dividends, cap=days[-1].isoformat(), series=series)
    for i in (source, cal):
        set_config(i, "universe", tradeable=["AAA", "BBB"], non_traded=[], benchmark_fund="AAA", series=["VIX"])
        set_config(i, "research", finder_unseen_bars=0)
    assert "VIX" in load_index(open_storage(source))["series"]
    for mode in ("disguised", "noise"):
        build_calibration_store(cal, source, open_storage(source), open_storage(cal), mode, seed=3)
        index = load_index(open_storage(cal), f"{mode}/curated")
        assert "series" not in index and not [e for e in index["files"] if e["dataset"] == SERIES_DATASET]
        assert not [k for k in open_storage(cal).list(f"{mode}/") if "series" in k]
        record = start_run(cal, open_storage(cal), "finder", mode)
        try:
            assert record["series"] == {"offered": [], "not_offered": []}       # not even the names asked for
        finally:
            end_run(cal, record["id"])
    # the real store offers it, by the list in config/universe.yaml
    record = start_run(source, open_storage(source), "finder", "curated")
    try:
        assert [e["name"] for e in record["series"]["offered"]] == ["VIX"]
        assert len(read_dataset(open_storage(source), SERIES_DATASET)) == len(days)
    finally:
        end_run(source, record["id"])
