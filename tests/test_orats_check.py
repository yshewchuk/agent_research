"""Readings of implied volatility that are errors (engine/ingest/orats_check.py): which are left
out, which stay, and that nothing later than the day decides. All data is made up."""
import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from engine import series as series_rules
from engine.cache import Cache
from engine.curated import adjusted_closes, build_curated, load_index, read_dataset, write_dataset, year_partition
from engine.ingest import orats, orats_check
from engine.quality import Report, check_series
from engine.util import weekdays
from tests.helpers import populate
from tests.test_series_ingest import TODAY, FakeSource, answer, orats_client, summary

FUNDS = ["AAA", "BBB", "CCC", "DDD", "EEE"]
N = 300


def history(seed=0):
    """Volatility levels that wander together and apart, and closes that move a little each day."""
    rng = np.random.default_rng(seed)
    days = list(weekdays(date(2015, 1, 1), date(2017, 1, 1)))[:N]
    common = np.cumsum(rng.normal(0, 0.03, N))
    levels = {f: 0.2 * np.exp(0.5 * common + rng.normal(0, 0.05, N)) for f in FUNDS}
    closes = {f: 50 * np.exp(np.cumsum(rng.normal(0, 0.01, N))) for f in FUNDS}
    return pd.DataFrame(levels, index=days), pd.DataFrame(closes, index=days)


def errors(levels, closes, on_time=None):
    """What is left out after the first readings of all, which have nothing to be compared with."""
    out = orats_check.left_out(levels, closes, on_time)
    assert out[:orats_check.MIN_WINDOW].to_numpy().all()
    out[:orats_check.MIN_WINDOW] = False
    return out


def left_out(levels, closes, fund="AAA"):
    wrong = errors(levels, closes)
    return [levels.index.get_loc(d) for d in wrong.index[wrong[fund]]]


def test_ordinary_days_are_never_left_out():
    for seed in range(20):
        assert not errors(*history(seed)).to_numpy().any()


@pytest.mark.parametrize("factor", [40, 3, 1 / 5])
def test_a_reading_nothing_explains_is_left_out_on_that_day_only(factor):
    levels, closes = history()
    levels.iloc[200, 0] *= factor
    wrong = errors(levels, closes)
    assert left_out(levels, closes) == [200] and wrong.to_numpy().sum() == 1
    assert left_out(levels, None) == [200]                    # a store without prices


def test_a_panic_stays_whether_the_funds_share_it_or_the_price_explains_it():
    levels, closes = history()
    shared = levels.copy()
    shared.iloc[200:204] *= 3
    assert not errors(shared, closes).to_numpy().any()
    alone = levels.copy()
    alone.iloc[200, 0] *= 2.5
    assert left_out(alone, closes) == [200]
    fell = closes.copy()
    fell.iloc[200:, 0] *= 0.93                                # its own price fell by 7% that day
    assert left_out(alone, fell) == []
    absurd = levels.copy()
    absurd.iloc[200, 0] *= 40                                 # no such fall explains this
    assert left_out(absurd, fell) == [200]
    calm = shared.copy()
    calm.iloc[200, 0] = levels.iloc[200, 0] * 1.8             # it rose with the others, only less
    assert left_out(calm, closes) == []


def test_a_lasting_change_of_level_is_accepted_after_a_few_days():
    levels, closes = history()
    levels.iloc[200:, 0] *= 3
    days = left_out(levels, closes)
    assert days and days[0] == 200 and days[-1] <= 200 + orats_check.WINDOW // 2


def test_no_later_reading_or_price_decides_anything():
    levels, closes = history(3)
    levels.iloc[150, 0] *= 6
    levels.iloc[200:, 1] *= 2.4
    levels.iloc[260, 2] /= 4
    whole = errors(levels, closes)
    assert whole.to_numpy().any()
    rng = np.random.default_rng(1)
    for cut in (100, 150, 151, 200, 203, 259, 260, 261):
        pd.testing.assert_frame_equal(errors(levels[:cut + 1], closes[:cut + 1]), whole[:cut + 1])
        later, prices = levels.copy(), closes.copy()
        later.iloc[cut + 1:] *= np.exp(rng.normal(0, 1, later.iloc[cut + 1:].shape))
        prices.iloc[cut + 1:] *= np.exp(rng.normal(0, 0.2, prices.iloc[cut + 1:].shape))
        pd.testing.assert_frame_equal(errors(later, prices)[:cut + 1], whole[:cut + 1])


def test_nothing_is_judged_without_three_other_funds():
    levels, closes = history()
    levels.iloc[200, 0] *= 40
    assert left_out(levels[FUNDS[:4]], closes) == [200]
    assert left_out(levels[FUNDS[:3]], closes) == []


def test_a_reading_with_no_recent_level_is_left_out():
    levels, closes = history()
    levels.iloc[2:30, 0] = levels.iloc[31:100, 0] = np.nan    # two, one alone, then a history after a long gap
    wrong = orats_check.left_out(levels, closes)["AAA"].to_numpy().nonzero()[0].tolist()
    assert wrong == [0, 1, 30, 100, 101, 102]
    late = pd.DataFrame(True, index=levels.index, columns=levels.columns)
    levels.iloc[80, 0] = 0.2                                  # known only later: it does not bridge the gap
    late.iloc[80, 0] = False
    assert orats_check.left_out(levels, closes, late)["AAA"].to_numpy().nonzero()[0].tolist() == [0, 1, 30, 80, 100, 101, 102]


def test_a_reading_known_late_is_judged_and_nothing_is_compared_with_it():
    levels, closes = history()
    levels.iloc[200, 0] *= 40
    on_time = pd.DataFrame(True, index=levels.index, columns=levels.columns)
    on_time.iloc[200, 0] = False
    assert errors(levels, closes, on_time)["AAA"].to_numpy().nonzero()[0].tolist() == [200]
    everyone = levels.copy()
    everyone.iloc[210] *= 3                                   # a shared move, but the others were known only later
    late = on_time.copy()
    late.iloc[210, 1:] = False
    assert not errors(everyone, closes, on_time).iloc[210].any()
    assert not errors(everyone, closes, late).iloc[210, 0]      # nobody to compare with: not judged
    whole = errors(everyone, closes, late)
    other = everyone.copy()
    other.iloc[210, 1:] *= 5                                  # late values change no judgement of an on-time one
    pd.testing.assert_series_equal(errors(other, closes, late)["AAA"], whole["AAA"])


def test_no_judgement_changes_with_what_comes_later():
    levels, closes = history()
    rng = np.random.default_rng(3)
    spikes = rng.random(levels.shape) < 0.02
    levels = levels.where(~spikes, levels * rng.choice([0.2, 5.0], levels.shape))
    levels.iloc[8:90, 1] = np.nan                             # strays, twice, then a history of its own
    levels.iloc[100:180, 1] = np.nan
    levels.iloc[230:300, 2] = np.nan                          # a gap in the middle of a history
    whole = errors(levels, closes)
    assert whole.to_numpy().sum() > 10
    for cut in (5, 40, 95, 101, 185, 232, 301, 310):
        pd.testing.assert_frame_equal(errors(levels.iloc[:cut], closes.iloc[:cut]), whole.iloc[:cut])


def test_the_build_compares_with_the_price_of_the_same_day(research_instance, tmp_path):
    storage, cache = populate(research_instance, tmp_path / "lake"), Cache(research_instance)
    build_curated(storage)
    closes = adjusted_closes(storage, load_index(storage), "curated")
    moved = orats_check.price_moves(closes[["AAA"]])["AAA"].iloc[100:-20]
    wild, calm = moved.idxmax(), moved.idxmin()
    assert moved[wild] > 2.5 and moved[calm] < 0.1
    span = list(weekdays(closes.index[0], closes.index[-1]))
    rows = {f: answer(*(summary(d, ticker=f, iv30=0.4 if f == "AAA" and d in (wild, calm) else 0.2) for d in span)) for f in FUNDS}
    orats.ingest_orats(orats_client(FakeSource(rows)), storage, cache, FUNDS, span[-1], today=TODAY)
    build_curated(storage)
    assert load_index(storage)["series"]["AAA.IV30"]["left_out"][orats_check.MIN_WINDOW:] == [calm.isoformat()]


def test_a_day_on_which_no_fund_has_a_price_does_not_stop_the_build(research_instance, tmp_path):
    storage = populate(research_instance, tmp_path / "lake")
    build_curated(storage)
    index = load_index(storage)
    bars = read_dataset(storage, "bars_daily")
    day = sorted(bars["date"].unique())[50]
    bars.loc[bars["date"] == day, "close"] = np.nan
    write_dataset(storage, index, "curated", "bars_daily", bars, year_partition, "x")
    closes = adjusted_closes(storage, index, "curated")
    assert day not in closes.index and len(closes) == bars["date"].nunique() - 1


def test_the_curated_series_miss_the_day_and_the_agent_is_not_told_which(research_instance, tmp_path):
    storage, cache = populate(research_instance, tmp_path / "lake"), Cache(research_instance)
    span = list(weekdays(date(2020, 1, 1), date(2021, 12, 31)))
    bad = span[300]
    build_curated(storage)
    bars = storage_state(storage)
    rows = {f: answer(*(summary(d, ticker=f, iv30=7.3 if (f, d) == ("AAA", bad) else 0.2) for d in span)) for f in FUNDS}
    orats.ingest_orats(orats_client(FakeSource(rows)), storage, cache, FUNDS, span[-1], today=TODAY)
    build_curated(storage)
    table, index = read_dataset(storage, "series_daily"), load_index(storage)
    first = span[:orats_check.MIN_WINDOW]                     # nothing to compare them with
    for measure in orats.MEASURES:
        assert set(span) - set(table[table["ticker"] == f"AAA.{measure}"]["date"]) == {*first, bad}
        assert set(span) - set(table[table["ticker"] == f"BBB.{measure}"]["date"]) == set(first)
    assert table[table["ticker"] == "AAA.IV30"]["value"].max() == 0.2
    entry = index["series"]["AAA.IV30"]
    assert entry["left_out"] == [d.isoformat() for d in (*first, bad)]
    assert index["series"]["BBB.IV30"]["left_out"] == [d.isoformat() for d in first]
    assert "left_out" not in series_rules.shown("AAA.IV30", entry) and bad.isoformat() not in str(series_rules.shown("AAA.IV30", entry))
    assert {k: v for k, v in storage_state(storage).items() if "series" not in k} == bars     # no price file changed
    raw = json_rows(storage, "AAA")
    assert max(r["iv30d"] for r in raw) == 7.3                                                 # the raw file keeps it
    report = Report()
    check_series(report, table, index["series"])
    assert any(line.startswith("AAA.IV30: 4 days") for line in report.findings["series_left_out"])
    before = storage.get("curated/index.json")
    assert "series_daily" not in build_curated(storage)
    build_curated(storage, full=True)
    assert storage.get("curated/index.json") == before


def storage_state(storage) -> dict:
    return {e["key"]: storage.get(e["key"]) for e in load_index(storage)["files"]}


def json_rows(storage, fund) -> list[dict]:
    key = json.loads(storage.get(orats.MANIFEST_KEY))["funds"][fund]["files"][-1]["key"]
    return orats.raw_document(storage, key)["data"]
