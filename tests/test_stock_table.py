"""Daily EODHD table, using only made-up raw files and local storage."""
from datetime import date

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from engine.curated import build_curated, load_index, read_dataset
from engine import stock_table
from engine.ingest import eodhd_stocks
from engine.ingest.eodhd_stocks import stock_id
from engine.ingest.eodhd_volume import adjust_volume, price_switches
from engine.stock_table import DATASET, Split, Stock
from engine.storage import LocalStorage
from engine.util import canonical_json, gzip_bytes


@pytest.fixture
def lake(tmp_path):
    return LocalStorage(tmp_path / "lake")


def put(lake, key, rows):
    lake.put(f"raw/eodhd/{key}.json.gz", gzip_bytes(canonical_json(rows)))


def prices(*rows):
    text = "Date,Open,High,Low,Close,Adjusted_close,Volume\n"
    for day, o, c, adjusted, volume in rows:
        text += f"{day},{o},{max(o, c)},{min(o, c)},{c},{adjusted},{volume}\n"
    return text


def splits(*events):
    return "Date,Stock Splits\n" + "".join(f"{day},{ratio}\n" for day, ratio in events)


def table(lake):
    return read_dataset(lake, DATASET)


def assert_full_matches(lake):
    incremental = {key: lake.get(key) for key in lake.list("curated")}
    build_curated(lake, full=True)
    assert {key: lake.get(key) for key in lake.list("curated")} == incremental


def test_old_instance_without_eodhd(lake):
    assert DATASET not in build_curated(lake)
    before = lake.get("curated/index.json")
    assert DATASET not in build_curated(lake, full=True)
    assert lake.get("curated/index.json") == before and table(lake).empty


def test_empty_value_answer_does_not_hide_other_histories(lake):
    put(lake, "eod/2022-01-05", {"EMPTY": "Value\n", "A": prices(("2022-01-04", 10, 11, 11, 70))})
    put(lake, "eod/2022-01-05_0002", {"A": "Value\n"})
    build_curated(lake)
    assert table(lake).stock_id.tolist() == [stock_id("A")]


@pytest.mark.parametrize("text", ["Unknown\n", "Value\n123\n"])
def test_unknown_price_format_still_fails(lake, text):
    put(lake, "eod/one", {"A": text})
    with pytest.raises(pa.ArrowKeyError, match="Date"):
        build_curated(lake)


@pytest.mark.parametrize("volume", [500, 0, ""])
def test_placeholder_close_makes_all_prices_missing_even_with_volume(lake, volume):
    put(lake, "eod/a", {"A": prices(("2021-01-04", 100, 100, 100, 100),
                                    ("2021-01-05", 101, 999999.9999, 101, volume),
                                    ("2021-01-06", 100, 102, 102, 100))})
    build_curated(lake)
    t = table(lake)
    assert len(t) == 3 and t.flag_reason[1] == "bad_price"
    assert t.loc[1, ["open", "high", "low", "close", "traded_value", "intraday_return"]].isna().all()
    assert t.loc[1:, ["close_return", "overnight_return"]].isna().all().all()
    assert t.intraday_return[2] == pytest.approx(.02)
    if volume != "":
        assert t.volume[1] == volume


@pytest.mark.parametrize("levels", [[10000], [.01, .011, .012], [10000, 10200, 9900]])
def test_wrong_scale_through_return_to_original_level_without_lookahead(lake, levels):
    days = ["2020-12-31", "2021-01-04", "2021-01-05", "2021-01-06", "2021-01-07", "2021-01-08"]
    bars = [(d, x, x, x, 100) for d, x in zip(days, [100, *levels, 101, 102])]
    put(lake, "eod/one", {"A": prices(*bars[:-2])})
    build_curated(lake)
    before = table(lake)
    put(lake, "eod/one", {"A": prices(*bars)})
    build_curated(lake)
    t = table(lake)
    pd.testing.assert_frame_equal(before, t.iloc[:-2], check_exact=True)
    affected = t.iloc[1:-1]
    assert (affected.flag_reason == "price_scale").all()
    assert affected[["close_return", "overnight_return", "intraday_return", "traded_value"]].isna().all().all()
    assert not t.return_flagged.iloc[-1] and t.close_return.iloc[-1] == pytest.approx(102 / 101 - 1)
    assert t.traded_value.iloc[-1] == 10200
    assert_full_matches(lake)


@pytest.mark.parametrize("level", [5, 2000])
def test_genuine_large_move_that_stays_is_counted(lake, level):
    put(lake, "eod/a", {"A": prices(("2021-01-04", 100, 100, 100, 100),
                                    ("2021-01-05", level, level, level, 200),
                                    ("2021-01-06", level, level, level, 100))})
    build_curated(lake)
    t = table(lake)
    assert not t.return_flagged[1:].any()
    np.testing.assert_allclose(t.close_return[1:], [level / 100 - 1, 0])
    assert t.traded_value[1] == level * 200


def test_large_listed_split_is_checked_on_the_new_share_basis(lake):
    put(lake, "eod/a", {"A": prices(("2021-01-04", 100, 100, 1, 10000),
                                    ("2021-01-05", 1, 1, 1, 10000))})
    put(lake, "splits/a", {"A": splits(("2021-01-05", "100/1"))})
    build_curated(lake)
    t = table(lake)
    assert t.close_return[1] == 0 and not t.return_flagged[1]
    assert t.traded_value[1] == 10000


def test_persistent_extreme_move_is_accepted_after_five_observations(lake):
    days = ["2021-01-04", "2021-01-05", "2021-01-06", "2021-01-07", "2021-01-08", "2021-01-11", "2021-01-12"]
    levels = [100, 10000, 10000, 10000, 10000, 10000, 10100]
    put(lake, "eod/a", {"A": prices(*[(d, x, x, x, 100) for d, x in zip(days, levels)])})
    build_curated(lake)
    t = table(lake)
    assert (t.flag_reason[1:6] == "price_scale").all()
    assert not t.return_flagged[6] and t.close_return[6] == pytest.approx(.01)
    assert t.traded_value[6] == 1010000


def test_zero_volume_does_not_supply_a_traded_close(lake):
    put(lake, "eod/a", {"A": prices(("2021-01-04", 100, 100, 100, 100),
                                    ("2021-01-05", 101, 102, 102, 0),
                                    ("2021-01-06", 103, 104, 104, 100))})
    build_curated(lake)
    t = table(lake)
    assert t.flag_reason[1:].tolist() == ["zero_volume", "previous_zero_volume"]
    assert t.traded_value[1] == 0 and pd.isna(t.intraday_return[1])
    assert t.loc[1:, ["close_return", "overnight_return"]].isna().all().all()
    assert t.intraday_return[2] == pytest.approx(104 / 103 - 1)


def test_second_source_with_as_traded_shares_writes_identical_parquet(lake, tmp_path):
    put(lake, "eod/2022-01-06", {"Q_old": prices(("2021-12-31", 99, 100, 50, 200),
                                              ("2022-01-03", 51, 52, 52, 205),
                                              ("2022-01-05", 50, 49, 49, 210))})
    put(lake, "splits/2022-01-06", {"Q_old": splits(("2022-01-03", "2/1"))})
    put(lake, "sample/members-2022-01-06", {"2022": {"most_traded": [], "smaller": ["Q_old"]}})
    build_curated(lake)

    # A second source has numeric IDs and actual share counts, no adjusted prices.
    # A revision seen after the close in question must have no effect.
    def other_source(identifier):
        yield Stock(identifier, np.array(["2021-12-31", "2022-01-03", "2022-01-05"], dtype="datetime64[D]"),
                    open=np.array([99, 51, 50]), high=np.array([100, 52, 50]), low=np.array([99, 51, 49]),
                    close=np.array([100, 52, 49]), volume=np.array([100, 205, 210]),
                    splits=(Split(date(2022, 1, 3), 2, date(2021, 12, 30)),
                            Split(date(2022, 1, 3), 3, date(2022, 1, 4))),
                    membership={2022: "smaller"}, payout_scale=np.array([np.nan, 2, 1]), payout_rounding=np.zeros(3))

    other = LocalStorage(tmp_path / "other")
    index = {"files": []}
    assert stock_table.build(other, index, "curated", False, source="other", inputs={"sample": "v1"},
                             stocks=other_source(stock_id("Q_old"))) == 2
    assert {entry["source"] for entry in index["files"]} == {"other"}
    assert other.list("") == lake.list(f"curated/{DATASET}")
    for key in other.list(""):
        assert other.get(key) == lake.get(key)


def test_reader_emits_split_observation_dates_and_uses_manifest_for_noop(lake, monkeypatch):
    put(lake, "eod/2021-01-06_0002", {"Q": prices(("2021-01-04", 50, 50, 25, 200),
                                                ("2021-01-05", 25, 25, 25, 220))})
    put(lake, "splits/2021-01-06", {"Q": splits(("2021-01-05", "2/1"), ("2021-02-01", "3/1"))})
    put(lake, "splits/2021-01-07", {"Q": splits(("2021-01-05", "2/1"), ("2021-02-01", "3/1"))})
    put(lake, "splits/2021-01-08", {"Q": splits(("2021-01-05", "4/1"))})
    files = {k: {"sha256": v} for k, v in eodhd_stocks.inputs(lake).items()}
    lake.put(eodhd_stocks.MANIFEST, canonical_json({"files": files}))
    history, = eodhd_stocks.read(lake, eodhd_stocks.inputs(lake))
    assert history.volume.tolist() == [100, 220]  # the February split had not occurred at download
    assert history.split_check[1] == 2
    assert [(s.day, s.ratio, s.first_seen) for s in history.splits] == [
        (date(2021, 1, 5), 2, date(2021, 1, 6)), (date(2021, 2, 1), 3, date(2021, 1, 6)),
        (date(2021, 1, 5), 4, date(2021, 1, 8)), (date(2021, 2, 1), 1, date(2021, 1, 8))]
    build_curated(lake)
    assert table(lake).close_return[1] == 0
    get = lake.get

    def only_metadata(key):
        assert key not in files
        return get(key)

    monkeypatch.setattr(lake, "get", only_metadata)
    assert build_curated(lake)[DATASET] == 0


def test_reader_pairs_by_download_day_and_uses_last_numbered_batch(lake):
    # The last ISO date in a key is the download day. A and B have competing
    # split files, but only A has one on the day its prices were fetched.
    bar = ("2022-01-03", 20, 20, 10, 200)
    put(lake, "eod/2022-01-06", {"A": prices(("2022-01-03", 20, 20, 10, 100)), "B": prices(bar)})
    put(lake, "eod/2021-12-31_2022-01-06_0002", {"A": prices(bar)})
    put(lake, "splits/2022-01-05", {"B": splits(("2022-01-04", "5/1"))})
    put(lake, "splits/2022-01-06", {"A": splits(("2022-01-04", "3/1"), ("2022-01-05", "4/1"))})
    put(lake, "splits/2022-01-06_0002", {"A": splits(("2022-01-04", "2/1"))})
    put(lake, "splits/2022-01-07", {"B": splits(("2022-01-04", "10/1"))})
    build_curated(lake)
    assert table(lake).set_index("stock_id").volume.to_dict() == {stock_id("A"): 100, stock_id("B"): 200}


def test_own_year_membership_last_bar_and_ticker_reuse(lake):
    put(lake, "sample/members-2022-02-01", {
        "2021": {"most_traded": ["Z_old"], "smaller": []},
        "2022": {"most_traded": ["Z"], "smaller": ["X"]},
    })
    # The former Z has disappeared from the symbol list.
    put(lake, "symbols/active", [{"Code": "Z", "Exchange": "XX", "Name": "New", "Type": "Common Stock"}])
    put(lake, "eod/batch", {
        "Z_old": prices(("2021-12-30", 5, 4, 4, 5), ("2021-12-31", 4, 2, 2, 5)),
        "Z": prices(("2022-01-03", 100, 101, 101, 0)),
        "X": prices(("2021-12-31", 100, 100, 100, 50), ("2022-01-03", 101, 102, 102, 55)),
        "Y": None,
    })
    assert build_curated(lake)[DATASET] == 2
    frame = table(lake)
    assert list(zip(frame.date, frame.stock_id)) == sorted(zip(frame.date, frame.stock_id))
    assert len(frame) == 5 and (frame.date == frame.known_date).all()
    assert not {"ticker", "code", "name", "adjusted_close"}.intersection(frame.columns)
    assert set(frame.stock_id) == {stock_id(c) for c in ("Z_old", "Z", "X")}
    last = frame[frame.stock_id == stock_id("Z_old")].iloc[-1]
    assert last.close_return == -0.5 and not last.return_flagged and last.sample_part == "most_traded"
    first = frame[frame.stock_id == stock_id("Z")].iloc[0]
    assert np.isnan(first.close_return) and first.flag_reason == "zero_volume" and first.volume == 0
    x = frame[frame.stock_id == stock_id("X")]
    assert x.is_member.tolist() == [False, True]
    assert pd.isna(x.sample_part.iloc[0]) and x.sample_part.iloc[1] == "smaller"
    assert x.iloc[1].sessions_since == 1 and x.iloc[1].close_return == pytest.approx(.02)


def test_undo_volume_and_apply_splits_between_rows_even_without_trading(lake):
    # Descending CSV. Friday is a half session, Thursday closed, Monday has no bar.
    put(lake, "eod/a", {"A": prices(("2021-11-30", 208, 200, 200, 90),
                                      ("2021-11-26", 51, 52, 208, 100),
                                      ("2021-11-24", 100, 100, 200, 100))})
    put(lake, "splits/a", {"A": splits(("2021-11-26", "2.000000/1.000000"), ("2021-11-29", "1/4"))})
    build_curated(lake)
    t = table(lake)
    assert t.volume.tolist() == [200, 400, 90]
    assert t.traded_value.tolist() == [20_000, 20_800, 18_000]
    assert pd.isna(t.sessions_since[0]) and t.sessions_since[1:].tolist() == [1, 2]
    assert not t.return_flagged[1] and t.flag_reason[2] == "gap"
    np.testing.assert_allclose(t.close_return[1:], [.04, 200 / 208 - 1])
    np.testing.assert_allclose(t.overnight_return[1:], [.02, 0])
    np.testing.assert_allclose(t.intraday_return, [0, 52 / 51 - 1, 200 / 208 - 1])


def test_suspicions_need_more_than_price_and_never_create_a_correction(lake):
    def move(volume, adjusted=100, opening=50):
        return prices(("2021-03-01", 100, 100, adjusted, 100), ("2021-03-02", opening, 52, 52, volume))
    put(lake, "eod/all", {"OMITTED": move(200), "REBASED": move(100, 50), "CRASH": move(100),
                          "WRONG": move(100, 50), "BAD": move(200), "ZERO": move(200, opening=0)})
    put(lake, "splits/all", {"WRONG": splits(("2021-03-02", "3/1")), "BAD": splits(("2021-03-02", "2/0"))})
    build_curated(lake)
    t = table(lake)
    cases = t[t.date == date(2021, 3, 2)].set_index("stock_id")
    for code, reason in [("OMITTED", "suspected_split"), ("REBASED", "suspected_split"),
                         ("WRONG", "split_mismatch"), ("BAD", "bad_split")]:
        row = cases.loc[stock_id(code)]
        assert row.return_flagged and row.flag_reason == reason
        assert pd.isna(row.close_return) and pd.isna(row.overnight_return)
        assert row.intraday_return == pytest.approx(.04)
    crash = cases.loc[stock_id("CRASH")]
    assert not crash.return_flagged and crash.close_return == pytest.approx(-.48)
    bad = cases.loc[stock_id("ZERO")]
    assert bad.flag_reason == "bad_price" and pd.isna(bad.intraday_return)


def test_adjusted_price_scales_do_not_cross_undated_file_boundaries(lake):
    put(lake, "eod/a", {"A": prices(("2021-01-04", 100, 100, 50, 200))})
    put(lake, "eod/b", {"A": prices(("2021-01-05", 50, 50, 12.5, 200))})
    put(lake, "splits/a", {"A": splits(("2021-01-05", "2/1"))})
    build_curated(lake)
    after = table(lake).iloc[1]
    assert not after.return_flagged
    assert after.close_return == after.overnight_return == 0


def test_infinite_prices_cannot_produce_a_total_loss(lake):
    put(lake, "eod/a", {"A": prices(("2021-01-04", 50, np.inf, 50, 100),
                                   ("2021-01-05", 50, 50, 50, 100),
                                   ("2021-01-06", np.inf, 51, 51, 100))})
    build_curated(lake)
    t = table(lake)
    assert t.flag_reason[1:].tolist() == ["bad_price", "bad_price"]
    assert pd.isna(t.traded_value[0])
    assert pd.isna(t.close_return[1]) and pd.isna(t.overnight_return[1])
    assert pd.isna(t.intraday_return[2]) and pd.isna(t.overnight_return[2])
    assert t.intraday_return[1] == 0 and t.close_return[2] == pytest.approx(.02)


def test_later_split_and_restatement_leave_every_earlier_column_alone(lake):
    put(lake, "eod/a", {"A": prices(("2021-01-04", 50, 50, 50, 100), ("2021-01-05", 25, 24, 24, 200))})
    build_curated(lake)
    before = table(lake)
    assert before.iloc[-1].flag_reason == "suspected_split"
    put(lake, "eod/a", {"A": prices(("2021-01-04", 50, 50, 12.5, 400), ("2021-01-05", 25, 24, 6, 800),
                                      ("2021-01-06", 6, 6, 6, 900))})
    put(lake, "splits/a", {"A": splits(("2021-01-06", "4/1"))})
    build_curated(lake)
    pd.testing.assert_frame_equal(before, table(lake).iloc[:2], check_exact=True)
    assert table(lake).iloc[-1].close_return == 0


@pytest.mark.parametrize("explicit_empty", [True, False])
def test_late_split_and_price_correction_do_not_rewrite_observed_returns(lake, explicit_empty):
    put(lake, "eod/2021-01-06", {"A": prices(("2021-01-04", 50, 50, 50, 100), ("2021-01-05", 25, 24, 24, 200))})
    if explicit_empty:
        put(lake, "splits/2021-01-06", {"A": None})
    build_curated(lake)
    before = table(lake)
    put(lake, "splits/2021-01-08", {"A": splits(("2021-01-05", "2/1"))})
    put(lake, "eod/2021-01-08", {"A": prices(("2021-01-05", 25, 23, 23, 200), ("2021-01-06", 24, 25, 25, 200))})
    build_curated(lake)
    pd.testing.assert_frame_equal(before, table(lake).iloc[:2], check_exact=True)
    assert table(lake).iloc[-1].overnight_return == 0
    assert_full_matches(lake)


def test_first_report_on_split_day_uses_new_shares_and_preserves_prior_volume(lake):
    put(lake, "eod/2021-01-04", {"A": prices(("2021-01-04", 50, 50, 50, 100))})
    put(lake, "splits/2021-01-04", {"A": None})
    build_curated(lake)
    put(lake, "eod/2021-01-05", {"A": prices(("2021-01-04", 50, 50, 25, 200),
                                            ("2021-01-05", 25, 26, 26, 210))})
    put(lake, "splits/2021-01-05", {"A": splits(("2021-01-05", "2/1"))})
    build_curated(lake)
    t = table(lake)
    assert t.volume.tolist() == [100, 210]
    assert not t.return_flagged[1] and t.close_return[1] == pytest.approx(.04)
    assert_full_matches(lake)


def test_single_days_between_whole_histories(lake):
    def day(key, *rows):
        text = "Code,Ex,Date,Open,High,Low,Close,Adjusted_close,Volume\n" + "".join(
            f"{code},US,{d},{c},{c},{c},{c},{c},{v}\n" for code, d, c, v in rows)
        lake.put(f"raw/eodhd/daily/{key}.csv.gz", gzip_bytes(text.encode()))

    first = [("2021-01-04", 50, 50, 50, 100)]
    put(lake, "eod/2021-01-05", {"A": prices(*first), "B": prices(*first), "C": prices(*first)})
    put(lake, "splits/2021-01-05", {"A": None, "B": None, "C": None})
    day("2021-01-05_2021-01-06", ("A", "2021-01-05", 51, 100), ("B", "2021-01-05", 51, 100), ("C", "2021-01-05", 99, 7), ("X", "2021-01-05", 1, 1))
    # A split on 6 January, downloaded that evening, when it is 7 January in UTC. B's own prices do not show it.
    whole = [("2021-01-04", 50, 50, 25, 200), ("2021-01-05", 52, 52, 26, 200), ("2021-01-06", 26, 26, 26, 210)]
    put(lake, "eod/2021-01-07", {"A": prices(*whole), "B": prices(*[(d, o, c, c, v) for d, o, c, _, v in whole])})
    put(lake, "splits/2021-01-07", {"A": splits(("2021-01-06", "2/1")), "B": splits(("2021-01-06", "2/1"))})
    put(lake, "eod/2021-01-06", {"C": prices(*first, ("2021-01-05", 51, 51, 51, 100))})
    day("2021-01-07_2021-01-08", ("A", "2021-01-07", 26, 220))
    build_curated(lake)
    t = table(lake).set_index("stock_id")
    a, b, c = (t.loc[stock_id(code)] for code in "ABC")
    assert a.close.tolist() == [50, 51, 26, 26] and a.volume.tolist() == [100, 100, 210, 220]     # the first seen stays
    np.testing.assert_allclose(a.close_return[1:], [51 / 50 - 1, 2 * 26 / 51 - 1, 0])
    assert not a.return_flagged[1:].any() and b.flag_reason.tolist()[2] == "split_mismatch"
    assert c.close.tolist() == [50, 51]                    # of one UTC day, the whole history counts
    assert stock_id("X") not in t.index
    assert_full_matches(lake)


def test_multiple_actions_in_gap_and_dividends_stay_in_price_returns(lake):
    put(lake, "eod/one", {"A": prices(("2021-03-01", 100, 100, 49, 200),
                                     ("2021-03-04", 50, 49, 49, 200),
                                     ("2021-03-05", 48, 48, 49, 200))})
    put(lake, "splits/one", {"A": splits(("2021-03-02", "4/1"), ("2021-03-03", "1/2"))})
    build_curated(lake)
    t = table(lake)
    assert t.sessions_since[1] == 3 and t.flag_reason[1] == "gap"
    assert t.volume[0] == 100 and t.close_return[1] == pytest.approx(-.02)
    assert t.close_return[2] == pytest.approx(48 / 49 - 1)
    assert t.overnight_return[2] == pytest.approx(48 / 49 - 1)
    assert t.dividend[:2].isna().all() and t.dividend[2] == pytest.approx(1 / 49)
    assert not t.dividend_flagged.any()


def test_across_missing_sessions_a_payment_is_unknown_and_none_is_zero(lake):
    """A payment there is a fraction of a close that is not in the file: 30 of 200, not of 100."""
    put(lake, "eod/a", {"A": prices(("2021-03-01", 100, 100, 85, 100), ("2021-03-03", 170, 170, 170, 100),
                                     ("2021-03-05", 171, 171, 171, 100), ("2021-03-08", 171, 171, 171, 100))})
    build_curated(lake)
    t = table(lake)
    assert t.sessions_since[1:].tolist() == [2, 2, 1]
    assert t.dividend[:2].isna().all() and t.dividend[2:].tolist() == [0, 0] and not t.dividend_flagged.any()


def paying(closes, paid, split=1.0, drift=0.0):
    """Made-up bars of a stock with these dividends, {row: dollars}, and a split of `split` after them.
    The adjusted close is rounded to four decimals as EODHD's, times an error of up to `drift`."""
    days = [str(d) for d in pd.bdate_range("2021-01-04", periods=len(closes)).date]
    factor, rows = 1 / split, []
    for i in range(len(closes) - 1, -1, -1):
        wrong = 1 + drift * (-1) ** i
        rows.append((days[i], closes[i], closes[i], f"{closes[i] * factor * wrong:.4f}", 100))
        if i in paid:
            factor *= 1 - paid[i] / closes[i - 1]
    return rows[::-1]


@pytest.mark.parametrize("split, tolerance", [(1, 2e-5), (7, 2e-5), (200, 6e-4)])
def test_dividends_are_read_from_the_adjusted_close_and_rounding_is_not(lake, split, tolerance):
    closes = np.round(40 + np.random.default_rng(3).normal(0, .4, 80).cumsum(), 2)
    closes[30] = round(closes[29] - 9, 2)                 # a special dividend of a quarter of the price
    put(lake, "eod/a", {"A": prices(*paying(closes, {10: .31, 30: 9, 60: .02}, split))})
    build_curated(lake)
    t = table(lake)
    expected = np.zeros(80)
    expected[[10, 30]] = .31 / closes[9], 9 / closes[29]
    if split < 200:                                       # with such a split to come, rounding hides two cents
        expected[60] = .02 / closes[59]
    np.testing.assert_allclose(t.dividend[1:], expected[1:], atol=tolerance)
    assert np.array_equal(t.dividend[1:] > 0, expected[1:] > 0)
    assert pd.isna(t.dividend[0]) and not t.dividend_flagged.any()


def test_dividend_of_a_split_day_and_of_days_without_a_return(lake):
    rows = [("2021-01-04", 100, 100, 24.5, 10), ("2021-01-05", 50, 50, 25, 20),          # 2% paid on the day of a 2-for-1 split
            ("2021-01-06", 50, 50, 25, 0), ("2021-01-07", 50, 50, 26, 20),               # no close that traded before it
            ("2021-01-08", 50, 50, .002, 20), ("2021-01-11", 50, 50, .002, 20)]          # rounding alone is 5% here
    put(lake, "eod/a", {"A": prices(*rows)})
    put(lake, "splits/a", {"A": splits(("2021-01-05", "2/1"))})
    build_curated(lake)
    t = table(lake)
    assert t.dividend[1] == pytest.approx(.02) and t.close_return[1] == 0
    assert t.dividend[[0, 2, 3, 4, 5]].isna().all() and not t.dividend_flagged.any()


def test_impossible_dividends_are_flagged_and_noise_raises_the_bar(lake):
    closes = np.full(60, 50.)
    glitch = paying(closes, {50: .5})
    glitch[20] = (*glitch[20][:3], 48, 100)               # one wrong adjusted close, 4% too low, and back
    large = paying(closes, {20: 10, 50: .5})              # a fifth of the price, and the price does not move
    put(lake, "eod/a", {"GLITCH": prices(*glitch), "LARGE": prices(*large), "NOISE": prices(*paying(closes, {}, drift=.002))})
    build_curated(lake)
    t = {code: table(lake)[lambda f, c=code: f.stock_id == stock_id(c)].reset_index() for code in ("GLITCH", "LARGE", "NOISE")}
    for code in ("GLITCH", "LARGE"):
        assert np.flatnonzero(t[code].dividend_flagged).tolist() == [20] and pd.isna(t[code].dividend[20])
        assert np.flatnonzero(t[code].dividend > 0).tolist() == [50] and t[code].dividend[50] == pytest.approx(.01, abs=1e-5)
        assert (t[code].close_return[1:] == 0).all()
    assert t["NOISE"].dividend_flagged.sum() > 20 and (t["NOISE"].dividend > 0).sum() <= 1


def test_a_known_dividend_stays_and_single_days_get_theirs_from_the_next_whole_history(lake):
    def day(d, close):
        lake.put(f"raw/eodhd/daily/{d}_{d}.csv.gz", gzip_bytes(
            f"Code,Ex,Date,Open,High,Low,Close,Adjusted_close,Volume\nA,US,{d},{close},{close},{close},{close},{close},100\n".encode()))

    put(lake, "eod/2021-01-05", {"A": prices(("2021-01-04", 50, 50, 49, 100), ("2021-01-05", 49, 49, 49, 100))})
    put(lake, "splits/2021-01-05", {"A": None})
    day("2021-01-06", 49)
    day("2021-01-07", 48)
    build_curated(lake)
    before = table(lake)
    assert before.dividend[1] == pytest.approx(.02) and before.dividend[[0, 2, 3]].isna().all()
    # Corrected later, with other figures for 5 January, a dividend on the 7th and one still to come.
    put(lake, "eod/2021-01-08", {"A": prices(("2021-01-04", 50, 50, 47, 100), ("2021-01-05", 49, 49, 47, 100), ("2021-01-06", 49, 49, 47, 100),
                                              ("2021-01-07", 48, 48, 47, 100), ("2021-01-08", 47, 47, 47, 100))})
    put(lake, "splits/2021-01-08", {"A": None})
    build_curated(lake)
    after = table(lake)
    pd.testing.assert_frame_equal(before.drop(columns="dividend"), after.iloc[:4].drop(columns="dividend"), check_exact=True)
    assert after.dividend[1] == before.dividend[1] and after.dividend[2] == 0
    assert after.dividend[3] == pytest.approx(1 / 49, abs=1e-5) and after.dividend[4] == pytest.approx(1 / 48, abs=1e-5)
    assert_full_matches(lake)


def test_incremental_new_days_new_year_then_replaced_split_list(lake):
    first = ("2020-12-31", 100, 100, 50, 200)
    put(lake, "eod/one", {"A": prices(first)})
    put(lake, "splits/one", {"A": splits(("2021-01-04", "3/1"))})
    build_curated(lake)
    assert build_curated(lake)[DATASET] == 0
    put(lake, "eod/one", {"A": prices(first, ("2021-01-04", 50, 51, 51, 200))})
    assert build_curated(lake)[DATASET] == 1
    assert table(lake).iloc[-1].flag_reason == "split_mismatch"
    assert_full_matches(lake)
    put(lake, "sample/members-2021-01-01", {"2021": {"most_traded": [], "smaller": ["A"]}})
    assert build_curated(lake)[DATASET] == 1
    assert table(lake).is_member.tolist() == [False, True]
    put(lake, "splits/one", {"A": splits(("2021-01-04", "2/1"))})
    assert build_curated(lake)[DATASET] == 2
    t = table(lake)
    assert t.volume.tolist() == [100, 200]
    assert t.close_return[1] == pytest.approx(.02) and not t.return_flagged[1]
    assert_full_matches(lake)
    put(lake, "eod/one", {"A": prices(first)})
    build_curated(lake)
    assert len(table(lake)) == 1
    assert not lake.exists(f"curated/{DATASET}/year=2021/part.parquet")
    assert set(e["dataset"] for e in load_index(lake)["files"]) == {DATASET}
    assert_full_matches(lake)


def test_split_volume_basis_adjusted_unadjusted_mixed_and_undecided_cashout(lake):
    # 10 bars before 2021-02-01, 10 bars between 2021-02-01 and 2021-04-01, 10 bars after 2021-04-01.
    from engine.sessions import sessions_between
    days = [str(d) for d in sessions_between(date(2021, 1, 4), date(2021, 5, 10))]
    s1, s2 = days[10], days[20]

    def history(ratios, unadjusted):
        rows = []
        for d in days:
            cum = 1.0
            for sd, r in ratios.items():
                if sd <= d:
                    cum *= r
            c = 100.0 / cum
            v = 1000.0 * cum
            for sd, r in ratios.items():
                if d < sd and sd not in unadjusted:
                    v *= r
            rows.append((d, c, c, c * cum, v))
        return prices(*rows)

    put(lake, "eod/2021-06-01", {
        "REV_ADJ": history({s1: 0.1}, set()),
        "REV_UNADJ": history({s1: 0.1}, {s1}),
        "FWD_ADJ": history({s1: 5.0}, set()),
        "FWD_UNADJ": history({s1: 5.0}, {s1}),
        "MIXED": history({s1: 5.0, s2: 0.1}, {s2}),
        # 1-for-12,500 cash-out with no post-split trading -> undecided -> traded_value missing before split!
        "CASHOUT": prices(*[(d, 2.0, 2.0, 2.0, 1000.0) for d in days[:10]]),
        # Phantom 1-for-12,500 split where neither price nor volume changed -> undecided -> traded_value missing before split!
        "PHANTOM": prices(*[(d, 2.0, 2.0, 2.0, 1000.0) for d in days[:20]]),
    })
    put(lake, "splits/2021-06-01", {
        "REV_ADJ": splits((s1, "1/10")),
        "REV_UNADJ": splits((s1, "1/10")),
        "FWD_ADJ": splits((s1, "5/1")),
        "FWD_UNADJ": splits((s1, "5/1")),
        "MIXED": splits((s1, "5/1"), (s2, "1/10")),
        "CASHOUT": splits((s1, "1/12500")),
        "PHANTOM": splits((s1, "1/12500")),
    })
    build_curated(lake)
    t = table(lake)
    for code in ("REV_ADJ", "REV_UNADJ", "FWD_ADJ", "FWD_UNADJ", "MIXED"):
        sub = t[t.stock_id == stock_id(code)]
        np.testing.assert_allclose(sub.traded_value, 100_000.0)
    # Cash-out with no bars after split: safe volume (not *12500), traded_value missing.
    co = t[t.stock_id == stock_id("CASHOUT")]
    assert (co.volume == 1000.0).all() and co.traded_value.isna().all()
    # Phantom split: before split traded_value is missing; on/after split traded_value is present.
    ph = t[t.stock_id == stock_id("PHANTOM")]
    assert (ph.iloc[:10].volume == 1000.0).all() and ph.iloc[:10].traded_value.isna().all()
    assert (ph.iloc[10:].traded_value == 2000.0).all()
    assert stock_table.VERSION >= 7
    assert_full_matches(lake)


def test_traded_value_is_missing_where_the_close_is_adjusted_for_a_large_split_already(lake):
    from engine.sessions import sessions_between
    days = [str(d) for d in sessions_between(date(2021, 1, 4), date(2021, 2, 26))]
    split = days[20]

    def history(before):
        return prices(*[(d, c, c, 50.0, 1000.0) for d in days for c in [before if d < split else 50.0]])

    put(lake, "eod/2021-06-01", {"ADJUSTED": history(50.0), "TRADED": history(0.05)})
    put(lake, "splits/2021-06-01", {c: splits((split, "1/1000")) for c in ("ADJUSTED", "TRADED")})
    build_curated(lake)
    t = table(lake)
    adjusted, traded = (t[t.stock_id == stock_id(c)] for c in ("ADJUSTED", "TRADED"))
    assert adjusted.traded_value[:20].isna().all() and (adjusted.volume[:20] > 0).all()
    assert (adjusted.traded_value[20:] == 50_000.0).all()
    assert traded.traded_value.notna().all()
    assert_full_matches(lake)


def test_a_bar_without_a_price_between_two_splits_is_divided_by_the_later_one_only():
    days = np.arange("2021-01-01", "2021-01-25", dtype="datetime64[D]")
    day = np.datetime64("2021-01-12")
    close = np.where(days < day, 100.0, 4.0)
    close[(days >= day - np.timedelta64(1, "D")) & (days <= day)] = np.nan
    volume, uncertain = adjust_volume(days, close, np.full(len(days), 25_000.0), [("2021-01-11", 5.0), ("2021-01-13", 5.0)])
    assert volume[days == np.datetime64("2021-01-10")] == 1000 and volume[days == day] == 5000
    assert volume[-1] == 25_000 and not uncertain.any()


def test_a_change_of_volume_basis_long_before_a_split_leaves_no_traded_value_before_it():
    days = np.arange("2015-01-01", "2017-01-01", dtype="datetime64[D]")
    split, change = np.datetime64("2016-10-01"), np.datetime64("2015-09-01")
    close = np.where(days < split, 0.1, 10.0)
    reported = np.where((days < change) | (days >= split), 1e6, 1e6 / 100)      # adjusted between the two
    reported[days >= split] = 1e4
    volume, uncertain = adjust_volume(days, close, reported, [("2016-10-01", 0.01)])
    assert (volume[days < change] == 1e6).all() and uncertain[days < change].all()
    assert (volume[days >= split] == 1e4).all() and not uncertain[days >= change + np.timedelta64(60, "D")].any()
    assert (volume[(days >= change + np.timedelta64(60, "D")) & (days < split)] == 1e6).all()


def test_rechosen_sample_file_updates_year_membership(lake):
    put(lake, "eod/2022-02-01", {
        "OLD_TOP": prices(("2022-01-03", 10, 10, 10, 100)),
        "NEW_TOP": prices(("2022-01-03", 20, 20, 20, 100)),
    })
    put(lake, "sample/members-2022-02-01", {"2022": {"most_traded": ["OLD_TOP"], "smaller": []}})
    build_curated(lake)
    before = table(lake).set_index("stock_id")
    assert before.loc[stock_id("OLD_TOP"), "is_member"] and not before.loc[stock_id("NEW_TOP"), "is_member"]
    # A newer members file re-chooses 2022 without deleting the earlier raw file.
    put(lake, "sample/members-2022-02-02", {"2022": {"most_traded": ["NEW_TOP"], "smaller": []}})
    assert build_curated(lake)[DATASET] == 1
    after = table(lake).set_index("stock_id")
    assert not after.loc[stock_id("OLD_TOP"), "is_member"] and after.loc[stock_id("NEW_TOP"), "is_member"]
    assert_full_matches(lake)


def flipping(lake, events, stretches=(), moves=(), missing=()):
    """Build a noisy 400-day history and compare it with the truth. `events` holds the bar and ratio of
    each split. In each stretch (first bar, last bar + 1, events, volume factor) the prices are adjusted for
    these events already, and the reported volume is that many times as high. `moves` are real ones: (bar,
    price ratio, volume ratio). Returns the table and the bars that have no return."""
    from engine.sessions import sessions_between
    rng = np.random.default_rng(7)
    days = np.array(sessions_between(date(2013, 1, 2), date(2014, 9, 1))[:400])
    at = np.arange(len(days))
    ratio, busy = np.exp(rng.normal(0, .05, len(days))), rng.lognormal(0, .5, len(days))
    for first, end, _, _ in stretches:
        for bar in (first, end):
            ratio[bar], busy[bar] = .95, 1.6
    for bar, price, volume in moves:
        ratio[bar], busy[bar:bar + 5] = price, volume * np.array([1, .6, .4, .3, .2])
    rebased = np.prod([np.where(at < bar, r, 1.0) for bar, r in events], axis=0)
    traded = 40 * ratio.cumprod() * rebased
    shown, reported = traded.copy(), 1e6 * busy    # the volume is adjusted for every split
    for first, end, which, volume in stretches:
        shown[first:end] /= np.prod([events[k][1] for k in which])
        reported[first:end] *= volume
    kept = ~np.isin(at, missing)
    # The adjusted close is always the close times the later splits, right or wrong.
    put(lake, "eod/2020-01-01", {"A": prices(*zip(days[kept], shown[kept], shown[kept], (shown / rebased)[kept],
                                                 reported[kept]))})
    put(lake, "splits/2020-01-01", {"A": splits(*[(days[bar], f"{r}/1") for bar, r in events])})
    build_curated(lake)
    t = table(lake)
    assert_full_matches(lake)
    t.index = at[kept]
    np.testing.assert_allclose(t.close, shown[kept])           # as received
    known = t.traded_value.notna()
    np.testing.assert_allclose(t.traded_value[known], (traded * 1e6 * busy / rebased)[kept][known])
    lost = t.index[t.close_return.isna()].tolist()
    assert t.overnight_return.isna().equals(t.close_return.isna()) and t.return_flagged[lost].all()
    truth = np.r_[np.nan, np.diff(np.log((traded / rebased)[kept]))]
    np.testing.assert_allclose(np.log(t.close_return + 1).drop(lost), truth[t.close_return.notna()], atol=1e-5)
    return t, lost


@pytest.mark.parametrize("size, volume", [(1 / 15, 1), (1 / 15, 15), (1 / 20, 1), (1 / 10, .1), (1 / 5, 1), (10, 1)])
def test_prices_that_change_basis_for_a_later_split_give_no_return_that_day_only(lake, size, volume):
    # Adjusted from before the first row, then as traded, adjusted and as traded again before the split.
    # The volume can change with the prices, in either direction.
    first = volume if volume > 1 else 1        # a first fall on such a volume would look like a crash
    t, lost = flipping(lake, [(350, size)], [(0, 80, [0], first), (160, 240, [0], volume)])
    assert lost == [0, 80, 160, 240]
    assert (t.flag_reason[lost[1:]] == "price_scale").all() and t.intraday_return[lost[1:]].isna().all()
    assert t.traded_value[:240].isna().all() and t.traded_value[240 if volume == 1 else 320:].notna().all()


@pytest.mark.parametrize("volume", [1, 15, 1 / 15])
def test_prices_that_never_change_back_before_the_split(lake, volume):
    t, lost = flipping(lake, [(300, 1 / 15)], [(100, 300, [0], volume)])
    assert lost == [0, 100, 300] and (t.flag_reason[lost[1:]] == "price_scale").all()
    assert t.traded_value[:300].isna().all() and t.traded_value[300:].notna().all()


@pytest.mark.parametrize("second", [1 / 10, 1 / 20, 40])
def test_prices_that_change_basis_for_one_or_both_of_two_later_splits(lake, second):
    t, lost = flipping(lake, [(200, 1 / 10), (370, second)], [(40, 80, [0, 1], 1), (120, 160, [0], 1), (250, 300, [1], 1)])
    assert lost == [0, 40, 80, 120, 160, 250, 300]
    assert t.traded_value[:300].isna().all() and t.traded_value[300:].notna().all()


def test_a_change_of_basis_over_a_missing_day(lake):
    t, lost = flipping(lake, [(350, 1 / 10)], [(100, 200, [0], .1)], missing=[99, 200])
    assert lost == [0, 100, 201] and t.sessions_since[100] == 2


@pytest.mark.parametrize("size, price, volume", [
    (1 / 10, .1, 12), (1 / 15, .06, 100), (1 / 5, .2, 10), (1 / 3, 3.2, 40), (1 / 4, 4, 100), (1 / 10, 10, 200)])
def test_a_real_move_of_a_later_splits_size_survives(lake, size, price, volume):
    t, lost = flipping(lake, [(300, size)], moves=[(150, price, volume)])
    assert lost == [0] and t.close_return[150] == pytest.approx(price - 1)
    assert t.traded_value.notna().all()


def test_a_real_crash_survives_beside_changes_of_basis_of_the_same_size(lake):
    t, lost = flipping(lake, [(350, 1 / 10)], [(200, 270, [0], 1)], moves=[(100, .1, 40)])
    assert lost == [0, 200, 270] and t.close_return[100] == pytest.approx(-.9)


def test_a_stock_that_jumps_again_and_again_keeps_its_returns(lake):
    # On ordinary volume, and with moves of the later split's size in both directions.
    jumps = [(100, .22), (109, 5.6), (121, .11), (128, 1.8), (140, 4.6), (155, .5), (163, 6), (171, .22), (190, 2.4)]
    _, lost = flipping(lake, [(300, 1 / 5)], moves=[(bar, price, 1.5) for bar, price in jumps])
    assert lost == [0]


def test_a_price_change_that_fits_only_a_small_or_past_split_is_not_a_change_of_basis():
    days, volume = np.arange("2021-01-01", "2021-04-11", dtype="datetime64[D]"), np.full(100, 1e6)

    def found(split, ratio, late=False):
        close = np.where(days < days[30], 100.0, 10.0)
        traded = close * np.where(days < days[split], ratio, 1)         # the split itself is right
        opening = np.where(days == days[30], traded * 9.5, traded) if late else traded
        return price_switches(days, opening, traded, volume, [(days[split], ratio)])

    change, unknown = found(70, .1)
    assert np.flatnonzero(change).tolist() == [30] and change[30] == pytest.approx(np.log(.1)) and unknown.tolist() == (days < days[30]).tolist()
    assert found(40, .1)[1].tolist() == (days < days[40]).tolist()      # too near the split to know the volume
    for other in (found(70, .5), found(10, .1), found(70, .05), found(70, 1 / 6), found(70, .1, late=True)):
        assert not np.any(other)


@pytest.mark.parametrize("size", [1 / 10, 10])
@pytest.mark.parametrize("before", [1, 0])
@pytest.mark.parametrize("after", [1, 0])
@pytest.mark.parametrize("hole", [None, 60])
def test_two_price_files_on_different_price_bases(lake, size, before, after, hole):
    # The later file has the whole history. Its prices are adjusted for the split up to its own change of
    # basis on the first new day, or up to the split. The earlier file's closes can be on either basis, and the
    # later one can fill a day it lacks.
    days = np.arange("2021-01-01", "2021-07-20", dtype="datetime64[D]")
    bar = np.arange(200)
    later = np.where(bar < 150, size, 1)
    today = 50 * np.exp(np.random.default_rng(3).normal(0, .02, 200).cumsum())

    def put_file(day, adjusted, end, hole=None):
        shown = np.where(adjusted, today, today * later)
        rows = list(zip(days, shown, shown, shown / later, np.full(200, 1e6)))[:end]
        put(lake, f"eod/{day}", {"A": prices(*[row for k, row in enumerate(rows) if k != hole])})

    put_file("2021-04-10", (bar < 100) & bool(before), 100, hole)
    put_file("2021-07-20", bar < (100 if after else 150), 200)
    for day in ("2021-04-10", "2021-07-20"):           # announced early
        put(lake, f"splits/{day}", {"A": splits((days[150], f"{size}/1"))})
    build_curated(lake)
    t = table(lake)
    # The return over the join is sound if both closes are adjusted or both are as traded.
    sound = bool(before) != bool(after)
    lost = np.flatnonzero(t.close_return.isna()).tolist()
    filled = [60, 61] if hole and not before else []        # the later file is adjusted there
    assert lost == [0] + filled + ([] if sound else [100]) + ([] if after else [150])
    kept = ~t.close_return.isna()
    np.testing.assert_allclose(np.log(t.close_return[kept] + 1), np.r_[np.nan, np.diff(np.log(today))][kept], atol=1e-5)
    assert_full_matches(lake)
