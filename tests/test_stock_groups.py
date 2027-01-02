"""Anonymous daily arrays, measured only on invented stocks."""
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from engine import stock_groups as groups
from engine import stock_ranking, stock_table
from engine.curated import load_index, load_index_document, save_index
from engine.lookahead import test_bands
from engine.runner import Runner, RunnerConfig
from engine.sandbox import lockdown
from engine.sandbox.stock_groups import Program, compute
from engine.storage import LocalStorage

needs_sandbox = pytest.mark.skipif(not lockdown.support()["ok"], reason="requires runner isolation")


def definition(value="s.close", select="s.is_member", combine="mean", minimum=20):
    return {"code": f"def select(s): return {select}\ndef value(s): return {value}",
            "combine": combine, "minimum": minimum}


def write_year(storage, rows, late=None):
    index = load_index(storage)
    year = str(rows["date"].min())[:4]
    raw = stock_table._parquet(rows)
    if late is not None:
        table = pq.read_table(pa.BufferReader(raw))
        days = table["date"].to_numpy().copy()
        days[late] += np.timedelta64(1, "D")
        table = table.set_column(table.schema.get_field_index("known_date"), "known_date", pa.array(days))
        buf = pa.BufferOutputStream()
        pq.write_table(table, buf)
        raw = buf.getvalue().to_pybytes()
    key = f"curated/stocks_daily/year={year}/part.parquet"
    sha = storage.put(key, raw)
    index["files"].append(dict(dataset=stock_table.DATASET, partition=f"year={year}", key=key,
                               date_min=str(rows["date"].min()), date_max=str(rows["date"].max()),
                               sha256=sha, bytes=len(raw), rows=len(rows)))
    save_index(storage, index)


def observations(days, n):
    rows = np.zeros((len(days), n), stock_table.ROW)
    rows["date"] = days[:, None]
    rows["stock_id"] = np.arange(n) + 10000
    rows["part"] = 1
    rows["volume"] = 100
    rows["close"] = np.arange(n) + 10.
    rows["sessions_since"] = 1
    return rows


@pytest.fixture
def lake(tmp_path):
    storage = LocalStorage(tmp_path / "lake")
    days = np.array(["2020-12-30", "2020-12-31", "2021-01-04", "2021-01-05", "2021-01-06",
                     "2021-01-07", "2021-01-08"], dtype="datetime64[D]")
    rows = observations(days, 22)
    rows["part"][:2, -1] = 0
    rows["part"][2:, 0] = 0                    # another membership list
    rows["reason"][2, 1] = stock_table.REASONS.index("gap")
    for field in ("overnight_return", "close_return", "intraday_return"):
        rows[field] = .25
        rows[field][2, 1] = 9876
    rows["close"][-1] = 54321                  # beyond the cap
    write_year(storage, rows[:2].ravel())
    keep = np.ones(rows.shape, bool)
    keep[3:, -1] = False                       # delisted after January 4
    write_year(storage, rows[2:][keep[2:]], late=-43)
    return storage, days.astype(np.int64)[:-1]


def panels(lake, d):
    storage, keys = lake
    return groups.Panels(storage, load_index(storage), keys, Program(d["code"], d["combine"]))


def run(lake, d):
    job = dict(d, bars=len(lake[1]), blocks=[], cutoffs=[0, 3, 4])
    data = []
    for start, warm, p in panels(lake, d):
        job["blocks"].append((start, warm))
        data.append(p)
    return compute(d["code"], job, data)


def test_membership_delisting_cap_and_known_date(lake):
    # Twenty-one members until delisting, then twenty. A late row leaves only nineteen.
    np.testing.assert_allclose(run(lake, definition()), [20, 20, 21, 20.5, np.nan, 20.5])
    # The January entrant can use its December history too.
    np.testing.assert_allclose(run(lake, definition("lag(s.close, 1)")),
                               [np.nan, 20, 21, 20.5, np.nan, np.nan])
    np.testing.assert_allclose(run(lake, definition("mean(s.close, 2)")),
                               [np.nan, 20, 21, 20.5, np.nan, np.nan])
    assert np.isnan(run(lake, definition(select="s.close > 20"))).all()


def _three_years():
    middle = np.arange("2021-01-01", "2022-01-01", dtype="datetime64[D]")
    return np.r_[np.datetime64("2020-12-31"), middle[np.is_busday(middle)][:251], np.datetime64("2022-01-03")]


def test_first_day_of_membership_and_return_after_a_year_out(tmp_path):
    storage = LocalStorage(tmp_path / "lake")
    days = _three_years()
    lake = storage, days.astype(np.int64)
    rows = observations(days, 25)
    rows["close"][:, :20] = 10
    rows["part"][:, 20:] = 0
    rows["part"][0, 21] = 1                 # leaves for 2021
    rows["part"][-1, 20:22] = 1             # one joins and one returns
    rows["close"][:, 20:22] = [20, 30]
    rows["reason"][1, 20] = stock_table.REASONS.index("gap")
    rows["close_return"][1, 20] = 12345
    for block in (rows[:1], rows[1:-1], rows[-1:]):
        write_year(storage, block.ravel())

    # Even a selector that ignores membership cannot count either stock in 2021.
    daily = run(lake, definition(select="s.close > 0"))
    assert daily[0] == pytest.approx(230 / 21)
    assert (daily[1:-1] == 10).all()
    assert daily[-1] == pytest.approx(250 / 22)
    for op in ("mean", "min", "max", "lag"):
        assert run(lake, definition(f"{op}(s.close, 252)"))[-1] == pytest.approx(250 / 22)
    assert run(lake, definition("std(s.close, 252)", minimum=22))[-1] == 0
    assert run(lake, definition("lag(s.is_member, 1)"))[-1] == pytest.approx(20 / 22)
    assert np.isnan(run(lake, definition("lag(s.close_return, 251)", minimum=22))[-1])
    # Only the current year's stocks get columns, even with a year of history.
    assert [p["is_member"].shape[1] for _, _, p in panels(lake, definition("lag(s.close, 252)"))] == [21, 20, 22]


@pytest.mark.parametrize("absent_file", [True, False])
def test_lag_reaches_over_a_year_without_members(tmp_path, absent_file):
    storage = LocalStorage(tmp_path / "lake")
    days = _three_years()
    lake = storage, days.astype(np.int64)
    write_year(storage, observations(days[:1], 20).ravel())
    if not absent_file:
        empty = observations(days[1:-1], 20)
        empty["part"] = 0
        empty["stock_id"][0] += 100          # no observation of these stocks 251 sessions ago
        write_year(storage, empty.ravel())
    write_year(storage, observations(days[-1:], 20).ravel())
    daily = run(lake, definition("lag(s.close, 252)"))
    assert np.isnan(daily[:-1]).all() and daily[-1] == 19.5
    assert np.isnan(run(lake, definition("lag(s.close, 251)"))[-1])
    if not absent_file:
        assert run(lake, definition("lag(s.close, 1)"))[-1] == 19.5


def test_flagged_rows_and_anonymous_columns(lake):
    for field in ("overnight_return", "close_return", "intraday_return"):
        assert run(lake, definition("s." + field))[2] == .25
        assert np.isnan(run(lake, definition("s." + field, minimum=21))[2])
    d = definition("s.close", '(s.sample_part == "most_traded") & (s.flag_reason != "gap") & ~s.return_flagged')
    assert run(lake, d)[2] == 21.5
    first, second = list(panels(lake, d)), list(panels(lake, d))
    p = first[0][2]
    assert set(p) == {"close", "is_member", "sample_part", "flag_reason", "return_flagged"}
    assert not np.array_equal(p["close"], second[0][2]["close"])


def test_combinations_and_weights(lake):
    assert run(lake, definition(combine="median"))[0] == 20
    assert run(lake, definition("s.close - 20", combine="share_positive"))[0] == 10 / 21
    assert run(lake, definition(combine="std"))[0] == pytest.approx(np.std(np.arange(21)))
    weighted = lambda w: run(lake, definition("s.close, " + w, combine="weighted_mean"))[0]
    v = np.arange(10, 31)
    assert weighted("s.close + 30") == pytest.approx(np.average(v, weights=v + 30))
    assert np.isnan(weighted("where(s.close > 12, 1, 0)"))
    assert np.isnan(weighted("where(s.close == 10, 1e15, 1)"))


def test_a_rank_is_among_all_the_days_members_whatever_is_selected(lake):
    def of(value, select="s.is_member"):
        return run(lake, definition(value, select, minimum=2))

    # Closes 10 to 30 in December, 11 to 31 on January 4, and 11 to 30 once the last one is delisted.
    np.testing.assert_allclose(of("rank(s.close)")[:4], .5)
    np.testing.assert_allclose(of("rank(s.close)", "s.close > 20")[:4], [15.5 / 20, 15.5 / 20, 15 / 20, 14.5 / 19])
    np.testing.assert_allclose(of("s.close", "rank(s.close) >= 0.5")[:4], [25, 25, 26, 25.5])
    # Yesterday's rank is among yesterday's members: with the one that left in January, or was delisted since, and
    # missing for the one that joined in January.
    np.testing.assert_allclose(of("lag(rank(s.close), 1)")[:4], [np.nan, .5, 10.5 / 20, 9.5 / 20])
    assert run(lake, definition("finite(lag(rank(s.close), 1)) * 1", minimum=2))[2] == pytest.approx(20 / 21)


def sparse_years(seed, sessions=10, apart=30):
    """Members drawn anew each year and stocks that stay away for a while. There are ten sessions a year, so that a short
    window reaches over two of them."""
    rng = np.random.default_rng(seed)
    days = np.concatenate([np.datetime64(f"{year}-01-02") + np.arange(sessions) * apart for year in range(2001, 2005)])
    rows = observations(days, 40)
    rows["close"] = rng.uniform(1, 100, rows.shape)
    there = np.ones(rows.shape, bool)
    for first in range(0, len(days), sessions):
        rows["part"][first:first + sessions] = rng.integers(0, 2, 40)
    for i in np.flatnonzero(rng.random(40) < .7):
        gone = rng.integers(0, len(days))
        there[gone:gone + rng.integers(1, 15), i] = False
    rows["close_return"] = rng.normal(0, .02, rows.shape)
    return days, rows, there


def table_of(folder, days, rows, there):
    """A table that ends with these days."""
    storage, year = LocalStorage(folder), days.astype("datetime64[Y]")
    for y in np.unique(year):
        write_year(storage, rows[year == y][there[year == y]])
    return storage, days.astype(np.int64)


class InProcess:
    """A runner whose stock jobs run here, without the sandbox."""

    def stock_group(self, code, combine, minimum, panels, bars, cutoffs, tag):
        given = list(panels)
        job = {"combine": combine, "minimum": minimum, "bars": bars, "cutoffs": cutoffs, "blocks": [(a, warm) for a, warm, _ in given]}
        tables = compute(code, job, [panel for _, _, panel in given])
        return SimpleNamespace(ok=True, arrays={f"scores_{i}": table for i, table in enumerate(tables)})


def scores_of(lake, d):
    """What rank_stocks gets for the same expressions: days by the 40 stocks, each in its own place again."""
    storage, keys = lake
    code, digest = d["code"].replace("def value", "def score"), load_index_document(storage)[1]
    ids, values = stock_ranking.compute_scores(storage, digest, InProcess(), "", keys, code, test_bands(5))[0].table(np.arange(len(keys)))
    out = np.full((len(keys), 40), np.nan)
    out[:, ids.astype(int) - 10000] = values
    return out


@pytest.mark.parametrize("worked_out", [run, scores_of], ids=["group", "scores"])
@pytest.mark.parametrize("value", ["rank(s.close)", "mean(rank(s.close), 12)", "lag(rank(mean(s.close, 5)), 7)",
                                   "mean(rank(mean(s.close, 4)), 9) - std(rank(s.close), 3)"])
def test_no_later_row_moves_a_rank(tmp_path, value, worked_out):
    """Also where a stock joins or leaves the sample, is delisted or is not seen for a while, and where the rank of an
    earlier day rests on the history of a stock that has left since."""
    d = definition(value, "rank(s.close) > 0.3", minimum=2)
    for seed in (4, 7):
        days, rows, there = sparse_years(seed)
        whole = worked_out(table_of(tmp_path / f"{seed}", days, rows, there), d)
        assert np.isfinite(whole).sum() > 20
        for end in range(8, len(days)):
            part = worked_out(table_of(tmp_path / f"{seed}-{end}", days[:end], rows[:end], there[:end]), d)
            np.testing.assert_array_equal(part, whole[:end])


@pytest.mark.parametrize("value,asks", [("s.close", False), ("rank(mean(s.close_return, 60))", False),
                                        ("std(rank(s.close_return), 60)", True), ("lag(rank(mean(s.close, 20)), 100)", True)])
def test_a_score_whose_ranks_reach_back_less_than_a_year_is_what_it_was(tmp_path, monkeypatch, value, asks):
    """To the last bit: what the members of earlier days bring is then no more than the rows read before."""
    lake, d = table_of(tmp_path, *sparse_years(4, sessions=250, apart=1)), definition(value, "s.close > 20")
    asked = []
    monkeypatch.setattr(groups, "_with_members", lambda *given, now=groups._with_members: asked.append(1) or now(*given))
    now = scores_of(lake, d)
    assert bool(asked) == asks and np.isfinite(now[250:]).sum() > 5000
    monkeypatch.setattr(groups, "_with_members", lambda ids, *_: ids)           # as it was
    assert np.array_equal(now, scores_of(lake, d), equal_nan=True)


BEFORE = [
    (("s.close",), "SG.529F434FDA265B305FF3", [62.26304774901056, 49.62910297413037, 49.730437891026554, 47.10717402823474]),
    (("mean(s.close, 12) / lag(s.close, 3)", "s.close > 20", "median"), "SG.D71EB286D0064E7284E1",
     [np.nan, 1.371587410190357, 1.3788597388669048, 1.1336372618591077]),
    (("s.close - 50", "s.volume > 17", "share_positive"), "SG.7D0A4800309F986B6775", [2 / 3, 13 / 24, 5 / 11, 5 / 9]),
    (("std(s.close, 4), s.close", "(lag(s.is_member, 1) > 0) | (s.close > 30)", "weighted_mean"), "SG.E0350C7164676D685985",
     [np.nan, 24.95851243226795, 23.004362043512877, 25.906031713974414]),
]


def test_without_a_rank_everything_is_as_before(tmp_path, monkeypatch):
    """The names and numbers that the engine gave before stock groups had `rank`, and nothing more is read for them."""
    def never(*_):
        raise AssertionError("no rank of an earlier day is asked for")

    monkeypatch.setattr(groups, "_with_members", never)
    days, rows, there = sparse_years(4)
    for i, (given, name, numbers) in enumerate(BEFORE):
        d = definition(*given, minimum=2)
        assert groups.name_of(d) == name
        np.testing.assert_allclose(run(table_of(tmp_path / str(i), days, rows, there), d)[[0, 13, 27, 39]], numbers, rtol=1e-12)


@pytest.mark.parametrize("value", [
    "rank(s.close, 5)", "rank()", "rank(x=s.close)", "s.rank", "s.dividend",
    "s.stock_id", "s.ticker", "s.name", "s.__dict__", "s.close[:, 0]", "s.close[-1]", "s.close[::-1]",
    "lag(s.close, -1)", "mean(s.close, 0)", "s.close.mean()", "np.roll(s.close, -1)", "s.close, s.open",
    "s", "print(s.close)", "s.close.tolist()", "s.close\nraise Exception(s.close)", "getattr(s, 'close')",
])
def test_refuses_before_any_data(value):
    with pytest.raises(ValueError):
        Program(definition(value)["code"], "mean")


def test_screen_checks_values_even_if_nobody_selected(lake, monkeypatch):
    original = Program.arrays

    def wrong(self, panel):
        mask, values = original(self, panel)
        return [mask, np.roll(values, -1, axis=0)]

    monkeypatch.setattr(Program, "arrays", wrong)
    with pytest.raises(ValueError, match="shorter history"):
        run(lake, definition(select="s.close < 0"))


@needs_sandbox
def test_sandbox(lake, tmp_path):
    storage, keys = lake
    runner = Runner(RunnerConfig(tmp_path / "jobs"))
    _, digest = load_index_document(storage)
    daily, count, last, screen = groups.compute(storage, digest, runner, "check", keys, definition(), 5)
    np.testing.assert_allclose(daily, [20, 20, 21, 20.5, np.nan, 20.5])
    assert last == keys[-1] and count == 1 and len(keys) - 2 in screen["cutoffs"]
    for d in (definition("1"), definition(select="s.close"), definition("s.sample_part")):
        with pytest.raises(groups.GroupError):
            groups.compute(storage, digest, runner, "check", keys, d, 5)
