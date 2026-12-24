"""Anonymous daily arrays, measured only on invented stocks."""
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from engine import stock_groups as groups
from engine import stock_table
from engine.curated import load_index, load_index_document, save_index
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
    # History crosses the year for the twenty continuing members.
    np.testing.assert_allclose(run(lake, definition("lag(s.close, 1)")),
                               [np.nan, 20, 20.5, 20.5, np.nan, np.nan])
    np.testing.assert_allclose(run(lake, definition("mean(s.close, 2)")),
                               [np.nan, 20, 20.5, 20.5, np.nan, np.nan])
    assert np.isnan(run(lake, definition(select="s.close > 20"))).all()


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


@pytest.mark.parametrize("value", [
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
