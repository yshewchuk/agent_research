import json
import stat
from datetime import date

import numpy as np
import pandas as pd
import pytest

from engine.calibration import build_calibration_store, reverse_disguise
from engine.config import ConfigError
from engine.curated import load_index, read_dataset
from engine.storage import LocalStorage
from engine.workingcopy import working_copy
from tests.helpers import FUNDS, populate


@pytest.fixture
def setup(research_instance, calibration_instance, tmp_path):
    src = populate(research_instance, tmp_path / "srclake")
    # calibration universe for these tests is the synthetic tickers
    (calibration_instance.config_dir / "universe.yaml").write_text(
        "tradeable: [AAA, BBB]\nnon_traded: [CCC]\n")
    tgt = LocalStorage(tmp_path / "callake")
    return research_instance, calibration_instance, src, tgt


def tables(storage, root):
    idx = load_index(storage, root)
    return [read_dataset(storage, n, root, idx, day_numbers=True) for n in ("bars_daily", "splits", "dividends")]


def test_disguise_hides_tickers_prices_and_dates(setup):
    src_inst, cal, src, tgt = setup
    info = build_calibration_store(cal, src_inst, src, tgt, "disguised", seed=7)
    assert info["funds"] == 3
    bars, splits, divs = tables(tgt, "disguised/curated")
    real = read_dataset(src, "bars_daily")
    assert not set(bars["ticker"]) & set(FUNDS)
    assert not any(t in str(k) for k in tgt.list() for t in FUNDS)
    assert bars["date"].dtype == np.int64 and bars["known_date"].dtype == np.int64
    assert not any(isinstance(v, date) for v in bars["date"])
    # every fund's price level differs from the real one
    mapping = json.loads((cal.secrets_dir / "disguised_mapping.json").read_text())
    for t, f in mapping["funds"].items():
        assert abs(f["price_multiplier"] - 1) > 0.25 and f["volume_multiplier"] != f["price_multiplier"]
        real_close = real[real.ticker == t]["close"].median()
        new_close = bars[bars.ticker == f["name"]]["close"].median()
        assert abs(new_close / real_close - f["price_multiplier"]) < 1e-6
    # no calendar date anywhere in any stored file's metadata or index
    idx = json.dumps(load_index(tgt, "disguised/curated"))
    assert not __import__("re").search(r"\d{4}-\d{2}-\d{2}", idx)
    assert len(splits) == 1 and len(divs) == 5


def test_mapping_only_in_secrets_with_mode_600_and_not_printed(setup, capsys):
    src_inst, cal, src, tgt = setup
    build_calibration_store(cal, src_inst, src, tgt, "disguised", seed=7)
    f = cal.secrets_dir / "disguised_mapping.json"
    assert stat.S_IMODE(f.stat().st_mode) == 0o600
    names = [v["name"] for v in json.loads(f.read_text())["funds"].values()]
    # real tickers appear nowhere outside secrets/, and no other mapping file exists
    for p in list(cal.path.rglob("*")) + list((tgt.root).rglob("*")):
        if p.is_file() and p != f and ".git" not in p.parts and "config" not in p.parts:
            assert "mapping" not in p.name, p
            if p.suffix == ".parquet":
                assert not set(pd.read_parquet(p)["ticker"]) & set(FUNDS), p
            else:
                assert not any(t.encode() in p.read_bytes() for t in FUNDS), p
    out = capsys.readouterr()
    assert not any(n in out.out + out.err for n in names)


def test_day_numbers_are_trading_days_without_gaps(setup):
    src_inst, cal, src, tgt = setup
    for mode in ("disguised", "noise"):
        t = LocalStorage(tgt.root.parent / f"gaps-{mode}")
        build_calibration_store(cal, src_inst, src, t, mode, seed=2)
        bars, splits, divs = tables(t, f"{mode}/curated")
        days = np.array(sorted(set(bars["date"])))
        assert (np.diff(days) == 1).all()  # no weekend or holiday gaps
        assert (bars["known_date"] == bars["date"]).all()
        for ev in (splits, divs):
            assert set(ev["known_date"]) <= set(days)
        mapping = json.loads((cal.secrets_dir / f"{mode}_mapping.json").read_text())
        assert days.min() == mapping["day_offset"]
        assert "calendar" in mapping and len(mapping["calendar"]) == len(days)


def test_trades_not_kept(setup):
    src_inst, cal, src, tgt = setup
    real = set(read_dataset(src, "bars_daily")["trades"])
    assert real  # the source does carry real counts
    for mode in ("disguised", "noise"):
        t = LocalStorage(tgt.root.parent / f"tr-{mode}")
        build_calibration_store(cal, src_inst, src, t, mode, seed=2)
        bars = tables(t, f"{mode}/curated")[0]
        assert "trades" in bars.columns and bars["trades"].isna().all()


def test_reverse_mapping_reproduces_source(setup):
    src_inst, cal, src, tgt = setup
    build_calibration_store(cal, src_inst, src, tgt, "disguised", seed=11)
    mapping = json.loads((cal.secrets_dir / "disguised_mapping.json").read_text())
    b, s, d = reverse_disguise(*tables(tgt, "disguised/curated"), mapping)
    cols = ["ticker", "date"]
    real = read_dataset(src, "bars_daily").sort_values(cols).reset_index(drop=True)
    got = b.sort_values(cols).reset_index(drop=True)[list(real.columns)]
    assert list(got["date"]) == list(real["date"]) and list(got["ticker"]) == list(real["ticker"])
    assert list(got["known_date"]) == list(real["known_date"])
    keep = [c for c in real.columns if c != "trades"]  # trade counts are dropped by design
    pd.testing.assert_frame_equal(got[keep], real[keep], check_dtype=False, rtol=1e-9)
    # events that fall on trading days inside the bar window come back exactly
    trading = set(real["date"])
    lo, hi = real["date"].min(), real["date"].max()
    rs = read_dataset(src, "splits")
    rs = rs[rs["known_date"].isin(trading)]
    pd.testing.assert_frame_equal(s.reset_index(drop=True)[list(rs.columns)], rs.reset_index(drop=True), check_dtype=False)
    rd = read_dataset(src, "dividends")
    on_trading = rd[rd["known_date"].isin(trading)].sort_values(["ticker", "known_date"]).reset_index(drop=True)
    gd = d.sort_values(["ticker", "known_date"]).reset_index(drop=True)[list(rd.columns)]
    got_exact = gd[gd["known_date"].isin(set(on_trading["known_date"]))].reset_index(drop=True)
    pd.testing.assert_frame_equal(got_exact, on_trading, check_dtype=False, rtol=1e-9)
    # off-day events inside the window move to the next trading day, never earlier
    moved = rd[(rd["known_date"] >= lo) & (rd["known_date"] <= hi) & ~rd["known_date"].isin(trading)]
    assert len(moved) > 0 and len(gd) == len(rd[(rd["known_date"] >= lo) & (rd["known_date"] <= hi)])
    for orig in moved["known_date"]:
        assert min(t for t in trading if t >= orig) in set(gd["known_date"])


def test_disguise_deterministic_given_seed(setup, tmp_path):
    src_inst, cal, src, tgt = setup
    build_calibration_store(cal, src_inst, src, tgt, "disguised", seed=3)
    first = {k: tgt.get(k) for k in tgt.list()}
    secret1 = (cal.secrets_dir / "disguised_mapping.json").read_bytes()
    tgt2 = LocalStorage(tmp_path / "callake2")
    build_calibration_store(cal, src_inst, src, tgt2, "disguised", seed=3)
    assert {k: tgt2.get(k) for k in tgt2.list()} == first
    assert (cal.secrets_dir / "disguised_mapping.json").read_bytes() == secret1
    tgt3 = LocalStorage(tmp_path / "callake3")
    build_calibration_store(cal, src_inst, src, tgt3, "disguised", seed=4)
    assert {k: tgt3.get(k) for k in tgt3.list()} != first


def adjusted_returns(real, splits, ticker):
    """Independent split adjustment: earlier closes times split_from / split_to."""
    g = real[real.ticker == ticker].sort_values("date")
    close = g["close"].to_numpy(dtype=float).copy()
    for sp in splits[splits.ticker == ticker].itertuples():
        close[(g["date"] < sp.known_date).to_numpy()] *= sp.split_from / sp.split_to
    return close[1:] / close[:-1] - 1


def test_noise_has_no_split_sized_jumps(setup):
    src_inst, cal, src, tgt = setup
    build_calibration_store(cal, src_inst, src, tgt, "noise", seed=5)
    mapping = json.loads((cal.secrets_dir / "noise_mapping.json").read_text())
    bars, splits, divs = tables(tgt, "noise/curated")
    real, rsplits = read_dataset(src, "bars_daily"), read_dataset(src, "splits")
    assert len(rsplits) == 1 and splits.empty and divs.empty
    assert abs(real[real.ticker == "AAA"].sort_values("date")["close"].pct_change()).max() > 0.4  # source has the split
    name = mapping["funds"]["AAA"]["name"]
    n = bars[bars.ticker == name].sort_values("date")["close"].pct_change().dropna().to_numpy()
    adj = adjusted_returns(real, rsplits, "AAA")
    assert np.abs(n).max() <= np.abs(adj).max() + 1e-9
    np.testing.assert_allclose(np.sort(n), np.sort(adj), rtol=1e-6, atol=1e-9)
    from engine.quality import run_checks
    r = run_checks(bars, splits, divs, 0.25)
    assert r.findings["price_jumps_without_split"] == []


def test_noise_keeps_return_set_not_order(setup, tmp_path):
    src_inst, cal, src, tgt = setup
    build_calibration_store(cal, src_inst, src, tgt, "noise", seed=5)
    mapping = json.loads((cal.secrets_dir / "noise_mapping.json").read_text())
    bars, splits, divs = tables(tgt, "noise/curated")
    assert splits.empty and divs.empty
    real = read_dataset(src, "bars_daily").sort_values(["ticker", "date"])
    for t, f in mapping["funds"].items():
        r = adjusted_returns(real, read_dataset(src, "splits"), t)
        n = bars[bars.ticker == f["name"]].sort_values("date")["close"].pct_change().dropna().to_numpy()
        assert len(r) == len(n)
        np.testing.assert_allclose(np.sort(n), np.sort(r), rtol=1e-6, atol=1e-9)
        assert not np.allclose(n, r)
    # reproducible from the seed, different for another seed
    tgt2 = LocalStorage(tmp_path / "n2")
    build_calibration_store(cal, src_inst, src, tgt2, "noise", seed=5)
    assert {k: tgt.get(k) for k in tgt.list()} == {k: tgt2.get(k) for k in tgt2.list()}
    tgt3 = LocalStorage(tmp_path / "n3")
    build_calibration_store(cal, src_inst, src, tgt3, "noise", seed=6)
    assert {k: tgt.get(k) for k in tgt.list()} != {k: tgt3.get(k) for k in tgt3.list()}


def test_requires_calibration_instance(research_instance, tmp_path):
    src = populate(research_instance, tmp_path / "s")
    with pytest.raises(ConfigError):
        build_calibration_store(research_instance, research_instance, src, LocalStorage(tmp_path / "t"), "disguised", 1)


def test_cap_as_day_number_on_disguised_store(setup):
    src_inst, cal, src, tgt = setup
    build_calibration_store(cal, src_inst, src, tgt, "disguised", seed=7)
    full = tables(tgt, "disguised/curated")[0]
    cap = int(full["known_date"].median())
    with working_copy(cal, tgt, str(cap), store="disguised") as wc:
        t = wc.table("bars_daily")
        assert 0 < len(t) < len(full) and t["known_date"].max() <= cap
    with pytest.raises(ValueError):
        with working_copy(cal, tgt, "2021-06-30", store="disguised"):
            pass
