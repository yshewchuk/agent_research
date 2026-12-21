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


def test_reverse_mapping_reproduces_source(setup):
    src_inst, cal, src, tgt = setup
    build_calibration_store(cal, src_inst, src, tgt, "disguised", seed=11)
    mapping = json.loads((cal.secrets_dir / "disguised_mapping.json").read_text())
    b, s, d = reverse_disguise(*tables(tgt, "disguised/curated"), mapping)
    cols = ["ticker", "date"]
    real = read_dataset(src, "bars_daily").sort_values(cols).reset_index(drop=True)
    got = b.sort_values(cols).reset_index(drop=True)[list(real.columns)]
    pd.testing.assert_frame_equal(got, real, check_dtype=False, rtol=1e-9)
    rs = read_dataset(src, "splits")
    pd.testing.assert_frame_equal(s.reset_index(drop=True)[list(rs.columns)], rs, check_dtype=False)
    rd = read_dataset(src, "dividends").sort_values(["ticker", "known_date"]).reset_index(drop=True)
    gd = d.sort_values(["ticker", "known_date"]).reset_index(drop=True)[list(rd.columns)]
    pd.testing.assert_frame_equal(gd, rd, check_dtype=False, rtol=1e-9)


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


def test_noise_keeps_return_set_not_order(setup, tmp_path):
    src_inst, cal, src, tgt = setup
    build_calibration_store(cal, src_inst, src, tgt, "noise", seed=5)
    mapping = json.loads((cal.secrets_dir / "noise_mapping.json").read_text())
    bars, splits, divs = tables(tgt, "noise/curated")
    assert splits.empty and divs.empty
    real = read_dataset(src, "bars_daily").sort_values(["ticker", "date"])
    for t, f in mapping["funds"].items():
        r = real[real.ticker == t]["close"].pct_change().dropna().to_numpy()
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
