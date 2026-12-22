"""Build small stores inside a test instance, the way milestone 1's builders lay them out."""
from __future__ import annotations

import json

import pandas as pd
import yaml

from engine.curated import save_index, write_dataset, year_partition
from engine.storage import open_storage
from engine.util import pretty_json
from engine.workingcopy import STORE_ROOTS


def _block_partition(df: pd.DataFrame) -> pd.Series:
    return "block=" + (df["known_date"] // 250).astype(str).str.zfill(4)


def write_store(inst, store: str, bars: pd.DataFrame, splits: pd.DataFrame, dividends: pd.DataFrame, cap,
                mapping: dict | None = None, finder_unseen_bars: int | None = 0,
                strategy_funds_from_signals: bool | None = False, series: pd.DataFrame | None = None,
                catalogue: dict | None = None, min_independent_windows: int | None = 0):
    """Write bars, splits and dividends as store `store` of the instance, and set its cap:
    `cap_date` in config/data.yaml for the real store, `store.json` for a disguised or noise one.
    `mapping` ({real ticker: made-up name}) is written as the calibration mapping, if given.

    `finder_unseen_bars` is written to config/research.yaml unless it is None. It is 0 by
    default, so that a finder sees the whole store as it did before the setting existed: the
    template's 504 bars held back are more than most test stores hold.

    `strategy_funds_from_signals` is written there too unless it is None. It is off by default,
    so that a test strategy may hold any tradeable fund as before the rule existed: most test
    strategies read no signal. The tests of the rule turn it on (tests/test_boundaries.py).

    `min_independent_windows` is written there too unless it is None: 0 by default, since most test
    stores are too short for the template's floor of 50. tests/test_series.py turns it on.

    `series` (ticker, date, known_date, value) is written as `series_daily`, with a catalogue
    entry for each name: the one given in `catalogue`, or a plain made-up one."""
    storage = open_storage(inst)
    root = STORE_ROOTS[store]
    numbered = store != "curated"
    bars = bars.assign(trades=100)
    dividends = dividends.assign(currency="USD", dividend_type="CD", frequency=4)
    index = {"build_version": "1", "files": []}
    part = _block_partition if numbered else year_partition
    for name, frame in (("bars_daily", bars), ("splits", splits), ("dividends", dividends)):
        write_dataset(storage, index, root, name, frame, part, "test", day_numbers=numbered, source="test")
    if series is not None:
        write_dataset(storage, index, root, "series_daily", series, part, "test", day_numbers=numbered, source="test")
        index["series"] = {name: (catalogue or {}).get(name) or made_up_entry(rows)
                           for name, rows in series.groupby("ticker")}
    save_index(storage, index, root)
    if numbered:
        days = sorted(set(bars["date"]))
        storage.put(f"{root}/store.json", pretty_json(
            {"store": store, "cap_day": int(cap), "first_day": int(days[0]), "last_day": int(days[-1])}))
        if mapping is not None:
            inst.secrets_dir.mkdir(exist_ok=True)
            (inst.secrets_dir / f"{store}_mapping.json").write_text(json.dumps(
                {"funds": {real: {"name": name} for real, name in mapping.items()}}))
    else:
        f = inst.config_dir / "data.yaml"
        settings = yaml.safe_load(f.read_text())
        settings["cap_date"] = str(cap)
        f.write_text(yaml.safe_dump(settings))
    if finder_unseen_bars is not None:
        set_config(inst, "research", finder_unseen_bars=finder_unseen_bars)
    if strategy_funds_from_signals is not None:
        set_config(inst, "research", strategy_funds_from_signals=strategy_funds_from_signals)
    if min_independent_windows is not None:
        set_config(inst, "research", min_independent_windows=min_independent_windows)
    return storage


def made_up_entry(rows: pd.DataFrame, known: str = "the same day, after the close", published_from=None) -> dict:
    """A catalogue entry for a made-up series, from its rows."""
    from engine.series import entry

    return entry("a made-up series", "points", "made_up", rows["date"].min(), rows["date"].max(), known, published_from)


def set_config(inst, name: str, **values) -> None:
    f = inst.config_dir / f"{name}.yaml"
    settings = (yaml.safe_load(f.read_text()) or {}) if f.is_file() else {}
    settings.update(values)
    f.write_text(yaml.safe_dump(settings))
