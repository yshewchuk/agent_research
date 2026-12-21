"""Calibration stores built from a research instance's curated data.

Disguised: tickers renamed, prices and volume scaled by hidden constants, calendar dates
replaced by day numbers. Pure noise: each fund's daily returns shuffled in time (the noise
store is disguised as well, so neither store carries recognisable names, levels or dates).

The mapping lives only in <calibration instance>/secrets/ (mode 600). It is never printed or logged.
"""
from __future__ import annotations

import json
import os
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ConfigError, Instance
from .curated import empty_frame, load_index, read_dataset, save_index, write_dataset
from .storage import Storage
from .util import sha256_hex

PRICE_COLS = ["open", "high", "low", "close", "vwap"]
STORE_ROOTS = {"disguised": "disguised/curated", "noise": "noise/curated"}
DAYS_PER_PARTITION = 365


# ---------- disguise ----------

def _multiplier(rng: np.random.Generator, lo: float, hi: float) -> float:
    """A constant clearly away from 1, so the real price level is not preserved."""
    m = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    return round(m, 6)


def make_mapping(tickers: list[str], earliest: date, seed: int, mode: str) -> dict:
    rng = np.random.default_rng([seed, 0 if mode == "disguised" else 1])
    real = set(tickers)
    names: dict[str, str] = {}
    used: set[str] = set()
    for t in sorted(tickers):
        while True:
            name = "".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), 6))
            if name not in used and name not in real:
                break
        used.add(name)
        names[t] = name
    funds = {}
    for t in sorted(tickers):
        while True:
            pm = _multiplier(rng, 0.2, 5.0)
            if abs(pm - 1) > 0.25:
                break
        while True:
            vm = _multiplier(rng, 0.2, 5.0)
            if abs(vm - 1) > 0.25 and abs(vm - pm) > 0.1:
                break
        funds[t] = {"name": names[t], "price_multiplier": pm, "volume_multiplier": vm}
    origin = earliest - timedelta(days=int(rng.integers(500, 5000)))
    return {"seed": seed, "mode": mode, "date_origin": origin.isoformat(), "funds": funds}


def _day_number(series: pd.Series, origin: date) -> pd.Series:
    return pd.Series([(d - origin).days for d in series], index=series.index, dtype="int64")


def apply_disguise(bars: pd.DataFrame, splits: pd.DataFrame, dividends: pd.DataFrame, mapping: dict):
    origin = date.fromisoformat(mapping["date_origin"])
    f = mapping["funds"]
    b = bars.copy()
    pm = b["ticker"].map(lambda t: f[t]["price_multiplier"])
    for c in PRICE_COLS:
        b[c] = b[c] * pm
    b["volume"] = b["volume"] * b["ticker"].map(lambda t: f[t]["volume_multiplier"])
    b["ticker"] = b["ticker"].map(lambda t: f[t]["name"])
    for c in ("date", "known_date"):
        b[c] = _day_number(b[c], origin)
    s = splits.copy()
    s["ticker"] = s["ticker"].map(lambda t: f[t]["name"])
    s["known_date"] = _day_number(s["known_date"], origin)
    d = dividends.copy()
    d["cash_amount"] = d["cash_amount"] * pd.Series([f[t]["price_multiplier"] for t in d["ticker"]], index=d.index, dtype=float)
    d["ticker"] = d["ticker"].map(lambda t: f[t]["name"])
    d["known_date"] = _day_number(d["known_date"], origin)
    return b, s, d


def reverse_disguise(bars: pd.DataFrame, splits: pd.DataFrame, dividends: pd.DataFrame, mapping: dict):
    """Apply the mapping backwards (used to prove the disguise loses nothing)."""
    origin = date.fromisoformat(mapping["date_origin"])
    inv = {v["name"]: (k, v) for k, v in mapping["funds"].items()}

    def day(series):
        return pd.Series([origin + timedelta(days=int(n)) for n in series], index=series.index, dtype="object")

    b = bars.copy()
    for c in PRICE_COLS:
        b[c] = b[c] / b["ticker"].map(lambda n: inv[n][1]["price_multiplier"])
    b["volume"] = b["volume"] / b["ticker"].map(lambda n: inv[n][1]["volume_multiplier"])
    b["ticker"] = b["ticker"].map(lambda n: inv[n][0])
    b["date"], b["known_date"] = day(b["date"]), day(b["known_date"])
    s = splits.copy()
    s["ticker"] = s["ticker"].map(lambda n: inv[n][0])
    s["known_date"] = day(s["known_date"])
    d = dividends.copy()
    d["cash_amount"] = d["cash_amount"] / pd.Series([inv[n][1]["price_multiplier"] for n in d["ticker"]], index=d.index, dtype=float)
    d["ticker"] = d["ticker"].map(lambda n: inv[n][0])
    d["known_date"] = day(d["known_date"])
    return b, s, d


# ---------- pure noise ----------

def shuffle_returns(bars: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Per fund: close-to-close returns permuted in time with a seeded permutation and the price
    path rebuilt. Each day's bar shape (open, high, low, vwap relative to close; volume; trades)
    travels with its return. The first bar is unchanged."""
    out = []
    for i, (t, g) in enumerate(bars.sort_values(["ticker", "date"]).groupby("ticker", sort=True)):
        g = g.reset_index(drop=True).copy()
        n = len(g)
        if n > 2:
            rng = np.random.default_rng([seed, i])
            perm = rng.permutation(n - 1)
            close = g["close"].to_numpy(dtype=float)
            ret = close[1:] / close[:-1]
            new_close = np.empty(n)
            new_close[0] = close[0]
            new_close[1:] = close[0] * np.cumprod(ret[perm])
            for c in ("open", "high", "low", "vwap"):
                ratio = (g[c].to_numpy(dtype=float)[1:] / close[1:])[perm]
                g.loc[1:, c] = ratio * new_close[1:]
            g.loc[1:, "volume"] = g["volume"].to_numpy(dtype=float)[1:][perm]
            g.loc[1:, "trades"] = g["trades"].to_numpy()[1:][perm]
            g["close"] = new_close
        out.append(g)
    return pd.concat(out, ignore_index=True) if out else bars


# ---------- build ----------

def _write_secret(path: Path, mapping: dict) -> None:
    path.parent.mkdir(exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        json.dump(mapping, fh, indent=2, sort_keys=True)
    os.chmod(path, 0o600)


def build_calibration_store(
    cal: Instance, source: Instance, source_storage: Storage, target_storage: Storage, mode: str, seed: int
) -> dict:
    if cal.kind != "calibration":
        raise ConfigError("this command needs a calibration instance (research init PATH --kind calibration)")
    if mode not in STORE_ROOTS:
        raise ConfigError("mode must be 'disguised' or 'noise'")
    root = STORE_ROOTS[mode]
    wanted = cal.all_tickers
    sidx = load_index(source_storage)
    bars = read_dataset(source_storage, "bars_daily", index=sidx)
    splits = read_dataset(source_storage, "splits", index=sidx)
    divs = read_dataset(source_storage, "dividends", index=sidx)
    present = sorted(set(bars["ticker"]) & set(wanted))
    missing = sorted(set(wanted) - set(present))
    if not present:
        raise ConfigError("the source curated zone holds none of the calibration universe's tickers")
    bars = bars[bars["ticker"].isin(present)]
    splits = splits[splits["ticker"].isin(present)]
    divs = divs[divs["ticker"].isin(present)]
    if mode == "noise":
        bars = shuffle_returns(bars, seed)
        splits, divs = empty_frame("splits"), empty_frame("dividends")
    dates = list(bars["date"]) + list(divs["known_date"]) + list(splits["known_date"])
    mapping = make_mapping(present, min(dates), seed, mode)
    b, s, d = apply_disguise(bars, splits, divs, mapping)

    index = {"build_version": "1", "files": [], "store": mode}
    inputs = sha256_hex(f"{mode}:{seed}:{sidx_fingerprint(sidx)}".encode())
    part = lambda df: "year=" + (df["known_date"] // DAYS_PER_PARTITION).astype(str).str.zfill(3)  # noqa: E731
    for name, df in (("bars_daily", b), ("splits", s), ("dividends", d)):
        write_dataset(target_storage, index, root, name, df, part, inputs, day_numbers=True, source=f"calibration:{mode}")
    save_index(target_storage, index, root)
    _write_secret(cal.secrets_dir / f"{mode}_mapping.json", mapping)
    return {"funds": len(present), "missing_in_source": missing,
            "rows": {"bars_daily": len(b), "splits": len(s), "dividends": len(d)}}


def sidx_fingerprint(index: dict) -> str:
    return sha256_hex(json.dumps([e["sha256"] for e in index["files"]], sort_keys=True).encode())
