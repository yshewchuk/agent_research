"""Calibration stores built from a research instance's curated data.

Disguised: tickers renamed, prices and volume scaled by hidden constants, calendar dates
replaced by day numbers. Pure noise: each fund's daily returns shuffled in time (the noise
store is disguised as well, so neither store carries recognisable names, levels or dates).

The mapping lives only in <calibration instance>/secrets/ (mode 600). It is never printed or logged.
"""
from __future__ import annotations

import bisect
import json
import os
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ConfigError, Instance
from .curated import empty_frame, load_index, read_dataset, save_index, write_dataset
from .storage import Storage
from .util import pretty_json, sha256_hex

PRICE_COLS = ["open", "high", "low", "close", "vwap"]
STORE_ROOTS = {"disguised": "disguised/curated", "noise": "noise/curated"}
DAYS_PER_PARTITION = 250


# ---------- disguise ----------

def _multiplier(rng: np.random.Generator, lo: float, hi: float) -> float:
    """A constant clearly away from 1, so the real price level is not preserved."""
    m = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    return round(m, 6)


def make_mapping(tickers: list[str], calendar: list[date], seed: int, mode: str) -> dict:
    """Hidden constants, names and the trading-day calendar. `calendar` is the sorted union of
    bar dates; day numbers are offset + position in it, so they have no weekend or holiday gaps."""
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
    offset = int(rng.integers(1000, 100000))
    return {"seed": seed, "mode": mode, "day_offset": offset,
            "calendar": [d.isoformat() for d in calendar], "funds": funds}


def _trading_calendar(bars: pd.DataFrame) -> list[date]:
    return sorted(set(bars["date"]))


def _to_day_numbers(series: pd.Series, mapping: dict) -> pd.Series:
    """Position in the calendar plus the offset. Events on a non-trading day move to the first trading
    day on or after it (never earlier); dates outside the calendar give -1 (caller drops them)."""
    cal = [date.fromisoformat(d) for d in mapping["calendar"]]
    out = []
    for d in series:
        i = bisect.bisect_left(cal, d)
        out.append(mapping["day_offset"] + i if i < len(cal) and d >= cal[0] else -1)
    return pd.Series(out, index=series.index, dtype="int64")


def apply_disguise(bars: pd.DataFrame, splits: pd.DataFrame, dividends: pd.DataFrame, mapping: dict):
    f = mapping["funds"]
    b = bars.copy()
    pm = b["ticker"].map(lambda t: f[t]["price_multiplier"])
    for c in PRICE_COLS:
        b[c] = b[c] * pm
    b["volume"] = b["volume"] * b["ticker"].map(lambda t: f[t]["volume_multiplier"])
    b["trades"] = pd.Series([pd.NA] * len(b), index=b.index, dtype="Int64")  # a real level: not kept
    b["ticker"] = b["ticker"].map(lambda t: f[t]["name"])
    for c in ("date", "known_date"):
        b[c] = _to_day_numbers(b[c], mapping)
    s = splits.copy()
    s["known_date"] = _to_day_numbers(s["known_date"], mapping)
    s = s[s["known_date"] >= 0].copy()
    s["ticker"] = s["ticker"].map(lambda t: f[t]["name"])
    d = dividends.copy()
    d["known_date"] = _to_day_numbers(d["known_date"], mapping)
    d = d[d["known_date"] >= 0].copy()
    d["cash_amount"] = d["cash_amount"] * pd.Series([f[t]["price_multiplier"] for t in d["ticker"]], index=d.index, dtype=float)
    d["ticker"] = d["ticker"].map(lambda t: f[t]["name"])
    return b, s, d


def reverse_disguise(bars: pd.DataFrame, splits: pd.DataFrame, dividends: pd.DataFrame, mapping: dict):
    """Apply the mapping backwards (used to prove the disguise loses nothing it should keep).
    Trade counts are gone by design; events that were moved to a later trading day come back on that day."""
    cal = [date.fromisoformat(d) for d in mapping["calendar"]]
    off = mapping["day_offset"]
    inv = {v["name"]: (k, v) for k, v in mapping["funds"].items()}

    def day(series):
        return pd.Series([cal[int(n) - off] for n in series], index=series.index, dtype="object")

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

def split_adjust(bars: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """Put each fund's prices and volume on the latest share basis. A split of split_from old shares
    into split_to new shares on its execution date multiplies earlier prices by split_from / split_to
    and divides earlier volume by it (4 old shares into 1 new: earlier prices x4, later closes are ~4x higher)."""
    b = bars.copy()
    factor = pd.Series(1.0, index=b.index)
    for t, g in splits.groupby("ticker"):
        mine = b["ticker"] == t
        for sp in g.itertuples():
            factor[mine & (b["date"] < sp.known_date)] *= sp.split_from / sp.split_to
    for c in PRICE_COLS:
        b[c] = b[c] * factor
    b["volume"] = b["volume"] / factor
    return b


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
    """Write the mapping to a fresh 0600 file and move it into place, so an existing file with looser
    permissions is never reused and a failure leaves the previous mapping intact."""
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_name(path.name + f".new-{os.getpid()}")
    tmp.unlink(missing_ok=True)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(mapping, fh, indent=2, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
        dfd = os.open(path.parent, os.O_RDONLY)  # make the rename itself durable
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        tmp.unlink(missing_ok=True)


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
        bars = shuffle_returns(split_adjust(bars, splits), seed)
        splits, divs = empty_frame("splits"), empty_frame("dividends")
    mapping = make_mapping(present, _trading_calendar(bars), seed, mode)
    b, s, d = apply_disguise(bars, splits, divs, mapping)

    index = {"build_version": "1", "files": [], "store": mode}
    inputs = sha256_hex(f"{mode}:{seed}:{sidx_fingerprint(sidx)}".encode())
    part = lambda df: "block=" + (df["known_date"] // DAYS_PER_PARTITION).astype(str).str.zfill(4)  # noqa: E731
    old = load_index(target_storage, root) if target_storage.exists(f"{root}/index.json") else {"files": []}
    secret = cal.secrets_dir / f"{mode}_mapping.json"

    # 1. new data goes under new keys, so the previous store stays complete and usable
    for name, df in (("bars_daily", b), ("splits", s), ("dividends", d)):
        write_dataset(target_storage, index, root, name, df, part, inputs, day_numbers=True,
                      source=f"calibration:{mode}", key_tag=inputs[:12])
    # 2. the matching mapping is made durable (the previous one is kept as .prev until the switch)
    prev = secret.with_name(secret.name + ".prev")
    if secret.exists():
        prev.unlink(missing_ok=True)
        fd = os.open(prev, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(secret.read_bytes())
    _write_secret(secret, mapping)
    # 3. the index and store.json publish the new version
    save_index(target_storage, index, root)
    cal_dates = [date.fromisoformat(x) for x in mapping["calendar"]]
    cap = date.fromisoformat(str(source.data_settings["cap_date"]))
    off = mapping["day_offset"]
    meta = {"store": mode, "cap_day": off + bisect.bisect_right(cal_dates, cap) - 1,
            "first_day": off, "last_day": off + len(cal_dates) - 1}
    target_storage.put(f"{root}/store.json", pretty_json(meta))
    # 4. superseded files and the previous mapping are removed
    keep = {e["key"] for e in index["files"]}
    for e in old["files"]:
        if e["key"] not in keep and target_storage.exists(e["key"]):
            target_storage.delete(e["key"])
    prev.unlink(missing_ok=True)
    # 5. sweep: parquet files under the store that the index does not reference (crashed or older builds)
    for k in target_storage.list(root):
        if k.endswith(".parquet") and k not in keep:
            target_storage.delete(k)
    return {"funds": len(present), "missing_in_source": missing,
            "rows": {"bars_daily": len(b), "splits": len(s), "dividends": len(d)}}


def sidx_fingerprint(index: dict) -> str:
    return sha256_hex(json.dumps([e["sha256"] for e in index["files"]], sort_keys=True).encode())
