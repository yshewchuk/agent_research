"""A made-up market of five-minute bars, and a test instance that holds it. Every number is
generated here; nothing comes from a vendor.

The market follows the exchange's real schedule of sessions (holidays, 13:00 early closes,
clock changes), and reproduces what the vendor's bars are known to do:

- the last regular bar (15:55 to 16:00) closes at the last trade before the closing auction, so
  its close differs from the official daily close by a few cents, and daily volume is larger than
  the sum of the regular five-minute volumes (the auction and after-hours trades);
- a thinly traded fund misses bars on most sessions, several an hour; those bars are simply
  absent, as in the curated data.

All funds share a market shock in every bar and a volatility level for each session, so the bars
of a session move together. Each fund may have its own planted effect.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd
import yaml

from engine.curated import month_partition, save_index, write_dataset, year_partition
from engine.intraday import session_schedule
from engine.sessions import EXCHANGE_TZ
from engine.storage import open_storage
from tests.stores import set_config


@dataclass
class Fund:
    start: float = 50.0
    beta: float = 1.0
    idio: float = 0.0006          # per-bar standard deviation of the fund's own return
    missing: float = 0.0          # chance that a bar is absent (a thinly traded fund)
    gap: float = 0.0              # standard deviation of the fund's own overnight gap, beside the market's
    volume: float = 50_000.0
    # the return over the last `planted_bars` bars of each session is `planted` times the return
    # over the first `planted_bars` bars, plus the usual noise
    planted: float = 0.0
    planted_bars: int = 6
    dividends: list = field(default_factory=list)    # (ex date, cash per share)
    splits: list = field(default_factory=list)       # (date, split_from, split_to)


def make_market(funds: dict[str, Fund], first: date, last: date, seed: int, market_vol: float = 0.0008,
                session_vol: float = 0.5, gap_vol: float = 0.004):
    """(bars_5m, bars_daily, splits, dividends) frames, in the curated layout."""
    rng = np.random.default_rng(seed)
    clock = session_schedule(first, last)
    keys, day, since, to_close = clock["key"], clock["session"], clock["since_open"], clock["to_close"]
    n = len(keys)
    sessions, which = np.unique(day, return_inverse=True)
    level = np.exp(rng.normal(0.0, session_vol, len(sessions)))[which]       # each session's volatility
    common = rng.normal(0.0, market_vol, n) * level
    gaps = rng.normal(0.0, gap_vol, len(sessions))
    first_bar = since == 1
    ends = pd.to_datetime(keys, unit="m").tz_localize(EXCHANGE_TZ)
    dates = pd.to_datetime(day, unit="D").date
    profile = 1.0 + 2.5 * np.exp(-(since - 1) / 6.0) + 1.5 * np.exp(-to_close / 6.0)   # U-shaped volume
    frames, daily = [], []
    split_rows, dividend_rows = [], []
    for name, f in funds.items():
        r = f.beta * common + rng.normal(0.0, f.idio, n) * level
        if f.planted:
            k = f.planted_bars
            opening_return = np.bincount(which, weights=np.where(since <= k, r, 0.0), minlength=len(sessions))
            r = r + np.where(to_close < k, f.planted * opening_return[which] / k, 0.0)
        own_gaps = rng.normal(0.0, f.gap, len(sessions)) if f.gap else 0.0
        opening = np.where(first_bar, (gaps * f.beta + own_gaps)[which], rng.normal(0.0, 0.0001, n))
        log_close = np.log(f.start) + np.cumsum(opening + r)
        close = np.exp(log_close)
        open_ = np.exp(log_close - r)
        # events, as traded: a dividend lowers the price from its ex date's open on, a split divides it
        raw_factor = np.ones(n)
        cash = np.zeros(n)
        for when, a, b in f.splits:
            at = int(np.searchsorted(day, (pd.Timestamp(when) - pd.Timestamp("1970-01-01")).days))
            raw_factor[at:] *= a / b             # as traded: split_from / split_to (engine/sandbox/market.py)
            split_rows.append((name, when, float(a), float(b)))
        for ex, amount in f.dividends:
            at = int(np.searchsorted(day, (pd.Timestamp(ex) - pd.Timestamp("1970-01-01")).days))
            cash[at:] += amount / raw_factor[at]  # paid per share as traded on the ex date
            dividend_rows.append((name, ex, amount))
        open_ = (open_ - cash) * raw_factor
        close = (close - cash) * raw_factor
        high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.0003, n)))
        low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.0003, n)))
        volume = np.round(f.volume * profile * level * rng.lognormal(0.0, 0.3, n) / raw_factor)
        keep = rng.random(n) >= f.missing
        bars = pd.DataFrame({
            "ticker": name, "date": dates, "known_date": dates,
            "bar_start": ends - pd.Timedelta(minutes=5), "bar_end": ends, "regular_session": True,
            "open": open_, "high": high, "low": low, "close": close, "volume": volume,
            "vwap": (open_ + close) / 2, "trades": np.maximum(1, (volume // 100)).astype("int64"),
        })[keep]
        frames.append(bars)
        # the official daily bar: the close is the auction's, a few cents from the last five-minute
        # close, and the volume includes the auction and later trades
        g = bars.groupby("date", sort=True)
        d = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                          "close": g["close"].last() + rng.normal(0.0, 0.03, g.ngroups),
                          "volume": g["volume"].sum() * 1.15}).reset_index()
        d["ticker"], d["known_date"], d["vwap"] = name, d["date"], (d["open"] + d["close"]) / 2
        daily.append(d)
    bars5 = pd.concat(frames, ignore_index=True)
    splits = pd.DataFrame(split_rows, columns=["ticker", "known_date", "split_from", "split_to"])
    dividends = pd.DataFrame(dividend_rows, columns=["ticker", "known_date", "cash_amount"])
    for frame in (splits, dividends):
        frame["known_date"] = pd.to_datetime(frame["known_date"]).dt.date
    return bars5, pd.concat(daily, ignore_index=True), splits, dividends


def write_market(inst, bars5: pd.DataFrame, daily: pd.DataFrame, splits: pd.DataFrame, dividends: pd.DataFrame,
                 blocks: dict | None = None, tradeable: list[str] | None = None, cap_date: str | None = None) -> None:
    """Write the market as the real store's curated zone (five-minute bars by month, daily bars,
    splits and dividends by year), with the instance's universe and the track's blocks."""
    storage = open_storage(inst)
    index = {"build_version": "1", "files": []}
    write_dataset(storage, index, "curated", "bars_5m", bars5, month_partition, "test", source="test")
    for name, frame in (("bars_daily", daily.assign(trades=100)), ("splits", splits),
                        ("dividends", dividends.assign(currency="USD", dividend_type="CD", frequency=4))):
        write_dataset(storage, index, "curated", name, frame, year_partition, "test", source="test")
    save_index(storage, index, "curated")
    symbols = sorted(set(bars5["ticker"]))
    traded = symbols if tradeable is None else tradeable
    set_config(inst, "universe", tradeable=traded, non_traded=[s for s in symbols if s not in traded],
               benchmark_fund=traded[0])
    f = inst.config_dir / "data.yaml"
    settings = yaml.safe_load(f.read_text())
    settings.setdefault("intraday", {}).update(blocks or {})
    if cap_date:
        settings["cap_date"] = cap_date
    f.write_text(yaml.safe_dump(settings))
