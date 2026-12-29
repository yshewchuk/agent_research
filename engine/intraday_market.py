"""A made-up market of five-minute bars, and a throwaway instance that holds it. Every number is
generated here; nothing comes from a vendor.

The market follows the exchange's real schedule of sessions (holidays, 13:00 early closes,
clock changes), and reproduces what the vendor's bars are known to do:

- the last regular bar (15:55 to 16:00) closes at the last trade before the closing auction, so
  its close differs from the official daily close by a few cents, and daily volume is larger than
  the sum of the regular five-minute volumes (the auction and after-hours trades);
- a thinly traded fund misses bars on most sessions, several an hour; those bars are simply
  absent, as in the curated data.

By default all funds share a market shock in every bar and a volatility level for each session,
so the bars of a session move together. Each fund may have its own planted effect.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import ConfigError, Instance
from .curated import month_partition, save_index, write_dataset, year_partition
from .instance import init_instance
from .intraday import TRACK, blocks, session_schedule
from .sessions import EXCHANGE_TZ
from .storage import open_storage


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
    volume_echo: float = 0.0      # the same for volume: what the first bars' volume has beyond the session's level, in logs
    reversion: float = 0.0        # fraction of the deviation from the shared path removed per bar
    log_vol_sd: float = 0.0       # standard deviation of the fund's own log volatility by session
    dividends: list = field(default_factory=list)    # (ex date, cash per share)
    splits: list = field(default_factory=list)       # (date, split_from, split_to)


def make_market(funds: dict[str, Fund], first: date, last: date, seed: int, market_vol: float = 0.0008,
                session_vol: float = 0.5, gap_vol: float = 0.004, uniform_bars: bool = False):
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
    if uniform_bars:
        profile = 1.0
    frames, daily = [], []
    split_rows, dividend_rows = [], []
    for name, f in funds.items():
        r = f.beta * common + rng.normal(0.0, f.idio, n) * level
        if f.log_vol_sd:
            r *= np.exp(rng.normal(0.0, f.log_vol_sd, len(sessions)))[which]
        if f.planted:
            k = f.planted_bars
            opening_return = np.bincount(which, weights=np.where(since <= k, r, 0.0), minlength=len(sessions))
            r = r + np.where(to_close < k, f.planted * opening_return[which] / k, 0.0)
        own_gaps = rng.normal(0.0, f.gap, len(sessions)) if f.gap else 0.0
        opening = rng.normal(0.0, 0.0001, n)
        if not uniform_bars:
            opening = np.where(first_bar, (gaps * f.beta + own_gaps)[which], opening)
        if f.reversion:
            # Both legs follow the same path plus an AR(1) deviation. Apply the correction
            # after the next open, so it is in the measured open-to-open relative return.
            deviation = 0.0
            for i, shock in enumerate(opening + r - f.beta * common):
                r[i] -= f.reversion * deviation
                deviation = (1 - f.reversion) * deviation + shock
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
        noise = rng.normal(0.0, 0.3, n)
        if f.volume_echo:
            extra = np.bincount(which, weights=np.where(since <= f.planted_bars, noise, 0.0), minlength=len(sessions))
            noise = noise + np.where(to_close < f.planted_bars, f.volume_echo * extra[which] / f.planted_bars, 0.0)
        volume = np.round(f.volume * profile * level * np.exp(noise) / raw_factor)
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
    universe = dict(tradeable=traded, non_traded=[s for s in symbols if s not in traded],
                    benchmark_fund=traded[0], inverse_of={})
    (inst.config_dir / "universe.yaml").write_text(yaml.safe_dump(universe))
    f = inst.config_dir / "data.yaml"
    settings = yaml.safe_load(f.read_text())
    settings.setdefault("intraday", {}).update(blocks or {})
    if cap_date:
        settings["cap_date"] = cap_date
    f.write_text(yaml.safe_dump(settings))


REVERSION = 0.04
LOG_VOL_SD = 0.07


def trial_market(first: date, last: date, seed: int, *, planted: bool, funds: int = 5):
    """Return the four market tables and a private answers document for the finder scorer.

    No daily volume profile, common volatility level or special distribution of overnight
    jumps. In the noise version every fund has independent returns and volumes throughout.
    """
    if funds < 3:
        raise ValueError("a trial market needs at least three funds")
    names = [f"FABLE-{i:02d}" for i in range(1, funds + 1)]
    a, b, c = names[:3]
    universe = {name: Fund(beta=0.0) for name in names}
    answers = {"store": TRACK, "expect_nothing": not planted}
    if planted:
        universe[a] = Fund(reversion=REVERSION)
        universe[b] = Fund(reversion=REVERSION)
        universe[c] = Fund(beta=0.0, log_vol_sd=LOG_VOL_SD)
        answers["relationships"] = [
            {"id": "spread", "kind": "pair", "symbols": [a, b],
             "note": f"Higher 60-bar z-score of log({a}/{b}) predicts lower {a} minus {b} return "
                     f"over the next 10 bars. Each bar removes {REVERSION:.0%} of the deviation."},
            {"id": "scale", "kind": "volatility_persistence", "symbol": c,
             "note": f"Higher standard deviation of {c} log returns over 10 bars predicts higher "
                     f"volatility over the next 10 bars. Session log volatility has SD {LOG_VOL_SD}."},
        ]
    tables = make_market(universe, first, last, seed, session_vol=0.0, uniform_bars=True)
    return tables, answers


def _developer_signals(inst: Instance) -> dict:
    """Register both controls through the ordinary finder tools, including the signal test.

    As in the daily controls, activity really does predict volume, beyond what volume's own past
    says: the last bars echo the first ones. This lets the developer trade the empty control
    without planting a return effect or inventing a confirmation.
    """
    from . import tools
    from .ledger import Ledger
    from .runs import end_run, start_run

    run = start_run(inst, open_storage(inst), "finder", TRACK)["id"]

    def call(name, **args):
        reply = tools.call_tool(inst, run, name, args)
        if reply["status"] != "ok":
            raise ConfigError(f"could not prepare the synthetic signal with {name}: {reply}")
        return reply

    answers = {}
    try:
        for key, title, fund, kind, expression in (
            ("planted", "Opening return", "FABLE-01", "forward_return",
             'data.series("FABLE-01") / data.series("FABLE-01", "open").shift(5) - 1'),
            ("empty", "Opening activity", "FABLE-02", "forward_volume",
             'np.log(data.series("FABLE-02", "volume").rolling(6).mean() / 100000)'),
        ):
            code = f'''def signal(data):
    c = data.clock()
    x = {expression}
    early = x.where(c.bars_since_open == 6).groupby(c.session).ffill()
    return early.where(c.bars_to_close == 7)
'''
            test = call("test_signal", code=code, outcome={"kind": kind, "symbol": fund, "window": "to_close"})
            card = call("register_signal", trial_id=test["trial_id"], title=title,
                        predicts=f"Higher {kind} for {fund} to the close",
                        reason="The opening reading persists into the final part of the session.")
            sid = card["result"]["signal_id"]
            if Ledger(inst.ledger_dir).read_signal(sid)["confirmation"]["status"] != "confirmed":
                raise ConfigError(f"synthetic control {sid} did not confirm")
            answers[key] = sid
    finally:
        end_run(inst, run)
    return answers


def build_intraday_market(out: str | Path, seed: int = 0, *, planted: bool, funds: int = 5,
                          developer: bool = False) -> tuple[Instance, Path]:
    """Build both finder blocks, returning the new instance and its private answers file."""
    if seed < 0 or funds < 3:
        raise ConfigError("the market needs a non-negative seed and at least three funds")
    inst = Instance(init_instance(out, "calibration"))
    dates = blocks(inst)
    if developer:
        universe = {f"FABLE-{i:02d}": Fund(beta=0.0) for i in range(1, funds + 1)}
        universe["FABLE-01"] = Fund(planted=2.5)
        universe["FABLE-02"] = Fund(beta=0.0, volume_echo=2.5)
        tables = make_market(universe, dates["discovery_start"], dates["signal_test_end"], seed)
        answers = {"store": TRACK, "role": "developer"}
    else:
        tables, answers = trial_market(dates["discovery_start"], dates["signal_test_end"], seed,
                                       planted=planted, funds=funds)
    write_market(inst, *tables)
    if developer:
        del tables
        answers.update(_developer_signals(inst))
    path = inst.secrets_dir / "intraday_answers.yaml"
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
        yaml.safe_dump(answers, f, sort_keys=False)
    return inst, path
