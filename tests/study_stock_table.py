"""Reproduce the stock table measurements on Linux with python -m tests.study_stock_table."""
import gzip
import json
import resource
import tempfile
import time
from datetime import date

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from engine import curated, stock_table
from engine.ingest import eodhd_stocks, eodhd_volume
from engine.ingest.events import sessions_between
from engine.storage import LocalStorage


def errors():
    """Count errors on isolated overnight events with noise in prices and share volume."""
    rng = np.random.default_rng(824)
    n = 10_000
    prices = rng.choice([1.5, 2, 3, 4, 5, 10], n) ** rng.choice([-1., 1.], n)
    price = rng.lognormal(0, .03, n) / prices
    # Half the missing events still affected both adjusted fields in the price file.
    adjusted = rng.random(n) < 0.5
    volume = rng.lognormal(0, .35, n) * np.where(adjusted, 1, prices)
    flagged = stock_table._suspected(price, volume, np.where(adjusted, prices, 1))
    print(f"Unlisted splits missed: {(~flagged).sum()}/{n}")
    # Real moves of 30-80% down and 30-300% up, on independently changing volume.
    price = np.r_[rng.uniform(.2, .7, n // 2), rng.uniform(1.3, 4, n // 2)]
    flagged = stock_table._suspected(price, rng.lognormal(0, .8, n), np.ones(n))
    print(f"Genuine moves flagged: {flagged.sum()}/{n}")

    # A more extreme stress test. Each new price lasts six bars and the next
    # trial starts after six bars at the original price. Score only the move in.
    size = np.exp(rng.uniform(np.log(1.5), np.log(50), n))
    price = np.where(np.arange(n) < n // 2, 1 / size, size)
    rows = np.zeros((n, 12), dtype=stock_table.ROW)
    rows["sessions_since"] = 1
    rows["close"] = 100
    rows["close"][:, 1:7] = 100 * price[:, None]
    rows["open"] = rows["close"]
    rows["volume"] = 100
    rows["volume"][:, 1] *= rng.lognormal(0, .8, n)
    stock_table._returns(rows.ravel(), np.ones(rows.size), np.ones(rows.size))
    move = rows[:, 1]
    for reason in ("price_scale", "suspected_split"):
        print(f"Persistent moves flagged as {reason}: {(move['reason'] == stock_table.REASONS.index(reason)).sum()}/{n}")
    print(f"Persistent moves lost overall: {np.isnan(move['close_return']).sum()}/{n}")


def dividends(count=400, years=10):
    """Dividends read back from closes in cents and adjusted closes to four decimals, by the later
    splits of the stock. One payer in ten pays a large special dividend once."""
    rng, n = np.random.default_rng(631), years * 252
    days = np.array(sessions_between(date(2005, 1, 1), date(2004 + years + 1, 12, 31))[:n], dtype="datetime64[D]")
    print(f"{'Later splits':>12} {'Paid':>6} {'Found':>6} {'Flagged':>7} {'Invented':>8} {'Unknown days':>12} {'Largest error':>13} {'Error a year':>12}")
    for split in (1, 4, 20, 100, 1000):
        paid = found = flagged = invented = unknown = 0
        worst = total = 0.0
        for _ in range(count // 5):
            returns, truth = rng.normal(.0004, .02, n), np.zeros(n)
            truth[rng.integers(1, 63)::63] = rng.uniform(.0002, .015)
            if rng.random() < .1:
                truth[rng.integers(1, n)] = rng.uniform(.1, .5)
            truth[0] = 0
            close = np.maximum(np.round(rng.uniform(5, 100) * np.exp((returns - truth).cumsum()), 2), .01)
            truth[1:] = np.round(truth[1:] * close[:-1], 4) / close[:-1]              # dollars to four decimals
            adjusted = np.round(close * np.r_[np.cumprod((1 - truth[1:])[::-1])[::-1], 1] / split, 4)
            bars = {"Date": [days], "Close": [close], "Adjusted_close": [adjusted]}
            rows = np.zeros(n, dtype=stock_table.ROW)
            rows["sessions_since"], rows["volume"] = 1, 100
            rows["open"] = rows["close"] = close
            stock_table._returns(rows, np.ones(n), np.full(n, np.nan))
            stock_table._dividends(rows, np.ones(n), *eodhd_stocks._payouts(days, bars, 1))
            got, known = rows["dividend"][1:], ~np.isnan(rows["dividend"][1:])
            truth = truth[1:]
            paid, found = paid + (truth > 0).sum(), found + ((truth > 0) & (got > 0)).sum()
            flagged, invented = flagged + rows["dividend_flagged"].sum(), invented + ((truth == 0) & (got > 0)).sum()
            unknown += (~known & ~rows["dividend_flagged"][1:]).sum()
            error = np.nan_to_num(got) - truth
            worst, total = max(worst, np.abs(error[known]).max(initial=0)), total + error.sum()
        print(f"{split:>12} {paid:>6} {found:>6} {flagged:>7} {invented:>8} {unknown:>12} {worst:>13.5f} {total / (count // 5) / years:>12.5f}")


def make_sample(storage, count=5000):
    rng = np.random.default_rng(2718)
    days = [str(d) for d in sessions_between(date(2005, 1, 1), date(2024, 12, 31))]
    codes = [f"S{i:05}" for i in range(count)]
    files = {}

    def put(name, obj):
        key = f"raw/eodhd/{name}.json.gz"
        files[key] = {"sha256": storage.put(key, gzip.compress(json.dumps(obj).encode(), compresslevel=1))}

    members = {}
    for year in range(2005, 2025):
        chosen = rng.permutation(codes)[:1500].tolist()
        members[year] = {"most_traded": chosen[:1000], "smaller": chosen[1000:]}
    put("sample/members-2025-01-01", members)
    for start in range(0, count, 50):
        eod, splits = {}, {}
        for code in codes[start:start + 50]:
            k = rng.integers(1, len(days))
            splits[code] = f"Date,Stock Splits\n{days[k]},2.000000/1.000000\n"
            adjusted = 50 * np.exp(rng.normal(0, .015, len(days)).cumsum())
            close = adjusted.copy()
            close[:k] *= 2
            opening = close * rng.lognormal(0, .01, len(days))
            high, low = np.maximum(opening, close) * 1.01, np.minimum(opening, close) * .99
            volume = rng.integers(10_000, 1_000_000, len(days))
            volume[:k] *= 2
            eod[code] = "Date,Open,High,Low,Close,Adjusted_close,Volume\n" + "".join(
                f"{d},{o:.2f},{h:.2f},{l:.2f},{c:.2f},{a:.4f},{v}\n"
                for d, o, h, l, c, a, v in zip(days, opening, high, low, close, adjusted, volume))
        put(f"eod/2025-01-01_{start:04}", eod)
        put(f"splits/2025-01-01_{start:04}", splits)
    storage.put("raw/eodhd/manifest.json", json.dumps({"files": files}).encode())


def measure(storage):
    start = time.perf_counter()
    curated.build_curated(storage, full=True)
    duration = time.perf_counter() - start
    key, day = "raw/eodhd/daily/2025-01-02_2025-01-03.csv.gz", "US,2025-01-02,50,51,49,50,50,100000"
    data = "Code,Ex,Date,Open,High,Low,Close,Adjusted_close,Volume\n" + "".join(f"S{i:05},{day}\n" for i in range(1500))
    manifest = json.loads(storage.get("raw/eodhd/manifest.json"))
    manifest["files"][key] = {"sha256": storage.put(key, gzip.compress(data.encode()))}
    storage.put("raw/eodhd/manifest.json", json.dumps(manifest).encode())
    start = time.perf_counter()
    curated.build_curated(storage)
    print(f"One day more: {time.perf_counter() - start:.2f} s")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    files = [e for e in curated.load_index(storage)["files"] if e["dataset"] == stock_table.DATASET]
    print(f"{sum(e['rows'] for e in files):,} rows, {duration:.2f} s, {rss:.0f} MiB peak RSS, "
          f"{sum(e['bytes'] for e in files):,} bytes")
    start = time.perf_counter()
    total = rows = 0
    for entry in files[-10:]:
        with pq.ParquetFile(storage.root / entry["key"]) as source:
            for batch in source.iter_batches(columns=["close_return", "traded_value"], use_threads=False):
                total += sum(pc.sum(col).as_py() for col in batch.columns)
                rows += len(batch)
    print(f"Two columns, {rows:,} rows in {time.perf_counter() - start:.3f} s (sum {total:.6g})")


def volume_basis_errors():
    """Measure split volume-basis error rates on synthetic AR(1) + drift + spike log-volumes."""
    rng = np.random.default_rng(2026)
    window = eodhd_volume.WINDOW
    n_trials = 20_000
    t_len = 2 * window
    sigma_v, rho, drift_v, sigma_p = 0.65, 0.45, 0.04, 0.03
    eps_std = sigma_v * np.sqrt(1 - rho ** 2)
    lv = np.zeros((n_trials, t_len))
    lv[:, 0] = rng.normal(0, sigma_v, n_trials)
    for t in range(1, t_len):
        lv[:, t] = rho * lv[:, t - 1] + rng.normal(0, eps_std, n_trials)
    lv += np.cumsum(rng.normal(0, drift_v, (n_trials, t_len)), axis=1)
    lv += (rng.random((n_trials, t_len)) < 0.05) * rng.exponential(0.8, (n_trials, t_len))
    lv[:, window] += rng.exponential(0.3, n_trials)
    lp = np.cumsum(rng.normal(0, sigma_p, (n_trials, t_len)), axis=1)
    x0 = np.median(lv[:, window:], axis=1) - np.median(lv[:, :window], axis=1)
    y0 = np.median((lp + lv)[:, window:], axis=1) - np.median((lp + lv)[:, :window], axis=1)

    print(f"Split volume basis (window={window}, min_decidable_ratio={eodhd_volume.MIN_DECIDABLE_RATIO}):")
    print(f"{'Ratio':>7} {'UpErr':>8} {'DownErr':>8} {'RecSafe':>8} {'RecRisky':>9} {'UndSafe':>8} {'UndRisky':>9} {'PhantomUp':>10}")
    for r in (1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 10.0, 20.0, 100.0):
        delta = np.log(r)
        # Forward split r: safe = adjusted (x0, y0 - delta), risky = unadjusted (x0 + delta, y0)
        safe_v = [eodhd_volume._decide_ratio(r, float(x), float(y - delta), window) for x, y in zip(x0, y0)]
        risky_v = [eodhd_volume._decide_ratio(r, float(x + delta), float(y), window) for x, y in zip(x0, y0)]
        phantom_v = [eodhd_volume._decide_ratio(r, float(x), float(y), window) for x, y in zip(x0, y0)]
        up = sum(v == "unadjusted" for v in safe_v) / n_trials
        dn = sum(v == "adjusted" for v in risky_v) / n_trials
        rec_s = sum(v == "adjusted" for v in safe_v) / n_trials
        rec_r = sum(v == "unadjusted" for v in risky_v) / n_trials
        und_s = sum(v == "undecided" for v in safe_v) / n_trials
        und_r = sum(v == "undecided" for v in risky_v) / n_trials
        ph_up = sum(v == "unadjusted" for v in phantom_v) / n_trials
        mark = "" if eodhd_volume.is_decidable(r) else " (below limit -> always safe)"
        print(f"{r:7.1f} {up*100:7.2f}% {dn*100:7.2f}% {rec_s*100:7.1f}% {rec_r*100:8.1f}% "
              f"{und_s*100:7.1f}% {und_r*100:8.1f}% {ph_up*100:9.2f}%{mark}")


if __name__ == "__main__":
    errors()
    volume_basis_errors()
    dividends()
    with tempfile.TemporaryDirectory() as folder:
        lake = LocalStorage(folder)
        make_sample(lake)
        measure(lake)
