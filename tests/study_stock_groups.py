"""Time complete stock_group tool calls on ten invented years of local Parquet files, and an explore call that reads 14
groups, worked out in the call and as kept (engine/tools/kept_values.py).

Run with uv run python -m tests.study_stock_groups on Linux. Report a conservative sum
of peak resident sizes, including the parent's peak while building the table.
"""
import json
import os
import resource
import shutil
import tempfile
import time
from datetime import date
from pathlib import Path

import numpy as np

from engine import tools
from engine.config import Instance
from engine.instance import init_instance
from engine.runs import end_run, open_run, start_run
from engine.tools.kept_values import GROUPS_FOLDER, KeptGroups
from tests.stores import set_config, write_store
from tests.synth import bars_frame, dividends_frame, random_walk, splits_frame
from tests.test_stock_groups import observations, write_year

SIMPLE = """def select(s): return s.low + 17 > s.high / 3
def value(s): return s.open * 7 - s.close / 11"""
WEIGHTED = """def select(s): return s.volume + s.low > 17
def value(s): return mean(s.open * 7 - s.close / 11, {window}), s.high + 3"""
MANY = """def select(s): return s.volume > 17
def value(s): return s.close - mean(s.open, {window})"""


def _timed(call):
    def processor():
        return sum(os.times()[:4])

    start, before = time.monotonic(), processor()
    reply = call()
    assert reply["status"] == "ok", reply
    return reply, f"{time.monotonic() - start:.2f} s ({processor() - before:.2f} s of processor time)"


def read_many(inst, run, count=14):
    """An explore call with `count` groups, then the size of their files and of a thousand."""
    refs = [tools.call_tool(inst, run, "stock_group", {"code": MANY.format(window=18 * n), "combine": "share_positive"})["result"]["ref"]
            for n in range(1, count + 1)]
    names = ", ".join(f"'{r}': data.ref('{r}')" for r in refs)
    code = {"code": f"def explore(data):\n    return pd.DataFrame({{{names}}}).describe().T\n"}
    folder = inst.cache_dir / GROUPS_FOLDER
    kept, took = _timed(lambda: tools.explore(inst, run, code))
    print(f"explore with {count} kept groups: {took}", flush=True)
    sizes = sorted({f.stat().st_size for f in folder.iterdir()})
    shutil.rmtree(folder)
    folder.write_text("nothing can be kept")
    again, took = _timed(lambda: tools.explore(inst, run, code))
    print(f"the same with nothing kept: {took}, the same reply: {again['result'] == kept['result']}", flush=True)
    folder.unlink()
    ctx = open_run(inst, run)
    groups, daily = KeptGroups(ctx, ctx.market.keys), np.random.default_rng(1).uniform(size=len(ctx.market.keys))
    start = time.monotonic()
    for n in range(1000):
        groups.write({"code": MANY.format(window=n), "combine": "mean", "minimum": 20}, daily)
    took = time.monotonic() - start
    total = sum(f.stat().st_size for f in folder.iterdir())
    print(f"a series of {len(daily)} days takes {sizes} bytes, 1,000 take {total:,} ({took:.1f} s to write)")


def main(folder):
    inst = Instance(init_instance(folder, "research"))
    bars = bars_frame({"SPY": random_walk(2609, 17)}, start=date(2011, 1, 3))
    bars = bars[bars.date < date(2021, 1, 1)]
    storage = write_store(inst, "curated", bars, splits_frame(), dividends_frame(), max(bars.date))
    set_config(inst, "research", stock_groups=True)
    days = np.array(bars.date, "datetime64[D]")
    rng = np.random.default_rng(7)
    for i, year in enumerate(np.unique(days.astype("datetime64[Y]"))):
        # Rotate a quarter of the 1,500 members each year. Keep all 3,000 histories.
        rows = observations(days[days.astype("datetime64[Y]") == year], 3000)
        rows["stock_id"] = (np.arange(3000) + 375 * i) % 3000
        rows["part"][:, 1500:] = 0
        rows["open"] = rng.uniform(10, 110, rows.shape)
        rows["close"] = rows["open"] * rng.uniform(.9, 1.1, rows.shape)
        rows["low"] = np.minimum(rows["open"], rows["close"])
        rows["high"] = np.maximum(rows["open"], rows["close"])
        rows["volume"] = rng.integers(1, 50000, rows.shape)
        rows["traded_value"] = rows["volume"] * rows["close"]
        rows["reason"][:, 0] = 2
        write_year(storage, rows.ravel())
        del rows
    print(f"{len(bars)} days, {len(bars) * 1500} member rows of {len(bars) * 3000} observations")
    run = start_run(inst, storage, "finder", "curated")["id"]
    for window in (0, 30, 252):
        code, combine = (WEIGHTED.format(window=window), "weighted_mean") if window else (SIMPLE, "mean")
        start = time.monotonic()
        reply = tools.call_tool(inst, run, "stock_group", {"code": code, "combine": combine})
        elapsed = time.monotonic() - start
        assert reply["status"] == "ok", reply
        peaks = [resource.getrusage(who).ru_maxrss for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
        print(f"{combine} (window {window}) {elapsed:.2f} s, parent + child high water {sum(peaks)/1024:.0f} MiB")
        print(json.dumps(reply["result"]))
    read_many(inst, run)
    end_run(inst, run)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp) / "inst")
