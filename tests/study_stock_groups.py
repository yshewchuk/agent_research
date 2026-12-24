"""Time complete stock_group tool calls on ten invented years of local Parquet files.

Run with uv run python -m tests.study_stock_groups on Linux. Report a conservative sum
of peak resident sizes, including the parent's peak while building the table.
"""
import json
import resource
import tempfile
import time
from datetime import date
from pathlib import Path

import numpy as np

from engine import tools
from engine.config import Instance
from engine.instance import init_instance
from engine.runs import end_run, start_run
from tests.stores import set_config, write_store
from tests.synth import bars_frame, dividends_frame, random_walk, splits_frame
from tests.test_stock_groups import observations, write_year

SIMPLE = """def select(s): return s.low + 17 > s.high / 3
def value(s): return s.open * 7 - s.close / 11"""
WEIGHTED = """def select(s): return s.volume + s.low > 17
def value(s): return mean(s.open * 7 - s.close / 11, {window}), s.high + 3"""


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
    end_run(inst, run)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp) / "inst")
