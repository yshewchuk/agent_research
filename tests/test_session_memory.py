"""What a session's tool server holds. One five-minute call works through hundreds of MB, so its tables
must be gone when it ends, and none may be copied whole on the way to a job. These tests count the objects
left and the bytes numpy asked for, never the process's size, and so give the same answer on any machine."""
import gc
import subprocess
import sys
import threading
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine import intraday
from engine.agents.toolserver import ToolSession
from engine.config import Instance
from engine.instance import init_instance
from engine.intraday_market import Fund, make_market, write_market
from engine.lookahead import MAX_PARALLEL
from engine.runner import JobData
from engine.runs import RunContext, open_run, start_run
from engine.sandbox import lockdown
from engine.sandbox.market import FIELDS, MarketData
from engine.storage import open_storage
from tests.agentkit import make_instance
from tests.stores import set_config

SUPPORT = lockdown.support()
needs_sandbox = pytest.mark.skipif(
    not SUPPORT["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(SUPPORT["missing"]))
BLOCKS = {"discovery_start": "2019-01-01", "signal_test_start": "2019-05-01", "strategy_test_start": "2019-07-01"}
SETTINGS = dict(bootstrap_samples=20, lookahead_bands=1, lookahead_bands_at_registration=1, min_independent_windows=0)


@pytest.fixture(scope="module")
def five(tmp_path_factory) -> tuple[Instance, str]:
    """Four funds on five-minute bars, one with a split and a dividend, and an open finder run on them."""
    inst = Instance(init_instance(tmp_path_factory.mktemp("five") / "inst", "research"))
    funds = {"AAA": Fund(planted=0.5), "BBB": Fund(missing=0.2), "CCC": Fund(start=20.0),
             "EVT": Fund(dividends=[(date(2019, 3, 1), 0.5)], splits=[(date(2019, 4, 1), 1, 2)])}
    write_market(inst, *make_market(funds, date(2018, 12, 3), date(2019, 7, 31), seed=4), blocks=BLOCKS)
    set_config(inst, "research", finder_unseen_bars=0, **SETTINGS)
    return inst, start_run(inst, open_storage(inst), "finder", "intraday")["id"]


def held() -> list[str]:
    return [type(o).__name__ for o in gc.get_objects() if type(o) in (RunContext, JobData, MarketData)]


@pytest.mark.heavy
@needs_sandbox
@pytest.mark.parametrize("interval", ["1d", "5m"])
def test_nothing_a_call_loaded_outlives_it(five, tmp_path, interval):
    """With Python's search for unused objects switched off, so that a call's tables go only when nothing
    refers to them any more. Tables held in a circle stay until that search, which counts objects and not
    their size: a session once grew by one set of tables with nearly every call."""
    if interval == "5m":
        inst, run = five
        outcome = {"kind": "forward_return", "symbol": "AAA", "window": "to_close"}
    else:
        inst = make_instance(tmp_path / "inst")
        set_config(inst, "research", **SETTINGS)
        run = start_run(inst, open_storage(inst), "finder", "disguised")["id"]
        outcome = {"kind": "forward_return", "symbol": "AAA", "horizon": 5}
    signal = "def signal(data):\n    x = data.series('AAA')\n    return x / x.shift({}) - 1\n"
    calls = [
        ("chart", {"series": [{"symbol": "AAA"}, {"symbol": "BBB"}]}, "ok"),         # first: it imports matplotlib
        ("list_universe", {}, "ok"),
        ("explore", {"code": "def explore(data):\n    return data.frame().corr()\n"}, "ok"),
        ("explore", {"code": "def explore(data):\n    return data.frame()\n"}, "error"),
        ("explore", {"code": "import os\ndef explore(data):\n    return 1\n"}, "rejected"),
        ("chart", {"code": "def chart(data):\n    return {'a': data.series('AAA')}\n"}, "ok"),
        ("chart", {"series": [{"symbol": "ZZZ"}]}, "rejected"),
        ("test_signal", {"code": signal.format(-1), "outcome": outcome}, "rejected"),
        ("test_signal", {"code": signal.format(6), "outcome": outcome}, "ok"),
        ("register_signal", {"title": "A", "predicts": "B", "reason": "C"}, "ok"),
        ("explore", {"code": "def explore(data):\n    return {'n': data.signal('sig-0001').count()}\n"}, "ok"),
    ]
    session, trial = ToolSession(inst, run), None
    gc.collect()
    before = held()
    gc.disable()
    try:
        for name, args, status in calls:
            document = session.call(name, dict(args, trial_id=trial) if name == "register_signal" else args).document
            assert document["status"] == status, document
            trial = document["trial_id"]
            assert held() == before, f"{name} ({status}) left its tables behind"
    finally:
        gc.enable()


def _peak(work) -> tuple[int, object]:
    """The most memory `work` asked numpy and Python for, beyond what was held before, and its result."""
    tracemalloc.start()
    try:
        result = work()
        return tracemalloc.get_traced_memory()[1], result
    finally:
        tracemalloc.stop()


def _size(table) -> int:
    return sum(v.nbytes for v in table.values())


def test_five_minute_bars_are_read_shortened_and_adjusted_without_whole_copies(five, tmp_path):
    inst, run = five
    ctx = open_run(inst, run)
    files = sorted((ctx.workdir / "bars_5m").glob("*.parquet"))
    frames = list(intraday.read_bars(ctx.workdir))
    assert len(frames) == len(files) == 4                      # a month at a time, and only the columns used
    assert set(frames[0]) == {"ticker", "date", "bar_end", "regular_session", *"open high low close volume vwap".split()}
    del frames
    data = ctx.data
    bars = _size(data.bars)
    peak, data = _peak(lambda: intraday.job_data(intraday.read_bars(ctx.workdir), None, None))
    assert peak < 1.7 * bars, peak / bars                      # the months are put together a column at a time

    every = 8 * len(FIELDS) * len(data.clock["key"]) * len(data.symbols)
    peak, _ = _peak(lambda: data.market().arrays["close"])
    assert peak < 0.6 * every, peak / every                    # only the fields that are read are worked out

    cut = int(data.clock["key"][-2])
    peak, _ = _peak(lambda: data.truncated(cut).write(tmp_path))
    assert peak < 0.6 * bars, peak / bars                      # cut and written a column at a time
    with np.load(tmp_path / "bars.npz") as written:
        keep = data.bars["date"] <= cut
        assert list(written) == list(data.bars) and 0 < (~keep).sum()
        assert all(np.array_equal(written[c], data.bars[c][keep]) for c in written)


def test_a_five_minute_market_is_the_same_whichever_field_is_read_first(five):
    ctx = open_run(*five)
    whole = pd.concat(intraday.read_bars(ctx.workdir), ignore_index=True)
    events = ctx.table("splits"), ctx.table("dividends")
    months, one = ctx.data, intraday.job_data(whole, *events, through=date(2019, 4, 30))
    assert months.symbols == one.symbols and all(np.array_equal(months.clock[k], one.clock[k]) for k in one.clock)
    assert all(months.bars[c].dtype == one.bars[c].dtype and np.array_equal(months.bars[c], one.bars[c]) for c in one.bars)
    at_once = one.market().arrays.all_at_once()
    assert list(at_once) == list(months.market().arrays) == list(FIELDS)
    for order in (FIELDS, FIELDS[::-1]):
        fields = JobData(months.symbols, True, "real", months.bars, months.splits, months.dividends, clock=months.clock).market().arrays
        for f in order:
            assert fields[f].tobytes() == at_once[f].tobytes(), f
            assert fields[f] is fields[f]
    split = at_once["raw_close"][:, one.symbols.index("EVT")] / at_once["close"][:, one.symbols.index("EVT")]
    assert split[0] == 1.0 and np.nanmax(split) > 1.5 * np.nanmin(split)       # the events are in it
    with pytest.raises(KeyError):
        fields["price"]


def test_seven_five_minute_jobs_at_a_time_however_many_calls_ask(five, monkeypatch):
    ctx = open_run(*five)
    data, lock, all_there, counts = ctx.data, threading.Lock(), threading.Event(), {"now": 0, "most": 0}

    def job(*args):
        with lock:
            counts["now"] += 1
            counts["most"] = max(counts.values())
            if counts["now"] == MAX_PARALLEL:
                all_there.set()
        assert all_there.wait(60)
        time.sleep(0.05)                                       # time for one too many to come in
        with lock:
            counts["now"] -= 1

    monkeypatch.setattr(ctx.runner, "_one_job", job)
    with ThreadPoolExecutor(3 * MAX_PARALLEL) as pool:
        list(pool.map(lambda _: ctx.runner.run("explore", "", data), range(3 * MAX_PARALLEL)))
    assert counts == {"now": 0, "most": MAX_PARALLEL}


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc/self/statm")
def test_the_server_returns_large_blocks_as_they_are_freed():
    """In a process of its own, as the setting is the process's. Half of forty blocks of 4 MB are freed, none next
    to another, after a first one that would teach the C library to keep such blocks."""
    code = ("import os\nimport numpy as np\n"
            "from engine.agents.toolserver import give_memory_back\n"
            "def size(): return int(open('/proc/self/statm').read().split()[1]) * os.sysconf('SC_PAGE_SIZE')\n"
            "give_memory_back()\n"
            "np.ones(1 << 20)\n"
            "blocks = [np.ones(1 << 19) for _ in range(40)]\n"
            "full = size()\n"
            "del blocks[::2]\n"
            "print((full - size()) >> 20)\n")
    freed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           cwd=Path(intraday.__file__).parents[1])
    assert int(freed.stdout) > 70
