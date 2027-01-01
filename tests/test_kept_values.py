"""The values of registered signals are kept between sessions (engine/tools/kept_values.py). A kept value must be the
one a new job would give, to the last bit, whatever has changed since; and a run with an earlier cap must never get one
made from later data."""
import io
import json
import multiprocessing
import os
import shutil
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from engine import runtimes, tools
from engine.config import Instance
from engine.curated import load_index, save_index
from engine.instance import init_instance
from engine.ledger import Ledger
from engine.outcomes import parse_outcome
from engine.runner import JobData, JobResult, Limits, Runner, RunnerConfig, RunnerError
from engine.runs import end_run, open_run, start_run
from engine.sandbox import lockdown
from engine.stock_groups import name_of
from engine.storage import open_storage
from engine.tools import kept_values
from engine.tools import signals as signals_module
from engine.tools.kept_values import FOLDER, OTHERS, KeptValues, checksum
from engine.tools.signals import registered_values, values_of
from tests import test_stock_group_tool as stocks
from tests.stores import set_config, write_store
from tests.synth import bars_frame, dividends_frame, random_walk, splits_frame, trading_days

needs_sandbox = pytest.mark.skipif(not lockdown.support()["ok"], reason="requires runner isolation")

BARS, FIRST = 130, 5000
CAP = FIRST + 99
FUNDS = ["AAA", "BBB", "CCC", "DDD", "EEE"]
RETURN = {"kind": "forward_return", "symbol": "AAA", "horizon": 3}
GROUP = {"kind": "forward_group_return", "symbols": FUNDS, "horizon": 3}
ROC = "def signal(data):\n    return ta.roc(data.series('AAA'), 5)\n"
RATIO = "def signal(data):\n    a, b = data.series('AAA'), data.series('BBB')\n    return ta.zscore(a / b, 11).rolling(4).mean()\n"
RANKED = f"def signal(data):\n    return data.frame()[{FUNDS!r}].pct_change(7)\n"
FAILS = "def signal(data):\n    raise ValueError('not on this data')\n"
# what no registered signal may do, and what shows at once which history a value was made from
LAST = "def signal(data):\n    s = data.series('AAA')\n    return s * 0 + float(s.iloc[-1])\n"


def stored(inst, code, outcome=RETURN, seen=CAP, store="disguised", **more) -> str:
    """A signal in the ledger, as an earlier session left it."""
    spec = parse_outcome(outcome, FUNDS, 20)
    return Ledger(inst.ledger_dir).write_signal(
        {"status": "registered", "title": "earlier work", "outcome": spec.as_dict(), "outcome_key": spec.key(),
         "store": store, "store_kind": "disguised", "seen_through": seen, "run": "earlier", "measurements": {}, **more},
        code)["signal_id"]


def frames(calendar=False):
    closes = {f: random_walk(BARS, seed, 30.0) for seed, f in enumerate(FUNDS, 1)}
    days = trading_days(BARS) if calendar else list(range(FIRST, FIRST + BARS))
    return bars_frame(closes, calendar=calendar), splits_frame(), dividends_frame([("AAA", days[40], 0.4)]), days


@pytest.fixture
def inst(tmp_path) -> Instance:
    inst = Instance(init_instance(tmp_path / "inst", "calibration"))
    bars, splits, dividends, _ = frames()
    write_store(inst, "disguised", bars, splits, dividends, cap=CAP)
    set_config(inst, "research", bootstrap_samples=50, lookahead_bands=1, lookahead_bands_at_registration=1)
    set_config(inst, "runner", parallel_simulations=2)
    return inst


@pytest.fixture
def jobs(monkeypatch) -> list[str]:
    """The code of every job that is run."""
    ran, run = [], Runner.run

    def noted(self, entry, code, *args, **kwargs):
        ran.append(code)
        return run(self, entry, code, *args, **kwargs)

    monkeypatch.setattr(Runner, "run", noted)
    return ran


class session:
    """An open run, ended at the end of the block."""

    def __init__(self, inst, role="finder", store="disguised"):
        self.inst, self.id = inst, start_run(inst, open_storage(inst), role, store)["id"]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        end_run(self.inst, self.id)

    def values(self, ranked=False):
        found, failed = registered_values(open_run(self.inst, self.id), ranked=ranked)
        return {r["signal_id"]: r["values"] for r in found}, failed


def folders(inst) -> list[Path]:
    top = inst.cache_dir / FOLDER
    return sorted(top.iterdir()) if top.is_dir() else []


def files(inst) -> list[Path]:
    return [f for folder in folders(inst) for f in sorted(folder.iterdir())]


def same(a: dict, b: dict) -> bool:
    """To the last bit, NaN included."""
    return a.keys() == b.keys() and all(a[k].tobytes() == b[k].tobytes() and a[k].shape == b[k].shape for k in a)


# ---------- the same replies ----------

@needs_sandbox
def test_replies_are_the_same_without_with_an_empty_and_with_a_full_cache(inst, jobs):
    known = [stored(inst, ROC), stored(inst, RATIO), stored(inst, FAILS),
             stored(inst, ROC, {**RETURN, "symbol": "BBB"}), stored(inst, RANKED, GROUP)]
    tests = [{"code": "def signal(data):\n    return ta.roc(data.series('AAA'), 6)\n", "outcome": RETURN},
             {"code": RANKED.replace("7", "9"), "outcome": GROUP}]
    look = {"code": f"def explore(data):\n    return {{'x': float(data.signal('{known[1]}').iloc[-1])}}\n"}

    def replies():
        jobs.clear()
        with session(inst) as s:
            docs = [tools.test_signal(inst, s.id, t) for t in tests] + [tools.explore(inst, s.id, look)]
        assert [d["status"] for d in docs] == ["ok"] * 3, docs
        return json.dumps([d["result"] for d in docs], sort_keys=True), [j for j in jobs if j in (ROC, RATIO, FAILS, RANKED)]

    (inst.cache_dir / FOLDER).write_text("no folder can be made here")
    without, ran = replies()
    assert sorted(ran) == sorted([ROC, ROC, RATIO, FAILS, RANKED]) and json.loads(without)[0]["measurements"]["registered"]["compared"] == 3
    (inst.cache_dir / FOLDER).unlink()
    empty, ran = replies()
    assert empty == without and set(ran) == {ROC, RATIO, FAILS, RANKED} and len(files(inst)) == 3
    full, ran = replies()
    assert full == without and ran == [FAILS]                 # what failed is tried again, and nothing else is run
    assert json.loads(full)[0]["measurements"]["registered"]["could_not_recompute"] == [known[2]]


# ---------- two caps ----------

@needs_sandbox
def test_a_run_with_an_earlier_cap_never_gets_a_value_made_from_later_data(inst, jobs):
    """The signals were registered with the earlier cap, so both runs are compared with them. LAST gives the last price
    of whatever history it is run on."""
    early, late = CAP, CAP + 20
    ids = [stored(inst, LAST), stored(inst, ROC), stored(inst, RANKED, GROUP)]
    kept = {}
    for cap in (late, early, late, early):
        write_store(inst, "disguised", *frames()[:3], cap=cap)
        with session(inst) as s:
            values, failed = s.values()
            values.update(s.values(ranked=True)[0])
            last_price = open_run(inst, s.id).market.column("AAA", "close")[-1]
        assert failed == [] and list(values) == ids and all(len(v) == cap - FIRST + 1 for v in values.values())
        assert np.all(values[ids[0]] == last_price)           # of this run's own history
        if cap in kept:
            assert same(values, kept[cap])
        kept[cap] = values
    assert kept[early][ids[0]][0] != kept[late][ids[0]][0]
    one, other = folders(inst)
    assert {f.name for f in one.iterdir()} == {f.name for f in other.iterdir()}
    assert len(jobs) == 6                                     # three signals for each cap, once

    # even a file put in the other cap's folder by hand is refused: it is sealed for its own
    contents = {f: f.read_bytes() for f in files(inst)}
    for f in one.iterdir():
        swapped = contents[other / f.name]
        (other / f.name).write_bytes(contents[f])
        f.write_bytes(swapped)
    for cap in (early, late):
        write_store(inst, "disguised", *frames()[:3], cap=cap)
        with session(inst) as s:
            assert same({**s.values()[0], **s.values(ranked=True)[0]}, kept[cap])
    assert len(jobs) == 12


@needs_sandbox
def test_two_caps_share_nothing_even_where_their_bars_are_the_same(tmp_path, jobs):
    """A Friday and the Sunday after it: not one number differs, and still the values are not shared."""
    inst = Instance(init_instance(tmp_path / "inst", "research"))
    bars, splits, dividends, days = frames(calendar=True)
    friday = next(d for d in days[90:] if d.weekday() == 4)
    set_config(inst, "universe", tradeable=FUNDS, non_traded=[], benchmark_fund="AAA")
    stored(inst, ROC, seen=friday.isoformat(), store="curated")
    values = []
    for cap in (friday, friday.replace(day=friday.day + 2)):
        write_store(inst, "curated", bars, splits, dividends, cap=cap)
        with session(inst, store="curated") as s:
            values.append(s.values()[0])
    assert same(*values) and jobs == [ROC, ROC] and len(folders(inst)) == 2


# ---------- what a value rests on ----------

def data(**changes) -> JobData:
    n = 6
    table = {"ticker": np.zeros(n, np.int32), "date": np.arange(n), **{c: np.arange(n) + 1.0 for c in ("open", "close", "volume")}}
    event = {"ticker": np.zeros(1, np.int32), "known_date": np.array([3]), "cash_amount": np.array([0.5])}
    series = {"name": np.zeros(2, np.int32), "date": np.array([1, 2]), "known_date": np.array([1, 2]), "value": np.array([7.0, 8.0])}
    given = dict(symbols=["AAA"], calendar=False, store_kind="disguised", bars=table, splits=dict(event), dividends=dict(event),
                 signals=None, clock=None, series=series, series_names=["VIX"], placement_bars=2)
    return JobData(**{**given, **changes})


def one(table: dict, column: str, value) -> dict:
    """The table with its last number changed."""
    changed = np.array(table[column])
    changed[-1] = value
    return {**table, column: changed}


def test_every_part_of_the_data_changes_its_checksum():
    base = data()
    assert checksum(base) == checksum(data())
    changed = {
        "symbols": ["BBB"], "calendar": True, "store_kind": "real", "bars": one(base.bars, "close", np.nextafter(6.0, 7.0)),
        "splits": one(base.splits, "known_date", 4), "dividends": one(base.dividends, "cash_amount", 0.51),
        "signals": {"sig-0001": np.arange(6.0)}, "clock": {"key": np.arange(6)}, "placement_bars": 3,
        "series": one(base.series, "value", 9.0), "series_names": ["VIX", "OIL"]}
    assert set(changed) == set(vars(base)) - {"_market"}      # whatever JobData gains must be tried here too
    sums = {name: checksum(data(**{name: value})) for name, value in changed.items()}
    assert len({checksum(base), *sums.values()}) == len(changed) + 1, sums
    gained = data()
    gained.halts = [3]
    assert checksum(gained) != checksum(base)
    # a missing row is not the same as a zero, nor a whole number the same as a float
    assert checksum(data(bars=one(base.bars, "volume", np.nan))) != checksum(data(bars=one(base.bars, "volume", 0.0)))
    assert checksum(data(bars={**base.bars, "date": np.arange(6.0)})) != checksum(base)


def fake(inst_dir, **changes):
    """As much of a run as KeptValues looks at, without a sandbox."""
    config = RunnerConfig(jobs_dir=Path("/nowhere"), limits=changes.pop("limits", Limits()))
    given = dict(inst=SimpleNamespace(cache_dir=inst_dir, cache_limit_bytes=10**6), store="disguised", cap=CAP, whole_data=data(),
                 runner=SimpleNamespace(config=config), settings={"lookahead_bands": 5},
                 record={"measured_with": {"store_index_sha256": "index"}})
    return SimpleNamespace(**{**given, **changes})


def test_whatever_else_a_job_runs_with_has_a_folder_of_its_own(tmp_path, monkeypatch):
    def folder(**changes):
        return KeptValues(fake(tmp_path, **changes))._folder.name

    base = folder()
    assert folder() == base
    seen = {base, folder(cap=CAP - 1), folder(store="noise"), folder(limits=Limits(memory_mb=512)),
            folder(whole_data=data(bars=one(data().bars, "close", 6.5)))}
    with monkeypatch.context() as m:
        m.setattr(runtimes, "identity", lambda _config: ["another version of numpy"])
        seen.add(folder())
    with monkeypatch.context() as m:
        m.setattr(kept_values, "ENGINE", [*kept_values.ENGINE[:2], {"stock_groups.py": "another version"}])
        seen.add(folder())
    with monkeypatch.context() as m:
        m.setattr(kept_values, "_machine", lambda: ["model name : another"])
        seen.add(folder())
    assert len(seen) == 8 and folder() == base
    # a session that holds other series finds the same folder: what a signal reads of them is in the name of its file
    assert folder(whole_data=data(series=one(data().series, "value", 9.0), series_names=["OIL"])) == base


def test_the_sandbox_is_told_by_its_packages_its_interpreter_and_its_files(tmp_path, monkeypatch):
    own = RunnerConfig(jobs_dir=tmp_path)
    base = runtimes.identity(own)
    assert base == runtimes.identity(own) and any(p.startswith("numpy ") for p in base[2]) and "ta.py" in base[1]
    with monkeypatch.context() as m:
        m.setattr(runtimes.metadata, "distributions", lambda: [SimpleNamespace(name="numpy", version="0.1")])
        assert runtimes.identity(own) != base
    with monkeypatch.context() as m:
        m.setattr(runtimes, "_contents", lambda *files: {f.name: "changed on disk" for f in files})
        assert runtimes.identity(own) != base
    # one installed by hand: any file written again
    file = tmp_path / "runtime" / "venv" / "lib" / "numpy.py"
    file.parent.mkdir(parents=True)
    file.write_text("1")
    monkeypatch.setattr(runtimes.SYSTEM, "interpreter", lambda python: {"path": python}, raising=False)
    by_hand = RunnerConfig(jobs_dir=tmp_path, runtime_dir=tmp_path / "runtime")
    before = runtimes.identity(by_hand)
    assert runtimes.identity(by_hand) == before
    file.write_text("2")
    assert runtimes.identity(by_hand) != before


def test_what_is_a_signals_own_has_a_file_of_its_own(tmp_path, monkeypatch):
    index = {"files": [{"dataset": "stocks_daily", "partition": f"year={y}", "sha256": f"content of {y}"} for y in (2019, 2020, 2021)]}
    monkeypatch.setattr(kept_values, "open_storage", lambda _inst: None)

    def name(card=None, group=None, code=ROC, index=index, digest="index", **changes):
        def index_of(_storage, sha256):
            if sha256 != digest:
                raise ValueError("the store changed")
            return index

        monkeypatch.setattr(kept_values, "index_of", index_of)
        return KeptValues(fake(tmp_path, cap="2020-06-30", **changes))._own(card or {}, group, code)

    grouped = {"stock_groups": {"SG.1": {"code": "x", "combine": "mean", "minimum": 20}}}
    others = {"stock_groups": {"SG.1": {"code": "x", "combine": "mean", "minimum": 30}}}

    def with_file(year):
        return {"files": [dict(e, sha256="corrected") if e["partition"] == f"year={year}" else e for e in index["files"]]}

    names = [name(), name(code=RATIO), name(group=("AAA", "BBB")), name(group=("BBB", "AAA")), name(grouped), name(others),
             name(grouped, index=with_file(2019)), name(grouped, index=with_file(2020)),
             name(grouped, settings={"lookahead_bands": 6})]
    assert None not in names and len(set(names)) == len(names)
    assert name({"signal_id": "sig-0009", "title": "the same code"}) == names[0]
    assert name(grouped, index=with_file(2021)) == names[4]           # a year after the cap is never read
    # the store was rebuilt since the run started: such a signal fails then, and a kept value must not hide it
    assert name(grouped, digest="another index") is None and name(digest="another index") == names[0]
    # of the series, only those that the code names
    vix, more = "def signal(data):\n    return data.ref('VIX')\n", ["VIX", "OIL"]
    other, beside = data(series=one(data().series, "value", 9.0)), data(series=one(data().series, "name", 1), series_names=more)
    reads = [name(code=vix), name(code=vix, whole_data=other), name(code=vix, whole_data=beside)]
    assert len({*reads, *names}) == len(names) + 3 and name(whole_data=beside) == names[0]
    assert name(code=vix, whole_data=data(series_names=more)) == reads[0]


def test_code_that_may_give_something_else_tomorrow_is_not_kept(tmp_path):
    def body(text):
        return f"def signal(data):\n    s = data.series('AAA')\n    return {text}\n"

    kept = KeptValues(fake(tmp_path))
    for text in ("s * pd.Timestamp.now().day", "s * pd.Timestamp.today().day", "s * pd.Timestamp.utcnow().day",
                 "s + 1e-12 * np.random.default_rng().normal()", "s.where(s.index < 'now')", "s.sample(frac=1).sort_index()",
                 "s * getattr(pd.Timestamp, 'today')().day"):
        assert kept._own({}, None, body(text)) is None, text
    for code in ("import numpy.random as r\n" + ROC, "from numpy import random\n" + ROC, "from numpy.random import normal\n" + ROC, "def ("):
        assert kept._own({}, None, code) is None, code
    for code in (ROC, RATIO, RANKED, body("s  # today's close, for now, at random"), body("s").replace("s ", "today ").replace("return s", "return today")):
        assert kept._own({}, None, code) is not None, code


@needs_sandbox
def test_a_corrected_price_or_a_new_series_has_every_value_worked_out_again(inst, jobs):
    stored(inst, ROC)
    bars, splits, dividends, _ = frames()
    seen = []
    for close in (None, 31.0):
        if close:
            bars.loc[(bars["ticker"] == "AAA") & (bars["date"] == CAP), "close"] = close
            write_store(inst, "disguised", bars, splits, dividends, cap=CAP)
        with session(inst) as s:
            seen.append(s.values()[0]["sig-0001"])
    assert len(jobs) == 2 and np.array_equal(seen[0][:-1], seen[1][:-1], equal_nan=True) and seen[0][-1] != seen[1][-1]
    # days after the cap change nothing: the run is not given them
    bars.loc[bars["date"] > CAP, "close"] = 999.0
    write_store(inst, "disguised", bars, splits, dividends, cap=CAP)
    with session(inst) as s:
        assert same(s.values()[0], {"sig-0001": seen[1]})
    assert len(jobs) == 2


@needs_sandbox
def test_a_signal_on_stocks_is_kept_until_the_stock_table_changes(tmp_path, jobs, monkeypatch):
    inst = stocks.instance(tmp_path / "inst")
    storage, key = open_storage(inst), "curated/stocks_daily/year=2021/part.parquet"
    numbers = {"code": stocks.CODE, "combine": "mean", "minimum": 20}
    code = f"def signal(data):\n    return data.ref('{name_of(numbers)}')\n"
    Ledger(inst.ledger_dir).write_signal(
        {"status": "registered", "outcome": stocks.OUTCOME, "store": "curated", "stock_groups": {name_of(numbers): numbers},
         "seen_through": stocks.DAYS[stocks.CAP - stocks.HELD - 1].isoformat()}, code)
    worked_out, stock_group = [], Runner.stock_group
    monkeypatch.setattr(Runner, "stock_group", lambda self, *a: worked_out.append(1) or stock_group(self, *a))

    def correct():
        """The stock table is built again, with every return doubled."""
        table = pq.read_table(io.BytesIO(storage.get(key)))
        column = table.schema.get_field_index("close_return")
        doubled = pa.array(table["close_return"].to_numpy() * 2, table.schema.field(column).type)
        out = io.BytesIO()
        pq.write_table(table.set_column(column, table.schema.field(column), doubled), out)
        index = load_index(storage)
        entry = next(e for e in index["files"] if e["key"] == key)
        entry.update(sha256=storage.put(key, out.getvalue()), bytes=len(out.getvalue()))
        save_index(storage, index)

    got = []
    for _ in range(2):
        with session(inst, store="curated") as s:
            got.append(s.values()[0])
    assert same(*got) and np.isfinite(got[0]["sig-0001"]).all() and jobs == [code] and len(worked_out) == 1
    with session(inst, store="curated") as s:
        correct()                                             # under an open run: as without the cache, it fails
        assert s.values() == ({}, ["sig-0001"]) and jobs == [code]
    with session(inst, store="curated") as s:
        assert np.allclose(s.values()[0]["sig-0001"], got[0]["sig-0001"] * 2)
    assert jobs == [code, code] and len(worked_out) == 2


def test_only_stock_groups_make_the_data_of_a_card_another(inst):
    """What a card adds to the run's data must be in the name of its file."""
    with session(inst) as s:
        ctx = open_run(inst, s.id)
        assert ctx.signal_data({"outcome": GROUP, "series": [{"name": "VIX"}], "code_sha256": "x"}) is ctx.data


# ---------- the files ----------

@needs_sandbox
def test_a_damaged_file_is_worked_out_again_and_replaced(inst, jobs):
    stored(inst, ROC)
    with session(inst) as s:
        want = s.values()[0]
    file, = files(inst)
    whole = file.read_bytes()
    flipped = bytearray(whole)
    flipped[len(whole) // 2] ^= 1
    for bad in (b"", whole[:20], whole[:-8], bytes(flipped), whole + b"\0", b"\0" * len(whole)):
        file.write_bytes(bad)
        jobs.clear()
        with session(inst) as s:
            assert same(s.values()[0], want)
        assert jobs == [ROC] and file.read_bytes() == whole


def _fill(inst, run_id):
    registered_values(open_run(inst, run_id))


@needs_sandbox
def test_a_session_killed_halfway_leaves_only_whole_values(inst, jobs):
    ids = [stored(inst, ROC.replace("5)", f"{n})")) for n in range(2, 10)]

    def whole():
        return [f for f in files(inst) if not f.name.endswith(".part")]

    with session(inst) as s:
        child = multiprocessing.get_context("spawn").Process(target=_fill, args=(inst, s.id))
        child.start()
        until = time.monotonic() + 180
        while len(whole()) < 2 and time.monotonic() < until:
            time.sleep(0.01)
        os.kill(child.pid, signal.SIGKILL)
        child.join()
    done = {f.name: f.read_bytes() for f in whole()}
    assert 2 <= len(done) < 8
    (folders(inst)[0] / "0123.part").write_bytes(b"cut short")
    with session(inst) as s:
        values, failed = s.values()
    assert list(values) == ids and failed == [] and len(jobs) == 8 - len(done)
    assert {f.name: f.read_bytes() for f in files(inst) if f.name in done} == done
    shutil.rmtree(inst.cache_dir / FOLDER)
    with session(inst) as s:
        assert same(s.values()[0], values)


@needs_sandbox
def test_sessions_at_the_same_time_get_the_same_values(inst):
    for n in range(2, 7):
        stored(inst, ROC.replace("5)", f"{n})"))
    with session(inst) as a, session(inst) as b, ThreadPoolExecutor(4) as pool:
        got = [f.result()[0] for f in [pool.submit(s.values) for s in (a, b, a, b)]]
    assert all(same(got[0], other) for other in got[1:]) and len(files(inst)) == 5
    with session(inst) as s:
        assert same(s.values()[0], got[0])


def test_the_folders_used_last_stay_and_no_more_than_a_share_of_the_cache(tmp_path):
    top = tmp_path / FOLDER

    def use(cap, size=1000):
        kept = KeptValues(fake(tmp_path, cap=cap))
        kept._write("a", np.zeros(size // 8))
        return kept._folder

    made = [use(cap) for cap in range(OTHERS + 1)]
    for i, folder in enumerate(made):
        os.utime(folder, (i, i))
    KeptValues(fake(tmp_path, cap=0))                         # used again, so another one is now the oldest
    new = use(99)
    assert {f.name for f in top.iterdir()} == {f.name for f in [made[0], *made[2:], new]}
    # 10**6 bytes of cache: a quarter is room for one of these and not for two
    big = [use(cap, 200_000) for cap in (200, 201)]
    os.utime(big[0], (10**10, 10**10))
    os.utime(big[1], (10**10 + 1, 10**10 + 1))
    last = use(202)
    assert {f.name for f in top.iterdir()} == {big[1].name, last.name}
    # a session whose folder was removed goes on, and makes it again
    old = KeptValues(fake(tmp_path, cap=202))
    shutil.rmtree(top)
    old._write("b", np.arange(3.0))
    assert np.array_equal(old._read("b", (3,)), np.arange(3.0))


def test_nothing_is_kept_when_the_sandbox_changes_while_a_job_runs(tmp_path, monkeypatch):
    kept = KeptValues(fake(tmp_path))
    monkeypatch.setattr(runtimes, "identity", lambda _config: ["updated meanwhile"])
    kept._write("a", np.zeros(3))
    assert not (tmp_path / FOLDER).exists()


@needs_sandbox
def test_submitted_code_cannot_read_the_folder(inst):
    stored(inst, ROC)
    with session(inst) as s:
        s.values()
        file, = files(inst)
        for folder in (file.parent, file.parent.parent):
            assert folder.stat().st_mode & 0o777 == 0o700     # another user cannot even enter it
        ctx = open_run(inst, s.id)
        probe = f"def probe(data):\n    return open({str(file)!r}, 'rb').read().hex()\n"
        assert ctx.runner.run("probe", probe, ctx.data).error["type"] == "PermissionError"
        # and it is not where a run's own files are: ending the run leaves it
        assert ctx.workdir not in file.parents
    assert file.is_file()


# ---------- side by side ----------

class Counting:
    """A runner that counts how many jobs run at once. With `meet`, a job ends only when as many as may run at once do."""

    def __init__(self, at_once, fail=False, meet=False):
        self.config, self.fail = RunnerConfig(jobs_dir=Path("/nowhere"), parallel=at_once), fail
        self.now = self.most = self.ran = 0
        self.lock, self.all_here = threading.Lock(), threading.Barrier(at_once) if meet else None

    def run(self, entry, code, data, tag="", group=None):
        with self.lock:
            self.now, self.ran = self.now + 1, self.ran + 1
            self.most = max(self.most, self.now)
        if self.all_here:
            self.all_here.wait(60)
        time.sleep(0.02)
        with self.lock:
            self.now -= 1
        if self.fail:
            raise RunnerError("the sandbox did not start")
        return JobResult(ok=True, arrays={"signal": np.full(len(data.market()), float(len(code)))})


def _with(inst, run_id, runner):
    ctx = open_run(inst, run_id)
    ctx.runner = runner
    return ctx


def test_as_many_at_once_as_the_runner_may_also_with_calls_side_by_side(inst):
    ids = [stored(inst, ROC + "#" * n) for n in range(12)]
    runner = Counting(3, meet=True)
    with session(inst) as s, ThreadPoolExecutor(4) as pool:
        got = list(pool.map(lambda _: registered_values(_with(inst, s.id, runner)), range(4)))
    assert runner.most == 3 and runner.ran == 12              # and no signal twice
    for found, failed in got:
        assert [r["signal_id"] for r in found] == ids and failed == []
        assert [r["values"][0] for r in found] == [len(ROC) + n for n in range(12)]


def test_a_sandbox_that_does_not_start_stops_the_call_and_nothing_is_kept_of_it(inst):
    for n in range(30):
        stored(inst, ROC + "#" * n)
    runner = Counting(2, fail=True)
    with session(inst) as s:
        with pytest.raises(RunnerError, match="did not start"):
            registered_values(_with(inst, s.id, runner))
        assert runner.ran < 30 and files(inst) == []         # the rest was not started
        found, failed = registered_values(_with(inst, s.id, Counting(2)))
    assert len(found) == 30 and failed == []


def test_values_are_worked_out_while_the_ledger_is_held(inst):
    """A registration compares once more with the ledger's lock held, and another session may have added a signal since."""
    stored(inst, ROC)
    with session(inst) as s:
        ctx, found = _with(inst, s.id, Counting(2)), []

        def register():
            ctx.ledger.write_signal({"title": "new"}, RATIO, check=lambda: found.extend(registered_values(ctx)[0]))

        thread = threading.Thread(target=register, daemon=True)
        thread.start()
        thread.join(30)
        assert not thread.is_alive() and [r["signal_id"] for r in found] == ["sig-0001"]


def test_signals_that_cannot_be_read_are_named_in_the_order_asked(inst):
    known, late = stored(inst, ROC), stored(inst, RATIO, seen=CAP + 1)
    elsewhere = stored(inst, RATIO, store="noise")
    with session(inst) as s:
        ctx = _with(inst, s.id, Counting(2))
        with pytest.raises(signals_module.Rejected) as refused:
            values_of(ctx, [late, known, "sig-0999", elsewhere, late])
        text = refused.value.message
        assert [part.split()[0] if part.startswith("sig") else part.split()[-1] for part in text.split("; ")] == [
            late, "sig-0999", elsewhere, late]
        assert list(values_of(ctx, [known, known])) == [known]
