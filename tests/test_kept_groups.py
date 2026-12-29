"""The daily series of stock groups are kept between calls (KeptGroups in engine/tools/kept_values.py). A kept series must
be the one that working it out again would give, to the last bit, and be used only while nothing it rests on has
changed. Everything here is made up."""
import io
import json
import os
import re
import secrets
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from engine import evaluation, lookahead, recheck, runtimes, tools
from engine.cache import dir_size
from engine.config import Instance
from engine.curated import load_index, save_index
from engine.instance import init_instance
from engine.ledger import Ledger
from engine.purge import purge_data
from engine.runner import JobResult, Limits, Runner, RunnerConfig
from engine.runs import end_run, open_run, start_run
from engine.sandbox.stock_groups import compute
from engine.stock_groups import GroupError, name_of
from engine.storage import open_storage
from engine.tools import kept_values
from engine.tools.kept_values import GROUPS_FOLDER, SEAL, KeptGroups
from engine.util import pretty_json
from tests import test_stock_group_tool as stocks
from tests.stores import set_config, write_store
from tests.synth import bars_frame, dividends_frame, random_walk, splits_frame, trading_days
from tests.test_stock_groups import definition, needs_sandbox, observations, write_year

DAYS = trading_days(640, date(2019, 1, 2))                     # to the middle of June 2021
CAP, HELD = 480, 60                                            # a finder sees 2019 and most of 2020, a developer all of 2020
MEAN, MEDIAN = definition("s.close_return"), definition("s.close_return", "s.volume > 25", "median")
SLOW = definition("mean(s.close_return, 200)")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    inst = Instance(init_instance(tmp_path_factory.mktemp("kept") / "inst", "research"))
    bars = bars_frame({"SPY": random_walk(len(DAYS), 1), "BIL": random_walk(len(DAYS), 2)}, start=DAYS[0])
    storage = write_store(inst, "curated", bars, splits_frame(), dividends_frame(), DAYS[CAP - 1], finder_unseen_bars=HELD)
    storage.put("raw/manifests/market_days.json", pretty_json({"days": {str(d): {"status": "ok"} for d in DAYS}}))
    set_config(inst, "research", stock_groups=True, lookahead_bands=2)
    set_config(inst, "universe", tradeable=["SPY"], non_traded=["BIL"], benchmark_fund="SPY")
    rows = observations(np.array(DAYS, "datetime64[D]"), 30)
    rows["close_return"] = np.random.default_rng(3).normal(0, 0.02, rows.shape)
    for year in (2019, 2020, 2021):
        write_year(storage, rows[[d.year == year for d in DAYS]].ravel())
    return inst.path


@pytest.fixture
def inst(built, tmp_path) -> Instance:
    shutil.copytree(built, tmp_path / "inst")
    return Instance(tmp_path / "inst")


class InProcess:
    """A runner that works a group out in this process, without a sandbox, and counts."""

    def __init__(self, limits=None):
        self.config, self.ran, self.lock = RunnerConfig(jobs_dir=Path("/nowhere"), limits=limits or Limits()), 0, threading.Lock()

    def stock_group(self, code, combine, minimum, panels, bars, cutoffs, tag):
        with self.lock:
            self.ran += 1
        given = list(panels)
        job = {"combine": combine, "minimum": minimum, "bars": bars, "cutoffs": cutoffs, "blocks": [(s, w) for s, w, _ in given]}
        try:
            return JobResult(ok=True, arrays={"daily": compute(code, job, [p for *_, p in given])})
        except ValueError:
            return JobResult(ok=False, error={"type": "StockGroupError"})


class session:
    """An open run with a runner that counts. `read` gives the series of groups as a tool gets them."""

    def __init__(self, inst, role="finder", **changes):
        self.inst, self.runner = inst, InProcess(changes.pop("limits", None))
        self.id, self.changes = start_run(inst, open_storage(inst), role, "curated")["id"], changes

    def __enter__(self):
        return self

    def __exit__(self, *_):
        end_run(self.inst, self.id)

    @property
    def ctx(self):
        ctx = open_run(self.inst, self.id)                     # one for each call, as for a tool
        ctx.runner = self.runner
        ctx.settings = {**ctx.settings, **self.changes}
        return ctx

    def read(self, *groups, data=None, fresh=False):
        ctx = self.ctx
        market = ctx.signal_data({"stock_groups": {name_of(g): g for g in groups}}, data and data(ctx), fresh).market()
        return [market.reference[name_of(g)] for g in groups]


def files(inst) -> list[Path]:
    folder = inst.cache_dir / GROUPS_FOLDER
    return sorted(folder.iterdir()) if folder.is_dir() else []


def same(a, b) -> bool:
    """To the last bit, NaN included."""
    return len(a) == len(b) and all(x.tobytes() == y.tobytes() for x, y in zip(a, b))


def correct(inst, year, index_too=True):
    """One number of one stock's year is another one: with the index, as when the table is built again, or without."""
    storage, key = open_storage(inst), f"curated/stocks_daily/year={year}/part.parquet"
    table = pq.read_table(io.BytesIO(storage.get(key)))
    returns = table["close_return"].to_numpy().copy()
    returns[len(returns) // 3] += 0.5
    at, out = table.schema.get_field_index("close_return"), io.BytesIO()
    pq.write_table(table.set_column(at, table.schema.field(at), pa.array(returns, table.schema.field(at).type)), out)
    sha = storage.put(key, out.getvalue())
    if index_too:
        index = load_index(storage)
        next(e for e in index["files"] if e["key"] == key).update(sha256=sha, bytes=len(out.getvalue()))
        save_index(storage, index)


# ---------- the same replies ----------

def _calls(inst):
    """The replies and the trial records of a finder's and then a developer's session, without the times, the ids of the
    runs and the instance's folder."""
    ran, stock_group = [], Runner.stock_group

    def noted(self, code, *args):
        ran.append(code)
        return stock_group(self, code, *args)

    with pytest.MonkeyPatch.context() as m:
        m.setattr(Runner, "stock_group", noted)
        m.setattr(secrets, "randbits", lambda bits: 12345)     # the cut-offs of every check, which the records name
        rid = stocks.start(inst)["id"]
        docs, counts = [], []

        def call(run, tool, args):
            ran.clear()
            docs.append(tools.call_tool(inst, run, tool, args))
            counts.append(len(ran))
            return docs[-1].get("result") or {}

        first = call(rid, "stock_group", {"code": stocks.CODE, "combine": "mean"})["ref"]
        second = call(rid, "stock_group", {"code": stocks.CODE, "combine": "median"})["ref"]
        call(rid, "stock_group", {"code": definition("s.sample_part")["code"], "combine": "mean"})       # fails
        call(rid, "stock_group", {"code": stocks.CODE, "combine": "mean"})
        call(rid, "list_universe", {})
        call(rid, "explore", {"code": f"def explore(data):\n    a, b = data.ref('{first}'), data.ref('{second}')\n"
                                      "    return pd.DataFrame({'a': a, 'b': b}).describe()\n"})
        call(rid, "explore", {"code": f"def explore(data):\n    return data.ref('{first}').no_such_thing\n"})
        call(rid, "explore", {"code": "def explore(data):\n    return data.ref('SG." + "0" * 20 + "')\n"})
        call(rid, "chart", {"series": [{"ref": first}, {"ref": second}]})
        call(rid, "chart", {"code": f"def chart(data): return {{'n': data.ref('{second}')}}"})
        tested = call(rid, "test_signal", {"code": f"def signal(data): return data.ref('{first}')", "outcome": stocks.OUTCOME})
        assert tested["series_read"] == [first]
        card = call(rid, "register_signal", {"trial_id": docs[-1]["trial_id"], "title": "Made up", "predicts": "the next move",
                                             "reason": "made up"})["signal_id"]
        end_run(inst, rid)
        dev = stocks.start(inst, "developer")["id"]
        call(dev, "explore", {"code": f"def explore(data):\n    return {{'last': data.signal('{card}').iloc[-1]}}\n"})
        end_run(inst, dev)
    ledger = Ledger(inst.ledger_dir)
    records = [ledger.trials(rid), ledger.trials(dev), ledger.read_signal(card)]
    text = json.dumps([docs, records], sort_keys=True).replace(str(inst.path), "instance")
    for n, run in enumerate((rid, dev)):
        text = text.replace(run, f"run {n}")
    text = re.sub(r'"(seconds|time|date|registered|created|engine_commit)": ("[^"]*"|[0-9.e-]+)', r'"\1": 0', text)
    return text, counts, [d["status"] for d in docs]


@needs_sandbox
def test_replies_and_records_are_the_same_without_with_an_empty_and_with_a_full_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(lookahead, "MAX_PARALLEL", 2)
    results = []
    for kept in ("nothing", "empty", "full"):
        inst = stocks.instance(tmp_path / kept)
        if kept == "nothing":
            (inst.cache_dir / GROUPS_FOLDER).write_text("no folder can be made here")
        if kept == "full":                                     # what the session before this one left
            (tmp_path / "empty" / "cache" / GROUPS_FOLDER).rename(inst.cache_dir / GROUPS_FOLDER)
        results.append(_calls(inst))
    (without, ran, status), (empty, ran_empty, _), (full, ran_full, _) = results
    assert status == ["ok", "ok", "error", "ok", "ok", "ok", "error", "rejected", "ok", "ok", "ok", "ok", "ok"]
    assert empty == without and full == without
    # every stock_group call runs its own code; what reads a group does so only where nothing is kept
    assert ran == [1, 1, 1, 1, 0, 2, 1, 0, 2, 1, 1, 2, 1]
    assert ran_empty == [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1]           # the held-back days and the developer's are others
    assert ran_full == [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]

    kept = files(inst)
    assert len(kept) == 4 and kept[0].parent.stat().st_mode & 0o777 == 0o700
    rid = stocks.start(inst)["id"]
    ctx = open_run(inst, rid)
    probe = f"def probe(data):\n    return open({str(kept[0])!r}, 'rb').read().hex()\n"
    assert ctx.runner.run("probe", probe, ctx.data).error["type"] == "PermissionError"
    end_run(inst, rid)
    purge_data(inst, open_storage(inst))
    assert not files(inst)


# ---------- what a series rests on ----------

def test_a_series_is_kept_for_the_next_call_and_the_next_session(inst):
    with session(inst) as s:
        want = s.read(MEAN, SLOW)
        assert s.runner.ran == 2 and np.isfinite(want[0]).all() and np.isfinite(want[1]).sum() == CAP - HELD - 199
        assert same(s.read(MEAN, SLOW), want) and s.runner.ran == 2
        assert same(s.read(MEAN, SLOW, fresh=True), want) and s.runner.ran == 4
    with session(inst) as s:
        assert same(s.read(SLOW, MEAN), want[::-1]) and s.runner.ran == 0
    # one number a day and nothing of the stocks
    assert {f.stat().st_size for f in files(inst)} == {SEAL + 128 + 8 * (CAP - HELD)}


def test_whatever_a_series_rests_on_has_it_worked_out_again(inst, monkeypatch):
    def ran(*groups, role="finder", **changes):
        with session(inst, role, **changes) as s:
            got = s.read(*(groups or [MEAN]))
            assert same(got, s.read(*(groups or [MEAN]), fresh=True))
            return s.runner.ran - len(got)

    assert ran() == 1 and ran() == 0
    assert ran(dict(MEAN, minimum=21)) == 1 and ran(dict(MEAN, combine="std")) == 1 and ran(definition("s.close_return * 2")) == 1
    assert ran(lookahead_bands=3) == 1 and ran(limits=Limits(memory_mb=512)) == 1
    assert ran(role="developer") == 1                          # to a later day
    with monkeypatch.context() as m:
        m.setattr(runtimes, "identity", lambda _config: ["another version of numpy"])
        assert ran() == 1
    with monkeypatch.context() as m:
        m.setattr(kept_values, "ENGINE", [*kept_values.ENGINE[:2], {"stock_groups.py": "another version"}])
        assert ran() == 1
    with monkeypatch.context() as m:
        m.setattr(kept_values, "GROUPS_ENGINE", [{"lookahead.py": "another version"}])
        assert ran() == 1
    with monkeypatch.context() as m:
        m.setattr(kept_values, "_machine", lambda: ["model name : another"])
        assert ran() == 1
    assert ran() == 0
    # a finder that sees as far as a developer does, on the same days, still has a file of its own
    set_config(inst, "research", finder_unseen_bars=0)
    assert ran() == 1 and ran(role="developer") == 0


def test_the_engine_files_behind_a_series_are_in_its_name():
    named = {name for files in [*kept_values.ENGINE, kept_values.GROUPS_ENGINE[0]] for name in files}
    assert {"stock_groups.py", "runner.py", "lookahead.py", "kept_values.py", "child.py", "lockdown.py"} <= named


def test_a_changed_number_in_a_year_that_is_read_and_in_one_that_is_not(inst):
    def read():
        with session(inst) as s:
            return s.read(MEAN), s.read(MEAN, fresh=True), s.runner.ran - 1

    first, _, ran = read()
    assert ran == 1
    correct(inst, 2021)                                        # after the run's cap
    kept, fresh, ran = read()
    assert ran == 0 and same(kept, first) and same(fresh, first)
    for year in (2019, 2020):
        before = kept
        correct(inst, year)
        kept, fresh, ran = read()
        assert ran == 1 and same(kept, fresh) and not same(kept, before)


def test_a_table_that_is_not_the_runs_is_refused_as_without_a_cache(inst):
    with session(inst) as s:
        s.read(MEAN)
        correct(inst, 2019)                                    # built again under an open run
        with pytest.raises(GroupError):
            s.read(MEAN)
    with session(inst) as s:
        s.read(MEAN)
        correct(inst, 2020, index_too=False)                   # a file that is not what the index says
        for _ in range(2):
            with pytest.raises(GroupError):
                s.read(MEAN)
        open_storage(inst).delete("curated/stocks_daily/year=2020/part.parquet")
        with pytest.raises(GroupError):
            s.read(MEAN)


def test_the_held_back_days_have_a_file_of_their_own(inst):
    with session(inst) as s:
        short, = s.read(MEAN)
        longer, = s.read(MEAN, data=lambda ctx: ctx.unseen_data())
        assert len(longer) == len(short) + HELD and same([longer[:len(short)]], [short]) and s.runner.ran == 2
        assert same(s.read(MEAN, data=lambda ctx: ctx.unseen_data()), [longer]) and same(s.read(MEAN), [short])
        assert s.runner.ran == 2
    with session(inst, "developer") as s:                      # the same days, but the cap and the role are others
        assert same(s.read(MEAN), [longer]) and s.runner.ran == 1
    assert len(files(inst)) == 3


def test_what_fails_or_may_differ_tomorrow_is_not_kept(inst):
    with session(inst) as s:
        for _ in range(2):
            with pytest.raises(GroupError):
                s.read(definition("s.sample_part"))
        assert s.runner.ran == 2 and not files(inst)
        for text in ("now", "random"):
            odd = definition("s.close_return", f"s.flag_reason != '{text}'")
            assert same(s.read(odd), s.read(odd))
        assert s.runner.ran == 6 and not files(inst)


def test_an_evaluation_works_it_out_afresh_and_an_evaluators_run_keeps_nothing(inst):
    with session(inst, "developer") as s:
        want = s.read(MEAN)
        code = f"def signal(data): return data.ref('{name_of(MEAN)}')"
        sid = s.ctx.ledger.write_signal({"status": "registered", "store": "curated", "stock_groups": {name_of(MEAN): MEAN}}, code)["signal_id"]
        storage, before = open_storage(inst), s.runner.ran
        loaded = evaluation._load(inst, storage, "curated", DAYS[CAP - 1])
        for ran in (1, 2):
            data, last = evaluation.signal_data(s.ctx.ledger, {sid: code}, loaded, storage, s.runner, "later")
            assert s.runner.ran == before + ran and last == s.ctx.market.keys[-1]
            assert same([data.market().reference[name_of(MEAN)]], want)
        ctx = s.ctx
        ctx.role = "evaluator"
        kept = KeptGroups(ctx, ctx.market.keys)
        kept.write(MEAN, want[0])
        assert kept.read(MEAN) is None and len(files(inst)) == 1


def test_the_owners_recheck_works_it_out_afresh():
    seen = []

    def signal_data(card, data, fresh=False):
        seen.append(fresh)
        raise GroupError()

    with pytest.raises(recheck.LeftAlone):
        recheck._judged(SimpleNamespace(signal_data=signal_data, unseen_data=lambda: None), {})
    assert seen == [True]


# ---------- the files ----------

def test_a_damaged_cut_or_swapped_file_is_worked_out_again_and_replaced(inst):
    with session(inst) as s:
        want = s.read(MEAN)
        one, = files(inst)
        other_want = s.read(MEDIAN)
        other, = set(files(inst)) - {one}
        whole, foreign = one.read_bytes(), other.read_bytes()
        flipped = bytearray(whole)
        flipped[len(whole) // 2] ^= 1
        ran = s.runner.ran
        for n, bad in enumerate((b"", whole[:20], whole[:-8], bytes(flipped), whole + b"\0", b"\0" * len(whole), foreign), 1):
            one.write_bytes(bad)
            assert same(s.read(MEAN), want) and s.runner.ran == ran + n and one.read_bytes() == whole
        assert same(s.read(MEAN, MEDIAN), [*want, *other_want]) and s.runner.ran == ran + n


def test_the_longest_unused_go_first_and_the_limit_is_never_passed(inst, monkeypatch):
    size = SEAL + 128 + 8 * (CAP - HELD)
    groups = [definition(f"s.close_return * {n}") for n in range(1, 7)]
    monkeypatch.setattr(kept_values, "GROUPS_LIMIT", 3 * size + 10)
    with session(inst) as s:
        names = {}
        for n, g in enumerate(groups[:3]):
            before = set(files(inst))
            s.read(g)
            names[n], = set(files(inst)) - before
            os.utime(names[n], (n, n))
        s.read(groups[0])                                      # used again, so the second is now the oldest
        s.read(groups[3])
        assert len(files(inst)) == 3 and names[1] not in files(inst) and s.runner.ran == 4
        # what a killed session left counts, and goes in its turn
        (names[0].parent / "0123.part").write_bytes(b"\0" * size)
        os.utime(names[0].parent / "0123.part", (1, 1))
        s.read(groups[4])
        assert dir_size(names[0].parent) <= 3 * size + 10 and names[0] in files(inst)
        assert not any(f.suffix == ".part" for f in files(inst))
        # a share of the instance's whole cache, where that is less; and a series that never fits is not kept
        set_config(inst, "data", cache_limit_mb=1.5 * size / kept_values.GROUPS_SHARE / 1024 ** 2)
        s.inst = Instance(inst.path)
        s.read(groups[5])
        assert len(files(inst)) == 1
        monkeypatch.setattr(kept_values, "GROUPS_LIMIT", size - 1)
        ran = s.runner.ran
        assert same(s.read(groups[0]), s.read(groups[0])) and s.runner.ran == ran + 2 and len(files(inst)) == 1


def test_sessions_at_the_same_time_get_the_same_series_and_keep_to_the_limit(inst, monkeypatch):
    size = SEAL + 128 + 8 * (CAP - HELD)
    monkeypatch.setattr(kept_values, "GROUPS_LIMIT", 3 * size)
    groups = [definition(f"s.close_return * {n}") for n in range(1, 6)]
    most, done = [0], threading.Event()

    def watch():
        while not done.is_set():
            most[0] = max(most[0], dir_size(inst.cache_dir / GROUPS_FOLDER))

    with session(inst) as a, session(inst) as b, ThreadPoolExecutor(5) as pool:
        want = a.read(*groups, fresh=True)
        watching = pool.submit(watch)
        try:
            got = [f.result() for f in [pool.submit(s.read, *groups) for s in (a, b, a, b)]]
        finally:
            done.set()                            # else the watcher never ends, and a failed read hangs here
        watching.result()
    assert all(same(g, want) for g in got) and 0 < most[0] <= 3 * size and len(files(inst)) == 3


def test_nothing_is_kept_when_the_sandbox_changes_while_a_job_runs(inst, monkeypatch):
    with session(inst) as s:
        ctx = s.ctx
        kept = KeptGroups(ctx, ctx.market.keys)
        monkeypatch.setattr(runtimes, "identity", lambda _config: ["updated meanwhile"])
        kept.write(MEAN, np.zeros(len(ctx.market.keys)))
    assert not files(inst)
