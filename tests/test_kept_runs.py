"""The runs that the owner's ranking of strategies keeps between two lists (engine/ranking/kept_runs.py). The list must be the
same, to the last character, as without them, and a kept run must never stand for one that would come out otherwise."""
import inspect
import os
import shutil
import sys
import threading
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from engine import runs, similar
from engine.ledger import Ledger
from engine.ranking import kept_runs
from engine.ranking import strategies as listing
from engine.runner import Runner, StrategyError
from engine.storage import open_storage
from engine.tools.kept_values import KeptValues
from tests.paperkit import FUNDS, HOLD, HOLDOUT, MOMENTUM, SEEN, SWITCH, bars, closes_of, revised
from tests.stores import set_config
from tests.test_rank_strategies import add, text, world  # noqa: F401 - the fixture

RANKED = "def signal(data):\n    return data.frame().pct_change(4)\n"
GROUP = {"kind": "forward_group_return", "symbols": list(FUNDS), "horizon": 3}
FIRST_OF = '''PARAMS = {"weight": 0.6}
def decide(data, state, params):
    best = max("ABCD", key=lambda f: state.signal(f"sig-0002:{f * 3}").iloc[-1])
    return {best * 3: params["weight"]}
'''
BREAKS = HOLD.replace("return None", "raise ValueError('not on this day')")
CHANCE = HOLD.replace("return None", "np.random.seed(1)\n    return None")
WORKING_COPY = runs.build_working_copy         # without the fixture's check of the cap


@pytest.fixture
def ran(monkeypatch):
    """The strategies that were run again, in order."""
    calls, real = [], similar.replay

    def replay(ctx, sid):
        calls.append(sid)
        return real(ctx, sid)

    monkeypatch.setattr(kept_runs, "replay", replay)
    return calls


def new_run(world) -> str:
    run = runs.start_run(world.inst, open_storage(world.inst), "developer", "curated")
    runs.end_run(world.inst, run["id"])
    return run["id"]


def several(world):
    """Near-copies and others, on signals, from three runs, with one that breaks and two that rest on drawn numbers."""
    world.signal()
    world.signal(RANKED, GROUP)
    world.signal(MOMENTUM.replace("return", "np.random.seed(1)\n    return"))
    add(world, title="one")
    add(world, SWITCH, title="switches", edge=0.05)
    world.run = new_run(world)
    add(world, HOLD + "\n# a copy\n", title="copy", edge=0.02)
    add(world, BREAKS, title="breaks", edge=0.03)
    add(world, FIRST_OF, title="ranks", signals=["sig-0002"])
    set_config(world.inst, "costs", spread_bps=300.0)
    world.run = new_run(world)
    add(world, SWITCH + "\n# at other costs\n", title="dear", edge=0.01)
    add(world, CHANCE, title="chance", edge=0.01)
    add(world, HOLD.replace("AAA", "DDD"), title="on chance", edge=0.01, signals=["sig-0003"])


def kept(world) -> list[Path]:
    return sorted((world.inst.cache_dir / kept_runs.FOLDER).glob("*"))


def test_the_list_is_the_same_without_a_cache_from_a_cold_and_from_a_warm_one(world, ran, monkeypatch):
    several(world)
    with monkeypatch.context() as patched:
        patched.setattr(listing, "holdings_and_worst_day", kept_runs._run)
        without = text(world)
        assert sorted(ran) == [f"str-{i:04}" for i in range(1, 9)] and not kept(world)
    assert "Counted once with its near-copies" in without and "worst day" in without
    assert "str-0004: not on this day" in without
    ran.clear()
    assert text(world, parallel=3) == without and sorted(ran) == [f"str-{i:04}" for i in range(1, 9)]
    ran.clear()
    # what breaks, and what may come out otherwise tomorrow, is never kept
    assert text(world) == without and ran == ["str-0004", "str-0007", "str-0008"] and len(kept(world)) == 5
    assert not list(world.inst.cache_dir.glob("workingcopy-*"))


def test_a_kept_run_is_the_run_itself(world, ran):
    several(world)
    entries = {s["strategy_id"]: s for s in world.ledger.strategies()}
    real, *rest = [similar._replay(world.inst, world.ledger, entries, "curated", True, read)
                   for read in (kept_runs._run, kept_runs.holdings_and_worst_day, kept_runs.holdings_and_worst_day)]
    assert set(real[0]) == set(entries) - {"str-0004"}
    for found, errors in rest:
        assert errors == real[1] and list(found) == list(real[0])
        for sid, (weights, worst) in real[0].items():
            pd.testing.assert_frame_equal(found[sid][0], weights, check_exact=True)
            assert found[sid][1] == worst < 0


def test_the_other_listings_neither_use_nor_fill_it(world):
    world.signal()
    add(world, SWITCH)
    text(world)
    before = [(f.name, f.stat().st_mtime_ns) for f in kept(world)]
    assert len(before) == 1
    for kind in ("strategies", "signals"):
        assert any("0001" in line for line in similar.listing(world.inst, kind))
    assert [(f.name, f.stat().st_mtime_ns) for f in kept(world)] == before


# ---------- what a run rests on ----------

def frozen(**simulator):
    """The same run with other settings of its account."""
    def change(record, world, monkeypatch):
        measured = record["measured_with"]
        return dict(record, measured_with=dict(measured, simulator={**measured["simulator"], **simulator}))
    return change


def costs(record, world, monkeypatch):
    return frozen(costs={**record["measured_with"]["simulator"]["costs"], "slippage_bps": 250.0})(record, world, monkeypatch)


def orders(record, world, monkeypatch):
    return frozen(constraints={**record["measured_with"]["simulator"]["constraints"], "max_orders_per_week": 1})(record, world, monkeypatch)


def only_named_funds(record, world, monkeypatch):
    measured = record["measured_with"]
    return dict(record, measured_with=dict(measured, settings={**measured["settings"], "strategy_funds_from_signals": True}))


def earlier_cap(record, world, monkeypatch):
    return dict(record, cap=str(SEEN - timedelta(days=30)))


def another_price(record, world, monkeypatch):
    frame = bars(HOLDOUT)
    day = sorted(set(frame["date"]))[60]
    price = float(frame.loc[(frame["ticker"] == "AAA") & (frame["date"] == day), "close"].iloc[0])
    world.store(HOLDOUT, revised(frame, "AAA", day, close=price * 0.7, low=price * 0.6))
    return record


def another_dividend(record, world, monkeypatch):
    world.store(HOLDOUT, dividends=[("AAA", sorted(set(bars(HOLDOUT)["date"]))[60], 9.0)])
    return record


def another_code(record, world, monkeypatch):
    monkeypatch.setattr(kept_runs, "ENGINE", ["changed"])
    return record


def other_stocks(record, world, monkeypatch):
    """What a signal rests on beside the run's data (`KeptValues._own`): its code, its funds and the stock table's files."""
    real = KeptValues._own
    monkeypatch.setattr(KeptValues, "_own", lambda *args: real(*args) + "changed")
    return record


def other_names(record, world, monkeypatch):
    """Which fund of the store is which fund of the settings: a disguised store has names of its own."""
    monkeypatch.setattr(kept_runs, "store_names", lambda ctx: {})
    return record


@pytest.mark.parametrize("change", [
    costs, orders, frozen(starting_cash=777.0), frozen(tradeable=["AAA", "CCC"]), frozen(cash_rate_flat_annual=0.05), only_named_funds,
    earlier_cap, another_price, another_dividend, another_code, other_stocks, other_names],
    ids=["costs", "orders", "starting_cash", "funds", "cash_rate", "named_funds", "cap", "price", "dividend", "engine", "stocks", "names"])
def test_when_anything_it_rests_on_changes_it_is_run_again(world, ran, monkeypatch, change):
    world.signal(outcome={"kind": "forward_return", "symbol": "AAA", "horizon": 1})
    code = HOLD if change is earlier_cap else 'SIGNALS = ["sig-0001"]\n' + HOLD           # a run may not read a signal found on later data
    sid = add(world, code)
    record = world.ledger.read_run(world.run)
    monkeypatch.setattr(runs, "build_working_copy", WORKING_COPY)

    def read(record):
        with runs.rebuilt(world.inst, record, world.ledger) as ctx:
            return kept_runs.holdings_and_worst_day(ctx, sid), similar.replay(ctx, sid)

    read(record)
    read(record)
    assert ran == [sid]
    changed = change(record, world, monkeypatch)
    for _ in range(2):
        (weights, worst), fresh = read(changed)
        assert ran == [sid, sid]                                  # run anew, once
        assert worst == kept_runs.edge.daily_returns(fresh).min(initial=0.0)
        pd.testing.assert_frame_equal(weights, similar.held(SimpleNamespace(interval="1d"), fresh))
    assert len(kept(world)) == 2


def test_a_changed_strategy_is_run_and_the_first_is_not(world, ran):
    add(world, title="one")
    text(world)
    add(world, HOLD.replace("0.5", "0.4"), title="two")
    text(world)
    add(world, HOLD + "\n# other words\n", title="three")
    text(world)
    assert ran == ["str-0001", "str-0002", "str-0003"]


def test_nothing_is_kept_when_the_sandbox_changed_meanwhile(world, monkeypatch):
    add(world)
    monkeypatch.setattr(kept_runs, "_same_sandbox", lambda ctx, before: False)
    assert "worst day" in text(world) and not kept(world)


def test_a_damaged_record_is_refused_whatever_is_kept(world, ran):
    sid = add(world)
    good = text(world)
    code = world.ledger.path / "strategies" / sid / "code.py"
    code.write_text(HOLD.replace("0.5", "0.4"))
    assert "fails its integrity check" in text(world) and "fails its integrity check" not in good
    assert ran == [sid]


# What a run goes through whose result is in the name, or was checked before the name was made. Not the engine's own work on the run
IN_THE_NAME = {"config.py", "curated.py", "ledger.py", "outcomes.py", "runs.py", "runtimes.py", "util.py", "runner_setup.py",
               "runner.py", "sandbox", "series.py", "workingcopy.py", "simconfig.py",
               "tools/kept_values.py", "tools/signals.py", "tools/common.py", "tools/universe.py"}
AND = {("evaluation.py", "checked_spec"), ("evaluation.py", "signal_codes"), ("gates/claims.py", "claim_of"), ("gates/risk.py", "checked"),
       ("tools/strategies.py", "code_checksum"), ("tools/strategies.py", "fund_record"), ("tools/strategies.py", "_cards")}


def test_every_part_of_the_engine_that_makes_a_run_is_in_its_name(world):
    """A function that a run comes to use, and that is neither here nor in FILES or FUNCTIONS, fails this: a change of it
    would leave the runs that were kept before. The sandbox's own code is in the name of the signals' values."""
    several(world)
    root, seen = Path(kept_runs.__file__).parents[1], set()

    def note(frame, event, arg):
        if event == "call" and (name := frame.f_code.co_filename).startswith(str(root)):
            seen.add((Path(name).relative_to(root).as_posix(), frame.f_code.co_qualname.split(".")[0]))

    def read(ctx, sid):
        ctx.record["measured_with"]["settings"]["strategy_funds_from_signals"] = sid == "str-0002"
        sys.setprofile(note)
        try:
            return kept_runs._run(ctx, sid)
        finally:
            sys.setprofile(None)

    entries = {s["strategy_id"]: s for s in world.ledger.strategies()}
    similar._replay(world.inst, world.ledger, entries, "curated", True, read)
    named = {(Path(inspect.getfile(f)).relative_to(root).as_posix(), f.__qualname__) for f in kept_runs.FUNCTIONS}
    assert ("sim/accounting.py", "simulate") in seen and ("tools/strategies.py", "measured_bar") in seen
    left = {(file, name) for file, name in seen - named - AND
            if file not in IN_THE_NAME and file.split("/")[0] not in IN_THE_NAME and not file.startswith("sim/")}
    assert not left
    assert {f.name for f in kept_runs.FILES} == {f.name for f in (root / "sim").glob("*.py")}


# ---------- the sealed years ----------

def test_nothing_after_the_cap_is_kept_or_read_for_it(world, ran):
    world.signal()
    add(world, title="one")
    add(world, SWITCH, title="two")
    before = text(world)
    files = {f.name: f.read_bytes() for f in kept(world)}
    assert len(files) == 2 and all(kept_runs._read(f)[0].index.max() <= pd.Timestamp(SEEN) for f in kept(world))
    prices = closes_of(HOLDOUT)
    seen = len(closes_of(SEEN)["AAA"])
    world.store(HOLDOUT, bars(HOLDOUT, {fund: np.concatenate([p[:seen], p[seen:] * 0.01]) for fund, p in prices.items()}))
    ran.clear()
    assert text(world) == before and ran == []                    # the names are the same, so nothing later is in them
    shutil.rmtree(world.inst.cache_dir / kept_runs.FOLDER)
    assert text(world) == before and {f.name: f.read_bytes() for f in kept(world)} == files


# ---------- the files ----------

def test_a_damaged_or_misplaced_file_is_not_used(world, ran):
    add(world, title="one")
    add(world, HOLD.replace("AAA", "BBB"), title="two")
    before = text(world)
    one, two = kept(world)
    first, second = one.read_bytes(), two.read_bytes()
    for broken in (first[:-1], first[:40] + b"x" + first[41:], b"", second):
        one.write_bytes(broken)
        ran.clear()
        assert text(world) == before and len(ran) == 1
        assert one.read_bytes() == first


def test_what_was_not_used_for_longest_makes_room(world, monkeypatch, ran):
    for fund in FUNDS[:3]:
        add(world, HOLD.replace("AAA", fund), title=fund)
    text(world)
    files, ran[:] = kept(world), []
    size = max(f.stat().st_size for f in files)
    for i, file in enumerate(files, 1):
        os.utime(file, (i, i))
    found, new = kept_runs._read(files[0]), files[0].with_name("new")            # used now, and so no longer the oldest
    kept_runs._write(new, *found, limit=3 * size + 10)
    assert set(kept(world)) == {files[0], files[2], new}
    new.unlink()
    text(world)
    assert len(ran) == 1 and kept(world) == files
    ran.clear()
    monkeypatch.setattr(kept_runs, "LIMIT", 3 * size + 10)
    add(world, HOLD.replace("AAA", "DDD"), title="DDD")
    text(world)
    assert ran == ["str-0004"] and len(kept(world)) == 3
    monkeypatch.setattr(kept_runs, "LIMIT", 10)                   # one that never fits pushes nothing out
    before = kept(world)
    add(world, HOLD.replace("0.5", "0.3"), title="small")
    assert "small" in text(world) and kept(world) == before


# ---------- side by side ----------

def with_record(monkeypatch, run, change):
    """Let the record of this run read otherwise."""
    real = Ledger.read_run
    monkeypatch.setattr(Ledger, "read_run", lambda self, rid: change(real(self, rid)) if rid == run else real(self, rid))


def test_runs_on_the_same_data_share_one_copy_and_keep_their_own_settings(world, monkeypatch):
    copies, real = [], runs.build_working_copy
    monkeypatch.setattr(runs, "build_working_copy", lambda *args, **more: copies.append(more["series"]) or real(*args, **more))
    first = add(world, title="one")
    set_config(world.inst, "costs", slippage_bps=1000.0)
    world.run = new_run(world)
    dear = add(world, HOLD + "\n# dear\n", title="dear")
    copies.clear()
    entries = {s["strategy_id"]: s for s in world.ledger.strategies()}
    found, errors = similar._replay(world.inst, world.ledger, entries, "curated", True, kept_runs.holdings_and_worst_day, 2)
    assert len(copies) == 1 and not errors
    assert found[dear][1] < -0.04 and found[first][1] > -0.02     # a tenth of a first buy of half the account
    # a run that was offered another series has other data
    with_record(monkeypatch, world.run, lambda r: dict(r, series={"offered": [{"name": "ZZZ"}], "not_offered": []}))
    copies.clear()
    listing.strategy_list(world.inst)
    assert sorted(copies) == [[], ["ZZZ"]]


def test_a_run_whose_settings_cannot_be_used_fails_alone(world, monkeypatch):
    broken = world.run
    one = add(world, title="one")
    world.run = new_run(world)
    two = add(world, HOLD.replace("AAA", "BBB"), title="two")
    measured = world.ledger.read_run(broken)["measured_with"]
    unusable = dict(measured, settings={**measured["settings"], "nonsense": 1})
    with_record(monkeypatch, broken, lambda record: dict(record, measured_with=unusable))
    found = listing.strategy_list(world.inst)
    assert list(found.failed) == [one] and "nonsense" in found.failed[one]
    assert {row.strategy.strategy_id: row.strategy.day is not None for row in found.jobs["return"]} == {one: False, two: True}


def test_the_list_runs_as_many_at_a_time_as_it_is_told(world, monkeypatch):
    together = threading.Barrier(2, timeout=30)
    for fund in FUNDS[:2]:
        add(world, HOLD.replace("AAA", fund), title=fund)

    def read(ctx, sid):
        together.wait()                                           # for the other one, which has to be at work meanwhile
        return kept_runs._run(ctx, sid)

    monkeypatch.setattr(listing, "holdings_and_worst_day", read)
    assert not listing.strategy_list(world.inst, parallel=2).failed


def test_a_signal_that_two_of_them_read_is_worked_out_once(world, monkeypatch):
    world.signal()
    jobs, real = [], Runner.run

    def run(self, *args, **more):
        jobs.append(args[0])
        time.sleep(0.5)                                           # so that the other one would find nothing yet
        return real(self, *args, **more)

    monkeypatch.setattr(Runner, "run", run)
    add(world, SWITCH, title="one")
    add(world, SWITCH + "\n# two\n", title="two")
    entries = {s["strategy_id"]: s for s in world.ledger.strategies()}
    found, errors = similar._replay(world.inst, world.ledger, entries, "curated", True, kept_runs.holdings_and_worst_day, 2)
    assert len(found) == 2 and not errors and jobs == ["signal"]


@pytest.mark.parametrize("parallel, stops, tries, failed", [(2, 1, 2, False), (2, 2, 2, True), (1, 1, 1, True)])
def test_what_the_machine_stops_beside_others_is_tried_once_more_alone(world, parallel, stops, tries, failed):
    ids = [add(world, HOLD.replace("AAA", fund), title=fund) for fund in FUNDS]
    calls, at_work, alone = [], set(), {}

    def read(ctx, sid):
        calls.append(sid)
        at_work.add(threading.get_ident())
        alone[sid] = threading.current_thread() is threading.main_thread()
        if sid == ids[1] and calls.count(sid) <= stops:
            raise StrategyError({"type": "TimeLimit", "message": "too slow", "line": None})
        if sid == ids[2]:
            raise StrategyError({"type": "KeyError", "message": "'x'", "line": 3})             # its own: never tried again
        return sid

    entries = {s["strategy_id"]: s for s in world.ledger.strategies()}
    series, errors = similar._replay(world.inst, world.ledger, entries, "curated", True, read, parallel)
    assert list(series) == [sid for sid in ids if sid != ids[2] and (sid != ids[1] or not failed)]
    assert errors == {ids[2]: "KeyError: 'x'", **({ids[1]: "TimeLimit: too slow"} if failed else {})}
    assert calls.count(ids[1]) == tries and calls.count(ids[2]) == 1 and len(at_work) <= parallel + 1
    assert alone[ids[1]] == (tries == 2)                          # the second time after all the others

