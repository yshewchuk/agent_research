"""Simulations in engine processes of their own (engine/sim/processes.py): the same results and errors as in
the caller's process, and nothing left behind however a call ends."""
import os
import signal
import subprocess
import sys
import threading
import time

import pytest

from engine.runner import REPO_ROOT, Runner, RunnerConfig, RunnerError, StrategyError
from engine.sandbox import lockdown
from engine.sim.accounting import RuleBreach, build_inputs
from engine.sim.funds import FundRecord
from engine.sim.processes import Processes, Work
from engine.sim.sandboxed import sandbox_factory
from engine.sim.walkforward import Pool, nearby_parameters, walk_forward
from tests.synth import two_fund_market
from tests.tasks import HANGS, fails, fails_in_a_way_that_cannot_be_sent, killed, one_decision, waits, where

SUPPORT = lockdown.support()
pytestmark = pytest.mark.skipif(not SUPPORT["ok"], reason="needs the sandbox: " + "; ".join(SUPPORT["missing"]))

CODE = '''PARAMS = {"window": 10, "weight": 0.6}


def decide(data, state, params):
    s = data.series("AAA", bars=params["window"])
    if params["weight"] > 0.7 and len(data.days) > 40:
        return {"BBB": 1.4}
    return {"AAA": params["weight"]} if s.iloc[-1] > s.mean() else {"BBB": 0.3}
'''

@pytest.fixture(scope="module")
def inputs():
    return build_inputs(*two_fund_market(160), costs={"spread_bps": 3, "slippage_bps": 1, "commission_per_order": 1})


@pytest.fixture
def config(tmp_path):
    return RunnerConfig(jobs_dir=tmp_path / "jobs")


def work(inputs, config, code=CODE, allowed=None) -> Work:
    return Work(inputs, code, {}, Runner(config), "run-0001", allowed)


def alive(needle: str) -> list[str]:
    """The processes whose command line, or whose folder, holds the text."""
    found = []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as fh:
                if needle.encode() in fh.read() and open(f"/proc/{pid}/stat").read().split()[2] != "Z":
                    found.append(pid)
        except OSError:
            pass
    return found


def until(condition, seconds=20.0):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "it did not happen in time"
        time.sleep(0.02)


# ---------- the same as in the caller's process ----------

def test_each_task_has_a_process_and_the_results_are_the_same(inputs, config):
    make_source, declared = sandbox_factory(Runner(config), CODE, inputs.market)
    options = dict(starting_cash=10_000, start=9, max_orders_per_week=50)
    grid = {"window": [5, 10], "weight": [0.5, 0.6]}
    started = []
    with Processes(work(inputs, config), lambda: started.append(threading.get_ident())) as apart:
        with Pool(inputs, make_source, 3, apart) as pool:
            places = [pool.submit(where).result() for _ in range(3)]
        assert len({pid for pid, _bars in places} | {os.getpid()}) == 4 and {bars for _pid, bars in places} == {160}
        assert not started
        walks = [walk_forward(inputs, make_source, declared, train_bars=60, test_bars=40, gap=2, grid=grid, parallel=3,
                              apart=where_, **options) for where_ in (apart, None)]
        # a run for each of the grid's settings and one for each test block: no setting is run again for a later window
        assert len(started) == 4 + len(walks[0].blocks) < walks[0].simulations and threading.get_ident() not in started
        near = [nearby_parameters(inputs, make_source, declared, parallel=3, apart=where_, **options)
                for where_ in (apart, None)]
    (a, b), blocks = walks, zip(walks[0].blocks, walks[1].blocks)
    assert a.stats == b.stats and a.equity.equals(b.equity) and a.simulations == b.simulations
    for one, other in blocks:
        assert (one.params, one.train_sharpe, one.start, one.stop) == (other.params, other.train_sharpe, other.start, other.stop)
        assert one.run.fills == other.run.fills and one.run.unfilled == other.run.unfilled
        for name in ("shares", "weights", "cash", "equity", "dividends", "interest", "cash_returns"):
            assert getattr(one.run, name).equals(getattr(other.run, name)), name
    assert near[0].rows == near[1].rows
    assert any("breach" in row for row in near[0].rows) and any(row["stats"] for row in near[0].rows)
    assert not list(config.jobs_dir.iterdir()) and not alive(str(config.jobs_dir))


@pytest.mark.parametrize("kind, error, said", [
    ("breach", RuleBreach, "bar 7: no_margin: too much"), ("key", KeyError, "'absent'"), ("strategy", StrategyError, "ValueError: late")])
def test_what_a_task_raises_is_raised_in_the_caller(inputs, config, kind, error, said):
    with Processes(work(inputs, config), lambda: None) as apart:
        with pytest.raises(error) as caught:
            apart(fails, kind)
        assert str(caught.value) == said and "in fails" in caught.value.__notes__[0]
        if kind == "breach":
            assert (caught.value.bar, caught.value.rule, caught.value.detail) == (7, "no_margin", "too much")
        if kind == "strategy":
            assert caught.value.error == {"type": "ValueError", "line": 3, "message": "late"}
        with pytest.raises(RuntimeError, match="Local: only here"):
            apart(fails_in_a_way_that_cannot_be_sent)
        assert apart(where)[1] == 160


def test_the_work_is_taken_down_before_the_caller_goes_on(inputs, config):
    """A simulation of the caller's own adds to the market, which must not happen while another thread reads it."""
    taken = []

    class Noted(dict):
        def __reduce__(self):
            taken.append(threading.get_ident())
            return dict, (dict(self),)

    with Processes(Work(inputs, CODE, Noted(), Runner(config), "run-0001"), lambda: None) as apart:
        assert taken == [threading.get_ident()]
        assert apart(where)[1] == 160
    assert len(taken) == 1


def test_the_record_of_the_funds_takes_in_what_each_simulation_saw(inputs, config):
    funds = FundRecord(frozenset({"AAA"}))
    with Processes(work(inputs, config, allowed=funds.allowed), lambda: None, funds) as apart:
        near = nearby_parameters(inputs, None, {"window": 10, "weight": 0.6}, starting_cash=10_000, start=9, parallel=2,
                                 apart=apart)
    assert funds.targeted == {"AAA", "BBB"} and funds.breach["fund"] == "BBB"
    assert {row["breach"]["rule"] for row in near.rows} == {"fund_not_named_by_signals"}


def test_two_sections_beside_each_other_share_the_places(inputs, config):
    """Each pool may use all of them alone; together they never have more simulations under way than the setting allows."""
    with Processes(work(inputs, config), lambda: None, at_once=2) as apart, Pool(inputs, None, 2, apart) as one, \
            Pool(inputs, None, 2, apart.aside) as other:
        runs = [pool.submit(waits, 0.3) for _ in range(3) for pool in (one, other)]
        times = [run.result() for run in runs]
    together = [sum(begun <= at < ended for begun, ended in times) for at, _ended in times]
    assert max(together) == 2


def test_a_run_aside_tells_the_record_of_the_funds_nothing(inputs, config):
    funds = FundRecord(frozenset({"AAA"}))
    with Processes(work(inputs, config, allowed=funds.allowed), lambda: None, funds) as apart:
        near = nearby_parameters(inputs, None, {"window": 10, "weight": 0.6}, starting_cash=10_000, start=9, parallel=2,
                                 apart=apart.aside)
        assert {row["breach"]["rule"] for row in near.rows} == {"fund_not_named_by_signals"}
        with pytest.raises(KeyError):
            apart.aside(fails, "key")
    assert not funds.targeted and funds.breach is None


# ---------- however it ends ----------

def test_a_process_that_dies_fails_its_own_simulation_only(inputs, config):
    with Processes(work(inputs, config), lambda: None) as apart:
        with pytest.raises(RunnerError, match="ended early"):
            apart(killed)
        assert apart(where)[1] == 160


def test_the_job_folder_of_a_process_that_dies_goes_when_the_call_ends(inputs, config):
    other = config.jobs_dir / "job-run-0001-other"      # of another call of the run
    other.mkdir(parents=True)
    with Processes(work(inputs, config), lambda: None) as apart:
        with pytest.raises(RunnerError, match="ended early"):
            apart(killed, {"window": 10, "weight": 0.6})
        assert len(list(config.jobs_dir.glob("job-run-0001-*"))) == 2
    assert list(config.jobs_dir.iterdir()) == [other]


def test_a_helper_that_dies_fails_the_simulations_after_it(inputs, config):
    with Processes(work(inputs, config), lambda: None) as apart:
        apart(where)
        apart._helper.kill()
        apart._helper.wait()
        for _again in range(2):
            with pytest.raises(RunnerError, match="ended early"):
                apart(where)


def test_a_call_that_ends_at_once_does_not_wait_for_the_helper(inputs, config):
    begun = time.monotonic()
    with pytest.raises(KeyError), Processes(work(inputs, config), lambda: None) as apart:
        raise KeyError
    assert apart._helper.returncode is not None and time.monotonic() - begun < 5


def test_closing_stops_what_still_runs(inputs, config):
    started, errors = threading.Event(), []

    def hanging():
        try:
            apart(one_decision, {})
        except RunnerError as exc:
            errors.append(str(exc))

    apart = Processes(work(inputs, config, HANGS), started.set)
    thread = threading.Thread(target=hanging)
    thread.start()
    assert started.wait(60) and alive(str(config.jobs_dir))
    apart.close()
    thread.join(20)
    assert len(errors) == 1 and "ended early" in errors[0]
    until(lambda: not alive(str(config.jobs_dir)) and not list(config.jobs_dir.iterdir()))


CALLER = '''
import sys
from pathlib import Path
from engine.runner import Runner, RunnerConfig
from engine.sim.accounting import build_inputs
from engine.sim.processes import Processes, Work
from tests.synth import two_fund_market
from tests.tasks import HANGS, one_decision
inputs = build_inputs(*two_fund_market(160))
work = Work(inputs, HANGS, {}, Runner(RunnerConfig(jobs_dir=Path(sys.argv[1]))), "run-0001")
with Processes(work, lambda: print("started", flush=True)) as apart:
    apart(one_decision, {})
'''


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGKILL])
def test_nothing_is_left_when_the_calling_process_is_stopped(config, sig):
    caller = subprocess.Popen([sys.executable, "-c", CALLER, str(config.jobs_dir)], cwd=REPO_ROOT, stdout=subprocess.PIPE)
    try:
        assert caller.stdout.readline() == b"started\n"
        assert alive(str(config.jobs_dir)) and list(config.jobs_dir.iterdir())
        helpers = [pid for pid in alive("engine.sim.processes") if _parent(pid) == caller.pid]
        assert len(helpers) == 1
    finally:
        caller.send_signal(sig)
        caller.wait()
        caller.stdout.close()
    until(lambda: not list(config.jobs_dir.iterdir()) and not alive(str(config.jobs_dir))
          and not set(helpers) & set(alive("engine.sim.processes")))


def _parent(pid: str) -> int:
    with open(f"/proc/{pid}/stat") as fh:
        return int(fh.read().rsplit(")", 1)[1].split()[1])
