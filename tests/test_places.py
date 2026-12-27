"""The sessions of a benchmark fill its places across markets and set-ups: `--parallel N` sessions run whenever
N are left, the set-ups take turns, a failure or Ctrl-C keeps what had ended, and the order they end in changes no
result."""
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from random import Random
from signal import SIGINT

import pytest

from engine.agents import bench, trial
from engine.agents.bench import Setup, read_setup, run_bench
from engine.agents.places import run_parts, turns
from engine.config import Instance
from engine.ledger import Ledger
from tests.agent_stub import observed
from tests.agentkit import MODEL
from tests.test_bench import NOTHING, SMALL, needs_sandbox, setup_folder

LONG = 120


class Held:
    """Sessions that end when the test lets them, as (part, number)."""

    def __init__(self):
        self.changed, self.running, self.ended, self.free = threading.Condition(), [], [], set()

    def session(self, which) -> None:
        with self.changed:
            self.running.append(which)
            self.changed.notify_all()
            assert self.changed.wait_for(lambda: which in self.free, LONG), which
            self.running.remove(which)
            self.ended.append(which)
            self.changed.notify_all()

    def let_go(self, which) -> None:
        with self.changed:
            self.free.add(which)
            self.changed.notify_all()
            assert self.changed.wait_for(lambda: which in self.ended, LONG)

    def wait_for(self, running: int) -> list:
        with self.changed:
            assert self.changed.wait_for(lambda: len(self.running) == running, LONG), (running, self.running)
            return sorted(self.running)


def part(held: Held, name: str, sessions: int):
    def run(gate) -> None:
        def one(n: int) -> None:
            with gate:
                held.session((name, n))
        threads = [threading.Thread(target=one, args=(n,)) for n in range(sessions)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    return sessions, run


def in_background(groups, places: int):
    raised: list = [None]

    def run() -> None:
        try:
            run_parts(groups, places, threading.Event())
        except BaseException as e:  # noqa: BLE001 - looked at by the test
            raised[0] = e
    thread = threading.Thread(target=run)
    thread.start()
    return thread, raised


def test_every_place_is_taken_while_sessions_are_left_whichever_market_they_are_on():
    held, sizes = Held(), {"a": 2, "b": 2, "c": 1, "d": 5, "e": 0, "f": 2}
    thread, raised = in_background([[part(held, name, n)] for name, n in sizes.items()], 3)
    assert {name for name, _ in held.wait_for(3)} == {"a", "b"}                # the third place goes to the next market at once
    for left in range(sum(sizes.values()), 0, -1):
        running = held.wait_for(min(3, left))
        held.let_go(running[-1] if left % 2 else running[0])
    thread.join(LONG)
    assert not thread.is_alive() and raised == [None]


def test_a_part_that_fails_lets_those_begun_finish_and_begins_no_other():
    held, begun = Held(), []

    def failing(gate) -> None:                                         # it named two sessions
        with gate:
            held.session(("bad", 0))
        raise OSError("disk full")

    thread, raised = in_background([[part(held, "a", 2), (2, failing)], [(1, lambda gate: begun.append("c"))]], 2)
    assert {name for name, _ in held.wait_for(2)} == {"a", "bad"}
    held.let_go(("bad", 0))
    # The next place is the failed part's second one, and goes to `a` only once the failure is on record.
    for which in held.wait_for(2):
        assert which[0] == "a" and thread.is_alive()
        held.let_go(which)
    thread.join(LONG)
    assert not thread.is_alive() and isinstance(raised[0], OSError) and begun == []


# ---------- turns ----------

def test_set_ups_take_turns_and_each_goes_first_as_often():
    assert turns([4, 4], 0) == [0, 1, 1, 0, 0, 1, 1, 0] and turns([4, 4], 1) == [1, 0, 0, 1, 1, 0, 0, 1]
    assert turns([3, 1], 0) == [0, 1, 0, 0] and turns([], 2) == [] and turns([0, 2], 0) == [1, 1]
    for n in (2, 3, 5):
        order = [at for market in range(3) for at in turns([n] * n, market)]
        for at in range(n):                                        # over the run each stands equally early
            assert sum(i for i, x in enumerate(order) if x == at) == sum(range(len(order))) / n


@pytest.mark.parametrize("places", [1, 3])
def test_places_are_given_in_the_order_of_the_turns_whoever_is_ready_first(places):
    given, lock = [], threading.Lock()

    def sessions(name: str, n: int, ready_after: float):
        def run(gate) -> None:
            def one(_) -> None:
                with gate:
                    with lock:
                        given.append(name)
                    time.sleep(0.01)
            time.sleep(ready_after)
            with ThreadPoolExecutor(n) as pool:
                list(pool.map(one, range(n)))
        return n, run

    run_parts([[sessions("a1", 4, 0), sessions("b1", 4, 0.3)], [sessions("a2", 2, 0.3), sessions("b2", 2, 0)]], places, threading.Event())
    expected = ["a1", "b1", "b1", "a1"] * 2 + ["b2", "a2", "a2", "b2"]
    # a place is given in this order; with several, two sessions may write their names the other way round
    assert given == expected if places == 1 else all(given[:i].count(x) >= expected[:i - places + 1].count(x) for i in range(places, 13) for x in given)


def test_a_part_that_holds_fewer_sessions_than_it_named_or_more_keeps_nobody_waiting():
    given = []

    def holds(name: str, n: int):
        def run(gate) -> None:
            for _ in range(n):
                with gate:
                    given.append(name)
        return run

    thread, raised = in_background([[(3, holds("few", 1)), (3, holds("as named", 3))], [(1, holds("many", 3)), (0, holds("none", 0))]], 1)
    thread.join(LONG)
    assert not thread.is_alive() and raised == [None] and sorted(given) == ["as named"] * 3 + ["few"] + ["many"] * 3


# ---------- in the bench ----------

QUIET = {"model": MODEL, "say": lambda text: None, **SMALL}


def test_the_order_in_which_sessions_end_changes_no_result(tmp_path, monkeypatch):
    lock, now, most = threading.Lock(), [0], [0]

    def results(name: str, parallel: int, seed: int) -> str:
        draw, most[0] = Random(seed), 0

        def run_agent(inst, role, store, assignment, variant, *args, **kwargs):
            setup, market = inst.path.parts[-4:-2]
            with lock:
                now[0] += 1
                most[0] = max(most[0], now[0])
                seconds = draw.random() / 2
            time.sleep(seconds)
            with lock:
                now[0] -= 1
            return {"run": f"run-{variant}", "ended": "finished", "trials": sum(map(ord, setup + market + variant)), "turns": 3, "cost_usd": 0.5}

        monkeypatch.setattr(trial, "run_agent", run_agent)
        card = run_bench(tmp_path / name, [Setup("one", None), Setup("two", None)], runs=2, variants=["a", "b"], parallel=parallel, **QUIET)
        assert most[0] <= parallel and (most[0] > 1) == (parallel > 1)      # all at once only on a machine that is quick enough
        for key in ("started", "finished", "out"):
            del card["bench"][key]
        return re.sub(r"i-[0-9a-f]{8}", "i", json.dumps(card)).replace(str(tmp_path / name), "")

    assert results("one", 1, 0) == results("three", 3, 1) == results("eight", 8, 2)


def test_two_set_ups_meet_the_same_hours(tmp_path, monkeypatch):
    held = []

    def run_agent(inst, role, store, assignment, variant, *args, **kwargs):
        held.append(inst.path.parts[-4:-2])
        return {"run": f"run-{len(held)}", "ended": "finished", "trials": 1, "turns": 3, "cost_usd": 0.5}

    monkeypatch.setattr(trial, "run_agent", run_agent)
    run_bench(tmp_path / "out", [Setup("one", None), Setup("two", None)], runs=2, parallel=1, **QUIET)
    assert held == [("one", "planted"), ("two", "planted"), ("two", "planted"), ("one", "planted"),
                    ("two", "none"), ("one", "none"), ("one", "none"), ("two", "none")]


@needs_sandbox
def test_ctrl_c_with_sessions_on_two_markets_stops_them_and_keeps_what_had_ended(tmp_path):
    """The real launcher and processes: `quick` has ended on both markets when `stuck` is cut off on both at once."""
    quick = setup_folder(tmp_path, "quick", {"mode": "tools", "calls": [NOTHING]}, {})
    stuck = setup_folder(tmp_path, "stuck", {"mode": "tools", "calls": [NOTHING], "then": "hang"}, {})
    out = tmp_path / "out"

    def interrupt() -> None:
        until = time.monotonic() + 5 * LONG
        while time.monotonic() < until and not (
                len(list((out / "trials" / "stuck").glob("*/instances/*/reports/runs/*/transcript.jsonl"))) == 2
                and all((out / "trials" / "quick" / m / "report.txt").is_file() for m in ("planted", "none"))):
            time.sleep(0.1)
        time.sleep(1)
        os.kill(os.getpid(), SIGINT)                                   # as Ctrl-C does, while the main thread waits

    helper = threading.Thread(target=interrupt)
    helper.start()
    with pytest.raises(KeyboardInterrupt):
        run_bench(out, [read_setup(str(quick)), read_setup(str(stuck))], runs=1, parallel=3, **QUIET)
    helper.join()
    card = json.loads((out / bench.SCORECARD_JSON).read_text())
    assert card["missing"] == ["stuck on the market 'planted'", "stuck on the market 'none'"]
    assert card["bench"]["finished"] is None and "KeyboardInterrupt" in card["bench"]["stopped"]
    assert "INCOMPLETE" in (out / bench.SCORECARD_TEXT).read_text()
    assert [c["scored"] for c in card["cells"]["quick"].values()] == [1, 1] and card["cells"]["stuck"] == {}
    for market in ("planted", "none"):
        manifest = json.loads((out / "trials" / "stuck" / market / trial.MANIFEST).read_text())
        run, = manifest["runs"]
        assert run["ended"] == "error" and run["records"] and manifest["finished"]
        assert Ledger(Instance(run["instance"]).ledger_dir).read_run(run["run"])["status"] == "closed"
    for seen in observed(tmp_path / "stub-stuck"):
        with pytest.raises(ProcessLookupError):
            os.kill(seen["pid"], 0)
    assert not list((out / "setups").rglob(".env"))
