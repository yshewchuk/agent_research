"""Strategy text run in the locked-down child, one bar at a time.

The sandboxed source must give a strategy exactly the view the in-process source gives it, and
nothing more: no later bar in any form, no memory from one simulation to the next, and a clean
error and nothing left behind when the strategy hangs, crashes or answers out of form. These
tests need x86_64 Linux with Landlock and seccomp; elsewhere they are skipped.
"""
import os
import signal
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine import runner as runner_module
from engine.runner import Limits, Runner, RunnerConfig, StrategyError
from engine.runnercheck import STRATEGY_BARS, STRATEGY_PROBES, run_strategy_probe
from engine.sandbox import lockdown
from engine.sim.accounting import RuleBreach, build_inputs, simulate
from engine.sim.benchmarks import benchmark_report
from engine.sim.constraints import check_constraints
from engine.sim.decisions import Holdings, InProcessSource, trusted_factory
from engine.sim.declared import DeclarationError, read_declarations
from engine.sim.sandboxed import interpret, sandbox_factory
from engine.sim.walkforward import nearby_parameters, walk_forward
from tests.synth import day_labels, dividends_frame, splits_frame

SUPPORT = lockdown.support()
needs_sandbox = pytest.mark.skipif(
    not SUPPORT["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(SUPPORT["missing"]))


@pytest.fixture
def runner(tmp_path):
    return Runner(RunnerConfig(jobs_dir=tmp_path / "jobs", limits=Limits(decision_seconds=10, simulation_seconds=60)))


def left_behind(folder: Path) -> list:
    """Job directories, and processes whose command line names one, under `folder`."""
    mark, found = str(folder).encode(), []
    for pid in os.listdir("/proc"):
        if pid.isdigit():
            try:
                if mark in open(f"/proc/{pid}/cmdline", "rb").read():
                    found.append(pid)
            except OSError:
                pass
    jobs = folder / "jobs"
    return found + (sorted(p.name for p in jobs.iterdir()) if jobs.is_dir() else [])


# ---------- made-up markets with splits, dividends and missing bars ----------

def random_market(seed: int, n: int = 160, calendar: bool = True):
    """Four funds. BBB has a two-for-one split, CCC starts late and misses days, AAA and CCC pay
    dividends (one of them on a day CCC has no bar), DDD is a reference series that is not
    traded. Returns (inputs, a signal with one value per bar)."""
    rng = np.random.default_rng(seed)
    days = day_labels(n, calendar)
    split_at = int(rng.integers(n // 3, 2 * n // 3))
    rows = []
    for name, start in (("AAA", 40.0), ("BBB", 80.0), ("CCC", 15.0), ("DDD", 100.0)):
        close = start * np.exp(np.cumsum(rng.normal(0.0003, 0.015, n)))
        if name == "BBB":
            close[split_at:] /= 2
        opens = close * np.exp(rng.normal(0, 0.004, n))
        for i, day in enumerate(days):
            if name == "CCC" and (i < 25 or rng.random() < 0.1):
                continue
            rows.append({"ticker": name, "date": day, "open": opens[i], "high": max(opens[i], close[i]) * 1.003,
                         "low": min(opens[i], close[i]) * 0.997, "close": close[i],
                         "volume": float(rng.integers(1e5, 1e6)), "vwap": (opens[i] + close[i]) / 2})
    bars = pd.DataFrame(rows)
    missing_ccc = sorted(set(days[25:]) - set(bars.loc[bars.ticker == "CCC", "date"]))
    dividends = dividends_frame([("AAA", days[n // 4], 0.35), ("AAA", days[3 * n // 4], 0.4),
                                 ("CCC", missing_ccc[len(missing_ccc) // 2], 0.2)])
    splits = splits_frame([("BBB", days[split_at], 1, 2)])
    inputs = build_inputs(bars, splits, dividends, tradeable=["AAA", "BBB", "CCC"],
                          costs={"spread_bps": 3, "slippage_bps": 1, "commission_per_order": 1.0,
                                 "spread_bps_by_fund": {"CCC": 12}},
                          cash_returns=np.abs(rng.normal(0.0001, 0.00005, n)),
                          store_kind="real" if calendar else "disguised")
    signal = rng.normal(0, 1, n)
    signal[:7] = np.nan
    return inputs, signal


STRATEGY = '''PARAMS = {"window": 10, "cap": 0.8, "every": 2}
SIGNALS = ["sig-0001"]
calls = 0

def decide(data, state, params):
    global calls
    calls += 1
    signal = state.signal("sig-0001")
    assert signal.equals(data.signal("sig-0001")) and signal.index.equals(data.days)
    if len(data.days) <= params["window"] or calls % params["every"]:
        return None
    closes = data.frame("close", bars=params["window"] + 1)
    momentum = (closes.iloc[-1] / closes.iloc[0] - 1)[list(state.shares)].dropna()
    trend = ta.zscore(data.series("DDD"), params["window"]).iloc[-1]
    held = [fund for fund, shares in state.shares.items() if shares > 0]
    if np.isfinite(signal.iloc[-1]) and signal.iloc[-1] > 0 and trend > -1:
        picks = momentum[momentum > 0].index.tolist()
        if picks:
            return {fund: params["cap"] / len(picks) for fund in picks}
    if held and max(state.weights.values()) > 0.4 and state.cash < state.equity:
        return {fund: 0.25 for fund in held}
    return {}
'''


def same_runs(a, b) -> None:
    assert a.fills == b.fills and a.unfilled == b.unfilled
    for field in ("cash", "equity", "dividends", "interest"):
        pd.testing.assert_series_equal(getattr(a, field), getattr(b, field), check_exact=True)
    pd.testing.assert_frame_equal(a.shares, b.shares, check_exact=True)
    pd.testing.assert_frame_equal(a.weights, b.weights, check_exact=True)


@needs_sandbox
@pytest.mark.parametrize("seed,calendar", [(1, True), (2, False), (3, True), (4, False)])
def test_the_sandboxed_and_in_process_sources_agree_exactly(runner, seed, calendar):
    inputs, signal = random_market(seed, calendar=calendar)
    signals = {"sig-0001": signal}
    make_sandboxed, declared = sandbox_factory(runner, STRATEGY, inputs.market, signals)
    make_trusted, same = trusted_factory(inputs.market, STRATEGY, signals)
    assert declared == same == {"window": 10, "cap": 0.8, "every": 2}
    for params in ({}, {"window": 5, "every": 1}):
        for start in (0, 37):
            runs = []
            for make in (make_sandboxed, make_trusted):
                source = make({**declared, **params})
                try:
                    runs.append(simulate(inputs, source, starting_cash=25_000, start=start))
                finally:
                    getattr(source, "close", lambda: None)()
            assert len(runs[0].fills) > 5
            same_runs(*runs)
    assert left_behind(runner.config.jobs_dir.parent) == []


@needs_sandbox
def test_walk_forward_nearby_values_and_benchmarks_agree_and_each_simulation_starts_fresh(runner):
    inputs, signal = random_market(5)
    signals = {"sig-0001": signal}
    sandboxed = sandbox_factory(runner, STRATEGY, inputs.market, signals)
    trusted = trusted_factory(inputs.market, STRATEGY, signals)
    options = dict(starting_cash=10_000, train_bars=60, test_bars=30, gap=3, grid={"every": [1, 2, 3]})
    a = walk_forward(inputs, *sandboxed, parallel=4, **options)
    b = walk_forward(inputs, *trusted, **options)
    assert [blk.params for blk in a.blocks] == [blk.params for blk in b.blocks]
    assert [blk.train_sharpe for blk in a.blocks] == [blk.train_sharpe for blk in b.blocks]
    for x, y in zip(a.blocks, b.blocks):
        same_runs(x.run, y.run)
    assert a.stats == b.stats and (a.simulations, a.grid_points_tried) == (b.simulations, b.grid_points_tried)
    # `calls` is a global of the strategy: were it carried from one simulation to the next, the
    # days it trades on would shift and the runs above would differ from fresh in-process ones
    near_a = nearby_parameters(inputs, *sandboxed, starting_cash=10_000, parallel=3)
    near_b = nearby_parameters(inputs, *trusted, starting_cash=10_000)
    assert near_a.rows == near_b.rows and near_a.simulations == 8
    source = sandboxed[0](sandboxed[1])
    try:
        report = benchmark_report(inputs, source, benchmark_fund="AAA", starting_cash=10_000)
    finally:
        source.close()
    assert report == benchmark_report(inputs, InProcessSource(inputs.market, STRATEGY, signals), benchmark_fund="AAA",
                                      starting_cash=10_000)
    assert left_behind(runner.config.jobs_dir.parent) == []


# ---------- nothing later ----------

@needs_sandbox
@pytest.mark.parametrize("probe", [p for p in STRATEGY_PROBES if not p.refusals], ids=lambda p: p.name)
def test_a_strategy_that_looks_for_a_later_bar_finds_nothing(runner, probe, tmp_path):
    result = run_strategy_probe(runner, probe, tmp_path / "secret")
    assert result["blocked"], result


@needs_sandbox
@pytest.mark.parametrize("probe", [p for p in STRATEGY_PROBES if p.name in ("strategy_later_bar_through_data",
                                                                            "strategy_later_bar_through_objects")],
                         ids=lambda p: p.name)
def test_the_searches_for_a_later_bar_do_find_the_marker_once_it_is_the_current_bar(runner, probe, tmp_path):
    """The control: with the marker moved onto the last bar the probe decides on, the same
    search finds it, so finding nothing above means something."""
    result = run_strategy_probe(runner, probe, tmp_path / "secret", marker_bar=STRATEGY_BARS - 2)
    assert not result["blocked"] and result["how"] == "THE ATTEMPT SUCCEEDED", result


@needs_sandbox
@pytest.mark.parametrize("probe", [p for p in STRATEGY_PROBES if p.refusals], ids=lambda p: p.name)
def test_a_strategy_cannot_reach_files_or_the_network(runner, probe, tmp_path):
    secret = tmp_path / "secret"
    secret.write_text("planted")
    os.chmod(tmp_path, 0o777)
    os.chmod(secret, 0o666)
    result = run_strategy_probe(runner, probe, secret)
    assert result["blocked"], result
    assert sorted(p.name for p in tmp_path.iterdir()) == ["jobs", "secret"] or not (tmp_path / "jobs").exists()


def test_the_in_process_source_gives_nothing_later_either():
    """The same interface checks as the probe, on InProcessSource."""
    inputs, signal = random_market(6, n=60)
    seen = []

    def decide(data, state, params):
        now = len(data.days)
        seen.append(now)
        assert len(data._m.keys) == now and all(len(a) == now for a in data._m.arrays.values())
        assert len(data.signal("s")) == now == len(state.signal("s"))
        with pytest.raises(ValueError):
            data.price("AAA", back=-1)
        with pytest.raises(IndexError):
            data._m.view(now)

    simulate(inputs, InProcessSource(inputs.market, decide, {"s": signal}), starting_cash=1000)
    assert seen == list(range(1, 61))


# ---------- what the trusted side reads from the text ----------

def test_declarations_are_read_without_running_the_text():
    params, signals = read_declarations('PARAMS = {"n": 20, "w": -0.5}\nSIGNALS = ["sig-0002", "sig-0010"]\n'
                                        'raise SystemExit("never run")\ndef decide(data, state, params):\n    pass\n')
    assert params == {"n": 20, "w": -0.5} and signals == ["sig-0002", "sig-0010"]
    assert read_declarations("PARAMS = {}\ndef decide(data, state, params):\n    pass\n") == ({}, [])
    for text, problem in (
            ("def decide(d, s, p):\n    pass\n", "PARAMS = {...}"),
            ("PARAMS = {}\n", "define decide"),
            ("PARAMS = dict(n=1)\ndef decide(d, s, p):\n    pass\n", "written out"),
            ("PARAMS = {'n': 2 * 3}\ndef decide(d, s, p):\n    pass\n", "numbers"),
            ("PARAMS = {'n': True}\ndef decide(d, s, p):\n    pass\n", "numbers"),
            ("PARAMS = {'n': 1e999}\ndef decide(d, s, p):\n    pass\n", "finite"),
            ("PARAMS = {'n': " + "9" * 401 + "}\ndef decide(d, s, p):\n    pass\n", "finite"),
            ("PARAMS = {'n': -" + "9" * 401 + "}\ndef decide(d, s, p):\n    pass\n", "finite"),
            ("PARAMS = {}\nPARAMS = {'n': 1}\ndef decide(d, s, p):\n    pass\n", "more than once"),
            ("PARAMS = {'n': 1, 'n': 2}\ndef decide(d, s, p):\n    pass\n", "twice"),
            ("PARAMS = {}\nSIGNALS = ['other']\ndef decide(d, s, p):\n    pass\n", "sig-0001"),
            ("PARAMS = {}\nSIGNALS = 'sig-0001'\ndef decide(d, s, p):\n    pass\n", "list"),
            ("PARAMS = {\ndef decide(d, s, p):\n    pass\n", "does not parse")):
        with pytest.raises(DeclarationError, match=problem):
            read_declarations(text)


def test_replies_are_turned_into_the_decisions_the_account_judges_the_same_way():
    assert interpret(3, {"d": None}, 2) is None
    assert interpret(3, {"d": [["AAA", 0.5], ["BBB", 1]]}, 2) == {"AAA": 0.5, "BBB": 1}
    with pytest.raises(RuleBreach, match="decision"):
        interpret(3, {"bad": "list"}, 2)
    with pytest.raises(StrategyError, match="ZeroDivisionError: boom"):
        interpret(3, {"e": {"type": "ZeroDivisionError", "message": "boom", "line": 4}}, 2)
    for bad in ({"e": None}, {"e": [1]}, {}, {"d": None, "x": 1}, {"d": "AAA"}, {"d": [["AAA"]]}, {"d": [["AAA", 0.1], ["AAA", 0.2]]},
                {"d": [[1, 0.5]]}, {"d": [["AAA", [1]]]}, {"d": [["A" * 300, 0.5]]}, {"d": [["AAA", "0.5"]]}):
        with pytest.raises(StrategyError) as e:
            interpret(3, bad, 2)
        assert e.value.error["type"] == "BadOutput"
    # weights and names that are not finite numbers and funds reach the account, which refuses
    # them with the rule it applies in process
    inputs, _ = random_market(7, n=60)
    for reply, rule in (({"d": [["AAA", "nan"]]}, "finite_weight"), ({"d": [["AAA", True]]}, "finite_weight"),
                        ({"d": [["AAA", {"type": "str"}]]}, "finite_weight"),
                        ({"d": [[{"repr": "1"}, 0.5]]}, "unknown_fund"), ({"d": [["ZZZ", 0.5]]}, "unknown_fund"),
                        ({"d": [["DDD", 0.5]]}, "tradeable"), ({"d": [["AAA", -0.1]]}, "long_only"),
                        ({"d": [["AAA", 0.6], ["BBB", 0.6]]}, "no_margin")):
        class Replying:
            def decide(self, bar, holdings, reply=reply):
                return interpret(bar, reply, 4)
        with pytest.raises(RuleBreach) as e:
            simulate(inputs, Replying(), starting_cash=1000)
        assert e.value.rule == rule and e.value.bar == 0


@needs_sandbox
def test_rule_breaches_are_the_same_as_in_process(runner):
    inputs, signal = random_market(8, n=60)
    for body, rule in (("return {'AAA': float('nan')}", "finite_weight"), ("return {'ZZZ': 0.5}", "unknown_fund"),
                       ("return {3: 0.5}", "unknown_fund"), ("return {'DDD': 0.5}", "tradeable"),
                       ("return {'AAA': 0.7, 'BBB': 0.7}", "no_margin"), ("return [('AAA', 1)]", "decision"),
                       ("return {'AAA': 'half'}", "finite_weight")):
        text = f"PARAMS = {{}}\ndef decide(data, state, params):\n    {body}\n"
        details = []
        for source in (sandbox_factory(runner, text, inputs.market)[0]({}), InProcessSource(inputs.market, text)):
            result = check_constraints(inputs, source, {"max_orders_per_week": 20}, starting_cash=1000)
            getattr(source, "close", lambda: None)()
            assert not result.permitted and result.rule == rule and result.bar == 0
            details.append(result.detail)
        assert details[0] == details[1]
    assert left_behind(runner.config.jobs_dir.parent) == []


# ---------- time limits ----------

BUSY = ("import time\ndef busy(seconds):\n    end = time.process_time() + seconds\n"
        "    while time.process_time() < end:\n        pass\n")
ONE_BAR = "the strategy took more than 0.5 seconds to decide on one bar and was stopped"
AGAIN = "processor time: the machine may have been busy, and the same call can be tried again"
TOO_SLOW = {       # code, its limits, and the words
    "computes too long on a bar": (BUSY + "def decide(data, state, params):\n    busy(60)\n", (0.5, 60), ONE_BAR),
    "computes in other threads": (      # hashing lets them run side by side; the one that has to answer only waits
        "import hashlib, threading\ndef work():\n    while True:\n        hashlib.sha256(bytes(1 << 20)).digest()\n"
        "def decide(data, state, params):\n    threads = [threading.Thread(target=work) for _ in range(3)]\n"
        "    [t.start() for t in threads]\n    threads[0].join()\n", (0.5, 60), ONE_BAR),
    "computes a little on every bar": (
        BUSY + "def decide(data, state, params):\n    busy(0.05)\n", (0.5, 1.2),
        "the strategy ran past the time limit of 1.2 seconds for one simulation and was stopped"),
    "sleeps on a bar": ("import time\ndef decide(data, state, params):\n    time.sleep(60)\n", (0.5, 60),
                        "the strategy gave no answer for one bar in 2 seconds and was stopped. It had used only 0."),
    "sleeps a little on every bar": (
        "import time\ndef decide(data, state, params):\n    time.sleep(0.2)\n", (0.5, 0.75),
        "one simulation was not done after 3 seconds and was stopped. The strategy had used only "),
}


@needs_sandbox
@pytest.mark.parametrize("name", list(TOO_SLOW))
def test_a_strategy_is_stopped_for_what_it_computes_and_much_later_by_the_clock(tmp_path, monkeypatch, name):
    code, (decision, simulation), words = TOO_SLOW[name]
    if "sleeps" in name:
        monkeypatch.setattr(runner_module, "CLOCK_TIMES", 4)          # 2 seconds for a bar
    runner = Runner(RunnerConfig(jobs_dir=tmp_path / "jobs", limits=Limits(decision_seconds=decision, simulation_seconds=simulation)))
    inputs, _ = random_market(9, n=60)
    with pytest.raises(StrategyError) as e:
        simulate(inputs, sandbox_factory(runner, "PARAMS = {}\n" + code, inputs.market)[0]({}), starting_cash=1000)
    error = e.value.error
    assert error["type"] == "TimeLimit" and error["line"] is None and error["message"].startswith(words), error
    assert len(error["message"]) <= 300 and error["message"].endswith(AGAIN if "sleeps" in name else "was stopped")
    assert left_behind(tmp_path) == []


@needs_sandbox
def test_a_strategy_that_the_machine_holds_for_longer_than_its_limit_finishes(tmp_path):
    runner = Runner(RunnerConfig(jobs_dir=tmp_path / "jobs", limits=Limits(decision_seconds=0.5, simulation_seconds=1)))
    inputs, _ = random_market(9, n=60)
    holdings = Holdings({"AAA": 0}, 1.0, 1.0, {"AAA": 0.0})
    with sandbox_factory(runner, "PARAMS = {}\ndef decide(data, state, params):\n    return {}\n", inputs.market)[0]({}) as source:
        assert source.decide(4, holdings) == {}
        child = source._process.proc.pid
        os.kill(child, signal.SIGSTOP)
        go_on, held = threading.Timer(1.5, os.kill, (child, signal.SIGCONT)), time.monotonic()
        go_on.start()
        assert source.decide(5, holdings) == {} and time.monotonic() - held > 1.4      # past both limits by the clock
        go_on.join()
        assert source.decide(6, holdings) == {}


@needs_sandbox
def test_a_look_at_the_whole_simulation_does_not_begin_the_count_for_the_bar(runner):
    inputs, _ = random_market(9, n=60)
    holdings = Holdings({"AAA": 0}, 1.0, 1.0, {"AAA": 0.0})
    with sandbox_factory(runner, "PARAMS = {}\ndef decide(data, state, params):\n    return {}\n", inputs.market)[0]({}) as source:
        assert source.decide(4, holdings) == {}
        process, counted_from = source._process, []
        wait = process._wait
        process._wait = lambda *given: (counted_from.append(process._bar_used), wait(*given))
        process._look_at, process._bar_used = 0.0, -1000.0              # a look is due, and the bar before took long
        assert source.decide(5, holdings) == {}
        assert process._look_at > 0 and counted_from[0] is None         # it looked, and the wait begins the count


# ---------- failures ----------

FAILURES = {
    "hangs on a bar": ("import time\ndef decide(data, state, params):\n    if len(data.days) > 3:\n"
                       "        while True:\n            pass\n", "TimeLimit"),
    "hangs before the first bar": ("while True:\n    pass\ndef decide(data, state, params):\n    return None\n",
                                   "TimeLimit"),
    "raises": ("def decide(data, state, params):\n    return 1 / 0\n", "ZeroDivisionError"),
    "exits": ("import os\ndef decide(data, state, params):\n    os._exit(3)\n", "Exited"),
    "kills itself": ("import os, signal\ndef decide(data, state, params):\n    os.kill(os.getpid(), signal.SIGKILL)\n",
                     "Killed"),
    "runs out of memory": ("def decide(data, state, params):\n    x = bytearray(4 << 30)\n", "MemoryError"),
    "writes garbage on its reply pipe": (
        "import os\ndef decide(data, state, params):\n"
        "    for fd in range(3, 30):\n        try:\n            os.write(fd, b'\\xff' * 8)\n        except OSError:\n"
        "            pass\n    while True:\n        pass\n", "BadOutput"),
    "writes a reply that is not JSON": (
        "import os, struct\ndef decide(data, state, params):\n"
        "    for fd in range(3, 30):\n        try:\n            os.write(fd, struct.pack('>I', 3) + b'{{{')\n"
        "        except OSError:\n            pass\n    while True:\n        pass\n", "BadOutput"),
    "writes a reply with NaN in it": (
        "import os, struct\ndef decide(data, state, params):\n    body = b'{\"d\": [[\"AAA\", NaN]]}'\n"
        "    for fd in range(3, 30):\n        try:\n            os.write(fd, struct.pack('>I', len(body)) + body)\n"
        "        except OSError:\n            pass\n    while True:\n        pass\n", "BadOutput"),
    "closes its pipes": ("import os\ndef decide(data, state, params):\n    os.closerange(0, 100)\n"
                         "    while True:\n        pass\n", "BadOutput"),
}


@needs_sandbox
@pytest.mark.parametrize("name", list(FAILURES))
def test_a_failing_strategy_gives_a_clean_error_and_leaves_nothing_behind(tmp_path, name):
    code, kind = FAILURES[name]
    runner = Runner(RunnerConfig(jobs_dir=tmp_path / "jobs", limits=Limits(decision_seconds=1.5, simulation_seconds=4,
                                                                           memory_mb=512)))
    inputs, _ = random_market(9, n=60)
    source = sandbox_factory(runner, "PARAMS = {}\n" + code, inputs.market)[0]({})
    with pytest.raises(StrategyError) as e:
        simulate(inputs, source, starting_cash=1000)
    assert e.value.error["type"] == kind, e.value.error
    assert set(e.value.error) == {"type", "message", "line"} and len(e.value.error["message"]) <= 300
    assert left_behind(tmp_path) == []
    with pytest.raises(StrategyError, match="stopped"):
        source.decide(0, Holdings({"AAA": 0, "BBB": 0, "CCC": 0}, 1000.0, 1000.0, {"AAA": 0.0, "BBB": 0.0, "CCC": 0.0}))


@needs_sandbox
def test_sources_refuse_bars_out_of_order_and_parameters_not_declared(runner):
    inputs, _ = random_market(10, n=60)
    make, declared = sandbox_factory(runner, "PARAMS = {'a': 1}\ndef decide(data, state, params):\n    return None\n",
                                     inputs.market)
    with pytest.raises(ValueError, match="undeclared"):
        make({"b": 2})
    with pytest.raises(ValueError, match="finite"):
        make({"a": float("nan")})
    with pytest.raises(ValueError, match="declares the signals"):
        sandbox_factory(runner, "PARAMS = {}\nSIGNALS = ['sig-0001']\ndef decide(data, state, params):\n    pass\n",
                        inputs.market)
    source = make(declared)
    holdings = Holdings({"AAA": 0}, 1.0, 1.0, {"AAA": 0.0})
    assert source.decide(4, holdings) is None and source.decide(5, holdings) is None
    with pytest.raises(ValueError, match="consecutive"):
        source.decide(7, holdings)
    assert left_behind(runner.config.jobs_dir.parent) == []
