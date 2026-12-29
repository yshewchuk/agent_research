"""The developer bench scores strategies in processes of their own, several at a time, while sessions run
(engine/agents/scoring_jobs.py). Here: an evaluation gives the same result however its stress replays are
run, the limit holds, and a job that crashes or is stopped costs no more than it should. That a real scoring
job gives the same row as scoring in this process is checked in tests/test_developer_bench.py.
"""
import dataclasses
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from engine.agents import AgentError, bench, developer_scoring, scoring_jobs
from engine.agents.developer_market import market_plan
from engine.agents.scoring_jobs import Places, ScoringJobFailed, ScoringJobs, forked
from engine.config import Instance
from engine.gates import FALLING, LOWER_RISK, RETURN, STEADY, Subject, cut_inputs, evaluate
from engine.instance import init_instance
from tests.agentkit import MODEL
from tests.study_lower_risk import simulated as by_risk
from tests.study_strategy_jobs import FUNDS, simulated
from tests.test_evaluation_nearby import market as nearby_market, subject as nearby_subject
from tests.test_evaluator_outlook import _same, as_pinned
from tests.test_strategy_jobs import timed_account

FAST = {"stress": {"missed_order_seeds": 4, "resampling_samples": 100}, "evidence": {"samples": 300}}
PINNED = Path(__file__).parent / "pinned_claim_reports.json"


# ---------- evaluations: the same result, however the replays are run ----------

def nearby(*args, **kwargs):
    inputs, _ = nearby_market()
    return nearby_subject(*args, **kwargs), inputs, len(inputs.market) - 504, SHORT


def straying():
    """A strategy that holds a fund outside its allowed ones, but only when a parameter is moved."""
    subject, inputs, cap, settings = nearby(0.8)

    def make(params, market):
        source = subject.make_source(params, market)

        class Stray:
            def decide(self, bar, holdings):
                return {"BD": 0.5} if bar == 300 + round(100 * params["weight"]) else source.decide(bar, holdings)
        return source if params == subject.declared else Stray()
    return Subject(make, subject.declared, allowed_funds=frozenset({"SC"})), inputs, cap, settings


def early(made, cap=1200, **changes):
    """The strategy judged on its first `cap` bars, which is quicker."""
    subject, inputs, _ = made
    return dataclasses.replace(subject, **changes), inputs, cap, {**SHORT, **FUNDS}


SHORT = {**FAST, "stress": {"missed_order_seeds": 2, "resampling_samples": 100, "nearby_steps": [0.1]}}
# made-up strategies of every claim, with some whose replays fail, breach a rule or note something down
STRATEGIES = {
    "return": (RETURN, lambda: nearby(0.95)),
    "return, a neighbour raises": (RETURN, lambda: nearby(0.95, fail_at=0.95 * 0.9)),
    "return, every neighbour breaches": (RETURN, lambda: nearby(0.8, breach_elsewhere=True)),
    "return, a neighbour holds another fund": (RETURN, straying),
    "lower risk": (LOWER_RISK, lambda: early(by_risk("sized", 1))),
    "lower risk, maximum risk declared": (LOWER_RISK, lambda: early(by_risk("sized", 1), max_risk=0.10)),
    "steady": (STEADY, lambda: early(simulated("leans", 2))),
    "falling": (FALLING, lambda: early(timed_account(), 300 + 380 * 6)),
}


def judged(made, release=False, **how):
    subject, inputs, cap, settings = made
    return evaluate(subject, cut_inputs(inputs, cap), release_holdout=(lambda: inputs) if release else None,
                    settings=settings, starting_cash=100_000, holdout_bars=len(inputs.market) - cap,
                    benchmark_fund="STOCKS" if "STOCKS" in inputs.tradeable else None,
                    constraints={"long_only": True, "allow_shorting": False, "allow_margin": False,
                                 "max_orders_per_week": 20}, **how)


def whole(evaluation) -> dict:
    """Everything an evaluation holds, as plain data."""
    return json.loads(json.dumps({"report": evaluation.as_dict(), "figures": evaluation.figures,
                                  "maximum_risk": evaluation.maximum_risk, "plain_rule": evaluation.plain_rule}))


def pins() -> dict:
    """What tests/pinned_claim_reports.json holds: evaluations by the engine as it was before a replay was used
    twice or run side by side (commit a212f3e), with the slack that the limits on return of the lower-risk claim have had
    since. The return claim is in pinned_evaluation_reports.json."""
    made = {"lower risk": by_risk("sized", 1), "steady": simulated("leans", 2), "falling": timed_account()}
    return {name: whole(judged((*m, {**FAST, **FUNDS}), release=True)) for name, m in made.items()}


def test_evaluations_of_the_other_claims_are_what_they_were():
    pinned = json.loads(PINNED.read_text())
    found = pins()
    assert {name: e["report"]["verdict"] for name, e in pinned.items()} == dict.fromkeys(found, "passed")
    for name in found:
        assert found[name]["report"]["verdict"] == "tested"
        found[name]["report"] = as_pinned(found[name]["report"], pinned[name]["report"])
        differences = _same(pinned[name], found[name], name)
        assert not differences, "\n".join(differences[:20])


def decisions(evaluation) -> tuple:
    checks = [{c["name"]: c["passed"] for c in g["checks"] if c["passed"] is not None} for g in evaluation.gates]
    return evaluation.verdict, evaluation.failure, evaluation.measured_from, checks


@pytest.mark.parametrize("name", STRATEGIES)
def test_replays_side_by_side_change_nothing_in_an_evaluation(tmp_path, name):
    claim, make = STRATEGIES[name]
    made = make()
    assert made[0].claim == claim
    alone = judged(made, for_report=False)
    together = judged(made, for_report=False,
                      side_by_side=lambda function, items: forked(function, items, Places(tmp_path, 2)))
    assert whole(together) == whole(alone)                      # to the last digit
    # what was left out of both decides nothing
    assert decisions(judged(made)) == decisions(alone)


def test_an_evaluation_that_may_release_the_holdout_keeps_its_report():
    with pytest.raises(ValueError, match="whole report"):
        judged(nearby(0.95), release=True, for_report=False)


# ---------- the limit ----------

def test_no_more_replays_run_at_once_than_there_are_places(tmp_path):
    places = Places(tmp_path, 2)

    def spell(item):
        started = time.monotonic()
        time.sleep(0.2)
        return item, started, time.monotonic()

    spells = forked(spell, list(range(6)), places)
    assert [item for item, _, _ in spells] == list(range(6))
    at_once = [sum(a <= started < b for _, a, b in spells) for _, started, _ in spells]
    assert max(at_once) == 2
    # a place somebody else holds is waited for, and all are free again at the end
    held = places.take(), places.take()
    assert places.try_take() is None
    threading.Timer(0.2, os.close, [held[0]]).start()
    assert forked(lambda item: item + 1, [1], places) == [2]
    os.close(held[1])
    assert None not in (places.try_take(), places.try_take())


def test_a_replay_that_dies_fails_the_job_and_gives_its_place_back(tmp_path):
    places = Places(tmp_path, 1)
    with pytest.raises(ScoringJobFailed, match="status -9"):
        forked(lambda item: os.kill(os.getpid(), signal.SIGKILL), [1, 2], places)
    with pytest.raises(LookupError, match="its own error"):                    # any other error is the function's own
        forked(lambda item: {}["its own error"], [1], places)
    os.close(places.take())


@pytest.mark.parametrize("call, said", [("fork", "starting a replay's process failed"), ("open", "taking a place failed")])
def test_what_the_machine_refuses_is_no_verdict_on_the_strategy(tmp_path, monkeypatch, call, said):
    def refused(*_args, **_kwargs):
        raise OSError(12, "Cannot allocate memory")

    places = Places(tmp_path, 1)
    with monkeypatch.context() as broken:
        broken.setattr(os, call, refused)
        with pytest.raises(ScoringJobFailed, match=said):
            forked(lambda item: item, [1], places)
    with pytest.raises(OSError, match="its own"):                     # an error of the replay itself stays what it is
        forked(lambda item: refused_by_its_own_code(), [1], places)
    assert forked(lambda item: item, [1], places) == [1]              # and the place is free again


def refused_by_its_own_code():
    raise OSError("its own")


# ---------- the jobs of a bench ----------

@pytest.fixture
def command(tmp_path, monkeypatch):
    """Put a small script in place of the scoring process."""
    def put(text: str) -> None:
        script = tmp_path / "job.py"
        script.write_text("import json, os, signal, sys, time\nrequest = json.load(sys.stdin)\n" + text)
        monkeypatch.setattr(scoring_jobs, "COMMAND", (sys.executable, str(script)))
    return put


@pytest.fixture
def jobs():
    made = ScoringJobs(2)
    yield made
    made.stop()


def test_a_job_is_asked_through_its_standard_input_and_answers_with_a_row(tmp_path, command, jobs):
    command("json.dump({'row': [sys.argv[1:], request]}, sys.stdout)")
    rows = jobs.score(SimpleNamespace(path=tmp_path / "eval"), ["str-0001", "str-0002"], "private/answers.yaml")
    assert [argv for argv, _ in rows] == [[], []]                                 # no answers path for others to see
    assert [r["strategy"] for _, r in rows] == ["str-0001", "str-0002"] and rows[0][1]["answers"] == "private/answers.yaml"
    assert len({r["work"] for _, r in rows}) == 2 and all(r["work"] != r["instance"] for _, r in rows)
    command("json.dump({'problem': 'ValueError: no'}, sys.stdout)")
    with pytest.raises(ScoringJobFailed, match="^ValueError: no$"):
        jobs.score(SimpleNamespace(path=tmp_path / "eval"), ["str-0001"], "a")
    command("print('out of memory', file=sys.stderr, flush=True); os.kill(os.getpid(), 9)")
    with pytest.raises(ScoringJobFailed, match=r"ended early \(status -9\): out of memory"):
        jobs.score(SimpleNamespace(path=tmp_path / "eval"), ["str-0001"], "a")


def test_a_job_that_fails_costs_only_its_session(tmp_path, command, jobs, monkeypatch):
    command("os.kill(os.getpid(), 9) if request['strategy'] == 'bad' else json.dump({'row': "
            "{'score': 0.5, 'claim': 'return', 'gates_passed': True}}, sys.stdout)")
    monkeypatch.setattr(developer_scoring, "load_developer_answers", lambda path: ({"situation": "tradable"}, tmp_path))
    monkeypatch.setattr(developer_scoring, "_ledger_dir_for_entry", lambda entry: entry["run"])
    monkeypatch.setattr(developer_scoring, "_scoring_copy", lambda inst, ledger, target: SimpleNamespace(
        path=target, ledger_dir=ledger))
    monkeypatch.setattr(developer_scoring, "Ledger", lambda run: SimpleNamespace(
        strategies=lambda: [{"strategy_id": run, "run": run}], declines=list))
    runs = [{"label": str(i), "run": run, "ended": "finished", "instance": "-"} for i, run in enumerate(["bad", "good"])]
    cell = developer_scoring.score_developer_trial({"runs": runs}, None, "answers.yaml", jobs=jobs)
    bad, good = cell["runs"]
    assert not bad["scored"] and "ended early (status -9)" in bad["scoring_problem"]
    assert good["scored"] and good["score"] == 0.5 and "scoring_problem" not in good and cell["scored"] == 1


@pytest.mark.parametrize("stubborn", [False, True])
def test_stopping_ends_every_job_and_waits_for_it(tmp_path, command, jobs, monkeypatch, stubborn):
    monkeypatch.setattr(scoring_jobs, "STOP_SECONDS", 0.5 if stubborn else 30.0)
    command(f"""
def end(signum, frame):
    open({str(tmp_path)!r} + '/told-' + request['strategy'], 'w')
    if not {stubborn}:
        sys.exit(1)
signal.signal(signal.SIGTERM, end)
open({str(tmp_path)!r} + '/pid-' + request['strategy'], 'w').write(str(os.getpid()) + ' ')
while True:
    time.sleep(0.05)
""")
    jobs.later(jobs.score, SimpleNamespace(path=tmp_path / "eval"), ["a", "b", "c"], "answers")      # two places: the third waits
    until = time.monotonic() + 30
    while len(pids := [f.read_text() for f in tmp_path.glob("pid-*")]) < 2 or not all(p.endswith(" ") for p in pids):
        assert time.monotonic() < until
        time.sleep(0.05)
    assert jobs.waiting() == 1
    jobs.stop()
    assert jobs.waiting() == 0 and len(list(tmp_path.glob("told-*"))) == 2 and len(list(tmp_path.glob("pid-*"))) == 2
    for pid in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid), 0)
    with pytest.raises(KeyboardInterrupt):
        jobs.check()


# ---------- the bench: sessions do not wait for scoring ----------

@pytest.fixture
def five_markets(monkeypatch):
    """A bench of five made-up markets without contents. Returns their names."""
    plan = market_plan(0, 1)

    def build(out, seed, *args, **kwargs):
        return {name: {"instance": Instance(init_instance(out / "markets" / name, "calibration")),
                       "answers": out / "private" / name / "answers.yaml", "plain": None, "planted": [],
                       "situation": situation, "sub_variant": situation, "seed": key, "native_claim": RETURN}
                for name, situation, key in plan}
    monkeypatch.setattr(bench, "build_markets", build)
    return [name for name, _, _ in plan]


def cell_of(name: str) -> dict:
    situation = {n: s for n, s, _ in market_plan(0, 1)}[name]
    row = {"label": "01", "run": "r-1", "ended": "finished", "scored": True, "situation": situation, "action": "declined",
           "score": 0.0, "claims": [], "gates_passed": None, "trials": 1, "refused_calls": 0, "turns": 1, "cost_usd": 0.1,
           "strategies": [], "declines": [{"decline_id": "dc-0001"}]}
    return {"situation": situation, "sub_variant": situation, "started": 1, "finished": 1, "scored": 1, "runs": [row]}


MANIFEST = {"runs": [{"label": "01", "run": "r-1", "ended": "finished", "instance": "-", "summary": {}}]}


def test_the_next_sessions_start_while_a_market_is_scored_and_the_scorecard_keeps_its_order(
        tmp_path, monkeypatch, five_markets):
    begun = {name: threading.Event() for name in five_markets}
    running = []

    def trial(source, target, *args, **kwargs):
        assert not running, "two markets had sessions at the same time"
        running.append(target)
        begun[Path(target).name].set()
        running.clear()
        return MANIFEST

    def score(manifest, inst, answers, *, jobs):
        name = inst.path.name
        if name == five_markets[0]:                # it ends only once the last market's sessions have started
            assert begun[five_markets[-1]].wait(30)
        return cell_of(name)

    monkeypatch.setattr(bench, "run_trial", trial)
    monkeypatch.setattr(bench, "score_developer_trial", score)
    card = bench.run_bench(tmp_path / "out", [], suite="developer", markets=1, runs=1, parallel=1, model=MODEL, say=lambda text: None)
    assert list(card["cells"]["templates"]) == five_markets and card["missing"] == []
    assert card["cells"]["templates"][five_markets[0]]["report"].endswith(f"trials/templates/{five_markets[0]}/report.txt")


def test_ctrl_c_stops_the_scoring_too_and_keeps_what_had_been_scored(tmp_path, monkeypatch, five_markets, command):
    command(f"open({str(tmp_path / 'pid')!r}, 'w').write(str(os.getpid()) + ' '); time.sleep(600)")
    pid, first, said = tmp_path / "pid", threading.Event(), []

    def trial(source, target, *args, **kwargs):
        if Path(target).name == five_markets[2]:
            until = time.monotonic() + 30
            while not (first.is_set() and pid.exists() and pid.read_text().endswith(" ")):
                assert time.monotonic() < until
                time.sleep(0.05)
            raise KeyboardInterrupt
        return MANIFEST

    def score(manifest, inst, answers, *, jobs):
        if inst.path.name == five_markets[0]:
            first.set()
            return cell_of(inst.path.name)
        return jobs.score(inst, ["str-0001"], answers)

    monkeypatch.setattr(bench, "run_trial", trial)
    monkeypatch.setattr(bench, "score_developer_trial", score)
    with pytest.raises(KeyboardInterrupt):
        bench.run_bench(tmp_path / "out", [], suite="developer", markets=1, runs=1, parallel=1, model=MODEL, say=said.append)
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid.read_text()), 0)
    card = json.loads((tmp_path / "out" / "scorecard.json").read_text())
    assert list(card["cells"]["templates"]) == five_markets[:1] and "KeyboardInterrupt" in card["bench"]["stopped"]
    assert card["missing"] == [f"templates on the market '{name}'" for name in five_markets[1:]]
    assert "the scoring of 1 market(s) was stopped with it" in said


@pytest.mark.parametrize("limit", [0, True, 1.5])
def test_a_limit_must_be_a_whole_number_above_zero(tmp_path, limit):
    with pytest.raises(AgentError, match="--score-parallel must be at least 1"):
        bench.run_bench(tmp_path / "out", [], suite="developer", score_parallel=limit)
    assert not (tmp_path / "out").exists()
