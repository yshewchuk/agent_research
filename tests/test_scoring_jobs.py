"""The developer bench scores strategies in processes of their own, several at a time, while sessions run
(engine/agents/scoring_jobs.py). Here: an evaluation gives the same result however its stress replays are
run, the limit holds, and a job that crashes or is stopped costs no more than it should. That a real scoring
job gives the same row as scoring in this process is checked in tests/test_developer_bench.py.
"""
import dataclasses
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from engine.agents import AgentError, bench, scoring_jobs
from engine.agents.scoring_jobs import Places, ScoringJobFailed, ScoringJobs, forked
from engine.config import Instance
from engine.gates import FALLING, LOWER_RISK, RETURN, STEADY, Subject, cut_inputs, evaluate
from tests.study_lower_risk import simulated as by_risk
from tests.study_strategy_jobs import FUNDS, simulated
from tests.test_evaluation_nearby import market as nearby_market, subject as nearby_subject
from tests.test_evaluator_outlook import _same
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
    twice or run side by side (commit a212f3e). The return claim is in pinned_evaluation_reports.json."""
    made = {"lower risk": by_risk("sized", 1), "steady": simulated("leans", 2), "falling": timed_account()}
    return {name: whole(judged((*m, {**FAST, **FUNDS}), release=True)) for name, m in made.items()}


def test_evaluations_of_the_other_claims_are_what_they_were():
    pinned = json.loads(PINNED.read_text())
    found = pins()
    assert {name: e["report"]["verdict"] for name, e in pinned.items()} == dict.fromkeys(found, "passed")
    for name in found:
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
