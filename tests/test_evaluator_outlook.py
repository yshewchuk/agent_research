"""The evaluator's gates 4 and 5 and the developer's outlook share one function.

The pinned reports were computed on the gates as they stood before that function was
factored out of them (engine/gates/core.py at the milestone-4-wiring branch's commit
e83b8c3). Every number, check and verdict must still come out the same, so that the
refactoring cannot have changed any verdict or random stream.
"""
import json
import math
from functools import lru_cache
from pathlib import Path

from engine.gates import Subject, cut_inputs, evaluate
from engine.gates.calibration import known_good
from engine.gates.market import Planted

PINNED = Path(__file__).parent / "pinned_evaluation_reports.json"
CONSTRAINTS = {"long_only": True, "allow_shorting": False, "allow_margin": False, "max_orders_per_week": 20}
FAST = {"stress": {"missed_order_seeds": 5, "resampling_samples": 200}, "evidence": {"samples": 500}}


@lru_cache(maxsize=None)
def market(strength: float):
    """Six years of a made-up market with a planted relationship, and a strategy that uses it."""
    return known_good(1512, seed=3, plant=Planted("SC", strength, 0.8))


def _evaluate(strength: float, holdout: int, *, release: bool, trials: int = 1, prior: int = 0) -> dict:
    inputs, subject = market(strength)
    subject = Subject(subject.make_source, subject.declared, trials=trials, prior_holdout_runs=prior)
    cap = len(inputs.market) - holdout
    evaluation = evaluate(subject, cut_inputs(inputs, cap), release_holdout=(lambda: inputs) if release else None,
                          settings=FAST, constraints=CONSTRAINTS, starting_cash=100_000, holdout_bars=holdout)
    return evaluation.as_dict()


CASES = {
    # every gate, the holdout included, with a trial count and an earlier holdout run
    "passed": lambda: _evaluate(0.5, 504, release=True, trials=7, prior=1),
    # parked with a short holdout: the search for the length that would be enough runs
    "insufficient_short_holdout": lambda: _evaluate(0.5, 60, release=False),
    # a weaker plant: the share falls short at the full holdout
    "insufficient_weak": lambda: _evaluate(0.25, 504, release=False),
    # a trial count high enough to stop it at the trial adjustment
    "rejected_at_trials": lambda: _evaluate(0.25, 504, release=False, trials=10**9),
}


def _same(expected, actual, path="report") -> list[str]:
    """Where two plain-data reports differ. Floats agree to 1e-12, relative; all else exactly."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or list(expected) != list(actual):
            return [f"{path}: keys {list(expected)} != {None if not isinstance(actual, dict) else list(actual)}"]
        return [d for k in expected for d in _same(expected[k], actual[k], f"{path}.{k}")]
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            return [f"{path}: {expected!r} != {actual!r}"]
        return [d for i, (a, b) in enumerate(zip(expected, actual)) for d in _same(a, b, f"{path}[{i}]")]
    if isinstance(expected, float) and isinstance(actual, float):
        return [] if math.isclose(expected, actual, rel_tol=1e-12, abs_tol=1e-15) else [f"{path}: {expected!r} != {actual!r}"]
    return [] if type(expected) is type(actual) and expected == actual else [f"{path}: {expected!r} != {actual!r}"]


def test_the_evaluation_reports_are_the_same_as_before_the_shared_function():
    pinned = json.loads(PINNED.read_text())
    assert list(pinned) == list(CASES)
    for name, case in CASES.items():
        report = json.loads(json.dumps(case()))
        differences = _same(pinned[name], report, name)
        assert not differences, "\n".join(differences[:20])
    verdicts = {name: report["verdict"] for name, report in pinned.items()}
    assert verdicts == {"passed": "passed", "insufficient_short_holdout": "insufficient_evidence",
                        "insufficient_weak": "insufficient_evidence", "rejected_at_trials": "rejected"}


if __name__ == "__main__":       # writes the pinned reports: run only on the code they pin
    PINNED.write_text(json.dumps({name: case() for name, case in CASES.items()}, indent=1, sort_keys=False) + "\n")
