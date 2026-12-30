"""The evaluator's gates 4 and 5 and the developer's outlook share one function.

The pinned reports were first computed on the gates as they stood before that function was
factored out of them (engine/gates/core.py at the milestone-4-wiring branch's commit
f49032a; first at e83b8c3, and recomputed when that branch changed the nearby-parameter
check). They were computed again when gate 4 became the screen, the evidence threshold
became 0.20 and families got a limit on tests: compared with the earlier reports, gates 1 to
3, every edge, t-statistic, share and holdout number came out the same, and only gate 4, the
evidence check's rule and the passes that follow from the new thresholds differed. Every
number, check and verdict must still come out the same, so that no change elsewhere can alter
a verdict or a random stream unnoticed. They are computed with half the edge carried into the
holdout (`edge_share` 0.5), the template's value when they were pinned. Only the buy-and-hold
statistics were updated when that comparison began reinvesting dividends. They are from when a strategy
stopped at the first gate it failed: `as_pinned` puts today's report, which goes on to the end, in that form.
"""
import json
import math
from functools import lru_cache
from pathlib import Path

import pytest

from engine.gates import Subject, cut_inputs, development_edge, evaluate, evidence, outlook, resolve_settings, stopping_at_the_first
from engine.gates.calibration import known_good
from engine.gates.market import Planted
from engine.sim.accounting import simulate

PINNED = Path(__file__).parent / "pinned_evaluation_reports.json"
CONSTRAINTS = {"long_only": True, "allow_shorting": False, "allow_margin": False, "max_orders_per_week": 20}
FAST = {"stress": {"missed_order_seeds": 5, "resampling_samples": 200}, "evidence": {"samples": 500, "edge_share": 0.5}}


@lru_cache(maxsize=None)
def market(strength: float):
    """Six years of a made-up market with a planted relationship, and a strategy that uses it."""
    return known_good(1512, seed=3, plant=Planted("SC", strength, 0.8))


def _evaluate(strength: float, holdout: int, *, release: bool, trials: int = 1, prior: int = 0,
              settings: dict | None = None) -> dict:
    inputs, subject = market(strength)
    subject = Subject(subject.make_source, subject.declared, trials=trials, prior_holdout_runs=prior)
    cap = len(inputs.market) - holdout
    evaluation = evaluate(subject, cut_inputs(inputs, cap), release_holdout=(lambda: inputs) if release else None,
                          settings=settings or FAST, constraints=CONSTRAINTS, starting_cash=100_000,
                          holdout_bars=holdout)
    return evaluation.as_dict()


HIGHER_THRESHOLD = {**FAST, "evidence": {**FAST["evidence"], "threshold": 0.7}}


CASES = {
    # every gate, the holdout included, with a trial count and an earlier holdout run
    "passed": lambda: _evaluate(0.5, 504, release=True, trials=7, prior=1),
    # parked with a short holdout: too few position changes expected
    "insufficient_short_holdout": lambda: _evaluate(0.5, 60, release=False),
    # a weaker plant at a higher evidence threshold: the share falls short at the full holdout, and
    # the search for the length that would be enough runs
    "insufficient_weak": lambda: _evaluate(0.25, 504, release=False, settings=HIGHER_THRESHOLD),
    # a plant too weak for the development t-statistic to reach the screen's level
    "rejected_at_screen": lambda: _evaluate(0.1, 504, release=False),
    # the family has used its three tests: parked, and the holdout is not run
    "no_tests_left": lambda: _evaluate(0.5, 504, release=True, prior=3),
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
        close = math.isclose(expected, actual, rel_tol=1e-12, abs_tol=1e-15)
        return [] if close else [f"{path}: {expected!r} != {actual!r}"]
    return [] if type(expected) is type(actual) and expected == actual else [f"{path}: {expected!r} != {actual!r}"]


THEN = ", and every parameter with neighbours has at least one the account permits"       # the end of the rule on neighbours


def as_pinned(report: dict, pinned: dict) -> dict:
    """The report in the form of the pinned ones: with the gates up to the first that failed and the verdict it gave, and
    from when the final test still passed or failed a strategy: each check of its strength with whether it clears its
    bar as its answer, and the gate's numbers of then."""
    assert report["stopped"] is None                          # a field of today's report
    report = {k: v for k, v in report.items() if k != "stopped"}
    nearby = report["gates"][2]["checks"][-2]
    assert nearby["name"] == "nearby_parameters"
    nearby["rule"] += THEN
    if report["verdict"] != "tested":
        verdict, failure = stopping_at_the_first({"report": report})
        return {**report, "verdict": verdict, "failure": failure, "gates": report["gates"][:len(pinned["gates"])]}
    last = report["gates"][-1]
    clear = [c["numbers"].pop("clears_bar", c["passed"]) for c in last["checks"]]
    assert last["passed"] and last["numbers"]["clears_bar"] == all(clear)
    checks = [dict(c, passed=ok) for c, ok in zip(last["checks"], clear)]
    then = {**last, "checks": checks, "numbers": {k: last["numbers"][k] for k in pinned["gates"][-1]["numbers"]}}
    return {**report, "verdict": "passed" if all(clear) else "rejected", "gates": [*report["gates"][:-1], then]}


def _assert_same(expected, actual, path):
    differences = _same(expected, actual, path)
    assert not differences, "\n".join(differences[:20])


def test_the_evaluation_reports_are_the_same_as_before_the_shared_function():
    pinned = json.loads(PINNED.read_text())
    assert list(pinned) == list(CASES)
    for name, case in CASES.items():
        report = json.loads(json.dumps(case()))
        # Leave the pinned reports untouched. Remove only the new cost figures, then
        # compare every old field including the cost checks, verdict and holdout.
        costs = report["gates"][2]["checks"][0]
        assert costs["name"] == "costs"
        numbers = costs["numbers"]
        edges = numbers.pop("annual_edge_at_cost_multiple")
        assert list(edges) == ["0", "1", "2"]
        assert [edges["1"], edges["2"]] == [row["annual_edge"] for row in numbers["runs"][:2]]
        numbers.pop("breaks_even_at_cost_multiple")
        assert numbers.pop("break_even_note")
        assert report["verdict"] == ("tested" if name == "passed" else "holdout_not_released") and report["failure"] is None
        differences = _same(pinned[name], as_pinned(report, pinned[name]), name)
        assert not differences, "\n".join(differences[:20])
    verdicts = {name: report["verdict"] for name, report in pinned.items()}
    assert verdicts == {"passed": "passed", "insufficient_short_holdout": "insufficient_evidence",
                        "insufficient_weak": "insufficient_evidence", "rejected_at_screen": "rejected",
                        "no_tests_left": "insufficient_evidence"}
    assert pinned["rejected_at_screen"]["failure"] == {"gate": "screen", "checks": ["edge_t"]}
    assert pinned["no_tests_left"]["failure"] == {"gate": "holdout", "checks": ["tests_left"]}
    assert not pinned["no_tests_left"]["holdout_released"]


def test_the_screen_ignores_the_trial_count():
    one, many = _evaluate(0.1, 504, release=False), _evaluate(0.1, 504, release=False, trials=10**9)
    assert many["gates"][3]["numbers"] == {"trials": 10**9} and one["gates"][3]["numbers"] == {"trials": 1}
    many["gates"][3]["numbers"]["trials"] = 1
    _assert_same(one, many, "report")
    strong = _evaluate(0.5, 504, release=False, trials=10**9)
    assert strong["verdict"] == "holdout_not_released"


@pytest.mark.parametrize("name, strength, holdout, prior", [
    ("passed", 0.5, 504, 1), ("insufficient_short_holdout", 0.5, 60, 0), ("rejected_at_screen", 0.1, 504, 0),
    ("no_tests_left", 0.5, 504, 3),
])
def test_the_shared_function_gives_the_gates_numbers(name, strength, holdout, prior):
    pinned = json.loads(PINNED.read_text())[name]
    gates = {g["name"]: g for g in pinned["gates"]}
    inputs, subject = market(strength)
    development = cut_inputs(inputs, len(inputs.market) - holdout)
    run = simulate(development, subject.make_source(subject.declared, development.market), starting_cash=100_000,
                   max_orders_per_week=CONSTRAINTS["max_orders_per_week"])
    found = json.loads(json.dumps(outlook(run, development, starting_cash=100_000,
                                          prior_holdout_runs=prior, holdout_bars=holdout,
                                          settings=resolve_settings(FAST))))
    audit = gates["audit"]["numbers"]
    _assert_same(audit["edge"], {k: found["edge"][k] for k in audit["edge"]}, "edge")
    _assert_same(audit["holding_period_bars"], found["edge"]["holding_period_bars"], "holding_period_bars")
    _assert_same(audit["average_weights"], found["edge"]["fair_benchmark_weights"], "fair_benchmark_weights")
    (t4,) = gates["screen"]["checks"]
    _assert_same({"passed": t4["passed"], **t4["numbers"]}, found["screen"], "screen")
    if "evidence" in gates:
        for check in gates["evidence"]["checks"]:
            _assert_same({"passed": check["passed"], **check["numbers"]}, found["evidence"][check["name"]],
                         check["name"])
    expected = {"passed": "holdout", "insufficient_short_holdout": "insufficient_evidence",
                "rejected_at_screen": "rejected_at_screen", "no_tests_left": "no_tests_left"}[name]
    assert found["expected"] == expected
    assert found["family_tests"] == {"used": prior, "limit": 3, "left": 3 - prior}
    if name == "no_tests_left":
        (check,) = gates["holdout"]["checks"]
        assert check["numbers"] == found["family_tests"]
    assert outlook(run, development, starting_cash=100_000, prior_holdout_runs=prior,
                   holdout_bars=None, settings=resolve_settings(FAST))["evidence"] is None


@pytest.mark.parametrize("name, strength, holdout", [("insufficient_short_holdout", 0.5, 60),
                                                     ("insufficient_weak", 0.25, 504)])
def test_the_quick_search_for_the_backtest_changes_only_the_length_needed(name, strength, holdout):
    pinned = json.loads(PINNED.read_text())[name]
    shows, changes = next(g for g in pinned["gates"] if g["name"] == "evidence")["checks"]
    inputs, subject = market(strength)
    development = cut_inputs(inputs, len(inputs.market) - holdout)
    run = simulate(development, subject.make_source(subject.declared, development.market), starting_cash=100_000,
                   max_orders_per_week=CONSTRAINTS["max_orders_per_week"])
    for samples in (500, 2000):
        settings = resolve_settings({**FAST, "evidence": {"samples": samples, "threshold": 0.7, "edge_share": 0.5}})
        edge = development_edge(run, development, starting_cash=100_000, settings=settings).edge
        full = evidence(edge, run, holdout, 0, settings)
        quick = evidence(edge, run, holdout, 0, settings, quick_search=True)
        assert quick["position_changes"] == full["position_changes"]
        _assert_same({"passed": changes["passed"], **changes["numbers"]}, quick["position_changes"],
                     "position_changes")
        exact = full["edge_shows"].pop("holdout_bars_needed")
        approximate = quick["edge_shows"].pop("holdout_bars_needed")
        assert quick["edge_shows"] == full["edge_shows"]
        assert exact > holdout and approximate > holdout
        assert abs(approximate - exact) <= exact // 10, (exact, approximate)
        if samples == 500 and name == "insufficient_weak":        # pinned at the same threshold
            assert exact == shows["numbers"]["holdout_bars_needed"]


if __name__ == "__main__":       # writes the pinned reports: run only on the code they pin
    PINNED.write_text(json.dumps({name: case() for name, case in CASES.items()}, indent=1, sort_keys=False) + "\n")
