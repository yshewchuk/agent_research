"""The nearby-parameter stress check: a value the account does not permit is not a neighbour.

Made-up data only: the planted market and the known-good rule of the calibration set, with
the exposure parameter set close to full investment.
"""
from functools import lru_cache

import numpy as np

from engine.gates import Subject, cut_inputs, evaluate, render
from engine.gates.calibration import Context, TargetSource, _hold, _mean
from engine.gates.market import Planted, synthetic_market

CONSTRAINTS = {"long_only": True, "allow_shorting": False, "allow_margin": False, "max_orders_per_week": 20}
FAST = {"stress": {"missed_order_seeds": 5, "resampling_samples": 200}, "evidence": {"samples": 500}}
HOLDOUT = 504


@lru_cache(maxsize=None)
def market():
    m = synthetic_market(1512, seed=3, planted=Planted("SC", 0.5, 0.8))
    return m.inputs(), Context.of(m.inputs(), m.reference)


class Failing:
    """A source that raises an ordinary error part way through."""

    def __init__(self, source):
        self.source = source

    def decide(self, bar, holdings):
        if bar == 300:
            raise RuntimeError("the strategy failed")
        return self.source.decide(bar, holdings)


def subject(weight, *, breach_elsewhere=False, fail_at=None) -> Subject:
    """The known-good rule (hold SC while REF's short mean is above its 250-bar mean) with
    parameters lookback and weight. With breach_elsewhere, any weight but the declared one asks
    for 150% of the account. With fail_at, that weight raises an error during the run."""
    inputs, ctx = market()
    index = ctx.funds.index("SC")

    def make(params, mkt):
        w = params["weight"]
        if breach_elsewhere and w != weight:
            w = 1.5
        signal = _mean(ctx.reference, int(params["lookback"])) - _mean(ctx.reference, 250)
        source = TargetSource(_hold(ctx, index, signal, w)[:len(mkt)], ctx.funds)
        return Failing(source) if fail_at is not None and np.isclose(params["weight"], fail_at) else source

    return Subject(make, {"lookback": 3, "weight": weight})


def nearby(evaluation) -> dict:
    stress = next(g for g in evaluation.gates if g["name"] == "stress")
    return next(c for c in stress["checks"] if c["name"] == "nearby_parameters")


def run(sub):
    inputs, _ = market()
    return evaluate(sub, cut_inputs(inputs, len(inputs.market) - HOLDOUT), release_holdout=None, settings=FAST,
                    constraints=CONSTRAINTS, starting_cash=100_000, holdout_bars=HOLDOUT)


def test_a_weight_near_full_investment_is_judged_on_the_neighbours_the_account_permits():
    evaluation = run(subject(0.95))
    check = nearby(evaluation)
    rows = {(r["parameter"], r["value"]): r for r in check["numbers"]["neighbours"]}
    for value in (0.95 * 1.1, 0.95 * 1.2):
        row = rows[("weight", value)]
        assert row["permitted"] is False and row["breach"]["rule"] == "no_margin" and "annual_edge" not in row
    kept = [r for r in check["numbers"]["neighbours"] if r["permitted"]]
    assert all(r["annual_edge"] > 0 for r in kept) and len(kept) == 4
    assert check["numbers"]["tried"] == 6 and check["numbers"]["not_permitted"] == 2
    assert check["numbers"]["parameters_without_permitted_neighbour"] == []
    assert check["numbers"]["median_annual_edge"] == float(np.median([r["annual_edge"] for r in kept]))
    assert check["passed"] is True, render(evaluation)
    assert "not permitted by the account (no_margin), left out" in render(evaluation)


def test_a_neighbour_that_fails_for_another_reason_still_counts_against_the_strategy():
    evaluation = run(subject(0.95, fail_at=0.95 * 0.9))
    check = nearby(evaluation)
    (row,) = [r for r in check["numbers"]["neighbours"] if r["parameter"] == "weight" and r["value"] == 0.95 * 0.9]
    assert row["permitted"] is True and "RuntimeError" in row["error"] and row["positive_required"]
    assert check["passed"] is False
    assert evaluation.verdict == "rejected" and evaluation.failure == {"gate": "stress", "checks": ["nearby_parameters"]}


def test_a_parameter_whose_every_neighbour_breaches_fails_the_check():
    # breaching wherever a parameter moves would otherwise empty the check, like the
    # exact-parameter flaw with a breach in place of noise
    evaluation = run(subject(0.8, breach_elsewhere=True))
    check = nearby(evaluation)
    weights = [r for r in check["numbers"]["neighbours"] if r["parameter"] == "weight"]
    assert len(weights) == 4 and not any(r["permitted"] for r in weights)
    assert check["numbers"]["parameters_without_permitted_neighbour"] == ["weight"]
    assert check["passed"] is False


def test_small_integers_take_whole_steps_and_fractional_zero_is_listed():
    original = subject(0.8)
    params = {**original.declared, "lots": 2, "offset": 0, "count": 1, "threshold": 0.0}

    def make(chosen, market):
        # One weak whole-number neighbour is allowed, but must count in the median.
        if chosen["lots"] == 1:
            chosen = dict(chosen, weight=0.0)
        return original.make_source(chosen, market)

    evaluation = run(Subject(make, params))
    check = nearby(evaluation)
    numbers = check["numbers"]
    rows = numbers["neighbours"]
    whole = [(r["parameter"], r["value"]) for r in rows if r.get("whole_number_step")]
    assert whole == [("lots", 1), ("lots", 3), ("offset", -1), ("offset", 1), ("count", 0), ("count", 2)]
    assert all(not r["steps"] and not r["positive_required"] for r in rows if r.get("whole_number_step"))
    assert numbers["parameters_not_checked"] == ["threshold"]
    assert numbers["median_annual_edge"] == np.median([r["annual_edge"] for r in rows])
    assert check["passed"] and "lots=1 (whole-number step)" in render(evaluation)
    assert "parameters_not_checked=[threshold]" in render(evaluation)
