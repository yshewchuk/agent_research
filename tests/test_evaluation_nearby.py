"""The nearby-parameter stress check: a value the account does not permit is not a neighbour.

Made-up data only: the planted market and the known-good rule of the calibration set, with
the exposure parameter set close to full investment.
"""
from functools import lru_cache

import numpy as np

from engine.gates import NOT_RELEASED, Subject, cut_inputs, evaluate, read, render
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
    assert "not allowed (no_margin), left out" in render(evaluation)


def test_a_neighbour_that_fails_for_another_reason_still_counts_against_the_strategy():
    evaluation = run(subject(0.95, fail_at=0.95 * 0.9))
    check = nearby(evaluation)
    (row,) = [r for r in check["numbers"]["neighbours"] if r["parameter"] == "weight" and r["value"] == 0.95 * 0.9]
    assert row["permitted"] is True and "RuntimeError" in row["error"] and row["positive_required"]
    assert check["passed"] is False
    # a weakness, and no fault: the strategy's own settings do not raise
    assert evaluation.verdict == NOT_RELEASED and [w["check"] for w in evaluation.weaknesses] == ["nearby_parameters"]


def test_a_parameter_without_a_value_the_account_allows_is_listed_and_is_no_weakness():
    evaluation = run(subject(0.8, breach_elsewhere=True))
    check = nearby(evaluation)
    weights = [r for r in check["numbers"]["neighbours"] if r["parameter"] == "weight"]
    assert len(weights) == 4 and not any(r["permitted"] for r in weights)
    assert check["numbers"]["parameters_without_permitted_neighbour"] == ["weight"]
    assert check["passed"] is True and not evaluation.weaknesses and "note" not in check["numbers"]
    assert "weight: not varied, no nearby value is allowed" in render(evaluation)


def test_where_no_parameter_can_be_varied_the_check_says_so_and_is_no_weakness():
    sub = subject(0.8, breach_elsewhere=True)
    evaluation = run(Subject(lambda params, market: sub.make_source({"lookback": 3, **params}, market), {"weight": 0.8}))
    check = nearby(evaluation)
    assert check["passed"] is True and not evaluation.weaknesses
    assert check["numbers"]["tried"] == check["numbers"]["not_permitted"] == 4 and check["numbers"]["median_annual_edge"] is None
    assert "no parameter can be varied, so nothing was checked" in render(evaluation)


def test_a_neighbour_that_holds_a_fund_outside_the_signals_is_left_out_and_the_strategy_itself_is_not_blamed():
    inputs, _ = market()
    sub = subject(0.8)
    elsewhere = next(f for f in inputs.tradeable if f != "SC")

    class Strays:
        def __init__(self, source):
            self.source = source

        def decide(self, bar, holdings):
            found = self.source.decide(bar, holdings)
            return {elsewhere: 0.5} if found else found

    def make(params, mkt):
        source = sub.make_source(params, mkt)
        return Strays(source) if params["weight"] > 0.85 else source

    evaluation = run(Subject(make, sub.declared, allowed_funds=frozenset({"SC"})))
    rows = [r for r in nearby(evaluation)["numbers"]["neighbours"] if not r["permitted"]]
    assert [r["breach"]["rule"] for r in rows] == ["fund_not_named_by_signals"] * 2
    assert evaluation.verdict == NOT_RELEASED and not evaluation.weaknesses
    # at its own settings the same is a fault
    evaluation = run(Subject(lambda params, mkt: Strays(sub.make_source(params, mkt)), sub.declared, allowed_funds=frozenset({"SC"})))
    assert evaluation.verdict == "rejected" and evaluation.failure["checks"] == ["account_rules", "funds_named_by_signals"]


def older(evaluation) -> dict:
    """The evaluation as an engine before 30 December 2026 recorded it: a parameter without an allowed value failed the check,
    and the gates after it were not run."""
    report = evaluation.as_dict()
    report["gates"] = report["gates"][:3]
    check = report["gates"][2]["checks"][4]
    assert check["name"] == "nearby_parameters"
    check["passed"] = False
    return {"verdict": "rejected", "failure_category": "stress", "report": {**report, "verdict": "rejected"}}


def test_an_older_record_that_failed_only_for_a_parameter_without_an_allowed_value_has_no_weakness():
    found = read(older(run(subject(0.8, breach_elsewhere=True))))
    assert not (found.faults or found.weaknesses or found.stopped) and found.missing == ("screen", "evidence")
    # with a neighbour that did badly as well, the weakness stands
    record = older(run(subject(0.8, breach_elsewhere=True)))
    rows = record["report"]["gates"][2]["checks"][4]["numbers"]["neighbours"]
    bad = next(r for r in rows if r["permitted"])
    bad.update(annual_edge=-0.01, positive_required=True)
    assert [w["check"] for w in read(record).weaknesses] == ["nearby_parameters"]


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
