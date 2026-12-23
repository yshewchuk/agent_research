"""The outlook at the end of run_research_backtest's reply: how the evaluator will measure the
strategy at gates 4 and 5, and whether its family has a test left, worked out from the run's
own data.

Everything here runs on the trusted side, from the full-period simulation the backtest has
already made with the declared values, which starts on the strategy's first measured bar
(engine/sim/measured.py), as the evaluator's does. It runs no strategy code, so it counts no trial, and it
reads nothing after the run's cap: the edge comes from the run's own inputs, and the holdout's
length from the store's calendar (`engine.evaluation.holdout_span`), never from its prices.

The numbers come from the evaluator's own code: the settings from the instance's
config/evaluation.yaml through `evaluation_config`, the edge, the screen, the evidence check and
the family's tests from `engine.gates.outlook` (which the gates call), and the earlier holdout
runs as `prior_holdout_runs` counts them. No trial count enters. The screen and the evidence check
are those of the claim the backtest was asked for (engine/gates/claims.py); `figures` puts both
claims' figures side by side whichever it is. A part that cannot be worked
out is given as {"unavailable": reason}; the outlook never makes a backtest fail.
"""
from __future__ import annotations

from ..config import ConfigError
from ..evaluation import EVALUATION_FILE, EvaluationError, evaluation_config, holdout_span, prior_holdout_runs
from ..gates.claims import (LOWER_RISK, RETURN, SEARCH_PRECISION, SEARCH_SAMPLES, compare, figures,
                            lower_risk_evidence, rules)
from ..gates.outlook import (INSUFFICIENT_EVIDENCE, NO_TESTS_LEFT, QUICK_SEARCH, REJECTED_AT_SCREEN, TO_HOLDOUT,
                             development_edge, evidence, expected_result, family_tests, holdout_bar,
                             position_changes, screen)
from ..ledger import LedgerError
from ..runs import RunContext
from ..sim.accounting import Inputs, Simulation
from ..storage import open_storage
from .strategies import code_checksum

NOTE = ("How the evaluator will measure this strategy at its screen and evidence check, and whether its family has a "
        "test left, worked out by the evaluator's own code from this run's data alone, for the full period at the "
        "declared values, from the first measured day (measured_from). Nothing after the run's last day is read, and "
        "the outlook counts no trial.")
ASSUMES = ("This assumes the strategy also passes the account, audit and stress checks, which the outlook does not "
           "run, and that no other strategy sharing a signal with it uses a test before it is evaluated.")
NO_T = ("the edge has no t-statistic: the run is shorter than two blocks or its edge does not vary (a strategy that "
        "never trades has none), and a rule that needs one fails")


FIGURES = ("The strategy beside the fixed mix at its own average weights, on both counts: what it earns (yearly_return, and "
           "annual_edge with its t-statistic) and what it loses. downside_swings is the yearly size of the falling days, "
           "worst_fall the deepest fall from a peak, worst_months the average of the worst 5% of 21-bar months, "
           "return_may_be_given_up is the yearly return the smaller swings are worth, with return counting for more than "
           "risk, to set beside the difference in yearly_return and its 90% range. "
           "over_holding_less is the yearly return beyond that of holding less of the mix at the same volatility. "
           "Only the claim's own figures are judged. Choose the claim from what the strategy is for, not from these.")


def _reason(exc: Exception, ctx: RunContext, otherwise: str) -> str:
    """One line for an error: the message of one of the evaluator's own checks, without the
    instance's paths, or `otherwise` with the error's type for anything else."""
    if isinstance(exc, (EvaluationError, ConfigError, LedgerError)):
        text = " ".join(str(exc).split())
        text = text.replace(str(ctx.inst.config_dir / EVALUATION_FILE), "the evaluator's settings")
        return text.replace(str(ctx.inst.path), "the instance")[:300]
    return f"{otherwise} ({type(exc).__name__})"


def backtest_outlook(ctx: RunContext, run: Simulation, inputs: Inputs, local: dict, *, code: str, declared: dict,
                     ids: list[str], claim: str = RETURN) -> dict:
    """The outlook for the backtest's full-period run `run` on `inputs`. Never raises."""
    try:
        return _outlook(ctx, run, inputs, local, code=code, declared=declared, ids=ids, claim=claim)
    except Exception as exc:  # noqa: BLE001 - the outlook must never make a backtest fail
        return {"note": NOTE, "unavailable": _reason(exc, ctx, "the outlook could not be worked out")}


def _outlook(ctx, run, inputs, local, *, code, declared, ids, claim) -> dict:
    if not (ctx.inst.config_dir / EVALUATION_FILE).is_file():
        return {"note": NOTE, "unavailable": "the evaluator's settings file is missing, so its thresholds are not "
                                             "known"}
    try:
        settings, last_setting, _raw = evaluation_config(ctx.inst)
    except ConfigError as exc:
        return {"note": NOTE, "unavailable": _reason(exc, ctx, "the evaluator's settings could not be read")}

    dev = development_edge(run, inputs, starting_cash=local["starting_cash"], settings=settings)
    edge = {**dev.edge.numbers(), "holding_period_bars": dev.holding_period, "fair_benchmark_weights": dev.weights}
    if edge["t"] is None:
        edge["t_unavailable"] = NO_T

    comparison = compare(run, dev.mix, dev.block, settings)
    if claim == LOWER_RISK:
        gate4, shown4 = _lower_risk_screen(comparison, settings)
    else:
        gate4 = screen(dev.edge, settings)
        shown4 = {"level": gate4["level"], "t": gate4["t"], "passes": gate4["passed"]}
        if gate4["t"] is None:
            shown4["t_unavailable"] = NO_T

    checksum = code_checksum(code, declared, ids)
    prior = prior_holdout_runs(ctx.ledger, {"signals": ids, "checksum": checksum})
    tests = family_tests(prior, settings)
    gate5, shown = _evidence(ctx, run, inputs, dev, settings, last_setting, prior=prior,
                             lower_risk=comparison if claim == LOWER_RISK else None)
    expected = _expected(gate4, gate5, shown, tests)
    if ctx.ledger.holdout_release(checksum) is not None:
        # the evaluator refuses a strategy whose holdout was used, before any gate
        expected = {"unavailable": "this exact strategy (the same code, parameters and signals) has had its holdout "
                                   "run already, so the evaluator will not evaluate it again"}
    return {"note": NOTE, "claim": claim, "figures": {**figures(comparison, dev.block), "note": FIGURES},
            "edge": edge, "screen": shown4, "evidence": shown,
            "family_tests": {"used": tests["used"], "limit": tests["limit"], "left": tests["left"],
                             "holdout_bar_next_test": shown.get("holdout_bar")},
            "expected_result": expected}


def _lower_risk_screen(comparison, settings) -> tuple[dict, dict]:
    """Gate 4 for the lower-risk claim: the gate's result, and each of its rules for the reply."""
    found = rules(comparison, settings["lower_risk"]["min_t"], settings)
    passed = all(rule["passed"] for rule in found.values())
    shown = {"passes": passed, "t": comparison.numbers["downside_t"], "level": settings["lower_risk"]["min_t"],
             "rules": found}
    return {"passed": passed, "t": shown["t"], "level": shown["level"], "rules": found}, shown


def _evidence(ctx, run, inputs, dev, settings, last_setting, *, prior, lower_risk=None) -> tuple[dict | None, dict]:
    ev = settings["evidence"]
    try:
        _last, holdout_bars = holdout_span(ctx.inst, open_storage(ctx.inst), ctx.store, ctx.cap, last_setting,
                                           inputs.market)
    except Exception as exc:  # noqa: BLE001
        return None, {"unavailable": "the holdout's length cannot be counted: "
                                     + _reason(exc, ctx, "the store's calendar could not be read")}
    if holdout_bars < 2:
        return None, {"unavailable": f"the holdout after this run's last day has {holdout_bars} bar(s), and the "
                                     "evaluator needs at least 2"}
    if lower_risk is not None:
        return _lower_risk_evidence(lower_risk, run, holdout_bars, prior, settings)
    gate5 = evidence(dev.edge, run, holdout_bars, prior, settings, quick_search=True)
    shows, changes = gate5["edge_shows"], gate5["position_changes"]
    return gate5, {
        "holdout_bars": holdout_bars, "prior_holdout_runs": prior,
        "holdout_runs_including_this": shows["holdout_runs_including_this"], "holdout_bar": shows["bar"],
        "edge_share": ev["edge_share"], "share": shows["share"], "threshold": ev["threshold"],
        "edge_shows": shows["passed"], "holdout_bars_needed": shows["holdout_bars_needed"],
        "searched_up_to_bars": shows["searched_up_to_bars"],
        "holdout_bars_needed_is": (f"approximate: searched with {min(shows['samples'], QUICK_SEARCH['samples'])} "
                                   f"resamples to within {1 / QUICK_SEARCH['precision']:.0%}; the evaluator searches "
                                   f"with {shows['samples']} to within 1%"),
        "samples": shows["samples"],
        "block_bars": shows["block_bars"],
        "expected_position_changes": changes["expected"], "min_position_changes": ev["min_position_changes"],
        "development_fill_rate": changes["development_rate"],
        "holdout_bars_needed_for_position_changes": changes["holdout_bars_needed"],
        "enough_position_changes": changes["passed"],
    }


def _lower_risk_evidence(comparison, run, holdout_bars, prior, settings) -> tuple[dict, dict]:
    ev = settings["evidence"]
    bar, k = holdout_bar(prior, settings)
    shows = lower_risk_evidence(comparison, holdout_bars, bar, settings)
    changes = position_changes(run, holdout_bars, settings)
    return {"claim_shows": shows, "position_changes": changes}, {
        "holdout_bars": holdout_bars, "prior_holdout_runs": prior, "holdout_runs_including_this": k, "holdout_bar": bar,
        "reduction_share": settings["lower_risk"]["reduction_share"], "share": shows["share"],
        "threshold": ev["threshold"], "claim_shows": shows["passed"], "holdout_bars_needed": shows["holdout_bars_needed"],
        "searched_up_to_bars": shows["searched_up_to_bars"],
        "holdout_bars_needed_is": (f"approximate: searched with {min(shows['samples'], SEARCH_SAMPLES)} resamples to "
                                   f"within {1 / SEARCH_PRECISION:.0%}"),
        "samples": shows["samples"], "block_bars": shows["block_bars"],
        "expected_position_changes": changes["expected"], "min_position_changes": ev["min_position_changes"],
        "development_fill_rate": changes["development_rate"],
        "holdout_bars_needed_for_position_changes": changes["holdout_bars_needed"],
        "enough_position_changes": changes["passed"],
    }


def _part(share: float) -> str:
    return {0.5: "half the edge", 0.25: "a quarter of the edge"}.get(share, f"{share:.0%} of the edge")


def _carries(shown: dict) -> str:
    """What the evidence share counts, in words, up to `in 40% of resampled holdouts`."""
    if "reduction_share" in shown:
        return (f"{shown['reduction_share']:.0%} of the reduction in downside swings passes every rule of the claim, at the "
                f"holdout bar of {shown['holdout_bar']:.2f},")
    return f"{_part(shown['edge_share'])} reaches the holdout bar of {shown['holdout_bar']:.2f}"


def _expected(gate4: dict, gate5: dict | None, shown: dict, tests: dict) -> dict:
    result = expected_result(gate4, gate5, tests)
    if result is None:
        return {"unavailable": "the edge passes the screen, but the evidence check cannot be worked out: "
                               + shown["unavailable"]}
    if result == REJECTED_AT_SCREEN:
        missed = [rule["rule"] for rule in gate4.get("rules", {}).values() if not rule["passed"]]
        why = ("the claim of lower risk needs " + "; and ".join(missed) if missed else NO_T if gate4["t"] is None else
               f"the edge's t-statistic of {gate4['t']:.2f} is below the screen's level of {gate4['level']:.2f}")
        text = f"Rejected at the screen: {why}."
    elif result == INSUFFICIENT_EVIDENCE:
        reasons = []
        if not shown.get("edge_shows", shown.get("claim_shows")):
            needed = shown["holdout_bars_needed"]
            enough = (f"a holdout of about {needed} bars would be enough" if needed is not None else
                      f"no holdout of up to {shown['searched_up_to_bars']} bars would be enough")
            reasons.append(f"{_carries(shown)} in "
                           f"{shown['share']:.0%} of resampled {shown['holdout_bars']}-bar holdouts, short of the "
                           f"{shown['threshold']:.0%} required ({enough})")
        if not shown["enough_position_changes"]:
            reasons.append(f"{shown['expected_position_changes']:.1f} position changes are expected in the holdout, "
                           f"short of {shown['min_position_changes']}")
        text = "Parked as insufficient evidence: " + "; and ".join(reasons) + "."
    elif result == NO_TESTS_LEFT:
        text = (f"Parked as insufficient evidence, with no test left: strategies sharing a signal with this one have "
                f"used all {tests['limit']} of the family's tests, so the holdout would not be run.")
    else:
        assert result == TO_HOLDOUT
        passes = ("every rule of the lower-risk claim passes the screen, " if "rules" in gate4 else
                  f"the edge's t-statistic of {gate4['t']:.2f} passes the screen's level of {gate4['level']:.2f}, ")
        text = (f"Would go to the holdout: {passes}{_carries(shown)} in {shown['share']:.0%} of resampled holdouts (at least "
                f"{shown['threshold']:.0%} required), and {shown['expected_position_changes']:.1f} position changes "
                f"are expected (at least {shown['min_position_changes']}). The test would be the family's "
                f"{tests['used'] + 1} of {tests['limit']}.")
    return {"result": result, "text": text, "assumes": ASSUMES}
