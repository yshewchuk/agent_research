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
runs as `prior_holdout_runs` counts them. The holdout's bar has the discount for the web sources of the signals in
it; those of the strategy itself come with its submission. No trial count enters. The screen and the evidence check
are those of the claim the backtest was asked for (engine/gates/claims.py); `figures` puts every
claim's figures side by side whichever it is, and `maximum_risk` says what a terrible day would cost. A part that cannot be worked
out is given as {"unavailable": reason}; the outlook never makes a backtest fail.
"""
from __future__ import annotations

from ..config import ConfigError
from ..evaluation import EVALUATION_FILE, EvaluationError, evaluation_config, holdout_span, prior_holdout_runs, web_discount
from ..gates import declines, steady
from ..gates.claims import FALLING, LOWER_RISK, RETURN, SEARCH_PRECISION, SEARCH_SAMPLES, STEADY, compare
from ..gates.core import TOO_FEW_DECLINES
from ..gates.jobs import CannotJudge, Judge
from ..gates.outlook import (INSUFFICIENT_EVIDENCE, NO_TESTS_LEFT, QUICK_SEARCH, REJECTED_AT_SCREEN, TO_HOLDOUT,
                             development_edge, evidence, expected_result, family_tests, holdout_bar,
                             position_changes, screen)
from ..gates.risk import maximum_risk, within
from ..gates.settings import in_store
from ..ledger import LedgerError
from ..runs import RunContext
from ..sources import idea_behind
from ..sim.accounting import Inputs, Simulation
from ..storage import Unreachable, open_storage
from .beside_mix import Measures
from .common import NOT_LOADED_PART
from .strategies import code_checksum
from .universe import store_names

NOTE = ("How the evaluator will measure this strategy at its screen and evidence check, and whether its family has a "
        "test left, worked out by the evaluator's own code from this run's data alone, for the full period at the "
        "declared values, from the first measured day (measured_from). Nothing after the run's last day is read, and "
        "the outlook counts no trial.")
ASSUMES = ("This assumes the strategy also passes the account, audit and stress checks, which the outlook does not "
           "run, and that no other strategy sharing a signal with it uses a test before it is evaluated.")
NO_T = ("the edge has no t-statistic: the run is shorter than two blocks or its edge does not vary (a strategy that "
        "never trades has none), and a rule that needs one fails")


CALLED = {LOWER_RISK: "of lower risk", STEADY: "of steady growth", FALLING: "of earning in falling markets"}
OVER_DECLARED = "over_declared_risk"
TOO_FEW = "too_few_declines"
# the results as a developer reads them: a weakness is recorded and the strategy kept (engine/gates/findings.py)
SAID = {REJECTED_AT_SCREEN: "weak_at_screen", INSUFFICIENT_EVIDENCE: "unlikely_to_show_in_holdout"}
WEAKNESS = ("The evaluator would record this as a weakness. It keeps the strategy, but tests it on bars you never see only if "
            "the person who runs the system asks for it.")
FIGURES = ("The strategy beside the fixed mix at its own average weights, on both counts: what it earns (yearly_return, and "
           "annual_edge with its t-statistic) and what it loses. downside_swings is the yearly size of the falling days, "
           "worst_fall the deepest fall from a peak, worst_months the average of the worst 5% of 21-bar months, "
           "return_may_be_given_up is the yearly return the smaller swings are worth, with return counting for more than "
           "risk, and return_slack what is allowed on top for part of the margin of error, to set beside the "
           "difference in yearly_return and its 90% range. "
           "over_holding_less is the yearly return beyond that of holding less of the mix at the same volatility. "
           "`steady` is about dependability: the share of rolling 12-month stretches that beat cash, the worst stretch "
           "against cash, and steadiness, the yearly growth above cash over its yearly variation, for the strategy, the fixed "
           "mix and a plain mix of stocks and bonds. `declines` is about falling markets: how many declines the benchmark "
           "fund had, the share in which the strategy earned more than cash, and its log growth during them above cash and beyond "
           "the fixed mix, and above cash at other times (outside). "
           "Only the claim's own figures are judged. Choose the claim from what the strategy is for, not from these.")


RISK = ("What the account would lose if every holding had a terrible day at once: the worse of each fund's worst day so far "
        "and a cautious figure for its kind, with nothing taken off for spreading over funds or for stops. Given for the day it was "
        "highest, the usual (median) day and on average, with the yearly return above cash for each unit of the highest. High "
        "risk is not a fault. With max_risk declared, going past it in development, under stress or in the test fails the "
        "strategy, so leave room for prices to move.")


def _reason(exc: Exception, ctx: RunContext, otherwise: str) -> str:
    """One line for an error: the message of one of the evaluator's own checks, without the
    instance's paths, or `otherwise` with the error's type for anything else."""
    if isinstance(exc, (EvaluationError, ConfigError, LedgerError, CannotJudge)):
        text = " ".join(str(exc).split())
        text = text.replace(str(ctx.inst.config_dir / EVALUATION_FILE), "the evaluator's settings")
        return text.replace(str(ctx.inst.path), "the instance")[:300]
    if isinstance(exc, Unreachable):
        return NOT_LOADED_PART
    return f"{otherwise} ({type(exc).__name__})"


def backtest_outlook(ctx: RunContext, run: Simulation, inputs: Inputs, local: dict, *, code: str, declared: dict,
                     ids: list[str], claim: str = RETURN, max_risk: float | None = None) -> tuple[dict, Measures | None]:
    """The outlook and what it was measured with, for the cost search and the walk-forward view beside the
    mix (None when it is unavailable). Never raises."""
    try:
        return _outlook(ctx, run, inputs, local, code=code, declared=declared, ids=ids, claim=claim,
                        max_risk=max_risk)
    except Exception as exc:  # noqa: BLE001 - the outlook must never make a backtest fail
        return {"note": NOTE, "unavailable": _reason(exc, ctx, "the outlook could not be worked out")}, None


def _outlook(ctx, run, inputs, local, *, code, declared, ids, claim, max_risk) -> tuple[dict, Measures | None]:
    if not (ctx.inst.config_dir / EVALUATION_FILE).is_file():
        return {"note": NOTE, "unavailable": "the evaluator's settings file is missing, so its thresholds are not "
                                             "known"}, None
    try:
        settings, last_setting, _raw = evaluation_config(ctx.inst)
    except ConfigError as exc:
        return {"note": NOTE, "unavailable": _reason(exc, ctx, "the evaluator's settings could not be read")}, None

    settings = in_store(settings, store_names(ctx))
    dev = development_edge(run, inputs, starting_cash=local["starting_cash"], settings=settings)
    edge = {**dev.edge.numbers(), "holding_period_bars": dev.holding_period, "fair_benchmark_weights": dev.weights}
    if edge["t"] is None:
        edge["t_unavailable"] = NO_T

    comparison = compare(run, dev.mix, dev.block, settings)
    judge = Judge(claim, settings, local["benchmark_fund"], local["starting_cash"])
    found = None
    if claim != RETURN:
        found = judge.measure(run, dev.mix, inputs, dev.block)
        gate4, shown4 = _claim_screen(judge, found)
    else:
        gate4 = screen(dev.edge, settings)
        shown4 = {"level": gate4["level"], "t": gate4["t"], "passes": gate4["passed"]}
        if gate4["t"] is None:
            shown4["t_unavailable"] = NO_T

    checksum = code_checksum(code, declared, ids)
    prior = prior_holdout_runs(ctx.ledger, {"signals": ids, "checksum": checksum})
    tests = family_tests(prior, settings)
    idea = idea_behind({}, [ctx.ledger.read_signal(sid) for sid in ids])
    gate5, shown = _evidence(ctx, run, inputs, dev, settings, last_setting, prior=prior,
                             judge=judge, found=found, idea=idea)
    expected = _expected(claim, gate4, gate5, shown, tests)
    risk = _maximum_risk(run, inputs, settings, max_risk)
    if risk["within_declared"] is False:
        expected = {"result": OVER_DECLARED, "assumes": ASSUMES, "text": f"Rejected at the audit: the maximum risk reaches "
                    f"{risk['highest']:.1%} of the account, more than the {max_risk:.1%} declared."}
    if ctx.ledger.holdout_release(checksum) is not None:
        # the evaluator refuses a strategy whose holdout was used, before any gate
        expected = {"unavailable": "this exact strategy (the same code, parameters and signals) has had its holdout "
                                   "run already, so the evaluator will not evaluate it again"}
    return {"note": NOTE, "claim": claim, "figures": {**judge.figures(comparison, run, dev.mix, inputs, dev.block), "note": FIGURES},
            "maximum_risk": risk,
            "edge": edge, "screen": shown4, "evidence": shown,
            "family_tests": {"used": tests["used"], "limit": tests["limit"], "left": tests["left"],
                             "holdout_bar_next_test": shown.get("holdout_bar")},
            "expected_result": expected}, Measures(settings, dev, judge)


def _maximum_risk(run, inputs, settings, declared) -> dict:
    """Maximum risk for the reply. Which kind each fund is stays out of it: on a disguised store it would tell."""
    found = maximum_risk(run, inputs, settings)
    funds = found.pop("funds")
    return {**{k: v for k, v in found.items() if k != "highest_bar"}, "highest_day": inputs.market.label(found["highest_bar"]),
            "declared": declared, "within_declared": None if declared is None else within(found, declared),
            "funds_without_an_entry": sorted(fund for fund, f in funds.items() if f["no_entry"]), "note": RISK}


def _claim_screen(judge, found) -> tuple[dict, dict]:
    """Gate 4 for a claim other than return: the gate's result, and each of its rules for the reply."""
    each, n = judge.rules(found, judge.min_t()), found.numbers
    passed = all(rule["passed"] for rule in each.values())
    ts = [n[k] for k in {LOWER_RISK: ("downside_t",), STEADY: ("over_mix_t", "over_plain_t"),
                         FALLING: ("above_cash_t", "beyond_mix_t")}[judge.claim]]
    shown = {"passes": passed, "t": None if None in ts else min(ts), "level": judge.min_t(), "rules": each}
    return {"passed": passed, "t": shown["t"], "level": shown["level"], "rules": each}, shown


def _evidence(ctx, run, inputs, dev, settings, last_setting, *, prior, judge, found=None, idea=None) -> tuple[dict | None, dict]:
    ev = settings["evidence"]
    try:
        last, holdout_bars = holdout_span(ctx.inst, open_storage(ctx.inst), ctx.store, ctx.cap, last_setting,
                                          inputs.market)
        taken = web_discount(ctx.inst, open_storage(ctx.inst), idea, ctx.cap, last, holdout_bars)
    except Exception as exc:  # noqa: BLE001
        return None, {"unavailable": "the holdout's length cannot be counted: "
                                     + _reason(exc, ctx, "the store's calendar could not be read")}
    if holdout_bars < 2:
        return None, {"unavailable": f"the holdout after this run's last day has {holdout_bars} bar(s), and the "
                                     "evaluator needs at least 2"}
    d = taken["d"] if taken else 0.0
    # in the bar already, and here so that the developer sees why it is higher
    more = {"discount_in_holdout_bar": {k: v for k, v in taken.items() if k != "seen_bars"}} if taken else {}
    if found is not None:
        gate5, shown = _claim_evidence(judge, found, run, holdout_bars, prior, settings, d)
        return gate5, {**shown, **more}
    gate5 = evidence(dev.edge, run, holdout_bars, prior, settings, quick_search=True, discount=d)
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
        "enough_position_changes": changes["passed"], **more,
    }


def _claim_evidence(judge, found, run, holdout_bars, prior, settings, discount) -> tuple[dict, dict]:
    ev = settings["evidence"]
    bar, k = holdout_bar(prior, settings, discount)
    shows = judge.evidence(found, holdout_bars, bar, discount)
    (part, of), search = judge.kept(), {LOWER_RISK: (SEARCH_SAMPLES, SEARCH_PRECISION), STEADY: (
        steady.SEARCH_SAMPLES, steady.SEARCH_PRECISION), FALLING: (declines.SEARCH_SAMPLES, declines.SEARCH_PRECISION)}[judge.claim]
    changes = position_changes(run, holdout_bars, settings)
    return {"claim_shows": shows, "position_changes": changes}, {
        "holdout_bars": holdout_bars, "prior_holdout_runs": prior, "holdout_runs_including_this": k, "holdout_bar": bar,
        "reduction_share" if judge.claim == LOWER_RISK else "kept_share": part, "kept_of": of, "share": shows["share"],
        "threshold": ev["threshold"], "claim_shows": shows["passed"], "holdout_bars_needed": shows["holdout_bars_needed"],
        "searched_up_to_bars": shows["searched_up_to_bars"],
        "holdout_bars_needed_is": (f"approximate: searched with {min(shows['samples'], search[0])} resamples to "
                                   f"within {1 / search[1]:.0%}"),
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
    if "kept_of" in shown:
        return (f"{shown.get('reduction_share', shown.get('kept_share')):.0%} of {shown['kept_of']} passes every rule of the claim, at the "
                f"holdout bar of {shown['holdout_bar']:.2f},")
    return f"{_part(shown['edge_share'])} reaches the holdout bar of {shown['holdout_bar']:.2f}"


def _expected(claim: str, gate4: dict, gate5: dict | None, shown: dict, tests: dict) -> dict:
    result = expected_result(gate4, gate5, tests)
    few = gate4.get("rules", {}).get(TOO_FEW_DECLINES)
    if few is not None and not few["passed"]:
        return {"result": TOO_FEW, "assumes": ASSUMES, "text": f"Too few declines to judge the claim: it needs "
                f"{few['rule']} on the development bars, and there were {few['declines']}. {WEAKNESS}"}
    if result is None:
        return {"unavailable": "the edge passes the screen, but the evidence check cannot be worked out: "
                               + shown["unavailable"]}
    if result == REJECTED_AT_SCREEN:
        missed = [rule["rule"] for rule in gate4.get("rules", {}).values() if not rule["passed"]]
        why = (f"the claim {CALLED[claim]} needs " + "; and ".join(missed) if missed else NO_T if gate4["t"] is None else
               f"the edge's t-statistic of {gate4['t']:.2f} is below the screen's level of {gate4['level']:.2f}")
        text = f"Weak at the screen: {why}. {WEAKNESS}"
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
        text = "Unlikely to show in the holdout: " + "; and ".join(reasons) + f". {WEAKNESS}"
    elif result == NO_TESTS_LEFT:
        text = (f"No test left: strategies sharing a signal with this one have "
                f"used all {tests['limit']} of the family's tests, so the holdout would not be run.")
    else:
        assert result == TO_HOLDOUT
        passes = (f"every rule of the claim {CALLED[claim]} passes the screen, " if "rules" in gate4 else
                  f"the edge's t-statistic of {gate4['t']:.2f} passes the screen's level of {gate4['level']:.2f}, ")
        text = (f"Would go to the holdout: {passes}{_carries(shown)} in {shown['share']:.0%} of resampled holdouts (at least "
                f"{shown['threshold']:.0%} required), and {shown['expected_position_changes']:.1f} position changes "
                f"are expected (at least {shown['min_position_changes']}). The test would be the family's "
                f"{tests['used'] + 1} of {tests['limit']}.")
    return {"result": SAID.get(result, result), "text": text, "assumes": ASSUMES}
