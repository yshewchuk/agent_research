"""The outlook at the end of run_research_backtest's reply: how the evaluator will measure the
strategy at gates 4 and 5, worked out from the run's own data.

Everything here runs on the trusted side, from the full-period simulation the backtest has
already made with the declared values. It runs no strategy code, so it counts no trial, and it
reads nothing after the run's cap: the edge comes from the run's own inputs, and the holdout's
length from the store's calendar (`engine.evaluation.holdout_span`), never from its prices.

The numbers come from the evaluator's own code: the settings from the instance's
config/evaluation.yaml through `evaluation_config`, the edge, the trial adjustment and the
evidence check from `engine.gates.outlook` (which gates 4 and 5 call), the trial count combined
as `trials_behind` combines it at submission, and the earlier holdout runs as
`prior_holdout_runs` counts them. A part that cannot be worked out is given as
{"unavailable": reason}; the outlook never makes a backtest fail.
"""
from __future__ import annotations

from ..config import ConfigError
from ..evaluation import (EVALUATION_FILE, EvaluationError, combined_trials, evaluation_config, holdout_span,
                          prior_holdout_runs, signal_trials)
from ..gates.outlook import (INSUFFICIENT_EVIDENCE, QUICK_SEARCH, REJECTED_AT_TRIALS, TO_HOLDOUT, development_edge,
                             evidence, expected_result, trial_adjustment)
from ..ledger import LedgerError
from ..runs import RunContext
from ..sim.accounting import Inputs, Simulation
from ..storage import open_storage
from .strategies import code_checksum

NOTE = ("How the evaluator will measure this strategy at its trial adjustment and evidence check, worked out by the "
        "evaluator's own code from this run's data alone, for the full period at the declared values. Nothing after "
        "the run's last day is read, and the outlook counts no trial.")
ASSUMES = ("This assumes the strategy also passes the account, audit and stress checks, which the outlook does not "
           "run. The trial count at submission may be higher than it is now, and every further trial raises the bar.")
NO_T = ("the edge has no t-statistic: the run is shorter than two blocks or its edge does not vary (a strategy that "
        "never trades has none), and a rule that needs one fails")


def _reason(exc: Exception, ctx: RunContext, otherwise: str) -> str:
    """One line for an error: the message of one of the evaluator's own checks, without the
    instance's paths, or `otherwise` with the error's type for anything else."""
    if isinstance(exc, (EvaluationError, ConfigError, LedgerError)):
        text = " ".join(str(exc).split())
        text = text.replace(str(ctx.inst.config_dir / EVALUATION_FILE), "the evaluator's settings")
        return text.replace(str(ctx.inst.path), "the instance")[:300]
    return f"{otherwise} ({type(exc).__name__})"


def backtest_outlook(ctx: RunContext, run: Simulation, inputs: Inputs, local: dict, *, code: str, declared: dict,
                     ids: list[str], trials_this_call: int) -> dict:
    """The outlook for the backtest's full-period run `run` on `inputs`. Never raises."""
    try:
        return _outlook(ctx, run, inputs, local, code=code, declared=declared, ids=ids,
                        trials_this_call=trials_this_call)
    except Exception as exc:  # noqa: BLE001 - the outlook must never make a backtest fail
        return {"note": NOTE, "unavailable": _reason(exc, ctx, "the outlook could not be worked out")}


def _outlook(ctx, run, inputs, local, *, code, declared, ids, trials_this_call) -> dict:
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

    try:
        signals = signal_trials(ctx.ledger, ids)
    except Exception as exc:  # noqa: BLE001
        gate4, trials = None, {"unavailable": "the trials behind the signals are not known: "
                                              + _reason(exc, ctx, "the ledger could not be read")}
    else:
        run_trials = int(ctx.ledger.run_totals(ctx.run_id)["trials"]) + int(trials_this_call)
        gate4 = trial_adjustment(dev.edge, combined_trials(run_trials, signals), settings)
        trials = {"trials": gate4["trials"], "trials_this_run": run_trials, "trials_behind_signals": signals,
                  "alpha": gate4["alpha"], "bar": gate4["bar"], "t": gate4["t"], "reaches_bar": gate4["passed"]}
        if gate4["t"] is None:
            trials["t_unavailable"] = NO_T

    checksum = code_checksum(code, declared, ids)
    gate5, shown = _evidence(ctx, run, inputs, dev, settings, last_setting, checksum=checksum, ids=ids)
    expected = _expected(gate4, gate5, shown)
    if ctx.ledger.holdout_release(checksum) is not None:
        # the evaluator refuses a strategy whose holdout was used, before any gate
        expected = {"unavailable": "this exact strategy (the same code, parameters and signals) has had its holdout "
                                   "run already, so the evaluator will not evaluate it again"}
    return {"note": NOTE, "edge": edge, "trial_adjustment": trials, "evidence": shown, "expected_result": expected}


def _evidence(ctx, run, inputs, dev, settings, last_setting, *, checksum, ids) -> tuple[dict | None, dict]:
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
    prior = prior_holdout_runs(ctx.ledger, {"signals": ids, "checksum": checksum})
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


def _part(share: float) -> str:
    return "half the edge" if share == 0.5 else f"{share:.0%} of the edge"


def _expected(gate4: dict | None, gate5: dict | None, shown: dict) -> dict:
    if gate4 is None:
        return {"unavailable": "the trial count, and so the trial adjustment, is not known"}
    result = expected_result(gate4, gate5)
    if result is None:
        return {"unavailable": "the edge clears the trial-adjusted bar, but the evidence check cannot be worked out: "
                               + shown["unavailable"]}
    if result == REJECTED_AT_TRIALS:
        why = (NO_T if gate4["t"] is None else
               f"the edge's t-statistic of {gate4['t']:.2f} is below the bar of {gate4['bar']:.2f} at "
               f"{gate4['trials']} trial{'' if gate4['trials'] == 1 else 's'}")
        text = f"Rejected at the trial adjustment: {why}."
    elif result == INSUFFICIENT_EVIDENCE:
        reasons = []
        if not shown["edge_shows"]:
            needed = shown["holdout_bars_needed"]
            enough = (f"a holdout of about {needed} bars would be enough" if needed is not None else
                      f"no holdout of up to {shown['searched_up_to_bars']} bars would be enough")
            reasons.append(f"{_part(shown['edge_share'])} reaches the holdout bar of {shown['holdout_bar']:.2f} in "
                           f"{shown['share']:.0%} of resampled {shown['holdout_bars']}-bar holdouts, short of the "
                           f"{shown['threshold']:.0%} required ({enough})")
        if not shown["enough_position_changes"]:
            reasons.append(f"{shown['expected_position_changes']:.1f} position changes are expected in the holdout, "
                           f"short of {shown['min_position_changes']}")
        text = "Parked as insufficient evidence: " + "; and ".join(reasons) + "."
    else:
        assert result == TO_HOLDOUT
        text = (f"Would go to the holdout: the edge's t-statistic of {gate4['t']:.2f} clears the bar of "
                f"{gate4['bar']:.2f}, {_part(shown['edge_share'])} reaches the holdout bar in {shown['share']:.0%} of "
                f"resampled holdouts (at least {shown['threshold']:.0%} required), and "
                f"{shown['expected_position_changes']:.1f} position changes are expected (at least "
                f"{shown['min_position_changes']}).")
    return {"result": result, "text": text, "assumes": ASSUMES}
