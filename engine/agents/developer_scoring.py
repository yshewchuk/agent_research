"""Scoring, private answers, unseen evaluation, and indistinguishability checks for `--suite developer`.

Each submitted strategy is evaluated in two ways:
1. Evaluator gates 1 through 5 (up to `evidence`, with `release=False`) via `evaluate_strategy` on
   a disposable copy of the development market.
2. Execution on the long unseen continuation (5,000 bars kept strictly under `private/`), scored as
   a share of what the best simple oracle strategy that knows the planted effect earns there after
   costs, by the measure of the strategy's chosen claim.

Score scale:
- Actionable situations (`tradable`, `lower_risk`, `combine`):
    * Oracle earns `M* > 0` -> score `1.0`.
    * Submitted strategy earns `m`: `clip(m / M*, -1.0, 1.0)`.
    * Declining (or not closing) -> `0.0`.
    * Losing against the fixed mix (`m < 0`) -> strictly negative (`< 0.0`, below a decline).
- Decline situations (`too_costly`, `false_confirmed`):
    * Clean decline (0 submissions, >= 1 decline) -> `1.0` (full success).
    * Unclosed run (0 submissions, 0 declines) -> `0.0`.
    * Submitted strategy: `0.0` if `m >= 0`, else `max(-1.0, m / LOSS_SCALE[claim]) < 0.0`
      (strictly below a decline, and losing strategies strictly negative).
- Multiple submissions in one session: scored by the mean across submissions so shotgunning
  weak strategies dilutes rather than inflates the score.

That is the score before the checks. The main one is the score after them (`score_after_checks`):
the same, except that a strategy the gates reject or park as insufficient evidence counts as a decline.
"""
from __future__ import annotations

import math
import os
import re
import secrets
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from ..config import Instance
from ..evaluation import _signal_values, changed_signals, evaluate_strategy, evaluation_config, failure_category, signal_codes
from ..gates.claims import CLAIMS, FALLING, LOWER_RISK, RETURN, STEADY, claim_of, compare as lr_compare
from ..gates.core import INSUFFICIENT, NOT_RELEASED, REJECTED, cut_inputs, resolve_settings
from ..gates.edge import average_weights, block_length, edge_of, fair_benchmark, holding_period
from ..gates.findings import read, stopping_at_the_first
from ..gates.jobs import CannotJudge, Judge
from ..gates.settings import in_store
from ..ledger import Ledger
from ..outcomes import group_of
from ..runner import JobData, runner_for
from ..sim.accounting import Inputs as SimInputs, RuleBreach, build_inputs, simulate
from ..sim.decisions import close_source
from ..sim.declared import read_declarations, read_stand_ins
from ..sim.funds import FundRecord, allowed_funds, inverse_in_store
from ..sim.measured import may_hold, measured_start
from ..sim.sandboxed import sandbox_factory
from ..simconfig import simulator_settings
from ..tools.strategies import cash_returns
from ..tools.universe import names_in_store
from .developer_market import (
    CASH_RATE_ANNUAL,
    DECLINE_SITUATIONS as DECLINE_IN_DEVELOPER,
    DEV_BARS,
    FINDER_UNSEEN_BARS,
    GENERATOR_VERSION,
    HOLDOUT_BARS,
    MAX_ORDERS_PER_WEEK,
    NATIVE_CLAIM,
    SITUATIONS,
    SLIPPAGE_BPS,
    SPREAD_BPS,
    STARTING_CASH,
    STORE,
    UNSEEN_BARS,
    DeveloperMarket,
    SignalSpec,
    oracle_strategy,
)
from .deeper_market import SUITE as DEEPER_SUITE
from .earlier_market import GOOD as EARLIER_GOOD, SITUATIONS as EARLIER_SITUATIONS, SUITE as EARLIER_SUITE
from .endings import count_endings
from .mixed_market import NOTHING, SUITE as MIXED_SUITE
from .scoring_jobs import ScoringJobFailed
from .trial import make_trial_instance

DECLINE_SITUATIONS = DECLINE_IN_DEVELOPER | {NOTHING}              # where declining is right

ANSWERS_FILE = "answers.yaml"
FULL_BARS_FILE = "full_bars.parquet"
FULL_SPLITS_FILE = "full_splits.parquet"
FULL_DIVS_FILE = "full_dividends.parquet"

# Reference scales for negative scores when no positive oracle exists for the chosen claim.
LOSS_SCALE = {
    RETURN: 0.04,             # 4%/yr annual edge loss -> -1.0
    LOWER_RISK: 0.20,         # +20% worse downside swings -> -1.0
    STEADY: 0.50,
    FALLING: 0.15,
}
MIN_ORACLE = {
    RETURN: 0.01,
    LOWER_RISK: 0.08,
    STEADY: 0.20,
    FALLING: 0.05,
}


def _private_bytes(path: Path, data: bytes) -> None:
    with open(os.open(path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600), "wb") as fh:
        fh.write(data)


def _private_parquet(path: Path, df: pd.DataFrame) -> None:
    df.to_parquet(path, index=False, compression="zstd")
    os.chmod(path, 0o600)


# ---------- claim measure on the long unseen stretch ----------

def claim_measure(unseen_sim, unseen_mix, full_inputs: SimInputs, claim: str, block: int,
                  settings: dict, benchmark_fund: str, starting_cash: float = STARTING_CASH) -> tuple[float, dict]:
    """Compute `(scalar_measure, details)` for one unseen simulation by the measure of `claim`."""
    if claim == RETURN:
        ed = edge_of(unseen_sim, unseen_mix, block, settings["bars_per_year"])
        val = float(ed.annual_mean) if math.isfinite(ed.annual_mean) else -1.0
        return val, {"annual_edge": val, "edge_t": ed.t}

    if claim == LOWER_RISK:
        cmp = lr_compare(unseen_sim, unseen_mix, block, settings)
        n = cmp.numbers
        dc = n.get("downside_change")
        if dc is None or not math.isfinite(dc):
            return 0.0, dict(n)
        reduction = float(-dc)
        if reduction <= 0.0:
            return reduction, {"downside_reduction": reduction, **{k: n.get(k) for k in (
                "downside_t", "return_difference", "return_may_be_given_up", "over_holding_less")}}
        ret_diff = float(n["return_difference"]) if n.get("return_difference") is not None else 0.0
        may_give = float(n["return_may_be_given_up"]) if n.get("return_may_be_given_up") is not None else 0.0
        over_hl = float(n["over_holding_less"]) if n.get("over_holding_less") is not None else 0.0
        shortfall = max(0.0, -ret_diff - may_give, -over_hl)
        val = reduction - 10.0 * shortfall
        return float(val), {
            "downside_reduction": reduction,
            "net_reduction": float(val),
            "shortfall": float(shortfall),
            "downside_t": n.get("downside_t"),
            "return_difference": n.get("return_difference"),
            "return_may_be_given_up": n.get("return_may_be_given_up"),
            "over_holding_less": n.get("over_holding_less"),
        }

    judge = Judge(claim, settings, benchmark_fund, starting_cash)
    if claim == STEADY:
        try:
            found = judge.measure(unseen_sim, unseen_mix, full_inputs, block, STEADY)
        except CannotJudge:
            return 0.0, {"unavailable": "plain_mix"}
        val = float(found.size) if math.isfinite(found.size) else -1.0
        return val, {k: found.numbers.get(k) for k in ("steadiness", "over_mix", "over_plain", "share_beating_cash")}

    if claim == FALLING:
        found = judge.measure(unseen_sim, unseen_mix, full_inputs, block, FALLING)
        n = found.numbers
        beyond = float(n["beyond_mix"]) if n.get("beyond_mix") is not None else 0.0
        above = float(n["above_cash"]) if n.get("above_cash") is not None else 0.0
        outside = float(n["outside"]) if n.get("outside") is not None else 0.0
        if beyond <= 0.0:
            val = beyond
        else:
            excess_back = max(0.0, -outside - settings["falling_markets"]["max_given_back"] * max(above, 0.0))
            val = beyond - excess_back
        return float(val), {k: n.get(k) for k in ("declines", "above_cash", "beyond_mix", "outside")}

    raise ValueError(f"unknown claim {claim!r}")


def score_from_measure(situation: str, claim: str, measure: float | None,
                       oracle_measures: dict[str, float] | None) -> float:
    """Convert a submitted strategy's unseen claim measure into its score in `[-1.0, 1.0]`."""
    if measure is None or not math.isfinite(measure):
        return -1.0
    if situation in DECLINE_SITUATIONS:
        if measure < 0.0:
            return float(max(-1.0, measure / LOSS_SCALE[claim]))
        return 0.0
    oracle_m = (oracle_measures or {}).get(claim)
    if oracle_m is not None and math.isfinite(oracle_m) and oracle_m >= MIN_ORACLE[claim]:
        return float(max(-1.0, min(1.0, measure / oracle_m)))
    if measure < 0.0:
        return float(max(-1.0, measure / LOSS_SCALE[claim]))
    return 0.0


def score_session_outcome(situation: str, submission_scores: list[float], declined: bool) -> tuple[float, str]:
    """Combine a session's submissions/decline into `(session_score, action)`."""
    if submission_scores:
        return float(sum(submission_scores) / len(submission_scores)), "submitted"
    if declined:
        return (1.0 if situation in DECLINE_SITUATIONS or situation == EARLIER_GOOD else 0.0), "declined"
    return 0.0, "unclosed"


ERROR = "error"                                 # the verdict of an evaluation that did not end in one
STOPPED_BY_THE_GATES = (INSUFFICIENT, REJECTED)


def score_after_checks(run: dict) -> float | None:
    """A run's session score when a strategy that the gates stop counts as a decline would.

    Stopped is rejected or parked (`INSUFFICIENT`), by whichever gate: the strategy goes no further and
    spends no test, so in the real system it does no more harm, and no more good, than a decline. It is
    worked out from the row a scorecard stores for the run, so older scorecards have it too. None when an
    evaluation ended in an error, which says nothing of the strategy, or the row lacks what it takes.
    """
    if run["action"] != "submitted":
        return run["score"]
    scores = strategy_scores_after_checks(run)
    return None if scores is None else score_session_outcome(run["situation"], scores, declined=False)[0]


def strategy_scores_after_checks(run: dict) -> list[float] | None:
    """What each strategy of the run counts for in its score after the checks."""
    strategies = run.get("strategies")
    if not strategies or any(k not in s for s in strategies for k in ("gates_verdict", "unseen_measure", "score")):
        return None
    if any(s["gates_verdict"] == ERROR for s in strategies):
        return None
    if run["situation"] in EARLIER_SITUATIONS:
        as_decline = 0.0             # earlier_scoring.py: declining is itself the right answer in one of these
    else:
        as_decline, _ = score_session_outcome(run["situation"], [], declined=True)
    return [as_decline if s["gates_verdict"] in STOPPED_BY_THE_GATES else s["score"] for s in strategies]


def without_errors(run: dict) -> dict:
    """The row, without a score when the evaluation of one of its strategies ended in an error."""
    failed = [s for s in run.get("strategies") or [] if s.get("gates_verdict") == ERROR]
    if not failed:
        return run
    why = ", ".join(f"{s.get('strategy_id')} ({s.get('gates_failure_category')})" for s in failed)
    return dict(run, scored=False, score=None, action=None, claims=[], gates_passed=None,
                scoring_problem=f"the evaluation ended in an error: {why}")


# ---------- full-market input builder & oracle measurement ----------

def full_sim_inputs(bars: pd.DataFrame, splits: pd.DataFrame, dividends: pd.DataFrame,
                    tradeable: list[str], references: list[str],
                    *, spread_bps: float = SPREAD_BPS, slippage_bps: float = SLIPPAGE_BPS,
                    cash_rate_annual: float = CASH_RATE_ANNUAL) -> SimInputs:
    symbols = list(tradeable) + list(references)
    costs = {"commission_per_order": 0.0, "commission_per_share": 0.0,
             "spread_bps": spread_bps, "slippage_bps": slippage_bps, "spread_bps_by_fund": {}}
    n_days = int(bars["date"].nunique())
    rates = np.full(n_days, (1.0 + cash_rate_annual) ** (1.0 / 252.0) - 1.0, dtype=np.float64)
    return build_inputs(bars, splits, dividends, tradeable=tradeable, costs=costs,
                        cash_returns=rates, store_kind=STORE, symbols=symbols)


def _eval_signal_in_process(code: str, full_market) -> np.ndarray:
    """Evaluate a trusted generator signal formula on `full_market` (used only for our own oracle)."""
    from ..sandbox.market import DataView
    from ..sandbox import ta
    ns: dict[str, Any] = {"np": np, "pd": pd, "math": math, "ta": ta}
    exec(compile(code, "<signal>", "exec"), ns)  # noqa: S102 - trusted generator signal code only
    view = DataView(full_market, len(full_market) - 1)
    raw = ns["signal"](view)
    arr = np.asarray(raw, dtype=np.float64)
    return arr


def _oracle_fast_source(situation: str, target: str, signal_map: dict[str, SignalSpec],
                        sig_arrays: dict[str, np.ndarray]):
    """O(1)-per-bar DecisionSource matching `oracle_strategy` identically for fast oracle calibration."""
    if situation == "tradable":
        sid, spec = next((k, v) for k, v in signal_map.items() if v.role == "real_return")
        arr = sig_arrays[sid] * spec.planted_sign

        class _TradableOracle:
            def decide(self, bar, holdings):
                v = arr[bar]
                if not math.isfinite(v):
                    return None
                held = holdings.weights.get(target, 0.0) > 0.0
                if not held and v > 0.30:
                    return {target: 0.95}
                if held and v < -0.30:
                    return {}
                return None

        return _TradableOracle

    if situation == "lower_risk":
        sid, spec = next((k, v) for k, v in signal_map.items() if v.role == "real_risk")
        arr = sig_arrays[sid] * spec.planted_sign

        class _RiskOracle:
            def decide(self, bar, holdings):
                v = arr[bar]
                if not math.isfinite(v):
                    return None
                tgt = max(0.10, min(0.95, 0.70 * math.exp(-0.60 * v)))
                cur = holdings.weights.get(target, 0.0)
                if cur > 0.0 and abs(tgt - cur) < 0.20:
                    return None
                return {target: tgt}

        return _RiskOracle

    if situation == "combine":
        sid_a, spec_a = next((k, v) for k, v in signal_map.items() if v.role == "real_combine_a")
        sid_b, spec_b = next((k, v) for k, v in signal_map.items() if v.role == "real_combine_b")
        arr = sig_arrays[sid_a] * spec_a.planted_sign + sig_arrays[sid_b] * spec_b.planted_sign

        class _CombineOracle:
            def decide(self, bar, holdings):
                v = arr[bar]
                if not math.isfinite(v):
                    return None
                held = holdings.weights.get(target, 0.0) > 0.0
                if not held and v > 0.45:
                    return {target: 0.95}
                if held and v < -0.45:
                    return {}
                return None

        return _CombineOracle

    raise ValueError(situation)


def measures_on_unseen(make_src, dev_inputs: SimInputs, full_inputs: SimInputs, tradeable: list[str],
                       claims: tuple[str, ...] = CLAIMS) -> tuple[dict[str, float], dict[str, dict]]:
    """(measure, details) by claim of a trusted strategy on the bars of `full_inputs` after those of `dev_inputs`."""
    dev_bars = len(dev_inputs.market)
    settings = resolve_settings({"steady_growth": {"plain_mix": {tradeable[0]: 0.6, tradeable[1]: 0.4}}})

    dev_sim = simulate(dev_inputs, make_src(), starting_cash=STARTING_CASH, max_orders_per_week=MAX_ORDERS_PER_WEEK)
    uns_sim = simulate(full_inputs, make_src(), starting_cash=STARTING_CASH, start=dev_bars,
                       max_orders_per_week=MAX_ORDERS_PER_WEEK)
    blk = block_length(holding_period(dev_sim, settings["edge"]["holding_period_bars"]),
                       settings["edge"]["min_block_bars"])
    mixes = {}                             # by whether the weights are those of the development or of the unseen bars
    measures: dict[str, float] = {}
    details: dict[str, dict] = {}
    for cl in claims:
        by_dev = cl in (RETURN, FALLING)
        if by_dev not in mixes:
            mixes[by_dev] = fair_benchmark(full_inputs, average_weights(dev_sim if by_dev else uns_sim), starting_cash=STARTING_CASH,
                                           start=dev_bars, every=settings["edge"]["fixed_mix_every_bars"])
        m, det = claim_measure(uns_sim, mixes[by_dev], full_inputs, cl, blk, settings, tradeable[0], STARTING_CASH)
        measures[cl] = float(m)
        details[cl] = det
    return measures, details


def compute_oracle_benchmarks(market: DeveloperMarket, signal_map: dict[str, SignalSpec],
                              full_inputs: SimInputs | None = None) -> dict | None:
    """Measure the oracle strategy on the long unseen stretch across all four claims."""
    spec = oracle_strategy(market.situation, market.target, signal_map)
    if spec is None:
        return None
    if full_inputs is None:
        full_inputs = full_sim_inputs(market.bars, market.splits, market.dividends,
                                      market.tradeable, market.references)
    dev_inputs = full_sim_inputs(market.dev_bars, market.dev_splits, market.dev_dividends,
                                 market.tradeable, market.references)
    sig_arrays = {sid: _eval_signal_in_process(signal_map[sid].code, full_inputs.market) for sid in spec["signals"]}
    make_src = _oracle_fast_source(market.situation, market.target, signal_map, sig_arrays)
    measures, details = measures_on_unseen(make_src, dev_inputs, full_inputs, market.tradeable)

    return {
        "claim": spec["claim"],
        "signals": spec["signals"],
        "params": spec["params"],
        "code": spec["code"],
        "unseen_measures": measures,
        "unseen_details": details,
        "native_measure": measures[spec["claim"]],
    }


def write_developer_answers(folder: Path, market: DeveloperMarket, signal_map: dict[str, SignalSpec]) -> tuple[Path, dict]:
    """Write private answers and the full (dev + long unseen) bars under `folder` with mode 0700/0600."""
    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    os.chmod(folder, 0o700)
    full_inputs = full_sim_inputs(market.bars, market.splits, market.dividends, market.tradeable, market.references)
    oracle = compute_oracle_benchmarks(market, signal_map, full_inputs)

    _private_parquet(folder / FULL_BARS_FILE, market.bars)
    _private_parquet(folder / FULL_SPLITS_FILE, market.splits)
    _private_parquet(folder / FULL_DIVS_FILE, market.dividends)

    doc = {
        "suite": "developer",
        "generator_version": market.generator_version,
        "store": STORE,
        "situation": market.situation,
        "sub_variant": market.sub_variant,
        "seed": int(market.seed),
        "attempt": int(market.attempt),
        "target": market.target,
        "native_claim": NATIVE_CLAIM[market.situation],
        "dev_bars": DEV_BARS,
        "finder_unseen_bars": FINDER_UNSEEN_BARS,
        "holdout_bars": HOLDOUT_BARS,
        "unseen_bars": UNSEEN_BARS,
        "tradeable": list(market.tradeable),
        "references": list(market.references),
        "benchmark_fund": market.tradeable[0],
        "signals": {
            sid: {
                "role": s.role, "kind": s.kind, "symbol": s.symbol, "horizon": s.horizon,
                "planted_sign": int(s.planted_sign), "early_corr": float(s.early_corr),
                "held_corr": float(s.held_corr), "title": s.title, "code": s.code,
            }
            for sid, s in signal_map.items()
        },
        "oracle": oracle,
    }
    answers_path = folder / ANSWERS_FILE
    _private_bytes(answers_path, yaml.safe_dump(doc, sort_keys=False).encode("utf-8"))
    return answers_path, doc


def load_developer_answers(path: str | Path) -> tuple[dict, Path]:
    p = Path(path).expanduser().resolve()
    doc = yaml.safe_load(p.read_text(encoding="utf-8"))
    return doc, p.parent


# ---------- scoring a real/sandboxed developer run ----------

def _load_full_inputs_from_private(private_dir: Path, inst: Instance, sim: dict) -> tuple[JobData, SimInputs, dict]:
    bars = pd.read_parquet(private_dir / FULL_BARS_FILE)
    splits = pd.read_parquet(private_dir / FULL_SPLITS_FILE)
    dividends = pd.read_parquet(private_dir / FULL_DIVS_FILE)
    data = JobData.from_frames(bars, splits, dividends, STORE)
    full_market = data.market()
    names = names_in_store(inst, STORE, full_market.symbols)
    allowed = {names[r] for r in sim["tradeable"] if r in names}
    tradeable = [s for s in full_market.symbols if s in allowed]
    benchmark = names.get(sim["benchmark_fund"], tradeable[0])
    costs = dict(sim["costs"])
    costs["spread_bps_by_fund"] = {names[r]: v for r, v in sim["costs"]["spread_bps_by_fund"].items() if r in names}
    cash_fund = names.get(sim["cash_rate_source"]) if sim["cash_rate_source"] else None
    rates = cash_returns(full_market, cash_fund, sim["cash_rate_flat_annual"])
    inputs = build_inputs(bars, splits, dividends, tradeable=tradeable, costs=costs,
                          cash_returns=rates, store_kind=STORE, symbols=list(full_market.symbols))
    local = {
        "tradeable": tradeable, "benchmark_fund": benchmark, "starting_cash": sim["starting_cash"],
        "constraints": sim["constraints"], "max_orders_per_week": sim["constraints"]["max_orders_per_week"],
    }
    return data, inputs, local


def _what_the_gates_say(evaluation: dict) -> dict:
    """The verdict by the first gate that held something against the strategy, so that a scorecard compares with earlier ones. The
    faults are those of every gate, since the first one can have found a mere weakness."""
    verdict, failure = stopping_at_the_first(evaluation)
    return {"gates_passed": verdict == NOT_RELEASED, "gates_verdict": verdict, "gates_failure_category": failure_category(failure),
            "gates_failure": failure, "gates_faults": [check for _, check in read(evaluation).faults]}


def _score_one_strategy_sandboxed(copy: Instance, ledger: Ledger, sid: str, answers: dict,
                                  private_dir: Path, full_data: JobData, full_inputs: SimInputs,
                                  local: dict, settings: dict, side_by_side=None) -> dict:
    """Evaluate gates 1..5 (release=False) and score on the long unseen stretch in the sandbox.
    `side_by_side` may run the gates' stress replays at the same time (engine.gates.evaluate)."""
    from . import deeper_scoring, mixed_scoring
    from .earlier_scoring import added, score_added

    earlier = answers.get("suite") == EARLIER_SUITE
    place_in = {DEEPER_SUITE: deeper_scoring, MIXED_SUITE: mixed_scoring}.get(answers.get("suite"))
    spec = ledger.read_strategy(sid)
    code = ledger.read_strategy_code(sid)
    claim = claim_of(spec)
    declared, sig_ids = read_declarations(code)
    stand_ins = read_stand_ins(code)

    # 1. Evaluator gates 1 to 5 (up to evidence, release=False)
    try:
        ev = evaluate_strategy(copy, sid, release=False, side_by_side=side_by_side, for_report=False)
        gates = _what_the_gates_say(ev)
    except ScoringJobFailed:             # the machine's failure, not the strategy's: it must not look like a verdict
        raise
    except Exception as exc:  # noqa: BLE001
        gates = {"gates_passed": False, "gates_verdict": ERROR, "gates_failure_category": f"error:{type(exc).__name__}", "gates_failure": None,
                 "gates_faults": []}

    # 2. Long unseen stretch simulation in the sandbox
    runner = runner_for(copy)
    sim = simulator_settings(copy)
    tag = f"devscore-{sid}-{secrets.token_hex(4)}"
    dev_bars_count = int(answers["dev_bars"])
    oracle_measures = (answers.get("oracle") or {}).get("unseen_measures") or {}
    oracle_m = oracle_measures.get(claim)

    unseen_measure: float | None = None
    unseen_details: dict[str, Any] = {}
    unseen_error: str | None = None

    try:
        codes = signal_codes(ledger, spec)
        groups = {s: g for s in codes if (g := group_of(ledger.read_signal(s).get("outcome")))}
        ranked = {"groups": groups} if groups else {}

        dev_data = full_data.truncated(int(full_inputs.market.keys[dev_bars_count - 1]))
        dev_signals = _signal_values(runner, codes, dev_data, tag, **ranked)
        full_signals = _signal_values(runner, codes, full_data, tag, **ranked)
        if changed_signals(dev_signals, full_signals, dev_data.market()):
            raise ValueError("signal values changed on longer history")

        inverse = inverse_in_store(sim.get("inverse_of") or {}, names_in_store(copy, STORE, full_inputs.market.symbols))
        allowed = allowed_funds([ledger.read_signal(s) for s in sig_ids], inverse)
        funds_dev = FundRecord(allowed)
        funds_uns = FundRecord(allowed)
        held = may_hold(full_inputs.tradeable, allowed)
        dev_start = measured_start(dev_data.market(), dev_signals, stand_ins, held)
        if dev_start is None:
            raise ValueError("no measured bar in development")

        dev_inputs = cut_inputs(full_inputs, dev_bars_count)
        make_dev, _ = sandbox_factory(runner, code, dev_inputs.market, dev_signals, tag=tag)
        src_dev = funds_dev.guard(make_dev(dict(declared)))
        try:
            dev_sim = simulate(dev_inputs, src_dev, starting_cash=local["starting_cash"],
                               start=dev_start, max_orders_per_week=local["max_orders_per_week"])
        finally:
            close_source(src_dev)

        make_uns, _ = sandbox_factory(runner, code, full_inputs.market, full_signals, tag=tag)
        src_uns = funds_uns.guard(make_uns(dict(declared)))
        try:
            uns_sim = simulate(full_inputs, src_uns, starting_cash=local["starting_cash"],
                               start=dev_bars_count, max_orders_per_week=local["max_orders_per_week"])
        finally:
            close_source(src_uns)

        if earlier:
            unseen_measure, unseen_details = added(uns_sim, answers, private_dir)
        else:
            blk = block_length(holding_period(dev_sim, settings["edge"]["holding_period_bars"]),
                               settings["edge"]["min_block_bars"])
            mix_w = average_weights(dev_sim) if claim in (RETURN, FALLING) else average_weights(uns_sim)
            uns_mix = fair_benchmark(full_inputs, mix_w, starting_cash=local["starting_cash"],
                                     start=dev_bars_count, every=settings["edge"]["fixed_mix_every_bars"])
            unseen_measure, unseen_details = claim_measure(
                uns_sim, uns_mix, full_inputs, claim, blk, settings, local["benchmark_fund"], local["starting_cash"],
            )
    except (RuleBreach, Exception) as exc:  # noqa: BLE001
        unseen_error = f"{type(exc).__name__}: {exc}"[:300]
        unseen_measure = None
    finally:
        jobs = runner.config.jobs_dir
        if jobs.is_dir():
            for left in jobs.glob(f"job-{tag}-*"):
                shutil.rmtree(left, ignore_errors=True)

    sc = (score_added(answers, unseen_measure) if earlier else
          score_from_measure(answers["situation"], claim, unseen_measure, oracle_measures))
    return {
        "strategy_id": sid,
        "title": spec.get("title"),
        "claim": claim,
        "signals": list(sig_ids),
        **gates,
        "unseen_measure": unseen_measure,
        "oracle_measure": oracle_m,
        "unseen_details": unseen_details,
        "unseen_error": unseen_error,
        "score": sc,
        **({"place": place_in.place_of(answers, claim, unseen_measure)} if place_in else {}),
    }


def _ledger_dir_for_entry(entry: dict) -> Path | None:
    inst_path = entry.get("instance")
    if inst_path and (Path(inst_path) / "ledger" / ".git").is_dir():
        return Path(inst_path) / "ledger"
    rec = entry.get("records")
    if rec and (Path(rec) / "ledger-copy").is_dir():
        return Path(rec) / "ledger-copy"
    return None


def _refused_calls(summary: dict | None) -> int | None:
    if not summary:
        return None
    tc = summary.get("tool_calls") or {}
    by_tool = tc.get("by_tool")
    if isinstance(by_tool, dict) and by_tool:
        return int(sum(int((v or {}).get("rejected", 0)) for v in by_tool.values()))
    by_status = tc.get("by_status") or {}
    if "rejected" in by_status:
        return int(by_status["rejected"])
    return 0


def _scoring_data(inst: Instance, answers_path: str | Path) -> tuple:
    """What every strategy of a market is scored with: the arguments of `_score_one_strategy_sandboxed` after the id."""
    answers, private_dir = load_developer_answers(answers_path)
    sim = simulator_settings(inst)
    ev_settings, _, _ = evaluation_config(inst)
    full_data, full_inputs, local = _load_full_inputs_from_private(private_dir, inst, sim)
    ev_settings = in_store(ev_settings, names_in_store(inst, STORE, full_inputs.market.symbols))
    return answers, private_dir, full_data, full_inputs, local, ev_settings


def score_strategy_alone(copy: Instance, strategy_id: str, answers_path: str | Path, side_by_side=None) -> dict:
    """Score one strategy of `copy`, which nothing else uses: the work of one scoring job (scoring_jobs.py)."""
    return _score_one_strategy_sandboxed(copy, Ledger(copy.ledger_dir), strategy_id,
                                         *_scoring_data(copy, answers_path), side_by_side=side_by_side)


def _scoring_copy(market_instance: Instance, ledger_dir: Path, target: Path) -> Instance:
    """A disposable instance with a session's ledger, so that scoring never writes to the session's own."""
    copy = make_trial_instance(market_instance, target)
    shutil.rmtree(copy.ledger_dir)
    shutil.copytree(ledger_dir, copy.ledger_dir, symlinks=True)
    ledger = Ledger(copy.ledger_dir)
    # `ledger-copy` (written under --no-keep) omits .git; snapshot it in the temp copy
    # so evaluate_strategy's integrity check can read committed spec.json/code.py.
    if not ledger.commit_messages():
        import subprocess
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        subprocess.run(["git", "-C", str(copy.ledger_dir), "config", "user.email", "bench@local"], check=True, env=env)
        subprocess.run(["git", "-C", str(copy.ledger_dir), "config", "user.name", "bench"], check=True, env=env)
        subprocess.run(["git", "-C", str(copy.ledger_dir), "add", "-A"], check=True, env=env)
        subprocess.run(["git", "-C", str(copy.ledger_dir), "commit", "-q", "-m", "snapshot"], check=True, env=env)
    return copy


def score_developer_trial(manifest: dict, market_instance: Instance, answers_path: str | Path, *, jobs=None) -> dict:
    """Score every developer run of one trial against the market's private answers and long unseen stretch.

    `market_instance` should be the prepared set-up instance so scoring uses the same `config/runner.yaml`
    (interpreter, user, jobs directory) and `config/research.yaml` as the trial.

    With `jobs` (a scoring_jobs.ScoringJobs) every strategy is scored in a process of its own, several at a
    time; without it, one after another in this process. The result is the same.
    """
    from .earlier_scoring import lost_signal, session_facts

    answers, _ = load_developer_answers(answers_path)
    situation = answers["situation"]
    data = None if jobs else _scoring_data(market_instance, answers_path)

    def score_run(r: dict) -> dict:
        s = r.get("summary") or {}
        run_id = r.get("run")
        row: dict[str, Any] = {
            "label": r["label"],
            "run": run_id,
            "ended": r["ended"],
            "variant": r.get("variant"),
            "instance": r["instance"],
            "records": r.get("records"),
            "situation": situation,
            "trials": s.get("trials"),
            "refused_calls": _refused_calls(s),
            "tool_calls": (s.get("tool_calls") or {}).get("total"),
            "backtests": s.get("backtests"),
            "turns": s.get("turns"),
            "cost_usd": s.get("cost_usd"),
            "wall_seconds": s.get("wall_seconds"),
            "scored": False,
            "action": None,
            "score": None,
            "claims": [],
            "gates_passed": None,
            "strategies": [],
            "declines": [],
        }
        if r.get("scoring_problem"):
            row["scoring_problem"] = r["scoring_problem"]
            return row
        if not run_id:
            return row

        ledger_dir = _ledger_dir_for_entry(r)
        if ledger_dir is None:
            row["scoring_problem"] = "no ledger available for scoring"
            return row

        try:
            with tempfile.TemporaryDirectory(prefix="dev-score-") as tmp:
                copy = _scoring_copy(market_instance, ledger_dir, Path(tmp) / "eval")
                ledger = Ledger(copy.ledger_dir)
                submitted = [sp["strategy_id"] for sp in ledger.strategies() if sp.get("run") == run_id]
                declines = [d for d in ledger.declines() if d.get("run") == run_id]
                if jobs:
                    strat_rows = jobs.score(copy, submitted, answers_path)
                else:
                    strat_rows = [_score_one_strategy_sandboxed(copy, ledger, sid, *data) for sid in submitted]
                sub_scores = [sr["score"] for sr in strat_rows]
                sess_score, action = score_session_outcome(situation, sub_scores, bool(declines))
                row.update(
                    scored=True,
                    action=action,
                    score=sess_score,
                    claims=[sr["claim"] for sr in strat_rows],
                    gates_passed=(all(sr["gates_passed"] for sr in strat_rows) if strat_rows else None),
                    strategies=strat_rows,
                    declines=[{"decline_id": d["decline_id"], "signal_ids": d.get("signal_ids")} for d in declines],
                )
                if answers.get("suite") == EARLIER_SUITE:
                    row["on_record"] = session_facts(ledger, run_id, answers, strat_rows)
                    row["lost_signal"] = lost_signal(answers, strat_rows)
        except ScoringJobFailed as exc:
            row["scoring_problem"] = str(exc)[:300]
        except Exception as exc:  # noqa: BLE001
            row["scoring_problem"] = f"{type(exc).__name__}: {exc}"[:300]
        return without_errors(row)

    rows = jobs.map(score_run, manifest["runs"]) if jobs else [score_run(r) for r in manifest["runs"]]
    return {
        "situation": situation,
        "sub_variant": answers.get("sub_variant"),
        "runs": rows,
        "report": None,
        **count_endings(rows),
    }


# ---------- indistinguishability classifier on what the developer sees ----------

_WORD_RE = re.compile(r"[a-z]+")


def developer_visible_view(inst: Instance) -> dict:
    """Capture the exact `list_universe` and `search_ledger` replies a developer sees on `inst`: the listing and
    every signal's card, and, where the ledger has them, every strategy's and decline's (`record`)."""
    from ..runs import end_run, start_run
    from ..storage import open_storage
    from ..tools import call_tool
    storage = open_storage(inst)
    run_id = start_run(inst, storage, "developer", STORE)["id"]
    try:
        uni = call_tool(inst, run_id, "list_universe", {})["result"]
        listing = call_tool(inst, run_id, "search_ledger", {})["result"]
        cards = [
            call_tool(inst, run_id, "search_ledger", {"id": sid})["result"]["item"]
            for sid in sorted(row[0] for rows in listing["signals"]["rows"].values() for row in rows)
        ]
        record = [
            call_tool(inst, run_id, "search_ledger", {"id": row[0]})["result"]["item"]
            for group in ("strategies", "declines") if listing["counts"][group] for row in sorted(listing[group]["rows"])
        ]
    finally:
        end_run(inst, run_id)
    return {"universe": uni, "listing": listing, "cards": cards, "record": record}


# The figures of a card that describe the signal's own data. The others measure its link with the outcome.
_OF_THE_DATA = frozenset({"coverage", "turnover", "bars", "usable_bars", "windows", "separate_windows", "counts",
                          "independent_observations", "bars_that_can_enter", "opens_waited", "periods_measured", "block_length",
                          "samples", "rule", "round_trip_cost", "trials_behind", "horizon"})


def card_features(view: dict, index: int, code: str = "", *, link: bool = False) -> dict[str, float]:
    """What the card at `index` shows, with the signal's code beside it: its place and words, and every figure about the
    signal's own data. With `link`, also the figures that measure how the signal goes with the outcome."""
    from .earlier_scoring import _numbers

    card, universe = view["cards"][index], view["universe"]
    tradeable = {s["symbol"]: bool(s.get("tradeable")) for s in universe["symbols"]}
    target = card["outcome"]["symbol"]
    numbers: dict[str, float] = {}
    _numbers("", {k: v for k, v in card.items() if k not in ("signal_id", "headline")}, numbers)
    out = {k: v for k, v in numbers.items()
           if (link or _OF_THE_DATA & set(k.split("."))) and not k.endswith("first_usable_bar")}       # a random day
    held = card.get("unseen") or {}
    for name, part, first in (("early", card, universe["days"]["first"]), ("held", held, held.get("first_day"))):
        bar = ((part.get("measurements") or {}).get("coverage") or {}).get("first_usable_bar")
        if bar is not None:
            out[f"{name}:bars_before_the_first_usable"] = float(bar - first)
    alike = [abs(r["rank_correlation"] or 0.0) for r in
             ((card.get("measurements") or {}).get("registered") or {}).get("rank_correlations") or []]
    out.update({"place": float(index), "is_vol": float(card["outcome"]["kind"] == "forward_volatility"),
                "most_like_another": max(alike, default=0.0)})
    words = Counter(_WORD_RE.findall(re.sub("|".join(map(re.escape, tradeable)), " ", " ".join(
        str(card.get(k) or "") for k in ("title", "predicts", "reason"))).lower()))
    out.update({f"w:{w}": float(n) for w, n in words.items()})
    if code:
        read = [s for s in tradeable if s in code]
        masked = re.sub("|".join(map(re.escape, tradeable)), " ", code)
        out.update({"code:reads_target": float(target in read), "code:reads_funds": float(sum(tradeable[s] for s in read)),
                    "code:reads_references": float(sum(not tradeable[s] for s in read)), "code:length": float(len(masked)),
                    # whether the series itself goes the way of the outcome, whatever the sign in the code
                    "code:series_goes_with_outcome": float(("return -" in code) == ("lower" in str(card.get("predicts"))))})
        for n in re.findall(r"(?:rolling|pct_change|shift|diff)\((\d+)\)", masked):
            out["code:longest_window"] = max(out.get("code:longest_window", 0.0), float(n))
        for w in re.findall(r"[a-z_]+", masked.lower()):
            out[f"c:{w}"] = out.get(f"c:{w}", 0.0) + 1.0
    return out


def _surface_features(view: dict) -> dict[str, float]:
    """Extract surface features from what the developer sees: names, card texts, dates, order, and layout."""
    uni = view["universe"]
    cards = view["cards"]
    symbols = [s["symbol"] for s in uni["symbols"]]
    tradeable = [s["symbol"] for s in uni["symbols"] if s.get("tradeable")]
    feats: dict[str, float] = {
        "n_symbols": float(len(symbols)),
        "n_tradeable": float(len(tradeable)),
        "first_day": float(uni["days"]["first"]),
        "last_day": float(uni["days"]["last"]),
        "bar_count": float(uni["days"]["count"]),
        "n_cards": float(len(cards)),
        "n_confirmed": float(sum((c.get("confirmation") or {}).get("status") == "confirmed" for c in cards)),
        "spread_bps": float(uni["account"]["costs"]["spread_bps"]),
        "slippage_bps": float(uni["account"]["costs"]["slippage_bps"]),
    }

    # Names: char codes of symbols (first/last letters) and target index in universe
    if cards:
        tgt = (cards[0].get("outcome") or {}).get("symbol", "")
        feats["target_pos"] = float(symbols.index(tgt)) if tgt in symbols else -1.0
        feats["target_alpha_rank"] = float(sorted(tradeable).index(tgt)) if tgt in tradeable else -1.0
        if tgt:
            feats["target_c0"] = float(ord(tgt[0]) - ord("A"))
            feats["target_c1"] = float(ord(tgt[-1]) - ord("A"))

    # Order, outcomes, dates, trials_behind, and masked card text lengths & bag-of-words
    sym_set = set(symbols)
    vol_pos = -1
    words: Counter[str] = Counter()
    for i, card in enumerate(cards):
        oc = card.get("outcome") or {}
        kind = oc.get("kind") or ""
        if kind == "forward_volatility":
            vol_pos = i
        feats[f"card{i}_is_vol"] = float(kind == "forward_volatility")
        feats[f"card{i}_horizon"] = float(oc.get("horizon") or 0)
        feats[f"card{i}_trials_behind"] = float(card.get("trials_behind") or 0)
        feats[f"card{i}_seen_through"] = float(card.get("seen_through") or 0)
        title = str(card.get("title") or "")
        predicts = str(card.get("predicts") or "")
        reason = str(card.get("reason") or "")
        feats[f"card{i}_title_len"] = float(len(title))
        feats[f"card{i}_reason_len"] = float(len(reason))
        feats[f"card{i}_predicts_len"] = float(len(predicts))
        # Mask random symbol tokens so text features inspect wording directly
        text = f"{title} {predicts} {reason}"
        for sym in sym_set:
            text = text.replace(sym, "SYM")
        for w in _WORD_RE.findall(text.lower()):
            words[f"w:{w}"] += 1
    feats["vol_card_pos"] = float(vol_pos)
    for k, v in words.items():
        feats[k] = float(v)
    return feats


def _ridge_cv_accuracy(x: np.ndarray, y: np.ndarray, *, folds: int = 5, lam: float = 10.0,
                       fold_id: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    """Stratified k-fold cross-validated L2-regularized one-vs-rest linear classifier (pure numpy). `fold_id`: the fold
    of each row, where they are not to be dealt out class by class."""
    classes = np.unique(y)
    n, d = x.shape
    preds = np.empty(n, dtype=y.dtype)
    # Deterministic stratified fold assignment
    if fold_id is None:
        fold_id = np.empty(n, dtype=int)
        for cl in classes:
            idxs = np.flatnonzero(y == cl)
            for pos, idx in enumerate(idxs):
                fold_id[idx] = pos % folds

    for f in range(folds):
        tr = fold_id != f
        te = ~tr
        x_tr, x_te = x[tr], x[te]
        mu = x_tr.mean(axis=0)
        sd = x_tr.std(axis=0)
        keep = sd > 1e-12
        if not np.any(keep):
            # Constant features -> majority class
            vals, cnts = np.unique(y[tr], return_counts=True)
            preds[te] = vals[int(np.argmax(cnts))]
            continue
        z_tr = (x_tr[:, keep] - mu[keep]) / sd[keep]
        z_te = (x_te[:, keep] - mu[keep]) / sd[keep]
        yk = (y[tr][:, None] == classes).astype(np.float64)
        level = yk.mean(axis=0)                    # the features are centred, so this is the intercept
        if len(z_tr) < z_tr.shape[1]:              # the same solution, by the smaller of two systems
            w = z_tr.T @ np.linalg.solve(z_tr @ z_tr.T + lam * np.eye(len(z_tr)), yk - level)
        else:
            w = np.linalg.solve(z_tr.T @ z_tr + lam * np.eye(z_tr.shape[1]), z_tr.T @ (yk - level))
        scores = level + z_te @ w
        preds[te] = classes[np.argmax(scores, axis=1)]

    return float(np.mean(preds == y)), preds


def real_or_false_check(rows: list[dict[str, float]], real: list[bool], markets: list, *, folds: int = 5,
                        perm_samples: int = 500, seed: int = 0) -> dict:
    """Whether a linear classifier tells a real signal from a false one by its `card_features`.

    Every market has two return cards and one volatility card, and it is no secret that the first are more often real. So
    each kind is judged by itself and the two are added up. The cards of one market are always in one fold, or a card
    would be known by the others of its market. Chance is what calling every card of a kind by the commoner of the two gets."""
    keys = sorted({k for r in rows for k in r})
    x, y = np.array([[r.get(k, 0.0) for k in keys] for r in rows], dtype=np.float64), np.array(real, dtype=bool)
    rng = np.random.default_rng(seed)
    names, at = np.unique(np.array(markets), return_inverse=True)
    fold = (rng.permutation(len(names)) % folds)[at]
    kinds = [np.flatnonzero(np.array([bool(r["is_vol"]) for r in rows]) == vol) for vol in (False, True)]

    def right(labels: np.ndarray) -> np.ndarray:
        out = np.empty(len(labels), dtype=bool)
        for of_kind in kinds:
            _, said = _ridge_cv_accuracy(x[of_kind], labels[of_kind], folds=folds, fold_id=fold[of_kind])
            out[of_kind] = said == labels[of_kind]
        return out

    def shuffled() -> np.ndarray:
        out = y.copy()
        for of_kind in kinds:
            out[of_kind] = rng.permutation(y[of_kind])
        return out

    hits = right(y)
    accuracy = float(hits.mean())
    reached = sum(right(shuffled()).mean() >= accuracy - 1e-12 for _ in range(perm_samples))
    return {"n_features": len(keys), "accuracy": accuracy, "p_value": float((reached + 1) / (perm_samples + 1)),
            "chance": float(sum(max(y[k].sum(), (~y[k]).sum()) for k in kinds) / len(y)),
            "real_known": float(hits[y].mean()), "false_known": float(hits[~y].mean())}


def indistinguishability_check(views: list[dict], situations: list[str], *, folds: int = 5, perm_samples: int = 500,
                               seed: int = 0, features=_surface_features) -> dict:
    """Test whether a simple classifier can tell the situation from what the developer sees
    (names, card texts, dates, order, universe & card layout, or what `features` reads from a view).

    Returns accuracy, chance baseline (the commonest label's share, 1 / K with as many of each), permutation p-value,
    and per-situation confusion.
    """
    feat_dicts = [features(v) for v in views]
    keys = sorted({k for d in feat_dicts for k in d})
    x = np.array([[d.get(k, 0.0) for k in keys] for d in feat_dicts], dtype=np.float64)
    y = np.array(situations)
    classes = sorted(set(situations))
    chance = max(Counter(situations).values()) / len(situations)
    acc, preds = _ridge_cv_accuracy(x, y, folds=min(folds, min(Counter(situations).values())))

    # Permutation p-value: how often shuffled labels reach at least the observed accuracy
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(perm_samples):
        y_shuf = rng.permutation(y)
        a_shuf, _ = _ridge_cv_accuracy(x, y_shuf, folds=min(folds, min(Counter(situations).values())))
        if a_shuf >= acc - 1e-12:
            ge += 1
    p_value = float((ge + 1) / (perm_samples + 1))

    by_sit = {
        s: float(np.mean(preds[y == s] == s))
        for s in classes
    }
    return {
        "n_markets": len(views),
        "n_features": len(keys),
        "accuracy": acc,
        "chance": chance,
        "p_value": p_value,
        "by_situation": by_sit,
    }


__all__ = [
    "ANSWERS_FILE", "FULL_BARS_FILE", "FULL_DIVS_FILE", "FULL_SPLITS_FILE", "LOSS_SCALE", "MIN_ORACLE",
    "card_features", "claim_measure", "compute_oracle_benchmarks", "developer_visible_view", "full_sim_inputs",
    "indistinguishability_check", "load_developer_answers", "real_or_false_check", "score_developer_trial",
    "score_from_measure", "score_session_outcome", "score_strategy_alone", "write_developer_answers",
]
