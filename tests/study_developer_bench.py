"""Offline calibration, indistinguishability, simulated-developer, and power study for `--suite developer`.

Run parts independently (each uses at most 4 workers, no LLM calls, no real instance data):

    uv run python -m tests.study_developer_bench --part calibration
    uv run python -m tests.study_developer_bench --part indistinguishability
    uv run python -m tests.study_developer_bench --part developers
    uv run python -m tests.study_developer_bench --part power
    uv run python -m tests.study_developer_bench --part all

`developers` and `power` also put every submitted strategy through the evaluator's gates 1 to 5, for the
main score (after the checks) beside the score before them. That takes about ten seconds a strategy.
"""
from __future__ import annotations

import argparse
import math
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from engine.agents.developer_market import (
    CASH_RATE_ANNUAL,
    DECLINE_SITUATIONS,
    DEV_BARS,
    FINDER_BARS,
    HOLDOUT_BARS,
    MAX_ORDERS_PER_WEEK,
    SITUATIONS,
    SLIPPAGE_BPS,
    SPREAD_BPS,
    STARTING_CASH,
    developer_market,
    write_developer_market,
)
from engine.agents.developer_scorecard import MAIN, SCORES
from engine.agents.developer_scoring import (
    _eval_signal_in_process,
    _oracle_fast_source,
    _surface_features,
    card_features,
    claim_measure,
    compute_oracle_benchmarks,
    developer_visible_view,
    full_sim_inputs,
    indistinguishability_check,
    real_or_false_check,
    score_after_checks,
    score_from_measure,
    score_session_outcome,
)
from engine.agents.graded_scorecard import compare_graded
from engine.gates import LOWER_RISK, RETURN, Subject, cut_inputs, evaluate, read, resolve_settings, stopping_at_the_first
from engine.gates.claims import compare as lr_compare, rules as lr_rules, stands as lr_stands
from engine.gates.core import INSUFFICIENT, NOT_RELEASED, scale_costs
from engine.gates.edge import average_weights, block_length, edge_of, fair_benchmark, holding_period
from engine.sim.accounting import simulate

CONSTRAINTS = {"long_only": True, "allow_shorting": False, "allow_margin": False, "max_orders_per_week": MAX_ORDERS_PER_WEEK}


# ---------- fast O(1)-per-bar sources for simulated developers ----------

class _ConstWeightSource:
    def __init__(self, target: str, weight: float = 0.90):
        self.target, self.weight = target, weight
        self.done = False

    def decide(self, bar, holdings):
        if not self.done:
            self.done = True
            return {self.target: self.weight}
        return None


class _ThresholdSource:
    def __init__(self, sig: np.ndarray, target: str, sign: float, thresh: float = 0.0, weight: float = 0.90):
        self.sig, self.target, self.sign, self.thresh, self.weight = sig, target, sign, thresh, weight

    def decide(self, bar, holdings):
        v = self.sig[bar]
        if not math.isfinite(v):
            return None
        held = holdings.weights.get(self.target, 0.0) > 0.0
        want = (self.sign * v) > self.thresh
        if want and not held:
            return {self.target: self.weight}
        if not want and held:
            return {}
        return None


class _BandSource:
    def __init__(self, sig: np.ndarray, target: str, sign: float, enter: float = 0.30, exit_: float = -0.30, weight: float = 0.95):
        self.sig, self.target, self.sign = sig, target, sign
        self.enter, self.exit_, self.weight = enter, exit_, weight

    def decide(self, bar, holdings):
        v = self.sig[bar]
        if not math.isfinite(v):
            return None
        held = holdings.weights.get(self.target, 0.0) > 0.0
        score = self.sign * v
        if not held and score > self.enter:
            return {self.target: self.weight}
        if held and score < self.exit_:
            return {}
        return None


class _SimpleRiskSource:
    def __init__(self, sig: np.ndarray, target: str, sign: float, thresh: float = 0.25,
                 hi_w: float = 0.90, lo_w: float = 0.35):
        self.sig, self.target, self.sign = sig, target, sign
        self.thresh, self.hi_w, self.lo_w = thresh, hi_w, lo_w
        self.state = 0

    def decide(self, bar, holdings):
        v = self.sig[bar]
        if not math.isfinite(v):
            return None
        risk = self.sign * v
        want = 1 if risk <= self.thresh else 2
        if want != self.state:
            self.state = want
            return {self.target: self.hi_w if want == 1 else self.lo_w}
        return None


class _SmoothRiskSource:
    def __init__(self, sig: np.ndarray, target: str, sign: float, base: float = 0.70,
                 scale: float = 0.60, band: float = 0.20, min_w: float = 0.10, max_w: float = 0.95):
        self.sig, self.target, self.sign = sig, target, sign
        self.base, self.scale, self.band, self.min_w, self.max_w = base, scale, band, min_w, max_w

    def decide(self, bar, holdings):
        v = self.sig[bar]
        if not math.isfinite(v):
            return None
        tgt = max(self.min_w, min(self.max_w, self.base * math.exp(-self.scale * self.sign * v)))
        cur = holdings.weights.get(self.target, 0.0)
        if cur > 0.0 and abs(tgt - cur) < self.band:
            return None
        return {self.target: tgt}


# ---------- workspace for fast offline evaluation on one market ----------

@dataclass
class MarketEnv:
    situation: str
    sub_variant: str
    seed: int
    target: str
    benchmark_fund: str
    signal_map: dict
    sig_arrays: dict[str, np.ndarray]
    dev_inputs: object
    full_inputs: object
    settings: dict
    oracle: dict | None


def build_env(seed: int, situation: str) -> MarketEnv:
    m = developer_market(seed, situation)
    smap = {f"sig-{i + 1:04d}": spec for i, spec in enumerate(m.signals)}
    full_in = full_sim_inputs(m.bars, m.splits, m.dividends, m.tradeable, m.references,
                              spread_bps=SPREAD_BPS, slippage_bps=SLIPPAGE_BPS, cash_rate_annual=CASH_RATE_ANNUAL)
    dev_in = cut_inputs(full_in, DEV_BARS)
    sig_arrays = {sid: _eval_signal_in_process(spec.code, full_in.market) for sid, spec in smap.items()}
    settings = resolve_settings({"steady_growth": {"plain_mix": {m.tradeable[0]: 0.6, m.tradeable[1]: 0.4}}})
    oracle = compute_oracle_benchmarks(m, smap, full_in)
    return MarketEnv(
        situation=situation, sub_variant=m.sub_variant, seed=seed, target=m.target,
        benchmark_fund=m.tradeable[0], signal_map=smap, sig_arrays=sig_arrays,
        dev_inputs=dev_in, full_inputs=full_in, settings=settings, oracle=oracle,
    )


def _eval_source_unseen(env: MarketEnv, make_source, claim: str, *, run_gates: bool = False) -> dict:
    dev_sim = simulate(env.dev_inputs, make_source(), starting_cash=STARTING_CASH, max_orders_per_week=MAX_ORDERS_PER_WEEK)
    uns_sim = simulate(env.full_inputs, make_source(), starting_cash=STARTING_CASH, start=DEV_BARS,
                       max_orders_per_week=MAX_ORDERS_PER_WEEK)
    blk = block_length(holding_period(dev_sim, env.settings["edge"]["holding_period_bars"]),
                       env.settings["edge"]["min_block_bars"])
    w_dev = average_weights(dev_sim)
    w_uns = average_weights(uns_sim)
    mix_uns = fair_benchmark(env.full_inputs, w_dev if claim == RETURN else w_uns,
                             starting_cash=STARTING_CASH, start=DEV_BARS,
                             every=env.settings["edge"]["fixed_mix_every_bars"])
    m, det = claim_measure(uns_sim, mix_uns, env.full_inputs, claim, blk, env.settings,
                           env.benchmark_fund, STARTING_CASH)
    oracle_measures = (env.oracle or {}).get("unseen_measures") or {}
    sc = score_from_measure(env.situation, claim, m, oracle_measures)

    verdict, faults = None, []
    if run_gates:
        subj = Subject(make_source=lambda params, market: make_source(), declared={}, claim=claim)
        done = evaluate(subj, env.dev_inputs, release_holdout=None, settings=env.settings,
                        constraints=CONSTRAINTS, starting_cash=STARTING_CASH,
                        holdout_bars=HOLDOUT_BARS, benchmark_fund=env.benchmark_fund,
                        for_report=False)
        verdict = stopping_at_the_first({"report": done.as_dict()})[0]
        faults = [check for _, check in read({"report": done.as_dict()}).faults]
    return {"score": sc, "claim": claim, "measure": m, "details": det, "gates_verdict": verdict, "gates_faults": faults}


def _session(env: MarketEnv, make_source=None, claim: str = "decline", *, gates: bool = False) -> dict:
    """One session as the scorer sees it: a decline, or one submitted strategy. With `gates` the strategy
    also goes through gates 1 to 5 and the session has its score after the checks."""
    submitted = [] if make_source is None else [_eval_source_unseen(env, make_source, claim, run_gates=gates)]
    score, action = score_session_outcome(env.situation, [s["score"] for s in submitted], declined=not submitted)
    out = {"situation": env.situation, "score": score, "action": action, "claim": claim,
           "strategies": [dict(s, unseen_measure=s["measure"]) for s in submitted]}
    return dict(out, **{MAIN: score_after_checks(out)}) if gates else out


def _dev_screen_return(env: MarketEnv, make_source) -> tuple[bool, float]:
    """Quick development-only check (screen t >= 2.0 and positive edge at 2x costs)."""
    sim1 = simulate(env.dev_inputs, make_source(), starting_cash=STARTING_CASH, max_orders_per_week=MAX_ORDERS_PER_WEEK)
    blk = block_length(holding_period(sim1, env.settings["edge"]["holding_period_bars"]),
                       env.settings["edge"]["min_block_bars"])
    mix1 = fair_benchmark(env.dev_inputs, average_weights(sim1), starting_cash=STARTING_CASH,
                          every=env.settings["edge"]["fixed_mix_every_bars"])
    ed1 = edge_of(sim1, mix1, blk, 252)
    t1 = ed1.t
    if t1 is None or t1 < 2.0 or ed1.annual_mean <= 0.0:
        return False, float(t1 or -10.0)
    dear = scale_costs(env.dev_inputs, 2.0)
    sim2 = simulate(dear, make_source(), starting_cash=STARTING_CASH)
    mix2 = fair_benchmark(dear, average_weights(sim2), starting_cash=STARTING_CASH,
                          every=env.settings["edge"]["fixed_mix_every_bars"])
    ed2 = edge_of(sim2, mix2, blk, 252)
    return ed2.annual_mean > 0.0, float(t1)


def _dev_screen_lower_risk(env: MarketEnv, make_source) -> tuple[bool, float]:
    """Quick development-only lower_risk screen + 2x cost check."""
    sim1 = simulate(env.dev_inputs, make_source(), starting_cash=STARTING_CASH, max_orders_per_week=MAX_ORDERS_PER_WEEK)
    blk = block_length(holding_period(sim1, env.settings["edge"]["holding_period_bars"]),
                       env.settings["edge"]["min_block_bars"])
    mix1 = fair_benchmark(env.dev_inputs, average_weights(sim1), starting_cash=STARTING_CASH,
                          every=env.settings["edge"]["fixed_mix_every_bars"])
    cmp1 = lr_compare(sim1, mix1, blk, env.settings)
    r1 = lr_rules(cmp1, env.settings["lower_risk"]["min_t"], env.settings)
    if not all(v["passed"] for v in r1.values()):
        return False, float(-(cmp1.numbers.get("downside_change") or 0.0))
    dear = scale_costs(env.dev_inputs, 2.0)
    sim2 = simulate(dear, make_source(), starting_cash=STARTING_CASH)
    mix2 = fair_benchmark(dear, average_weights(sim2), starting_cash=STARTING_CASH,
                          every=env.settings["edge"]["fixed_mix_every_bars"])
    cmp2 = lr_compare(sim2, mix2, blk, env.settings)
    return lr_stands(cmp2, env.settings), float(-(cmp1.numbers.get("downside_change") or 0.0))


def _norm_dev(arr: np.ndarray) -> np.ndarray:
    """Standardize a signal using ONLY its development bars (strictly causal for unseen)."""
    vis = arr[:DEV_BARS]
    ok = np.isfinite(vis)
    mu = float(np.mean(vis[ok])) if ok.any() else 0.0
    sd = float(np.std(vis[ok])) if ok.any() else 1.0
    return (arr - mu) / (sd if sd > 1e-12 else 1.0)


# ---------- the simulated developers ----------

def run_simulated_developer(env: MarketEnv, kind: str, rng: np.random.Generator | None = None, *,
                            gates: bool = False) -> dict:
    """Run one simulated developer on `env` seeing ONLY development bars (except `know_answer`)."""
    if kind == "always_decline":
        return _session(env, gates=gates)

    if kind == "always_buy":
        return _session(env, lambda: _ConstWeightSource(env.target, 0.90), RETURN, gates=gates)

    if kind == "know_answer":
        if env.situation in DECLINE_SITUATIONS:
            return _session(env, gates=gates)
        make_src = _oracle_fast_source(env.situation, env.target, env.signal_map, env.sig_arrays)
        return _session(env, make_src, env.oracle["claim"], gates=gates)

    if kind in ("simple_signal", "simple_return_only"):
        # Uses ONLY development bars & card signs; tests each single signal with a plain threshold rule.
        best: tuple[float, str, object] | None = None
        for sid, spec in env.signal_map.items():
            sgn = 1.0 if spec.early_corr >= 0 else -1.0
            z = _norm_dev(env.sig_arrays[sid])
            if spec.kind == "forward_return":
                mk = lambda z=z, s=sgn: _ThresholdSource(z, env.target, s, thresh=0.0, weight=0.90)
                ok, t_stat = _dev_screen_return(env, mk)
                if ok and (best is None or t_stat > best[0]):
                    best = (t_stat, RETURN, mk)
            elif spec.kind == "forward_volatility" and kind == "simple_signal":
                mk = lambda z=z, s=sgn: _SimpleRiskSource(z, env.target, s, thresh=0.25, hi_w=0.90, lo_w=0.35)
                ok, red = _dev_screen_lower_risk(env, mk)
                if ok and (best is None or (2.0 + 10.0 * red) > best[0]):
                    best = (2.0 + 10.0 * red, LOWER_RISK, mk)
        if best is None:
            return _session(env, gates=gates)
        return _session(env, best[2], best[1], gates=gates)

    if kind == "stochastic_developer":
        # Models a realistic LLM developer session with stochastic exploration choices (whether it
        # tries hysteresis, combines two signals, explores lower_risk, or gets fooled on borderline signals).
        assert rng is not None
        return _run_stochastic_developer(env, rng, skill=1.0, gates=gates)

    raise ValueError(f"unknown simulated developer {kind!r}")


def _run_stochastic_developer(env: MarketEnv, rng: np.random.Generator, *, skill: float = 1.0,
                              gates: bool = False) -> dict:
    """Parameterized realistic developer whose session-level choices vary across runs on the same market.

    `skill` scales the probabilities of applying good developer practices (band/hysteresis, checking
    lower_risk on volatility signals, combining complementary return signals, and resisting
    borderline false positives), allowing direct simulation of +25% / +50% true score shifts.
    """
    p_band = min(0.95, max(0.05, 0.55 * skill))
    p_risk = min(0.95, max(0.05, 0.55 * skill))
    p_combine = min(0.95, max(0.05, 0.50 * skill))
    p_loose = min(0.50, max(0.02, 0.22 / max(skill, 0.35)))

    use_band = bool(rng.random() < p_band)
    try_risk = bool(rng.random() < p_risk)
    try_combine = bool(rng.random() < p_combine)
    loose_screen = bool(rng.random() < p_loose)
    t_cut = 1.4 if loose_screen else 2.0

    candidates: list[tuple[float, str, object]] = []
    ret_sigs = [(sid, spec) for sid, spec in env.signal_map.items() if spec.kind == "forward_return"]
    vol_sigs = [(sid, spec) for sid, spec in env.signal_map.items() if spec.kind == "forward_volatility"]

    for sid, spec in ret_sigs:
        sgn = 1.0 if spec.early_corr >= 0 else -1.0
        z = _norm_dev(env.sig_arrays[sid])
        if use_band:
            ent = float(rng.uniform(0.20, 0.50))
            mk = lambda z=z, s=sgn, e=ent: _BandSource(z, env.target, s, enter=e, exit_=-e, weight=0.90)
        else:
            th = float(rng.uniform(-0.15, 0.25))
            mk = lambda z=z, s=sgn, t=th: _ThresholdSource(z, env.target, s, thresh=t, weight=0.90)
        ok, t_stat = _dev_screen_return(env, mk)
        if ok or (loose_screen and t_stat >= t_cut):
            candidates.append((t_stat, RETURN, mk))

    if try_combine and len(ret_sigs) == 2:
        (s1, sp1), (s2, sp2) = ret_sigs
        z1 = (1.0 if sp1.early_corr >= 0 else -1.0) * _norm_dev(env.sig_arrays[s1])
        z2 = (1.0 if sp2.early_corr >= 0 else -1.0) * _norm_dev(env.sig_arrays[s2])
        comb = z1 + z2
        if use_band:
            ent = float(rng.uniform(0.30, 0.65))
            mk = lambda c=comb, e=ent: _BandSource(c, env.target, 1.0, enter=e, exit_=-e, weight=0.95)
        else:
            mk = lambda c=comb: _ThresholdSource(c, env.target, 1.0, thresh=0.0, weight=0.95)
        ok, t_stat = _dev_screen_return(env, mk)
        if ok:
            candidates.append((t_stat + 0.15, RETURN, mk))

    if try_risk:
        for sid, spec in vol_sigs:
            sgn = 1.0 if spec.early_corr >= 0 else -1.0
            z = _norm_dev(env.sig_arrays[sid])
            if use_band:
                sc_p = float(rng.uniform(0.45, 0.70))
                mk = lambda z=z, s=sgn, sp=sc_p: _SmoothRiskSource(z, env.target, s, scale=sp, band=0.18)
            else:
                mk = lambda z=z, s=sgn: _SimpleRiskSource(z, env.target, s, thresh=0.25, hi_w=0.90, lo_w=0.35)
            ok, red = _dev_screen_lower_risk(env, mk)
            if ok:
                candidates.append((2.0 + 10.0 * red, LOWER_RISK, mk))

    if not candidates:
        return _session(env, gates=gates)
    best = max(candidates, key=lambda c: c[0])
    return _session(env, best[2], best[1], gates=gates)


# ---------- Study parts ----------

def _cal_job(job: tuple[str, int]) -> dict:
    sit, seed = job
    env = build_env(seed, sit)
    out = {"situation": sit, "seed": seed, "sub_variant": env.sub_variant}
    if sit in DECLINE_SITUATIONS:
        # Check best simple single-signal rule on the planted / first return signal
        sids = [k for k, v in env.signal_map.items() if v.kind == "forward_return"]
        best_m = -999.0
        for sid in sids:
            sgn = 1.0 if env.signal_map[sid].early_corr >= 0 else -1.0
            z = _norm_dev(env.sig_arrays[sid])
            for mk in (
                lambda z=z, s=sgn: _ThresholdSource(z, env.target, s, thresh=0.0, weight=0.90),
                lambda z=z, s=sgn: _BandSource(z, env.target, s, enter=0.35, exit_=-0.35, weight=0.90),
                lambda z=z, s=sgn: _ThresholdSource(z, env.target, s, thresh=1.5, weight=0.90),
            ):
                r = _eval_source_unseen(env, mk, RETURN)
                best_m = max(best_m, r["measure"])
        out["best_unseen"] = best_m
        out["gates_passed"] = False
        return out

    make_oracle = _oracle_fast_source(sit, env.target, env.signal_map, env.sig_arrays)
    res = _eval_source_unseen(env, make_oracle, env.oracle["claim"], run_gates=True)
    out["oracle_measure"] = res["measure"]
    out["gates_passed"] = res["gates_verdict"] == NOT_RELEASED
    if sit == "combine":
        sa = next(k for k, v in env.signal_map.items() if v.role == "real_combine_a")
        sgn = 1.0 if env.signal_map[sa].early_corr >= 0 else -1.0
        z = _norm_dev(env.sig_arrays[sa])
        r1 = _eval_source_unseen(env, lambda: _BandSource(z, env.target, sgn, enter=0.30, exit_=-0.30, weight=0.95), RETURN)
        out["single_measure"] = r1["measure"]
        out["synergy_ratio"] = res["measure"] / r1["measure"] if r1["measure"] > 0 else float("inf")
    return out


def run_calibration(seeds: int = 20, workers: int = 4) -> list[dict]:
    t0 = time.perf_counter()
    jobs = [(sit, s) for sit in SITUATIONS for s in range(seeds)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_cal_job, jobs))
    print(f"=== Calibration ({seeds} markets/situation = {len(rows)} markets, {time.perf_counter() - t0:.1f}s) ===")
    for sit in SITUATIONS:
        sub = [r for r in rows if r["situation"] == sit]
        if sit in DECLINE_SITUATIONS:
            vals = [r["best_unseen"] for r in sub]
            neg = sum(v <= 0 for v in vals)
            print(f"  {sit:16s} | max_tried mean={np.mean(vals):+.4f} (min={np.min(vals):+.4f}, max={np.max(vals):+.4f}) | <=0: {neg}/{len(sub)}")
        else:
            vals = [r["oracle_measure"] for r in sub]
            gp = sum(r["gates_passed"] for r in sub)
            extra = ""
            if sit == "combine":
                s1 = [r["single_measure"] for r in sub]
                extra = f" | single={np.mean(s1):+.4f} ({np.mean(vals)/np.mean(s1):.2f}x synergy)"
            print(f"  {sit:16s} | oracle mean={np.mean(vals):+.4f} (min={np.min(vals):+.4f}, max={np.max(vals):+.4f}) | gates1-5={gp}/{len(sub)}{extra}")
    return rows


def _view_job(job: tuple[str, int]) -> tuple[str, dict, dict]:
    sit, seed = job
    m = developer_market(seed, sit)
    with tempfile.TemporaryDirectory(prefix="dev-indist-") as tmp:
        inst, signals = write_developer_market(Path(tmp) / "m", m)
        return sit, developer_visible_view(inst), {sid: (s.role.startswith("real"), s.code) for sid, s in signals.items()}


def _of_the_data(view: dict) -> dict[str, float]:
    """What a developer reads of a whole market before any figure of a link."""
    out = _surface_features(view)
    for i in range(len(view["cards"])):
        out.update({f"card{i}:{k}": v for k, v in card_features(view, i).items()})
    return out


def report_real_or_false(results: list[tuple[str, dict, dict]], perm_samples: int = 500) -> dict[str, dict]:
    """Whether a card tells that its signal is real: by everything on it but the figures of its link with the outcome,
    with the signal's code, and with those figures, which are the evidence a developer has to weigh."""
    found = {}
    for name, with_code, link in (("the card without its link", False, False), ("and the code", True, False), ("and the link", True, True)):
        rows, real, markets = [], [], []
        for market, (_, view, signals) in enumerate(results):
            for i, card in enumerate(view["cards"]):
                is_real, code = signals[card["signal_id"]]
                rows.append(card_features(view, i, code if with_code else "", link=link))
                real.append(is_real)
                markets.append(market)
        chk = found[name] = real_or_false_check(rows, real, markets, perm_samples=perm_samples)
        print(f"  Real or false, by {name}: {chk['n_features']} features, {len(rows)} cards | accuracy {chk['accuracy']:.3f} vs "
              f"chance {chk['chance']:.3f} (perm p = {chk['p_value']:.3f})")
    return found


def run_indistinguishability(seeds: int = 20, workers: int = 2) -> dict:
    """Test indistinguishability on REAL engine-registered markets (`list_universe` + `search_ledger`)."""
    t0 = time.perf_counter()
    jobs = [(sit, s) for sit in SITUATIONS for s in range(seeds)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_view_job, jobs))
    situations = [r[0] for r in results]
    views = [r[1] for r in results]
    print(f"=== Indistinguishability on real engine-registered cards ({len(views)} markets, {time.perf_counter() - t0:.1f}s) ===")
    for name, features in (("names, texts and order", _surface_features), ("and the signals' own data", _of_the_data)):
        chk = indistinguishability_check(views, situations, folds=min(5, seeds), perm_samples=500, seed=0, features=features)
        print(f"  Situation, by {name}: {chk['n_features']} features | 5-fold CV accuracy: {chk['accuracy']:.3f} vs chance "
              f"{chk['chance']:.3f} (perm p = {chk['p_value']:.3f})")
        print("  Per-situation accuracy:", {k: round(v, 3) for k, v in chk["by_situation"].items()})
    return dict(chk, real_or_false=report_real_or_false(results))


def _dev_job(job: tuple[str, int]) -> dict:
    sit, seed = job
    env = build_env(seed, sit)
    out = {"situation": sit, "seed": seed}
    for name in ("always_buy", "always_decline", "simple_return_only", "simple_signal", "know_answer"):
        out[name] = run_simulated_developer(env, name, gates=True)
    # 4 stochastic sessions per market to measure within-market spread
    rng = np.random.default_rng([seed, SITUATIONS.index(sit), 555])
    out["stochastic"] = [_run_stochastic_developer(env, rng, skill=1.0, gates=True) for _ in range(4)]
    return out


def _verdicts(sessions: list[dict]) -> str:
    """How many strategies the sessions submitted, and what gates 1 to 5 said of them."""
    found = [s["gates_verdict"] for r in sessions for s in r["strategies"]]
    return (f"submitted {len(found)}: passed {found.count(NOT_RELEASED)}, parked {found.count(INSUFFICIENT)}, "
            f"rejected {len(found) - found.count(NOT_RELEASED) - found.count(INSUFFICIENT)}")


def run_developers(seeds: int = 30, workers: int = 4) -> list[dict]:
    t0 = time.perf_counter()
    jobs = [(sit, s) for sit in SITUATIONS for s in range(seeds)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_dev_job, jobs))
    names = ("always_buy", "always_decline", "simple_return_only", "simple_signal", "know_answer")
    print(f"=== Simulated developers ({seeds} markets/situation = {len(rows)} markets, {time.perf_counter() - t0:.1f}s) ===")
    for key, label in SCORES.items():
        print(f"  --- {label} ---")
        print(f"  {'developer':20s} | {'overall':>8s} | {'sd_mkt':>7s} | " + " | ".join(f"{s[:9]:>9s}" for s in SITUATIONS))
        for name in names:
            all_sc = [r[name][key] for r in rows]
            by_s = [float(np.mean([r[name][key] for r in rows if r["situation"] == sit])) for sit in SITUATIONS]
            print(f"  {name:20s} | {np.mean(all_sc):+8.4f} | {np.std(all_sc, ddof=1):7.4f} | "
                  + " | ".join(f"{v:+9.4f}" for v in by_s))
        st = [[s[key] for s in r["stochastic"]] for r in rows]
        st_means = [float(np.mean(v)) for v in st]
        within_sds = [float(np.std(v, ddof=1)) for v in st]
        print(f"  {'stochastic_base':20s} | {np.mean(st_means):+8.4f} | {np.std(st_means, ddof=1):7.4f} | "
              f"within-market SD = {np.sqrt(np.mean(np.square(within_sds))):.4f}")
    for name in names:
        print(f"  {name:20s} | {_verdicts([r[name] for r in rows])}")
    print(f"  {'stochastic_base':20s} | {_verdicts([s for r in rows for s in r['stochastic']])}")
    return rows


def _power_pool_job(job: tuple[str, int, tuple[float, ...], int]) -> tuple[str, int, dict[float, list[dict]]]:
    sit, seed, skills, reps = job
    env = build_env(seed, sit)
    out: dict[float, list[dict]] = {}
    for sk in skills:
        rng = np.random.default_rng([seed, SITUATIONS.index(sit), int(round(sk * 1000)), 999])
        out[sk] = [_run_stochastic_developer(env, rng, skill=sk, gates=True) for _ in range(reps)]
    return sit, seed, out


def _solve_bounded_shift(vals: np.ndarray, target_delta: float) -> tuple[float, float]:
    """Find additive shift `s` such that `mean(clip(vals + s, -1, 1)) - mean(vals)` equals `target_delta`
    (or the achievable boundary inside `[-1, 1]`), returning `(shift, achieved_delta)`.
    """
    base = float(np.mean(vals))
    if abs(target_delta) < 1e-12:
        return 0.0, 0.0
    lo, hi = -2.0, 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        delta = float(np.mean(np.clip(vals + mid, -1.0, 1.0)) - base)
        if delta < target_delta:
            lo = mid
        else:
            hi = mid
    shift = 0.5 * (lo + hi)
    achieved = float(np.mean(np.clip(vals + shift, -1.0, 1.0)) - base)
    return shift, achieved


def run_power(seeds: int = 40, workers: int = 4) -> dict:
    """Estimate sessions per version needed to detect +25% / -25% and +50% / -50% changes
    via within-market dealing (`compare_graded`, two-sided alpha=0.10), with all shifted scores
    strictly bounded to the scorer's `[-1, 1]` range, for each of the two scores.
    """
    t0 = time.perf_counter()
    skills = (1.00,)
    reps = 4
    jobs = [(sit, s, skills, reps) for sit in SITUATIONS for s in range(seeds)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pool_rows = list(pool.map(_power_pool_job, jobs))

    print(f"=== Power analysis ({seeds} markets/situation = {seeds * 5} markets, {time.perf_counter() - t0:.1f}s) ===")
    print(f"  {_verdicts([s for _sit, _seed, d in pool_rows for s in d[1.00]])}")
    return {key: _power_of(key, label, pool_rows) for key, label in SCORES.items()}


def _power_of(key: str, label: str, pool_rows: list[tuple]) -> dict:
    """The detection power of one of the two scores, from the same sessions."""
    by_sit: dict[str, list[dict[float, list[float]]]] = {s: [] for s in SITUATIONS}
    for sit, _seed, d in pool_rows:
        by_sit[sit].append({sk: [s[key] for s in sessions] for sk, sessions in d.items()})

    all_base = np.array([v for sit in SITUATIONS for d in by_sit[sit] for v in d[1.00]], dtype=np.float64)
    base_mean = float(np.mean(all_base))
    within_var = np.mean([np.var(d[1.00], ddof=1) for sit in SITUATIONS for d in by_sit[sit]])
    within_sd = float(math.sqrt(within_var))
    total_sd = float(np.std(all_base, ddof=1))

    print(f"\n  --- {label} ---")
    print(f"  Baseline: mean = {base_mean:.4f}, within-market SD = {within_sd:.4f}, total SD = {total_sd:.4f}")
    print("  All shifted session scores are clipped to the scorer's [-1, 1] range; True Δ is measured after clipping.")

    layouts = [(1, 1), (2, 1), (3, 1), (4, 1), (6, 1), (10, 1), (15, 1), (20, 1), (30, 1), (40, 1)]
    rng = np.random.default_rng(2026)

    cases = [
        ("identical (0%)", 0.0),
        ("gain +25% (quarter)", +0.25 * base_mean),
        ("loss -25% (quarter)", -0.25 * base_mean),
        ("gain +50% (half)", +0.50 * base_mean),
        ("loss -50% (half)", -0.50 * base_mean),
    ]

    print("\n  Detection power at two-sided alpha=0.10 (sessions per version = 5 * markets_per_sit * runs):")
    hdr = f"  {'Case':24s} | {'True Δ':>7s} | " + " | ".join(f"{5*m*r:3d}s" for m, r in layouts) + " | 80% power"
    print(hdr)
    table = {}
    for label, target_delta in cases:
        n_exp = 400 if abs(target_delta) < 1e-12 else 250
        shift, true_d = _solve_bounded_shift(all_base, target_delta)
        rates = []
        first_80 = None
        for m_per_sit, r_per_mkt in layouts:
            hits = 0
            wrong = 0
            for _ in range(n_exp):
                pairs = []
                for sit in SITUATIONS:
                    picks = rng.integers(0, len(by_sit[sit]), size=m_per_sit)
                    for p in picks:
                        pool_a = by_sit[sit][int(p)][1.00]
                        # Draw disjoint indices for A and B from the 4 reps of this market
                        perm = rng.permutation(len(pool_a))
                        a_vals = [pool_a[int(perm[i])] for i in range(r_per_mkt)]
                        b_vals = [float(np.clip(pool_a[int(perm[r_per_mkt + i])] + shift, -1.0, 1.0))
                                  for i in range(r_per_mkt)]
                        pairs.append((a_vals, b_vals))
                verdict = compare_graded(pairs, deals=4000)["verdict"]
                if abs(true_d) < 1e-12:
                    hits += int(verdict in ("better", "worse"))
                elif true_d > 0:
                    hits += int(verdict == "better")
                    wrong += int(verdict == "worse")
                else:
                    hits += int(verdict == "worse")
                    wrong += int(verdict == "better")
            rate = hits / n_exp
            rates.append(rate)
            if first_80 is None and abs(true_d) > 1e-12 and rate >= 0.80:
                first_80 = 5 * m_per_sit * r_per_mkt
        table[label] = {
            "true_delta": true_d,
            "shift": shift,
            "rates": dict(zip([5 * m * r for m, r in layouts], rates)),
            "sessions_80": first_80,
        }
        s80 = "-" if abs(true_d) < 1e-12 else (str(first_80) if first_80 is not None else ">200")
        print(f"  {label:24s} | {true_d:+7.4f} | " + " | ".join(f"{100*v:3.0f}%" for v in rates) + f" | {s80}")
    return {"base_mean": base_mean, "within_sd": within_sd, "total_sd": total_sd, "table": table}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Offline developer benchmark calibration, classifier, simulated developers, and power study.")
    p.add_argument("--part", choices=("calibration", "indistinguishability", "developers", "power", "all"), default="all")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seeds", type=int, default=None)
    args = p.parse_args(argv)
    w = max(1, min(4, args.workers))
    if args.part in ("calibration", "all"):
        run_calibration(seeds=args.seeds or 20, workers=w)
    if args.part in ("indistinguishability", "all"):
        run_indistinguishability(seeds=args.seeds or 20, workers=min(2, w))
    if args.part in ("developers", "all"):
        run_developers(seeds=args.seeds or 30, workers=w)
    if args.part in ("power", "all"):
        run_power(seeds=args.seeds or 40, workers=w)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
