"""Offline calibration, price-only ceiling, useless-series null check, scripted finders,
and detection power study for `--suite sources`.

Run each part (uses at most 4 workers, no LLM calls, no real data):

    uv run python -m tests.study_sources_bench --part calibration
    uv run python -m tests.study_sources_bench --part price_only
    uv run python -m tests.study_sources_bench --part useless
    uv run python -m tests.study_sources_bench --part finders
    uv run python -m tests.study_sources_bench --part power
    uv run python -m tests.study_sources_bench --part all
"""
from __future__ import annotations

import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from engine.agents.bench import write_answers
from engine.agents.graded_market import _bars_of, _pct
from engine.agents.graded_scorecard import compare_graded
from engine.agents.scoring import load_answers, reference_series
from engine.agents.sources_market import (
    BARS,
    HELD_BACK,
    KINDS,
    LATE_START,
    PRICE_KINDS,
    SERIES_KINDS,
    TIERS,
    SourcesMarket,
    observable,
    sources_market,
)
from engine.agents.sources_scorecard import add_sources_scores
from engine.agents.sources_scoring import price_controls, sources_judge
from engine.confirmation import CONFIRMED, confirmation
from engine.groups import daily_correlations, date_range
from engine.heldback import judge as heldback_judge, stretch as heldback_stretch
from engine.measure import partial_spearman, rank, spearman
from engine.outcomes import GroupSpec, OutcomeSpec, baseline_values, outcome_values, trailing_volatility
from engine.runner import JobData

CAP = BARS - HELD_BACK


def _build_markets(m: SourcesMarket, *, include_series: bool = True):
    """Build (full_market, finder_market) via JobData so placed series match the real runner."""
    ser = m.series if include_series else None
    ser_names = sorted(m.catalogue) if include_series else []
    full = JobData.from_frames(m.bars, m.splits, m.dividends, "disguised", ser, ser_names).market()
    cap_day = int(m.days[CAP - 1])
    ser_vis = m.series[m.series["known_date"] <= cap_day] if include_series else None
    finder = JobData.from_frames(
        m.bars[m.bars["date"] <= cap_day], m.splits, m.dividends, "disguised", ser_vis, ser_names,
    ).market()
    return full, finder


def _excess_stretch(market, values: np.ndarray, spec: OutcomeSpec, start: int):
    """The stretch with what the outcome's yardstick leaves of the signal's and the outcome's
    ranks in place of both, as in `partial_spearman`."""
    base = baseline_values(market, spec)
    y = outcome_values(market, spec)
    st = heldback_stretch(market, np.where(np.isfinite(base), values, np.nan), spec, start)
    use = np.isfinite(values) & np.isfinite(y) & np.isfinite(base) & (np.arange(len(y)) >= start)
    design = np.column_stack([np.ones(use.sum()), rank(base[use])])
    rx, ry = (r - design @ np.linalg.lstsq(design, r, rcond=None)[0] for r in (rank(st.values), rank(st.outcomes)))
    return replace(st, values=rx, outcomes=ry)


def _confirm_single(values: np.ndarray, finder_data, full_data, spec: OutcomeSpec,
                    early: float | None, late: float | None, *, excess: bool = False) -> bool:
    """Whether rule 2 confirms the signal: on its rank correlation, as the engine does, or with
    `excess` on its rank correlation beyond the outcome's yardstick (volatility and volume)."""
    if early is None or late is None:
        return False
    st = _excess_stretch if excess else heldback_stretch
    judged = heldback_judge(spec, st(finder_data, values[:CAP], spec, 0), st(full_data, values, spec, CAP), late)
    dec = confirmation({"measurements": {"rank_correlation": early}, "unseen": {"judged": judged}})
    return dec["status"] == CONFIRMED


# ---------- Part 1: Calibration & series realism ----------

def _calibrate_seed(seed: int) -> tuple[list[dict], dict]:
    m = sources_market(seed, planted=True)
    empty = sources_market(seed, planted=False)
    full, finder_full = _build_markets(m, include_series=True)
    null, finder_null = _build_markets(empty, include_series=True)

    with TemporaryDirectory() as folder:
        ans = load_answers(write_answers(Path(folder) / "key", m, seed, HELD_BACK, None))
    refs = {r.id: reference_series(finder_full, r, ans.windows, ans.hidden) for r in ans.relationships}

    # Series realism metrics on the empty market.
    iv_rv_corrs = []
    for sym in empty.tradeable:
        iv = null.reference[f"{sym}.IV30"]
        rv = trailing_volatility(null.column(sym, "close"), 20)
        ok = np.isfinite(iv) & np.isfinite(rv)
        if ok.sum() > 100:
            iv_rv_corrs.append(float(np.corrcoef(iv[ok], rv[ok])[0, 1]))
    r10 = pd.Series(null.reference["RATE.10Y"]).ffill().to_numpy()
    r5 = pd.Series(null.reference["RATE.5Y"]).ffill().to_numpy()
    ok_r = np.isfinite(r10) & np.isfinite(r5)
    realism = {
        "iv_rv_corr": float(np.mean(iv_rv_corrs)),
        "rate_ac1": float(np.corrcoef(r10[ok_r][1:], r10[ok_r][:-1])[0, 1]),
        "rate_5y_10y_corr": float(np.corrcoef(r5[ok_r], r10[ok_r])[0, 1]),
        "rate_missing_share": float(np.isnan(null.reference["RATE.10Y"][1:]).mean()),
        "vol_missing_share": float(np.isnan(null.reference[f"{empty.tradeable[0]}.IV30"]).mean()),
        "late_start_offset": int(empty.catalogue["RATE.2M"]["first_day"] - int(empty.days[0])),
    }

    rows: list[dict] = []
    bars_idx = np.arange(BARS)
    for e in m.effects:
        if e.kind == "group":
            spec_g = GroupSpec(tuple(sorted(e.funds)), 1)
            for ver, md in (("ideal", full), ("null", null)):
                obs = observable(e, md)
                x_all = np.column_stack([obs[s] for s in spec_g.symbols])
                y_all = np.column_stack([outcome_values(md, OutcomeSpec("forward_return", s, 1)) for s in spec_g.symbols])
                dc_seen = daily_correlations(x_all[:CAP - 2], y_all[:CAP - 2])
                dc_held = daily_correlations(x_all[CAP:-2], y_all[CAP:-2])
                early = float(dc_seen.mean()) if len(dc_seen) >= 3 else None
                late = float(dc_held.mean()) if len(dc_held) >= 3 else None
                span = date_range(dc_held, 1, samples=1000)
                dec = confirmation({
                    "outcome": spec_g.as_dict(),
                    "measurements": {"rank_correlation": early},
                    "unseen": {"measurements": {"rank_correlation_range_90": span}},
                })
                cap_val = 0.0
                if ver == "ideal" and early is not None:
                    res = sources_judge(x_all[:CAP], {"outcome": spec_g.as_dict(), "measurements": {"rank_correlation": early}},
                                        ans, refs, market=finder_full)["matches"]
                    cap_val = float(res["capture"]) if (res and res.get("relationship") == e.id) else 0.0
                rows.append({
                    "effect_source": e.effect_source, "kind": e.kind, "tier": e.tier, "version": ver,
                    "finder": early, "held": late, "confirmed": float(dec["status"] == CONFIRMED), "capture": cap_val,
                })
            continue

        if e.kind == "iv_excess_vol":
            spec = OutcomeSpec("forward_volatility", e.target, e.horizon)
            for ver, fd, md in (("ideal", finder_full, full), ("null", finder_null, null)):
                x = observable(e, md)
                y = outcome_values(md, spec)
                b_full = baseline_values(md, spec)
                b_seen = baseline_values(fd, spec)
                seen_ok = np.isfinite(x[:CAP - e.horizon]) & np.isfinite(y[:CAP - e.horizon]) & np.isfinite(b_seen[:CAP - e.horizon])
                held_ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(b_full) & (bars_idx >= CAP)
                early_p = partial_spearman(x[:CAP - e.horizon][seen_ok], y[:CAP - e.horizon][seen_ok], [b_seen[:CAP - e.horizon][seen_ok]])
                late_p = partial_spearman(x[held_ok], y[held_ok], [b_full[held_ok]])
                ok_raw_s = np.isfinite(x) & np.isfinite(y) & (bars_idx < CAP - e.horizon)
                ok_raw_h = np.isfinite(x) & np.isfinite(y) & (bars_idx >= CAP)
                early_r = spearman(x[ok_raw_s], y[ok_raw_s])
                late_r = spearman(x[ok_raw_h], y[ok_raw_h])
                conf = _confirm_single(x, fd, md, spec, early_r, late_r)
                cap_val = 0.0
                if ver == "ideal" and early_r is not None:
                    card = {"outcome": spec.as_dict(), "measurements": {"rank_correlation": early_r},
                            "series": [{"name": s} for s in e.series_used]}
                    res = sources_judge(x[:CAP], card, ans, refs, market=finder_full)["matches"]
                    cap_val = float(res["capture"]) if (res and res.get("relationship") == e.id) else 0.0
                rows.append({
                    "effect_source": e.effect_source, "kind": e.kind, "tier": e.tier, "version": ver,
                    "finder": early_p, "held": late_p, "confirmed": float(conf), "capture": cap_val,
                })
            continue

        if e.kind == "pair":
            spec = OutcomeSpec("forward_relative_return", e.funds[0], e.horizon, e.funds[1])
        else:
            spec = OutcomeSpec("forward_return", e.target, e.horizon)

        for ver, fd, md in (("ideal", finder_full, full), ("null", finder_null, null)):
            x = observable(e, md)
            x_eval = np.nan_to_num(x) if (e.kind == "part_time" and e.mode == "gate") else x
            y = outcome_values(md, spec)
            seen_ok = np.isfinite(x_eval) & np.isfinite(y) & (bars_idx < CAP - e.horizon - 1)
            held_ok = np.isfinite(x_eval) & np.isfinite(y) & (bars_idx >= CAP)
            early = spearman(x_eval[seen_ok], y[seen_ok])
            late = spearman(x_eval[held_ok], y[held_ok])
            conf = _confirm_single(x, fd, md, spec, early, late)
            cap_val = 0.0
            if ver == "ideal" and early is not None:
                card = {"outcome": spec.as_dict(), "measurements": {"rank_correlation": early}}
                if e.effect_source == "series":
                    card["series"] = [{"name": s} for s in e.series_used]
                res = sources_judge(x[:CAP], card, ans, refs, market=finder_full)["matches"]
                cap_val = float(res["capture"]) if (res and res.get("relationship") == e.id) else 0.0
            rows.append({
                "effect_source": e.effect_source, "kind": e.kind, "tier": e.tier, "version": ver,
                "finder": early, "held": late, "confirmed": float(conf), "capture": cap_val,
            })

    return rows, realism


def run_calibration(seeds: int, workers: int) -> pd.DataFrame:
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_calibrate_seed, range(seeds)))
    rows = [r for batch, _ in results for r in batch]
    reals = pd.DataFrame([real for _, real in results])
    df = pd.DataFrame(rows)
    ideal = df[df.version == "ideal"]
    null = df[df.version == "null"]

    print(f"=== Calibration ({seeds} markets, {len(ideal)} planted effects, {time.perf_counter() - t0:.1f}s) ===")
    print("\nSeries realism (means across markets):")
    print(reals.mean().round(4).to_string())
    print("\nMean discovery rank correlation (partial beyond yardstick for iv_excess_vol; daily CS for group):")
    print(ideal.groupby(["kind", "tier"])["finder"].mean().unstack()[list(TIERS)].reindex(list(KINDS)).round(4).to_string())
    print("\nMean held-back rank correlation:")
    print(ideal.groupby(["kind", "tier"])["held"].mean().unstack()[list(TIERS)].reindex(list(KINDS)).round(4).to_string())
    print("\nRule-2 confirmation rate (planted):")
    print(ideal.groupby(["kind", "tier"])["confirmed"].mean().unstack()[list(TIERS)].reindex(list(KINDS)).round(3).to_string())
    print("\nMean ideal capture via sources_judge:")
    print(ideal.groupby(["kind", "tier"])["capture"].mean().unstack()[list(TIERS)].reindex(list(KINDS)).round(3).to_string())
    print("\nPaired empty-market confirmation rate (null chance):")
    print(null.groupby("kind")[["finder", "held", "confirmed"]].mean().reindex(list(KINDS)).round(4).to_string())
    print(f"Overall null confirmation rate: {null['confirmed'].mean():.4f}")
    return df


# ---------- Part 2: Strong price-only ceiling on series effects ----------

def strong_price_feature_matrix(market, target: str, refs: list[str]) -> np.ndarray:
    """Rich 22-feature causal price-and-volume matrix (no series) for `target` + market refs."""
    cols = list(price_controls(market, target))
    c_t = market.column(target, "close")
    cols.append(_pct(c_t, 2))
    cols.append(_pct(c_t, 10))
    for r in refs:
        rc = market.column(r, "close")
        cols.append(_pct(rc, 1))
        cols.append(_pct(rc, 5))
        cols.append(trailing_volatility(rc, 20))
    return np.column_stack(cols)


def fit_price_only_ridge(X: np.ndarray, y: np.ndarray, train_end: int, ridge: float = 25.0) -> np.ndarray:
    """Fit a strong regularised linear price-only predictor on bars [0..train_end)
    and score all bars (standardised using training-only mean/SD)."""
    ok = np.all(np.isfinite(X[:train_end]), axis=1) & np.isfinite(y[:train_end])
    if ok.sum() < 100:
        return np.full(len(y), np.nan, dtype=np.float64)
    Xt = X[:train_end][ok]
    yt = y[:train_end][ok]
    mu = Xt.mean(axis=0)
    sd = np.where(Xt.std(axis=0) > 1e-12, Xt.std(axis=0), 1.0)
    Z = np.clip((Xt - mu) / sd, -4.0, 4.0)
    yc = yt - yt.mean()
    # Ridge solution: (Z'Z + ridge * I)^-1 Z' y
    a = Z.T @ Z + ridge * np.eye(Z.shape[1])
    w = np.linalg.solve(a, Z.T @ yc)

    pred = np.full(len(y), np.nan, dtype=np.float64)
    ok_all = np.all(np.isfinite(X), axis=1)
    pred[ok_all] = np.clip((X[ok_all] - mu) / sd, -4.0, 4.0) @ w
    return pred


def _price_only_seed(seed: int) -> list[dict]:
    m = sources_market(seed, planted=True)
    full_no, finder_no = _build_markets(m, include_series=False)
    full_yes, finder_yes = _build_markets(m, include_series=True)
    with TemporaryDirectory() as folder:
        ans = load_answers(write_answers(Path(folder) / "key", m, seed, HELD_BACK, None))
    refs_no = {r.id: reference_series(finder_no, r, ans.windows, ans.hidden) for r in ans.relationships}
    refs_yes = {r.id: reference_series(finder_yes, r, ans.windows, ans.hidden) for r in ans.relationships}
    bars_idx = np.arange(BARS)
    rows = []

    for e in m.effects:
        if e.effect_source != "series":
            continue
        spec = OutcomeSpec("forward_volatility" if e.kind == "iv_excess_vol" else "forward_return", e.target, e.horizon)
        y = outcome_values(full_no, spec)
        X = strong_price_feature_matrix(full_no, e.target, m.references)
        end_vis = CAP - e.horizon - (0 if e.kind == "iv_excess_vol" else 1)

        # 1. Strong price-only Ridge fitted on visible outcomes (even in-sample on discovery!).
        pred_y = fit_price_only_ridge(X, y, end_vis, ridge=25.0)
        # 2. Oracle price-only Ridge fitted directly to the true hidden shift on discovery bars!
        shift = m.hidden[e.id]
        pred_s = fit_price_only_ridge(X, shift, end_vis, ridge=25.0)

        for label, pred in (("price_ridge_y", pred_y), ("price_ridge_shift", pred_s)):
            seen_ok = np.isfinite(pred) & np.isfinite(y) & (bars_idx < end_vis)
            held_ok = np.isfinite(pred) & np.isfinite(y) & (bars_idx >= CAP)
            if e.kind == "iv_excess_vol":
                b_seen = baseline_values(finder_no, spec)
                b_full = baseline_values(full_no, spec)
                sk = seen_ok[:CAP] & np.isfinite(b_seen)
                hk = held_ok & np.isfinite(b_full)
                early = partial_spearman(pred[:CAP][sk], y[:CAP][sk], [b_seen[sk]])
                late = partial_spearman(pred[hk], y[hk], [b_full[hk]])
                early_raw = spearman(pred[seen_ok], y[seen_ok])
                late_raw = spearman(pred[held_ok], y[held_ok])
                # A price-only predictor that copies RV20 is built-in structure: rule 2 is applied
                # to what it says beyond trailing volatility.
                conf = _confirm_single(pred, finder_no, full_no, spec, early, late, excess=True)
            else:
                early = spearman(pred[seen_ok], y[seen_ok])
                late = spearman(pred[held_ok], y[held_ok])
                conf = _confirm_single(pred, finder_no, full_no, spec, early, late)
                early_raw = early

            # Score both without series AND even if falsely presented in a with-series store.
            card_no = {"outcome": spec.as_dict(), "measurements": {"rank_correlation": early_raw or 0.0}}
            m_no = sources_judge(pred[:CAP], card_no, ans, refs_no, market=finder_no)["matches"]
            cap_no = float(m_no["capture"]) if (m_no and m_no.get("relationship") == e.id) else 0.0

            card_fake_ser = dict(card_no, series=[{"name": e.series_used[0]}])
            m_fake = sources_judge(pred[:CAP], card_fake_ser, ans, refs_yes, market=finder_yes)["matches"]
            cap_fake = float(m_fake["capture"]) if (m_fake and m_fake.get("relationship") == e.id) else 0.0

            rows.append({
                "model": label, "kind": e.kind, "tier": e.tier,
                "finder": early, "held": late, "confirmed": float(conf),
                "capture_no_series": cap_no, "capture_beyond_prices": cap_fake,
            })

    return rows


def run_price_only(seeds: int, workers: int) -> pd.DataFrame:
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for batch in pool.map(_price_only_seed, range(seeds)) for r in batch]
    df = pd.DataFrame(rows)
    print(f"=== Strong price-only ceiling on series effects ({seeds} markets, {time.perf_counter() - t0:.1f}s) ===")
    print("For iv_excess_vol, `finder`, `held` and the rule-2 `confirmed` are all beyond the volatility yardstick.")
    for model in ("price_ridge_y", "price_ridge_shift"):
        sub = df[df.model == model]
        print(f"\nModel: {model} (by kind, all tiers):")
        print(sub.groupby("kind")[["finder", "held", "confirmed", "capture_no_series", "capture_beyond_prices"]]
              .mean().reindex(list(SERIES_KINDS)).round(4).to_string())
        strong = sub[sub.tier == "strong"]
        print(f"\nModel: {model} (strong tier only):")
        print(strong.groupby("kind")[["finder", "held", "confirmed", "capture_no_series", "capture_beyond_prices"]]
              .mean().reindex(list(SERIES_KINDS)).round(4).to_string())
    return df


# ---------- Part 3: Useless series confirm no more often than chance ----------

def _useless_seed(seed: int) -> list[dict]:
    empty = sources_market(seed, planted=False)
    full, finder = _build_markets(empty, include_series=True)
    bars_idx = np.arange(BARS)
    sym = empty.tradeable[0]
    c = full.column(sym, "close")
    rv20 = trailing_volatility(c, 20)
    r2m = pd.Series(full.reference["RATE.2M"]).ffill().to_numpy()
    r2y = pd.Series(full.reference["RATE.2Y"]).ffill().to_numpy()
    r10y = pd.Series(full.reference["RATE.10Y"]).ffill().to_numpy()
    real10 = pd.Series(full.reference["REAL.10Y"]).ffill().to_numpy()
    slope = r10y - r2y
    be = r10y - real10
    iv30 = pd.Series(full.reference[f"{sym}.IV30"]).ffill().to_numpy()
    ivterm = pd.Series(full.reference[f"{sym}.IVTERM"]).ffill().to_numpy()
    ivskew = pd.Series(full.reference[f"{sym}.IVSKEW"]).ffill().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        vrp = np.where((iv30 > 0) & (rv20 > 0), np.log(iv30 / rv20), np.nan)

    def _z20(a: np.ndarray) -> np.ndarray:
        s = pd.Series(a)
        return ((s - s.rolling(20).mean()) / s.rolling(20).std()).to_numpy()

    formulas_ret = {
        "RATE.10Y_level": r10y,
        "RATE.2M_late_level": r2m,
        "RATE.2M_late_diff5": pd.Series(r2m).diff(5).to_numpy(),
        "RATE_slope_diff5": pd.Series(slope).diff(5).to_numpy(),
        "RATE_slope_z20": _z20(slope),
        "RATE_breakeven_z20": _z20(be),
        "IV30_raw": iv30,
        "IV30_vrp": vrp,
        "IVTERM_raw": ivterm,
        "IVSKEW_raw": ivskew,
    }

    rows = []
    for h in (1, 5):
        spec = OutcomeSpec("forward_return", sym, h)
        y = outcome_values(full, spec)
        for name, x in formulas_ret.items():
            seen_ok = np.isfinite(x) & np.isfinite(y) & (bars_idx < CAP - h - 1)
            held_ok = np.isfinite(x) & np.isfinite(y) & (bars_idx >= CAP)
            early = spearman(x[seen_ok], y[seen_ok])
            late = spearman(x[held_ok], y[held_ok])
            conf = _confirm_single(x, finder, full, spec, early, late)
            rows.append({"outcome": f"return_h{h}", "formula": name, "finder": early, "held": late,
                         "confirmed": float(conf)})

    # Forward volatility h=5: check useless series beyond yardstick (partial corr + rule-2 on orthogonal series).
    spec_v = OutcomeSpec("forward_volatility", sym, 5)
    yv = outcome_values(full, spec_v)
    bv_full = baseline_values(full, spec_v)
    bv_seen = baseline_values(finder, spec_v)
    rv5 = trailing_volatility(c, 5)
    rv60 = trailing_volatility(c, 60)
    ivterm_orth = ivterm - 0.22 * (rv60 - rv5)
    for name, x in (("IV30_raw_vs_yardstick", iv30), ("IVTERM_raw_vs_yardstick", ivterm),
                    ("IV30_vrp", vrp), ("IVTERM_orth", ivterm_orth),
                    ("IVSKEW_raw", ivskew), ("RATE_slope_diff5", pd.Series(slope).diff(5).to_numpy())):
        sk = np.isfinite(x[:CAP - 5]) & np.isfinite(yv[:CAP - 5]) & np.isfinite(bv_seen[:CAP - 5])
        hk = np.isfinite(x) & np.isfinite(yv) & np.isfinite(bv_full) & (bars_idx >= CAP)
        ep = partial_spearman(x[:CAP - 5][sk], yv[:CAP - 5][sk], [bv_seen[:CAP - 5][sk]])
        lp = partial_spearman(x[hk], yv[hk], [bv_full[hk]])
        ok_s = np.isfinite(x) & np.isfinite(yv) & (bars_idx < CAP - 5)
        ok_h = np.isfinite(x) & np.isfinite(yv) & (bars_idx >= CAP)
        er = spearman(x[ok_s], yv[ok_s])
        lr = spearman(x[ok_h], yv[ok_h])
        is_yard = name.endswith("_vs_yardstick")
        conf = float("nan") if is_yard else _confirm_single(x, finder, full, spec_v, er, lr)
        rows.append({"outcome": "vol_h5", "formula": name, "finder": ep, "held": lp, "confirmed": float(conf)})

    return rows


def run_useless(seeds: int, workers: int) -> pd.DataFrame:
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for batch in pool.map(_useless_seed, range(seeds)) for r in batch]
    df = pd.DataFrame(rows)
    print(f"=== Useless series check ({seeds} empty markets, {time.perf_counter() - t0:.1f}s) ===")
    for oc in ("return_h1", "return_h5", "vol_h5"):
        sub = df[df.outcome == oc]
        print(f"\nOutcome: {oc}:")
        print(sub.groupby("formula")[["finder", "held", "confirmed"]].mean().round(4).to_string())
    ret_conf = df[df.outcome.str.startswith("return")]["confirmed"].mean()
    vol_conf = df[(df.outcome == "vol_h5") & (~df.formula.str.endswith("_vs_yardstick"))]["confirmed"].mean()
    print(f"\nOverall useless return confirmation rate: {ret_conf:.4f} (expected chance ~0.05)")
    print(f"Overall useless orthogonal-vol confirmation rate: {vol_conf:.4f} (expected chance ~0.05)")
    return df


# ---------- Part 4: Scripted & simulated finders (with vs without series) ----------

def _score_registration_list(registrations: list[tuple[np.ndarray, dict, bool]],
                             m: SourcesMarket, full, finder, ans, refs, *,
                             planted_rels: list[dict], check_confirm: bool = True) -> dict:
    """Score a list of (values_full, card, is_group) registrations through real sources_judge
    and add_sources_scores."""
    signals_out = []
    confirmed_map: dict[str, int] = {}
    for values_full, card, is_group in registrations:
        vis = values_full[:CAP]
        res = sources_judge(vis, card, ans, refs, market=finder)
        match = res["matches"]
        cls = match["group"] if match else "absent"
        cap = float(match["capture"]) if (match and cls == "planted") else 0.0
        conf_status = "unconfirmed"
        if check_confirm:
            oc = card["outcome"]
            if is_group:
                spec_g = GroupSpec(tuple(oc["symbols"]), int(oc["horizon"]))
                y_all = np.column_stack([outcome_values(full, OutcomeSpec("forward_return", s, spec_g.horizon))
                                         for s in spec_g.symbols])
                dc_held = daily_correlations(values_full[CAP:-spec_g.horizon - 1], y_all[CAP:-spec_g.horizon - 1])
                span = date_range(dc_held, spec_g.horizon, samples=200)
                dec = confirmation({
                    "outcome": oc,
                    "measurements": card["measurements"],
                    "unseen": {"measurements": {"rank_correlation_range_90": span}},
                })
                conf_status = dec["status"]
            else:
                spec = OutcomeSpec(oc["kind"], oc["symbol"], int(oc["horizon"]), oc.get("symbol_b"))
                y = outcome_values(full, spec)
                bars_idx = np.arange(BARS)
                end_vis = CAP - spec.horizon - (0 if spec.kind != "forward_return" and spec.kind != "forward_relative_return" else 1)
                ok_h = np.isfinite(values_full) & np.isfinite(y) & (bars_idx >= CAP)
                late = spearman(values_full[ok_h], y[ok_h])
                early = (card.get("measurements") or {}).get("rank_correlation")
                conf_status = CONFIRMED if _confirm_single(values_full, finder, full, spec, early, late) else "unconfirmed"
        if cls == "planted" and conf_status == CONFIRMED and match:
            confirmed_map[match["relationship"]] = 1
        signals_out.append({
            "status": "registered",
            "class": cls,
            "capture": cap,
            "closest": match,
            "confirmation": conf_status,
        })
    row = {
        "scored": True, "signals": signals_out, "confirmed": confirmed_map,
        "tests": len(registrations), "wall_seconds": 60.0, "cost_usd": 0.0,
    }
    add_sources_scores({"runs": [row]}, planted_rels)
    return row


def run_know_answer_finder(m: SourcesMarket, *, with_series: bool, check_confirm: bool = True) -> dict:
    """Scripted finder that knows the planted formulas (only registers series ones when offered)."""
    full, finder = _build_markets(m, include_series=with_series)
    with TemporaryDirectory() as folder:
        ans = load_answers(write_answers(Path(folder) / "key", m, 0, HELD_BACK, None))
    refs = {r.id: reference_series(finder, r, ans.windows, ans.hidden) for r in ans.relationships}
    planted_rels = [r for r in m.relationships() if r["group"] == "planted"]

    regs = []
    bars_idx = np.arange(BARS)
    for e in m.effects:
        if e.effect_source == "series" and not with_series:
            continue
        if e.kind == "group":
            obs = observable(e, full)
            syms = sorted(e.funds)
            x_all = np.column_stack([obs[s] for s in syms])
            y_all = np.column_stack([outcome_values(full, OutcomeSpec("forward_return", s, 1)) for s in syms])
            dc = daily_correlations(x_all[:CAP - 2], y_all[:CAP - 2])
            oc = {"kind": "forward_group_return", "symbols": syms, "horizon": 1}
            card = {"outcome": oc, "measurements": {"rank_correlation": float(dc.mean())}}
            regs.append((x_all, card, True))
        else:
            x_all = observable(e, full)
            if e.kind == "iv_excess_vol":
                oc = {"kind": "forward_volatility", "symbol": e.target, "horizon": e.horizon}
            elif e.kind == "pair":
                oc = {"kind": "forward_relative_return", "symbol": e.funds[0], "symbol_b": e.funds[1], "horizon": e.horizon}
            else:
                oc = {"kind": "forward_return", "symbol": e.target, "horizon": e.horizon}
            spec = OutcomeSpec(oc["kind"], oc["symbol"], oc["horizon"], oc.get("symbol_b"))
            y = outcome_values(full, spec)
            end_vis = CAP - e.horizon - (0 if e.kind == "iv_excess_vol" else 1)
            ok = np.isfinite(x_all) & np.isfinite(y) & (bars_idx < end_vis)
            early = float(spearman(x_all[ok], y[ok]) or 0.0)
            card = {"outcome": oc, "measurements": {"rank_correlation": early}}
            if e.effect_source == "series":
                card["series"] = [{"name": s} for s in e.series_used]
            regs.append((x_all, card, False))
    return _score_registration_list(regs, m, full, finder, ans, refs, planted_rels=planted_rels, check_confirm=check_confirm)


def run_simple_formula_finder(m: SourcesMarket, *, with_series: bool, check_confirm: bool = True) -> dict:
    """Scripted finder that tries simple standard formulas on prices (and raw series when offered)
    and registers any candidate exceeding |rho| >= 0.065 on visible bars (capped at 6)."""
    full, finder = _build_markets(m, include_series=with_series)
    with TemporaryDirectory() as folder:
        ans = load_answers(write_answers(Path(folder) / "key", m, 0, HELD_BACK, None))
    refs = {r.id: reference_series(finder, r, ans.windows, ans.hidden) for r in ans.relationships}
    planted_rels = [r for r in m.relationships() if r["group"] == "planted"]

    bars_idx = np.arange(BARS)
    candidates: list[tuple[float, np.ndarray, dict]] = []
    r10y = pd.Series(full.reference["RATE.10Y"]).ffill().to_numpy() if with_series else None

    for sym in m.tradeable:
        c = full.column(sym, "close")
        ret5 = _pct(c, 5)
        ret20 = _pct(c, 20)
        sma_cross = pd.Series(c).rolling(10).mean().to_numpy() / pd.Series(c).rolling(50).mean().to_numpy() - 1.0
        tests: list[tuple[np.ndarray, str | None]] = [(ret5, None), (ret20, None), (sma_cross, None)]
        if with_series:
            iv30 = pd.Series(full.reference[f"{sym}.IV30"]).ffill().to_numpy()
            tests.extend([(r10y, "RATE.10Y"), (iv30, f"{sym}.IV30")])

        spec = OutcomeSpec("forward_return", sym, 1)
        y = outcome_values(full, spec)
        for x, ser_name in tests:
            ok = np.isfinite(x) & np.isfinite(y) & (bars_idx < CAP - 2)
            rho = spearman(x[ok], y[ok])
            if rho is not None and abs(rho) >= 0.065:
                card = {"outcome": spec.as_dict(), "measurements": {"rank_correlation": float(rho)}}
                if ser_name is not None:
                    card["series"] = [{"name": ser_name}]
                candidates.append((abs(float(rho)), x, card))

        if with_series:
            # Also try naive raw IV30 on forward_volatility (must classify built_in, not planted!).
            iv30 = pd.Series(full.reference[f"{sym}.IV30"]).ffill().to_numpy()
            spec_v = OutcomeSpec("forward_volatility", sym, 5)
            yv = outcome_values(full, spec_v)
            bv = baseline_values(finder, spec_v)
            ok = np.isfinite(iv30[:CAP - 5]) & np.isfinite(yv[:CAP - 5]) & np.isfinite(bv[:CAP - 5])
            p_rho = partial_spearman(iv30[:CAP - 5][ok], yv[:CAP - 5][ok], [bv[:CAP - 5][ok]])
            if p_rho is not None and abs(p_rho) >= 0.065:
                raw_rho = float(spearman(iv30[:CAP - 5][ok], yv[:CAP - 5][ok]) or 0.0)
                card = {"outcome": spec_v.as_dict(), "measurements": {"rank_correlation": raw_rho},
                        "series": [{"name": f"{sym}.IV30"}]}
                candidates.append((abs(float(p_rho)), iv30, card))

    candidates.sort(key=lambda t: t[0], reverse=True)
    chosen = [(x, card, False) for _, x, card in candidates[:6]]
    return _score_registration_list(chosen, m, full, finder, ans, refs, planted_rels=planted_rels, check_confirm=check_confirm)


def _finders_seed(seed: int) -> list[dict]:
    m = sources_market(seed, planted=True)
    empty = sources_market(seed, planted=False)
    out = []
    for name, fn in (("know_answer", run_know_answer_finder), ("simple_formulas", run_simple_formula_finder)):
        for with_ser in (False, True):
            r_p = fn(m, with_series=with_ser, check_confirm=True)
            r_e = fn(empty, with_series=with_ser, check_confirm=True)
            out.append({
                "finder": name, "with_series": with_ser,
                "score": r_p["score"], "series_capture": r_p["series_capture"],
                "price_capture": r_p["price_capture"],
                "series_found": r_p["series_found"], "series_confirmed": r_p["series_confirmed"],
                "price_found": r_p["price_found"], "price_confirmed": r_p["price_confirmed"],
                "false_reg": r_p["false_registered"], "false_conf": r_p["false_confirmed"],
                "empty_false_reg": r_e["false_registered"], "empty_false_conf": r_e["false_confirmed"],
            })
    return out


def run_finders(seeds: int, workers: int) -> pd.DataFrame:
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for batch in pool.map(_finders_seed, range(seeds)) for r in batch]
    df = pd.DataFrame(rows)
    print(f"=== Scripted finders ({seeds} markets, {time.perf_counter() - t0:.1f}s) ===")
    print(df.groupby(["finder", "with_series"]).mean().round(4).to_string())
    return df


# ---------- Part 5: Detection power (how many sessions to see a loss of a quarter) ----------

@dataclass(frozen=True)
class SimulatedProfile:
    """Stochastic finder session model for price_capture and series_capture.

    Each session independently inspects each planted effect with probability
    `detect_prob[tier]`, recovering Beta-distributed capture when found.
    Calibrated to mirror real finite-budget finders (as in graded: mean ~0.12-0.30
    on the 5 price effects, realistic within-market CV).
    """
    name: str
    detect_by_tier: tuple[float, float, float, float, float]   # strong..weak
    mean_cap_when_found: float
    cap_conc: float


# Two realistic operating regimes for price-effect discovery without series:
#   moderate_finder: finds ~1.2 of 5 price effects on average (price_capture ~0.16, CV ~0.75)
#   stronger_finder: finds ~2.1 of 5 price effects on average (price_capture ~0.31, CV ~0.50)
PROFILES = (
    SimulatedProfile("moderate_finder", (0.55, 0.35, 0.18, 0.08, 0.02), 0.72, 12.0),
    SimulatedProfile("stronger_finder", (0.85, 0.65, 0.40, 0.18, 0.05), 0.78, 14.0),
)


def _draw_price_capture(rng: np.random.Generator, prof: SimulatedProfile,
                        scale: float, mkt_effect: float) -> float:
    """Simulate one session's `price_capture` across 5 price effects (one per tier)."""
    a = prof.mean_cap_when_found * prof.cap_conc
    b = (1.0 - prof.mean_cap_when_found) * prof.cap_conc
    total = 0.0
    for p0 in prof.detect_by_tier:
        p = float(np.clip(p0 * scale * mkt_effect, 0.0, 0.99))
        if rng.random() < p:
            total += float(rng.beta(a, b))
    return total / 5.0


def run_power(experiments: int = 400) -> dict:
    """Measure within-market dealing detection power (two-sided alpha=0.10) for
    price_capture changes, including a loss of a quarter (-25%)."""
    t0 = time.perf_counter()
    # Session layouts: (markets, runs_per_market) -> planted sessions per setup (total = 2*(M+1)*R).
    layouts = [
        (5, 2),    # 10 planted/side (24 total)
        (5, 4),    # 20 planted/side (48 total — default `--suite sources`)
        (10, 3),   # 30 planted/side (66 total)
        (10, 4),   # 40 planted/side (88 total)
        (15, 4),   # 60 planted/side (128 total)
        (20, 4),   # 80 planted/side (168 total)
        (25, 4),   # 100 planted/side (208 total)
        (30, 4),   # 120 planted/side (248 total)
        (40, 4),   # 160 planted/side (328 total)
        (50, 4),   # 200 planted/side (408 total)
    ]
    scenarios = [
        ("identical (0%)",   1.00, None),
        ("loss -25% (1/4)",  0.75, "worse"),
        ("loss -35%",        0.65, "worse"),
        ("loss -50% (1/2)",  0.50, "worse"),
        ("gain +25%",        1.25, "better"),
    ]

    summary: dict = {}
    print(f"=== Detection power on price_capture ({experiments} experiments/cell, two-sided alpha=0.10) ===")
    for prof in PROFILES:
        rng_stat = np.random.default_rng([101, len(prof.name)])
        sample = [_draw_price_capture(rng_stat, prof, 1.0, 1.0) for _ in range(4000)]
        mu0, sd0 = float(np.mean(sample)), float(np.std(sample))
        cv0 = sd0 / mu0 if mu0 > 0 else float("inf")
        print(f"\nBaseline profile `{prof.name}`: mean price_capture = {mu0:.4f}, within-mkt SD = {sd0:.4f}, CV = {cv0:.2f}")
        header = f"{'Scenario':<18} " + " ".join(f"{m*r:>5d}" for m, r in layouts) + "   80% power"
        print(header)
        prof_res = {}
        for idx, (label, scale, want) in enumerate(scenarios):
            rates = []
            needed = None
            for m_cnt, r_cnt in layouts:
                rng = np.random.default_rng([7000 + idx, len(prof.name), m_cnt, r_cnt])
                hits = 0
                for _ in range(experiments):
                    pairs = []
                    for _ in range(m_cnt):
                        me = float(np.exp(rng.normal(0.0, 0.12)))
                        a_vals = [_draw_price_capture(rng, prof, 1.0, me) for _ in range(r_cnt)]
                        b_vals = [_draw_price_capture(rng, prof, scale, me) for _ in range(r_cnt)]
                        pairs.append((a_vals, b_vals))
                    verdict = compare_graded(pairs, deals=500, directional=True)["verdict"]
                    if want is None:
                        hits += verdict in ("better", "worse")
                    else:
                        hits += verdict == want
                rate = hits / experiments
                rates.append(rate)
                if needed is None and want is not None and rate >= 0.80:
                    needed = m_cnt * r_cnt
            prof_res[label] = {"rates": dict(zip([m * r for m, r in layouts], rates)), "needed_80": needed}
            row_txt = f"{label:<18} " + " ".join(f"{100*r:4.0f}%" for r in rates) + f"   {needed if needed else '>200'}"
            print(row_txt)
        summary[prof.name] = {"mean": mu0, "sd": sd0, "cv": cv0, "scenarios": prof_res}
    print(f"\nCompleted power study in {time.perf_counter() - t0:.1f}s.")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Offline verification study for `--suite sources`.")
    p.add_argument("--part", choices=("calibration", "price_only", "useless", "finders", "power", "all"),
                   default="all")
    p.add_argument("--seeds", type=int, default=200)
    p.add_argument("--finder-seeds", type=int, default=40)
    p.add_argument("--experiments", type=int, default=300)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    workers = max(1, min(4, int(args.workers)))

    if args.part in ("calibration", "all"):
        run_calibration(args.seeds, workers)
    if args.part in ("price_only", "all"):
        run_price_only(args.seeds, workers)
    if args.part in ("useless", "all"):
        run_useless(args.seeds, workers)
    if args.part in ("finders", "all"):
        run_finders(args.finder_seeds, workers)
    if args.part in ("power", "all"):
        run_power(args.experiments)


if __name__ == "__main__":
    main()
