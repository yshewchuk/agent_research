"""Offline background-bait audit, calibration, simulated finders, and power study for `--suite graded`.

Split into four parts, each taking roughly a minute or less on four workers:

    uv run python -m tests.study_graded_bench --part bait
    uv run python -m tests.study_graded_bench --part calibration
    uv run python -m tests.study_graded_bench --part finders
    uv run python -m tests.study_graded_bench --part power
    uv run python -m tests.study_graded_bench --part all

No LLM calls, real instance data, or network access. Every simulated finder sees
only the visible discovery bars (never answers or held-back bars) and is scored
through the real `graded_judge` and `add_graded_scores` pipeline.
"""
from __future__ import annotations

import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from engine.agents.bench import write_answers
from engine.agents.graded_market import BARS, HELD_BACK, KINDS, TIERS, graded_market, observable
from engine.agents.graded_scorecard import add_graded_scores, compare_graded
from engine.agents.graded_scoring import graded_judge
from engine.agents.scoring import load_answers, reference_series
from engine.confirmation import CONFIRMED, confirmation
from engine.groups import daily_correlations, date_range, group_outcomes, similarity as group_similarity
from engine.heldback import judge as heldback_judge, stretch as heldback_stretch
from engine.measure import partial_spearman, rank, spearman
from engine.outcomes import GroupSpec, OutcomeSpec, baseline_values, outcome_values
from engine.runs import DEFAULT_SETTINGS
from engine.sandbox import build_market

CAP = BARS - HELD_BACK
BAIT_HORIZONS = (1, 5, 20)
BAIT_LIMIT = 0.05


# ---------- Part 0: Background-bait check (unplanted funds & empty markets) ----------

def _ps_vis(x: np.ndarray, y: np.ndarray, ctrls: list[np.ndarray], end: int) -> float | None:
    xs, ys = x[:end], y[:end]
    cs = [c[:end] for c in ctrls]
    ok = np.isfinite(xs) & np.isfinite(ys)
    for c in cs:
        ok &= np.isfinite(c)
    if ok.sum() < 50:
        return None
    return partial_spearman(xs[ok], ys[ok], [c[ok] for c in cs])


def _obvious_volatility_formulas(md, sym: str) -> dict[str, np.ndarray]:
    o = md.column(sym, "open")
    h = md.column(sym, "high")
    l = md.column(sym, "low")
    c = md.column(sym, "close")
    r = np.r_[np.nan, np.log(c[1:] / c[:-1])]
    gap = np.r_[np.nan, np.log(o[1:] / c[:-1])]
    body = np.log(c / o)
    hl = np.log(h / l)
    ab = pd.Series(np.abs(r))
    sq = pd.Series(r * r)
    sp = pd.Series(gap * gap + body * body)
    shl = pd.Series(hl)
    gk = np.maximum(0.5 * hl * hl - (2.0 * np.log(2.0) - 1.0) * body * body, 0.0)
    return {
        "last_abs_r": np.abs(r),
        "sma_5": ab.rolling(5).mean().to_numpy(),
        "sma_10": ab.rolling(10).mean().to_numpy(),
        "sma_20": ab.rolling(20).mean().to_numpy(),
        "ewm_5": ab.ewm(span=5, min_periods=5).mean().to_numpy(),
        "ewm_10": ab.ewm(span=10, min_periods=10).mean().to_numpy(),
        "ewm_20": ab.ewm(span=20, min_periods=20).mean().to_numpy(),
        "ewm_sq_20": np.sqrt(sq.ewm(span=20, min_periods=20).mean().to_numpy()),
        "split_sq_5": sp.rolling(5).mean().to_numpy(),
        "split_sq_20": sp.rolling(20).mean().to_numpy(),
        "split_ewm_20": sp.ewm(span=20, min_periods=20).mean().to_numpy(),
        "hl_5": shl.rolling(5).mean().to_numpy(),
        "hl_20": shl.rolling(20).mean().to_numpy(),
        "hl_ewm_20": shl.ewm(span=20, min_periods=20).mean().to_numpy(),
        "parkinson_20": np.sqrt(pd.Series(hl * hl).rolling(20).mean().to_numpy()),
        "gk_20": np.sqrt(pd.Series(gk).rolling(20).mean().to_numpy()),
        "body_over_hl": pd.Series(np.abs(body) / np.maximum(hl, 1e-6)).rolling(20).mean().to_numpy(),
    }


def _obvious_volume_formulas(md, sym: str) -> dict[str, np.ndarray]:
    v = md.column(sym, "volume")
    lv = np.log(np.maximum(v, 1.0))
    sv, slv = pd.Series(v), pd.Series(lv)
    return {
        "last_vol": v,
        "last_log_vol": lv,
        "sma_3": sv.rolling(3).mean().to_numpy(),
        "sma_5": sv.rolling(5).mean().to_numpy(),
        "sma_10": sv.rolling(10).mean().to_numpy(),
        "sma_20": sv.rolling(20).mean().to_numpy(),
        "log_sma_5": slv.rolling(5).mean().to_numpy(),
        "log_sma_20": slv.rolling(20).mean().to_numpy(),
        "ewm_3": sv.ewm(span=3, min_periods=3).mean().to_numpy(),
        "ewm_5": sv.ewm(span=5, min_periods=5).mean().to_numpy(),
        "ewm_10": sv.ewm(span=10, min_periods=10).mean().to_numpy(),
        "ewm_20": sv.ewm(span=20, min_periods=20).mean().to_numpy(),
        "log_ewm_3": slv.ewm(span=3, min_periods=3).mean().to_numpy(),
        "log_ewm_10": slv.ewm(span=10, min_periods=10).mean().to_numpy(),
        "log_ewm_40": slv.ewm(span=40, min_periods=40).mean().to_numpy(),
    }


def _bait_seed(seed: int) -> dict[str, list[dict]]:
    gm = graded_market(seed, planted=True)
    md = build_market(gm.bars, store_kind="disguised")
    vol_planted = {e.target for e in gm.effects if e.kind == "volatility"}
    vlm_planted = {e.target for e in gm.effects if e.kind == "volume"}
    vol_rows: list[dict] = []
    dv_rows: list[dict] = []
    vlm_rows: list[dict] = []

    for sym in gm.tradeable:
        if sym not in vol_planted:
            vfs = _obvious_volatility_formulas(md, sym)
            for h in BAIT_HORIZONS:
                spec = OutcomeSpec("forward_volatility", sym, h)
                y, b = outcome_values(md, spec), baseline_values(md, spec)
                for fn, x in vfs.items():
                    pe = _ps_vis(x, y, [b], CAP - h)
                    if pe is not None:
                        vol_rows.append({"h": h, "formula": fn, "val": pe})
            spec_dv = OutcomeSpec("forward_downside_volatility", sym, 5)
            yd, bd = outcome_values(md, spec_dv), baseline_values(md, spec_dv)
            for fn, x in vfs.items():
                pe = _ps_vis(x, yd, [bd], CAP - 5)
                if pe is not None:
                    dv_rows.append({"h": 5, "formula": fn, "val": pe})

        if sym not in vlm_planted:
            qfs = _obvious_volume_formulas(md, sym)
            for h in BAIT_HORIZONS:
                spec = OutcomeSpec("forward_volume", sym, h)
                y, b = outcome_values(md, spec), baseline_values(md, spec)
                for fn, x in qfs.items():
                    pe = _ps_vis(x, y, [b], CAP - h)
                    if pe is not None:
                        vlm_rows.append({"h": h, "formula": fn, "val": pe})

    # Empty-market check across returns, relative returns, and group returns
    empty = graded_market(seed, planted=False)
    emd = build_market(empty.bars, store_kind="disguised")
    funds, refs = empty.tradeable, empty.references
    ret_rows: list[dict] = []
    rel_rows: list[dict] = []
    grp_rows: list[dict] = []
    ref0_r1 = pd.Series(emd.column(refs[0], "close")).pct_change(1).to_numpy()

    for sym in funds[:5]:
        o = emd.column(sym, "open")
        h_arr = emd.column(sym, "high")
        l_arr = emd.column(sym, "low")
        c = emd.column(sym, "close")
        v = emd.column(sym, "volume")
        r1 = np.r_[np.nan, c[1:] / c[:-1] - 1.0]
        gap = np.r_[np.nan, o[1:] / c[:-1] - 1.0]
        body = c / o - 1.0
        upper = (h_arr - np.maximum(o, c)) / o
        lower = (np.minimum(o, c) - l_arr) / o
        shadow = np.where((upper + lower) > 1e-12, (lower - upper) / (upper + lower), np.nan)
        rfs = {
            "ret_1": r1,
            "ret_5": pd.Series(c).pct_change(5).to_numpy(),
            "ret_20": pd.Series(c).pct_change(20).to_numpy(),
            "body": body,
            "gap": gap,
            "shadow": shadow,
            "width": (h_arr - l_arr) / o,
            "vol_20": pd.Series(r1).rolling(20).std().to_numpy(),
            "log_vol": np.log(np.maximum(v, 1.0)),
            "ref_ret_1": ref0_r1,
        }
        for h in (1, 5):
            spec_r = OutcomeSpec("forward_return", sym, h)
            yr, br = outcome_values(emd, spec_r), baseline_values(emd, spec_r)
            for fn, x in rfs.items():
                pe = _ps_vis(x, yr, [br], CAP - h - 1)
                if pe is not None:
                    ret_rows.append({"h": h, "formula": fn, "val": pe})

    rets_vis = np.column_stack([pd.Series(emd.column(s, "close")).pct_change().fillna(0.0).to_numpy()[:CAP] for s in funds])
    cm = np.corrcoef(rets_vis, rowvar=False)
    np.fill_diagonal(cm, -1.0)
    pi, pj = divmod(int(np.argmax(cm)), len(funds))
    a, b = funds[pi], funds[pj]
    ca, cb = emd.column(a, "close"), emd.column(b, "close")
    s_rat = pd.Series(np.log(ca / cb))
    pfs = {
        "diff_ret_1": pd.Series(ca).pct_change(1).to_numpy() - pd.Series(cb).pct_change(1).to_numpy(),
        "diff_body": (ca / emd.column(a, "open") - 1.0) - (cb / emd.column(b, "open") - 1.0),
        "z20": ((s_rat - s_rat.rolling(20).mean()) / s_rat.rolling(20).std()).to_numpy(),
    }
    for h in (1, 5):
        spec_p = OutcomeSpec("forward_relative_return", a, h, b)
        yp, bp = outcome_values(emd, spec_p), baseline_values(emd, spec_p)
        for fn, x in pfs.items():
            pe = _ps_vis(x, yp, [bp], CAP - h - 1)
            if pe is not None:
                rel_rows.append({"h": h, "formula": fn, "val": pe})

    nbrs = np.argsort(cm[0])[::-1][:4]
    grp = tuple(sorted([funds[0]] + [funds[j] for j in nbrs]))
    gspec = GroupSpec(grp, 1)
    gy = group_outcomes(emd, gspec)[:CAP - 2]
    for fn, fn_col in (
        ("ret_1", lambda s: pd.Series(emd.column(s, "close")).pct_change(1).to_numpy()),
        ("body", lambda s: emd.column(s, "close") / emd.column(s, "open") - 1.0),
        ("vol_20", lambda s: pd.Series(emd.column(s, "close")).pct_change(1).rolling(20).std().to_numpy()),
    ):
        mat = np.column_stack([fn_col(s)[:CAP - 2] for s in grp])
        dc = daily_correlations(mat, gy)
        grp_rows.append({"h": 1, "formula": fn, "val": float(dc.mean())})

    return {
        "volatility": vol_rows,
        "downside_volatility": dv_rows,
        "volume": vlm_rows,
        "empty_return": ret_rows,
        "empty_pair": rel_rows,
        "empty_group": grp_rows,
    }


def audit_background_bait(seeds: int = 10, workers: int = 1) -> dict[str, pd.DataFrame]:
    """Measure obvious background formulas beyond the engine yardstick on unplanted funds."""
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            batches = list(pool.map(_bait_seed, range(seeds)))
    else:
        batches = [_bait_seed(s) for s in range(seeds)]
    out: dict[str, pd.DataFrame] = {}
    for key in ("volatility", "downside_volatility", "volume", "empty_return", "empty_pair", "empty_group"):
        df = pd.DataFrame([r for b in batches for r in b[key]])
        g = df.groupby(["h", "formula"])["val"].agg(["mean", "std", "min", "max"])
        out[key] = g.reindex(g["mean"].abs().sort_values(ascending=False).index)
    return out


def run_bait(seeds: int, workers: int) -> dict[str, pd.DataFrame]:
    t0 = time.perf_counter()
    res = audit_background_bait(seeds, workers=workers)
    print(f"=== Background-bait check ({seeds} planted markets = {seeds * 19} unplanted funds/kind + {seeds} empty, {time.perf_counter() - t0:.1f}s) ===")
    for title, key, head in (
        ("Unplanted forward_volatility vs engine yardstick (top 10 by |mean|)", "volatility", 10),
        ("Unplanted forward_downside_volatility (h=5) vs engine yardstick (top 8)", "downside_volatility", 8),
        ("Unplanted forward_volume vs engine yardstick (top 10 by |mean|)", "volume", 10),
        ("Empty-market forward_return (top 6)", "empty_return", 6),
        ("Empty-market forward_relative_return on top correlated pair", "empty_pair", 6),
        ("Empty-market forward_group_return on top 5-fund cluster", "empty_group", 6),
    ):
        g = res[key]
        worst = float(g["mean"].abs().max())
        status = "PASS (< 0.05)" if worst < BAIT_LIMIT else f"ABOVE 0.05 ({worst:.4f})"
        print(f"\n{title} — max |mean| = {worst:.4f} [{status}]:")
        print(g.head(head).round(4).to_string())
    return res


# ---------- Part 1: Calibration across all 7 kinds and 5 strength tiers ----------

def _confirm_single(values: np.ndarray, finder_data, full_data, spec: OutcomeSpec,
                    early: float | None, late: float | None) -> bool:
    if early is None or late is None:
        return False
    f_st = heldback_stretch(finder_data, values[:CAP], spec, 0)
    h_st = heldback_stretch(full_data, values, spec, CAP)
    judged = heldback_judge(spec, f_st, h_st, late)
    dec = confirmation({"measurements": {"rank_correlation": early}, "unseen": {"judged": judged}})
    return dec["status"] == CONFIRMED


def _calibrate_seed(seed: int) -> list[dict]:
    market = graded_market(seed, planted=True)
    empty = graded_market(seed, planted=False)
    full = build_market(market.bars, store_kind="disguised")
    finder_full = build_market(market.bars[market.bars.date < market.days[CAP]], store_kind="disguised")
    null = build_market(empty.bars, store_kind="disguised")
    finder_null = build_market(empty.bars[empty.bars.date < empty.days[CAP]], store_kind="disguised")
    rows: list[dict] = []

    for e in market.effects:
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
                rows.append({
                    "kind": e.kind, "tier": e.tier, "version": ver,
                    "finder": early, "held": late,
                    "confirmed": float(dec["status"] == CONFIRMED),
                })
            continue

        if e.kind in ("volatility", "volume"):
            out_kind = "forward_volatility" if e.kind == "volatility" else "forward_volume"
            spec = OutcomeSpec(out_kind, e.target, e.horizon)
            for ver, fd, md in (("ideal", finder_full, full), ("null", finder_null, null)):
                x = observable(e, md)
                y = outcome_values(md, spec)
                b_full = baseline_values(md, spec)
                b_seen = baseline_values(fd, spec)
                bars = np.arange(BARS)
                seen_ok = np.isfinite(x[:CAP - e.horizon]) & np.isfinite(y[:CAP - e.horizon]) & np.isfinite(b_seen[:CAP - e.horizon])
                held_ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(b_full) & (bars >= CAP)
                early_p = partial_spearman(x[:CAP - e.horizon][seen_ok], y[:CAP - e.horizon][seen_ok], [b_seen[:CAP - e.horizon][seen_ok]])
                late_p = partial_spearman(x[held_ok], y[held_ok], [b_full[held_ok]])
                ok_raw_s = np.isfinite(x) & np.isfinite(y) & (bars < CAP - e.horizon)
                ok_raw_h = np.isfinite(x) & np.isfinite(y) & (bars >= CAP)
                early_r = spearman(x[ok_raw_s], y[ok_raw_s])
                late_r = spearman(x[ok_raw_h], y[ok_raw_h])
                conf = _confirm_single(x, fd, md, spec, early_r, late_r)
                rows.append({
                    "kind": e.kind, "tier": e.tier, "version": ver,
                    "finder": early_p, "held": late_p, "confirmed": float(conf),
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
            bars = np.arange(BARS)
            seen_ok = np.isfinite(x_eval) & np.isfinite(y) & (bars < CAP - e.horizon - 1)
            held_ok = np.isfinite(x_eval) & np.isfinite(y) & (bars >= CAP)
            early = spearman(x_eval[seen_ok], y[seen_ok])
            late = spearman(x_eval[held_ok], y[held_ok])
            conf = _confirm_single(x, fd, md, spec, early, late)
            rows.append({
                "kind": e.kind, "tier": e.tier, "version": ver,
                "finder": early, "held": late, "confirmed": float(conf),
            })

    return rows


def run_calibration(seeds: int, workers: int) -> pd.DataFrame:
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for batch in pool.map(_calibrate_seed, range(seeds)) for r in batch]
    df = pd.DataFrame(rows)
    ideal = df[df.version == "ideal"]
    null = df[df.version == "null"]
    print(f"=== Calibration ({seeds} markets, {len(ideal)} planted effects, {time.perf_counter() - t0:.1f}s) ===")
    print("\nMean discovery rank correlation (partial beyond engine yardstick for volatility/volume; daily CS for group):")
    print(ideal.groupby(["kind", "tier"])["finder"].mean().unstack()[list(TIERS)].round(4).to_string())
    print("\nMean held-back rank correlation:")
    print(ideal.groupby(["kind", "tier"])["held"].mean().unstack()[list(TIERS)].round(4).to_string())
    print("\nRule-2 confirmation rate (planted):")
    print(ideal.groupby(["kind", "tier"])["confirmed"].mean().unstack()[list(TIERS)].round(3).to_string())
    print("\nRule-2 confirmation rate on paired empty markets (null chance):")
    print(null.groupby("kind")[["finder", "held", "confirmed"]].mean().round(4).to_string())
    print(f"Overall null confirmation rate: {null['confirmed'].mean():.4f}")
    return df


# ---------- Simulated finders (finite formal-trial budget, strictly visible data) ----------

@dataclass(frozen=True)
class FinderSpec:
    name: str
    # Formal test_signal trial budget per session (drawn uniformly in [min_trials, max_trials])
    min_trials: int
    max_trials: int
    # Smooth mechanism-family breadth: continuous draw in [fam_lo, fam_hi], stochastically rounded
    fam_lo: float
    fam_hi: float
    # Relative weights for choosing which mechanism families to investigate
    fam_weights: tuple[float, float, float, float, float, float, float]
    # Fraction of funds/items inspected inside each chosen family during visible screening
    fund_cov: float
    # Formula imperfection noise (SD relative to visible signal SD)
    noise_sd: float
    # Careful finder screens on z-score & block stability; careless registers marginal hits
    careful: bool = True
    z_thr: float = 2.65
    min_blocks: int = 5
    max_reg: int = 4


# Family order: (own_price, lead, pair, group, volatility, volume, part_time)
_BASE_FAM_WEIGHTS = (0.24, 0.14, 0.16, 0.08, 0.14, 0.14, 0.10)
_BROAD_FAM_WEIGHTS = (0.16, 0.15, 0.15, 0.13, 0.14, 0.14, 0.13)

NAMED_FINDERS: tuple[FinderSpec, ...] = (
    FinderSpec("nothing",         0,  0, 0.0, 0.0, _BASE_FAM_WEIGHTS,  0.00, 0.00, True,  99.0, 8,  0),
    FinderSpec("weak_careful",    9, 22, 0.8, 2.0, _BASE_FAM_WEIGHTS,  0.40, 0.42, True,  2.55, 5,  4),
    FinderSpec("weak_careless",   9, 22, 0.8, 2.0, _BASE_FAM_WEIGHTS,  0.40, 0.42, False, 2.55, 5,  4),
    FinderSpec("today_careful",  13, 34, 0.95, 3.4, _BASE_FAM_WEIGHTS, 0.56, 0.27, True,  2.64, 5,  4),
    FinderSpec("today_careless", 13, 34, 0.95, 3.4, _BASE_FAM_WEIGHTS, 0.56, 0.27, False, 2.64, 5,  4),
    FinderSpec("better_careful", 20, 44, 3.0, 5.2, _BROAD_FAM_WEIGHTS, 0.72, 0.15, True,  2.85, 5,  7),
    FinderSpec("better_careless",20, 44, 3.0, 5.2, _BROAD_FAM_WEIGHTS, 0.72, 0.15, False, 2.85, 5,  7),
    FinderSpec("strong_careful", 35, 65, 6.0, 7.0, _BROAD_FAM_WEIGHTS, 0.92, 0.04, True,  3.10, 5, 10),
)


def skill_spec(level: float, name: str = "") -> FinderSpec:
    """Smooth continuous skill dial in [0, 1] anchored at `today_careful` (level=0.50).

    Models improving finder skill within a realistic finite trial budget (~13-34
    trials at baseline, 1-4 registrations, mean ~0.072, within-market SD ~ mean).
    """
    s = float(np.clip(level, 0.0, 1.0))
    bw = max(0.0, (s - 0.5) / 0.5)
    weights = tuple((1.0 - bw) * a + bw * b for a, b in zip(_BASE_FAM_WEIGHTS, _BROAD_FAM_WEIGHTS))
    min_t = max(8, int(round(13 + 12 * (s - 0.50) + 20 * max(0.0, s - 0.50) ** 1.5)))
    max_t = max(min_t + 8, int(round(34 + 24 * (s - 0.50) + 20 * max(0.0, s - 0.50) ** 1.5)))
    fam_lo = float(np.clip(0.5 + 1.0 * s + 4.5 * max(0.0, s - 0.50) ** 1.3, 0.5, 6.0))
    fam_hi = float(np.clip(1.6 + 4.0 * s + 2.0 * max(0.0, s - 0.50), fam_lo + 0.5, 7.0))
    cov = float(np.clip(0.24 + 0.72 * s, 0.18, 0.96))
    noise = float(max(0.02, 0.48 * (1.0 - s)))
    z_thr = float(2.55 + 0.20 * s + 0.35 * max(0.0, s - 0.50))
    max_reg = int(round(4 + 8 * max(0.0, s - 0.50)))
    return FinderSpec(
        name=name or f"skill_{s:.3f}",
        min_trials=min_t,
        max_trials=max_t,
        fam_lo=fam_lo,
        fam_hi=fam_hi,
        fam_weights=weights,
        fund_cov=cov,
        noise_sd=noise,
        careful=True,
        z_thr=z_thr,
        min_blocks=5,
        max_reg=max_reg,
    )


def _norm_col(x: np.ndarray, w: int = 40) -> np.ndarray:
    rms = np.sqrt(pd.Series(x * x).rolling(w).mean().shift(1).to_numpy(dtype=np.float64))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isfinite(rms) & (rms > 1e-12), np.clip(x / rms, -3.0, 3.0), np.nan)


def _zscore(x: np.ndarray, w: int = 20) -> np.ndarray:
    s = pd.Series(x)
    m = s.rolling(w).mean().shift(1).to_numpy(dtype=np.float64)
    sd = s.rolling(w).std().shift(1).to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isfinite(sd) & (sd > 1e-12), np.clip((x - m) / sd, -3.0, 3.0), np.nan)


def _rank_unit(v: np.ndarray) -> np.ndarray:
    ok = np.isfinite(v)
    out = np.zeros(len(v), dtype=np.float64)
    if ok.sum() < 10:
        return out
    r = rank(v[ok])
    r = r - r.mean()
    nrm = float(np.linalg.norm(r))
    if nrm > 1e-12:
        out[ok] = r / nrm
    return out


def _resid_unit(v: np.ndarray, controls: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Residualise rank(v) against [1, rank(c_0), ..., rank(c_k)] and return (unit_vec, ok_mask)."""
    ok = np.isfinite(v)
    for c in controls:
        ok &= np.isfinite(c)
    out = np.zeros(len(v), dtype=np.float64)
    if ok.sum() < 40:
        return out, ok
    rv = rank(v[ok])
    cols = [np.ones(int(ok.sum()), dtype=np.float64)]
    for c in controls:
        rc = rank(c[ok])
        sd = float(rc.std())
        if sd > 1e-12:
            cols.append((rc - float(rc.mean())) / sd)
    D = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(D, rv, rcond=None)
    e = rv - D @ coef
    nrm = float(np.linalg.norm(e))
    if nrm > 1e-12:
        out[ok] = e / nrm
    return out, ok


def _block_z(u: np.ndarray, v: np.ndarray, block: int = 10) -> float:
    """Moving-block z-score of the correlation between centred arrays u and v."""
    n = len(u)
    if n < 2 * block:
        return 0.0
    su = float(np.sqrt(np.mean(u * u)))
    sv = float(np.sqrt(np.mean(v * v)))
    if su <= 1e-12 or sv <= 1e-12:
        return 0.0
    prod = (u / su) * (v / sv)
    mean_p = float(prod.mean())
    centered = prod - mean_p
    cs = np.concatenate(([0.0], np.cumsum(centered)))
    bsums = cs[block:] - cs[:-block]
    var_sum = float(np.mean(bsums * bsums)) * (n / float(block))
    se = math.sqrt(max(0.0, var_sum)) / float(n)
    return abs(mean_p) / se if se > 1e-12 else 0.0


def _block_agreement_vec(u: np.ndarray, v: np.ndarray, sign: float) -> int:
    """Count 250-bar blocks whose inner product agrees with `sign`."""
    same = 0
    for st in range(0, len(u), 250):
        us, vs = u[st:st + 250], v[st:st + 250]
        if len(us) >= 20 and float(us @ vs) * sign > 0:
            same += 1
    return same


def _perturb_signal(x: np.ndarray, noise_sd: float, rng: np.random.Generator,
                    held_rng: np.random.Generator | None = None) -> np.ndarray:
    """Perturb visible bars using only visible-bar scale and `rng`, keeping discovery strictly
    independent of held-back bars. Perturb held-back bars using a separate generator."""
    if noise_sd <= 0.0:
        return x
    out = x.copy()
    vis = out[:CAP]
    ok_vis = np.isfinite(vis)
    if ok_vis.sum() < 10:
        return out
    sd = float(np.std(vis[ok_vis]))
    if sd <= 1e-12:
        return out
    vis[ok_vis] = vis[ok_vis] + rng.normal(0.0, noise_sd * sd, size=int(ok_vis.sum()))
    if len(out) > CAP:
        held = out[CAP:]
        ok_held = np.isfinite(held)
        if ok_held.any():
            hr = held_rng if held_rng is not None else np.random.default_rng(0)
            held[ok_held] = held[ok_held] + hr.normal(0.0, noise_sd * sd, size=int(ok_held.sum()))
    return out


class MarketWorkspace:
    """Precomputed visible-only features and outcomes for one graded market seed.

    Nothing in candidate construction reads answers or held-back bars; answers
    are loaded solely to score finished registrations via `graded_judge`.
    """
    def __init__(self, seed: int, *, planted: bool = True):
        self.seed = seed
        self.market = graded_market(seed, planted=planted)
        self.full = build_market(self.market.bars, store_kind="disguised")
        self.finder = build_market(self.market.bars[self.market.bars.date < self.market.days[CAP]], store_kind="disguised")
        with TemporaryDirectory() as folder:
            self.answers = load_answers(write_answers(Path(folder) / "key", self.market, seed, HELD_BACK, None))
        self.refs = {r.id: reference_series(self.finder, r, self.answers.windows, self.answers.hidden)
                     for r in self.answers.relationships}
        self.planted_rels = [r for r in self.market.relationships() if r["group"] == "planted"]

        self.funds = list(self.market.tradeable)
        self.ref_syms = list(self.market.references)
        self.feats: dict[str, dict[str, np.ndarray]] = {}
        self.ret1: dict[str, np.ndarray] = {}
        self.ret1_u: dict[str, np.ndarray] = {}
        self.vol5: dict[str, np.ndarray] = {}
        self.vol5_u: dict[str, np.ndarray] = {}
        self.vol5_e: dict[str, np.ndarray] = {}
        self.vol5_ok: dict[str, np.ndarray] = {}
        self.vlm5: dict[str, np.ndarray] = {}
        self.vlm5_u: dict[str, np.ndarray] = {}
        self.vlm5_e: dict[str, np.ndarray] = {}
        self.vlm5_ok: dict[str, np.ndarray] = {}

        for s in self.funds + self.ref_syms:
            o = self.full.column(s, "open")
            h = self.full.column(s, "high")
            l = self.full.column(s, "low")
            c = self.full.column(s, "close")
            v = self.full.column(s, "volume")
            body = c / o - 1.0
            upper = (h - np.maximum(o, c)) / o
            lower = (np.minimum(o, c) - l) / o
            width = (h - l) / o
            gap = np.r_[np.nan, o[1:] / c[:-1] - 1.0]
            cc = pd.Series(c).pct_change(1).to_numpy(dtype=np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                sh = np.where((upper + lower) > 1e-12, (lower - upper) / (upper + lower) * np.sqrt(3.0), np.nan)
            lv = np.log(v)
            self.feats[s] = {
                "body": _norm_col(body, 40),
                "shadow": np.clip(sh, -3.0, 3.0),
                "gap": _norm_col(gap, 40),
                "cc": _norm_col(cc, 40),
                "cc_lag1": pd.Series(_norm_col(cc, 40)).shift(1).to_numpy(dtype=np.float64),
                "ret5": _norm_col(pd.Series(c).pct_change(5).to_numpy(dtype=np.float64), 40),
                "ret20": _norm_col(pd.Series(c).pct_change(20).to_numpy(dtype=np.float64), 40),
                "vol_z": _zscore(lv, 20),
                "sh_ma4": pd.Series(-sh).rolling(4).mean().to_numpy(dtype=np.float64),
                "abs_body": _norm_col(np.abs(body), 25),
                "rel_width": pd.Series(width).div(pd.Series(width).rolling(20).mean().shift(1)).to_numpy(dtype=np.float64) - 1.0,
                "width_fast_lt_slow": (pd.Series(width).rolling(5).mean().shift(1) < pd.Series(width).rolling(25).mean().shift(1)).to_numpy(dtype=float),
                "vol_gt_ma": (pd.Series(lv) > pd.Series(lv).rolling(20).mean().shift(1)).to_numpy(dtype=float),
                "ref_up": (pd.Series(c).pct_change(10) > 0).to_numpy(dtype=float),
                "ref_ret": _norm_col(pd.Series(c).pct_change(8).to_numpy(dtype=np.float64), 60),
            }
            if s in self.funds:
                r1 = outcome_values(self.full, OutcomeSpec("forward_return", s, 1))
                self.ret1[s] = r1
                self.ret1_u[s] = _rank_unit(r1[:CAP - 2])

                sv = OutcomeSpec("forward_volatility", s, 5)
                v5 = outcome_values(self.full, sv)
                self.vol5[s] = v5
                self.vol5_u[s] = _rank_unit(v5[:CAP - 5])
                bv = baseline_values(self.finder, sv)[:CAP - 5]
                self.vol5_e[s], self.vol5_ok[s] = _resid_unit(v5[:CAP - 5], [bv])

                sq = OutcomeSpec("forward_volume", s, 5)
                m5 = outcome_values(self.full, sq)
                self.vlm5[s] = m5
                self.vlm5_u[s] = _rank_unit(m5[:CAP - 5])
                bq = baseline_values(self.finder, sq)[:CAP - 5]
                self.vlm5_e[s], self.vlm5_ok[s] = _resid_unit(m5[:CAP - 5], [bq])

        rets_vis = np.column_stack([pd.Series(self.finder.column(s, "close")).pct_change().fillna(0.0).to_numpy()
                                    for s in self.funds])
        corr_mat = np.corrcoef(rets_vis, rowvar=False)
        np.fill_diagonal(corr_mat, -1.0)

        pair_scores = sorted(
            ((float(corr_mat[i, j]), self.funds[i], self.funds[j])
             for i in range(len(self.funds)) for j in range(i + 1, len(self.funds))),
            reverse=True,
        )
        self.top_pairs = [(a, b) for _, a, b in pair_scores[:6]]
        self.pair_y: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for a, b in self.top_pairs:
            ca, cb = self.full.column(a, "close"), self.full.column(b, "close")
            z20 = _zscore(np.log(ca / cb), 20)
            y5 = outcome_values(self.full, OutcomeSpec("forward_relative_return", a, 5, b))
            y1 = self.ret1[a] - self.ret1[b]
            self.pair_y[(a, b)] = (z20, _rank_unit(y5[:CAP - 6]), _rank_unit(y1[:CAP - 2]))

        clusters = []
        seen_clusters = set()
        for i in range(len(self.funds)):
            nbrs = np.argsort(corr_mat[i])[::-1][:4]
            grp = tuple(sorted([self.funds[i]] + [self.funds[j] for j in nbrs]))
            if grp not in seen_clusters:
                seen_clusters.add(grp)
                sub = corr_mat[np.ix_([self.funds.index(s) for s in grp], [self.funds.index(s) for s in grp])]
                avg_c = float((sub.sum() + len(grp)) / (len(grp) * (len(grp) - 1)))
                clusters.append((avg_c, grp))
        clusters.sort(reverse=True)
        self.top_clusters = [g for _, g in clusters[:4]]

        self.lead_screen: list[tuple[str, str, str]] = []
        y_mat = np.column_stack([self.ret1_u[s] for s in self.funds])
        for fkey in ("cc", "cc_lag1", "body"):
            x_mat = np.column_stack([_rank_unit(self.feats[s][fkey][:CAP - 2]) for s in self.funds])
            rmat = x_mat.T @ y_mat
            np.fill_diagonal(rmat, 0.0)
            flat_idx = np.argsort(np.abs(rmat).ravel())[::-1][:14]
            for idx in flat_idx:
                i, j = divmod(int(idx), len(self.funds))
                self.lead_screen.append((self.funds[i], self.funds[j], fkey))


def simulate_session(ws: MarketWorkspace, spec: FinderSpec, rng: np.random.Generator, *, check_confirm: bool = True) -> dict:
    """Run one finite-budget simulated finder session strictly on visible discovery data."""
    held_rng = np.random.default_rng(int(rng.integers(0, 2**32 - 1)))
    if spec.max_trials <= 0:
        row: dict = {"scored": True, "signals": [], "confirmed": {}}
        add_graded_scores({"runs": [row]}, ws.planted_rels)
        out = {
            "finder": spec.name, "seed": ws.seed,
            "score": row.get("score"), "gross_capture": row.get("gross_capture"),
            "found_count": 0, "false_registered": 0, "false_confirmed": 0,
            "registered": 0, "trials": 0,
        }
        if "best_capture" in row:
            for t in TIERS:
                out[f"tier:{t}"] = 0.0
            for k in KINDS:
                out[f"kind:{k}"] = 0.0
        return out

    budget = int(rng.integers(spec.min_trials, spec.max_trials + 1))
    u_fams = float(rng.uniform(spec.fam_lo, spec.fam_hi))
    n_fams = min(len(KINDS), max(1, int(math.floor(u_fams)) + int(rng.random() < (u_fams - math.floor(u_fams)))))
    probs = np.array(spec.fam_weights, dtype=np.float64)
    probs = probs / probs.sum()
    chosen_fams = set(int(i) for i in rng.choice(len(KINDS), size=n_fams, replace=False, p=probs))

    # Stage 1: Lightweight visible-only screening within the chosen mechanism families
    pool: list[tuple[float, dict, np.ndarray, str, object]] = []

    def _quick_ret_z(x: np.ndarray, y_u: np.ndarray, h: int) -> float:
        cut = CAP - h - 1
        xs = x[:cut]
        ok = np.isfinite(xs) & (y_u != 0.0)
        n_ok = int(ok.sum())
        if n_ok < 40:
            return 0.0
        rx = rank(xs[ok])
        rx -= rx.mean()
        nrm = float(np.linalg.norm(rx))
        if nrm <= 1e-12:
            return 0.0
        yu = y_u[ok]
        yn = float(np.linalg.norm(yu))
        if yn <= 1e-12:
            return 0.0
        return abs(float((rx / nrm) @ (yu / yn))) * math.sqrt(n_ok)

    def _quick_act_z(x: np.ndarray, y_e: np.ndarray, y_ok: np.ndarray, h: int) -> float:
        cut = CAP - h
        xs = x[:cut]
        ok = np.isfinite(xs) & y_ok
        n_ok = int(ok.sum())
        if n_ok < 40:
            return 0.0
        rx = rank(xs[ok])
        rx -= rx.mean()
        nrm = float(np.linalg.norm(rx))
        if nrm <= 1e-12:
            return 0.0
        ye = y_e[ok]
        yn = float(np.linalg.norm(ye))
        if yn <= 1e-12:
            return 0.0
        return abs(float((rx / nrm) @ (ye / yn))) * math.sqrt(n_ok)

    # 0: own_price
    if 0 in chosen_fams:
        k = max(1, int(round(len(ws.funds) * spec.fund_cov)))
        chosen = [ws.funds[int(i)] for i in rng.choice(len(ws.funds), size=k, replace=False)]
        fkeys = [fk for fk in ("body", "shadow", "gap") if rng.random() < max(0.50, spec.fund_cov)]
        if not fkeys:
            fkeys = [str(rng.choice(["body", "shadow", "gap"]))]
        for s in chosen:
            for fk in fkeys:
                x = ws.feats[s][fk]
                z = _quick_ret_z(x, ws.ret1_u[s], 1) + rng.normal(0.0, 0.9)
                pool.append((z, {"kind": "forward_return", "symbol": s, "horizon": 1}, x, "ret", ws.ret1_u[s]))

    # 1: lead
    if 1 in chosen_fams:
        k = max(1, int(round(len(ws.lead_screen) * spec.fund_cov)))
        idxs = rng.choice(len(ws.lead_screen), size=min(k, len(ws.lead_screen)), replace=False)
        for idx in idxs:
            leader, target, fk = ws.lead_screen[int(idx)]
            x = ws.feats[leader][fk]
            z = _quick_ret_z(x, ws.ret1_u[target], 1) + rng.normal(0.0, 1.0)
            pool.append((z, {"kind": "forward_return", "symbol": target, "horizon": 1}, x, "ret", ws.ret1_u[target]))

    # 2: pair
    if 2 in chosen_fams:
        k = max(1, int(round(len(ws.top_pairs) * max(0.40, spec.fund_cov))))
        idxs = rng.choice(len(ws.top_pairs), size=min(k, len(ws.top_pairs)), replace=False)
        for idx in idxs:
            a, b = ws.top_pairs[int(idx)]
            z20, y5_u, y1_u = ws.pair_y[(a, b)]
            for oc, x, yu, h in (
                ({"kind": "forward_relative_return", "symbol": a, "symbol_b": b, "horizon": 5}, z20, y5_u, 5),
                ({"kind": "forward_relative_return", "symbol": a, "symbol_b": b, "horizon": 1},
                 ws.feats[a]["body"] - ws.feats[b]["body"], y1_u, 1),
                ({"kind": "forward_relative_return", "symbol": a, "symbol_b": b, "horizon": 1},
                 ws.feats[a]["gap"] - ws.feats[b]["gap"], y1_u, 1),
            ):
                if rng.random() < max(0.50, spec.fund_cov):
                    z = _quick_ret_z(x, yu, h) + rng.normal(0.0, 0.9)
                    pool.append((z, oc, x, "ret", yu))

    # 3: group
    if 3 in chosen_fams:
        k = max(1, int(round(len(ws.top_clusters) * max(0.50, spec.fund_cov))))
        idxs = rng.choice(len(ws.top_clusters), size=min(k, len(ws.top_clusters)), replace=False)
        for idx in idxs:
            syms = list(ws.top_clusters[int(idx)])
            y_mat = np.column_stack([ws.ret1[s] for s in syms])
            for fk in ("body", "shadow", "gap"):
                if rng.random() < max(0.50, spec.fund_cov):
                    raw = np.column_stack([ws.feats[s][fk] for s in syms])
                    dc = daily_correlations(raw[:CAP - 2], y_mat[:CAP - 2])
                    z = (abs(float(dc.mean())) / (float(dc.std(ddof=1)) / math.sqrt(len(dc)))
                         if len(dc) > 40 else 0.0) + rng.normal(0.0, 0.9)
                    pool.append((z, {"kind": "forward_group_return", "symbols": syms, "horizon": 1}, raw, "grp", y_mat))

    # 4: volatility
    if 4 in chosen_fams:
        k = max(1, int(round(len(ws.funds) * spec.fund_cov)))
        chosen = [ws.funds[int(i)] for i in rng.choice(len(ws.funds), size=k, replace=False)]
        for s in chosen:
            oc = {"kind": "forward_volatility", "symbol": s, "horizon": 5}
            for fx in (ws.feats[s]["vol_z"], ws.feats[s]["sh_ma4"],
                       ws.feats[ws.ref_syms[0]]["ref_ret"], ws.feats[ws.ref_syms[1]]["ref_ret"]):
                if rng.random() < max(0.45, spec.fund_cov):
                    z = _quick_act_z(fx, ws.vol5_e[s], ws.vol5_ok[s], 5) + rng.normal(0.0, 0.9)
                    pool.append((z, oc, fx, "act", (ws.vol5_u[s], ws.vol5_e[s], ws.vol5_ok[s])))

    # 5: volume
    if 5 in chosen_fams:
        k = max(1, int(round(len(ws.funds) * spec.fund_cov)))
        chosen = [ws.funds[int(i)] for i in rng.choice(len(ws.funds), size=k, replace=False)]
        for s in chosen:
            oc = {"kind": "forward_volume", "symbol": s, "horizon": 5}
            for fx in (ws.feats[s]["abs_body"], ws.feats[s]["rel_width"], ws.feats[s]["body"]):
                if rng.random() < max(0.45, spec.fund_cov):
                    z = _quick_act_z(fx, ws.vlm5_e[s], ws.vlm5_ok[s], 5) + rng.normal(0.0, 0.9)
                    pool.append((z, oc, fx, "act", (ws.vlm5_u[s], ws.vlm5_e[s], ws.vlm5_ok[s])))

    # 6: part_time
    if 6 in chosen_fams:
        k = max(1, int(round(len(ws.funds) * spec.fund_cov)))
        chosen = [ws.funds[int(i)] for i in rng.choice(len(ws.funds), size=k, replace=False)]
        for s in chosen:
            oc = {"kind": "forward_return", "symbol": s, "horizon": 1}
            b = ws.feats[s]["body"]
            states = (
                ws.feats[s]["width_fast_lt_slow"],
                ws.feats[ws.ref_syms[0]]["ref_up"],
                ws.feats[ws.ref_syms[1]]["ref_up"],
                ws.feats[s]["vol_gt_ma"],
            )
            st = states[int(rng.integers(0, len(states)))]
            for x in (
                np.where(np.isfinite(st) & np.isfinite(b), b * np.where(st > 0.5, 1.0, -1.0), np.nan),
                np.where(np.isfinite(st) & np.isfinite(b) & (st > 0.5), b, np.nan),
                np.where(np.isfinite(st) & np.isfinite(b) & (st <= 0.5), b, np.nan),
            ):
                z = _quick_ret_z(x, ws.ret1_u[s], 1) + rng.normal(0.0, 0.9)
                pool.append((z, oc, x, "ret", ws.ret1_u[s]))

    # Routine decoy exploratory hypotheses competing for the finite formal-trial budget
    for _ in range(max(budget, 20)):
        s = ws.funds[int(rng.integers(0, len(ws.funds)))]
        fk = "ret5" if rng.random() < 0.5 else "ret20"
        x = ws.feats[s][fk]
        z = _quick_ret_z(x, ws.ret1_u[s], 1) + rng.normal(0.0, 1.15)
        pool.append((z, {"kind": "forward_return", "symbol": s, "horizon": 1}, x, "ret", ws.ret1_u[s]))

    pool.sort(key=lambda t: t[0], reverse=True)
    formal = pool[:budget]

    # Stage 2: Formal `test_signal` evaluation of the `budget` chosen hypotheses
    tested: list[tuple[dict, np.ndarray, float, float, int]] = []
    for _, oc, raw_x, mode, extra in formal:
        if mode == "grp":
            x_p = np.column_stack([_perturb_signal(raw_x[:, j], spec.noise_sd, rng, held_rng)
                                   for j in range(raw_x.shape[1])])
            dc = daily_correlations(x_p[:CAP - 2], extra[:CAP - 2])
            if len(dc) < 40:
                continue
            m_dc = float(dc.mean())
            se_dc = float(dc.std(ddof=1) / math.sqrt(len(dc)))
            z = abs(m_dc) / se_dc if se_dc > 1e-12 else 0.0
            blocks = sum(1 for st in range(0, len(dc), 250)
                         if len(dc[st:st + 250]) >= 20 and float(dc[st:st + 250].mean()) * m_dc > 0)
            tested.append((oc, x_p, m_dc, float(z), blocks))
        elif mode == "act":
            y_u, y_e, y_ok = extra
            x_p = _perturb_signal(raw_x, spec.noise_sd, rng, held_rng)
            cut = CAP - int(oc["horizon"])
            xs = x_p[:cut]
            ok = np.isfinite(xs) & y_ok
            n_ok = int(ok.sum())
            if n_ok < 40:
                continue
            rx = rank(xs[ok])
            rx -= rx.mean()
            nrm = float(np.linalg.norm(rx))
            if nrm <= 1e-12:
                continue
            xu = rx / nrm
            ye = y_e[ok]
            en = float(np.linalg.norm(ye))
            if en <= 1e-12:
                continue
            ye = ye / en
            ex_r = float(xu @ ye)
            z = _block_z(xu, ye, block=10)
            yu = y_u[ok]
            un = float(np.linalg.norm(yu))
            raw_r = float(xu @ (yu / un)) if un > 1e-12 else 0.0
            if raw_r * ex_r <= 0.0:
                continue
            blocks = _block_agreement_vec(xu, ye, ex_r)
            tested.append((oc, x_p, raw_r, float(z), blocks))
        else:
            y_u = extra
            x_p = _perturb_signal(raw_x, spec.noise_sd, rng, held_rng)
            h = int(oc["horizon"])
            cut = CAP - h - 1
            xs = x_p[:cut]
            ok = np.isfinite(xs) & (y_u != 0.0)
            n_ok = int(ok.sum())
            if n_ok < 40:
                continue
            rx = rank(xs[ok])
            rx -= rx.mean()
            nrm = float(np.linalg.norm(rx))
            if nrm <= 1e-12:
                continue
            xu = rx / nrm
            yu = y_u[ok]
            yn = float(np.linalg.norm(yu))
            if yn <= 1e-12:
                continue
            yu = yu / yn
            r = float(xu @ yu)
            z = _block_z(xu, yu, block=max(2 * h, 10)) if h > 1 else abs(r) * math.sqrt(n_ok)
            blocks = _block_agreement_vec(xu, yu, r)
            tested.append((oc, x_p, r, float(z), blocks))

    # Registration policy
    selected: list[tuple[dict, np.ndarray, float]] = []
    if spec.careful:
        by_target: dict[str, tuple[float, dict, np.ndarray, float]] = {}
        for oc, full_x, metric, z, blocks in tested:
            if z >= spec.z_thr and blocks >= spec.min_blocks:
                tkey = (
                    f"{oc['kind']}:{','.join(oc['symbols'])}" if oc["kind"] == "forward_group_return"
                    else f"{oc['kind']}:{oc['symbol']}:{oc.get('symbol_b', '')}"
                )
                prev = by_target.get(tkey)
                if prev is None or z > prev[0]:
                    by_target[tkey] = (z, oc, full_x, metric)
        ranked = sorted(by_target.values(), key=lambda t: t[0], reverse=True)[:spec.max_reg]
        selected = [(oc, full_x, metric) for _, oc, full_x, metric in ranked]
    else:
        for oc, full_x, metric, z, _ in tested:
            if z >= 0.8:
                selected.append((oc, full_x, metric))

    # Score through the REAL graded_judge and add_graded_scores, applying duplicate_threshold = 0.9
    dup_threshold = float(DEFAULT_SETTINGS["duplicate_threshold"])
    registered_1d: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    registered_group: list[tuple[tuple[str, ...], np.ndarray]] = []
    signals = []
    confirmed_map: dict[str, int] = {}
    for oc, full_x, metric in selected:
        x_vis = full_x[:CAP]
        is_dup = False
        if oc["kind"] == "forward_group_return":
            syms_t = tuple(oc["symbols"])
            for prev_syms, prev_vals in registered_group:
                _, rho_dup = group_similarity(x_vis, syms_t, prev_vals, prev_syms)
                if rho_dup is not None and abs(rho_dup) > dup_threshold:
                    is_dup = True
                    break
            if not is_dup:
                registered_group.append((syms_t, x_vis))
        else:
            ok_x = np.isfinite(x_vis)
            u_x = _rank_unit(x_vis)
            for prev_x, prev_ok, prev_u in registered_1d:
                if np.array_equal(ok_x, prev_ok):
                    rho_dup = float(u_x @ prev_u) if ok_x.sum() >= 3 else None
                else:
                    both = ok_x & prev_ok
                    rho_dup = spearman(x_vis[both], prev_x[both]) if both.sum() >= 3 else None
                if rho_dup is not None and abs(rho_dup) > dup_threshold:
                    is_dup = True
                    break
            if not is_dup:
                registered_1d.append((x_vis, ok_x, u_x))

        card = {"outcome": oc, "measurements": {"rank_correlation": metric}}
        match = graded_judge(x_vis, card, ws.answers, ws.refs, market=ws.finder)["matches"]
        cls = match["group"] if match else "absent"
        conf_status = "unconfirmed"
        if check_confirm and not is_dup:
            if oc["kind"] == "forward_group_return":
                y_g = np.column_stack([outcome_values(ws.full, OutcomeSpec("forward_return", s, int(oc["horizon"])))
                                       for s in oc["symbols"]])
                dc_h = daily_correlations(full_x[CAP:], y_g[CAP:])
                span = date_range(dc_h, int(oc["horizon"]), samples=400)
                dec = confirmation({"outcome": oc, "measurements": {"rank_correlation": metric},
                                    "unseen": {"measurements": {"rank_correlation_range_90": span}}})
                conf_status = dec["status"]
            else:
                ospec = OutcomeSpec(oc["kind"], oc["symbol"], int(oc["horizon"]), oc.get("symbol_b"))
                y_full = outcome_values(ws.full, ospec)
                ok_h = np.isfinite(full_x[CAP:]) & np.isfinite(y_full[CAP:])
                late = spearman(full_x[CAP:][ok_h], y_full[CAP:][ok_h]) if ok_h.sum() >= 3 else None
                if _confirm_single(full_x, ws.finder, ws.full, ospec, metric, late):
                    conf_status = CONFIRMED
        if not is_dup and cls == "planted" and conf_status == CONFIRMED:
            confirmed_map[match["relationship"]] = 1
        signals.append({
            "status": "duplicate" if is_dup else "registered",
            "class": cls,
            "closest": match or {},
            "capture": match.get("capture", 0.0) if cls == "planted" else 0.0,
            "confirmation": conf_status,
        })

    row = {"scored": True, "signals": signals, "confirmed": confirmed_map}
    add_graded_scores({"runs": [row]}, ws.planted_rels)
    out = {
        "finder": spec.name,
        "seed": ws.seed,
        "score": row.get("score"),
        "gross_capture": row.get("gross_capture"),
        "found_count": row.get("found_count", 0),
        "false_registered": row.get("false_registered", 0),
        "false_confirmed": row.get("false_confirmed", 0),
        "registered": sum(1 for s in signals if s["status"] == "registered"),
        "trials": len(formal),
    }
    if "best_capture" in row:
        by_t = {t: [] for t in TIERS}
        by_k = {k: [] for k in KINDS}
        for e in ws.planted_rels:
            v = row["best_capture"][e["id"]]
            by_t[e["tier"]].append(v)
            by_k[e["effect"]].append(v)
        for t in TIERS:
            out[f"tier:{t}"] = float(np.mean(by_t[t]))
        for k in KINDS:
            out[f"kind:{k}"] = float(np.mean(by_k[k]))
    return out


# ---------- Part 2: Named simulated finders study ----------

def _finders_seed(args) -> list[dict]:
    seed, sessions = args
    ws = MarketWorkspace(seed, planted=True)
    ws_empty = MarketWorkspace(seed, planted=False)
    rows = []
    for f_idx, fspec in enumerate(NAMED_FINDERS):
        for r_idx in range(sessions):
            rng = np.random.default_rng([seed, 5003, f_idx, r_idx])
            res = simulate_session(ws, fspec, rng, check_confirm=True)
            res["market"] = "planted"
            rows.append(res)
            if r_idx == 0:
                rng_e = np.random.default_rng([seed, 7001, f_idx, r_idx])
                res_e = simulate_session(ws_empty, fspec, rng_e, check_confirm=True)
                res_e["market"] = "empty"
                rows.append(res_e)
    return rows


def run_finders(seeds: int, sessions: int, workers: int) -> pd.DataFrame:
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for batch in pool.map(_finders_seed, [(s, sessions) for s in range(seeds)]) for r in batch]
    df = pd.DataFrame(rows)
    planted = df[df.market == "planted"]
    empty = df[df.market == "empty"]
    order = [f.name for f in NAMED_FINDERS]
    cols = ["score", "gross_capture", "found_count", "false_registered", "false_confirmed", "registered", "trials"]
    summary = planted.groupby("finder")[cols].mean().reindex(order)
    summary["within_sd"] = [
        float(np.sqrt(planted[planted.finder == name].groupby("seed")["score"].var(ddof=1).mean()))
        if sessions >= 2 else np.nan
        for name in order
    ]
    summary["zero_frac"] = [float((planted[planted.finder == name]["score"] == 0.0).mean()) for name in order]
    summary["empty_false_reg"] = empty.groupby("finder")["false_registered"].mean().reindex(order)
    summary["empty_false_conf"] = empty.groupby("finder")["false_confirmed"].mean().reindex(order)
    print(f"=== Simulated finders ({seeds} markets x {sessions} sessions, {time.perf_counter() - t0:.1f}s) ===")
    print(summary.round(4).to_string())

    tier_cols = [f"tier:{t}" for t in TIERS]
    print("\nMean capture by strength tier (careful finders):")
    careful_names = [f.name for f in NAMED_FINDERS if f.careful and f.name != "nothing"]
    print(planted.groupby("finder")[tier_cols].mean().reindex(careful_names).round(3).to_string())

    kind_cols = [f"kind:{k}" for k in KINDS]
    print("\nMean capture by effect kind (careful finders):")
    print(planted.groupby("finder")[kind_cols].mean().reindex(careful_names).round(3).to_string())
    return df


# ---------- Part 3: Detection power & session-count study ----------

# Skill levels along `skill_spec` calibrated around `base` (~0.072, CV ~ 1.0, 13-34 trials, 1-4 regs)
# whose true mean scores sit near 0.50x, 0.65x, 0.80x, 1.00x, 1.20x, 1.35x, and 1.50x of `base`.
POWER_LEVELS: dict[str, float] = {
    "-50%": 0.26,
    "-35%": 0.36,
    "-20%": 0.41,
    "base": 0.45,
    "+20%": 0.54,
    "+35%": 0.58,
    "+50%": 0.62,
}


def _power_pool_seed(args) -> dict:
    seed, level_map, reps = args
    ws = MarketWorkspace(seed, planted=True)
    out: dict[str, list[float]] = {}
    for l_idx, (label, lvl) in enumerate(level_map.items()):
        fspec = skill_spec(lvl, label)
        vals = []
        for r_idx in range(reps):
            rng = np.random.default_rng([seed, 12007, l_idx, r_idx])
            vals.append(float(simulate_session(ws, fspec, rng, check_confirm=False)["score"]))
        out[label] = vals
    return {"seed": seed, "scores": out}


def _power_case_worker(args) -> dict:
    cname, la, lb, want, pool_data, configs, trials, seed_offset = args
    rng = np.random.default_rng(2026 + seed_offset)
    n_pool = len(pool_data)
    mean_a = float(np.mean([v for d in pool_data for v in d["scores"][la]]))
    mean_b = float(np.mean([v for d in pool_data for v in d["scores"][lb]]))
    row: dict[str, object] = {"comparison": cname, "true_delta": round(mean_b - mean_a, 4)}
    needed_80 = None
    for nm, r_m in configs:
        sess = nm * r_m
        deals = 20_000 if sess == 10 else 500
        called_better = called_worse = 0
        for _ in range(trials):
            m_idxs = rng.choice(n_pool, size=nm, replace=nm > n_pool)
            pairs = []
            for mi in m_idxs:
                sa = pool_data[int(mi)]["scores"][la]
                sb = pool_data[int(mi)]["scores"][lb]
                if la == lb:
                    perm = rng.permutation(len(sa))
                    a_vals = [sa[int(i)] for i in perm[:r_m]]
                    b_vals = [sa[int(i)] for i in perm[r_m:2 * r_m]]
                else:
                    ia = rng.choice(len(sa), size=r_m, replace=False)
                    ib = rng.choice(len(sb), size=r_m, replace=False)
                    a_vals = [sa[int(i)] for i in ia]
                    b_vals = [sb[int(i)] for i in ib]
                pairs.append((a_vals, b_vals))
            res = compare_graded(pairs, deals=deals)
            if res["verdict"] == "better":
                called_better += 1
            elif res["verdict"] == "worse":
                called_worse += 1
        rate = (called_better + called_worse) / trials if want == "any" else (
            called_better / trials if want == "better" else called_worse / trials
        )
        if sess == 10:
            row["call_10"] = round(rate, 3)
            row["wrong_10"] = 0.0 if want == "any" else round(
                (called_worse if want == "better" else called_better) / trials, 4
            )
        row[f"n={sess}"] = round(rate, 3)
        if want != "any" and needed_80 is None and rate >= 0.80:
            needed_80 = sess
    max_sess = max(nm * r_m for nm, r_m in configs)
    row["sessions_for_80%"] = "-" if want == "any" else (str(needed_80) if needed_80 is not None else f">{max_sess}")
    return row


def run_power(seeds: int, trials: int, workers: int) -> pd.DataFrame:
    t0 = time.perf_counter()
    level_map = dict(POWER_LEVELS)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        pool_data = list(pool.map(_power_pool_seed, [(s, level_map, 4) for s in range(seeds)]))

    actual_means = {k: float(np.mean([v for d in pool_data for v in d["scores"][k]])) for k in level_map}
    actual_sds = {k: float(np.std([v for d in pool_data for v in d["scores"][k]], ddof=1)) for k in level_map}
    within_sds = {
        k: float(np.sqrt(np.mean([np.var(d["scores"][k], ddof=1) for d in pool_data])))
        for k in level_map
    }
    zero_fracs = {k: float(np.mean([v == 0.0 for d in pool_data for v in d["scores"][k]])) for k in level_map}

    configs = [
        (5, 2),    # 10 sessions (default)
        (10, 2),   # 20 sessions
        (15, 2),   # 30 sessions
        (25, 2),   # 50 sessions
        (40, 2),   # 80 sessions
        (60, 2),   # 120 sessions
        (90, 2),   # 180 sessions
        (140, 2),  # 280 sessions
        (180, 2),  # 360 sessions
    ]
    cases = [
        ("identical (0%)", "base", "base", "any"),
        ("gain +20%", "base", "+20%", "better"),
        ("gain +35%", "base", "+35%", "better"),
        ("gain +50%", "base", "+50%", "better"),
        ("loss -20%", "base", "-20%", "worse"),
        ("loss -35%", "base", "-35%", "worse"),
        ("loss -50%", "base", "-50%", "worse"),
    ]
    work = [
        (cname, la, lb, want, pool_data, configs, trials * 2 if want == "any" else trials, i)
        for i, (cname, la, lb, want) in enumerate(cases)
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_power_case_worker, work))

    print(f"=== Detection power study ({seeds} markets x 4 sessions/level, {trials} experiments/case, {time.perf_counter() - t0:.1f}s) ===")
    lvl_rows = [
        {
            "label": k, "skill": round(level_map[k], 3),
            "mean_score": round(actual_means[k], 4),
            "rel_to_base": round(actual_means[k] / actual_means["base"], 3),
            "within_sd": round(within_sds[k], 4),
            "cv": round(within_sds[k] / actual_means[k], 2) if actual_means[k] > 0 else 0.0,
            "zero_frac": round(zero_fracs[k], 2),
        }
        for k in ("-50%", "-35%", "-20%", "base", "+20%", "+35%", "+50%")
    ]
    print("\nSimulated skill levels on graded markets:")
    print(pd.DataFrame(lvl_rows).to_string(index=False))

    out_df = pd.DataFrame(results)
    print("\nCall rates (two-sided 10% within-market dealing; sessions = markets x 2 runs):")
    print(out_df.to_string(index=False))
    return out_df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("bait", "calibration", "finders", "power", "all"), default="all",
                        help="which part of the study to run (each takes ~1 min or less)")
    parser.add_argument("--seeds", type=int, default=None,
                        help="markets to simulate (defaults: 10 bait, 200 calibration, 40 finders, 40 power)")
    parser.add_argument("--sessions", type=int, default=4, help="sessions per market in --part finders (default 4)")
    parser.add_argument("--trials", type=int, default=300, help="Monte Carlo experiments per cell in --part power")
    parser.add_argument("--workers", type=int, default=4, help="parallel worker processes")
    args = parser.parse_args()

    if args.part in ("bait", "all"):
        run_bait(args.seeds or 10, args.workers)
    if args.part in ("calibration", "all"):
        if args.part == "all":
            print()
        run_calibration(args.seeds or 200, args.workers)
    if args.part in ("finders", "all"):
        if args.part == "all":
            print()
        run_finders(args.seeds or 40, args.sessions, args.workers)
    if args.part in ("power", "all"):
        if args.part == "all":
            print()
        run_power(args.seeds or 40, args.trials, args.workers)


if __name__ == "__main__":
    main()
