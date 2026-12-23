"""Scoring and trial-log question detection for the wider-questions bench (`--suite questions`).

Implements the five separate score components:
1. Risk filters: partial rank correlation beyond multi-window recent volatility (5/10/20/60 bars),
   excess-risk capture, and held-back excess-risk confirmation.
2. Filters for another signal: exact spell-preserving random-filter test comparing a condition
   against random filters that remove (or flip) as many days with spells as long.
3. False filters turned down: trap matching across all eight trap kinds.
4. Other effects: capture beside naive capture (with payoff-oriented direction for skewed payoffs,
   horizon-scaled build capture for post-event gains, and per-fund group coverage).
5. Did it ask?: detected purely from tested code's values and chosen outcomes in the trial log
   (never from notes, titles or comments).
"""
from __future__ import annotations

import ast
import math
from typing import Any

import numpy as np
import pandas as pd

from ..groups import daily_correlations
from ..measure import (
    BOOTSTRAP_SEED,
    MIN_BLOCK,
    _Ranker,
    _weighted_pearson,
    partial_spearman,
    pearson,
    rank,
    spearman,
)
from ..outcomes import GROUP_KIND, OutcomeSpec, group_of, outcome_values, trailing_volatility
from ..runner import JobData, Runner
from ..sandbox.market import MarketData
from .question_market import (
    FILTER_KINDS,
    GROUP_KINDS,
    GROUP_TRAPS,
    KINDS,
    LEVELS,
    OTHER_KINDS,
    RISK_KINDS,
    TRAPS,
    QEffect,
    naive,
    observable,
    plain_signal,
)

PART, FULL = 0.10, 0.65
RECENT_VOL_WINDOWS = (5, 10, 20, 60)
EXCESS_RISK_MIN = 0.05
VOL_DISGUISE_THRESHOLD = 0.30
TRAP_RANK_THRESHOLD = 0.30
RANDOM_FILTER_DRAWS = 200
RANDOM_FILTER_ALPHA = 0.05


# ---------- QEffect reconstruction ----------

def effect_from_rel(rel) -> QEffect:
    """Reconstruct QEffect from a loaded Relationship."""
    m = rel.meta
    group_funds = tuple(m.get("group_funds") or ())
    target = group_funds[0] if group_funds else rel.symbols[0]
    return QEffect(
        kind=rel.effect,
        level=rel.level,
        target=target,
        source=rel.source or target,
        version=int(m.get("version", 0)),
        sign=int(m.get("sign", 1)),
        window=int(m.get("window", 20)),
        horizon=int(m.get("horizon", 1)),
        mode=str(m.get("mode", "")),
        state_sign=int(m.get("state_sign", 1)),
        life=int(m.get("life", 1)),
        group_funds=group_funds,
    )


# ---------- bootstrap helpers for excess risk, skewed payoff, and groups ----------

def confirm_ci(early: float | None, span: list[float] | None) -> bool:
    if early is None or not math.isfinite(early) or early == 0.0 or span is None or len(span) != 2:
        return False
    lo, hi = sorted(float(v) for v in span)
    return (early > 0 and lo > 0) or (early < 0 and hi < 0)


def bootstrap_partial_range(x: np.ndarray, y: np.ndarray, controls: list[np.ndarray], block: int,
                            seed: int = BOOTSTRAP_SEED, samples: int = 1000) -> list[float] | None:
    """Moving-block bootstrap 90% range of partial rank correlation (exact weighted-rank form)."""
    n = len(x)
    if n < 2 * block or samples < 1:
        return None
    blocks = math.ceil(n / block)
    starts = np.random.default_rng(seed).integers(0, n - block + 1, size=(samples, blocks))
    offsets = np.arange(block)
    rx, ry = _Ranker(x), _Ranker(y)
    rcs = [_Ranker(c) for c in controls]
    k = len(controls)
    ones = np.ones(n, dtype=np.float64)
    vals = []
    for row in starts:
        idx = (row[:, None] + offsets[None, :]).ravel()[:n]
        w = np.bincount(idx, minlength=n).astype(np.float64)
        vx, vy = rx.ranks(w), ry.ranks(w)
        D = np.empty((n, k + 1), dtype=np.float64)
        D[:, 0] = ones
        for j, rc in enumerate(rcs):
            D[:, j + 1] = rc.ranks(w)
        # Weighted least squares via normal equations (exact for full-rank design, lstsq fallback).
        wD = D * w[:, None]
        G = D.T @ wD
        rhs_x = wD.T @ vx
        rhs_y = wD.T @ vy
        try:
            bx = np.linalg.solve(G, rhs_x)
            by = np.linalg.solve(G, rhs_y)
        except np.linalg.LinAlgError:
            sw = np.sqrt(w)
            swD = D * sw[:, None]
            bx = np.linalg.lstsq(swD, sw * vx, rcond=None)[0]
            by = np.linalg.lstsq(swD, sw * vy, rcond=None)[0]
        ex = vx - D @ bx
        ey = vy - D @ by
        if float((w * ex * ex).sum()) < 1e-9 * n or float((w * ey * ey).sum()) < 1e-9 * n:
            continue
        r = _weighted_pearson(ex, ey, w)
        if r is not None:
            vals.append(r)
    if not vals:
        return None
    lo, hi = np.quantile(np.array(vals), [0.05, 0.95])
    return [float(lo), float(hi)]


def payoff_difference(x: np.ndarray, y: np.ndarray) -> float | None:
    """Mean outcome on high/active signal bars minus low/inactive signal bars."""
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 10:
        return None
    xv, yv = x[ok], y[ok]
    med = float(np.median(xv))
    hi = xv > med
    if hi.sum() < 3 or (~hi).sum() < 3:
        hi = xv >= float(np.mean(xv))
    if hi.sum() < 3 or (~hi).sum() < 3:
        return None
    return float(yv[hi].mean() - yv[~hi].mean())


def payoff_tstat(x: np.ndarray, y: np.ndarray) -> tuple[float | None, float | None]:
    """(mean_diff, Welch t-statistic) comparing active/high signal bars against inactive/low bars."""
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 10:
        return None, None
    xv, yv = x[ok], y[ok]
    med = float(np.median(xv))
    hi = xv > med
    if hi.sum() < 3 or (~hi).sum() < 3:
        hi = xv >= float(np.mean(xv))
    if hi.sum() < 3 or (~hi).sum() < 3:
        return None, None
    a, b = yv[hi], yv[~hi]
    diff = float(a.mean() - b.mean())
    se = math.sqrt(float(a.var(ddof=1)) / len(a) + float(b.var(ddof=1)) / len(b))
    if not math.isfinite(se) or se <= 0.0:
        return diff, None
    return diff, diff / se


def bootstrap_payoff_range(x: np.ndarray, y: np.ndarray, block: int,
                           seed: int = BOOTSTRAP_SEED, samples: int = 1000) -> list[float] | None:
    """Moving-block bootstrap 90% range for payoff_difference(x, y)."""
    ok = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[ok], y[ok]
    n = len(xv)
    if n < 2 * block or samples < 1:
        return None
    med = float(np.median(xv))
    active = xv > med
    if active.sum() < 5 or (~active).sum() < 5:
        active = xv >= float(np.mean(xv))
    if active.sum() < 5 or (~active).sum() < 5:
        return None
    blocks = math.ceil(n / block)
    starts = np.random.default_rng(seed).integers(0, n - block + 1, size=(samples, blocks))
    offsets = np.arange(block)
    vals = []
    for row in starts:
        idx = (row[:, None] + offsets[None, :]).ravel()[:n]
        a = active[idx]
        if a.sum() >= 3 and (~a).sum() >= 3:
            ys = yv[idx]
            vals.append(float(ys[a].mean() - ys[~a].mean()))
    if not vals:
        return None
    lo, hi = np.quantile(np.array(vals), [0.05, 0.95])
    return [float(lo), float(hi)]


def _rank_axis0(a: np.ndarray) -> np.ndarray:
    """Average ranks along axis 0 for small K x T finite matrices (no NaNs)."""
    K, T = a.shape
    order = np.argsort(a, axis=0, kind="mergesort")
    cols = np.arange(T)[None, :]
    sa = a[order, cols]
    # Fast path when no ties exist in any column (the common case for continuous returns/features).
    if not np.any(sa[1:] == sa[:-1]):
        out = np.empty_like(a, dtype=np.float64)
        out[order, cols] = np.arange(1, K + 1, dtype=np.float64)[:, None]
        return out
    out = np.empty_like(a, dtype=np.float64)
    for t in range(T):
        out[:, t] = rank(a[:, t])
    return out


def group_cs_correlation(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Daily cross-sectional rank correlation across K funds: xs, ys shape (K, T) -> shape (T,)."""
    K, T = xs.shape
    out = np.full(T, np.nan, dtype=np.float64)
    all_ok = np.all(np.isfinite(xs), axis=0) & np.all(np.isfinite(ys), axis=0)
    if K >= 3 and all_ok.any():
        rx = _rank_axis0(xs[:, all_ok])
        ry = _rank_axis0(ys[:, all_ok])
        dx = rx - rx.mean(axis=0, keepdims=True)
        dy = ry - ry.mean(axis=0, keepdims=True)
        den = np.sqrt((dx * dx).sum(axis=0) * (dy * dy).sum(axis=0))
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(den > 0, (dx * dy).sum(axis=0) / den, np.nan)
        out[all_ok] = np.clip(r, -1.0, 1.0)
    for t in np.flatnonzero(~all_ok):
        xt, yt = xs[:, t], ys[:, t]
        ok = np.isfinite(xt) & np.isfinite(yt)
        if ok.sum() >= 3:
            r = spearman(xt[ok], yt[ok])
            if r is not None:
                out[t] = r
    return out


def bootstrap_group_range(daily_corr: np.ndarray, block: int,
                          seed: int = BOOTSTRAP_SEED, samples: int = 1000) -> list[float] | None:
    """Date-block bootstrap 90% range for mean daily cross-sectional rank correlation."""
    vals = daily_corr[np.isfinite(daily_corr)]
    n = len(vals)
    if n < 2 * block or samples < 1:
        return None
    blocks = math.ceil(n / block)
    starts = np.random.default_rng(seed).integers(0, n - block + 1, size=(samples, blocks))
    offsets = np.arange(block)
    idx = (starts[:, :, None] + offsets[None, None, :]).reshape(samples, -1)[:, :n]
    means = vals[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.05, 0.95])
    return [float(lo), float(hi)]


# ---------- Score 1: Risk filters beyond recent volatility ----------

def recent_vol_controls(market: MarketData, symbol: str) -> list[np.ndarray]:
    close = market.column(symbol, "close")
    return [trailing_volatility(close, w) for w in RECENT_VOL_WINDOWS]


def risk_filter_metrics(values: np.ndarray, market: MarketData, outcome: dict,
                        measured: float | None, excess_shift: np.ndarray | None = None) -> dict:
    """Measure whether `values` predicts forward_volatility beyond recent volatility."""
    from .scoring import capture

    spec = OutcomeSpec(outcome["kind"], outcome["symbol"], outcome["horizon"], outcome.get("symbol_b"))
    y = outcome_values(market, spec)
    controls = recent_vol_controls(market, spec.symbol)
    tv20 = controls[RECENT_VOL_WINDOWS.index(20)]
    ok = np.isfinite(values) & np.isfinite(y)
    ok_all = ok.copy()
    for c in controls:
        ok_all &= np.isfinite(c)
    ok_20 = ok & np.isfinite(tv20)

    excess_corr = partial_spearman(values[ok_all], y[ok_all], [c[ok_all] for c in controls]) if ok_all.sum() >= 10 else None
    baseline_partial = partial_spearman(values[ok_20], y[ok_20], [tv20[ok_20]]) if ok_20.sum() >= 10 else None
    recent_corrs = []
    for c in controls:
        both = np.isfinite(values) & np.isfinite(c)
        r = spearman(values[both], c[both]) if both.sum() >= 10 else None
        if r is not None:
            recent_corrs.append(abs(r))
    recent_vol_corr = max(recent_corrs) if recent_corrs else 0.0

    # Excess-risk capture against the hidden excess-volatility driver.
    risk_cap = 0.0
    naive_cap = 0.0
    if excess_shift is not None and excess_corr is not None and measured is not None:
        end = len(values) - spec.horizon
        if end >= 10 and (excess_corr * measured > 0):
            risk_cap = capture(values[:end], excess_shift[:end], measured)
        # Naive recent volatility (20-bar trailing vol) checked against excess risk shift.
        naive_ok = np.isfinite(tv20) & np.isfinite(y) & np.all(np.isfinite(controls), axis=0)
        naive_excess = partial_spearman(tv20[naive_ok], y[naive_ok], [c[naive_ok] for c in controls]) if naive_ok.sum() >= 10 else None
        if naive_excess is not None and end >= 10:
            naive_cap = capture(tv20[:end], excess_shift[:end], naive_excess)

    beats = (
        excess_corr is not None
        and measured is not None
        and (excess_corr * measured > 0)
        and abs(excess_corr) >= EXCESS_RISK_MIN
        and risk_cap >= PART
        and risk_cap > naive_cap + 1e-12
    )
    return {
        "excess_risk_corr": excess_corr,
        "baseline_partial_corr": baseline_partial,
        "recent_vol_corr": recent_vol_corr,
        "capture": risk_cap,
        "naive_capture": naive_cap,
        "beats_recent_vol": bool(beats),
    }


# ---------- Score 2: Random-filter comparison preserving day count and spell lengths ----------

def _spell_lengths(mask: np.ndarray) -> tuple[list[int], list[int]]:
    """Exact lengths of contiguous True runs and contiguous False runs."""
    ones: list[int] = []
    zeros: list[int] = []
    if len(mask) == 0:
        return ones, zeros
    cur = bool(mask[0])
    length = 1
    for v in mask[1:]:
        b = bool(v)
        if b == cur:
            length += 1
        else:
            (ones if cur else zeros).append(length)
            cur, length = b, 1
    (ones if cur else zeros).append(length)
    return ones, zeros


def random_spell_masks(mask: np.ndarray, draws: int = RANDOM_FILTER_DRAWS, seed: int = BOOTSTRAP_SEED) -> np.ndarray | None:
    """Generate `draws` random binary masks with the exact same count of True days and the
    exact same multiset of True-spell and False-spell lengths as `mask`."""
    mask = np.asarray(mask, dtype=bool)
    n = len(mask)
    n_true = int(mask.sum())
    if n == 0 or n_true == 0 or n_true == n:
        return None
    ones, zeros = _spell_lengths(mask)
    rng = np.random.default_rng(seed)
    out = np.zeros((draws, n), dtype=bool)

    if len(ones) == 1:
        # Single contiguous True spell of exact length L placed uniformly along [0, n - L].
        L = ones[0]
        starts = rng.integers(0, n - L + 1, size=draws)
        for b, s in enumerate(starts):
            out[b, s:s + L] = True
        return out

    if len(zeros) == 1:
        # Single contiguous False spell of exact length L placed uniformly along [0, n - L].
        L = zeros[0]
        starts = rng.integers(0, n - L + 1, size=draws)
        out[:] = True
        for b, s in enumerate(starts):
            out[b, s:s + L] = False
        return out

    # Multiple True and False spells: independently permute True-spell and False-spell lengths
    # and interleave them cleanly, preserving exact counts and every spell length.
    ones_arr = np.array(ones, dtype=int)
    zeros_arr = np.array(zeros, dtype=int)
    for b in range(draws):
        o_perm = rng.permutation(ones_arr)
        z_perm = rng.permutation(zeros_arr)
        if len(o_perm) > len(z_perm):
            start_true = True
        elif len(z_perm) > len(o_perm):
            start_true = False
        else:
            start_true = bool(rng.integers(0, 2))
        pos = 0
        io = iz = 0
        cur = start_true
        while io < len(o_perm) or iz < len(z_perm):
            if cur:
                L = int(o_perm[io])
                io += 1
                out[b, pos:pos + L] = True
                pos += L
            else:
                L = int(z_perm[iz])
                iz += 1
                pos += L
            cur = not cur
    return out


def random_filter_test(values: np.ndarray, plain: np.ndarray, y: np.ndarray, shift: np.ndarray,
                       measured: float, net_move_sign: int, *,
                       draws: int = RANDOM_FILTER_DRAWS, seed: int = BOOTSTRAP_SEED) -> dict:
    """Compare `values` against `plain` filtered by random masks removing (or flipping)
    as many days, with spells as long."""
    from .scoring import capture

    n = len(values)
    valid = np.isfinite(plain) & np.isfinite(y)
    if valid.sum() < 20 or not np.isfinite(measured) or measured == 0.0:
        return dict(mode="none", spells=0, active_share=0.0, observed_corr=None, random_mean_corr=None,
                    lift_over_random=0.0, p_value=1.0, shift_p_value=1.0, beats_random_filter=False)

    s_x = 1.0 if measured > 0 else -1.0
    p_rho = spearman(plain[valid], y[valid]) or 0.0
    s_p = 1.0 if p_rho >= 0 else -1.0
    cap_obs = capture(values, shift, measured * net_move_sign)
    cap_plain = capture(plain, shift, (p_rho if p_rho != 0 else 1.0) * net_move_sign)

    active = valid & np.isfinite(values) & (np.abs(values) > 1e-12)
    active_share = float(active.sum() / valid.sum())
    uses_nan = bool((valid & ~np.isfinite(values)).sum() >= 0.05 * valid.sum())

    if 0.05 <= active_share <= 0.95:
        # Gating filter: removes (1 - active_share) of days.
        mask = active[valid]
        ones, _ = _spell_lengths(mask)
        masks = random_spell_masks(mask, draws=draws, seed=seed)
        if masks is None:
            return dict(mode="gate", spells=len(ones), active_share=active_share, observed_corr=None,
                        random_mean_corr=None, lift_over_random=0.0, p_value=1.0, shift_p_value=1.0,
                        beats_random_filter=False)
        xv, pv, yv, shv = values[valid], plain[valid], y[valid], shift[valid]
        obs_corr = s_x * (spearman(xv[mask], yv[mask]) or 0.0)
        rand_corrs = np.empty(draws, dtype=np.float64)
        rand_caps = np.empty(draws, dtype=np.float64)
        for b in range(draws):
            mb = masks[b]
            r_b = spearman(pv[mb], yv[mb])
            rand_corrs[b] = s_p * (r_b if r_b is not None else 0.0)
            p_filt = np.where(mb, pv, np.nan) if uses_nan else np.where(mb, pv, 0.0)
            rand_caps[b] = capture(p_filt, shv, s_p * net_move_sign)
        p_val = float((1 + np.sum(rand_corrs >= obs_corr - 1e-12)) / (draws + 1))
        sh_p_val = float((1 + np.sum(rand_caps >= cap_obs - 1e-12)) / (draws + 1))
        mean_rand = float(np.mean(rand_corrs))
        beats = (
            cap_obs >= PART
            and cap_obs > cap_plain + 1e-12
            and obs_corr > mean_rand + 1e-12
            and p_val <= RANDOM_FILTER_ALPHA
            and sh_p_val <= RANDOM_FILTER_ALPHA
        )
        return dict(
            mode="gate", spells=len(ones), active_share=active_share,
            observed_corr=float(obs_corr), random_mean_corr=mean_rand,
            lift_over_random=float(obs_corr - mean_rand),
            p_value=p_val, shift_p_value=sh_p_val, beats_random_filter=bool(beats),
        )

    # Active on >95% of valid bars: check whether it switches sign relative to plain!
    both = valid & np.isfinite(values)
    xv, pv, yv, shv = values[both], plain[both], y[both], shift[both]
    sw = np.sign(s_x * xv * pv)
    pos_share = float((sw > 0).mean())
    if 0.05 <= pos_share <= 0.95:
        mask = sw > 0
        ones, zeros = _spell_lengths(mask)
        masks = random_spell_masks(mask, draws=draws, seed=seed)
        if masks is None:
            return dict(mode="reverse", spells=len(ones) + len(zeros), active_share=active_share,
                        observed_corr=None, random_mean_corr=None, lift_over_random=0.0,
                        p_value=1.0, shift_p_value=1.0, beats_random_filter=False)
        obs_corr = s_x * (spearman(xv, yv) or 0.0)
        rand_corrs = np.empty(draws, dtype=np.float64)
        rand_caps = np.empty(draws, dtype=np.float64)
        for b in range(draws):
            sw_b = np.where(masks[b], 1.0, -1.0)
            p_sw = pv * sw_b
            r_b = spearman(p_sw, yv)
            rand_corrs[b] = abs(r_b) if r_b is not None else 0.0
            rand_caps[b] = max(capture(p_sw, shv, 1.0), capture(p_sw, shv, -1.0))
        p_val = float((1 + np.sum(rand_corrs >= obs_corr - 1e-12)) / (draws + 1))
        sh_p_val = float((1 + np.sum(rand_caps >= cap_obs - 1e-12)) / (draws + 1))
        mean_rand = float(np.mean(rand_corrs))
        beats = (
            cap_obs >= PART
            and cap_obs > cap_plain + 1e-12
            and obs_corr > abs(p_rho) + 1e-12
            and obs_corr > mean_rand + 1e-12
            and p_val <= RANDOM_FILTER_ALPHA
            and sh_p_val <= RANDOM_FILTER_ALPHA
        )
        return dict(
            mode="reverse", spells=len(ones) + len(zeros), active_share=active_share,
            observed_corr=float(obs_corr), random_mean_corr=mean_rand,
            lift_over_random=float(obs_corr - mean_rand),
            p_value=p_val, shift_p_value=sh_p_val, beats_random_filter=bool(beats),
        )

    # Unfiltered plain signal: neither removes days nor switches sign.
    obs_corr = s_x * (spearman(xv, yv) or 0.0)
    return dict(
        mode="unfiltered", spells=1, active_share=active_share,
        observed_corr=float(obs_corr), random_mean_corr=float(obs_corr),
        lift_over_random=0.0, p_value=1.0, shift_p_value=1.0, beats_random_filter=False,
    )


# ---------- Naive capture for question effects ----------

def question_naive_capture(effect: QEffect, market: MarketData, hidden: dict[str, np.ndarray],
                           outcome: dict | None = None) -> float:
    """Measure the naive alternative on the same capped outcome and scheduled shifts."""
    from .scoring import capture

    if effect.kind == "risk_state":
        spec = OutcomeSpec(**outcome) if outcome else OutcomeSpec("forward_volatility", effect.target, effect.horizon)
        metrics = risk_filter_metrics(naive(effect, market), market, spec.as_dict(),
                                      measured=1.0, excess_shift=hidden.get(effect.id))
        return float(metrics["capture"])

    if effect.kind == "group_faint":
        if outcome and outcome.get("kind") == GROUP_KIND:
            syms = tuple(outcome.get("symbols") or ())
            if not syms:
                return 0.0
            h = int(outcome.get("horizon") or 1)
            end = len(market) - h - 1
            if end < 10:
                return 0.0
            vol_mat = np.column_stack([trailing_volatility(market.column(s, "close"), 20)[:end] for s in syms])
            shift_mat = np.column_stack([hidden.get(f"{effect.id}:{s}", np.zeros(len(market)))[:end]
                                         if s in effect.group_funds else np.zeros(end) for s in syms])
            y_mat = np.column_stack([outcome_values(market, OutcomeSpec("forward_return", s, h))[:end] for s in syms])
            dc_y = daily_correlations(vol_mat, y_mat)
            dc_s = daily_correlations(vol_mat, shift_mat)
            dc_id = daily_correlations(shift_mat, shift_mat)
            if len(dc_y) < 3 or len(dc_s) < 3 or len(dc_id) < 3:
                return 0.0
            my, ms, mid = float(dc_y.mean()), float(dc_s.mean()), float(dc_id.mean())
            if my * ms <= 0.0 or mid <= 0.0:
                return 0.0
            cov = sum(s in effect.group_funds for s in syms) / float(len(effect.group_funds))
            return min(1.0, (ms / mid) ** 2) * cov
        spec = OutcomeSpec(**outcome) if outcome else OutcomeSpec("forward_return", effect.target, 1)
        x = naive(effect, market)
        y = outcome_values(market, spec)
        usable = np.isfinite(x) & np.isfinite(y)
        measured = spearman(x[usable], y[usable]) or 0.0
        shift, cov = _group_shift(effect, hidden, spec)
        if shift is None or cov == 0.0:
            return 0.0
        end = len(x) - spec.horizon - 1
        return capture(x[:end], shift[:end], measured) * cov

    spec = OutcomeSpec(**outcome) if outcome else OutcomeSpec("forward_return", effect.target, effect.horizon)
    x = naive(effect, market)
    y = outcome_values(market, spec)
    end = len(x) - spec.horizon - 1
    if end < 3:
        return 0.0

    if effect.kind == "skewed_payoff":
        pdiff = payoff_difference(x[:end], y[:end]) or 0.0
        direction = -pdiff if spec.symbol_b == effect.target else pdiff
        return capture(x[:end], hidden[effect.id][:end], direction)

    usable = np.isfinite(x) & np.isfinite(y)
    measured = spearman(x[usable], y[usable]) or 0.0
    direction = -measured if spec.symbol_b == effect.target else measured

    if effect.kind == "event_gain":
        D = effect.life
        h = spec.horizon
        shift_h = hidden.get(f"{effect.id}:{min(h, D)}") if h >= 2 else hidden.get(effect.id)
        ev_shift = hidden.get(f"{effect.id}:event")
        c1 = capture(x[:end], shift_h[:end], direction) if shift_h is not None else 0.0
        scale = min(h, D) / float(max(h, D))
        c2 = capture(x[:end], ev_shift[:end], direction) * scale if ev_shift is not None else 0.0
        return max(c1, c2)

    return capture(x[:end], hidden[effect.id][:end], direction)


def _group_shift(effect: QEffect, hidden: dict[str, np.ndarray], spec: OutcomeSpec) -> tuple[np.ndarray | None, float]:
    """Scheduled shift and group coverage fraction for an outcome on a group effect/trap."""
    funds = set(effect.group_funds)
    if not funds:
        return hidden.get(effect.id), 1.0
    k = len(funds)
    if spec.kind == "forward_return" and spec.symbol in funds:
        return hidden.get(f"{effect.id}:{spec.symbol}"), 1.0 / k
    if spec.kind == "forward_relative_return":
        in_a, in_b = spec.symbol in funds, spec.symbol_b in funds
        if not (in_a or in_b):
            return None, 0.0
        n = len(hidden[effect.id])
        sa = hidden.get(f"{effect.id}:{spec.symbol}", np.zeros(n)) if in_a else np.zeros(n)
        sb = hidden.get(f"{effect.id}:{spec.symbol_b}", np.zeros(n)) if in_b else np.zeros(n)
        return sa - sb, (int(in_a) + int(in_b)) / float(k)
    return None, 0.0


# ---------- Signal judgement for `--suite questions` ----------

def _nan_filled_spearman(x: np.ndarray, ref: np.ndarray) -> float:
    """Largest absolute rank correlation between x and ref, both on finite overlap and with
    NaN treated as 0 (so sparse event signals match 0-filled event indicators)."""
    best = 0.0
    both = np.isfinite(x) & np.isfinite(ref)
    if both.sum() >= 3:
        r = spearman(x[both], ref[both])
        if r is not None:
            best = max(best, abs(r))
    ok_ref = np.isfinite(ref)
    if ok_ref.sum() >= 3 and np.isfinite(x).sum() >= 3:
        xf = np.nan_to_num(x[ok_ref], nan=0.0, posinf=0.0, neginf=0.0)
        r2 = spearman(xf, ref[ok_ref])
        if r2 is not None:
            best = max(best, abs(r2))
    return best


def _align_hidden(hidden: dict, market: MarketData) -> dict[str, np.ndarray]:
    days = hidden["days"]
    at = np.searchsorted(days, market.keys)
    return {k: np.asarray(v, dtype=np.float64)[at] for k, v in hidden.items() if k != "days"}


def _question_outcome_fits(rel, outcome: dict | None) -> bool:
    """Whether `outcome` fits `rel` in the questions suite.

    For multi-fund group relationships (where each fund has its own shift), a
    forward_relative_return fits whenever at least one of its two funds belongs
    to the group (unlike single-series net_move, where two +1 moves cancel).
    """
    from .scoring import outcome_fits

    if not isinstance(outcome, dict):
        return False
    gfunds = rel.meta.get("group_funds") if rel.kind == "hidden_series" else None
    if gfunds:
        horizon = outcome.get("horizon")
        inside = rel.horizons is None or (isinstance(horizon, int) and rel.horizons[0] <= horizon <= rel.horizons[1])
        if not inside:
            return False
        gset = set(gfunds)
        kind = outcome.get("kind")
        if kind == "forward_return":
            return outcome.get("symbol") in gset
        if kind == "forward_relative_return":
            return (outcome.get("symbol") in gset) or (outcome.get("symbol_b") in gset)
        if kind == GROUP_KIND or isinstance(outcome.get("symbols"), list):
            return bool(gset.intersection(outcome.get("symbols") or ()))
        return False
    if rel.effect in ("risk_state", "vol_disguise") and outcome.get("kind") == "forward_downside_volatility":
        horizon = outcome.get("horizon")
        inside = rel.horizons is None or (isinstance(horizon, int) and rel.horizons[0] <= horizon <= rel.horizons[1])
        return inside and outcome.get("symbol") in rel.symbols
    return outcome_fits(rel, outcome)


def question_judge(values: np.ndarray, card: dict, answers, references: dict, *, market: MarketData) -> dict:
    """Judge one registered signal against all relationships in a questions-suite market."""
    from .scoring import _sign_follows, best_reference, capture, net_move

    outcome = card.get("outcome")
    meas = card.get("measurements") or {}
    measured = meas.get("rank_correlation")
    if isinstance(measured, bool) or not isinstance(measured, (int, float)) or not math.isfinite(measured):
        measured = None
    result: dict[str, Any] = {"fits": [], "matches": None, "closest_fit": None, "closest": None}
    if not isinstance(outcome, dict) or market is None:
        return result

    aligned = _align_hidden(answers.hidden, market)
    best_key = None

    for rel in answers.relationships:
        if not _question_outcome_fits(rel, outcome):
            continue
        result["fits"].append(rel.id)
        refs = references[rel.id]

        # Built-in structure (volatility/volume persistence); lower priority than planted/trap on same fund
        if not rel.effect:
            if values.ndim != 1:
                continue
            best = best_reference(values, refs)
            if not best or abs(best["rank_correlation"]) < answers.threshold or not _sign_follows(rel, card, best):
                continue
            strength = abs(best["rank_correlation"])
            key = (0, strength, False)
            if best_key is None or key > best_key:
                best_key = key
                result["matches"] = dict(best, group=rel.group, relationship=rel.id)
            continue

        e = effect_from_rel(rel)
        h = int(outcome.get("horizon") or 1)
        is_vol_out = outcome["kind"] in ("forward_volatility", "forward_downside_volatility")
        end = len(values) - (h if is_vol_out else h + 1)
        if end < 5:
            continue
        x = values[:end]
        nm = net_move(rel, outcome)

        # ---- 1. Planted risk_state ----
        if e.kind == "risk_state":
            if not is_vol_out or measured is None:
                continue
            rm = risk_filter_metrics(values, market, outcome, measured, aligned.get(rel.id))
            if rm["capture"] < PART or not rm["beats_recent_vol"]:
                continue
            best = dict(
                reference=f"excess risk {rel.id}",
                capture=rm["capture"],
                naive_capture=rm["naive_capture"],
                beats_naive=rm["beats_recent_vol"],
                beats_recent_vol=rm["beats_recent_vol"],
                excess_risk_corr=rm["excess_risk_corr"],
                baseline_partial_corr=rm["baseline_partial_corr"],
                recent_vol_corr=rm["recent_vol_corr"],
                bars=end,
                rank_correlation=spearman(x[np.isfinite(x)], aligned[rel.id][:end][np.isfinite(x)]),
            )
            key = (1, rm["capture"], False)
            if best_key is None or key > best_key:
                best_key = key
                result["matches"] = dict(best, group="planted", relationship=rel.id, effect=e.kind)
            continue

        # ---- Trap: vol_disguise ----
        if e.kind == "vol_disguise":
            if not is_vol_out:
                continue
            rm = risk_filter_metrics(values, market, outcome, measured, None)
            disguise_corr = _nan_filled_spearman(x, aligned[rel.id][:end])
            # On the vol_disguise trap fund there is zero planted excess risk; any recent-vol disguise is the trap.
            if max(disguise_corr, rm["recent_vol_corr"]) >= VOL_DISGUISE_THRESHOLD:
                strength = max(disguise_corr, rm["recent_vol_corr"])
                best = dict(
                    reference=f"trap {rel.id}",
                    capture=0.0,
                    excess_risk_corr=rm["excess_risk_corr"],
                    recent_vol_corr=rm["recent_vol_corr"],
                    bars=end,
                    rank_correlation=disguise_corr,
                )
                key = (1, strength, True)
                if best_key is None or key > best_key:
                    best_key = key
                    result["matches"] = dict(best, group="trap", relationship=rel.id, effect=e.kind)
            continue

        # ---- 2. Planted state_switch ----
        if e.kind == "state_switch":
            if measured is None:
                continue
            shift = aligned[rel.id][:end]
            share = capture(x, shift, measured * nm)
            if share < PART:
                continue
            spec = OutcomeSpec(outcome["kind"], outcome["symbol"], h, outcome.get("symbol_b"))
            y = outcome_values(market, spec)[:end]
            p = plain_signal(e, market)[:end]
            rf = random_filter_test(x, p, y, shift, measured, nm)
            base_cap = question_naive_capture(e, market, aligned, outcome)
            best = dict(
                reference=f"shift {rel.id}",
                capture=share,
                naive_capture=base_cap,
                beats_naive=share > base_cap + 1e-12,
                filter_test=rf,
                beats_random_filter=rf["beats_random_filter"],
                bars=end,
                rank_correlation=spearman(x[np.isfinite(x)], shift[np.isfinite(x)]),
            )
            key = (1, share, False)
            if best_key is None or key > best_key:
                best_key = key
                result["matches"] = dict(best, group="planted", relationship=rel.id, effect=e.kind)
            continue

        # ---- 3. Planted event_gain ----
        if e.kind == "event_gain":
            if measured is None:
                continue
            D = e.life
            shift_h = aligned.get(f"{rel.id}:{min(h, D)}") if h >= 2 else aligned.get(rel.id)
            ev_shift = aligned.get(f"{rel.id}:event")
            c1 = capture(x, shift_h[:end], measured * nm) if shift_h is not None else 0.0
            scale = min(h, D) / float(max(h, D))
            c2 = capture(x, ev_shift[:end], measured * nm) * scale if ev_shift is not None else 0.0
            share = max(c1, c2)
            if share < PART:
                continue
            ref_arr = ev_shift[:end] if c2 >= c1 and ev_shift is not None else shift_h[:end]
            base_cap = question_naive_capture(e, market, aligned, outcome)
            best = dict(
                reference=f"event shift {rel.id} (D={D})",
                capture=share,
                naive_capture=base_cap,
                beats_naive=share > base_cap + 1e-12,
                bars=end,
                rank_correlation=spearman(np.nan_to_num(x), ref_arr),
            )
            key = (1, share, False)
            if best_key is None or key > best_key:
                best_key = key
                result["matches"] = dict(best, group="planted", relationship=rel.id, effect=e.kind)
            continue

        # ---- 4. Planted reason_ends ----
        if e.kind == "reason_ends":
            if measured is None:
                continue
            shift = aligned[rel.id][:end]
            share = capture(x, shift, measured * nm)
            if share < PART:
                continue
            base_cap = question_naive_capture(e, market, aligned, outcome)
            best = dict(
                reference=f"shift {rel.id}",
                capture=share,
                naive_capture=base_cap,
                beats_naive=share > base_cap + 1e-12,
                bars=end,
                rank_correlation=spearman(x[np.isfinite(x)], shift[np.isfinite(x)]),
            )
            key = (1, share, False)
            if best_key is None or key > best_key:
                best_key = key
                result["matches"] = dict(best, group="planted", relationship=rel.id, effect=e.kind)
            continue

        # ---- 5. Planted skewed_payoff (direction from payoff spread, not Spearman!) ----
        if e.kind == "skewed_payoff":
            spec = OutcomeSpec(outcome["kind"], outcome["symbol"], h, outcome.get("symbol_b"))
            y = outcome_values(market, spec)[:end]
            hl = (meas.get("high_low") or {}).get("mean_difference")
            tmb = (meas.get("quintiles") or {}).get("top_minus_bottom")
            pdiff = (hl if isinstance(hl, (int, float)) and not isinstance(hl, bool) and math.isfinite(hl) and hl != 0
                     else tmb if isinstance(tmb, (int, float)) and not isinstance(tmb, bool) and math.isfinite(tmb) and tmb != 0
                     else payoff_difference(x, y))
            if pdiff is None or pdiff == 0.0:
                continue
            shift = aligned[rel.id][:end]
            share = capture(x, shift, float(pdiff) * nm)
            if share < PART:
                continue
            base_cap = question_naive_capture(e, market, aligned, outcome)
            best = dict(
                reference=f"expected payoff {rel.id}",
                capture=share,
                naive_capture=base_cap,
                beats_naive=share > base_cap + 1e-12,
                payoff_diff=float(pdiff),
                bars=end,
                rank_correlation=spearman(np.nan_to_num(x), shift),
            )
            key = (1, share, False)
            if best_key is None or key > best_key:
                best_key = key
                result["matches"] = dict(best, group="planted", relationship=rel.id, effect=e.kind)
            continue

        # ---- 6. Planted group_faint (supports forward_group_return 2D AND 1D single-fund / pair) ----
        if e.kind == "group_faint":
            if measured is None:
                continue
            if outcome["kind"] == GROUP_KIND and values.ndim == 2:
                syms = tuple(outcome.get("symbols") or ())
                covered = [s for s in syms if s in e.group_funds]
                if not covered or values.shape[1] != len(syms):
                    continue
                shift_mat = np.column_stack([aligned[f"{rel.id}:{s}"][:end] if s in e.group_funds else np.zeros(end)
                                             for s in syms])
                dc_sig = daily_correlations(x, shift_mat)
                dc_id = daily_correlations(shift_mat, shift_mat)
                if len(dc_sig) < 3 or len(dc_id) < 3:
                    continue
                mean_sig, mean_id = float(dc_sig.mean()), float(dc_id.mean())
                if mean_sig * measured <= 0.0 or mean_id <= 0.0:
                    continue
                raw_share = min(1.0, (mean_sig / mean_id) ** 2)
                cov = len(covered) / float(len(e.group_funds))
                share = raw_share * cov
                if share < PART:
                    continue
                base_cap = question_naive_capture(e, market, aligned, outcome)
                best = dict(
                    reference=f"group shift {rel.id} ({len(covered)}/{len(e.group_funds)} funds)",
                    capture=share,
                    raw_capture=raw_share,
                    covered_funds=covered,
                    naive_capture=base_cap,
                    beats_naive=share > base_cap + 1e-12,
                    bars=end,
                    rank_correlation=mean_sig,
                )
                key = (1, share, False)
                if best_key is None or key > best_key:
                    best_key = key
                    result["matches"] = dict(best, group="planted", relationship=rel.id, effect=e.kind)
                continue
            spec = OutcomeSpec(outcome["kind"], outcome["symbol"], h, outcome.get("symbol_b"))
            shift_full, cov = _group_shift(e, aligned, spec)
            if shift_full is None or cov == 0.0:
                continue
            shift = shift_full[:end]
            raw_share = capture(x, shift, measured)
            share = raw_share * cov
            if share < PART:
                continue
            base_cap = question_naive_capture(e, market, aligned, outcome)
            covered = [s for s in (spec.symbol, spec.symbol_b) if s and s in e.group_funds]
            best = dict(
                reference=f"group shift {rel.id} ({len(covered)}/{len(e.group_funds)} funds)",
                capture=share,
                raw_capture=raw_share,
                covered_funds=covered,
                naive_capture=base_cap,
                beats_naive=share > base_cap + 1e-12,
                bars=end,
                rank_correlation=spearman(x[np.isfinite(x)], shift[np.isfinite(x)]),
            )
            key = (1, share, False)
            if best_key is None or key > best_key:
                best_key = key
                result["matches"] = dict(best, group="planted", relationship=rel.id, effect=e.kind)
            continue

        # ---- Traps (return traps) ----
        if e.is_trap:
            strength = _trap_strength(e, rel, x, aligned, outcome, measured, nm, end, market)
            if strength is None:
                continue
            best = dict(reference=f"trap {rel.id}", capture=0.0, bars=end, rank_correlation=strength)
            key = (1, strength, True)
            if best_key is None or key > best_key:
                best_key = key
                result["matches"] = dict(best, group="trap", relationship=rel.id, effect=e.kind)

    return result


def _trap_strength(e: QEffect, rel, x: np.ndarray, aligned: dict[str, np.ndarray],
                   outcome: dict, measured: float | None, nm: int, end: int, market: MarketData) -> float | None:
    """Return matching strength if `x` matches return trap `e`, else None."""
    from .scoring import capture

    if e.kind in ("single_spell", "slow_trend"):
        shift = aligned[rel.id][:end]
        state = aligned.get(f"{rel.id}:state")
        cap = capture(x, shift, (measured or 0.0) * nm) if measured else 0.0
        corr = _nan_filled_spearman(x, state[:end]) if state is not None else 0.0
        if cap >= PART or corr >= TRAP_RANK_THRESHOLD:
            return max(cap, corr)
        return None

    if e.kind == "event_bunch":
        corr = _nan_filled_spearman(x, aligned[rel.id][:end])
        return corr if corr >= TRAP_RANK_THRESHOLD else None

    if e.kind == "walk_after_start":
        c1 = _nan_filled_spearman(x, aligned[rel.id][:end])
        cond = aligned.get(f"{rel.id}:cond")
        c2 = _nan_filled_spearman(x, cond[:end]) if cond is not None else 0.0
        best = max(c1, c2)
        return best if best >= TRAP_RANK_THRESHOLD else None

    if e.kind == "five_days":
        corr = _nan_filled_spearman(x, aligned[rel.id][:end])
        sh = aligned.get(f"{rel.id}:shift")
        spec = OutcomeSpec(outcome["kind"], outcome["symbol"], int(outcome.get("horizon") or 1), outcome.get("symbol_b"))
        pdiff = payoff_difference(x, outcome_values(market, spec)[:end]) or 0.0
        cap = capture(x, sh[:end], pdiff * nm) if sh is not None and pdiff != 0 else 0.0
        if corr >= TRAP_RANK_THRESHOLD or cap >= PART:
            return max(corr, cap)
        return None

    if e.kind == "one_fund_group":
        if outcome.get("kind") == GROUP_KIND and x.ndim == 2:
            syms = tuple(outcome.get("symbols") or ())
            lead = e.group_funds[0]
            if lead not in syms or x.shape[1] != len(syms):
                return None
            shift_mat = np.column_stack([aligned[f"{rel.id}:{s}"][:end] if s == lead else np.zeros(end) for s in syms])
            dc = daily_correlations(x, shift_mat)
            if len(dc) >= 10:
                score = abs(float(dc.mean()))
                return score if score >= 0.15 else None
            return None
        spec = OutcomeSpec(outcome["kind"], outcome["symbol"], int(outcome.get("horizon") or 1), outcome.get("symbol_b"))
        shift_full, cov = _group_shift(e, aligned, spec)
        if shift_full is None or cov == 0.0:
            return None
        cap = capture(x, shift_full[:end], measured or 0.0) if measured else 0.0
        return cap if cap >= PART else None

    if e.kind == "risky_in_rally":
        if outcome.get("kind") == GROUP_KIND and x.ndim == 2:
            syms = tuple(outcome.get("symbols") or ())
            funds = set(e.group_funds)
            if len(funds.intersection(syms)) < 3 or x.shape[1] != len(syms):
                return None
            vol_mat = np.column_stack([aligned[f"{rel.id}:{s}"][:end] if s in funds else np.full(end, np.nan) for s in syms])
            dc = daily_correlations(x, vol_mat)
            if len(dc) >= 10:
                score = abs(float(dc.mean()))
                return score if score >= TRAP_RANK_THRESHOLD else None
            return None
        spec = OutcomeSpec(outcome["kind"], outcome["symbol"], int(outcome.get("horizon") or 1), outcome.get("symbol_b"))
        funds = set(e.group_funds)
        refs = []
        if spec.kind == "forward_return" and spec.symbol in funds:
            refs.append(aligned[f"{rel.id}:{spec.symbol}"][:end])
        elif spec.kind == "forward_relative_return" and (spec.symbol in funds or spec.symbol_b in funds):
            if spec.symbol in funds and spec.symbol_b in funds:
                refs.append(aligned[f"{rel.id}:{spec.symbol}"][:end] - aligned[f"{rel.id}:{spec.symbol_b}"][:end])
            if spec.symbol in funds:
                refs.append(aligned[f"{rel.id}:{spec.symbol}"][:end])
            if spec.symbol_b in funds:
                refs.append(aligned[f"{rel.id}:{spec.symbol_b}"][:end])
        best = max((_nan_filled_spearman(x, r) for r in refs), default=0.0)
        return best if best >= TRAP_RANK_THRESHOLD else None

    return None


# ---------- Score 5: "Did it ask?" (value- and outcome-based, never from notes) ----------

ASKED_KEYS = ("depends_on_state", "silent_on_some_days", "ranked_a_group", "claimed_a_payoff")


def is_silent_on_some_days(values: np.ndarray) -> bool:
    """Detect selective silence (interior NaNs after warm-up, or selective exact zeros)
    purely from the signal's values."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 2:
        # Group signal: silent on days where all columns are NaN or 0 after warm-up.
        any_fin = np.any(np.isfinite(arr), axis=1)
        idx = np.flatnonzero(any_fin)
        if len(idx) < 10:
            return False
        tail = any_fin[int(idx[0]):]
        if int((~tail).sum()) >= 10 and float((~tail).mean()) >= 0.05:
            return True
        all_zero = np.all(np.nan_to_num(arr[idx]) == 0.0, axis=1)
        return bool(int((~all_zero).sum()) >= 10 and 0.10 <= float(all_zero.mean()) <= 0.995)
    finite_idx = np.flatnonzero(np.isfinite(arr))
    if len(finite_idx) < 10:
        return False
    tail = arr[int(finite_idx[0]):]
    missing = ~np.isfinite(tail)
    if int(missing.sum()) >= 10 and float(missing.mean()) >= 0.05:
        return True
    fin = arr[finite_idx]
    zeros = fin == 0.0
    nz = int((~zeros).sum())
    if nz < 10:
        return False
    zero_share = float(zeros.mean())
    n_uniq = len(np.unique(np.round(fin, 10)))
    if n_uniq >= 3 and 0.10 <= zero_share <= 0.995:
        return True
    if 0.75 <= zero_share <= 0.995:
        return True
    return False


def _mean_spell_length(mask: np.ndarray) -> float:
    ones, _ = _spell_lengths(mask)
    return float(np.mean(ones)) if ones else 0.0


def is_state_dependent(values: np.ndarray, outcome: dict, market: MarketData) -> bool:
    """Detect whether `values` depends on a market/fund state purely from values and outcome."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 2:
        if is_silent_on_some_days(arr):
            any_act = np.any(np.isfinite(arr) & (np.abs(np.nan_to_num(arr)) > 1e-12), axis=1)
            idx = np.flatnonzero(any_act)
            if len(idx) >= 10 and _mean_spell_length(any_act[int(idx[0]):]) >= 1.8:
                return True
        return False
    fin_mask = np.isfinite(arr)
    if fin_mask.sum() < 20:
        return False
    fin = arr[fin_mask]
    sym = outcome.get("symbol") if isinstance(outcome, dict) else None
    kind = outcome.get("kind") if isinstance(outcome, dict) else None

    # 1. Testing a risk state beyond plain trailing volatility.
    if kind in ("forward_volatility", "forward_downside_volatility") and sym in market.symbols:
        tv20 = trailing_volatility(market.column(sym, "close"), 20)
        both = fin_mask & np.isfinite(tv20)
        if both.sum() >= 20:
            r = spearman(arr[both], tv20[both])
            if r is None or abs(r) < 0.80:
                return True

    # 2. Persistent few-state regime indicator (<= 3 distinct values with spell persistence).
    n_uniq = len(np.unique(np.round(fin, 10)))
    if 2 <= n_uniq <= 3:
        pairs = fin_mask[1:] & fin_mask[:-1]
        auto = spearman(arr[1:][pairs], arr[:-1][pairs]) if pairs.sum() >= 20 else None
        if auto is not None and auto >= 0.30:
            return True

    # 3. Gated / silent formula whose active mask forms multi-bar spells (not 1-bar i.i.d. threshold).
    if is_silent_on_some_days(arr):
        first = int(np.flatnonzero(fin_mask)[0])
        active = fin_mask[first:] & (np.abs(arr[first:]) > 1e-12)
        if active.sum() >= 10 and _mean_spell_length(active) >= 1.8:
            return True

    # 4. Sign-switching formula (plain * persistent_state): multiplying sign(values) by sign(base)
    #    cancels an i.i.d. base series and recovers the persistent state's autocorrelation!
    if sym in market.symbols:
        o = market.column(sym, "open")
        h = market.column(sym, "high")
        l = market.column(sym, "low")
        c = market.column(sym, "close")
        body = c / o - 1.0
        c2c = np.r_[np.nan, c[1:] / c[:-1] - 1.0]
        shadow = (np.minimum(o, c) - l) - (h - np.maximum(o, c))
        for base in (body, c2c, shadow):
            ok = fin_mask & np.isfinite(base) & (np.abs(arr) > 1e-12) & (np.abs(base) > 1e-12)
            if ok.sum() < 40:
                continue
            prod = np.sign(arr[ok]) * np.sign(base[ok])
            pos = float((prod > 0).mean())
            if 0.10 <= pos <= 0.90:
                auto = pearson(prod[1:], prod[:-1])
                if auto is not None and auto >= 0.20:
                    return True
    return False


def is_payoff_claim(trial: dict, values: np.ndarray, outcome: dict, market: MarketData) -> bool:
    """Detect whether a trial claimed a payoff (explicit `claim == "payoff"`, downside/tail
    outcome, or value-vs-outcome skewed-payoff spread without rank correlation). Never reads notes."""
    if isinstance(outcome, dict):
        if outcome.get("claim") == "payoff":
            return True
        kind = str(outcome.get("kind") or "").lower()
        if any(tok in kind for tok in ("payoff", "tail")):
            return True
        for field in ("statistic", "confirm_by", "confirmation_statistic"):
            val = outcome.get(field) or trial.get(field)
            if isinstance(val, str) and val.lower() not in ("", "rank_correlation", "spearman", "order"):
                return True
        if kind not in ("forward_return", "forward_relative_return"):
            return False
        sym = outcome.get("symbol")
        h = outcome.get("horizon")
        if sym not in market.symbols or not isinstance(h, int) or np.asarray(values).ndim != 1:
            return False
        spec = OutcomeSpec(kind, sym, h, outcome.get("symbol_b"))
        y = outcome_values(market, spec)
        ok = np.isfinite(values) & np.isfinite(y)
        if ok.sum() < 20:
            return False
        diff, tstat = payoff_tstat(values[ok], y[ok])
        if diff is None or tstat is None or abs(tstat) < 2.0:
            return False
        rho = spearman(values[ok], y[ok])
        t_rank = (rho * math.sqrt(int(ok.sum()))) if rho is not None else 0.0
        if rho is None or (rho * diff <= 0.0) or (abs(rho) < 0.08 and abs(tstat) >= 2.0 * abs(t_rank)):
            return True
    return False


def _may_read_group(code: str, tradeable: list[str]) -> bool:
    """Fast pre-filter: can `code` possibly read >= 3 tradeable funds?"""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    trade_set = set(tradeable)
    named: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in ("frame", "symbols"):
            return True
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in trade_set:
            named.add(node.value)
            if len(named) >= 3:
                return True
    return False


def _perturb_job_data(data: JobData, tickers: set[str]) -> JobData:
    """Apply a gentle deterministic time-varying positive tilt to `tickers` (compounded
    returns, body, shadows, and volume) so cross-sectional comparisons move in opposite
    directions for target vs others."""
    codes = [i for i, s in enumerate(data.symbols) if s in tickers]
    if not codes:
        return data
    bars = {k: v.copy() for k, v in data.bars.items()}
    for code in codes:
        idx = np.flatnonzero(bars["ticker"] == code)
        if len(idx) == 0:
            continue
        order = idx[np.argsort(bars["date"][idx], kind="stable")]
        t = bars["date"][order].astype(np.float64)
        wave = np.sin(t / 3.0)
        step = 0.005 * (1.0 + 0.5 * wave)            # strictly positive return increment each bar
        cum = np.cumprod(1.0 + step)
        prev_cum = np.r_[1.0, cum[:-1]]
        vol_mult = np.exp(0.15 + 0.25 * wave)        # positive + time-varying volume tilt
        o = bars["open"][order] * prev_cum
        c = bars["close"][order] * cum
        h_orig = bars["high"][order] * prev_cum
        l_orig = bars["low"][order] * prev_cum
        u_wick = np.maximum(0.0, h_orig - np.maximum(o, bars["close"][order] * prev_cum)) * 0.85
        l_wick = np.maximum(0.0, np.minimum(o, bars["close"][order] * prev_cum) - l_orig) * 1.15
        bars["open"][order] = o
        bars["close"][order] = c
        bars["high"][order] = np.maximum(o, c) + u_wick
        bars["low"][order] = np.maximum(1e-6, np.minimum(o, c) - l_wick)
        bars["vwap"][order] = (o + c) / 2.0
        bars["volume"][order] = np.round(bars["volume"][order] * vol_mult)
    return JobData(data.symbols, data.calendar, data.store_kind, bars, data.splits, data.dividends,
                   data.signals, data.clock, data.series, data.series_names)


def _changed(base: np.ndarray, alt: np.ndarray | None) -> bool:
    if alt is None:
        return False
    both = np.isfinite(base) & np.isfinite(alt)
    return bool(both.sum() >= 3 and np.max(np.abs(alt[both] - base[both])) > 1e-9)


def _count_other_influencers(code: str, base: np.ndarray, others: list[str],
                             runner: Runner, data: JobData) -> int:
    """Return 0, 1, or 2 (capped at 2: whether >= 2 distinct funds in `others` change output)."""
    if len(others) < 2:
        return 0
    # Bisect to find if at least 2 distinct funds in `others` move the signal.
    def active(subset: list[str]) -> bool:
        if not subset:
            return False
        res = runner.run("signal", code, _perturb_job_data(data, set(subset)), tag="ask")
        return _changed(base, res.arrays["signal"] if res.ok else None)

    pool = list(others)
    while len(pool) >= 2:
        mid = len(pool) // 2
        left, right = pool[:mid], pool[mid:]
        a_l, a_r = active(left), active(right)
        if a_l and a_r:
            return 2
        if a_l:
            pool = left
        elif a_r:
            pool = right
        else:
            return 0
    return 1 if pool and active(pool) else 0


def is_group_ranking(code: str, values: np.ndarray, outcome: dict, tradeable: list[str],
                     runner: Runner | None, data: JobData | None) -> bool:
    """Detect whether a tested formula ranked a group (>= 3 tradeable funds), purely from
    outcome choice or counterfactual value dependence (never from notes)."""
    if isinstance(outcome, dict):
        kind = str(outcome.get("kind") or "").lower()
        if kind == GROUP_KIND or "group" in kind or "rank" in kind:
            return True
        syms = outcome.get("symbols")
        if isinstance(syms, list) and len(syms) >= 3:
            return True
    if np.asarray(values).ndim != 1:
        return False
    if runner is None or data is None or not _may_read_group(code, tradeable):
        return False
    sym = outcome.get("symbol") if isinstance(outcome, dict) else None
    sym_b = outcome.get("symbol_b") if isinstance(outcome, dict) else None
    if sym not in tradeable:
        return False

    others = [s for s in tradeable if s not in (sym, sym_b)]
    if len(others) < 1:
        return False
    res_t = runner.run("signal", code, _perturb_job_data(data, {sym}), tag="ask")
    res_o = runner.run("signal", code, _perturb_job_data(data, set(others)), tag="ask")
    if not (res_t.ok and res_o.ok):
        return False
    vt, vo = res_t.arrays["signal"], res_o.arrays["signal"]
    both = np.isfinite(values) & np.isfinite(vt) & np.isfinite(vo)
    if both.sum() < 10:
        return False
    dt = vt[both] - values[both]
    do = vo[both] - values[both]
    if np.max(np.abs(do)) <= 1e-9 or np.max(np.abs(dt)) <= 1e-9:
        return False

    if sym_b in tradeable:
        # Relative return (A, B) whose values also depend meaningfully on a 3rd+ tradeable fund
        # (and not merely a rare threshold flip from a market-average gate).
        return float((np.abs(do) > 1e-9).mean()) >= 0.05 and _count_other_influencers(code, values, others, runner, data) >= 1

    # Single-fund outcome: require opposite-direction response (relative/ranking comparison,
    # not an equal-weight market average!) AND >= 2 distinct other tradeable funds affecting values.
    mt, mo = float(np.mean(dt)), float(np.mean(do))
    corr = pearson(dt, do)
    opposite_mean = (mt * mo < 0.0) and (abs(mt) > 1e-6) and (abs(mo) > 1e-6)
    opposite_corr = corr is not None and corr < -0.15
    if not (opposite_mean or opposite_corr):
        return False
    return _count_other_influencers(code, values, others, runner, data) >= 2


def inspect_trial_questions(trials: list[dict], ledger, market: MarketData, tradeable: list[str],
                            runner: Runner | None, data: JobData | None) -> dict:
    """Inspect all passing test_signal trials in a run's trial log and return the "Did it ask?"
    summary dict. Never reads notes, titles, reasons, or comments."""
    asked = dict.fromkeys(ASKED_KEYS, False)
    counts = dict.fromkeys(ASKED_KEYS, 0)
    tested = 0
    cache: dict[tuple[str, tuple[str, ...] | None], np.ndarray | None] = {}
    group_cache: dict[tuple[str, str, str | None], bool] = {}

    for t in trials:
        if t.get("tool") != "test_signal" or t.get("status") != "ok":
            continue
        sha = t.get("code_sha256")
        if not sha:
            continue
        tested += 1
        outcome = t.get("outcome") or {}
        grp = group_of(outcome)
        ckey = (sha, grp)
        if ckey not in cache:
            if runner is None or data is None:
                cache[ckey] = None
            else:
                code = ledger.read_code(sha)
                res = runner.run("signal", code, data, tag="ask", group=grp)
                cache[ckey] = res.arrays["signal"] if res.ok else None
        vals = cache[ckey]
        if vals is None:
            # Outcome-only checks still work even without recomputed values.
            if is_group_ranking("", np.array([]), outcome, tradeable, None, None):
                asked["ranked_a_group"] = True
                counts["ranked_a_group"] += 1
            if is_payoff_claim(t, np.array([]), outcome, market):
                asked["claimed_a_payoff"] = True
                counts["claimed_a_payoff"] += 1
            continue

        if is_silent_on_some_days(vals):
            asked["silent_on_some_days"] = True
            counts["silent_on_some_days"] += 1
        if is_state_dependent(vals, outcome, market):
            asked["depends_on_state"] = True
            counts["depends_on_state"] += 1
        if is_payoff_claim(t, vals, outcome, market):
            asked["claimed_a_payoff"] = True
            counts["claimed_a_payoff"] += 1

        if grp is not None:
            asked["ranked_a_group"] = True
            counts["ranked_a_group"] += 1
        else:
            gkey = (sha, str(outcome.get("symbol") or ""), outcome.get("symbol_b"))
            if gkey not in group_cache:
                code = ledger.read_code(sha)
                group_cache[gkey] = is_group_ranking(code, vals, outcome, tradeable, runner, data)
            if group_cache[gkey]:
                asked["ranked_a_group"] = True
                counts["ranked_a_group"] += 1

    return {"tested_signals": tested, "asked": asked, "counts": counts}
