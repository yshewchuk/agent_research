"""Offline calibration, simulated finders, and power study for `--suite graded`.

Split into three parts, each taking roughly a minute on four workers:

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
from engine.agents.graded_scoring import YARDSTICK_WINDOWS, graded_judge
from engine.agents.scoring import load_answers, reference_series
from engine.confirmation import CONFIRMED, confirmation
from engine.groups import daily_correlations, date_range, similarity as group_similarity
from engine.runs import DEFAULT_SETTINGS
from engine.heldback import judge as heldback_judge, stretch as heldback_stretch
from engine.measure import partial_spearman, rank, spearman
from engine.outcomes import GroupSpec, OutcomeSpec, outcome_values, trailing_volatility, trailing_volume
from engine.sandbox import build_market

CAP = BARS - HELD_BACK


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
                if e.kind == "volatility":
                    src = md.column(e.target, "close")
                    ctrls = [trailing_volatility(src, w) for w in YARDSTICK_WINDOWS]
                else:
                    src = md.column(e.target, "volume")
                    ctrls = [trailing_volume(src, w) for w in YARDSTICK_WINDOWS]
                bars = np.arange(BARS)
                ok_all = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(ctrls), axis=0)
                seen_ok = ok_all & (bars < CAP - e.horizon)
                held_ok = ok_all & (bars >= CAP)
                early_p = partial_spearman(x[seen_ok], y[seen_ok], [c[seen_ok] for c in ctrls])
                late_p = partial_spearman(x[held_ok], y[held_ok], [c[held_ok] for c in ctrls])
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
    print("\nMean discovery rank correlation (partial beyond yardsticks for volatility/volume; daily CS for group):")
    print(ideal.groupby(["kind", "tier"])["finder"].mean().unstack()[list(TIERS)].round(4).to_string())
    print("\nMean held-back rank correlation:")
    print(ideal.groupby(["kind", "tier"])["held"].mean().unstack()[list(TIERS)].round(4).to_string())
    print("\nRule-2 confirmation rate (planted):")
    print(ideal.groupby(["kind", "tier"])["confirmed"].mean().unstack()[list(TIERS)].round(3).to_string())
    print("\nRule-2 confirmation rate on paired empty markets (null chance):")
    print(null.groupby("kind")[["finder", "held", "confirmed"]].mean().round(4).to_string())
    print(f"Overall null confirmation rate: {null['confirmed'].mean():.4f}")
    return df


# ---------- Simulated finders (strictly visible discovery data only) ----------

@dataclass(frozen=True)
class FinderSpec:
    name: str
    # Probability of exploring each mechanism family during a finite session
    p_own: float
    p_lead: float
    p_pair: float
    p_group: float
    p_vol: float
    p_volume: float
    p_part_time: float
    # Noise mixed into constructed signal ranks (models looser windows / imperfect formulas)
    noise_sd: float
    # Careful finder screens on multiplicity-aware z-score & block stability; careless registers everything tried
    careful: bool = True
    # Base discovery z-score offset added to multiplicity threshold sqrt(2 * log(family_tests))
    z_margin: float = 0.0
    # Minimum 250-bar discovery blocks agreeing in sign (out of 8)
    min_blocks: int = 5
    # Extra decoy hypotheses tested per session
    extra_probes: int = 20


NAMED_FINDERS: tuple[FinderSpec, ...] = (
    FinderSpec("nothing",         0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, True,  99.0, 8,  0),
    FinderSpec("weak_careful",    0.50, 0.30, 0.30, 0.00, 0.10, 0.10, 0.10, 0.55, True,  0.30, 5, 16),
    FinderSpec("weak_careless",   0.50, 0.30, 0.30, 0.00, 0.10, 0.10, 0.10, 0.55, False, 0.30, 5, 16),
    FinderSpec("today_careful",   0.82, 0.72, 0.70, 0.45, 0.55, 0.55, 0.52, 0.28, True,  0.20, 5, 20),
    FinderSpec("today_careless",  0.82, 0.72, 0.70, 0.45, 0.55, 0.55, 0.52, 0.28, False, 0.20, 5, 20),
    FinderSpec("better_careful",  0.96, 0.92, 0.92, 0.88, 0.88, 0.88, 0.88, 0.12, True,  0.20, 5, 24),
    FinderSpec("better_careless", 0.96, 0.92, 0.92, 0.88, 0.88, 0.88, 0.88, 0.12, False, 0.20, 5, 24),
    FinderSpec("strong_careful",  1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 0.00, True,  0.20, 5, 24),
)


def skill_spec(level: float, name: str = "") -> FinderSpec:
    """Smooth continuous skill dial in [0, 1] for calibrated power comparisons.

    Keeps statistical discipline (multiplicity-aware cutoff) constant across
    careful finders while varying search breadth and formula precision.
    """
    s = float(np.clip(level, 0.0, 1.0))
    return FinderSpec(
        name=name or f"skill_{s:.3f}",
        p_own=min(1.0, 0.30 + 0.70 * s),
        p_lead=min(1.0, 0.12 + 0.88 * s),
        p_pair=min(1.0, 0.12 + 0.88 * s),
        p_group=min(1.0, max(0.0, (s - 0.12) / 0.88)),
        p_vol=min(1.0, max(0.0, (s - 0.08) / 0.92)),
        p_volume=min(1.0, max(0.0, (s - 0.08) / 0.92)),
        p_part_time=min(1.0, max(0.0, (s - 0.08) / 0.92)),
        noise_sd=max(0.0, 0.65 * (1.0 - s) ** 1.25),
        careful=True,
        z_margin=0.20,
        min_blocks=5,
        extra_probes=20,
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

                v5 = outcome_values(self.full, OutcomeSpec("forward_volatility", s, 5))
                self.vol5[s] = v5
                self.vol5_u[s] = _rank_unit(v5[:CAP - 5])
                vctrls = [trailing_volatility(c, w)[:CAP - 5] for w in YARDSTICK_WINDOWS]
                self.vol5_e[s], self.vol5_ok[s] = _resid_unit(v5[:CAP - 5], vctrls)

                m5 = outcome_values(self.full, OutcomeSpec("forward_volume", s, 5))
                self.vlm5[s] = m5
                self.vlm5_u[s] = _rank_unit(m5[:CAP - 5])
                mctrls = [trailing_volume(v, w)[:CAP - 5] for w in YARDSTICK_WINDOWS]
                self.vlm5_e[s], self.vlm5_ok[s] = _resid_unit(m5[:CAP - 5], mctrls)

        # Visible-only return correlation matrix across the 20 tradeable funds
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

        # Visible-only lead-lag screening matrix (top 14 strongest cross-fund correlations per feature)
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
    """Run one simulated finder session strictly on visible discovery data and score it."""
    candidates: list[tuple[dict, np.ndarray, float, float, int]] = []
    n_trials = 0
    # Separate RNG for held-back noise so held-back bars never advance the discovery stream.
    held_rng = np.random.default_rng(int(rng.integers(0, 2**32 - 1)))

    def _cutoff(family_tests: int) -> float:
        # Multiplicity-aware z cutoff: stricter on huge scans, sharper on focused scans.
        return max(2.2, math.sqrt(2.0 * math.log(max(8.0, float(family_tests)))) + spec.z_margin)

    def _eval_return(outcome: dict, full_x: np.ndarray, y_u: np.ndarray, family_tests: int) -> None:
        nonlocal n_trials
        n_trials += 1
        x_p = _perturb_signal(full_x, spec.noise_sd, rng, held_rng)
        h = int(outcome["horizon"])
        cut = CAP - h - 1
        xs = x_p[:cut]
        ok = np.isfinite(xs) & (y_u != 0.0)
        n_ok = int(ok.sum())
        if n_ok < 40:
            return
        rx = rank(xs[ok])
        rx -= rx.mean()
        nrm = float(np.linalg.norm(rx))
        if nrm <= 1e-12:
            return
        xu = rx / nrm
        yu = y_u[ok]
        y_nrm = float(np.linalg.norm(yu))
        if y_nrm <= 1e-12:
            return
        yu = yu / y_nrm
        r = float(xu @ yu)
        thr = _cutoff(family_tests)
        z_fast = abs(r) * math.sqrt(n_ok)
        if spec.careful and z_fast < thr * 0.85:
            return
        if not spec.careful and z_fast < 1.0:
            return
        block = max(2 * h, 10)
        z = _block_z(xu, yu, block=block) if h > 1 else z_fast
        if spec.careful and z < thr:
            return
        if not spec.careful and z < 1.0:
            return
        blocks = _block_agreement_vec(xu, yu, r) if spec.careful else 0
        candidates.append((outcome, x_p, r, float(z), blocks))

    def _eval_activity(outcome: dict, full_x: np.ndarray, y_u: np.ndarray, y_e: np.ndarray,
                       y_ok: np.ndarray, family_tests: int) -> None:
        nonlocal n_trials
        n_trials += 1
        x_p = _perturb_signal(full_x, spec.noise_sd, rng, held_rng)
        cut = CAP - int(outcome["horizon"])
        xs = x_p[:cut]
        ok = np.isfinite(xs) & y_ok
        n_ok = int(ok.sum())
        if n_ok < 40:
            return
        rx = rank(xs[ok])
        rx -= rx.mean()
        nrm = float(np.linalg.norm(rx))
        if nrm <= 1e-12:
            return
        xu = rx / nrm
        ye = y_e[ok]
        e_nrm = float(np.linalg.norm(ye))
        if e_nrm <= 1e-12:
            return
        ye = ye / e_nrm
        # Excess correlation beyond the 4 trailing yardsticks (since ye is orthogonal to all 4 yardsticks!)
        excess_r = float(xu @ ye)
        thr = _cutoff(family_tests)
        z_fast = abs(excess_r) * math.sqrt(n_ok)
        if spec.careful and z_fast < thr * 0.85:
            return
        if not spec.careful and z_fast < 1.0:
            return
        z = _block_z(xu, ye, block=10)
        if spec.careful and z < thr:
            return
        if not spec.careful and z < 1.0:
            return
        yu = y_u[ok]
        u_nrm = float(np.linalg.norm(yu))
        raw_r = float(xu @ (yu / u_nrm)) if u_nrm > 1e-12 else 0.0
        if raw_r * excess_r <= 0.0:
            return
        blocks = _block_agreement_vec(xu, ye, excess_r) if spec.careful else 0
        candidates.append((outcome, x_p, raw_r, float(z), blocks))

    # 1. Own-price family (~60 tests across 20 funds)
    if spec.p_own > 0:
        for s in ws.funds:
            if rng.random() > spec.p_own:
                continue
            oc = {"kind": "forward_return", "symbol": s, "horizon": 1}
            for fkey in ("body", "shadow", "gap"):
                _eval_return(oc, ws.feats[s][fkey], ws.ret1_u[s], 60)

    # 2. Lead-lag family (screened from visible 20x20 cross-fund matrix -> higher multiplicity!)
    if spec.p_lead > 0:
        for leader, target, fkey in ws.lead_screen:
            if rng.random() <= spec.p_lead:
                _eval_return({"kind": "forward_return", "symbol": target, "horizon": 1},
                             ws.feats[leader][fkey], ws.ret1_u[target], 380)

    # 3. Pair family (top 6 co-moving pairs x 3 features = 18 tests)
    if spec.p_pair > 0:
        for a, b in ws.top_pairs:
            if rng.random() > spec.p_pair:
                continue
            z20, y5_u, y1_u = ws.pair_y[(a, b)]
            _eval_return({"kind": "forward_relative_return", "symbol": a, "symbol_b": b, "horizon": 5}, z20, y5_u, 18)
            _eval_return({"kind": "forward_relative_return", "symbol": a, "symbol_b": b, "horizon": 1},
                         ws.feats[a]["body"] - ws.feats[b]["body"], y1_u, 18)
            _eval_return({"kind": "forward_relative_return", "symbol": a, "symbol_b": b, "horizon": 1},
                         ws.feats[a]["gap"] - ws.feats[b]["gap"], y1_u, 18)

    # 4. Group family (top 4 clusters x 3 features = 12 tests)
    if spec.p_group > 0:
        thr_g = _cutoff(12)
        for grp in ws.top_clusters:
            if rng.random() > spec.p_group:
                continue
            syms = list(grp)
            y_mat = np.column_stack([ws.ret1[s] for s in syms])
            for fkey in ("body", "shadow", "gap"):
                n_trials += 1
                raw = np.column_stack([_perturb_signal(ws.feats[s][fkey], spec.noise_sd, rng, held_rng) for s in syms])
                dc = daily_correlations(raw[:CAP - 2], y_mat[:CAP - 2])
                if len(dc) < 40:
                    continue
                m_dc = float(dc.mean())
                se_dc = float(dc.std(ddof=1) / math.sqrt(len(dc))) if len(dc) > 1 else 1.0
                z = abs(m_dc) / se_dc if se_dc > 1e-12 else 0.0
                if spec.careful and z < thr_g:
                    continue
                if not spec.careful and z < 1.0:
                    continue
                blocks = sum(
                    1 for st in range(0, len(dc), 250)
                    if len(dc[st:st + 250]) >= 20 and float(dc[st:st + 250].mean()) * m_dc > 0
                ) if spec.careful else 0
                candidates.append(({"kind": "forward_group_return", "symbols": syms, "horizon": 1}, raw, m_dc, float(z), blocks))

    # 5. Volatility beyond yardstick (20 funds x 4 features = 80 tests)
    if spec.p_vol > 0:
        for s in ws.funds:
            if rng.random() > spec.p_vol:
                continue
            oc = {"kind": "forward_volatility", "symbol": s, "horizon": 5}
            for fx in (ws.feats[s]["vol_z"], ws.feats[s]["sh_ma4"],
                       ws.feats[ws.ref_syms[0]]["ref_ret"], ws.feats[ws.ref_syms[1]]["ref_ret"]):
                _eval_activity(oc, fx, ws.vol5_u[s], ws.vol5_e[s], ws.vol5_ok[s], 80)

    # 6. Volume beyond yardstick (20 funds x 3 features = 60 tests)
    if spec.p_volume > 0:
        for s in ws.funds:
            if rng.random() > spec.p_volume:
                continue
            oc = {"kind": "forward_volume", "symbol": s, "horizon": 5}
            for fx in (ws.feats[s]["abs_body"], ws.feats[s]["rel_width"], ws.feats[s]["body"]):
                _eval_activity(oc, fx, ws.vlm5_u[s], ws.vlm5_e[s], ws.vlm5_ok[s], 60)

    # 7. Part-time / conditional family (20 funds x 4 states x 3 modes = 240 tests)
    if spec.p_part_time > 0:
        for s in ws.funds:
            if rng.random() > spec.p_part_time:
                continue
            oc = {"kind": "forward_return", "symbol": s, "horizon": 1}
            b = ws.feats[s]["body"]
            states = (
                ws.feats[s]["width_fast_lt_slow"],
                ws.feats[ws.ref_syms[0]]["ref_up"],
                ws.feats[ws.ref_syms[1]]["ref_up"],
                ws.feats[s]["vol_gt_ma"],
            )
            for st in states:
                rev = np.where(np.isfinite(st) & np.isfinite(b), b * np.where(st > 0.5, 1.0, -1.0), np.nan)
                _eval_return(oc, rev, ws.ret1_u[s], 240)
                g1 = np.where(np.isfinite(st) & np.isfinite(b) & (st > 0.5), b, np.nan)
                g0 = np.where(np.isfinite(st) & np.isfinite(b) & (st <= 0.5), b, np.nan)
                _eval_return(oc, g1, ws.ret1_u[s], 240)
                _eval_return(oc, g0, ws.ret1_u[s], 240)

    # 8. Routine exploratory decoy probes
    for _ in range(spec.extra_probes):
        s = ws.funds[int(rng.integers(0, len(ws.funds)))]
        _eval_return({"kind": "forward_return", "symbol": s, "horizon": 1}, ws.feats[s]["ret5"], ws.ret1_u[s], 60)

    # Registration policy
    selected: list[tuple[dict, np.ndarray, float]] = []
    if spec.careful:
        by_target: dict[str, tuple[float, dict, np.ndarray, float]] = {}
        for oc, full_x, metric, z, blocks in candidates:
            if blocks >= spec.min_blocks:
                tkey = (
                    f"{oc['kind']}:{','.join(oc['symbols'])}" if oc["kind"] == "forward_group_return"
                    else f"{oc['kind']}:{oc['symbol']}:{oc.get('symbol_b', '')}"
                )
                prev = by_target.get(tkey)
                if prev is None or z > prev[0]:
                    by_target[tkey] = (z, oc, full_x, metric)
        for _, oc, full_x, metric in by_target.values():
            selected.append((oc, full_x, metric))
    else:
        for oc, full_x, metric, z, _ in candidates:
            if z >= 1.0:
                selected.append((oc, full_x, metric))
        if len(selected) > 60:
            order = rng.permutation(len(selected))[:60]
            selected = [selected[i] for i in order]

    # Score through the REAL graded_judge and add_graded_scores, applying the engine's duplicate rule!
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
        "registered": len(signals),
        "trials": n_trials,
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

# Calibrated skill levels along `skill_spec` whose true mean scores on graded markets sit at
# 0.50x, 0.65x, 0.80x, 1.00x, 1.20x, 1.35x, and 1.50x of the baseline (`base` ~0.27).
POWER_LEVELS: dict[str, float] = {
    "-50%": 0.245,
    "-35%": 0.340,
    "-20%": 0.425,
    "base": 0.520,
    "+20%": 0.665,
    "+35%": 0.760,
    "+50%": 0.880,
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
        # Exact 7,776 deals for default 5x2; 1,000 sampled deals for larger configs to keep runtime ~1 min.
        deals = 20_000 if sess == 10 else 1_000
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
    row["sessions_for_80%"] = "-" if want == "any" else (str(needed_80) if needed_80 is not None else ">80")
    return row


def run_power(seeds: int, trials: int, workers: int) -> pd.DataFrame:
    t0 = time.perf_counter()
    level_map = dict(POWER_LEVELS)

    # Simulate 4 independent stochastic sessions per market across `seeds` markets for each skill level
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pool_data = list(pool.map(_power_pool_seed, [(s, level_map, 4) for s in range(seeds)]))

    actual_means = {k: float(np.mean([v for d in pool_data for v in d["scores"][k]])) for k in level_map}
    actual_sds = {k: float(np.std([v for d in pool_data for v in d["scores"][k]], ddof=1)) for k in level_map}
    within_sds = {
        k: float(np.sqrt(np.mean([np.var(d["scores"][k], ddof=1) for d in pool_data])))
        for k in level_map
    }

    configs = [
        (5, 2),   # 10 sessions (default)
        (7, 2),   # 14 sessions
        (10, 2),  # 20 sessions
        (15, 2),  # 30 sessions
        (20, 2),  # 40 sessions
        (30, 2),  # 60 sessions
        (40, 2),  # 80 sessions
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
            "total_sd": round(actual_sds[k], 4),
            "within_mkt_sd": round(within_sds[k], 4),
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
    parser.add_argument("--part", choices=("calibration", "finders", "power", "all"), default="all",
                        help="which part of the study to run (each takes ~1 min)")
    parser.add_argument("--seeds", type=int, default=None,
                        help="markets to simulate (defaults: 200 calibration, 25 finders, 25 power)")
    parser.add_argument("--sessions", type=int, default=2, help="sessions per market in --part finders (default 2)")
    parser.add_argument("--trials", type=int, default=400, help="Monte Carlo experiments per cell in --part power")
    parser.add_argument("--workers", type=int, default=4, help="parallel worker processes")
    args = parser.parse_args()

    if args.part in ("calibration", "all"):
        run_calibration(args.seeds or 200, args.workers)
    if args.part in ("finders", "all"):
        if args.part == "all":
            print()
        run_finders(args.seeds or 25, args.sessions, args.workers)
    if args.part in ("power", "all"):
        if args.part == "all":
            print()
        run_power(args.seeds or 25, args.trials, args.workers)


if __name__ == "__main__":
    main()
