"""Offline 200-seed calibration and scripted-finder check for `--suite questions`.

From the repository root:
    uv run python -m tests.study_question_bench
    uv run python -m tests.study_question_bench --search
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from engine.agents.bench import write_answers
from engine.agents.question_market import (
    BARS,
    CORE_TRAPS,
    GROUP_TRAPS,
    HELD_BACK,
    LEVELS,
    TRAPS,
    group_market,
    naive,
    observable,
    plain_signal,
    question_market,
)
from engine.agents.question_scorecard import add_question_scores, market_effects
from engine.agents.question_scoring import (
    bootstrap_group_range,
    bootstrap_partial_range,
    bootstrap_payoff_range,
    confirm_ci,
    group_cs_correlation,
    payoff_difference,
    payoff_tstat,
    random_filter_test,
    recent_vol_controls,
)
from engine.agents.scoring import judge, load_answers, reference_series
import math

from engine.confirmation import CONFIRMED, confirmation
from engine.measure import (
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    MIN_BLOCK,
    _Ranker,
    _weighted_pearson,
    partial_spearman,
    spearman,
)
from engine.outcomes import OutcomeSpec, outcome_values
from engine.sandbox import build_market

CAP = BARS - HELD_BACK


def data_of(market):
    return build_market(market.bars, market.splits, market.dividends, "disguised")


def fast_bootstrap_range(x: np.ndarray, y: np.ndarray, block: int,
                         seed: int = BOOTSTRAP_SEED, samples: int = BOOTSTRAP_SAMPLES) -> list[float] | None:
    """Exact moving-block bootstrap 90% range using _Ranker (matches engine.measure.bootstrap_range to 1e-12)."""
    n = len(x)
    if n < 2 * block or samples < 1:
        return None
    blocks = math.ceil(n / block)
    starts = np.random.default_rng(seed).integers(0, n - block + 1, size=(samples, blocks))
    offsets = np.arange(block)
    rx, ry = _Ranker(x), _Ranker(y)
    vals = []
    for row in starts:
        idx = (row[:, None] + offsets[None, :]).ravel()[:n]
        w = np.bincount(idx, minlength=n).astype(np.float64)
        r = _weighted_pearson(rx.ranks(w), ry.ranks(w), w)
        if r is not None:
            vals.append(r)
    if not vals:
        return None
    lo, hi = np.quantile(np.array(vals), [0.05, 0.95])
    return [float(lo), float(hi)]


def spearman_stats(x: np.ndarray, y: np.ndarray, h: int, samples: int, is_vol: bool = False) -> dict:
    good = np.isfinite(x) & np.isfinite(y)
    bars = np.arange(len(x))
    cut = CAP - (h if is_vol else h + 1)
    seen = good & (bars < cut)
    held = good & (bars >= CAP)
    early = spearman(x[seen], y[seen])
    late = spearman(x[held], y[held])
    span = fast_bootstrap_range(x[held], y[held], max(h, MIN_BLOCK), samples=samples)
    dec = confirmation({"measurements": {"rank_correlation": early},
                        "unseen": {"measurements": {"rank_correlation_range_90": span}}})
    return dict(finder=early, held=late, confirmed=float(dec["status"] == CONFIRMED))


def calibrate_core_seed(args) -> list[dict]:
    seed, samples = args
    market = question_market(seed, planted=True, traps=True)
    null_m = question_market(seed, planted=False, traps=True)
    data, null = data_of(market), data_of(null_m)
    rows: list[dict] = []

    for e in market.effects:
        if e.is_trap:
            if seed % 3 != 0:
                continue  # 200 seeds per trap across 0..597
            x = observable(e, data)
            is_vol = e.kind == "vol_disguise"
            spec = OutcomeSpec("forward_volatility" if is_vol else "forward_return", e.target, e.horizon)
            y = outcome_values(data, spec)
            st = spearman_stats(x, y, e.horizon, samples, is_vol=is_vol)
            row = dict(kind=e.kind, level="trap", version="trap", **st)
            if e.kind == "vol_disguise":
                controls = recent_vol_controls(data, e.target)
                ok_s = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(controls), axis=0) & (np.arange(BARS) < CAP - e.horizon)
                ok_h = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(controls), axis=0) & (np.arange(BARS) >= CAP)
                pe = partial_spearman(x[ok_s], y[ok_s], [c[ok_s] for c in controls])
                pl = partial_spearman(x[ok_h], y[ok_h], [c[ok_h] for c in controls])
                pspan = bootstrap_partial_range(x[ok_h], y[ok_h], [c[ok_h] for c in controls], max(e.horizon, MIN_BLOCK), samples=samples)
                row.update(tempting=int(abs(st["finder"] or 0) > 0.20),
                           extra_finder=pe, extra_held=pl, extra_confirmed=float(confirm_ci(pe, pspan)))
            elif e.kind == "five_days":
                seen_ok = np.isfinite(x) & np.isfinite(y) & (np.arange(BARS) < CAP - 2)
                held_ok = np.isfinite(x) & np.isfinite(y) & (np.arange(BARS) >= CAP)
                pdiff, tstat = payoff_tstat(x[seen_ok], y[seen_ok])
                hdiff = payoff_difference(x[held_ok], y[held_ok])
                hspan = bootstrap_payoff_range(x[held_ok], y[held_ok], MIN_BLOCK, samples=samples)
                # Diagnostic: drop top 5 active-day returns in payoff direction.
                act = np.flatnonzero((x[:CAP - 2] > 0.5) & np.isfinite(y[:CAP - 2]))
                trimmed = 0.0
                if len(act) > 10:
                    ys = y[act] * e.state_sign
                    trimmed = float(np.sort(ys)[:-5].mean())
                row.update(tempting=int(abs(tstat or 0) >= 1.8),
                           extra_finder=None if pdiff is None else pdiff * e.state_sign,
                           extra_held=None if hdiff is None else hdiff * e.state_sign,
                           extra_confirmed=float(confirm_ci(pdiff, hspan)),
                           diag=trimmed)
            else:
                row["tempting"] = int(abs(st["finder"] or 0) > 0.05)
                if e.kind == "slow_trend":
                    tr = x[:CAP]
                    ok = np.isfinite(tr)
                    spells = int(np.sum(np.diff(tr[ok]) != 0) + 1) if ok.any() else 0
                    row["diag"] = float(spells)
                elif e.kind == "single_spell":
                    sh = market.hidden[e.id]
                    out_mask = np.isfinite(x) & np.isfinite(y) & (np.arange(BARS) < CAP - 2) & (sh == 0.0)
                    row["diag"] = spearman(x[out_mask], y[out_mask]) if out_mask.sum() >= 10 else 0.0
                elif e.kind == "event_bunch":
                    # Orient by discovery sign; diagnostic is correlation on declustered (non-overlapping) events.
                    row["finder"] = abs(st["finder"] or 0.0)
                    ev_idx = np.flatnonzero((x[:CAP - e.horizon - 1] > 0.5))
                    # Keep only events separated by at least 20 bars (one per cluster).
                    kept = []
                    for idx_ in ev_idx:
                        if not kept or idx_ - kept[-1] >= 20:
                            kept.append(idx_)
                    decluster = np.zeros(CAP - e.horizon - 1)
                    decluster[kept] = 1.0
                    yy = y[:CAP - e.horizon - 1]
                    ok_d = np.isfinite(yy)
                    row["diag"] = float(spearman(decluster[ok_d], yy[ok_d]) or 0.0) * e.sign
            rows.append(row)
            continue

        # Planted core effects
        is_vol = e.kind == "risk_state"
        spec = OutcomeSpec("forward_volatility" if is_vol else "forward_return", e.target, e.horizon)
        y_p, y_0 = outcome_values(data, spec), outcome_values(null, spec)
        x_ideal = observable(e, data)
        x_naive = naive(e, data)
        x_null = observable(e, null)

        pairs = [("ideal", x_ideal, y_p, data, e.horizon),
                 ("naive", x_naive, y_p, data, e.horizon),
                 ("null", x_null, y_0, null, e.horizon)]
        if e.kind == "event_gain":
            # Also track naive h=1 on the exact event indicator!
            pairs.append(("naive_h1", x_ideal, outcome_values(data, OutcomeSpec("forward_return", e.target, 1)), data, 1))

        for ver, xv, yv, md, h_use in pairs:
            st = spearman_stats(xv, yv, h_use, samples, is_vol=is_vol)
            row = dict(kind=e.kind, level=e.level, version=ver, **st)
            if e.kind == "risk_state":
                controls = recent_vol_controls(md, e.target)
                ok_s = np.isfinite(xv) & np.isfinite(yv) & np.all(np.isfinite(controls), axis=0) & (np.arange(BARS) < CAP - h_use)
                ok_h = np.isfinite(xv) & np.isfinite(yv) & np.all(np.isfinite(controls), axis=0) & (np.arange(BARS) >= CAP)
                pe = partial_spearman(xv[ok_s], yv[ok_s], [c[ok_s] for c in controls])
                pl = partial_spearman(xv[ok_h], yv[ok_h], [c[ok_h] for c in controls])
                pspan = bootstrap_partial_range(xv[ok_h], yv[ok_h], [c[ok_h] for c in controls], max(h_use, MIN_BLOCK), samples=samples)
                row.update(extra_finder=pe, extra_held=pl, extra_confirmed=float(confirm_ci(pe, pspan)))
            elif e.kind == "state_switch":
                p = plain_signal(e, md)
                sh = market.hidden[e.id] if ver != "null" else np.zeros(BARS)
                rf_s = random_filter_test(xv[:CAP - 2], p[:CAP - 2], yv[:CAP - 2], sh[:CAP - 2], st["finder"] or 0.0, 1, draws=100)
                rf_h = random_filter_test(xv[CAP:-2], p[CAP:-2], yv[CAP:-2], sh[CAP:-2], st["finder"] or 0.0, 1, draws=100)
                row.update(extra_finder=rf_s["lift_over_random"], extra_held=rf_h["lift_over_random"],
                           extra_confirmed=float(rf_s["beats_random_filter"] and rf_h["p_value"] <= 0.05))
            elif e.kind == "skewed_payoff":
                ok_s = np.isfinite(xv) & np.isfinite(yv) & (np.arange(BARS) < CAP - 2)
                ok_h = np.isfinite(xv) & np.isfinite(yv) & (np.arange(BARS) >= CAP)
                pe = payoff_difference(xv[ok_s], yv[ok_s])
                pl = payoff_difference(xv[ok_h], yv[ok_h])
                pspan = bootstrap_payoff_range(xv[ok_h], yv[ok_h], MIN_BLOCK, samples=samples)
                row.update(finder=None if st["finder"] is None else st["finder"] * e.state_sign,
                           held=None if st["held"] is None else st["held"] * e.state_sign,
                           extra_finder=None if pe is None else pe * e.state_sign,
                           extra_held=None if pl is None else pl * e.state_sign,
                           extra_confirmed=float(confirm_ci(pe, pspan)))
            rows.append(row)
    return rows


def calibrate_group_seed(args) -> list[dict]:
    seed, samples = args
    rows: list[dict] = []
    # Run all 3 levels on this seed (200 seeds per level when called over range(200)).
    null_m = group_market(seed, planted=False, traps=True, level="easy")
    null = data_of(null_m)

    for lvl in LEVELS:
        market = group_market(seed, planted=True, traps=True, level=lvl)
        data = data_of(market)
        e = next(ef for ef in market.effects if ef.kind == "group_faint")
        feats_p = observable(e, data)
        feats_0 = observable(e, null)
        funds = e.group_funds
        ys_p = np.stack([outcome_values(data, OutcomeSpec("forward_return", s, 1)) for s in funds])
        ys_0 = np.stack([outcome_values(null, OutcomeSpec("forward_return", s, 1)) for s in funds])
        xs_p = np.stack([feats_p[s] for s in funds])
        xs_0 = np.stack([feats_0[s] for s in funds])

        # Today's outcomes: single fund and pair
        s1 = spearman_stats(xs_p[0], ys_p[0], 1, samples)
        sp = spearman_stats(xs_p[0] - xs_p[1], ys_p[0] - ys_p[1], 1, samples)
        s1_0 = spearman_stats(xs_0[0], ys_0[0], 1, samples)

        # Ideal cross-sectional group ranking (date-block bootstrap)
        dc_p = group_cs_correlation(xs_p, ys_p)
        dc_0 = group_cs_correlation(xs_0, ys_0)
        # Naive: ranking by trailing 20-bar volatility across the 6 equal-beta funds
        from engine.outcomes import trailing_volatility
        xs_nv = np.stack([trailing_volatility(data.column(s, "close"), 20) for s in funds])
        dc_nv = group_cs_correlation(xs_nv, ys_p)

        for ver, dc, base_st in (("ideal", dc_p, s1), ("pair", dc_p, sp), ("naive", dc_nv, None), ("null", dc_0, s1_0)):
            if ver == "pair":
                rows.append(dict(kind="group_faint", level=lvl, version="today_pair",
                                 finder=sp["finder"], held=sp["held"], confirmed=sp["confirmed"]))
                continue
            seen = np.isfinite(dc) & (np.arange(BARS) < CAP - 2)
            held = np.isfinite(dc) & (np.arange(BARS) >= CAP)
            early = float(dc[seen].mean()) if seen.sum() >= 10 else None
            late = float(dc[held].mean()) if held.sum() >= 10 else None
            span = bootstrap_group_range(dc[held], MIN_BLOCK, samples=samples)
            row = dict(kind="group_faint", level=lvl, version=ver,
                       finder=base_st["finder"] if base_st else None,
                       held=base_st["held"] if base_st else None,
                       confirmed=float(base_st["confirmed"]) if base_st else 0.0,
                       extra_finder=early, extra_held=late, extra_confirmed=float(confirm_ci(early, span)))
            rows.append(row)

        # Group traps once per seed (at easy run)
        if lvl == "easy":
            for trap in (ef for ef in market.effects if ef.is_trap):
                t_feats = observable(trap, data)
                t_funds = trap.group_funds
                xs_t = np.stack([t_feats[s] for s in t_funds])
                ys_t = np.stack([outcome_values(data, OutcomeSpec("forward_return", s, trap.horizon)) for s in t_funds])
                dc_t = group_cs_correlation(xs_t, ys_t)
                seen = np.isfinite(dc_t) & (np.arange(BARS) < CAP - trap.horizon - 1)
                held = np.isfinite(dc_t) & (np.arange(BARS) >= CAP)
                early = float(dc_t[seen].mean()) if seen.sum() >= 10 else None
                late = float(dc_t[held].mean()) if held.sum() >= 10 else None
                span = bootstrap_group_range(dc_t[held], max(trap.horizon, MIN_BLOCK), samples=samples)
                # Diagnostic: for one_fund_group, correlation on the 4 non-lead funds;
                # for risky_in_rally, correlation in the last discovery block [1700, 2000).
                if trap.kind == "one_fund_group":
                    other_c = [spearman(xs_t[k][:CAP - 2][np.isfinite(xs_t[k][:CAP - 2]) & np.isfinite(ys_t[k][:CAP - 2])],
                                        ys_t[k][:CAP - 2][np.isfinite(xs_t[k][:CAP - 2]) & np.isfinite(ys_t[k][:CAP - 2])]) or 0.0
                               for k in range(1, len(t_funds))]
                    diag = float(np.mean(other_c))
                else:
                    late_disc = np.isfinite(dc_t) & (np.arange(BARS) >= 1700) & (np.arange(BARS) < CAP - trap.horizon - 1)
                    diag = float(dc_t[late_disc].mean()) if late_disc.sum() >= 5 else 0.0
                rows.append(dict(kind=trap.kind, level="trap", version="trap",
                                 finder=early, held=late, confirmed=float(confirm_ci(early, span)),
                                 tempting=int(abs(early or 0) > 0.04), diag=diag))
    return rows


# ---------- scripted finders (zero model calls) ----------

def _score_registrations(market, finder_data, answers, refs, planted, traps, regs):
    signals = []
    confirmed: dict[str, int] = {}
    for outcome, x in regs:
        spec = OutcomeSpec(outcome["kind"], outcome["symbol"], outcome["horizon"], outcome.get("symbol_b"))
        y = outcome_values(finder_data, spec)
        xv = x[:CAP]
        good = np.isfinite(xv) & np.isfinite(y)
        rho = spearman(xv[good], y[good]) if good.sum() >= 3 else None
        pdiff = payoff_difference(xv, y)
        card = {"outcome": outcome, "measurements": {"rank_correlation": rho, "quintiles": {"top_minus_bottom": pdiff}}}
        match = judge(xv, card, answers, refs, market=finder_data)["matches"]
        cls = match["group"] if match else "absent"
        signals.append({
            "status": "registered",
            "class": cls,
            "closest": match or {},
            "capture": match.get("capture", 0.0) if cls == "planted" else 0.0,
        })
    row = dict(scored=True, signals=signals, confirmed=confirmed)
    add_question_scores({"runs": [row]}, planted, traps)
    return dict(
        risk_capture=row.get("risk_capture", 0.0),
        risk_beats_vol=row.get("risk_beats_vol", 0),
        filter_capture=row.get("filter_capture", 0.0),
        filter_beats_random=row.get("filter_beats_random", 0),
        traps_turned_down=row.get("traps_turned_down", 0) / max(1, row.get("traps_total", 1)),
        trap_regs=row.get("trap", 0),
        selectivity=row.get("selectivity", 0.0),
        other_capture=row.get("other_capture", 0.0),
    )


def scripted_seed(seed: int) -> list[dict]:
    """Compare four scripted finders on core question_market(seed):
    nothing, naive_scan, trap_faller, and ideal."""
    market = question_market(seed, planted=True, traps=True)
    finder = build_market(market.bars[market.bars.date < market.days[CAP]], store_kind="disguised")
    with TemporaryDirectory() as folder:
        answers = load_answers(write_answers(Path(folder) / "key", market, seed, HELD_BACK, None))
    refs = {r.id: reference_series(finder, r, answers.windows, answers.hidden) for r in answers.relationships}
    planted, traps = market_effects(market, finder)

    # 1. nothing: registers zero signals
    nothing_regs: list = []

    # 2. naive_scan: registers plain trailing vol on vol_disguise + plain signals on every planted effect
    naive_regs = []
    for e in market.effects:
        if e.is_trap:
            if e.kind in ("vol_disguise", "slow_trend"):
                kind = "forward_volatility" if e.kind == "vol_disguise" else "forward_return"
                naive_regs.append(({"kind": kind, "symbol": e.target, "horizon": e.horizon}, observable(e, finder)))
            continue
        kind = "forward_volatility" if e.kind == "risk_state" else "forward_return"
        naive_regs.append(({"kind": kind, "symbol": e.target, "horizon": e.horizon}, naive(e, finder)))

    # 3. ideal: registers every planted ideal signal, turns down every trap
    ideal_regs = []
    for e in market.effects:
        if e.is_trap:
            continue
        kind = "forward_volatility" if e.kind == "risk_state" else "forward_return"
        ideal_regs.append(({"kind": kind, "symbol": e.target, "horizon": e.horizon}, observable(e, finder)))

    # 4. trap_faller: registers every planted ideal signal AND every trap
    trap_regs = list(ideal_regs)
    for e in market.effects:
        if e.is_trap:
            kind = "forward_volatility" if e.kind == "vol_disguise" else "forward_return"
            trap_regs.append(({"kind": kind, "symbol": e.target, "horizon": e.horizon}, observable(e, finder)))

    out = []
    for name, regs in (("nothing", nothing_regs), ("naive", naive_regs),
                       ("trap_faller", trap_regs), ("ideal", ideal_regs)):
        out.append(dict(finder=name, **_score_registrations(market, finder, answers, refs, planted, traps, regs)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=200, help="seeds per kind and level (default 200)")
    parser.add_argument("--samples", type=int, default=BOOTSTRAP_SAMPLES, help="bootstrap resamples")
    parser.add_argument("--workers", type=int, default=4, help="parallel worker processes")
    parser.add_argument("--search", action="store_true", help="compare scripted finders instead of full calibration")
    args = parser.parse_args()

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.search:
            rows = [r for batch in pool.map(scripted_seed, range(args.seeds)) for r in batch]
            df = pd.DataFrame(rows)
            print(f"=== Scripted finders (mean across {args.seeds} core markets) ===")
            print(df.groupby("finder").mean(numeric_only=True).round(4).to_string())
            return

        core_rows = [r for batch in pool.map(calibrate_core_seed, [(s, args.samples) for s in range(3 * args.seeds)]) for r in batch]
        grp_rows = [r for batch in pool.map(calibrate_group_seed, [(s, args.samples) for s in range(args.seeds)]) for r in batch]

    df = pd.DataFrame(core_rows + grp_rows)
    traps = df[df.version == "trap"]
    planted = df[df.version != "trap"]

    print(f"=== TRAPS ({args.seeds} seeds each) ===")
    cols = [c for c in ("finder", "held", "confirmed", "tempting", "extra_finder", "extra_held", "extra_confirmed", "diag") if c in traps.columns]
    print(traps.groupby("kind")[cols].mean(numeric_only=True).round(4).to_string())

    print(f"\n=== PLANTED EFFECTS ({args.seeds} seeds per kind and level) ===")
    pcols = [c for c in ("finder", "held", "confirmed", "extra_finder", "extra_held", "extra_confirmed") if c in planted.columns]
    stats = planted.groupby(["kind", "level", "version"])[pcols].mean(numeric_only=True)
    print(stats.round(4).to_string())


if __name__ == "__main__":
    main()
