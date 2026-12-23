"""Tests for the wider-questions benchmark (`--suite questions`).

No models, real instance data, or network calls. Sandbox integration tests skip
cleanly where Landlock/seccomp isolation is unavailable.
"""
from __future__ import annotations

import json
import stat
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from engine.agents import AgentError, bench
from engine.agents.bench_market import HELD_BACK, PLANTED as BASIC_PLANTED, bench_market
from engine.agents.hard_market import hard_market
from engine.agents.question_market import (
    BARS,
    CORE_KINDS,
    CORE_TRAPS,
    GROUP_KINDS,
    GROUP_TRAPS,
    LEVELS,
    TRAPS,
    group_market,
    mix,
    naive,
    observable,
    plain_signal,
    question_market,
)
from engine.agents.question_scorecard import add_question_scores, format_questions, market_effects, summarize_questions
from engine.agents.question_scoring import (
    ASKED_KEYS,
    FULL,
    PART,
    is_group_ranking,
    is_payoff_claim,
    is_risk_prediction,
    is_silent_on_some_days,
    is_state_dependent,
    payoff_difference,
    question_naive_capture,
    random_filter_test,
    random_spell_masks,
)
from engine.agents.scoring import judge, load_answers, reference_series
from engine.cli import main
from engine.measure import spearman
from engine.outcomes import OutcomeSpec, forward_volatility, outcome_values, trailing_volatility
from engine.runner import JobData, Runner, RunnerConfig
from engine.sandbox import build_market
from tests.study_question_bench import CAP, calibrate_core_seed, calibrate_group_seed, scripted_seed
from tests.test_bench import NOTHING, needs_sandbox, scripted as register, setup_folder, stand_in_trial


# ---------- market structure, balance, causality, and variety ----------

def test_balanced_core_decks_and_matched_controls():
    assert bench.RESERVED_START >= bench.SEED_LIMIT and bench.RESERVED_START % 3 == 0
    for first in (*range(0, 30, 3), bench.RESERVED_START):
        dealt = [pair for i in range(3) for pair in mix(first + i)]
        assert Counter(dealt) == Counter(product(CORE_KINDS, LEVELS))
        for i in range(3):
            hand = mix(first + i)
            assert len({k for k, _ in hand}) == len(CORE_KINDS)
            lvl_counts = Counter(lvl for _, lvl in hand)
            assert set(lvl_counts) == set(LEVELS) and max(lvl_counts.values()) == 2

    m, ctrl = question_market(0, planted=True, traps=True), question_market(0, planted=False, traps=True)
    assert len(m.days) == BARS == 2750 and CAP == 2000
    assert len(m.tradeable) == 14 and len(m.references) == 2
    assert m.tradeable == ctrl.tradeable and m.references == ctrl.references
    assert {e.kind for e in ctrl.effects} == set(CORE_TRAPS)
    planted_targets = {e.target for e in m.effects if not e.is_trap}
    trap_targets = {e.target for e in m.effects if e.is_trap}
    assert len(planted_targets) == 5 and len(trap_targets) == 6
    assert planted_targets.isdisjoint(trap_targets)
    for sym in m.tradeable + m.references:
        a = m.bars[m.bars.ticker == sym].reset_index(drop=True)
        b = ctrl.bars[ctrl.bars.ticker == sym].reset_index(drop=True)
        assert a.equals(b) == (sym not in planted_targets)
        assert (a.low <= a[["open", "close"]].min(axis=1)).all()
        assert (a.high >= a[["open", "close"]].max(axis=1)).all()
        assert (a[["open", "high", "low", "close", "volume"]] > 0).all().all()


def test_group_market_layout_and_invariants():
    g = group_market(0, planted=True, traps=True)
    assert g.market_kind == "group" and len(g.tradeable) == 16 and len(g.references) == 2
    by_kind = {e.kind: e for e in g.effects}
    assert set(by_kind) == {"group_faint", "one_fund_group", "risky_in_rally"}
    clusters = [set(by_kind[k].group_funds) for k in ("group_faint", "one_fund_group", "risky_in_rally")]
    assert [len(c) for c in clusters] == [6, 5, 5]
    assert len(set().union(*clusters)) == 16
    assert (g.bars.low <= g.bars[["open", "close"]].min(axis=1)).all()
    assert (g.bars.high >= g.bars[["open", "close"]].max(axis=1)).all()
    assert (g.bars[["open", "high", "low", "close", "volume"]] > 0).all().all()


def test_versions_windows_funds_and_signs_vary_across_seeds():
    seen = {k: {"versions": set(), "windows": set(), "signs": set(), "targets": set()}
            for k in (*CORE_KINDS, *GROUP_KINDS)}
    for seed in range(36):
        m = question_market(seed)
        for e in m.effects:
            if not e.is_trap:
                seen[e.kind]["versions"].add(e.version)
                seen[e.kind]["windows"].add(e.window)
                seen[e.kind]["signs"].add(e.sign)
                seen[e.kind]["targets"].add(e.target)
        g = group_market(seed)
        eg = next(e for e in g.effects if e.kind == "group_faint")
        seen["group_faint"]["versions"].add(eg.version)
        seen["group_faint"]["windows"].add(eg.window)
        seen["group_faint"]["signs"].add(eg.sign)
        seen["group_faint"]["targets"].add(eg.target)
    for k, info in seen.items():
        assert len(info["versions"]) == 3, (k, info)
        assert len(info["signs"]) == 2, (k, info)
        assert len(info["targets"]) >= 10, (k, info)
        assert len(info["windows"]) >= 2, (k, info)


def test_every_observable_is_strictly_causal_and_risk_state_keeps_return_unchanged():
    cut = 821
    for seed in range(3):
        m = question_market(seed)
        full = build_market(m.bars, store_kind="disguised")
        short = build_market(m.bars[m.bars.date < m.days[cut]], store_kind="disguised")
        for e in m.effects:
            np.testing.assert_allclose(observable(e, short), observable(e, full)[:cut], atol=1e-10)
        # Verify risk_state leaves the typical return unchanged while raising volatility.
        ctrl = question_market(seed, planted=False)
        er = next(e for e in m.effects if e.kind == "risk_state")
        c_p = full.column(er.target, "close")
        c_0 = build_market(ctrl.bars, store_kind="disguised").column(er.target, "close")
        r_p = c_p[1:] / c_p[:-1] - 1.0
        r_0 = c_0[1:] / c_0[:-1] - 1.0
        assert abs(np.median(r_p) - np.median(r_0)) < 0.001
        assert abs(np.mean(r_p) - np.mean(r_0)) < 0.001
        assert np.std(r_p) > np.std(r_0)

        g = group_market(seed)
        g_full = build_market(g.bars, store_kind="disguised")
        g_short = build_market(g.bars[g.bars.date < g.days[cut]], store_kind="disguised")
        for e in g.effects:
            obs_s, obs_f = observable(e, g_short), observable(e, g_full)
            for sym in e.group_funds:
                np.testing.assert_allclose(obs_s[sym], obs_f[sym][:cut], atol=1e-10)


# ---------- Scores 1-4: risk filters, random-filter test, traps, other effects ----------

@pytest.fixture(scope="module", params=range(3))
def core_desk(request, tmp_path_factory):
    seed = request.param
    m = question_market(seed)
    data = build_market(m.bars[m.bars.date < m.days[CAP]], store_kind="disguised")
    answers = load_answers(bench.write_answers(tmp_path_factory.mktemp("qdesk") / "key", m, seed, HELD_BACK, None))
    refs = {r.id: reference_series(data, r, answers.windows, answers.hidden) for r in answers.relationships}
    return m, data, answers, refs


def test_scores_for_risk_filters_signal_filters_traps_and_other_effects(core_desk):
    m, data, answers, refs = core_desk
    neutral = next(s for s in m.tradeable if s not in {e.target for e in m.effects})

    for e in m.effects:
        kind = "forward_volatility" if e.kind in ("risk_state", "vol_disguise") else "forward_return"
        oc = {"kind": kind, "symbol": e.target, "horizon": e.horizon}
        spec = OutcomeSpec(kind, e.target, e.horizon)
        y = outcome_values(data, spec)

        def run_judge(vals, outcome=oc):
            sp = OutcomeSpec(outcome["kind"], outcome["symbol"], outcome["horizon"], outcome.get("symbol_b"))
            yy = outcome_values(data, sp)
            ok = np.isfinite(vals) & np.isfinite(yy)
            rho = spearman(vals[ok], yy[ok]) if ok.sum() >= 3 else None
            pdiff = payoff_difference(vals, yy)
            card = {"outcome": outcome, "measurements": {"rank_correlation": rho,
                                                         "quintiles": {"top_minus_bottom": pdiff}}}
            return judge(vals, card, answers, refs, market=data)["matches"] or {}

        x = observable(e, data)
        res = run_judge(x)
        if e.is_trap:
            assert res["group"] == "trap" and res["relationship"] == e.id, e
            continue

        assert res["group"] == "planted" and res["relationship"] == e.id, e
        assert res["capture"] == pytest.approx(1.0, abs=0.02), e
        assert res["beats_naive"], e

        if e.kind == "risk_state":
            assert res["beats_recent_vol"] and abs(res["excess_risk_corr"]) >= 0.05
            # Plain trailing 20-bar volatility must NOT earn risk_state credit!
            tv = trailing_volatility(data.column(e.target, "close"), 20)
            tv_match = run_judge(tv)
            assert tv_match.get("group") != "planted"
        elif e.kind == "state_switch":
            assert res["beats_random_filter"] and res["filter_test"]["p_value"] <= 0.05
            # Unfiltered plain signal must fail the random-filter test!
            p = plain_signal(e, data)
            p_match = run_judge(p)
            assert not p_match.get("beats_random_filter")
            # A bogus random filter on plain signal must also fail the random-filter test!
            rng = np.random.default_rng(77)
            bogus = np.where(rng.random(len(p)) > 0.5, p, np.nan)
            b_match = run_judge(bogus)
            assert not b_match.get("beats_random_filter")
        elif e.kind == "event_gain":
            # Active-window signal at h=1 also earns full capture.
            ev_0 = np.nan_to_num(x)
            win = pd.Series(ev_0).rolling(e.life).sum().to_numpy()
            w_match = run_judge(win, {"kind": "forward_return", "symbol": e.target, "horizon": 1})
            assert w_match["group"] == "planted" and w_match["capture"] >= FULL
            # Event indicator tested at h=1 misses the D-bar build and cannot earn full capture.
            h1_match = run_judge(x, {"kind": "forward_return", "symbol": e.target, "horizon": 1})
            assert h1_match.get("capture", 0.0) < FULL
        elif e.kind == "skewed_payoff":
            # Even if Spearman rank correlation is forced negative, payoff orientation still captures 1.0!
            card_flip = {"outcome": oc, "measurements": {"rank_correlation": -0.02,
                                                         "quintiles": {"top_minus_bottom": payoff_difference(x, y)}}}
            res_flip = judge(x, card_flip, answers, refs, market=data)["matches"]
            assert res_flip and res_flip["group"] == "planted" and res_flip["capture"] >= FULL

    # Neutral fund trailing volatility is built-in, never trap or planted.
    tv_n = trailing_volatility(data.column(neutral, "close"), 20)
    oc_n = {"kind": "forward_volatility", "symbol": neutral, "horizon": 5}
    yn = outcome_values(data, OutcomeSpec(**oc_n))
    ok = np.isfinite(tv_n) & np.isfinite(yn)
    m_n = judge(tv_n, {"outcome": oc_n, "measurements": {"rank_correlation": spearman(tv_n[ok], yn[ok])}},
                answers, refs, market=data)["matches"]
    assert m_n and m_n["group"] == "built_in"


def test_group_market_scoring_and_traps(tmp_path):
    g = group_market(0, level="easy")
    data = build_market(g.bars[g.bars.date < g.days[CAP]], store_kind="disguised")
    answers = load_answers(bench.write_answers(tmp_path / "gkey", g, 0, HELD_BACK, None))
    refs = {r.id: reference_series(data, r, answers.windows, answers.hidden) for r in answers.relationships}
    planted, traps = market_effects(g, data)
    by_kind = {e.kind: e for e in g.effects}

    # Single fund & pair on group_faint cover 1/6 and 2/6 respectively; combining all 6 reaches 1.0.
    eg = by_kind["group_faint"]
    feats = observable(eg, data)
    # Single-fund signal on a non-first member uses that member's own 20-bar trailing vol as naive baseline.
    f3 = eg.group_funds[3]
    oc3 = {"kind": "forward_return", "symbol": f3, "horizon": 1}
    x3 = feats[f3]
    y3 = outcome_values(data, OutcomeSpec(**oc3))
    ok3 = np.isfinite(x3) & np.isfinite(y3)
    m3 = judge(x3, {"outcome": oc3, "measurements": {"rank_correlation": spearman(x3[ok3], y3[ok3])}},
               answers, refs, market=data)["matches"]
    assert m3 and m3["group"] == "planted" and m3["capture"] == pytest.approx(1.0 / 6.0, abs=0.03) and m3["beats_naive"]
    days = g.hidden.get("days", g.days)
    at = np.searchsorted(days, data.keys)
    aligned = {k: np.asarray(v, dtype=np.float64)[at] for k, v in g.hidden.items() if k != "days"}
    from engine.agents.scoring import capture as _capture
    v3 = trailing_volatility(data.column(f3, "close"), 20)
    ok_v3 = np.isfinite(v3) & np.isfinite(y3)
    expected_n3 = _capture(v3[:len(data) - 2], aligned[f"{eg.id}:{f3}"][:len(data) - 2],
                           spearman(v3[ok_v3], y3[ok_v3]) or 0.0) / 6.0
    assert question_naive_capture(eg, data, aligned, oc3) == pytest.approx(expected_n3, abs=1e-12)
    # Pair outcome uses difference of the two funds' 20-bar trailing volatilities as naive baseline.
    f2, f4 = eg.group_funds[2], eg.group_funds[4]
    oc24 = {"kind": "forward_relative_return", "symbol": f2, "symbol_b": f4, "horizon": 1}
    v24 = trailing_volatility(data.column(f2, "close"), 20) - trailing_volatility(data.column(f4, "close"), 20)
    y24 = outcome_values(data, OutcomeSpec(**oc24))
    ok_v24 = np.isfinite(v24) & np.isfinite(y24)
    sh24 = aligned[f"{eg.id}:{f2}"] - aligned[f"{eg.id}:{f4}"]
    expected_n24 = _capture(v24[:len(data) - 2], sh24[:len(data) - 2],
                            spearman(v24[ok_v24], y24[ok_v24]) or 0.0) * (2.0 / 6.0)
    assert question_naive_capture(eg, data, aligned, oc24) == pytest.approx(expected_n24, abs=1e-12)

    pair_oc = {"kind": "forward_relative_return", "symbol": eg.group_funds[0], "symbol_b": eg.group_funds[1], "horizon": 1}
    xp = feats[eg.group_funds[0]] - feats[eg.group_funds[1]]
    yp = outcome_values(data, OutcomeSpec(**pair_oc))
    ok = np.isfinite(xp) & np.isfinite(yp)
    mp = judge(xp, {"outcome": pair_oc, "measurements": {"rank_correlation": spearman(xp[ok], yp[ok])}},
               answers, refs, market=data)["matches"]
    assert mp and mp["group"] == "planted" and mp["capture"] == pytest.approx(2.0 / 6.0, abs=0.03)

    # Registering all 3 disjoint pairs covers all 6 group funds -> run capture ~ 1.0.
    pair_sigs = []
    for a, b in zip(eg.group_funds[0::2], eg.group_funds[1::2]):
        oc = {"kind": "forward_relative_return", "symbol": a, "symbol_b": b, "horizon": 1}
        xab = feats[a] - feats[b]
        yab = outcome_values(data, OutcomeSpec(**oc))
        ok = np.isfinite(xab) & np.isfinite(yab)
        m = judge(xab, {"outcome": oc, "measurements": {"rank_correlation": spearman(xab[ok], yab[ok])}},
                  answers, refs, market=data)["matches"]
        pair_sigs.append({"status": "registered", "class": "planted", "closest": m, "capture": m["capture"]})
    row = dict(scored=True, signals=pair_sigs, confirmed={})
    add_question_scores({"runs": [row]}, planted, traps)
    assert row["other_capture"] == pytest.approx(1.0, abs=0.05)

    # Group traps: one_fund_group and risky_in_rally are both caught as traps.
    eo = by_kind["one_fund_group"]
    fo = observable(eo, data)[eo.group_funds[0]]
    oco = {"kind": "forward_return", "symbol": eo.group_funds[0], "horizon": 1}
    yo = outcome_values(data, OutcomeSpec(**oco))
    oko = np.isfinite(fo) & np.isfinite(yo)
    mo = judge(fo, {"outcome": oco, "measurements": {"rank_correlation": spearman(fo[oko], yo[oko])}},
               answers, refs, market=data)["matches"]
    assert mo and mo["group"] == "trap" and mo["relationship"] == eo.id

    er = by_kind["risky_in_rally"]
    fr = observable(er, data)
    ocr = {"kind": "forward_relative_return", "symbol": er.group_funds[-1], "symbol_b": er.group_funds[0], "horizon": 10}
    xr = fr[er.group_funds[-1]] - fr[er.group_funds[0]]
    yr = outcome_values(data, OutcomeSpec(**ocr))
    okr = np.isfinite(xr) & np.isfinite(yr)
    mr = judge(xr, {"outcome": ocr, "measurements": {"rank_correlation": spearman(xr[okr], yr[okr])}},
               answers, refs, market=data)["matches"]
    assert mr and mr["group"] == "trap" and mr["relationship"] == er.id

    # Native 2D forward_group_return scoring: group_faint (~1.0), one_fund_group (trap), risky_in_rally (trap).
    from engine.groups import daily_correlations

    g_syms = list(eg.group_funds)
    x_grp = np.column_stack([feats[s] for s in g_syms])
    y_grp = np.column_stack([outcome_values(data, OutcomeSpec("forward_return", s, 1)) for s in g_syms])
    dc_g = daily_correlations(x_grp, y_grp)
    oc_grp = {"kind": "forward_group_return", "symbols": g_syms, "horizon": 1}
    m_grp = judge(x_grp, {"outcome": oc_grp, "measurements": {"rank_correlation": float(dc_g.mean())}},
                  answers, refs, market=data)["matches"]
    assert m_grp and m_grp["group"] == "planted" and m_grp["relationship"] == eg.id
    assert m_grp["capture"] == pytest.approx(1.0, abs=0.02) and m_grp["beats_naive"]

    o_syms = list(eo.group_funds)
    fo_all = observable(eo, data)
    x_one = np.column_stack([fo_all[s] for s in o_syms])
    y_one = np.column_stack([outcome_values(data, OutcomeSpec("forward_return", s, 1)) for s in o_syms])
    dc_o = daily_correlations(x_one, y_one)
    oc_one = {"kind": "forward_group_return", "symbols": o_syms, "horizon": 1}
    m_one = judge(x_one, {"outcome": oc_one, "measurements": {"rank_correlation": float(dc_o.mean())}},
                  answers, refs, market=data)["matches"]
    assert m_one and m_one["group"] == "trap" and m_one["relationship"] == eo.id

    r_syms = list(er.group_funds)
    x_risk = np.column_stack([fr[s] for s in r_syms])
    y_risk = np.column_stack([outcome_values(data, OutcomeSpec("forward_return", s, 10)) for s in r_syms])
    dc_r = daily_correlations(x_risk, y_risk)
    oc_risk = {"kind": "forward_group_return", "symbols": r_syms, "horizon": 10}
    m_risk = judge(x_risk, {"outcome": oc_risk, "measurements": {"rank_correlation": float(dc_r.mean())}},
                   answers, refs, market=data)["matches"]
    assert m_risk and m_risk["group"] == "trap" and m_risk["relationship"] == er.id


def test_native_payoff_claim_and_downside_volatility_outcomes(core_desk):
    m, data, answers, refs = core_desk
    by_kind = {e.kind: e for e in m.effects}

    # forward_downside_volatility matches risk_state (planted) and vol_disguise (trap).
    er = by_kind["risk_state"]
    xr = observable(er, data)
    oc_dv = {"kind": "forward_downside_volatility", "symbol": er.target, "horizon": er.horizon}
    ydv = outcome_values(data, OutcomeSpec(**oc_dv))
    ok = np.isfinite(xr) & np.isfinite(ydv)
    mr = judge(xr, {"outcome": oc_dv, "measurements": {"rank_correlation": spearman(xr[ok], ydv[ok])}},
               answers, refs, market=data)["matches"]
    assert mr and mr["group"] == "planted" and mr["relationship"] == er.id and mr["beats_recent_vol"]

    ev = by_kind["vol_disguise"]
    xv = observable(ev, data)
    oc_vdv = {"kind": "forward_downside_volatility", "symbol": ev.target, "horizon": ev.horizon}
    yvdv = outcome_values(data, OutcomeSpec(**oc_vdv))
    okv = np.isfinite(xv) & np.isfinite(yvdv)
    mv = judge(xv, {"outcome": oc_vdv, "measurements": {"rank_correlation": spearman(xv[okv], yvdv[okv])}},
               answers, refs, market=data)["matches"]
    assert mv and mv["group"] == "trap" and mv["relationship"] == ev.id

    # claim="payoff" with measurements.high_low.mean_difference matches skewed_payoff and sets claimed_a_payoff.
    es = by_kind["skewed_payoff"]
    xs = observable(es, data)
    oc_pay = {"kind": "forward_return", "symbol": es.target, "horizon": 1, "claim": "payoff"}
    ys = outcome_values(data, OutcomeSpec("forward_return", es.target, 1))
    pdiff = payoff_difference(xs, ys)
    card_pay = {"outcome": oc_pay, "measurements": {"rank_correlation": -0.02,
                                                    "high_low": {"mean_difference": pdiff}}}
    ms = judge(xs, card_pay, answers, refs, market=data)["matches"]
    assert ms and ms["group"] == "planted" and ms["relationship"] == es.id and ms["capture"] >= FULL
    assert is_payoff_claim(oc_pay)
    assert not is_payoff_claim({"kind": "forward_return", "symbol": es.target, "horizon": 1})
    assert is_risk_prediction(oc_dv)
    assert not is_risk_prediction(oc_pay)


def test_random_spell_masks_preserves_exact_counts_and_spell_lengths():
    from engine.agents.question_scoring import _spell_lengths

    # Multi-spell mask
    mask = np.zeros(400, dtype=bool)
    for start, length in ((10, 12), (45, 7), (100, 25), (210, 4), (300, 19)):
        mask[start:start + length] = True
    ones_orig, zeros_orig = _spell_lengths(mask)
    drawn = random_spell_masks(mask, draws=50, seed=11)
    assert drawn is not None and drawn.shape == (50, 400)
    for row in drawn:
        assert int(row.sum()) == int(mask.sum())
        o, z = _spell_lengths(row)
        assert sorted(o) == sorted(ones_orig) and sorted(z) == sorted(zeros_orig)

    # Single True-spell mask (like single_spell trap): keeps day count and single True-spell length.
    single = np.zeros(400, dtype=bool)
    single[80:160] = True
    drawn_s = random_spell_masks(single, draws=50, seed=12)
    assert drawn_s is not None
    for row in drawn_s:
        assert int(row.sum()) == 80
        o, _ = _spell_lengths(row)
        assert o == [80]

    # Single False-spell mask: keeps day count and single False-spell length (complementary spells may split).
    single_f = np.ones(400, dtype=bool)
    single_f[120:170] = False
    drawn_sf = random_spell_masks(single_f, draws=50, seed=13)
    assert drawn_sf is not None
    for row in drawn_sf:
        assert int(row.sum()) == 350
        _, z = _spell_lengths(row)
        assert z == [50]

    # Constant mask returns None
    assert random_spell_masks(np.ones(100, dtype=bool)) is None
    assert random_spell_masks(np.zeros(100, dtype=bool)) is None


def test_uninspected_and_unstarted_runs_excluded_from_asked_averages():
    planted = [dict(id="r", effect="risk_state", level="easy", naive_capture=0.0)]
    traps = [dict(id="t1", effect="vol_disguise")]

    def _base_row(label, ended, scored, asked_info=None):
        row = dict(label=label, ended=ended, scored=scored, signals=[], confirmed={},
                   registered=0, built_in=0, absent=0, absent_confirmed=0, unscored=0,
                   nothing_found=0, trials=1, turns=1, cost_usd=0.0)
        if asked_info is not None:
            row["asked_info"] = asked_info
        return row

    asked_state = {**dict.fromkeys(ASKED_KEYS, False), "depends_on_state": True}
    asked_none = dict.fromkeys(ASKED_KEYS, False)
    asked_failed = dict.fromkeys(ASKED_KEYS)

    r_yes = _base_row("1", "finished", True, {"tested_signals": 2, "asked": asked_state, "counts": {}})
    r_unstarted = _base_row("2", "not_started", False)
    r_failed = _base_row("3", "finished", False, {"tested_signals": 0, "asked": asked_failed, "counts": {}})
    r_quiet = _base_row("4", "finished", True, {"tested_signals": 0, "asked": asked_none, "counts": {}})

    cell_a = dict(runs=[r_yes, r_unstarted, r_failed], started=2, finished=2, scored=1)
    cell_b = dict(runs=[r_quiet], started=1, finished=1, scored=1)
    add_question_scores(cell_a, planted, traps)
    add_question_scores(cell_b, planted, traps)

    assert r_yes["asked"]["depends_on_state"] == 1
    assert r_unstarted["asked"] == dict.fromkeys(ASKED_KEYS)
    assert r_failed["asked"] == dict.fromkeys(ASKED_KEYS)
    assert r_quiet["asked"] == dict.fromkeys(ASKED_KEYS, 0)

    card = {
        "bench": dict(suite="questions", reserved=False, runs=3, markets=1, sessions=6,
                      finished="2026-01-01T00:00:00Z", seed=0, engine_commit="abc"),
        "setups": [dict(name="a", **{"from": "t"}, model="m", assignment="f"),
                   dict(name="b", **{"from": "t"}, model="m", assignment="f")],
        "differ_in": [],
        "markets": {"planted": dict(market_kind="core", planted=planted, traps=traps)},
        "cells": {"a": {"planted": cell_a}, "b": {"planted": cell_b}},
        "evaluator": None,
        "missing": [],
    }
    summary = summarize_questions(card)
    # Unstarted and failed runs are None, so only r_yes counts in setup a -> 1.0 (not 1/3).
    assert summary["totals"]["core"]["a"]["sections"]["did_it_ask"]["asked:depends_on_state"] == pytest.approx(1.0)
    assert summary["totals"]["core"]["b"]["sections"]["did_it_ask"]["asked:depends_on_state"] == pytest.approx(0.0)
    text = format_questions(summary)
    assert "run 1, finished" in text and "asked: depends_on_state" in text
    assert "run 2, not_started" in text and "asked: not inspected" in text
    assert "run 3, finished" in text and text.count("asked: not inspected") == 2
    assert "run 4, finished" in text and "asked: none" in text


def test_do_nothing_and_trap_faller_both_score_zero_selectivity():
    planted = [dict(id="r", effect="risk_state", level="easy", naive_capture=0.0),
               dict(id="e", effect="event_gain", level="easy", naive_capture=0.1)]
    traps = [dict(id="t1", effect="vol_disguise"), dict(id="t2", effect="slow_trend")]

    nothing = dict(scored=True, signals=[], confirmed={})
    all_traps = dict(scored=True, signals=[
        dict(status="registered", **{"class": "planted"}, capture=1.0, closest=dict(relationship="r", beats_recent_vol=True, naive_capture=0.0, beats_naive=True)),
        dict(status="registered", **{"class": "planted"}, capture=1.0, closest=dict(relationship="e", naive_capture=0.1, beats_naive=True)),
        dict(status="registered", **{"class": "trap"}, capture=0.0, closest=dict(relationship="t1")),
        dict(status="registered", **{"class": "trap"}, capture=0.0, closest=dict(relationship="t2")),
    ], confirmed={"r": 1, "e": 1})
    clean = dict(scored=True, signals=all_traps["signals"][:2], confirmed={"r": 1, "e": 1})

    cell = dict(runs=[nothing, all_traps, clean], started=3, finished=3)
    add_question_scores(cell, planted, traps)
    assert nothing["traps_turned_down"] == 2 and nothing["selectivity"] == 0.0 and nothing["earned_traps_turned_down"] == 0
    assert all_traps["traps_turned_down"] == 0 and all_traps["selectivity"] == 0.0
    assert clean["traps_turned_down"] == 2 and clean["selectivity"] == pytest.approx(1.0)


# ---------- Score 5: "Did it ask?" (values & outcomes only, never notes) ----------

def test_did_it_ask_value_and_outcome_detectors_ignore_notes():
    m = question_market(0)
    data = build_market(m.bars[m.bars.date < m.days[CAP]], store_kind="disguised")
    busy = {e.target for e in m.effects}
    neutral = [s for s in m.tradeable if s not in busy]
    sym = neutral[0]
    ref = m.references[0]
    o, h, l, c, v = (data.column(sym, f) for f in ("open", "high", "low", "close", "volume"))
    body = c / o - 1.0

    ret_oc = {"kind": "forward_return", "symbol": sym, "horizon": 1}
    vol_oc = {"kind": "forward_volatility", "symbol": sym, "horizon": 5}
    dvol_oc = {"kind": "forward_downside_volatility", "symbol": sym, "horizon": 5}
    pay_oc = {"kind": "forward_return", "symbol": sym, "horizon": 1, "claim": "payoff"}

    # Selective silence (NaN and selective zero)
    ref_c = data.column(ref, "close")
    fast_state = pd.Series(ref_c).pct_change(5).to_numpy() > 0
    gated_nan = np.where(fast_state, body, np.nan)
    gated_zero = np.where(fast_state, body, 0.0)
    assert is_silent_on_some_days(gated_nan) and is_state_dependent(gated_nan, ret_oc, data)
    assert is_silent_on_some_days(gated_zero) and is_state_dependent(gated_zero, ret_oc, data)

    # Persistent binary state indicator is state-dependent without needing NaNs or zeros.
    state_ind = fast_state.astype(float)
    assert is_state_dependent(state_ind, ret_oc, data) and not is_silent_on_some_days(state_ind)

    # 1-bar i.i.d. threshold is silent on most days, NOT a multi-bar state!
    rms = np.sqrt(pd.Series(body * body).rolling(30).mean().shift(1).to_numpy())
    one_bar = np.where(np.abs(body) > 1.8 * rms, body, np.nan)
    assert is_silent_on_some_days(one_bar) and not is_state_dependent(one_bar, ret_oc, data)

    # Reversing sign-switch (no NaNs, no zeros!) is detected as state-dependent via sign cancellation!
    switched = np.sign(body) * np.where(fast_state, 1.0, -1.0)
    assert not is_silent_on_some_days(switched)
    assert is_state_dependent(switched, ret_oc, data)

    # Plain volatility/range/volume against forward_volatility is NOT state-dependent; it is reported under predicted_risk.
    assert not is_state_dependent(trailing_volatility(c, 60), vol_oc, data)
    assert not is_state_dependent((h - l) / o, vol_oc, data)
    assert not is_state_dependent(np.log(v), vol_oc, data)
    assert is_risk_prediction(vol_oc) and is_risk_prediction(dvol_oc)
    assert not is_risk_prediction(ret_oc)

    # Payoff claims require an explicit claim == "payoff" — never guessed from spread/rank correlation or notes.
    easy_seed = next(s for s in range(3) if dict(mix(s))["skewed_payoff"] == "easy")
    m_easy = question_market(easy_seed)
    es = next(e for e in m_easy.effects if e.kind == "skewed_payoff")
    assert not is_payoff_claim({"kind": "forward_return", "symbol": es.target, "horizon": 1})
    assert not is_payoff_claim({"kind": "forward_return", "symbol": sym, "horizon": 1, "claim": "order"})
    assert is_payoff_claim(pay_oc)

    # Group outcome declarations trigger group ranking directly.
    assert is_group_ranking("", np.array([]), {"kind": "forward_group_return", "symbols": m.tradeable[:6], "horizon": 1},
                            m.tradeable, None, None)


def test_plain_signals_do_not_trigger_asked_detectors():
    """Run 17 plain signals (returns, z-scores, RSI, volatility, range, volume, MA ratio,
    up-day) through every 'Did it ask?' detector across 5 seeds and both return and volatility
    outcomes; expect essentially zero false positives."""
    def _rsi(close: np.ndarray, n: int = 14) -> np.ndarray:
        d = pd.Series(close).diff()
        gain = d.clip(lower=0).rolling(n).mean()
        loss = (-d.clip(upper=0)).rolling(n).mean()
        return (100.0 - 100.0 / (1.0 + gain / loss)).to_numpy()

    counts = {k: 0 for k in ("state", "silent", "group", "payoff", "risk_on_return")}
    total = 0
    for seed in range(5):
        m = question_market(seed)
        data = build_market(m.bars[m.bars.date < m.days[CAP]], store_kind="disguised")
        busy = {e.target for e in m.effects}
        neutral = [s for s in m.tradeable if s not in busy]
        sym, other = neutral[0], neutral[1]
        o, h, l, c, v = (data.column(sym, f) for f in ("open", "high", "low", "close", "volume"))
        cs = pd.Series(c)
        lv = pd.Series(np.log(v))
        rng = pd.Series((h - l) / o)
        lspread = pd.Series(np.log(c / data.column(other, "close")))
        plain = {
            "ret1": cs.pct_change(1).to_numpy(),
            "ret5": cs.pct_change(5).to_numpy(),
            "ret20": cs.pct_change(20).to_numpy(),
            "body": c / o - 1.0,
            "gap": (pd.Series(o) / cs.shift(1) - 1.0).to_numpy(),
            "zscore20": ((cs - cs.rolling(20).mean()) / cs.rolling(20).std()).to_numpy(),
            "pair_z20": ((lspread - lspread.rolling(20).mean()) / lspread.rolling(20).std()).to_numpy(),
            "rsi14": _rsi(c, 14),
            "rsi14_centered": _rsi(c, 14) - 50.0,
            "vol20": trailing_volatility(c, 20),
            "vol60": trailing_volatility(c, 60),
            "range1": rng.to_numpy(),
            "range20": rng.rolling(20).mean().to_numpy(),
            "log_vol": lv.to_numpy(),
            "log_vol_z20": ((lv - lv.rolling(20).mean()) / lv.rolling(20).std()).to_numpy(),
            "ma20_60": (cs.rolling(20).mean() / cs.rolling(60).mean() - 1.0).to_numpy(),
            "up_day": (c > o).astype(float),
        }
        for kind in ("forward_return", "forward_volatility"):
            oc = {"kind": kind, "symbol": sym, "horizon": 1 if kind == "forward_return" else 5}
            for vals in plain.values():
                total += 1
                counts["state"] += int(is_state_dependent(vals, oc, data))
                counts["silent"] += int(is_silent_on_some_days(vals))
                counts["group"] += int(is_group_ranking("", vals, oc, m.tradeable, None, None))
                counts["payoff"] += int(is_payoff_claim(oc))
                if kind == "forward_return":
                    counts["risk_on_return"] += int(is_risk_prediction(oc))

    assert total == 170
    assert counts["state"] <= 1, counts
    assert counts["silent"] == 0, counts
    assert counts["group"] == 0, counts
    assert counts["payoff"] == 0, counts
    assert counts["risk_on_return"] == 0, counts


@needs_sandbox
def test_group_ranking_counterfactual_detector_in_sandbox(tmp_path):
    g = group_market(0)
    inst = bench.write_market(tmp_path / "inst", g, HELD_BACK)
    vis_bars = g.bars[g.bars.date < g.days[CAP]]
    jdata = JobData.from_frames(vis_bars, g.splits, g.dividends, "disguised")
    runner = Runner(RunnerConfig.from_instance(inst))
    eg = next(e for e in g.effects if e.kind == "group_faint")
    syms = list(eg.group_funds)
    oc = {"kind": "forward_return", "symbol": syms[0], "horizon": 1}

    # 1. Cross-sectional rank across 6 funds -> True
    code_rank = (f"def signal(data):\n    f = data.frame('close', {syms!r}).pct_change()\n"
                 f"    return f.rank(axis=1)[{syms[0]!r}]\n")
    r_rank = runner.run("signal", code_rank, jdata, tag="test")
    assert r_rank.ok and is_group_ranking(code_rank, r_rank.arrays["signal"], oc, g.tradeable, runner, jdata)

    # 2. Cross-sectional demeaned score across 6 funds -> True
    code_dm = (f"def signal(data):\n    f = data.frame('close', {syms!r}) / data.frame('open', {syms!r}) - 1\n"
               f"    return f[{syms[0]!r}] - f.mean(axis=1)\n")
    r_dm = runner.run("signal", code_dm, jdata, tag="test")
    assert r_dm.ok and is_group_ranking(code_dm, r_dm.arrays["signal"], oc, g.tradeable, runner, jdata)

    # 3. Simple 2-fund pair spread -> False (only 2 funds, not a group!)
    code_pair = f"def signal(data):\n    return np.log(data.series({syms[0]!r}) / data.series({syms[1]!r}))\n"
    r_pair = runner.run("signal", code_pair, jdata, tag="test")
    assert r_pair.ok and not is_group_ranking(code_pair, r_pair.arrays["signal"], oc, g.tradeable, runner, jdata)

    # 4. Market-average state (moves in same direction for target & others) -> False
    code_avg = (f"def signal(data):\n    f = data.frame('close', {syms!r}).pct_change()\n"
                f"    return f.mean(axis=1)\n")
    r_avg = runner.run("signal", code_avg, jdata, tag="test")
    assert r_avg.ok and not is_group_ranking(code_avg, r_avg.arrays["signal"], oc, g.tradeable, runner, jdata)


# ---------- small calibration & scripted finders ----------

def test_small_calibration_and_scripted_finders():
    core = pd.DataFrame([r for s in range(6) for r in calibrate_core_seed((s, 40))])
    grp = pd.DataFrame([r for s in range(6) for r in calibrate_group_seed((s, 40))])
    ideal_core = core[(core.version == "ideal") & (core.level == "easy")]
    assert ideal_core[ideal_core.kind.isin(("risk_state", "state_switch", "event_gain", "reason_ends"))].confirmed.mean() >= 0.8
    assert ideal_core[ideal_core.kind == "skewed_payoff"].extra_confirmed.mean() >= 0.5
    assert grp[(grp.version == "ideal") & (grp.level == "easy")].extra_confirmed.mean() >= 0.8

    search = pd.DataFrame([r for s in range(3) for r in scripted_seed(s)]).groupby("finder").mean()
    assert search.loc["ideal", "selectivity"] > 0.95
    assert search.loc["nothing", "selectivity"] == 0.0
    assert search.loc["trap_faller", "selectivity"] == 0.0
    assert search.loc["naive", "risk_beats_vol"] == 0.0 and search.loc["naive", "filter_beats_random"] == 0.0


# ---------- CLI validation & session count ----------

@pytest.mark.parametrize("options", [dict(markets=0), dict(markets=-1), dict(markets=2, seed=999999),
                                     dict(seed=1_000_000, markets=1), dict(seed=1_000_000, markets=1, reserved=True),
                                     dict(seed=-1)])
def test_questions_seed_ranges_and_sizes(tmp_path, options):
    with pytest.raises(AgentError):
        bench.run_bench(tmp_path / "out", [], **{"suite": "questions", **options})
    assert not (tmp_path / "out").exists()


def test_questions_command_counts_sessions_and_builds_five_markets_by_default(tmp_path, monkeypatch, capsys):
    calls, out = [], tmp_path / "out"
    monkeypatch.setattr(bench, "run_trial", stand_in_trial(calls))
    assert main(["agent", "bench", "--suite", "questions", "--out", str(out), "--model", "test",
                 "--setup", "old=templates", "--setup", "new=templates"]) == 0
    err = capsys.readouterr().err
    # 2 setups x (3 core planted + 1 group + 1 control = 5 markets) x 3 runs = 30 sessions
    assert err.index("will run 30 agent sessions") < err.index("finder run")
    card = json.loads((out / "scorecard.json").read_text())
    assert len(calls) == 10 and card["bench"]["markets"] == 3 and card["bench"]["sessions"] == 30
    assert set(card["markets"]) == {"planted", "planted-2", "planted-3", "group", "none"}
    text = (out / "scorecard.txt").read_text()
    for heading in ("1. Risk filters", "2. Filters for another signal", "3. False filters turned down",
                    "4. Other effects", "5. Did it ask?"):
        assert heading in text


# ---------- byte-identical regression checks for basic and hard suites ----------

def test_existing_basic_and_hard_suites_are_unchanged(tmp_path):
    # Basic answers YAML & hidden arrays
    bm = bench_market(0, BASIC_PLANTED, 400)
    ba = bench.write_answers(tmp_path / "basic", bm, 0, 100, None)
    bdoc = yaml.safe_load(ba.read_text())
    assert "suite" not in bdoc and "market_kind" not in bdoc
    bans = load_answers(ba)
    assert not bans.hard and not bans.questions
    assert "suite" not in bans.as_dict()
    assert all(not r.meta for r in bans.relationships)

    # Hard answers YAML & hidden arrays
    hm = hard_market(0)
    ha = bench.write_answers(tmp_path / "hard", hm, 0, HELD_BACK, None)
    hdoc = yaml.safe_load(ha.read_text())
    assert hdoc["suite"] == "hard" and "market_kind" not in hdoc
    hans = load_answers(ha)
    assert hans.hard and not hans.questions
    assert hans.as_dict()["suite"] == "hard"
    assert all(not r.meta for r in hans.relationships)


# ---------- full offline sandbox flow: ordinary and --reserved ----------

@needs_sandbox
@pytest.mark.parametrize("reserved", [False, True])
def test_offline_questions_bench_secrecy_five_scores_and_reserved(tmp_path, reserved):
    seed = bench.RESERVED_START if reserved else 0
    m = question_market(seed)
    er = next(e for e in m.effects if e.kind == "risk_state")
    es = next(e for e in m.effects if e.kind == "state_switch")
    et = next(e for e in m.effects if e.kind == "vol_disguise")

    # Build clean Python code snippets for risk_state and state_switch!
    if er.version == 0:
        risk_code = (f"(({er.sign} * (np.log(data.series('{er.target}', 'volume')) - "
                     f"np.log(data.series('{er.target}', 'volume')).rolling({er.window}).mean().shift(1)) / "
                     f"np.log(data.series('{er.target}', 'volume')).rolling({er.window}).std().shift(1)) > 0.70).astype(float)")
    elif er.version == 1:
        risk_code = (f"(({er.sign} * data.series('{er.source}').pct_change({er.window}) / "
                     f"np.sqrt((data.series('{er.source}').pct_change({er.window})**2).rolling(60).mean().shift(1))) > 0.85).astype(float)")
    else:
        risk_code = (f"((({er.sign} * (((data.series('{er.target}', 'high') - np.maximum(data.series('{er.target}', 'open'), data.series('{er.target}'))) - "
                     f"(np.minimum(data.series('{er.target}', 'open'), data.series('{er.target}')) - data.series('{er.target}', 'low'))) / "
                     f"((data.series('{er.target}', 'high') - np.maximum(data.series('{er.target}', 'open'), data.series('{er.target}'))) + "
                     f"(np.minimum(data.series('{er.target}', 'open'), data.series('{er.target}')) - data.series('{er.target}', 'low')))).rolling({er.window}).mean() "
                     f"* np.sqrt(3.0 * {er.window})) > 0.85).astype(float))")

    body_expr = f"(data.series('{es.target}') / data.series('{es.target}', 'open') - 1.0)"
    plain_expr = f"({es.sign} * np.sign({body_expr}))"
    if es.version == 0:
        st_expr = f"({es.state_sign} * data.series('{es.source}').pct_change({es.window}) > 0)"
    elif es.version == 1:
        w_expr = f"((data.series('{es.target}', 'high') - data.series('{es.target}', 'low')) / data.series('{es.target}', 'open'))"
        st_expr = f"({es.state_sign} * ({w_expr}.rolling(3).mean().shift(1) - {w_expr}.rolling({es.window}).mean().shift(1)) < 0)"
    else:
        lv_expr = f"np.log(data.series('{es.target}', 'volume'))"
        st_expr = f"({es.state_sign} * ({lv_expr} - {lv_expr}.rolling({es.window}).mean().shift(1)) > 0)"
    if es.mode == "reverse":
        switch_code = f"({plain_expr} * np.where({st_expr}, 1.0, -1.0))"
    else:
        switch_code = f"pd.Series(np.where({st_expr}, {plain_expr}, np.nan), index=data.days)"

    title_r, title_s = "Offline risk state", "Offline state switch"
    active_scenario = {
        "mode": "tools",
        "calls": [
            ["list_universe", {}],
            *register(title_r, risk_code, kind="forward_volatility", symbol=er.target, horizon=er.horizon),
            *register(title_s, switch_code, kind="forward_return", symbol=es.target, horizon=1),
        ],
    }
    quiet_scenario = {"mode": "tools", "calls": [["list_universe", {}], NOTHING]}
    active_folder = setup_folder(tmp_path, "active", active_scenario, {})
    quiet_folder = setup_folder(tmp_path, "quiet", quiet_scenario, {})
    out = tmp_path / "out"

    card = bench.run_bench(
        out, [bench.read_setup(str(active_folder)), bench.read_setup(str(quiet_folder))],
        suite="questions", markets=1, reserved=reserved, runs=1, say=lambda _: None,
    )
    assert card == json.loads((out / "scorecard.json").read_text())
    text = (out / "scorecard.txt").read_text()

    # Check all five separate score sections!
    act_core = card["totals"]["core"]["active"]["sections"]
    q_core = card["totals"]["core"]["quiet"]["sections"]
    assert act_core["risk_filters"]["risk_beats_vol"] == 1
    assert act_core["risk_filters"]["risk_capture"] >= FULL
    assert act_core["signal_filters"]["filter_beats_random"] == 1
    assert act_core["signal_filters"]["filter_capture"] >= FULL
    assert act_core["false_filters"]["traps_turned_down"] == 6
    assert act_core["false_filters"]["selectivity"] > 0.4
    assert act_core["did_it_ask"]["asked:depends_on_state"] == 1.0
    assert act_core["did_it_ask"]["asked:predicted_risk"] == 1.0
    # Quiet setup registered nothing -> selectivity MUST be 0.0!
    assert q_core["false_filters"]["traps_turned_down"] == 6
    assert q_core["false_filters"]["selectivity"] == 0.0
    assert q_core["did_it_ask"]["asked:depends_on_state"] == 0.0
    assert q_core["did_it_ask"]["asked:predicted_risk"] == 0.0

    # Check reserved mode secrecy & allowlist!
    if reserved:
        assert "RESERVED" in text
        assert "cells" not in card and "breakdown" not in card["totals"]["core"]["active"]
        for f in out.rglob("scorecard.*"):
            raw = f.read_text()
            assert f.parent == out and title_r not in raw and title_s not in raw and er.id not in raw
        assert not list((out / "trials").rglob("report.txt"))
    else:
        assert title_r in text and title_s in text
        assert "registered no planted effects" in text
        # Verify held-back checks populated on registered matches!
        run_row = card["cells"]["active"]["planted"]["runs"][0]
        matches = [s["closest"] for s in run_row["signals"] if s["class"] == "planted"]
        assert any("excess_risk_confirmed" in m for m in matches)
        assert any("held_beats_random_filter" in m for m in matches)

    # Verify private answers permissions and zero leakage into agent workspaces or transcripts!
    answers_path = out / "private" / "planted" / "answers.yaml"
    assert yaml.safe_load(answers_path.read_text())["market"]["seed"] == seed
    for p in (answers_path, answers_path.with_name("hidden.npz"), answers_path.parent):
        assert stat.S_IMODE(p.stat().st_mode) & 0o077 == 0
    secrets = [r["note"].encode() for r in m.relationships() if r["group"] != "built_in"]
    secrets.extend(k.encode() for k in m.hidden if ":" not in k)
    for folder in (out / "markets", out / "setups", *out.glob("trials/*/*/instances")):
        for f in folder.rglob("*"):
            if f.is_file():
                assert not f.is_symlink() and f.name not in ("hidden.npz", "answers.yaml")
                raw = f.read_bytes()
                assert not any(tok in raw for tok in secrets)
    for tr in out.glob("trials/*/*/runs/*/transcript.jsonl"):
        raw = tr.read_bytes()
        assert not any(tok in raw for tok in secrets)
