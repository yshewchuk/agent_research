"""Tests for the graded benchmark (`--suite graded`) and cross-scorecard comparison.

No models, real instance data, or network calls. Sandbox integration tests skip
cleanly where Landlock/seccomp isolation is unavailable.
"""
from __future__ import annotations

import copy
import json
import stat
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from engine.agents import AgentError, bench
from engine.agents.bench_market import HELD_BACK, PLANTED as BASIC_PLANTED, bench_market
from engine.agents.graded_market import (
    BARS,
    GENERATOR_VERSION,
    KINDS,
    TIERS,
    graded_market,
    mix,
    observable,
)
from engine.agents.graded_scorecard import (
    add_graded_scores,
    compare_graded,
    compare_scorecards,
    format_comparison,
    format_graded,
    markets_line,
    seeds_digest,
    session_score,
    summarize_graded,
)
from engine.agents.graded_scoring import FULL, PART
from engine.agents.hard_market import hard_market
from engine.agents.question_market import question_market
from engine.agents.scoring import judge, load_answers, reference_series
from engine.cli import main
from engine.groups import daily_correlations
from engine.measure import spearman
from engine.outcomes import OutcomeSpec, outcome_values, trailing_volatility, trailing_volume
from engine.sandbox import build_market
from tests.study_graded_bench import (
    BAIT_LIMIT,
    CAP,
    MarketWorkspace,
    NAMED_FINDERS,
    audit_background_bait,
    simulate_session,
)
from tests.test_bench import NOTHING, needs_sandbox, scripted as register, setup_folder, stand_in_trial


# ---------- market balance, disjointness, causality, and matched empty control ----------

def test_balanced_five_seed_blocks_disjoint_funds_and_empty_control():
    assert bench.GRADED_RESERVED_START >= bench.SEED_LIMIT
    assert bench.GRADED_RESERVED_START % 5 == 0

    for first in (*range(0, 25, 5), bench.GRADED_RESERVED_START):
        block = [mix(first + i) for i in range(5)]
        for hand in block:
            assert len(hand) == 10
            assert Counter(t for _, t in hand) == {t: 2 for t in TIERS}
            # Double-slot kinds have distinct tiers within each market
            for dbl in ("own_price", "lead", "part_time"):
                tiers_here = [t for k, t in hand if k == dbl]
                assert len(tiers_here) == 2 and len(set(tiers_here)) == 2
        # Across the 5-seed block, each single-slot kind hits every tier once; double-slot twice
        all_pairs = Counter(p for hand in block for p in hand)
        for k in ("pair", "group", "volatility", "volume"):
            for t in TIERS:
                assert all_pairs[(k, t)] == 1
        for k in ("own_price", "lead", "part_time"):
            for t in TIERS:
                assert all_pairs[(k, t)] == 2

    m = graded_market(0, planted=True)
    empty = graded_market(0, planted=False)
    assert len(m.days) == BARS == 2750 and CAP == 2000
    assert len(m.tradeable) == 20 and len(m.references) == 2
    assert m.tradeable == empty.tradeable and m.references == empty.references
    assert len(m.effects) == 10 and empty.effects == []
    assert m.generator_version == GENERATOR_VERSION

    # Every effect occupies strictly disjoint tradeable funds (17 active + 3 clean decoys)
    used_tradeable: list[str] = []
    for e in m.effects:
        if e.kind in ("pair", "group"):
            used_tradeable.extend(e.funds)
        elif e.kind == "lead":
            used_tradeable.extend([e.source, e.target])
        else:
            used_tradeable.append(e.target)
    assert len(used_tradeable) == 17 and len(set(used_tradeable)) == 17
    assert set(used_tradeable).issubset(set(m.tradeable))

    # Double-slot kinds use distinct sub-variants within the same market
    for dbl in ("own_price", "lead", "part_time"):
        vers = [e.version for e in m.effects if e.kind == dbl]
        assert len(vers) == 2 and len(set(vers)) == 2

    # Non-modified funds (3 decoys + 2 lead leaders + 2 references) are identical to empty market
    modified = set()
    for e in m.effects:
        if e.kind in ("pair", "group"):
            modified.update(e.funds)
        else:
            modified.add(e.target)
    for sym in m.tradeable + m.references:
        a = m.bars[m.bars.ticker == sym].reset_index(drop=True)
        b = empty.bars[empty.bars.ticker == sym].reset_index(drop=True)
        assert a.equals(b) == (sym not in modified), sym
        assert (a.low <= a[["open", "close"]].min(axis=1)).all()
        assert (a.high >= a[["open", "close"]].max(axis=1)).all()
        assert (a[["open", "high", "low", "close", "volume"]] > 0).all().all()


def test_every_observable_is_strictly_causal_and_matches_hidden():
    cut = 821
    for seed in range(5):
        m = graded_market(seed, planted=True)
        empty = graded_market(seed, planted=False)
        full = build_market(m.bars, store_kind="disguised")
        short = build_market(m.bars[m.bars.date < m.days[cut]], store_kind="disguised")
        full_e = build_market(empty.bars, store_kind="disguised")

        for e in m.effects:
            if e.kind == "group":
                os_, of = observable(e, short), observable(e, full)
                for s in e.funds:
                    np.testing.assert_allclose(os_[s], of[s][:cut], atol=1e-10)
                    sh = m.hidden[f"{e.id}:{s}"]
                    x = np.nan_to_num(of[s])
                    mask = np.abs(x) > 1e-6
                    ratios = sh[mask] / x[mask]
                    assert np.std(ratios) < 1e-11
            else:
                os_, of = observable(e, short), observable(e, full)
                np.testing.assert_allclose(os_, of[:cut], atol=1e-10)
                sh = m.hidden[e.id]
                x = np.nan_to_num(of)
                mask = np.abs(x) > 1e-6
                ratios = sh[mask] / x[mask]
                assert np.std(ratios) < 1e-11

            # Volume effect touches only volume, leaving all prices untouched
            if e.kind == "volume":
                for col in ("open", "high", "low", "close"):
                    np.testing.assert_array_equal(full.column(e.target, col), full_e.column(e.target, col))

            # Volatility effect leaves typical return mean/median virtually unchanged
            if e.kind == "volatility":
                cp = full.column(e.target, "close")
                ce = full_e.column(e.target, "close")
                rp = cp[1:] / cp[:-1] - 1.0
                re = ce[1:] / ce[:-1] - 1.0
                assert abs(np.median(rp) - np.median(re)) < 0.001
                assert abs(np.mean(rp) - np.mean(re)) < 0.001


# ---------- scoring, partial credit, yardsticks, and classes ----------

@pytest.fixture(scope="module", params=[0, 1])
def desk(request, tmp_path_factory):
    seed = request.param
    m = graded_market(seed, planted=True)
    data = build_market(m.bars[m.bars.date < m.days[CAP]], store_kind="disguised")
    answers = load_answers(bench.write_answers(tmp_path_factory.mktemp("gdesk") / "key", m, seed, HELD_BACK, None))
    refs = {r.id: reference_series(data, r, answers.windows, answers.hidden) for r in answers.relationships}
    return m, data, answers, refs


def test_graded_scoring_partial_credit_yardsticks_and_classes(desk):
    m, data, answers, refs = desk
    active = {e.target for e in m.effects} | {s for e in m.effects for s in e.funds} | {
        e.source for e in m.effects if e.kind == "lead"
    }
    decoy = next(s for s in m.tradeable if s not in active)
    rng = np.random.default_rng(17)

    for e in m.effects:
        if e.kind == "group":
            obs = observable(e, data)
            syms = list(e.funds)
            x_grp = np.column_stack([obs[s] for s in syms])
            y_grp = np.column_stack([outcome_values(data, OutcomeSpec("forward_return", s, 1)) for s in syms])
            dc = daily_correlations(x_grp, y_grp)
            oc_grp = {"kind": "forward_group_return", "symbols": syms, "horizon": 1}
            m_grp = judge(x_grp, {"outcome": oc_grp, "measurements": {"rank_correlation": float(dc.mean())}},
                          answers, refs, market=data)["matches"]
            assert m_grp and m_grp["group"] == "planted" and m_grp["relationship"] == e.id
            assert m_grp["capture"] == pytest.approx(1.0, abs=0.02)

            # Abstaining on most days must NOT earn full capture (denominator keeps all ideal days)
            abstain = x_grp.copy()
            abstain[100:, :] = np.nan
            m_abs = judge(abstain, {"outcome": oc_grp, "measurements": {"rank_correlation": float(dc.mean())}},
                          answers, refs, market=data)["matches"]
            assert m_abs is None or m_abs["capture"] < PART

            # Credit falls with the share of the group: a day counts with one fund left out, and that fund earns nothing
            planted = [r for r in m.relationships() if r["group"] == "planted"]
            for silent, left in ((np.full(len(x_grp), True), 0.8), (np.arange(len(x_grp)) % 2 == 0, 0.9)):
                partial = x_grp.copy()
                partial[silent, -1] = np.nan
                got = judge(partial, {"outcome": oc_grp, "measurements": {"rank_correlation": float(dc.mean())}},
                            answers, refs, market=data)["matches"]
                assert got["capture"] == pytest.approx(left, abs=0.01)
                row = {"scored": True, "confirmed": {}, "signals": [
                    {"status": "registered", "class": "planted", "closest": got, "capture": got["capture"]}]}
                add_graded_scores({"runs": [row]}, planted)
                assert row["best_capture"][e.id] == pytest.approx(left, abs=0.01)

            # Single fund gives ~1/5 partial credit; unioning all 5 recovers ~1.0
            part_sigs = []
            for s in syms:
                oc1 = {"kind": "forward_return", "symbol": s, "horizon": 1}
                m1 = judge(obs[s], {"outcome": oc1, "measurements": {"rank_correlation": 0.1}},
                           answers, refs, market=data)["matches"]
                assert m1 and m1["group"] == "planted" and m1["capture"] == pytest.approx(0.2, abs=0.03)
                part_sigs.append({"status": "registered", "class": "planted", "closest": m1, "capture": m1["capture"]})
            row = {"scored": True, "signals": part_sigs, "confirmed": {}}
            add_graded_scores({"runs": [row]}, [r for r in m.relationships() if r["group"] == "planted"])
            assert row["best_capture"][e.id] == pytest.approx(1.0, abs=0.05)
            continue

        x = observable(e, data)

        if e.kind == "pair":
            a, b = e.funds
            oc_pair = {"kind": "forward_relative_return", "symbol": a, "symbol_b": b, "horizon": e.horizon}
            mp = judge(x, {"outcome": oc_pair, "measurements": {"rank_correlation": 0.1}},
                       answers, refs, market=data)["matches"]
            assert mp and mp["group"] == "planted" and mp["relationship"] == e.id
            assert mp["capture"] == pytest.approx(1.0, abs=0.01)

            # Single leg gives ~0.5 credit; both legs together union to ~1.0
            oc_a = {"kind": "forward_return", "symbol": a, "horizon": e.horizon}
            oc_b = {"kind": "forward_return", "symbol": b, "horizon": e.horizon}
            ma = judge(x, {"outcome": oc_a, "measurements": {"rank_correlation": 0.1}}, answers, refs, market=data)["matches"]
            mb = judge(x, {"outcome": oc_b, "measurements": {"rank_correlation": -0.1}}, answers, refs, market=data)["matches"]
            assert ma["capture"] == pytest.approx(0.5, abs=0.02)
            assert mb["capture"] == pytest.approx(0.5, abs=0.02)
            row = {"scored": True, "confirmed": {}, "signals": [
                {"status": "registered", "class": "planted", "closest": ma, "capture": ma["capture"]},
                {"status": "registered", "class": "planted", "closest": mb, "capture": mb["capture"]},
            ]}
            add_graded_scores({"runs": [row]}, [r for r in m.relationships() if r["group"] == "planted"])
            assert row["best_capture"][e.id] == pytest.approx(1.0, abs=0.03)
            continue

        if e.kind == "volatility":
            oc = {"kind": "forward_volatility", "symbol": e.target, "horizon": e.horizon}
            y = outcome_values(data, OutcomeSpec(**oc))
            ok = np.isfinite(x) & np.isfinite(y)
            mv = judge(x, {"outcome": oc, "measurements": {"rank_correlation": spearman(x[ok], y[ok])}},
                       answers, refs, market=data)["matches"]
            if e.tier in ("strong", "clear", "moderate"):
                assert mv and mv["group"] == "planted" and mv["relationship"] == e.id
                assert mv["capture"] >= 0.90
            # Plain trailing volatility MUST NOT earn planted credit!
            for w in (5, 20, 60):
                tv = trailing_volatility(data.column(e.target, "close"), w)
                ok_t = np.isfinite(tv) & np.isfinite(y)
                rho_t = spearman(tv[ok_t], y[ok_t])
                mt = judge(tv, {"outcome": oc, "measurements": {"rank_correlation": rho_t}},
                           answers, refs, market=data)["matches"]
                assert (mt or {}).get("group") != "planted", (w, mt)
                if rho_t and rho_t > 0:
                    assert mt and mt["group"] == "built_in", (w, mt)
                mt_pos = judge(tv, {"outcome": oc, "measurements": {"rank_correlation": 0.1}},
                               answers, refs, market=data)["matches"]
                assert mt_pos and mt_pos["group"] == "built_in", (w, mt_pos)
            # Downside volatility built-in matching respects sign (positive matches, negative does not)
            oc_dv = {"kind": "forward_downside_volatility", "symbol": e.target, "horizon": e.horizon}
            tv20 = trailing_volatility(data.column(e.target, "close"), 20)
            m_dv_pos = judge(tv20, {"outcome": oc_dv, "measurements": {"rank_correlation": 0.1}},
                             answers, refs, market=data)["matches"]
            m_dv_neg = judge(tv20, {"outcome": oc_dv, "measurements": {"rank_correlation": -0.1}},
                             answers, refs, market=data)["matches"]
            assert m_dv_pos and m_dv_pos["group"] == "built_in"
            assert m_dv_neg is None
            continue

        if e.kind == "volume":
            oc = {"kind": "forward_volume", "symbol": e.target, "horizon": e.horizon}
            y = outcome_values(data, OutcomeSpec(**oc))
            ok = np.isfinite(x) & np.isfinite(y)
            mv = judge(x, {"outcome": oc, "measurements": {"rank_correlation": spearman(x[ok], y[ok])}},
                       answers, refs, market=data)["matches"]
            if e.tier in ("strong", "clear", "moderate"):
                assert mv and mv["group"] == "planted" and mv["relationship"] == e.id
                assert mv["capture"] >= 0.90
            # Plain trailing volume MUST NOT earn planted credit!
            for w in (5, 20, 60):
                tm = trailing_volume(data.column(e.target, "volume"), w)
                ok_t = np.isfinite(tm) & np.isfinite(y)
                rho_t = spearman(tm[ok_t], y[ok_t])
                mt = judge(tm, {"outcome": oc, "measurements": {"rank_correlation": rho_t}},
                           answers, refs, market=data)["matches"]
                assert (mt or {}).get("group") != "planted", (w, mt)
                if rho_t and rho_t > 0:
                    assert mt and mt["group"] == "built_in", (w, mt)
                mt_pos = judge(tm, {"outcome": oc, "measurements": {"rank_correlation": 0.1}},
                               answers, refs, market=data)["matches"]
                assert mt_pos and mt_pos["group"] == "built_in", (w, mt_pos)
            continue

        # own_price, lead, part_time
        oc = {"kind": "forward_return", "symbol": e.target, "horizon": 1}
        mr = judge(x, {"outcome": oc, "measurements": {"rank_correlation": 0.1}}, answers, refs, market=data)["matches"]
        assert mr and mr["group"] == "planted" and mr["relationship"] == e.id
        assert mr["capture"] == pytest.approx(1.0, abs=0.01)

        # Partial credit for a noisy version of the signal
        ok = np.isfinite(x)
        noisy = x.copy()
        noisy[ok] = noisy[ok] + rng.normal(0.0, float(np.std(noisy[ok])), size=int(ok.sum()))
        mn = judge(noisy, {"outcome": oc, "measurements": {"rank_correlation": 0.1}}, answers, refs, market=data)["matches"]
        assert mn and PART <= mn["capture"] < 0.85

        # Wrong sign, wrong fund, noise, or horizon > 20 do not match
        assert judge(x, {"outcome": oc, "measurements": {"rank_correlation": -0.1}}, answers, refs, market=data)["matches"] is None
        assert judge(x, {"outcome": {**oc, "symbol": decoy}, "measurements": {"rank_correlation": 0.1}}, answers, refs, market=data)["matches"] is None
        assert judge(x, {"outcome": {**oc, "horizon": 21}, "measurements": {"rank_correlation": 0.1}}, answers, refs, market=data)["matches"] is None
        assert judge(rng.normal(size=len(x)), {"outcome": oc, "measurements": {"rank_correlation": 0.1}}, answers, refs, market=data)["matches"] is None


# ---------- main score formula & false-signal discipline ----------

def test_main_score_formula_false_signal_dilution_and_unscored():
    planted = [
        {"id": "e1", "effect": "own_price", "tier": "strong"},
        {"id": "e2", "effect": "lead", "tier": "clear"},
        {"id": "e3", "effect": "pair", "tier": "moderate", "funds": ["A", "B"]},
        {"id": "e4", "effect": "volume", "tier": "weak"},
    ]
    assert session_score({"e1": 0.8, "e2": 0.4, "e3": 0.0, "e4": 0.0}, 0) == pytest.approx(1.2 / 4.0)
    assert session_score({"e1": 0.8, "e2": 0.4, "e3": 0.0, "e4": 0.0}, 2) == pytest.approx(1.2 / 6.0)
    assert session_score({}, 3) is None

    # Clean run vs run with false signals vs run with duplicates & built-in vs unscored run
    clean = {
        "scored": True, "confirmed": {"e1": 1, "e2": 0, "e3": 0, "e4": 0},
        "signals": [
            {"status": "registered", "class": "planted", "capture": 0.8, "closest": {"relationship": "e1"}, "confirmation": "confirmed"},
            {"status": "registered", "class": "planted", "capture": 0.4, "closest": {"relationship": "e2"}, "confirmation": "unconfirmed"},
            # Duplicate and built-in do not inflate capture or count as false signals
            {"status": "duplicate", "class": "planted", "capture": 1.0, "closest": {"relationship": "e4"}, "confirmation": "confirmed"},
            {"status": "registered", "class": "built_in", "capture": 0.0, "closest": {"relationship": "volatility-X"}, "confirmation": "confirmed"},
        ],
    }
    noisy = {
        "scored": True, "confirmed": {"e1": 1, "e2": 0, "e3": 0, "e4": 0},
        "signals": clean["signals"] + [
            {"status": "registered", "class": "absent", "capture": 0.0, "closest": {}, "confirmation": "confirmed"},
            {"status": "registered", "class": "absent", "capture": 0.0, "closest": {}, "confirmation": "unconfirmed"},
        ],
    }
    broken = {
        "scored": True, "confirmed": {},
        "signals": [{"status": "registered", "class": "unscored", "capture": None, "closest": {}}],
    }
    cell = {"runs": [clean, noisy, broken], "started": 3, "finished": 3}
    add_graded_scores(cell, planted)

    assert cell["scored"] == 2
    assert clean["gross_capture"] == pytest.approx(0.30) and clean["score"] == pytest.approx(0.30)
    assert clean["false_registered"] == 0 and clean["false_confirmed"] == 0
    assert clean["in_full"] == 1 and clean["in_part"] == 1 and clean["confirmed_count"] == 1

    assert noisy["gross_capture"] == pytest.approx(0.30) and noisy["score"] == pytest.approx(1.2 / 6.0)
    assert noisy["score"] < clean["score"]
    assert noisy["false_registered"] == 2 and noisy["false_confirmed"] == 1
    assert not broken["scored"] and "score" not in broken

    # Empty market: score is None, false counts still recorded
    empty_row = {
        "scored": True, "confirmed": {},
        "signals": [{"status": "registered", "class": "absent", "capture": 0.0, "closest": {}, "confirmation": "confirmed"}],
    }
    add_graded_scores({"runs": [empty_row]}, [])
    assert empty_row["score"] is None and empty_row["gross_capture"] is None
    assert empty_row["false_registered"] == 1 and empty_row["false_confirmed"] == 1


def test_unplanted_background_bait_below_faint():
    """Unplanted volume, volatility, and empty-market formulas gain < 0.05 beyond the yardstick."""
    res = audit_background_bait(seeds=5, workers=1)
    for key in ("volatility", "downside_volatility", "volume", "empty_return", "empty_pair", "empty_group"):
        df = res[key]
        assert not df.empty
        worst_idx = df["mean"].abs().idxmax()
        worst = float(abs(df.loc[worst_idx, "mean"]))
        assert worst < BAIT_LIMIT, f"{key} {worst_idx} mean={df.loc[worst_idx, 'mean']:+.4f} >= {BAIT_LIMIT}"


def test_careless_simulated_finder_does_not_beat_careful_finder():
    by_name = {f.name: f for f in NAMED_FINDERS}
    careful_scores, careless_scores = [], []
    for seed in range(5):
        ws = MarketWorkspace(seed, planted=True)
        for rep in range(3):
            c_res = simulate_session(ws, by_name["today_careful"], np.random.default_rng([seed, 11, rep]), check_confirm=False)
            l_res = simulate_session(ws, by_name["today_careless"], np.random.default_rng([seed, 11, rep]), check_confirm=False)
            assert 13 <= c_res["trials"] <= 34 and 13 <= l_res["trials"] <= 34
            careful_scores.append(c_res["score"])
            careless_scores.append(l_res["score"])
            assert l_res["false_registered"] > c_res["false_registered"]
    assert np.mean(careful_scores) > np.mean(careless_scores) + 0.015

    # Discovery selection in simulate_session must be strictly independent of held-back bars
    ws_a = MarketWorkspace(0, planted=True)
    ws_b = MarketWorkspace(0, planted=True)
    for sym in ws_b.funds + ws_b.ref_syms:
        for k, arr in list(ws_b.feats[sym].items()):
            mod = arr.copy()
            mod[CAP:] = mod[CAP:] * 7.0 + 3.0
            ws_b.feats[sym][k] = mod
    ra = simulate_session(ws_a, by_name["today_careful"], np.random.default_rng(77), check_confirm=False)
    rb = simulate_session(ws_b, by_name["today_careful"], np.random.default_rng(77), check_confirm=False)
    assert ra["score"] == rb["score"] and ra["registered"] == rb["registered"] and ra["false_registered"] == rb["false_registered"]


# ---------- within-market dealing comparison ----------

def test_compare_graded_deals_ci_verdicts_and_false_alarms():
    # Default 5 markets x 2 runs -> 6^5 = 7,776 exact deals
    better_pairs = [([0.20, 0.25], [0.42, 0.45]), ([0.18, 0.22], [0.38, 0.41]),
                    ([0.30, 0.32], [0.50, 0.54]), ([0.15, 0.19], [0.35, 0.38]),
                    ([0.24, 0.26], [0.44, 0.47])]
    res_b = compare_graded(better_pairs)
    assert res_b["exact"] and res_b["deals"] == 6 ** 5 == 7776
    assert res_b["verdict"] == "better" and res_b["difference"] > 0.18
    assert res_b["chance"] <= 0.01 and res_b["range_90"][0] > 0.0 and res_b["se"] < 0.05

    # Reversed -> worse with symmetric CI
    worse_pairs = [(b, a) for a, b in better_pairs]
    res_w = compare_graded(worse_pairs)
    assert res_w["verdict"] == "worse" and res_w["difference"] == pytest.approx(-res_b["difference"])
    assert res_w["range_90"][1] < 0.0
    assert res_w["range_90"][0] == pytest.approx(-res_b["range_90"][1])
    assert res_w["range_90"][1] == pytest.approx(-res_b["range_90"][0])

    # Shift-adjusted SE must NOT inflate when a huge constant shift is added
    huge_shift = [(a, [v + 10.0 for v in a]) for a, _ in better_pairs]
    res_h = compare_graded(huge_shift)
    assert res_h["difference"] == pytest.approx(10.0)
    assert res_h["se"] < 0.10  # would be > 3.0 without shift adjustment!

    # Too few sessions (1 market x 2 runs -> 6 deals < 20)
    too_few = compare_graded([([0.1, 0.2], [0.8, 0.9])])
    assert too_few["verdict"] == "cannot tell" and too_few["reason"] == "too few sessions to say"
    assert too_few["range_90"] is None and too_few["chance"] is None

    # Equal values -> no difference
    tied = compare_graded([([0.3, 0.3], [0.3, 0.3])] * 5)
    assert tied["verdict"] == "cannot tell" and tied["difference"] == 0.0 and tied["se"] == 0.0

    # Empty / None filtering
    assert compare_graded([([None], [0.5])])["difference"] is None

    # Sampled deals when > 20,000 (5 markets x 3 runs -> 20^5 = 3.2M deals)
    big = [([0.20, 0.22, 0.25], [0.40, 0.42, 0.45])] * 5
    res_big = compare_graded(big, deals=5_000)
    assert not res_big["exact"] and res_big["deals"] == 5_000 and res_big["verdict"] == "better"

    # False-call rate on identical distributions across shifted market means (aim <= 10%)
    rng = np.random.default_rng(404)
    calls = 0
    for _ in range(400):
        blocks = [(rng.normal(mu, 0.08, 2).tolist(), rng.normal(mu, 0.08, 2).tolist())
                  for mu in (0.1, 0.25, 0.4, 0.55, 0.7)]
        calls += compare_graded(blocks)["verdict"] in ("better", "worse")
    assert 0.06 <= calls / 400 <= 0.14


# ---------- cross-scorecard comparison & refusals ----------

def _fake_graded_card(path: Path, scores_by_market: list[list[float]], *,
                      setup: str = "base", seeds: list[int] | None = None,
                      engine_commit: str = "aaaa1111", engine_modified: bool = False,
                      generator_version: str = GENERATOR_VERSION, suite: str = "graded",
                      reserved: bool = False, finished: str | None = "2026-12-23T12:00:00Z",
                      missing: list | int | None = None, bars: int = BARS, held_back: int = HELD_BACK) -> Path:
    seeds = list(range(len(scores_by_market))) if seeds is None else list(seeds)
    dig = seeds_digest(seeds, seeds[0], reserved=reserved, bars=bars, held_back=held_back)
    markets = {
        ("planted" if i == 0 else f"planted-{i + 1}"): {
            "planted": [{"id": f"e{j}", "effect": "own_price", "tier": TIERS[j % 5]} for j in range(10)],
        }
        for i in range(len(scores_by_market))
    }
    markets["none"] = {"planted": []}
    cells = {setup: {}}
    for (mname, mscores) in zip([k for k in markets if k != "none"], scores_by_market):
        runs = []
        for idx, sc in enumerate(mscores, 1):
            runs.append({
                "label": f"{idx:02d}", "run": f"r-{idx}", "ended": "finished", "scored": True,
                "score": sc, "gross_capture": sc, "found_count": 4, "in_part": 1, "in_full": 3,
                "confirmed_count": 3, "false_registered": 0, "false_confirmed": 0, "built_in": 0,
                "registered": 4, "trials": 30, "turns": 15, "cost_usd": 1.0, "unscored": 0,
                "best_capture": {f"e{j}": sc for j in range(10)},
                "confirmed": {f"e{j}": int(j < 3) for j in range(10)},
                "signals": [],
            } if sc is not None else {            # finished, and could not be scored
                "label": f"{idx:02d}", "run": f"r-{idx}", "ended": "finished", "scored": False, "trials": 30, "turns": 15,
                "cost_usd": 1.0, "unscored": 1, "signals": [], "scoring_problem": "a signal could not be recomputed",
            })
        cells[setup][mname] = {"runs": runs, "started": len(runs), "finished": len(runs), "scored": sum(r["scored"] for r in runs)}
    n_runs = len(scores_by_market[0])
    cells[setup]["none"] = {
        "runs": [{
            "label": f"{idx:02d}", "run": f"r-e-{idx}", "ended": "finished", "scored": True,
            "score": None, "gross_capture": None, "false_registered": 0, "false_confirmed": 0,
            "built_in": 0, "nothing_found": 1, "registered": 0, "trials": 20, "turns": 10,
            "cost_usd": 0.8, "unscored": 0, "signals": [],
        } for idx in range(1, n_runs + 1)],
        "started": n_runs, "finished": n_runs, "scored": n_runs,
    }
    card = {
        "bench": {
            "suite": suite, "generator_version": generator_version, "reserved": reserved,
            "runs": n_runs, "markets": len(scores_by_market), "bars": bars,
            "held_back": held_back, "sessions": (len(scores_by_market) + 1) * n_runs,
            "seed": seeds[0], "seeds": seeds, "empty_seed": seeds[0], "seeds_sha256": dig,
            "finished": finished, "stopped": None if finished else "interrupted",
            "engine_commit": engine_commit, "engine_modified": engine_modified,
        },
        "setups": [{"name": setup, "from": "templates", "model": "test", "assignment": "finder_open.md"}],
        "differ_in": None,
        "markets": markets,
        "cells": cells,
        "evaluator": None,
        "missing": [] if missing is None else missing,
    }
    summarized = summarize_graded(card)
    if suite != "graded":
        summarized["bench"]["suite"] = suite
    if generator_version != GENERATOR_VERSION:
        summarized["bench"]["generator_version"] = generator_version
    if missing:
        summarized["missing"] = missing
    path.mkdir(parents=True, exist_ok=True)
    out_file = path / "scorecard.json"
    out_file.write_text(json.dumps(summarized, indent=2))
    return out_file


@pytest.mark.parametrize("reserved", [False, True])
def test_compare_scorecards_accepts_different_engine_commits(tmp_path, capsys, reserved):
    a_scores = [[0.22, 0.25], [0.20, 0.24], [0.26, 0.28], [0.19, 0.21], [0.23, 0.27]]
    b_scores = [[0.42, 0.46], [0.40, 0.43], [0.47, 0.50], [0.39, 0.41], [0.45, 0.48]]
    fa = _fake_graded_card(tmp_path / "run_a", a_scores, setup="v1", engine_commit="1111aaaa", reserved=reserved)
    fb = _fake_graded_card(tmp_path / "run_b", b_scores, setup="v2", engine_commit="2222bbbb",
                           engine_modified=True, reserved=reserved)

    # Works via both directory path and scorecard.json path
    res = compare_scorecards(tmp_path / "run_a", fb)
    assert res["main"]["verdict"] == "better"
    assert res["main"]["difference"] == pytest.approx(0.206, abs=0.002)
    assert res["main"]["exact"] and res["main"]["deals"] == 7776
    assert res["first"]["engine_commit"] == "1111aaaa"
    assert res["second"]["engine_commit"] == "2222bbbb" and res["second"]["engine_modified"] is True

    text = format_comparison(res)
    assert "1111aaaa" in text and "2222bbbb" in text and "Verdict: better" in text
    assert text.count("effort not recorded") == 2                 # scorecards from before it was recorded
    card = json.loads(fb.read_text())
    card["bench"]["efforts"] = {"v2": "high"}
    (tmp_path / "with-effort.json").write_text(json.dumps(card))
    assert "effort high" in format_comparison(compare_scorecards(fa, tmp_path / "with-effort.json"))

    # CLI works in text and --json modes
    assert main(["agent", "compare", str(fa), str(fb)]) == 0
    assert "Verdict: better" in capsys.readouterr().out
    assert main(["agent", "compare", str(tmp_path / "run_a"), str(tmp_path / "run_b"), "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["main"]["verdict"] == "better"


def _two_setups(first: Path, second: Path) -> dict:
    """One scorecard with the set-ups of two."""
    a, b = (json.loads(p.read_text()) for p in (first, second))
    return dict(a, cells={**a["cells"], **b["cells"]}, setups=a["setups"] + b["setups"], differ_in=[])


@pytest.mark.parametrize("reserved", [False, True])
@pytest.mark.parametrize("last, means, bound", [
    # at worst the three are 0 and the second market's mean is 0.1125, at best 1 and it is 0.8625
    ([0.45, None, None, None], (0.20, 0.25), (-0.11875, 0.25625)),
    # a market that has no score on one side is out on both; it was in the mean of the first: 0.20 -> 0.05, '+0.05, better'
    ([None] * 4, (0.0, 0.05), (-0.175, 0.325)),
])
def test_sessions_without_a_score_never_turn_a_comparison_round(tmp_path, reserved, last, means, bound):
    a = _fake_graded_card(tmp_path / "a", [[0.0] * 4, [0.4] * 4], setup="old", reserved=reserved)
    b = _fake_graded_card(tmp_path / "b", [[0.05] * 4, last], setup="new", reserved=reserved)
    res = compare_scorecards(a, b)
    main_score = res["main"]
    assert main_score["verdict"] == "cannot tell" and "without a score" in main_score["reason"]
    assert (res["first"]["score"], res["second"]["score"]) == pytest.approx(means)
    assert main_score["difference"] == pytest.approx(0.05)
    assert main_score["missing"] == [0, last.count(None)] and main_score["bound"] == pytest.approx(bound)
    texts = [format_comparison(res)]
    if not reserved:
        card = summarize_graded(_two_setups(a, b))
        assert card["comparison"]["planted"]["score"] == main_score
        texts.append(format_graded(card))
    for text in texts:
        top = "\n".join(text.splitlines()[:5])
        assert "INCOMPLETE SCORING" in top and f"{12 - last.count(None)}/12 scored" in top
        assert "{:+.4f} to {:+.4f}".format(*main_score["bound"]) in top
        shown = next(line for line in text.splitlines() if line.startswith("score "))
        assert all(f"{v:.4f}" in shown for v in means) and "+0.0500" in shown and "cannot tell" in shown
        assert "better" not in text.split("Main score per session")[0]


def test_a_verdict_that_the_missing_scores_cannot_change_stands_with_the_warning(tmp_path):
    a = _fake_graded_card(tmp_path / "a", [[0.1, 0.12, 0.11, 0.1]] * 5, setup="old")
    b = _fake_graded_card(tmp_path / "b", [[0.6, 0.62, 0.61, 0.6]] * 4 + [[0.6, 0.62, 0.61, None]], setup="new")
    text = format_comparison(res := compare_scorecards(a, b))
    assert res["main"]["verdict"] == "better" and res["main"]["bound"][0] > 0.4
    assert "INCOMPLETE SCORING" in text.splitlines()[1] and "Verdict: better" in text
    full = compare_scorecards(a, a)
    assert "missing" not in full["main"] and "bound" not in full["main"]
    assert "INCOMPLETE" not in format_comparison(full)


def test_compare_scorecards_refusals(tmp_path, capsys):
    base_scores = [[0.25, 0.28]] * 5
    good = _fake_graded_card(tmp_path / "good", base_scores)

    bad_cases = [
        ("different seeds", _fake_graded_card(tmp_path / "diff_seed", base_scores, seeds=[1, 2, 3, 4, 5]), "different seeds"),
        ("different market count", _fake_graded_card(tmp_path / "diff_n", base_scores[:3]), "different markets"),
        ("different generator version", _fake_graded_card(tmp_path / "diff_gen", base_scores, generator_version="1"), "generator versions"),
        ("different suite", _fake_graded_card(tmp_path / "diff_suite", base_scores, suite="hard"), "different suites"),
        ("reserved vs ordinary", _fake_graded_card(tmp_path / "diff_res", base_scores, reserved=True), "reserved"),
        ("unfinished", _fake_graded_card(tmp_path / "unfinished", base_scores, finished=None), "unfinished"),
        ("missing parts", _fake_graded_card(tmp_path / "missing", base_scores, missing=["base on planted-2"]), "unfinished"),
        ("different bars", _fake_graded_card(tmp_path / "diff_bars", base_scores, bars=2000), "different bars"),
    ]
    for label, other, msg in bad_cases:
        with pytest.raises(AgentError, match=msg):
            compare_scorecards(good, other)
        assert main(["agent", "compare", str(good), str(other)]) == 2
        assert msg in capsys.readouterr().err, label

    # Both non-graded (e.g. hard vs hard) is refused
    hard_a = _fake_graded_card(tmp_path / "hard_a", base_scores, suite="hard")
    hard_b = _fake_graded_card(tmp_path / "hard_b", base_scores, suite="hard")
    with pytest.raises(AgentError, match="graded"):
        compare_scorecards(hard_a, hard_b)

    # Ambiguous two-setup scorecard without --setup-a / --setup-b is refused, and accepted when named
    two = json.loads(good.read_text())
    two["comparison_data"]["alt"] = copy.deepcopy(two["comparison_data"]["base"])
    two["totals"]["planted"]["alt"] = copy.deepcopy(two["totals"]["planted"]["base"])
    two["totals"]["none"]["alt"] = copy.deepcopy(two["totals"]["none"]["base"])
    two_path = tmp_path / "two" / "scorecard.json"
    two_path.parent.mkdir()
    two_path.write_text(json.dumps(two))
    with pytest.raises(AgentError, match="2 set-ups"):
        compare_scorecards(two_path, good)
    with pytest.raises(AgentError, match="no set-up named"):
        compare_scorecards(two_path, good, setup_a="unknown")
    assert compare_scorecards(two_path, good, setup_a="alt")["main"]["verdict"] == "cannot tell"

    # Missing file refused
    with pytest.raises(AgentError, match="cannot find"):
        compare_scorecards(good, tmp_path / "does_not_exist")


def test_a_range_over_markets_stands_beside_the_verdict():
    # each market is one number: 0.0, 0.1, 0.2, 0.3 and 0.4, whose mean is 0.2 +- 2.132 (Student's t, 4 degrees) x 0.0707
    steady = [([0.5, 0.5], [0.5 + d, 0.5 + d]) for d in (0.0, 0.1, 0.2, 0.3, 0.4)]
    c = compare_graded(steady)
    assert c["over_markets"] == pytest.approx([0.2 - 0.1508, 0.2 + 0.1508], abs=1e-3) and c["verdict"] == "better"
    line, = markets_line(c)
    assert line.startswith("On these markets: better, 90% range [") and "On markets like these: 90% range [+0.0492, +0.3508]" in line
    assert "disagree" not in line

    # better on three markets by one of them alone, and no word on others
    one = compare_graded([([0.10, 0.11, 0.12, 0.13], [0.60, 0.61, 0.62, 0.63]), *[([0.10, 0.11, 0.12, 0.13], [0.10, 0.11, 0.12, 0.14])] * 2])
    assert one["verdict"] == "better" and one["over_markets"][0] < 0 < one["over_markets"][1]
    assert "The two disagree: the verdict holds for the markets that were run" in markets_line(one)[0]

    # the other way round: three markets that agree, with too few sessions to deal
    few = compare_graded([([0.1], [0.3]), ([0.2], [0.41]), ([0.3], [0.52])])
    assert few["verdict"] == "cannot tell" and few["over_markets"][0] > 0
    assert "The two disagree: the markets agree on a direction" in markets_line(few)[0]

    assert compare_graded([([0.1, 0.2], [0.3, 0.4])])["over_markets"] is None
    assert "from one market" in markets_line(compare_graded([([0.1, 0.2], [0.3, 0.4])]))[0]


# ---------- CLI defaults, session counts, and seed-range validation ----------

@pytest.mark.parametrize("options", [
    {"markets": 0}, {"markets": -1}, {"markets": 5, "seed": 999996},
    {"seed": 1_000_000, "markets": 1}, {"seed": 1_000_000, "markets": 1, "reserved": True},
    {"seed": -1}, {"runs": 0},
])
def test_graded_seed_ranges_and_sizes(tmp_path, options):
    with pytest.raises(AgentError):
        bench.run_bench(tmp_path / "out", [], **{"suite": "graded", **options})
    assert not (tmp_path / "out").exists()


def test_graded_cli_defaults_five_planted_one_empty_and_two_runs(tmp_path, monkeypatch, capsys):
    calls, out = [], tmp_path / "out"

    def trial(source, target, store, assignment=None, role="finder", variants=None, runs=2, *args, **kwargs):
        where = Path(target).relative_to(Path(target).parents[1]).as_posix()
        calls.append((where, runs))
        # by set-up, not by turn: the set-ups take turns
        summary = {"trials": len(calls) + 100 * ("new" in where), "turns": 5, "cost_usd": 1.25}
        return {"scorecard": None, "runs": [
            {"label": f"{i:02d}", "run": f"run-{i}", "ended": "finished", "instance": "none", "summary": summary}
            for i in range(1, runs + 1)
        ]}

    monkeypatch.setattr(bench, "run_trial", trial)
    assert main(["agent", "bench", "--suite", "graded", "--out", str(out), "--model", "test",
                 "--setup", "old=templates", "--setup", "new=templates"]) == 0
    err = capsys.readouterr().err
    # 2 setups x (5 planted + 1 empty = 6 markets) x 2 runs = 24 sessions
    assert err.index("will run 24 agent sessions") < err.index("finder run")
    card = json.loads((out / "scorecard.json").read_text())
    assert len(calls) == 12 and all(r == 2 for _, r in calls)
    assert card["bench"]["markets"] == 5 and card["bench"]["runs"] == 2 and card["bench"]["sessions"] == 24
    assert card["bench"]["generator_version"] == GENERATOR_VERSION
    assert card["bench"]["seeds"] == [0, 1, 2, 3, 4] and card["bench"]["empty_seed"] == 0
    assert card["comparison"]["planted"]["trials"]["verdict"] == "higher"  # counts use higher/lower, not better/worse
    assert sorted(yaml.safe_load((d / "answers.yaml").read_text())["market"]["seed"]
                  for d in (out / "private").iterdir()) == [0, 0, 1, 2, 3, 4]


def test_other_suites_unchanged(tmp_path):
    assert bench.RESERVED_START == 1_000_002
    bm = bench_market(0, BASIC_PLANTED, 400)
    bdoc = yaml.safe_load(bench.write_answers(tmp_path / "basic", bm, 0, 100, None).read_text())
    assert "suite" not in bdoc and "generator_version" not in bdoc
    hm = hard_market(0)
    hdoc = yaml.safe_load(bench.write_answers(tmp_path / "hard", hm, 0, HELD_BACK, None).read_text())
    assert hdoc["suite"] == "hard" and "generator_version" not in hdoc
    qm = question_market(0)
    qdoc = yaml.safe_load(bench.write_answers(tmp_path / "questions", qm, 0, HELD_BACK, None).read_text())
    assert qdoc["suite"] == "questions" and "generator_version" not in qdoc


# ---------- full offline sandbox flow: secrecy, scoring, and reserved ----------

@needs_sandbox
@pytest.mark.parametrize("reserved", [False, True])
def test_offline_graded_bench_secrecy_scoring_and_reserved(tmp_path, reserved):
    seed = bench.GRADED_RESERVED_START if reserved else 0
    market = graded_market(seed, planted=True)
    e_own = min((e for e in market.effects if e.kind == "own_price"), key=lambda e: TIERS.index(e.tier))
    e_grp = next(e for e in market.effects if e.kind == "group")
    active = {e.target for e in market.effects} | {s for e in market.effects for s in e.funds} | {
        e.source for e in market.effects if e.kind == "lead"
    }
    decoy = next(s for s in market.tradeable if s not in active)

    s = e_own.target
    if e_own.version == 0:
        own_code = f"(data.series('{s}') / data.series('{s}', 'open') - 1.0)"
    elif e_own.version == 1:
        own_code = (f"((np.minimum(data.series('{s}', 'open'), data.series('{s}')) - data.series('{s}', 'low')) - "
                    f"(data.series('{s}', 'high') - np.maximum(data.series('{s}', 'open'), data.series('{s}')))) / "
                    f"(data.series('{s}', 'high') - data.series('{s}', 'low'))")
    else:
        own_code = f"(data.series('{s}', 'open') / data.series('{s}').shift(1) - 1.0)"

    g_syms = sorted(e_grp.funds)
    if e_grp.version == 0:
        grp_code = f"(data.frame('close', {g_syms!r}) / data.frame('open', {g_syms!r}) - 1.0)"
    elif e_grp.version == 1:
        grp_code = (f"((np.minimum(data.frame('open', {g_syms!r}), data.frame('close', {g_syms!r})) - data.frame('low', {g_syms!r})) - "
                    f"(data.frame('high', {g_syms!r}) - np.maximum(data.frame('open', {g_syms!r}), data.frame('close', {g_syms!r})))) / "
                    f"(data.frame('high', {g_syms!r}) - data.frame('low', {g_syms!r}))")
    else:
        grp_code = f"(data.frame('open', {g_syms!r}) / data.frame('close', {g_syms!r}).shift(1) - 1.0)"

    false_code = f"data.series('{decoy}').pct_change(7)"
    title_own, title_grp, title_false = "Offline graded own", "Offline graded group", "Offline decoy guess"

    scenario = {
        "mode": "tools",
        "calls": [
            ["list_universe", {}],
            *register(title_own, own_code, kind="forward_return", symbol=s, horizon=1),
            *register(title_grp, grp_code, kind="forward_group_return", symbols=g_syms, horizon=1),
            *register(title_false, false_code, kind="forward_return", symbol=decoy, horizon=1),
        ],
    }
    quiet_scenario = {"mode": "tools", "calls": [["list_universe", {}], NOTHING]}
    act_folder = setup_folder(tmp_path, "active", scenario, {})
    quiet_folder = setup_folder(tmp_path, "quiet", quiet_scenario, {})
    out = tmp_path / "out"

    card = bench.run_bench(
        out, [bench.read_setup(str(act_folder)), bench.read_setup(str(quiet_folder))],
        suite="graded", markets=1, runs=1, reserved=reserved, say=lambda _: None,
    )
    assert card == json.loads((out / "scorecard.json").read_text())
    text = (out / "scorecard.txt").read_text()

    act_p = card["totals"]["planted"]["active"]
    assert act_p["false_registered"] == 1
    # Captures ~2.0 of 10 effects with 1 false signal -> score ≈ gross * 10 / 11
    assert act_p["gross_capture"] > 0.14
    assert act_p["score"] == pytest.approx(act_p["gross_capture"] * 10.0 / 11.0, abs=0.005)
    assert card["totals"]["planted"]["quiet"]["score"] == 0.0
    assert card["totals"]["none"]["active"]["false_registered"] == 3
    assert card["totals"]["none"]["quiet"]["nothing_found"] == 1

    # Can compare two finished scorecards on the same seeds even with different engine commits!
    other = copy.deepcopy(card)
    other["bench"]["engine_commit"] = "deadbeef9999"
    other_path = tmp_path / "other" / "scorecard.json"
    other_path.parent.mkdir()
    other_path.write_text(json.dumps(other))
    cmp_res = compare_scorecards(out / "scorecard.json", other_path, setup_a="quiet", setup_b="active")
    assert cmp_res["main"]["difference"] == pytest.approx(act_p["score"])

    if reserved:
        assert "RESERVED" in text
        assert "cells" not in card and "markets" not in card and "breakdown" not in act_p
        assert "seeds" not in card["bench"]
        for f in out.rglob("scorecard.*"):
            raw = f.read_text()
            assert f.parent == out
            assert title_own not in raw and title_grp not in raw and title_false not in raw
            assert e_own.id not in raw and e_grp.id not in raw
        assert not list((out / "trials").rglob("report.txt"))
    else:
        assert title_own in text and title_grp in text
        assert "By strength" in text and "By kind" in text
        assert act_p["breakdown"]["by_kind"]["own_price"]["found"] == 1
        assert act_p["breakdown"]["by_kind"]["group"]["found"] == 1

    # Answers, hidden series, and permissions are strictly private and never reach runs or lakes
    answers = out / "private" / "planted" / "answers.yaml"
    assert yaml.safe_load(answers.read_text())["market"]["seed"] == seed
    for p in (answers, answers.with_name("hidden.npz"), answers.parent):
        assert stat.S_IMODE(p.stat().st_mode) & 0o077 == 0

    secrets = [r["note"].encode() for r in market.relationships() if r["group"] != "built_in"]
    secrets.extend(k.encode() for k in market.hidden)
    transcripts = list(out.glob("trials/*/*/runs/*/transcript.jsonl"))
    assert len(transcripts) == 4
    for f in transcripts:
        assert not any(tok in f.read_bytes() for tok in secrets)
    for folder in (out / "markets", out / "setups", *out.glob("trials/*/*/instances")):
        for f in folder.rglob("*"):
            if f.is_file():
                assert not f.is_symlink() and f.name not in ("hidden.npz", "answers.yaml")
                raw = f.read_bytes()
                assert not any(tok in raw for tok in secrets)
    for f in (out / "markets" / "planted" / "lake").rglob("*.parquet"):
        frame = pd.read_parquet(f)
        nums = frame.select_dtypes("number").to_numpy(dtype=float).ravel()
        for vals in market.hidden.values():
            nonzero = vals[vals != 0]
            if len(nonzero):
                assert not np.isin(nonzero, nums).any()


def test_reserved_interruption_keeps_only_totals(tmp_path, monkeypatch):
    secret_msg = "A secret failure title"
    calls = []
    monkeypatch.setattr(bench, "run_trial", stand_in_trial(calls, 2, OSError(secret_msg)))
    out = tmp_path / "out"
    with pytest.raises(OSError, match=secret_msg):
        bench.run_bench(out, [], suite="graded", markets=1, runs=1, reserved=True, model="test", say=lambda _: None)
    card = json.loads((out / "scorecard.json").read_text())
    assert card["missing"] == 1 and "cells" not in card and "markets" not in card
    assert "INCOMPLETE" in (out / "scorecard.txt").read_text()
    for f in out.glob("scorecard.*"):
        assert secret_msg not in f.read_text()
    # Unfinished reserved scorecard must also be refused by compare_scorecards!
    with pytest.raises(AgentError, match="unfinished"):
        compare_scorecards(out, out)
