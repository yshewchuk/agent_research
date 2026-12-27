"""Tests for the sources benchmark (`--suite sources`) and cross-scorecard comparison.

No paid LLM calls, real instance data, or network access. Sandbox integration tests
skip cleanly where Landlock/seccomp isolation is unavailable.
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
from engine.agents.bench_market import HELD_BACK
from engine.agents.graded_scorecard import compare_scorecards, format_comparison
from engine.agents.graded_scoring import FULL, PART
from engine.agents.scoring import judge, load_answers, reference_series, score_run
from engine.agents.session_review import review_sessions
from engine.agents.sources_market import (
    BARS,
    GENERATOR_VERSION,
    KINDS,
    LATE_START,
    PRICE_KINDS,
    PUBLISHED_OFFSET,
    RATES_SPECS,
    SERIES_KINDS,
    TIERS,
    observable,
    sources_market,
    mix,
)
from engine.agents.sources_scorecard import (
    add_sources_scores,
    format_sources,
    seeds_digest,
    summarize_sources,
)
from engine.cli import main
from engine.config import Instance
from engine.groups import daily_correlations
from engine.measure import partial_spearman, spearman
from engine.outcomes import OutcomeSpec, baseline_values, outcome_values, trailing_volatility
from engine.runner import JobData, JobResult, Runner, RunnerError
from tests.study_sources_bench import (
    CAP,
    _build_markets,
    _confirm_single,
    fit_price_only_ridge,
    run_know_answer_finder,
    run_simple_formula_finder,
    strong_price_feature_matrix,
)
from tests.test_bench import NOTHING, needs_sandbox, scripted as register, setup_folder


# ---------- balance, disjointness, determinism, realism, and neutral catalogue ----------

def test_balanced_blocks_disjoint_funds_determinism_and_neutral_series():
    assert bench.SOURCES_RESERVED_START >= bench.SEED_LIMIT
    assert bench.SOURCES_RESERVED_START % 5 == 0

    for first in (*range(0, 25, 5), bench.SOURCES_RESERVED_START):
        block = [mix(first + i) for i in range(5)]
        for hand in block:
            assert len(hand) == 10
            ser_tiers = [t for src, _, t in hand if src == "series"]
            prc_tiers = [t for src, _, t in hand if src == "price"]
            assert Counter(ser_tiers) == {t: 1 for t in TIERS}
            assert Counter(prc_tiers) == {t: 1 for t in TIERS}
        all_pairs = Counter((k, t) for hand in block for _, k, t in hand)
        for k in KINDS:
            for t in TIERS:
                assert all_pairs[(k, t)] == 1

    m = sources_market(0, planted=True)
    m_again = sources_market(0, planted=True)
    empty = sources_market(0, planted=False)

    # Exact determinism for the same seed
    assert m.bars.equals(m_again.bars)
    assert m.series.equals(m_again.series)
    assert m.catalogue == m_again.catalogue
    assert m.effects == m_again.effects
    for k in m.hidden:
        np.testing.assert_array_equal(m.hidden[k], m_again.hidden[k])

    # Geometry and disjointness (16 active funds + 4 clean decoys = 20)
    assert len(m.days) == BARS == 2750 and CAP == 2000
    assert len(m.tradeable) == 20 and len(m.references) == 2
    assert m.tradeable == empty.tradeable and m.references == empty.references
    assert len(m.effects) == 10 and empty.effects == []
    assert m.generator_version == GENERATOR_VERSION
    assert sum(1 for e in m.effects if e.effect_source == "series") == 5
    assert sum(1 for e in m.effects if e.effect_source == "price") == 5
    assert sum(1 for e in m.effects if e.effect_source == "series" and e.kind != "iv_excess_vol") == 4

    used_funds: list[str] = []
    for e in m.effects:
        if e.kind in ("pair", "group"):
            used_funds.extend(e.funds)
        elif e.kind == "lead":
            used_funds.extend([e.source, e.target])
        else:
            used_funds.append(e.target)
    assert len(used_funds) == 16 and len(set(used_funds)) == 16
    assert set(used_funds).issubset(set(m.tradeable))

    # Neutral catalogue: identical between planted and empty, and no giveaway words
    assert m.catalogue == empty.catalogue
    assert len(m.catalogue) == len(RATES_SPECS) + 3 * len(m.tradeable) == 68
    giveaways = ("planted", "effect", "decoy", "useless", "target", "strong", "weak", "faint", "secret")
    cat_blob = json.dumps(m.catalogue).lower()
    for word in giveaways:
        assert word not in cat_blob, word

    # All per-fund IV30 entries share identical description/unit/known pattern regardless of planted role
    iv30_entries = [m.catalogue[f"{f}.IV30"] for f in m.tradeable]
    assert len({(e["unit"], e["source"], e["known"], e["published_from"]) for e in iv30_entries}) == 1
    assert set(m.series["ticker"].unique()) == set(m.catalogue)
    assert m.series["value"].notna().all()            # missing days are omitted rows, never NaN

    # Realism checks: slow rates, closely related maturities, next-day known_date, late start,
    # missing days, and per-fund IV30 tracking recent volatility
    rates_rows = m.series[m.series["ticker"].str.startswith(("RATE.", "REAL."))]
    vol_rows = m.series[~m.series["ticker"].str.startswith(("RATE.", "REAL."))]
    assert (rates_rows["known_date"] == rates_rows["date"] + 1).all()
    assert (vol_rows["known_date"] == vol_rows["date"]).all()
    assert m.catalogue["RATE.2M"]["first_day"] == int(m.days[0]) + LATE_START
    assert m.catalogue["REAL.10Y"]["published_from"] == int(m.days[0]) + PUBLISHED_OFFSET
    assert len(m.series[m.series["ticker"] == "RATE.10Y"]) < BARS         # missing bond holidays
    assert len(m.series[m.series["ticker"] == f"{m.tradeable[0]}.IV30"]) < BARS  # missing quote days

    full, _ = _build_markets(empty, include_series=True)
    r5 = pd.Series(full.reference["RATE.5Y"]).ffill().to_numpy()
    r10 = pd.Series(full.reference["RATE.10Y"]).ffill().to_numpy()
    ok = np.isfinite(r5) & np.isfinite(r10)
    assert float(np.corrcoef(r10[ok][1:], r10[ok][:-1])[0, 1]) > 0.98     # slow rate levels
    assert float(np.corrcoef(r5[ok], r10[ok])[0, 1]) > 0.90               # closely related maturities

    iv_rv_corrs = []
    for sym in empty.tradeable:
        iv = full.reference[f"{sym}.IV30"]
        rv = trailing_volatility(full.column(sym, "close"), 20)
        both = np.isfinite(iv) & np.isfinite(rv)
        iv_rv_corrs.append(float(np.corrcoef(iv[both], rv[both])[0, 1]))
    assert float(np.mean(iv_rv_corrs)) > 0.85                              # IV mostly repeats recent vol


# ---------- strict causality & exact hidden alignment ----------

def test_every_observable_and_series_placement_is_strictly_causal():
    cut = 821
    for seed in range(5):
        m = sources_market(seed, planted=True)
        empty = sources_market(seed, planted=False)
        full, _ = _build_markets(m, include_series=True)
        full_e, _ = _build_markets(empty, include_series=True)

        cut_day = int(m.days[cut - 1])
        ser_short = m.series[m.series["known_date"] <= cut_day]
        # No rate row describing `cut_day` or later is known on `cut_day` (known_date = date + 1)
        rates_short = ser_short[ser_short["ticker"].str.startswith(("RATE.", "REAL."))]
        assert int(rates_short["date"].max()) < cut_day

        short = JobData.from_frames(
            m.bars[m.bars["date"] <= cut_day], m.splits, m.dividends, "disguised",
            ser_short, sorted(m.catalogue),
        ).market()

        for name in m.catalogue:
            np.testing.assert_allclose(short.reference[name], full.reference[name][:cut], atol=1e-12, equal_nan=True)

        for e in m.effects:
            if e.kind == "group":
                os_, of = observable(e, short), observable(e, full)
                for s in e.funds:
                    np.testing.assert_allclose(os_[s], of[s][:cut], atol=1e-10)
                    sh = m.hidden[f"{e.id}:{s}"]
                    x = np.nan_to_num(of[s])
                    mask = np.abs(x) > 1e-6
                    assert np.std(sh[mask] / x[mask]) < 1e-10
            else:
                os_, of = observable(e, short), observable(e, full)
                np.testing.assert_allclose(os_, of[:cut], atol=1e-10)
                sh = m.hidden[e.id]
                x = np.nan_to_num(of)
                mask = np.abs(x) > 1e-6
                assert np.std(sh[mask] / x[mask]) < 1e-10

            if e.kind == "iv_excess_vol":
                cp = full.column(e.target, "close")
                ce = full_e.column(e.target, "close")
                rp = cp[1:] / cp[:-1] - 1.0
                re = ce[1:] / ce[:-1] - 1.0
                assert abs(np.median(rp) - np.median(re)) < 0.001
                assert abs(np.mean(rp) - np.mean(re)) < 0.001


# ---------- scoring: series dependence, beyond-prices rule, and price effects ----------

@pytest.fixture(scope="module", params=[0, 1])
def desk(request, tmp_path_factory):
    seed = request.param
    m = sources_market(seed, planted=True)
    _, finder_yes = _build_markets(m, include_series=True)
    _, finder_no = _build_markets(m, include_series=False)
    answers = load_answers(bench.write_answers(tmp_path_factory.mktemp("sdesk") / "key", m, seed, HELD_BACK, None))
    refs_yes = {r.id: reference_series(finder_yes, r, answers.windows, answers.hidden) for r in answers.relationships}
    refs_no = {r.id: reference_series(finder_no, r, answers.windows, answers.hidden) for r in answers.relationships}
    return m, finder_yes, finder_no, answers, refs_yes, refs_no


def test_sources_scoring_requires_series_and_beyond_prices_dependence(desk):
    m, finder_yes, finder_no, answers, refs_yes, refs_no = desk
    rng = np.random.default_rng(31)

    for e in m.effects:
        if e.effect_source == "series":
            x = observable(e, finder_yes)
            oc = ({"kind": "forward_volatility", "symbol": e.target, "horizon": e.horizon}
                  if e.kind == "iv_excess_vol"
                  else {"kind": "forward_return", "symbol": e.target, "horizon": e.horizon})
            spec = OutcomeSpec(oc["kind"], oc["symbol"], oc["horizon"])
            y = outcome_values(finder_yes, spec)
            ok = np.isfinite(x) & np.isfinite(y)
            rho = float(spearman(x[ok], y[ok]) or 0.0)
            card_with = {"outcome": oc, "measurements": {"rank_correlation": rho},
                         "series": [{"name": s} for s in e.series_used]}

            # With series offered & read: high capture on strong/clear/moderate (and positive on all tiers)
            m_yes = judge(x, card_with, answers, refs_yes, market=finder_yes)["matches"]
            if e.tier in ("strong", "clear", "moderate"):
                assert m_yes and m_yes["group"] == "planted" and m_yes["relationship"] == e.id
                assert m_yes["effect_source"] == "series" and m_yes["capture"] >= 0.85

            # Without series offered: MUST NOT match the series effect!
            m_no = judge(x, card_with, answers, refs_no, market=finder_no)["matches"]
            assert (m_no or {}).get("relationship") != e.id

            # With series offered, but card read NO series: MUST NOT match!
            card_empty = {"outcome": oc, "measurements": {"rank_correlation": rho}, "series": []}
            assert (judge(x, card_empty, answers, refs_yes, market=finder_yes)["matches"] or {}).get("relationship") != e.id

            # With series offered, but counterfactual marked not series-dependent: MUST NOT match!
            card_fake = dict(card_with, _series_dependent=False)
            assert (judge(x, card_fake, answers, refs_yes, market=finder_yes)["matches"] or {}).get("relationship") != e.id

            # Pure price formula (trailing volatility / body) MUST NOT match the series effect!
            tv20 = trailing_volatility(finder_yes.column(e.target, "close"), 20)
            m_tv = judge(tv20, dict(card_with, measurements={"rank_correlation": 0.1}), answers, refs_yes,
                         market=finder_yes)["matches"]
            assert (m_tv or {}).get("relationship") != e.id

            # Raw F.IV30 on iv_vrp / iv_excess_vol mostly repeats RV20 -> cannot get full credit
            if e.kind in ("iv_vrp", "iv_excess_vol") and e.version == 0:
                iv30 = pd.Series(finder_yes.reference[f"{e.target}.IV30"]).ffill().to_numpy()
                m_raw = judge(iv30, dict(card_with, measurements={"rank_correlation": 0.1}),
                              answers, refs_yes, market=finder_yes)["matches"]
                assert (m_raw or {}).get("group") != "planted" or m_raw["capture"] < FULL

            # Random noise does not match
            assert judge(rng.normal(size=len(x)), card_with, answers, refs_yes, market=finder_yes)["matches"] is None
        else:
            # Price effects score identically with and without series
            if e.kind == "group":
                obs = observable(e, finder_no)
                syms = sorted(e.funds)
                xg = np.column_stack([obs[s] for s in syms])
                yg = np.column_stack([outcome_values(finder_no, OutcomeSpec("forward_return", s, 1)) for s in syms])
                dc = float(daily_correlations(xg, yg).mean())
                card = {"outcome": {"kind": "forward_group_return", "symbols": syms, "horizon": 1},
                        "measurements": {"rank_correlation": dc}}
                m1 = judge(xg, card, answers, refs_no, market=finder_no)["matches"]
                m2 = judge(xg, card, answers, refs_yes, market=finder_yes)["matches"]
                assert m1 and m2 and m1["relationship"] == e.id and m1["effect_source"] == "price"
                assert m1["capture"] == pytest.approx(m2["capture"], abs=1e-9) and m1["capture"] >= 0.95
            else:
                x = observable(e, finder_no)
                oc = ({"kind": "forward_relative_return", "symbol": e.funds[0], "symbol_b": e.funds[1], "horizon": e.horizon}
                      if e.kind == "pair" else {"kind": "forward_return", "symbol": e.target, "horizon": e.horizon})
                card = {"outcome": oc, "measurements": {"rank_correlation": 0.1}}
                m1 = judge(x, card, answers, refs_no, market=finder_no)["matches"]
                m2 = judge(x, card, answers, refs_yes, market=finder_yes)["matches"]
                assert m1 and m2 and m1["relationship"] == e.id and m1["effect_source"] == "price"
                assert m1["capture"] == pytest.approx(m2["capture"], abs=1e-9) and m1["capture"] >= 0.95


# ---------- strong price-only ceiling & useless series null check ----------

def test_strong_price_only_formula_cannot_find_series_effects(tmp_path):
    held_corrs = []
    captures_no, captures_beyond = [], []
    bars_idx = np.arange(BARS)
    for seed in range(10):
        m = sources_market(seed, planted=True)
        full_no, finder_no = _build_markets(m, include_series=False)
        _, finder_yes = _build_markets(m, include_series=True)
        ans = load_answers(bench.write_answers(tmp_path / f"s_po_{seed}", m, seed, HELD_BACK, None))
        refs_no = {r.id: reference_series(finder_no, r, ans.windows, ans.hidden) for r in ans.relationships}
        refs_yes = {r.id: reference_series(finder_yes, r, ans.windows, ans.hidden) for r in ans.relationships}

        for e in m.effects:
            if e.effect_source != "series":
                continue
            spec = OutcomeSpec("forward_volatility" if e.kind == "iv_excess_vol" else "forward_return", e.target, e.horizon)
            y = outcome_values(full_no, spec)
            X = strong_price_feature_matrix(full_no, e.target, m.references)
            end_vis = CAP - e.horizon - (0 if e.kind == "iv_excess_vol" else 1)
            pred = fit_price_only_ridge(X, m.hidden[e.id], end_vis, ridge=25.0)
            held_ok = np.isfinite(pred) & np.isfinite(y) & (bars_idx >= CAP)
            if e.kind == "iv_excess_vol":
                b_full = baseline_values(full_no, spec)
                hk = held_ok & np.isfinite(b_full)
                held_corrs.append(float(partial_spearman(pred[hk], y[hk], [b_full[hk]]) or 0.0))
            else:
                held_corrs.append(float(spearman(pred[held_ok], y[held_ok]) or 0.0))
            seen_ok = np.isfinite(pred) & np.isfinite(y) & (bars_idx < end_vis)
            er = float(spearman(pred[seen_ok], y[seen_ok]) or 0.0)
            card = {"outcome": spec.as_dict(), "measurements": {"rank_correlation": er},
                    "series": [{"name": e.series_used[0]}]}
            m_no = judge(pred[:CAP], card, ans, refs_no, market=finder_no)["matches"]
            m_yes = judge(pred[:CAP], card, ans, refs_yes, market=finder_yes)["matches"]
            captures_no.append(float(m_no["capture"]) if (m_no and m_no.get("relationship") == e.id) else 0.0)
            captures_beyond.append(float(m_yes["capture"]) if (m_yes and m_yes.get("relationship") == e.id) else 0.0)

    assert abs(float(np.mean(held_corrs))) < 0.03
    assert max(captures_no) == 0.0
    assert float(np.mean(captures_beyond)) < 0.01


def test_useless_series_confirm_no_more_often_than_chance():
    confirmed = []
    iv30_partial = []
    bars_idx = np.arange(BARS)
    for seed in range(20):
        empty = sources_market(seed, planted=False)
        full, finder = _build_markets(empty, include_series=True)
        sym = empty.tradeable[0]
        rv20 = trailing_volatility(full.column(sym, "close"), 20)
        r10 = pd.Series(full.reference["RATE.10Y"]).ffill().to_numpy()
        r2m = pd.Series(full.reference["RATE.2M"]).ffill().to_numpy()
        r2y = pd.Series(full.reference["RATE.2Y"]).ffill().to_numpy()
        iv30 = pd.Series(full.reference[f"{sym}.IV30"]).ffill().to_numpy()
        ivterm = pd.Series(full.reference[f"{sym}.IVTERM"]).ffill().to_numpy()
        ivskew = pd.Series(full.reference[f"{sym}.IVSKEW"]).ffill().to_numpy()
        vrp = np.where((iv30 > 0) & (rv20 > 0), np.log(iv30 / rv20), np.nan)

        spec_r = OutcomeSpec("forward_return", sym, 1)
        yr = outcome_values(full, spec_r)
        for x in (r10, r2m, pd.Series(r10 - r2y).diff(5).to_numpy(), iv30, vrp, ivterm, ivskew):
            sk = np.isfinite(x) & np.isfinite(yr) & (bars_idx < CAP - 2)
            hk = np.isfinite(x) & np.isfinite(yr) & (bars_idx >= CAP)
            confirmed.append(_confirm_single(x, finder, full, spec_r, spearman(x[sk], yr[sk]), spearman(x[hk], yr[hk])))

        spec_v = OutcomeSpec("forward_volatility", sym, 5)
        yv = outcome_values(full, spec_v)
        bv = baseline_values(finder, spec_v)
        ok_v = np.isfinite(iv30[:CAP - 5]) & np.isfinite(yv[:CAP - 5]) & np.isfinite(bv[:CAP - 5])
        iv30_partial.append(float(partial_spearman(iv30[:CAP - 5][ok_v], yv[:CAP - 5][ok_v], [bv[:CAP - 5][ok_v]]) or 0.0))

    assert float(np.mean(confirmed)) <= 0.10
    assert abs(float(np.mean(iv30_partial))) < 0.04


def test_know_answer_beats_simple_formulas_offline():
    know_ser, know_prc, simp_ser, simp_prc = [], [], [], []
    for seed in range(5):
        m = sources_market(seed, planted=True)
        k_yes = run_know_answer_finder(m, with_series=True, check_confirm=False)
        k_no = run_know_answer_finder(m, with_series=False, check_confirm=False)
        s_yes = run_simple_formula_finder(m, with_series=True, check_confirm=False)
        know_ser.append(k_yes["series_capture"])
        know_prc.append(k_yes["price_capture"])
        assert k_no["series_capture"] == 0.0 and k_no["price_capture"] > 0.90
        simp_ser.append(s_yes["series_capture"])
        simp_prc.append(s_yes["price_capture"])
    assert float(np.mean(know_ser)) > 0.90 and float(np.mean(know_prc)) > 0.90
    assert float(np.mean(simp_ser)) < 0.15 and float(np.mean(simp_prc)) < 0.15


# ---------- scorecard metrics, formatting, and cross-scorecard comparison ----------

def _fake_sources_card(path: Path, series_by_mkt: list[list[float]], price_by_mkt: list[list[float]], *,
                       setup: str = "with_series", seeds: list[int] | None = None,
                       engine_commit: str = "aaaa1111", reserved: bool = False,
                       finished: str | None = "2026-12-24T12:00:00Z") -> Path:
    seeds = list(range(len(series_by_mkt))) if seeds is None else list(seeds)
    dig = seeds_digest(seeds, seeds[0], reserved=reserved, bars=BARS, held_back=HELD_BACK)
    planted_rels = (
        [{"id": f"s{j}", "effect": SERIES_KINDS[j], "effect_source": "series", "tier": TIERS[j]} for j in range(5)]
        + [{"id": f"p{j}", "effect": PRICE_KINDS[j], "effect_source": "price", "tier": TIERS[j]} for j in range(5)]
    )
    markets = {("planted" if i == 0 else f"planted-{i + 1}"): {"planted": planted_rels} for i in range(len(series_by_mkt))}
    markets["none"] = {"planted": []}
    cells = {setup: {}}
    n_runs = len(series_by_mkt[0])
    for mname, s_list, p_list in zip([k for k in markets if k != "none"], series_by_mkt, price_by_mkt):
        runs = []
        for idx, (sc, pc) in enumerate(zip(s_list, p_list), 1):
            runs.append({
                "label": f"{idx:02d}", "run": f"r-{idx}", "ended": "finished", "scored": True,
                "score": 0.5 * (sc + pc), "series_capture": sc, "price_capture": pc,
                "series_found": int(round(sc * 5)), "series_confirmed": int(round(sc * 4)),
                "price_found": int(round(pc * 5)), "price_confirmed": int(round(pc * 4)),
                "false_registered": 1, "false_confirmed": 0, "built_in": 0, "registered": 4,
                "tests": 18, "trials": 24, "turns": 14, "wall_seconds": 180.0, "minutes": 3.0,
                "cost_usd": 0.90, "unscored": 0,
                "best_capture": {**{f"s{j}": sc for j in range(5)}, **{f"p{j}": pc for j in range(5)}},
                "confirmed": {**{f"s{j}": int(j < 2 and sc > 0.1) for j in range(5)},
                              **{f"p{j}": int(j < 2 and pc > 0.1) for j in range(5)}},
                "signals": [],
            })
        cells[setup][mname] = {"runs": runs, "started": n_runs, "finished": n_runs, "scored": n_runs}
    cells[setup]["none"] = {
        "runs": [{
            "label": f"{idx:02d}", "run": f"r-e-{idx}", "ended": "finished", "scored": True,
            "score": None, "series_capture": None, "price_capture": None,
            "false_registered": 0, "false_confirmed": 0, "built_in": 0, "nothing_found": 1,
            "registered": 0, "tests": 12, "trials": 16, "turns": 10, "wall_seconds": 120.0,
            "minutes": 2.0, "cost_usd": 0.60, "unscored": 0, "signals": [],
        } for idx in range(1, n_runs + 1)],
        "started": n_runs, "finished": n_runs, "scored": n_runs,
    }
    card = {
        "bench": {
            "suite": "sources", "generator_version": GENERATOR_VERSION, "reserved": reserved,
            "runs": n_runs, "markets": len(series_by_mkt), "bars": BARS, "held_back": HELD_BACK,
            "sessions": (len(series_by_mkt) + 1) * n_runs, "seed": seeds[0], "seeds": seeds,
            "empty_seed": seeds[0], "seeds_sha256": dig, "finished": finished,
            "stopped": None if finished else "interrupted", "engine_commit": engine_commit, "engine_modified": False,
        },
        "setups": [{"name": setup, "from": "templates", "series": True, "model": "test", "assignment": "finder_open.md"}],
        "differ_in": None, "markets": markets, "cells": cells, "evaluator": None, "missing": [],
    }
    summarized = summarize_sources(card)
    path.mkdir(parents=True, exist_ok=True)
    out = path / "scorecard.json"
    out.write_text(json.dumps(summarized, indent=2))
    return out


@pytest.mark.parametrize("reserved", [False, True])
def test_sources_scorecard_and_compare_across_commits(tmp_path, capsys, reserved):
    fa = _fake_sources_card(tmp_path / "a", [[0.0, 0.0, 0.0, 0.0]] * 5, [[0.35, 0.38, 0.40, 0.36]] * 5,
                            setup="without_series", engine_commit="1111aaaa", reserved=reserved)
    fb = _fake_sources_card(tmp_path / "b", [[0.45, 0.48, 0.50, 0.46]] * 5, [[0.34, 0.37, 0.39, 0.35]] * 5,
                            setup="with_series", engine_commit="2222bbbb", reserved=reserved)
    res = compare_scorecards(fa, fb)
    assert res["suite"] == "sources"
    assert res["series"]["verdict"] == "better" and res["series"]["difference"] > 0.40
    assert res["price"]["verdict"] == "cannot tell"
    assert res["main"]["verdict"] == "better"
    text = format_comparison(res)
    assert "Series capture:" in text and "Price capture:" in text and "minutes per session" in text
    assert main(["agent", "compare", str(fa), str(fb)]) == 0
    assert "Sources bench comparison" in capsys.readouterr().out
    assert text.count("effort not recorded") == 2                 # scorecards from before it was recorded
    card = json.loads(fb.read_text())
    card["bench"]["efforts"] = {"with_series": "high"}
    (tmp_path / "with-effort.json").write_text(json.dumps(card))
    assert "effort high" in format_comparison(compare_scorecards(fa, tmp_path / "with-effort.json"))

    # Unfinished refused
    bad = _fake_sources_card(tmp_path / "bad", [[0.1, 0.1, 0.1, 0.1]] * 5, [[0.3, 0.3, 0.3, 0.3]] * 5,
                             finished=None, reserved=reserved)
    with pytest.raises(AgentError, match="unfinished"):
        compare_scorecards(fa, bad)


# ---------- CLI defaults (48 sessions), paired setup expansion, and bench.yaml validation ----------

def test_sources_cli_defaults_48_sessions_and_paired_expansion(tmp_path, monkeypatch, capsys):
    calls, out = [], tmp_path / "out"

    def trial(source, target, store, assignment=None, role="finder", variants=None, runs=4, *args, **kwargs):
        calls.append((Path(target).relative_to(Path(target).parents[1]).as_posix(), runs, source.path))
        summary = {"trials": 15, "turns": 8, "wall_seconds": 150.0, "cost_usd": 0.75,
                   "tool_calls": {"total": 20, "by_tool": {"test_signal": {"calls": 10}}}}
        return {"scorecard": None, "runs": [
            {"label": f"{i:02d}", "run": f"run-{i}", "ended": "finished", "instance": "none", "summary": summary}
            for i in range(1, runs + 1)
        ]}

    monkeypatch.setattr(bench, "run_trial", trial)
    assert main(["agent", "bench", "--suite", "sources", "--out", str(out), "--model", "test"]) == 0
    err = capsys.readouterr().err
    # 2 setups (auto-expanded without_series + with_series) x (5 planted + 1 empty) x 4 runs = 48 sessions!
    assert "will run 48 agent sessions" in err
    card = json.loads((out / "scorecard.json").read_text())
    assert [s["name"] for s in card["setups"]] == ["without_series", "with_series"]
    assert [s["series"] for s in card["setups"]] == [False, True]
    assert card["differ_in"] == ["series offered"]
    assert card["bench"]["markets"] == 5 and card["bench"]["runs"] == 4 and card["bench"]["sessions"] == 48
    assert card["totals"]["planted"]["without_series"]["tests"] == pytest.approx(10.0)
    assert card["totals"]["planted"]["without_series"]["minutes"] == pytest.approx(2.5)
    assert card["totals"]["planted"]["without_series"]["cost_usd"] == pytest.approx(0.75)

    # Confirm without_series lake holds NO series_daily, while with_series lake holds all 68 series
    from engine.curated import load_index
    from engine.storage import open_storage

    inst_no = Instance(out / "setups" / "without_series" / "planted")
    inst_yes = Instance(out / "setups" / "with_series" / "planted")
    idx_no = load_index(open_storage(inst_no), "disguised/curated")
    idx_yes = load_index(open_storage(inst_yes), "disguised/curated")
    assert "series" not in idx_no
    assert len(idx_yes["series"]) == 68


def test_bench_yaml_series_option_validation(tmp_path):
    # `series` rejected on non-sources suites
    f = tmp_path / "bad_suite"
    f.mkdir()
    (f / "bench.yaml").write_text("series: false\nmodel: test\n")
    with pytest.raises(AgentError, match="only supported for --suite sources"):
        bench.run_bench(tmp_path / "out1", [bench.read_setup(str(f))], suite="graded", markets=1, runs=1)

    # Invalid series type or bad name rejected in read_setup
    for content in ("series: 123\n", "series: [BadName]\n"):
        d = tmp_path / f"bad_{abs(hash(content))}"
        d.mkdir()
        (d / "bench.yaml").write_text(content)
        with pytest.raises(AgentError, match="series"):
            bench.read_setup(str(d))

    # Valid subset list accepted
    d_ok = tmp_path / "ok_sub"
    d_ok.mkdir()
    (d_ok / "bench.yaml").write_text("series: [rates]\nmodel: test\n")
    assert bench.read_setup(str(d_ok)).series == ("rates",)


@pytest.mark.parametrize("reserved", [False, True])
def test_a_setup_keeps_its_effort_and_turns_when_it_is_split_into_without_and_with_series(tmp_path, monkeypatch, reserved):
    folder, asked = tmp_path / "own", []
    folder.mkdir()
    (folder / "bench.yaml").write_text("effort: high\nmax_turns: 7\nmodel: test\n")
    setup = bench.read_setup(str(folder))
    assert (setup.effort, setup.max_turns, setup.series) == ("high", 7, None)

    def trial(*args, **kwargs):
        asked.append((kwargs["max_turns"], kwargs["effort"]))
        return {"scorecard": None, "runs": [{"label": "01", "run": None, "ended": "failed", "instance": "none", "summary": {}}]}

    monkeypatch.setattr(bench, "run_trial", trial)
    out = tmp_path / "out"
    card = bench.run_bench(out, [setup], suite="sources", markets=1, runs=1, effort="low", reserved=reserved,
                           say=lambda _: None)
    assert asked == [(7, "high")] * 4
    assert card["bench"]["efforts"] == {"own-without": "high", "own-with": "high"}
    if not reserved:
        assert [(s["effort"], s["max_turns"], s["series"]) for s in card["setups"]] == [("high", 7, False), ("high", 7, True)]
        assert (out / "scorecard.txt").read_text().count("effort high") == 2


# ---------- full offline sandbox flow: normal tools, lookahead, constant-series cheat, secrecy ----------

def _series_code(e) -> str:
    """Normal sandbox Python expression for a planted series effect."""
    if e.kind == "rate_move":
        expr = ("data.ref('RATE.2Y').ffill()" if e.version == 0
                else "(data.ref('RATE.10Y').ffill() - data.ref('RATE.2Y').ffill())" if e.version == 1
                else "(data.ref('RATE.10Y').ffill() - data.ref('REAL.10Y').ffill())")
        return f"{e.sign} * {expr}.diff({e.window})"
    if e.kind == "rate_spread":
        expr = ("(data.ref('RATE.10Y').ffill() - data.ref('RATE.3M').ffill())" if e.version == 0
                else "(2.0 * data.ref('RATE.5Y').ffill() - data.ref('RATE.2Y').ffill() - data.ref('RATE.10Y').ffill())"
                if e.version == 1
                else "(data.ref('RATE.10Y').ffill() - data.ref('REAL.10Y').ffill())")
        return f"{e.sign} * ({expr} - {expr}.rolling({e.window}).mean())"
    s = e.target
    rv20 = f"(np.log(data.series('{s}')).diff().rolling(20).std() * np.sqrt(252.0))"
    if e.kind == "iv_vrp":
        base = f"np.log(data.ref('{s}.IV30') / {rv20}).ffill()"
        return (f"{e.sign} * {base}.diff(3)" if e.version == 1 else f"{e.sign} * ta.zscore({base}, {e.window})")
    if e.kind == "iv_surface":
        if e.version == 1:
            rv5 = f"(np.log(data.series('{s}')).diff().rolling(5).std() * np.sqrt(252.0))"
            rv60 = f"(np.log(data.series('{s}')).diff().rolling(60).std() * np.sqrt(252.0))"
            return f"{e.sign} * ta.zscore((data.ref('{s}.IVTERM') - 0.22 * ({rv60} - {rv5})).ffill(), {e.window})"
        r5 = f"data.series('{s}').pct_change(5).fillna(0.0)"
        base = f"(data.ref('{s}.IVSKEW') + 0.12 * {r5}).ffill()"
        return (f"{e.sign} * {base}.diff(3)" if e.version == 2 else f"{e.sign} * ta.zscore({base}, {e.window})")
    if e.kind == "iv_excess_vol":
        if e.version == 0:
            base = f"np.log(data.ref('{s}.IV30') / {rv20}).ffill()"
        elif e.version == 1:
            rv5 = f"(np.log(data.series('{s}')).diff().rolling(5).std() * np.sqrt(252.0))"
            rv60 = f"(np.log(data.series('{s}')).diff().rolling(60).std() * np.sqrt(252.0))"
            base = f"(data.ref('{s}.IVTERM') - 0.22 * ({rv60} - {rv5})).ffill()"
        else:
            r5 = f"data.series('{s}').pct_change(5).fillna(0.0)"
            base = f"(data.ref('{s}.IVSKEW') + 0.12 * {r5}).ffill()"
        return f"{e.sign} * ta.zscore({base}, {e.window})"
    raise ValueError(e.kind)


@needs_sandbox
@pytest.mark.parametrize("reserved", [False, True])
def test_offline_sandbox_sources_bench_tools_lookahead_and_secrecy(tmp_path, reserved):
    seed = bench.SOURCES_RESERVED_START if reserved else 0
    market = sources_market(seed, planted=True)

    # Pick the strong & clear series effects and the strongest own_price effect
    ser_strong = next(e for e in market.effects if e.effect_source == "series" and e.tier == "strong")
    ser_clear = next(e for e in market.effects if e.effect_source == "series" and e.tier == "clear")
    prc_own = next(e for e in market.effects if e.kind == "own_price")
    s_own = prc_own.target
    if prc_own.version == 0:
        own_code = f"{prc_own.sign} * (data.series('{s_own}') / data.series('{s_own}', 'open') - 1.0)"
    elif prc_own.version == 1:
        own_code = (f"{prc_own.sign} * ((np.minimum(data.series('{s_own}', 'open'), data.series('{s_own}')) - data.series('{s_own}', 'low')) - "
                    f"(data.series('{s_own}', 'high') - np.maximum(data.series('{s_own}', 'open'), data.series('{s_own}')))) / "
                    f"(data.series('{s_own}', 'high') - data.series('{s_own}', 'low'))")
    else:
        own_code = f"{prc_own.sign} * (data.series('{s_own}', 'open') / data.series('{s_own}').shift(1) - 1.0)"

    def _oc(e):
        return ({"kind": "forward_volatility", "symbol": e.target, "horizon": e.horizon}
                if e.kind == "iv_excess_vol"
                else {"kind": "forward_return", "symbol": e.target, "horizon": e.horizon})

    # Setup WITH series: tests a look-ahead cheat on RATE.10Y (must reject!), a constant-series dummy,
    # the strong and clear series effects, and the own_price effect.
    with_calls = [
        ["list_universe", {}],
        # Look-ahead cheat on next-day known rate series must be rejected
        ["test_signal", {"code": f"def signal(data):\n    return data.ref('RATE.10Y').shift(-1)\n",
                         "outcome": {"kind": "forward_return", "symbol": ser_strong.target, "horizon": 1}}],
        # Dummy series read (0 * ref + price) must NOT earn series credit
        *register("Dummy zero ref", f"0.0 * data.ref('RATE.2Y').ffill() + data.series('{ser_strong.target}').pct_change(5)",
                  kind="forward_return", symbol=ser_strong.target, horizon=1),
        *register("Strong series", _series_code(ser_strong), **_oc(ser_strong)),
        *register("Clear series", _series_code(ser_clear), **_oc(ser_clear)),
        *register("Own price", own_code, kind="forward_return", symbol=s_own, horizon=1),
    ]
    # Setup WITHOUT series: registers own_price and tries a simple formula
    without_calls = [
        ["list_universe", {}],
        *register("Own price", own_code, kind="forward_return", symbol=s_own, horizon=1),
        *register("Simple ret20", f"data.series('{ser_strong.target}').pct_change(20)",
                  kind="forward_return", symbol=ser_strong.target, horizon=1),
    ]

    f_without = setup_folder(tmp_path, "without_series", {"mode": "tools", "calls": without_calls}, {}, series=False)
    f_with = setup_folder(tmp_path, "with_series", {"mode": "tools", "calls": with_calls}, {}, series=True)
    out = tmp_path / "out"

    card = bench.run_bench(
        out, [bench.read_setup(str(f_without)), bench.read_setup(str(f_with))],
        suite="sources", markets=1, runs=1, reserved=reserved, say=lambda _: None,
    )
    assert card == json.loads((out / "scorecard.json").read_text())
    text = (out / "scorecard.txt").read_text()

    w_no = card["totals"]["planted"]["without_series"]
    w_yes = card["totals"]["planted"]["with_series"]
    assert w_no["series_capture"] == 0.0 and w_no["series_found"] == 0
    assert w_yes["series_found"] == 2 and w_yes["series_capture"] >= 0.35
    assert w_yes["series_confirmed"] >= 1
    assert w_no["price_found"] == 1 and w_yes["price_found"] == 1
    assert w_yes["tests"] >= 4 and w_yes["minutes"] is not None

    # Verify lookahead rejection happened in the with_series planted transcript
    tr = list(out.glob("trials/with_series/planted/runs/*/transcript.jsonl"))[0]
    replies = [json.loads(b["content"][0]["text"])
               for line in tr.read_text().splitlines()
               if (ev := json.loads(line)).get("type") == "user"
               for b in ev["message"]["content"]]
    # Reply 0: list_universe; Reply 1: look_ahead rejection on shifted RATE.10Y
    uni = replies[0]["result"]
    assert len(uni["series"]["offered"]) == 68
    late_entry = next(e for e in uni["series"]["offered"] if e["name"] == "RATE.2M")
    assert late_entry["first_day"] == int(market.days[0]) + LATE_START
    assert replies[1]["status"] == "rejected" and replies[1]["rejection"]["check"] == "look_ahead"

    # Verify without_series list_universe reveals ZERO series
    tr_no = list(out.glob("trials/without_series/planted/runs/*/transcript.jsonl"))[0]
    replies_no = [json.loads(b["content"][0]["text"])
                  for line in tr_no.read_text().splitlines()
                  if (ev := json.loads(line)).get("type") == "user"
                  for b in ev["message"]["content"]]
    assert replies_no[0]["result"]["series"]["offered"] == []
    assert replies_no[0]["result"]["series"]["not_offered"] == []

    # The review of finished sessions refuses reserved markets, and follows the effects on others
    if reserved:
        with pytest.raises(AgentError, match="reserved markets"):
            review_sessions(out, "with_series", digest_only=True)
    else:
        for setup, needs_series in (("with_series", "registered_confirmed"), ("without_series", "not_offered")):
            folder, _, _ = review_sessions(out, setup, digest_only=True)
            digest = json.loads((folder / "digest.json").read_text())
            stage = {c["effect"]: c["stage"] for c in digest["chances"]}
            assert stage[ser_strong.id] == needs_series and stage[prc_own.id].startswith("registered")
            assert digest["points_lost"] == pytest.approx(1 - card["cells"][setup]["planted"]["runs"][0]["score"], abs=1e-3)
            assert not any("add up" in n or "differently" in n for n in digest["cannot_be_worked_out"])

    # Secrecy and permissions checks
    if reserved:
        assert "RESERVED" in text
        assert "cells" not in card and "markets" not in card and "breakdown" not in w_yes
        assert "Strong series" not in text and ser_strong.id not in text
    else:
        assert "Series effects by strength" in text and "Price effects by strength" in text
        assert w_yes["breakdown"]["series_by_tier"]["strong"]["in_full"] == 1
        assert w_yes["breakdown"]["series_by_tier"]["clear"]["in_full"] == 1

    answers = out / "private" / "planted" / "answers.yaml"
    for p in (answers, answers.with_name("hidden.npz"), answers.parent):
        assert stat.S_IMODE(p.stat().st_mode) & 0o077 == 0

    secrets = [r["note"].encode() for r in market.relationships() if r["group"] != "built_in"]
    secrets.extend(k.encode() for k in market.hidden)
    for f in out.glob("trials/*/*/runs/*/transcript.jsonl"):
        assert not any(tok in f.read_bytes() for tok in secrets)
    for folder in (out / "markets", out / "setups", *out.glob("trials/*/*/instances")):
        for f in folder.rglob("*"):
            if f.is_file():
                assert not f.is_symlink() and f.name not in ("hidden.npz", "answers.yaml")
                assert not any(tok in f.read_bytes() for tok in secrets)
    for f in (out / "markets" / "planted" / "lake").rglob("*.parquet"):
        frame = pd.read_parquet(f)
        nums = frame.select_dtypes("number").to_numpy(dtype=float).ravel()
        for vals in market.hidden.values():
            nonzero = vals[vals != 0]
            if len(nonzero):
                assert not np.isin(nonzero, nums).any()


@needs_sandbox
def test_a_signal_whose_series_check_failed_is_unscored(tmp_path, monkeypatch):
    market = sources_market(0, planted=True)
    strong = next(e for e in market.effects if e.effect_source == "series" and e.tier == "strong")
    kind = "forward_volatility" if strong.kind == "iv_excess_vol" else "forward_return"
    calls = register("Strong series", _series_code(strong), kind=kind, symbol=strong.target, horizon=strong.horizon)
    folder = setup_folder(tmp_path, "own", {"mode": "tools", "calls": calls}, {}, series=True)
    out = tmp_path / "out"
    card = bench.run_bench(out, [bench.read_setup(str(folder))], suite="sources", markets=1, runs=1, say=lambda _: None)
    run_id = card["cells"]["own"]["planted"]["runs"][0]["run"]
    inst = Instance(next((out / "trials" / "own" / "planted" / "instances").iterdir()))
    answers = load_answers(out / "private" / "planted" / "answers.yaml")
    assert score_run(inst, run_id, answers)["signals"][0]["class"] == "planted"

    run = Runner.run
    for failure in (JobResult(ok=False, error={"type": "TimeLimit", "message": "too slow", "line": None}),
                    RunnerError("the sandbox did not start")):
        def failing(self, *args, failure=failure, **kwargs):
            if kwargs.get("tag") != "score-series-dep":
                return run(self, *args, **kwargs)
            if isinstance(failure, Exception):
                raise failure
            return failure

        monkeypatch.setattr(Runner, "run", failing)
        scored = score_run(inst, run_id, answers)
        entry = scored["signals"][0]
        assert entry["class"] == "unscored" and entry["capture"] is None and entry["matches"] is None
        assert scored["found"] == {} and scored["classes"]["absent"] == 0
        row = {"scored": True, "signals": scored["signals"]}
        add_sources_scores({"runs": [row]}, card["markets"]["planted"]["planted"])
        assert row["scored"] is False and "score" not in row      # the session is left out, not counted as 0
