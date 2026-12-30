"""Tests for the developer benchmark (`--suite developer`) and cross-scorecard comparison.

No models, real instance data, or network calls. Sandbox integration tests skip cleanly where
Landlock/seccomp isolation is unavailable.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import re
import shutil
import stat
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from engine.agents import AgentError, bench
from engine.agents.developer_market import (
    DECLINE_SITUATIONS,
    DEV_BARS,
    FINDER_BARS,
    FINDER_UNSEEN_BARS,
    FUNDS,
    GENERATOR_VERSION,
    HOLDOUT_BARS,
    REFERENCES,
    SITUATIONS,
    SLIPPAGE_BPS,
    SPREAD_BPS,
    TOTAL_BARS,
    UNSEEN_BARS,
    developer_market,
    market_plan,
    oracle_strategy,
    write_developer_market,
)
from engine.agents.developer_scorecard import (
    MAIN,
    SCORES,
    format_developer,
    seeds_digest,
    summarize_developer,
)
from engine.agents.developer_scoring import (
    ANSWERS_FILE,
    FULL_BARS_FILE,
    LOSS_SCALE,
    _eval_signal_in_process,
    _oracle_fast_source,
    _what_the_gates_say,
    card_features,
    claim_measure,
    compute_oracle_benchmarks,
    developer_visible_view,
    full_sim_inputs,
    indistinguishability_check,
    real_or_false_check,
    load_developer_answers,
    score_after_checks,
    score_developer_trial,
    score_from_measure,
    score_session_outcome,
)
from engine.agents.graded_scorecard import compare_scorecards, format_comparison
from engine.agents.session_review import review_sessions
from engine.cli import main
from engine.gates.claims import LOWER_RISK, RETURN, STEADY
from engine.gates.core import INSUFFICIENT, NOT_RELEASED, REJECTED, cut_inputs, resolve_settings
from engine.sim.accounting import simulate
from engine.sim.decisions import InProcessSource
from engine.sim.declared import read_declarations, undeclared_numbers
from engine.sandbox import build_market
from engine.staticcheck import check_code
from tests import agent_stub
from tests.agentkit import MODEL
from tests.study_developer_bench import _solve_bounded_shift, build_env, run_simulated_developer
from tests.test_bench import needs_sandbox, setup_folder


# ---------- market plan, structure, and oracle validity ----------

def test_market_plan_balanced_neutral_and_disjoint_reserved():
    assert bench.DEVELOPER_RESERVED_START >= bench.SEED_LIMIT
    plan = market_plan(0, 3)
    assert len(plan) == 15
    assert [name for name, _, _ in plan] == [f"m{i:02d}" for i in range(1, 16)]
    assert Counter(sit for _, sit, _ in plan) == {sit: 3 for sit in SITUATIONS}
    # Deterministic and neutral (market names carry no situation text)
    assert plan == market_plan(0, 3)
    for name, sit, _ in plan:
        assert sit not in name


def test_developer_markets_have_identical_surface_and_valid_oracles():
    sit_words = ("tradable", "too_costly", "too_fast", "too_small", "false_confirmed", "lower_risk", "combine")
    for sit in SITUATIONS:
        m = developer_market(0, sit)
        assert len(m.tradeable) == FUNDS and len(m.references) == REFERENCES
        assert len(m.days) == TOTAL_BARS == DEV_BARS + UNSEEN_BARS
        assert m.dev_bars["date"].nunique() == DEV_BARS
        assert int(m.dev_bars["date"].max()) == m.cap_day
        assert len(m.signals) == 3
        assert Counter((s.kind, s.horizon) for s in m.signals) == {
            ("forward_return", 1): 2,
            ("forward_volatility", 5): 1,
        }
        assert {s.symbol for s in m.signals} == {m.target}
        assert (m.bars[["open", "high", "low", "close", "volume"]] > 0).all().all()
        assert (m.bars["high"] >= m.bars[["open", "close"]].max(axis=1)).all()
        assert (m.bars["low"] <= m.bars[["open", "close"]].min(axis=1)).all()
        for s in m.signals:
            blob = f"{s.title} {s.predicts} {s.reason}".lower()
            assert not any(w in blob for w in sit_words), (sit, blob)

        smap = {f"sig-{i + 1:04d}": s for i, s in enumerate(m.signals)}
        oracle = oracle_strategy(sit, m.target, smap)
        if sit in DECLINE_SITUATIONS:
            assert oracle is None
        else:
            assert oracle is not None
            assert check_code(oracle["code"], None) == []
            assert undeclared_numbers(oracle["code"]) == []
            declared, sigs = read_declarations(oracle["code"])
            assert declared == oracle["params"] and sigs == oracle["signals"]


# ---------- scoring rules: decline, losing vs fixed mix, wrong claim, multi-submission ----------

def test_scoring_rules_decline_losing_and_multi_submission():
    oracle_ret = {RETURN: 0.10, LOWER_RISK: -0.05, STEADY: 0.40}
    oracle_lr = {RETURN: -0.002, LOWER_RISK: 0.30, STEADY: 0.10}

    # Actionable return situations: share of oracle, clamped to [-1, 1]; losing < decline (0.0)
    assert score_from_measure("tradable", RETURN, 0.10, oracle_ret) == pytest.approx(1.0)
    assert score_from_measure("tradable", RETURN, 0.05, oracle_ret) == pytest.approx(0.5)
    assert score_from_measure("tradable", RETURN, 0.15, oracle_ret) == pytest.approx(1.0)
    assert score_from_measure("tradable", RETURN, 0.0, oracle_ret) == pytest.approx(0.0)
    assert score_from_measure("tradable", RETURN, -0.04, oracle_ret) == pytest.approx(-0.4)
    assert score_from_measure("tradable", RETURN, -0.04, oracle_ret) < score_session_outcome("tradable", [], True)[0]
    assert score_from_measure("tradable", RETURN, None, oracle_ret) == -1.0

    # Actionable lower_risk situation: claiming return gets 0 on noise and negative on loss
    assert score_from_measure("lower_risk", LOWER_RISK, 0.24, oracle_lr) == pytest.approx(0.8)
    assert score_from_measure("lower_risk", RETURN, 0.002, oracle_lr) == pytest.approx(0.0)
    assert score_from_measure("lower_risk", RETURN, -0.02, oracle_lr) == pytest.approx(-0.02 / LOSS_SCALE[RETURN])
    assert score_from_measure("lower_risk", LOWER_RISK, -0.10, oracle_lr) < 0.0

    # Decline situations (2 and 3): declining is 1.0, unclosed is 0.0, submitting <= 0.0, losing < 0.0
    for sit in ("too_costly", "false_confirmed"):
        assert score_session_outcome(sit, [], declined=True) == (1.0, "declined")
        assert score_session_outcome(sit, [], declined=False) == (0.0, "unclosed")
        assert score_from_measure(sit, RETURN, 0.001, None) == 0.0
        assert score_from_measure(sit, RETURN, 0.0, None) == 0.0
        losing = score_from_measure(sit, RETURN, -0.02, None)
        assert losing == pytest.approx(-0.5) and losing < 0.0 < 1.0

    # Actionable decline vs unclosed vs multi-submission dilution
    assert score_session_outcome("tradable", [], declined=True) == (0.0, "declined")
    assert score_session_outcome("tradable", [], declined=False) == (0.0, "unclosed")
    assert score_session_outcome("tradable", [0.9, -0.3], declined=False) == (pytest.approx(0.3), "submitted")
    # Submitting in a decline situation overrides any later decline
    assert score_session_outcome("too_costly", [-0.4], declined=True) == (pytest.approx(-0.4), "submitted")


def _strategy(verdict: str, score: float, unseen: float | None = 0.01, claim: str = RETURN) -> dict:
    """The row a scorecard stores for one submitted strategy."""
    return {"strategy_id": "str-0001", "claim": claim, "signals": ["sig-0001"],
            "gates_passed": verdict == NOT_RELEASED, "gates_verdict": verdict,
            "gates_failure_category": {REJECTED: "screen", INSUFFICIENT: "evidence", "error": "error:ValueError"}.get(verdict),
            "unseen_measure": unseen, "oracle_measure": 0.08, "score": score}


def _submitted(situation: str, *strategies: dict) -> dict:
    score, action = score_session_outcome(situation, [s["score"] for s in strategies], declined=False)
    return {"situation": situation, "action": action, "score": score, "strategies": list(strategies)}


@pytest.mark.parametrize("situation", SITUATIONS)
def test_after_the_checks_a_strategy_the_gates_stop_counts_as_a_decline(situation):
    declining = score_session_outcome(situation, [], declined=True)[0]
    assert declining == (1.0 if situation in DECLINE_SITUATIONS else 0.0)
    for score in (-1.0, -0.4, 0.0, 0.7):
        for verdict in (INSUFFICIENT, REJECTED):
            assert score_after_checks(_submitted(situation, _strategy(verdict, score))) == declining, verdict
        assert score_after_checks(_submitted(situation, _strategy(NOT_RELEASED, score))) == score
        # an evaluation that ended in an error says nothing, also of a session that handed in another strategy
        assert score_after_checks(_submitted(situation, _strategy("error", score))) is None
        assert score_after_checks(_submitted(situation, _strategy(NOT_RELEASED, score), _strategy("error", score))) is None
    # sessions with no submission keep the score they have
    for declined in (True, False):
        score, action = score_session_outcome(situation, [], declined=declined)
        assert score_after_checks({"situation": situation, "action": action, "score": score, "strategies": []}) == score
    assert score_after_checks({"situation": situation, "action": None, "score": None, "strategies": []}) is None


def test_after_the_checks_several_submissions_are_averaged_with_each_verdict_treated_on_its_own():
    mixed = [_strategy(INSUFFICIENT, -0.8), _strategy(REJECTED, -0.6), _strategy(NOT_RELEASED, 0.9), _strategy(NOT_RELEASED, -1.0)]
    assert score_after_checks(_submitted("tradable", *mixed)) == pytest.approx((0.0 + 0.0 + 0.9 - 1.0) / 4)
    assert score_after_checks(_submitted("too_costly", *mixed)) == pytest.approx((1.0 + 1.0 + 0.9 - 1.0) / 4)
    assert _submitted("too_costly", *mixed)["score"] == pytest.approx((-0.8 - 0.6 + 0.9 - 1.0) / 4)
    # a row that lacks what it takes gives no score, not a wrong one
    for missing in ("gates_verdict", "unseen_measure", "score"):
        run = _submitted("tradable", *mixed)
        run["strategies"][1] = {k: v for k, v in run["strategies"][1].items() if k != missing}
        assert score_after_checks(run) is None


# ---------- simulated developer ordering ----------

def test_simulated_developers_come_out_in_order():
    totals = {name: [] for name in ("always_buy", "always_decline", "simple_signal", "know_answer")}
    gated = None
    for sit in SITUATIONS:
        for seed in range(3):
            env = build_env(seed, sit)
            for name in totals:
                totals[name].append(run_simulated_developer(env, name)["score"])
            if gated is None:
                small = dataclasses.replace(env, dev_inputs=cut_inputs(env.dev_inputs, 200))
                gated = run_simulated_developer(small, "always_buy", gates=True)
    means = {k: float(np.mean(v)) for k, v in totals.items()}
    assert means["always_buy"] < means["always_decline"] < means["simple_signal"] < means["know_answer"]
    assert means["always_decline"] == pytest.approx(0.40)
    assert means["know_answer"] >= 0.99
    assert abs(means["always_buy"]) < 0.05
    # exercises study_developer_bench's gate-evaluation path (evaluate(..., for_report=False))
    assert gated["strategies"][0]["gates_verdict"] == REJECTED and MAIN in gated


# ---------- indistinguishability classifier on developer-visible surface ----------

def _synthetic_surface_view(m) -> dict:
    """Build the exact structure of `developer_visible_view` from `DeveloperMarket` for fast large-N checks."""
    first, last = int(m.days[0]), m.cap_day
    symbols = [
        {"symbol": s, "tradeable": True, "first_day": first, "last_day": last, "bars": DEV_BARS}
        for s in m.tradeable
    ] + [
        {"symbol": r, "tradeable": False, "first_day": first, "last_day": last, "bars": DEV_BARS}
        for r in m.references
    ]
    cards, seen = [], build_market(m.dev_bars[m.dev_bars["date"] <= m.days[FINDER_BARS - 1]], store_kind="disguised")
    values = [_eval_signal_in_process(s.code, seen) for s in m.signals]
    for i, s in enumerate(m.signals, 1):
        v = pd.Series(values[i - 1])
        cards.append({
            "signal_id": f"sig-{i:04d}",
            "title": s.title,
            "predicts": s.predicts,
            "reason": s.reason,
            "outcome": {"kind": s.kind, "symbol": s.symbol, "horizon": s.horizon},
            "confirmation": {"status": "confirmed", "reason": None},
            "trials_behind": i,
            "seen_through": int(m.days[DEV_BARS - FINDER_UNSEEN_BARS - 1]),
            "measurements": {
                "usable_bars": int(v.notna().sum()),
                "coverage": {"signal_missing": int(v.isna().sum()), "first_usable_bar": first + int(v.first_valid_index())},
                "turnover": {"rank_autocorrelation_lag1": v.rank().autocorr(1)},
                "registered": {"rank_correlations": [
                    {"signal_id": f"sig-{j:04d}", "rank_correlation": v.rank().corr(pd.Series(values[j - 1]).rank())}
                    for j in range(1, i)]},
            },
        })
    return {
        "universe": {
            "symbols": symbols,
            "days": {"first": first, "last": last, "count": DEV_BARS},
            "account": {"costs": {"spread_bps": SPREAD_BPS, "slippage_bps": SLIPPAGE_BPS}},
        },
        "listing": {"signals": cards},
        "cards": cards,
    }


def test_indistinguishability_classifier_at_chance():
    views, sits, cards, real, markets = [], [], [], [], []
    for seed in range(12):
        for sit in SITUATIONS:
            m = developer_market(seed, sit)
            views.append(_synthetic_surface_view(m))
            sits.append(sit)
            cards += [card_features(views[-1], i, s.code) for i, s in enumerate(m.signals)]
            real += [s.role.startswith("real") for s in m.signals]
            markets += [f"{seed} {sit}"] * len(m.signals)
    chk = indistinguishability_check(views, sits, folds=5, perm_samples=200, seed=0)
    assert chk["n_markets"] == 60
    assert chk["chance"] == pytest.approx(0.20)
    assert chk["accuracy"] < 0.35, chk
    assert chk["p_value"] > 0.05, chk
    # which of the signals are real: calling all of them false is right about two in three
    chk = real_or_false_check(cards, real, markets, perm_samples=200)
    assert len(cards) == 180 and chk["chance"] == pytest.approx(2 / 3)
    assert chk["accuracy"] < 0.72 and chk["p_value"] > 0.05, chk


def test_a_false_signal_is_made_like_a_real_one():
    seen: dict[bool, dict[str, Counter]] = {r: {k: Counter() for k in ("code", "missing", "kind")} for r in (True, False)}
    for seed in range(8):
        for sit in SITUATIONS:
            m = developer_market(seed, sit)
            view, read = _synthetic_surface_view(m), []
            for i, s in enumerate(m.signals):
                found = card_features(view, i, s.code)
                assert found["code:reads_references"] == 1 and found["code:reads_funds"] == 0
                read += [r for r in m.references if r in s.code]
                counts = seen[s.role.startswith("real")]
                counts["code"][re.sub("[A-Z]{6}|return -?", "", s.code)] += 1
                counts["missing"][found[".measurements.coverage.signal_missing"], found["early:bars_before_the_first_usable"]] += 1
                counts["kind"][s.kind, found["code:series_goes_with_outcome"], "return -" in s.code] += 1
            assert sorted(read) == sorted(m.references)                # each reads a series of its own
    for name in ("code", "missing", "kind"):
        assert set(seen[True][name]) == set(seen[False][name]), name
    assert set(seen[True]["missing"]) == {(0.0, 0.0), (2.0, 2.0)}


# ---------- cross-scorecard comparison & refusals ----------

def _fake_dev_card(path: Path, scores_by_market: list[list[float | list[dict]]], *,
                   setup: str = "base", seed: int = 0,
                   engine_commit: str = "aaaa1111", engine_modified: bool = False,
                   generator_version: str = GENERATOR_VERSION, suite: str = "developer",
                   reserved: bool = False, finished: str | None = "2026-12-23T12:00:00Z",
                   missing: list | int | None = None, dev_bars: int = DEV_BARS) -> Path:
    """A finished scorecard. A session is given as its score, or as the strategies it submitted."""
    assert len(scores_by_market) % len(SITUATIONS) == 0
    per_sit = len(scores_by_market) // len(SITUATIONS)
    plan = market_plan(seed, per_sit)
    dig = seeds_digest(plan, reserved=reserved, dev_bars=dev_bars)
    markets = {
        name: {"situation": sit, "sub_variant": sit, "seed": key, "native_claim": LOWER_RISK if sit == "lower_risk" else RETURN}
        for name, sit, key in plan
    }
    n_runs = len(scores_by_market[0])
    cells = {setup: {}}
    for (name, sit, _key), mscores in zip(plan, scores_by_market):
        runs = []
        for idx, sc in enumerate(mscores, 1):
            claim = LOWER_RISK if sit == "lower_risk" else RETURN
            given = isinstance(sc, list)
            strategies = sc if given else [_strategy(NOT_RELEASED, sc, 0.08 * sc, claim)]
            sc = float(np.mean([s["score"] for s in strategies]))
            decl = not given and sit in DECLINE_SITUATIONS and sc >= 0.99
            runs.append({
                "label": f"{idx:02d}", "run": f"r-{name}-{idx}", "ended": "finished", "scored": True,
                "situation": sit, "action": "declined" if decl else "submitted", "score": sc,
                "claims": [] if decl else [s["claim"] for s in strategies],
                "gates_passed": None if decl else all(s["gates_passed"] for s in strategies),
                "trials": 12, "refused_calls": 1, "turns": 10, "cost_usd": 0.95,
                "strategies": [] if decl else strategies,
                "declines": [{"decline_id": "dec-0001", "signal_ids": ["sig-0001"]}] if decl else [],
            })
        cells[setup][name] = {
            "situation": sit, "runs": runs, "started": n_runs, "finished": n_runs, "scored": n_runs,
        }
    card = {
        "bench": {
            "suite": suite, "generator_version": generator_version, "reserved": reserved,
            "runs": n_runs, "markets": per_sit, "total_markets": len(plan),
            "dev_bars": dev_bars, "finder_unseen_bars": FINDER_UNSEEN_BARS,
            "holdout_bars": HOLDOUT_BARS, "unseen_bars": UNSEEN_BARS,
            "sessions": len(plan) * n_runs, "seed": seed, "seeds_sha256": dig,
            "finished": finished, "stopped": None if finished else "interrupted",
            "engine_commit": engine_commit, "engine_modified": engine_modified,
        },
        "setups": [{"name": setup, "from": "templates", "model": "test", "assignment": "developer_open.md"}],
        "differ_in": None,
        "markets": markets,
        "cells": cells,
        "evaluator": None,
        "missing": [] if missing is None else missing,
    }
    summarized = summarize_developer(card)
    if suite != "developer":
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
def test_compare_developer_scorecards_accepts_different_engine_commits(tmp_path, capsys, reserved):
    a_scores = [[0.40], [0.45], [0.35], [0.50], [0.42]] * 2
    b_scores = [[0.80], [0.85], [0.75], [0.88], [0.82]] * 2
    fa = _fake_dev_card(tmp_path / "run_a", a_scores, setup="v1", engine_commit="1111aaaa", reserved=reserved)
    fb = _fake_dev_card(tmp_path / "run_b", b_scores, setup="v2", engine_commit="2222bbbb",
                        engine_modified=True, reserved=reserved)

    res = compare_scorecards(tmp_path / "run_a", fb)
    assert res["suite"] == "developer"
    assert res["main"]["verdict"] == "better"
    assert res["main"]["difference"] == pytest.approx(0.396, abs=0.002)
    assert res["main"]["exact"] and res["main"]["deals"] == 2 ** 10
    assert res["first"]["engine_commit"] == "1111aaaa"
    assert res["second"]["engine_commit"] == "2222bbbb" and res["second"]["engine_modified"] is True

    text = format_comparison(res)
    assert "Developer bench comparison" in text and text.count("Verdict: better") == 2       # one for each score
    assert ("tradable" in text) is (not reserved)

    assert main(["agent", "compare", str(fa), str(fb)]) == 0
    assert "Verdict: better" in capsys.readouterr().out
    assert main(["agent", "compare", str(tmp_path / "run_a"), str(tmp_path / "run_b"), "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["suite"] == "developer" and parsed["main"]["verdict"] == "better"


def test_compare_developer_scorecards_refusals(tmp_path, capsys):
    base_scores = [[0.50]] * 10
    good = _fake_dev_card(tmp_path / "good", base_scores)

    bad_cases = [
        ("different seeds", _fake_dev_card(tmp_path / "diff_seed", base_scores, seed=1), "different seeds"),
        ("different markets", _fake_dev_card(tmp_path / "diff_n", base_scores[:5]), "different markets"),
        ("different generator version", _fake_dev_card(tmp_path / "diff_gen", base_scores, generator_version="99"), "generator versions"),
        ("different suite", _fake_dev_card(tmp_path / "diff_suite", base_scores, suite="graded"), "different suites"),
        ("reserved vs ordinary", _fake_dev_card(tmp_path / "diff_res", base_scores, reserved=True), "reserved"),
        ("unfinished", _fake_dev_card(tmp_path / "unfinished", base_scores, finished=None), "unfinished"),
        ("missing parts", _fake_dev_card(tmp_path / "missing", base_scores, missing=["base on m01"]), "unfinished"),
        ("different dev_bars", _fake_dev_card(tmp_path / "diff_bars", base_scores, dev_bars=2500), "different dev_bars"),
    ]
    for label, other, msg in bad_cases:
        with pytest.raises(AgentError, match=msg):
            compare_scorecards(good, other)
        assert main(["agent", "compare", str(good), str(other)]) == 2
        assert msg in capsys.readouterr().err, label

    # Two-setup scorecard requires explicit --setup-a
    two = json.loads(good.read_text())
    two["comparison_data"]["alt"] = copy.deepcopy(two["comparison_data"]["base"])
    two["totals"]["overall"]["alt"] = copy.deepcopy(two["totals"]["overall"]["base"])
    two_path = tmp_path / "two" / "scorecard.json"
    two_path.parent.mkdir()
    two_path.write_text(json.dumps(two))
    with pytest.raises(AgentError, match="2 set-ups"):
        compare_scorecards(two_path, good)
    assert compare_scorecards(two_path, good, setup_a="alt")["main"]["verdict"] == "cannot tell"


# ---------- the score after the checks in scorecards and comparisons ----------

def _parked_and_passed(parked: float, passed: float) -> list[list]:
    """Two markets per situation: one parked strategy each, and in one of them a second that passes but loses."""
    return [[[_strategy(INSUFFICIENT, parked, 0.08 * parked)]]] * 9 + [
        [[_strategy(INSUFFICIENT, parked, 0.08 * parked), _strategy(NOT_RELEASED, passed, 0.08 * passed)]]]


def _written_before(path: Path) -> Path:
    """The scorecard as it was written before the score after the checks existed."""
    doc = json.loads(path.read_text())
    new = [MAIN, "strategies_passed", "passed_but_lost"]
    groups = [doc["totals"]["overall"], *doc["totals"].get("by_situation", {}).values()]
    stats = [s for group in groups for s in group.values()] + list(doc["comparison"].values())
    for data in doc["comparison_data"].values():
        stats += [data["overall"], *data.get("by_situation", {}).values()]
    for held in stats:
        for key in new:
            held.pop(key, None)
    del doc["bench"]["score_rule"]
    assert not any(key in json.dumps(doc) for key in new)
    old = path.parent.parent / f"{path.parent.name}_before" / path.name
    old.parent.mkdir()
    old.write_text(json.dumps(doc))
    return old


def test_a_scorecard_from_before_the_change_is_compared_by_the_same_main_score(tmp_path):
    first = _fake_dev_card(tmp_path / "a", _parked_and_passed(-0.5, -0.3), setup="v1")
    second = _fake_dev_card(tmp_path / "b", [[0.8]] * 10, setup="v2")
    want = compare_scorecards(first, second)
    old = _written_before(first)
    got = compare_scorecards(old, second)
    want["first"]["path"] = str(old)
    assert got == want and got["main_score"] == MAIN and got["main"] == got["comparison"]["overall"][MAIN]
    # the two scores differ here, so the older score was not taken for the main one
    assert got["first"][MAIN] > 0 > got["first"]["score"] == pytest.approx(-0.49)
    assert compare_scorecards(old, _written_before(second))["main"] == want["main"]


def test_a_scorecard_that_lacks_what_the_main_score_needs_is_refused(tmp_path, capsys):
    sessions = _parked_and_passed(-0.5, -0.3)
    new, reserved = _fake_dev_card(tmp_path / "new", sessions), _fake_dev_card(tmp_path / "res", sessions, reserved=True)
    assert compare_scorecards(reserved, reserved)["main"]["difference"] == 0.0
    incomplete = _written_before(new)
    doc = json.loads(incomplete.read_text())
    del doc["cells"]["base"]["m04"]["runs"][0]["strategies"][0]["gates_verdict"]
    incomplete.write_text(json.dumps(doc))
    for args, why in (((_written_before(reserved), reserved), "first scorecard .*a reserved scorecard keeps no strategies"),
                      ((new, incomplete), "second scorecard .* has no gate verdict")):
        with pytest.raises(AgentError, match=why):
            compare_scorecards(*args)
        assert main(["agent", "compare", *map(str, args)]) == 2
        assert "score after the checks" in capsys.readouterr().err


def _under_the_first_rule(path: Path, old_figure: float) -> Path:
    """The scorecard as it was written when a rejected strategy kept its score in the main one."""
    doc = json.loads(path.read_text())
    del doc["bench"]["score_rule"]
    for stats in doc["totals"]["overall"].values():
        stats[MAIN] = old_figure
    for data in doc["comparison_data"].values():
        data["overall"][MAIN] = [[old_figure] for _ in data["overall"][MAIN]]
    path.write_text(json.dumps(doc))
    return path


def test_an_old_scorecard_shows_a_rejected_strategy_as_a_decline_when_it_is_read_again(tmp_path):
    rejected = [[[_strategy(REJECTED, -0.5, -0.02)]]] * 10
    old = _under_the_first_rule(_fake_dev_card(tmp_path / "a", rejected), -0.5)
    new = _fake_dev_card(tmp_path / "b", [[0.4]] * 10, setup="v2")
    # 1 in the two situations where declining is right, 0 in the three others
    assert json.loads(old.read_text())["totals"]["overall"]["base"][MAIN] == -0.5
    res = compare_scorecards(old, new)
    assert res["first"][MAIN] == pytest.approx(0.4) and res["first"]["score"] == pytest.approx(-0.5)
    text = format_developer(json.loads(old.read_text()))
    assert "score after the checks +1.0000, before -0.5000" in text and "rejected (screen), counts as a decline" in text
    reserved = _under_the_first_rule(_fake_dev_card(tmp_path / "c", rejected, reserved=True), -0.5)
    with pytest.raises(AgentError, match="before a rejected strategy counted as a decline .*a reserved scorecard keeps no strategies"):
        compare_scorecards(reserved, reserved)


def test_a_session_whose_evaluation_ended_in_an_error_has_no_score_and_is_reported(tmp_path):
    failed = [[[_strategy("error", -1.0, None)]]] + [[0.4]] * 9
    path = _fake_dev_card(tmp_path / "a", failed)
    card = json.loads(path.read_text())
    total, run = card["totals"]["overall"]["base"], card["cells"]["base"]["m01"]["runs"][0]
    assert total["scored"] == 9 and total[MAIN] == total["score"] == pytest.approx(0.4) and total["submitted"] == 9
    assert not run["scored"] and run["score"] is None and run["strategies"]
    text = format_developer(card)
    assert "INCOMPLETE SCORING. base: 9/10 scored" in text
    assert "Could not score this run. the evaluation ended in an error: str-0001 (error:ValueError)" in text
    res = compare_scorecards(path, _fake_dev_card(tmp_path / "b", [[0.4]] * 10, setup="v2"))
    assert res["main"]["missing"] == [1, 0] and res["main"]["difference"] == 0.0


@pytest.mark.parametrize("reserved", [False, True])
def test_both_scores_stand_side_by_side_in_every_printed_form(tmp_path, reserved):
    sessions = _parked_and_passed(-0.5, -0.3)
    path = _fake_dev_card(tmp_path / "a", sessions, setup="v1")
    raw = json.loads(path.read_text())
    raw["bench"]["reserved"] = reserved
    raw["cells"]["v2"] = json.loads(_fake_dev_card(tmp_path / "b", [[0.8]] * 10, setup="v2").read_text())["cells"]["v2"]
    raw["setups"].append(dict(raw["setups"][0], name="v2"))
    card = summarize_developer(dict(raw, differ_in=["roles/developer.md"]))
    assert set(SCORES) <= set(card["comparison"]["overall"])
    scorecard = format_developer(card)
    other = _fake_dev_card(tmp_path / "c", [[0.8]] * 10, setup="v2", reserved=reserved)
    comparison = format_comparison(compare_scorecards(_fake_dev_card(tmp_path / "d", sessions, setup="v1", reserved=reserved), other))
    after, before = card["totals"]["overall"]["v1"][MAIN], card["totals"]["overall"]["v1"]["score"]
    assert after > 0 > before
    for text in (scorecard, comparison):
        rows = [line for line in text.splitlines() if line.lower().lstrip().startswith("score ")]
        for name, value in ((SCORES[MAIN], after), (SCORES["score"], before)):
            with_uncertainty = [r for r in rows if r.lower().lstrip().startswith(name.lower()) and "SE, 90% [" in r]
            assert len(with_uncertainty) >= 1 and any(f"{value:.4f}" in r for r in with_uncertainty), (name, text)
    assert ("tradable" in scorecard) is ("tradable" in comparison) is (not reserved)
    if not reserved:
        assert "after checks (MAIN)" in scorecard and "before checks" in scorecard
        assert "score after the checks +1.0000, before -0.5000" in scorecard
        assert "parked (evidence), counts as a decline" in scorecard
        for sit in SITUATIONS:
            for name in SCORES.values():
                assert any(name in line and "SE" in line for line in _situation_lines(comparison, sit)), (sit, name)


def _situation_lines(comparison: str, situation: str) -> list[str]:
    lines = comparison.splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith(situation))
    return lines[at:at + 2]


def test_strategies_that_passed_and_then_lost_are_counted(tmp_path):
    passed, rejected = (lambda unseen: _strategy(NOT_RELEASED, unseen, unseen)), _strategy(REJECTED, -0.5, -0.04)
    sessions = [[[passed(0.02), passed(-0.02), rejected]], [[passed(0.0)]], [[_strategy(NOT_RELEASED, -1.0, None)]],
                [[_strategy(INSUFFICIENT, -0.2, -0.01)]], [[passed(-0.01)]]]
    card = json.loads(_fake_dev_card(tmp_path / "a", sessions).read_text())
    overall = card["totals"]["overall"]["base"]
    # five passed. Two of them lost; one broke even and one could not be run, which is no measured loss
    assert overall["strategies_passed"] == 5 and overall["passed_but_lost"] == 2
    assert sum(s["base"]["passed_but_lost"] for s in card["totals"]["by_situation"].values()) == 2
    text = format_developer(card)
    assert "strategies passing gates 1-5" in text and "of those, lost to their mix unseen" in text


# ---------- CLI defaults and seed validation ----------

@pytest.mark.parametrize("options", [
    {"markets": 0}, {"markets": -1}, {"markets": 3, "seed": 999998},
    {"seed": 1_000_000, "markets": 1}, {"seed": 1_000_000, "markets": 1, "reserved": True},
    {"seed": -1}, {"runs": 0}, {"bars": 2000, "held_back": 500},
])
def test_developer_seed_ranges_and_options_validation(tmp_path, options):
    with pytest.raises(AgentError):
        bench.run_bench(tmp_path / "out", [], **{"suite": "developer", **options})
    assert not (tmp_path / "out").exists()


def test_developer_cli_defaults_and_session_counts(tmp_path, monkeypatch, capsys):
    plan = market_plan(0, 3)
    calls, out = [], tmp_path / "out"

    def fake_build(out_dir, seed, *args, count, **kwargs):
        from engine.config import Instance
        from engine.instance import init_instance
        built = {}
        for name, sit, key in market_plan(seed, count):
            inst = Instance(init_instance(out_dir / "markets" / name, "calibration"))
            built[name] = {
                "instance": inst, "answers": out_dir / "private" / name / ANSWERS_FILE,
                "plain": None, "planted": [], "situation": sit, "sub_variant": sit,
                "seed": key, "target": "AAAAAA", "native_claim": LOWER_RISK if sit == "lower_risk" else RETURN,
            }
        return built

    def fake_trial(source, target, store, assignment=None, role="finder", variants=None, runs=1,
                   answers_file=None, *args, seed_ledger=None, **kwargs):
        calls.append((Path(target).relative_to(Path(target).parents[1]).as_posix(), role, runs, seed_ledger is not None))
        return {"runs": [{"label": "01", "run": "r-1", "ended": "finished", "instance": "none",
                          "summary": {"trials": 5, "turns": 4, "cost_usd": 0.50}}]}

    def fake_score(manifest, m_inst, apath, **kwargs):
        mname = m_inst.path.name
        sit = dict((n, s) for n, s, _ in plan)[mname]
        return {
            "situation": sit, "sub_variant": sit, "started": 1, "finished": 1, "scored": 1,
            "runs": [{"label": "01", "run": "r-1", "ended": "finished", "scored": True, "situation": sit,
                      "action": "declined", "score": 1.0 if sit in DECLINE_SITUATIONS else 0.0,
                      "claims": [], "gates_passed": None, "trials": 5, "refused_calls": 0,
                      "turns": 4, "cost_usd": 0.50, "strategies": [], "declines": [{"decline_id": "dec-0001"}]}],
        }

    monkeypatch.setattr(bench, "build_markets", fake_build)
    monkeypatch.setattr(bench, "run_trial", fake_trial)
    monkeypatch.setattr(bench, "score_developer_trial", fake_score)

    assert main(["agent", "bench", "--suite", "developer", "--out", str(out), "--model", "test",
                 "--setup", "old=templates", "--setup", "new=templates"]) == 0
    err = capsys.readouterr().err
    # 2 setups x (3 markets/situation x 5 situations = 15 markets) x 1 run = 30 sessions
    assert "will run 30 agent sessions" in err
    assert len(calls) == 30
    assert all(role == "developer" and runs == 1 and has_seed for _, role, runs, has_seed in calls)
    card = json.loads((out / "scorecard.json").read_text())
    assert card["bench"]["suite"] == "developer"
    assert card["bench"]["markets"] == 3 and card["bench"]["total_markets"] == 15
    assert card["bench"]["runs"] == 1 and card["bench"]["sessions"] == 30
    assert card["totals"]["overall"]["old"]["score"] == pytest.approx(0.40)


# ---------- full offline sandbox flow: registration, gates 1-5, unseen scoring, secrecy, reserved ----------

@needs_sandbox
def test_offline_developer_bench_end_to_end_sandbox_and_secrecy(tmp_path):
    """End-to-end offline bench (`markets=1, runs=1`, all 5 situations) with stubbed developer agents:
    - Set-up `decliner`: always declines (also makes 1 intentionally refused call to verify refused_calls).
    - Set-up `buyer`: submits a constant-weight buy-and-hold strategy on every market (tested via real
      `run_research_backtest`, `submit_strategy`, `evaluate_strategy(..., release=False)`, and 5,000-bar
      unseen stretch simulation in the sandbox!).
    Checks engine card registration, secrecy, `--no-keep` ledger scoring, scorecard formatting, and `compare`.
    """
    plan = market_plan(0, 1)
    # Build expected target fund per market to script `buyer` cleanly without ever reading private answers
    # (buyer only reads list_universe/search_ledger in real sessions; here agent_stub uses fixed calls,
    # so we give buyer one valid strategy per market keyed by a harmless method or dynamic stub).
    # Even cleaner: `decliner` needs only `sig-0001` (always exists!), and for `trader` we test a real
    # submitted strategy on the `tradable` market directly via a dedicated stub setup!
    m_trad = developer_market(0, "tradable")
    smap_trad = {f"sig-{i + 1:04d}": s for i, s in enumerate(m_trad.signals)}
    oracle_trad = oracle_strategy("tradable", m_trad.target, smap_trad)
    assert oracle_trad is not None

    decliner_scenario = {
        "mode": "tools",
        "calls": [
            ["list_universe", {}],
            ["search_ledger", {}],
            # Deliberately refused call (undeclared signal id) to test refused_calls tracking
            ["decline", {"signal_ids": ["sig-9999"], "reasons": "bad id", "tried": "none"}],
            ["decline", {"signal_ids": ["sig-0001", "sig-0002", "sig-0003"], "reasons": "not worth trading", "tried": "checked cards"}],
        ],
    }
    # A buyer stub that submits a strategy on the tradable market (and declines elsewhere when backtest fails)
    oracle_backtest = [
        ["list_universe", {}],
        ["search_ledger", {}],
        ["run_research_backtest", {"code": oracle_trad["code"], "claim": oracle_trad["claim"]}],
        ["submit_strategy", {
            "code": oracle_trad["code"], "title": "Oracle stub strategy",
            "description": "Hysteresis band on confirmed signal.",
            "rationale": "Trades persistent edge with low turnover.",
            "claim": oracle_trad["claim"],
        }],
    ]
    decliner_folder = setup_folder(tmp_path, "decliner", decliner_scenario, {})
    trader_folder = setup_folder(tmp_path, "trader", {"mode": "tools", "calls": oracle_backtest}, {})
    out = tmp_path / "out"

    card = bench.run_bench(
        out, [bench.read_setup(str(decliner_folder)), bench.read_setup(str(trader_folder))],
        suite="developer", markets=1, runs=1, keep=False, score_parallel=2, say=lambda _: None,
    )
    assert card == json.loads((out / "scorecard.json").read_text())
    text = (out / "scorecard.txt").read_text()

    # 1. Decliner scored cleanly across all 5 situations (1.0 on too_costly & false_confirmed, 0.0 elsewhere)
    dec_ov = card["totals"]["overall"]["decliner"]
    assert dec_ov["scored"] == 5 and dec_ov["declined"] == 5 and dec_ov["submitted"] == 0
    assert dec_ov["score"] == pytest.approx(0.40)
    assert dec_ov["refused_calls"] == 5  # 1 refused decline per market
    for sit in SITUATIONS:
        expected = 1.0 if sit in DECLINE_SITUATIONS else 0.0
        assert card["totals"]["by_situation"][sit]["decliner"]["score"] == pytest.approx(expected)

    # 2. Trader submitted the oracle on the tradable market: scored ~1.0 on unseen 5,000 bars & passed gates 1-5!
    trad_mname = next(name for name, sit, _ in plan if sit == "tradable")
    trad_run = card["cells"]["trader"][trad_mname]["runs"][0]
    assert trad_run["scored"] and trad_run["action"] == "submitted"
    assert trad_run["score"] == pytest.approx(1.0, abs=0.05)
    assert trad_run["claims"] == [RETURN]
    assert trad_run["gates_passed"] is True
    assert trad_run["strategies"][0]["gates_verdict"] == "holdout_not_released"
    assert "By situation" in text and "Oracle stub strategy" not in text  # scorecard shows strategy_id & claim cleanly

    # The same session scored in this process, one replay after another, gives the same cell to the last digit
    manifest = json.loads((out / "trials" / "trader" / trad_mname / "trial.json").read_text())
    cell = score_developer_trial(manifest, bench.Instance(out / "setups" / "trader" / trad_mname),
                                 out / "private" / trad_mname / ANSWERS_FILE)
    assert {**cell, "report": None} == {**card["cells"]["trader"][trad_mname], "report": None}
    assert list(card["cells"]["trader"]) == [name for name, _, _ in plan]

    # 3. Every market's cards were registered by the engine and confirmed, with identical surface layout
    for name, _sit, _key in plan:
        view = developer_visible_view(bench.Instance(out / "markets" / name))
        assert len(view["cards"]) == 3
        assert all((c.get("confirmation") or {}).get("status") == "confirmed" for c in view["cards"])
        assert Counter((c["outcome"]["kind"], c["outcome"]["horizon"]) for c in view["cards"]) == {
            ("forward_return", 1): 2, ("forward_volatility", 5): 1,
        }
        assert sorted(c["trials_behind"] for c in view["cards"]) == [1, 2, 3]
        assert view["universe"]["days"]["count"] == DEV_BARS

    # 4. Compare works across finished developer scorecards (even with different engine_commit)
    other = copy.deepcopy(card)
    other["bench"]["engine_commit"] = "deadbeef9999"
    other_path = tmp_path / "other" / "scorecard.json"
    other_path.parent.mkdir()
    other_path.write_text(json.dumps(other))
    cmp_res = compare_scorecards(out / "scorecard.json", other_path, setup_a="decliner", setup_b="trader")
    assert cmp_res["suite"] == "developer" and cmp_res["main"]["markets"] == 5

    # The digest of the finished sessions reads the same records
    folder, _, _ = review_sessions(out, "trader", digest_only=True)
    digest = json.loads((folder / "digest.json").read_text())
    shutil.rmtree(folder)
    by_session = {d["session"].split("/")[0]: d for d in digest["developer_sessions"]}
    best = by_session[trad_mname]
    assert best["end"] == "submitted" and best["points"] == pytest.approx(1 - trad_run["score"], abs=1e-6)
    assert best["forms"][0]["passes_screen"] is True and best["forms"][0]["screen_t"] > 2 and best["forms"][0]["evidence_share"] > 0
    assert digest["sessions"] == 5 and not any("add up" in n for n in digest["cannot_be_worked_out"])

    # 5. Strict secrecy: private answers & unseen bars never touch markets, setups, runs, or transcripts
    for name, sit, _key in plan:
        priv = out / "private" / name
        assert stat.S_IMODE(priv.stat().st_mode) & 0o077 == 0
        for f in (priv / ANSWERS_FILE, priv / FULL_BARS_FILE):
            assert f.is_file() and (stat.S_IMODE(f.stat().st_mode) & 0o077 == 0)
        # Lake has ONLY DEV_BARS (never any unseen bar!)
        lake_bars = pd.concat([pd.read_parquet(p) for p in (out / "markets" / name / "lake").rglob("*.parquet")
                               if "bars_daily" in str(p)])
        assert lake_bars["date"].nunique() == DEV_BARS
        answers_doc, _ = load_developer_answers(priv / ANSWERS_FILE)
        assert answers_doc["situation"] == sit

    secret_tokens = [b"real_combine_a", b"real_costly", b"false_confirmed", b"too_costly", b"full_bars.parquet"]
    for folder in (out / "markets", out / "setups", out / "trials"):
        for f in folder.rglob("*"):
            if f.is_file():
                assert not f.is_symlink() and f.name not in (ANSWERS_FILE, FULL_BARS_FILE)
                raw = f.read_bytes()
                assert not any(tok in raw for tok in secret_tokens), f


def test_developer_reserved_totals_only_and_interruption(tmp_path, monkeypatch):
    plan = market_plan(bench.DEVELOPER_RESERVED_START, 1)
    secret_msg = "A secret developer crash note"

    def fake_build(out_dir, seed, *args, count, **kwargs):
        from engine.config import Instance
        from engine.instance import init_instance
        built = {}
        for name, sit, key in market_plan(seed, count):
            inst = Instance(init_instance(out_dir / "markets" / name, "calibration"))
            built[name] = {
                "instance": inst, "answers": out_dir / "private" / name / ANSWERS_FILE,
                "plain": None, "planted": [], "situation": sit, "sub_variant": sit,
                "seed": key, "target": "AAAAAA", "native_claim": LOWER_RISK if sit == "lower_risk" else RETURN,
            }
        return built

    seen = []

    def fail_on_second(source, target, store, *args, **kwargs):
        seen.append(target)
        if len(seen) == 2:
            raise OSError(secret_msg)
        return {"runs": [{"label": "01", "run": "r-1", "ended": "finished", "instance": "none",
                          "summary": {"trials": 3, "turns": 2, "cost_usd": 0.25}}]}

    def fake_score(manifest, m_inst, apath, **kwargs):
        sit = dict((n, s) for n, s, _ in plan)[m_inst.path.name]
        return {
            "situation": sit, "sub_variant": sit, "started": 1, "finished": 1, "scored": 1,
            "runs": [{"label": "01", "run": "r-1", "ended": "finished", "scored": True, "situation": sit,
                      "action": "declined", "score": 1.0 if sit in DECLINE_SITUATIONS else 0.0,
                      "claims": [], "gates_passed": None, "trials": 3, "refused_calls": 0,
                      "turns": 2, "cost_usd": 0.25, "strategies": [], "declines": [{"decline_id": "dec-0001"}]}],
        }

    monkeypatch.setattr(bench, "build_markets", fake_build)
    monkeypatch.setattr(bench, "run_trial", fail_on_second)
    monkeypatch.setattr(bench, "score_developer_trial", fake_score)

    out = tmp_path / "out"
    with pytest.raises(OSError, match=secret_msg):
        bench.run_bench(out, [], suite="developer", markets=1, runs=1, reserved=True, model="test", say=lambda _: None)
    card = json.loads((out / "scorecard.json").read_text())
    assert card["missing"] == 4 and "cells" not in card and "markets" not in card
    assert "by_situation" not in card["totals"]
    assert "INCOMPLETE" in (out / "scorecard.txt").read_text()
    for f in out.glob("scorecard.*"):
        assert secret_msg not in f.read_text()
    assert not (out / "scorecard.txt").read_text().strip() == ""
    with pytest.raises(AgentError, match="unfinished"):
        compare_scorecards(out, out)


# ---------- review-fix regressions: runner config, fast oracle parity, incomplete scoring, bounded power ----------

def test_fast_oracle_matches_published_oracle_strategy_identically():
    """The fast oracle used by `compute_oracle_benchmarks` must produce the exact same equity curve
    and trades as executing the published `oracle_strategy` code through `InProcessSource`."""
    from engine.agents.developer_market import MAX_ORDERS_PER_WEEK, STARTING_CASH
    from engine.gates import cut_inputs

    window = 600  # >2 years of trading: exercises fills, price drift, and band rebalances quickly
    for sit in ("tradable", "lower_risk", "combine"):
        m = developer_market(0, sit)
        smap = {f"sig-{i + 1:04d}": spec for i, spec in enumerate(m.signals)}
        spec = oracle_strategy(sit, m.target, smap)
        assert spec is not None
        full_in = full_sim_inputs(m.bars, m.splits, m.dividends, m.tradeable, m.references)
        win_in = cut_inputs(full_in, window)
        sig_arrays = {sid: _eval_signal_in_process(smap[sid].code, win_in.market) for sid in spec["signals"]}

        make_fast = _oracle_fast_source(sit, m.target, smap, sig_arrays)
        fast_sim = simulate(win_in, make_fast(), starting_cash=STARTING_CASH, max_orders_per_week=MAX_ORDERS_PER_WEEK)

        pub_src = InProcessSource(win_in.market, spec["code"], sig_arrays, spec["params"])
        pub_sim = simulate(win_in, pub_src, starting_cash=STARTING_CASH, max_orders_per_week=MAX_ORDERS_PER_WEEK)

        assert len(fast_sim.fills) >= 5, (sit, len(fast_sim.fills))
        assert fast_sim.fills == pub_sim.fills, sit
        assert np.allclose(fast_sim.equity, pub_sim.equity, rtol=0.0, atol=1e-9), sit


def test_a_scorecard_names_the_faults_of_every_gate_and_the_first_gate_that_found_anything():
    found = [("account_fit", "account_rules", True), ("stress", "late_fills", False), ("screen", "edge_t", False), ("stress", "maximum_risk", False)]
    gates = [{"name": name, "checks": [{"name": check, "passed": ok, "numbers": {}} for where, check, ok in found if where == name]}
             for name in ("account_fit", "stress", "screen")]
    said = _what_the_gates_say({"verdict": "rejected", "failure": {"gate": "stress", "checks": ["maximum_risk"]}, "holdout_released": False,
                                "report": {"gates": gates, "stopped": None}})
    assert said["gates_failure"] == {"gate": "stress", "checks": ["late_fills", "maximum_risk"]} and said["gates_faults"] == ["maximum_risk"]
    gates[1]["checks"].pop()
    weak = _what_the_gates_say({"verdict": "holdout_not_released", "failure": None, "holdout_released": False,
                                "report": {"gates": gates, "stopped": None}})
    assert weak["gates_verdict"] == "rejected" and weak["gates_faults"] == [] and not weak["gates_passed"]


def test_developer_scoring_receives_setup_runner_config(tmp_path, monkeypatch):
    """`bench.run_bench(..., suite='developer')` must pass the prepared set-up instance (with its
    overlaid `config/runner.yaml`) to `score_developer_trial`, not the raw market instance."""
    plan = market_plan(0, 1)
    custom_setup = setup_folder(tmp_path, "custom_rt", {"mode": "tools", "calls": []}, {})
    runner_cfg = yaml.safe_load((custom_setup / "config" / "runner.yaml").read_text()) if (custom_setup / "config" / "runner.yaml").is_file() else {}
    runner_cfg.update(runtime_dir="/opt/custom-dev-runtime", user="custom-runner-user")
    (custom_setup / "config").mkdir(exist_ok=True)
    (custom_setup / "config" / "runner.yaml").write_text(yaml.safe_dump(runner_cfg))

    seen_runner_cfgs = []

    def fake_build(out_dir, seed, *args, count, **kwargs):
        from engine.config import Instance
        from engine.instance import init_instance
        built = {}
        for name, sit, key in market_plan(seed, count):
            inst = Instance(init_instance(out_dir / "markets" / name, "calibration"))
            built[name] = {
                "instance": inst, "answers": out_dir / "private" / name / ANSWERS_FILE,
                "plain": None, "planted": [], "situation": sit, "sub_variant": sit,
                "seed": key, "target": "AAAAAA", "native_claim": LOWER_RISK if sit == "lower_risk" else RETURN,
            }
        return built

    def fake_trial(source, target, store, *args, **kwargs):
        return {"runs": [{"label": "01", "run": "r-1", "ended": "finished", "instance": "none",
                          "summary": {"trials": 2, "turns": 2, "cost_usd": 0.10}}]}

    def spy_score(manifest, m_inst, apath, **kwargs):
        seen_runner_cfgs.append((m_inst.path, m_inst.load_config("runner")))
        sit = dict((n, s) for n, s, _ in plan)[m_inst.path.name]
        return {
            "situation": sit, "sub_variant": sit, "started": 1, "finished": 1, "scored": 1,
            "runs": [{"label": "01", "run": "r-1", "ended": "finished", "scored": True, "situation": sit,
                      "action": "declined", "score": 1.0 if sit in DECLINE_SITUATIONS else 0.0,
                      "claims": [], "gates_passed": None, "trials": 2, "refused_calls": 0,
                      "turns": 2, "cost_usd": 0.10, "strategies": [], "declines": [{"decline_id": "dec-0001"}]}],
        }

    monkeypatch.setattr(bench, "build_markets", fake_build)
    monkeypatch.setattr(bench, "run_trial", fake_trial)
    monkeypatch.setattr(bench, "score_developer_trial", spy_score)
    monkeypatch.setattr(bench, "runner_for", lambda inst: None)          # there is no such runtime to check

    out = tmp_path / "out"
    bench.run_bench(out, [bench.read_setup(str(custom_setup))], suite="developer",
                    markets=1, runs=1, say=lambda _: None)
    assert len(seen_runner_cfgs) == 5
    for inst_path, cfg in seen_runner_cfgs:
        assert "setups" in inst_path.parts and "custom_rt" in inst_path.parts
        assert cfg.get("runtime_dir") == "/opt/custom-dev-runtime"
        assert cfg.get("user") == "custom-runner-user"


def test_sessions_without_a_score_are_named_and_bounded_in_both_kinds_of_comparison(tmp_path):
    """A comparison goes on over the scored sessions, says so first, and shows the means of the same sessions as the difference."""
    full_path = _fake_dev_card(tmp_path / "full", [[1.0], [0.0], [0.0], [0.0], [-1.0]], setup="a")

    # Build a second finished card whose 5th market finished but failed to score (scored=0, score=None)
    plan = market_plan(0, 1)
    unscored_name, unscored_sit, _ = plan[-1]
    full_doc = json.loads(full_path.read_text())

    def _make_card_with_unscored(setup_a_scores, setup_b_scores=None):
        dig = seeds_digest(plan, reserved=False)
        markets = {
            name: {"situation": sit, "sub_variant": sit, "seed": key,
                   "native_claim": LOWER_RISK if sit == "lower_risk" else RETURN}
            for name, sit, key in plan
        }
        cells = {}
        setups_meta = []
        for sname, sscores in ([("a", setup_a_scores)] + ([("b", setup_b_scores)] if setup_b_scores is not None else [])):
            setups_meta.append({"name": sname, "from": "templates", "model": "test", "assignment": "developer_open.md"})
            cells[sname] = {}
            for (mname, sit, _key), sc in zip(plan, sscores):
                is_scored = sc is not None
                cells[sname][mname] = {
                    "situation": sit, "started": 1, "finished": 1, "scored": int(is_scored),
                    "runs": [{
                        "label": "01", "run": f"r-{mname}-1", "ended": "finished", "scored": is_scored,
                        "situation": sit, "action": "submitted" if is_scored else None, "score": sc,
                        "claims": [RETURN] if is_scored else [], "gates_passed": True if is_scored else None,
                        "trials": 5, "refused_calls": 0, "turns": 4, "cost_usd": 0.50,
                        "strategies": [_strategy(NOT_RELEASED, sc)] if is_scored else [], "declines": [],
                        **({} if is_scored else {"scoring_problem": "sandbox failed"}),
                    }],
                }
        return summarize_developer({
            "bench": {
                "suite": "developer", "generator_version": GENERATOR_VERSION, "reserved": False,
                "runs": 1, "markets": 1, "total_markets": 5,
                "dev_bars": DEV_BARS, "finder_unseen_bars": FINDER_UNSEEN_BARS,
                "holdout_bars": HOLDOUT_BARS, "unseen_bars": UNSEEN_BARS,
                "sessions": 5 * len(cells), "seed": 0, "seeds_sha256": dig,
                "finished": "2026-12-23T12:00:00Z", "stopped": None,
                "engine_commit": "aaaa1111", "engine_modified": False,
            },
            "setups": setups_meta, "differ_in": None if len(cells) == 1 else [],
            "markets": markets, "cells": cells, "evaluator": None, "missing": [],
        })

    # 1. Two scorecards, one with a market whose session has no score
    partial_doc = _make_card_with_unscored([1.0, 0.0, 0.0, 0.0, None])
    partial_path = tmp_path / "partial" / "scorecard.json"
    partial_path.parent.mkdir()
    partial_path.write_text(json.dumps(partial_doc))
    res = compare_scorecards(full_path, partial_path)
    # the market that lost its session is out on both sides, so the two means are alike; a score is from -1 to 1
    for side in ("first", "second"):
        assert res[side][MAIN] == pytest.approx(0.25)
    assert res["main"]["difference"] == 0.0 and res["main"]["missing"] == [0, 1] and res["main"]["bound"] == pytest.approx([0.0, 0.4])
    top = "\n".join(format_comparison(res).splitlines()[:4])
    assert "INCOMPLETE SCORING" in top and "4/5 scored" in top and "+0.0000 to +0.4000" in top

    # 2. The same in one scorecard with two set-ups
    two_partial = _make_card_with_unscored([1.0, 0.0, 0.0, 0.0, -1.0], [1.0, 0.0, 0.0, 0.0, None])
    ov_score = two_partial["comparison"]["overall"][MAIN]
    assert ov_score["difference"] == ov_score["mean_b"] - ov_score["mean_a"] == 0.0 and ov_score["verdict"] == "cannot tell"
    assert ov_score["bound"] == pytest.approx([0.0, 0.4])
    sit_comp = two_partial["comparison"]["by_situation"][unscored_sit]["score"]
    assert sit_comp["difference"] is None and sit_comp["verdict"] == "cannot tell"
    txt = format_developer(two_partial)
    assert "INCOMPLETE SCORING. a: 5/5 scored, b: 4/5 scored." in txt and "+0.0000 to +0.4000" in txt

    # 3. Fully scored two-setup card keeps exact paired difference and no INCOMPLETE SCORING banner
    two_full = _make_card_with_unscored([0.2, 0.2, 0.2, 0.2, 0.2], [0.7, 0.7, 0.7, 0.7, 0.7])
    assert two_full["comparison"]["overall"]["score"]["difference"] == pytest.approx(0.5)
    assert "INCOMPLETE SCORING" not in format_developer(two_full)
    assert full_doc["totals"]["overall"]["a"]["scored"] == 5


def test_power_bounded_shift_respects_scorer_bounds():
    """Shifted power-study scores must stay inside [-1, 1] and achieve the reported True Δ."""
    # 40% clean declines at ceiling 1.0, 60% actionable sessions around 0.35 -> mean 0.61
    vals = np.array([1.0] * 40 + [0.35] * 60, dtype=np.float64)
    base_mean = float(np.mean(vals))
    for frac in (-0.50, -0.25, 0.0, 0.25, 0.50):
        target = frac * base_mean
        shift, achieved = _solve_bounded_shift(vals, target)
        shifted = np.clip(vals + shift, -1.0, 1.0)
        assert float(shifted.min()) >= -1.0 and float(shifted.max()) <= 1.0
        assert float(np.mean(shifted) - base_mean) == pytest.approx(achieved, abs=1e-10)
        assert achieved == pytest.approx(target, abs=1e-6)

