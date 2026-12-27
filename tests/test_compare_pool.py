"""Tests for pooling several benchmark runs per side in `research agent compare`."""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest

from engine.agents import AgentError, bench
from engine.agents.bench import Setup, read_setup, run_bench, setup_fingerprint
from engine.agents.developer_market import DEV_BARS, FINDER_UNSEEN_BARS, GENERATOR_VERSION as DEV_GEN, HOLDOUT_BARS, SITUATIONS, UNSEEN_BARS, market_plan
from engine.agents.developer_scorecard import MAIN, seeds_digest as dev_seeds_digest, summarize_developer
from engine.agents.earlier_market import (DEV_BARS as E_DEV_BARS, FINDER_UNSEEN_BARS as E_FINDER_UNSEEN,
                                          GENERATOR_VERSION as E_GEN, HOLDOUT_BARS as E_HOLDOUT, ROOM,
                                          UNSEEN_BARS as E_UNSEEN, SUITE as EARLIER_SUITE, market_plan as earlier_plan)
from engine.agents.failed_calls import KEY as FAILED_CALLS, CallWatch
from engine.agents.graded_market import GENERATOR_VERSION as GRADED_GEN, TIERS
from engine.agents.graded_scorecard import compare_scorecards, format_comparison, summarize_graded
from engine.agents.marketwide_market import GENERATOR_VERSION as MW_GEN
from engine.agents.session_survey import ANY_USE
from engine.agents.sources_market import GENERATOR_VERSION as SRC_GEN
from engine.agents.sources_scorecard import FAMILIES, _named, summarize_sources
from engine.agents.stocks_market import GENERATOR_VERSION as STK_GEN
from engine.agents.bench_market import BARS, HELD_BACK
from engine.cli import main
from engine.config import Instance
from engine.gates.claims import LOWER_RISK, RETURN
from engine.gates.core import INSUFFICIENT, NOT_RELEASED
from engine.instance import init_instance
from tests.agentkit import MODEL
from tests.test_developer_bench import _fake_dev_card, _strategy, _written_before
from tests.test_failed_calls import TESTED, failing, fine, sessions_in
from tests.test_graded_bench import _fake_graded_card
from tests.test_session_survey import BY_REF, NOTHING, UNIVERSE, by_ref, failed, plain
from tests.test_sources_bench import _fake_sources_card


# ---------- helpers ----------

def _with_setup_fields(path: Path, **fields) -> Path:
    doc = json.loads(path.read_text())
    for s in doc.get("setups") or []:
        s.update(fields)
    if "effort" in fields and doc["setups"]:
        doc["bench"].setdefault("efforts", {})[doc["setups"][0]["name"]] = fields["effort"]
    path.write_text(json.dumps(doc, indent=2))
    return path


def _strip_paths(res: dict) -> dict:
    out = copy.deepcopy(res)
    for side in ("first", "second"):
        out[side].pop("path", None)
        out[side].pop("paths", None)
    return out


def _attach_failed_calls(card_path: Path, setup: str, root: Path, calls_for_market) -> dict:
    """Attach genuine CallWatch figures to a scorecard using `calls_for_market(mname, info, run_idx)`."""
    doc = json.loads(card_path.read_text())
    watch = CallWatch(False, say=lambda _: None)
    role = "developer" if doc["bench"]["suite"] in ("developer", EARLIER_SUITE) else "finder"
    for mname, info in doc["markets"].items():
        n_runs = len(doc["cells"][setup][mname]["runs"])
        for entry in sessions_in(root / mname, n_runs, lambda i, m=mname, inf=info: calls_for_market(m, inf, i)):
            watch.ended(setup, mname, role, entry)
    doc[FAILED_CALLS] = watch.figures(doc)
    card_path.write_text(json.dumps(doc, indent=2))
    return doc


def _dev_block(path: Path, seed_map: dict[tuple[str, int], list], *, seed: int, markets: int,
               setup: str = "base", suite: str = "developer", earlier: int = 2,
               engine_commit: str = "aaaa1111", engine_modified: bool = False,
               model: str = "test", assignment: str = "developer_open.md",
               effort: str = "medium", provider: str | None = None,
               variants: list[str] | None = None,
               max_turns: int | None = None, from_src: str = "templates",
               brought: list[str] | None = None,
               contents_sha256: str | None = "sha256-default") -> Path:
    """Build a developer or earlier-work scorecard whose sessions come from `seed_map[(situation, seed)]`."""
    is_earlier = suite == EARLIER_SUITE
    plan = earlier_plan(seed, markets) if is_earlier else market_plan(seed, markets)
    sizes = (dict(dev_bars=E_DEV_BARS, finder_unseen_bars=E_FINDER_UNSEEN, holdout_bars=E_HOLDOUT, unseen_bars=E_UNSEEN)
             if is_earlier else
             dict(dev_bars=DEV_BARS, finder_unseen_bars=FINDER_UNSEEN_BARS, holdout_bars=HOLDOUT_BARS, unseen_bars=UNSEEN_BARS))
    gv = E_GEN if is_earlier else DEV_GEN
    extra = {"earlier": earlier} if is_earlier else {}
    dig = dev_seeds_digest(plan, reserved=False, suite=suite, generator_version=gv, **sizes, **extra)
    n_runs = len(next(iter(seed_map.values())))
    markets_doc = {
        name: {"situation": sit, "sub_variant": sit, "seed": key, "native_claim": LOWER_RISK if sit == "lower_risk" else RETURN}
        for name, sit, key in plan
    }
    cells = {}
    for name, sit, key in plan:
        runs = []
        for idx, spec in enumerate(seed_map[(sit, key)], 1):
            if isinstance(spec, dict):
                runs.append(copy.deepcopy(spec))
                continue
            sc = float(spec)
            verdict = INSUFFICIENT if sc < 0 else NOT_RELEASED
            claim = LOWER_RISK if sit == "lower_risk" else RETURN
            strats = [_strategy(verdict, sc, 0.08 * sc, claim)]
            run = {
                "label": f"{idx:02d}", "run": f"r-{name}-{idx}", "ended": "finished", "scored": True,
                "situation": sit, "action": "submitted", "score": sc, "claims": [claim],
                "gates_passed": verdict == NOT_RELEASED, "trials": 10 + key, "refused_calls": key % 2,
                "turns": 8 + idx, "cost_usd": 0.50 + 0.05 * key, "strategies": strats, "declines": [],
            }
            if is_earlier:
                better = (sit == ROOM and sc > 0.5)
                run["on_record"] = {
                    "handed_in": True, "builds_on_recorded": True, "backtested_version": True,
                    "names_recorded": False, "exact_copies": 0,
                    "better_version": better if sit == ROOM else None,
                }
            runs.append(run)
        cells[name] = {"situation": sit, "runs": runs, "started": n_runs, "finished": n_runs, "scored": n_runs}

    setup_entry = {
        "name": setup, "from": from_src, "brought": list(brought or []),
        "model": model, "effort": effort, "assignment": assignment,
        "variants": list(variants or []), "max_turns": max_turns,
        **({"provider": provider} if provider is not None else {}),
        **({"contents_sha256": contents_sha256} if contents_sha256 is not None else {}),
    }
    card = {
        "bench": {
            "suite": suite, "generator_version": gv, "reserved": False, "runs": n_runs,
            "markets": markets, "total_markets": len(plan), **sizes, **extra,
            "sessions": len(plan) * n_runs, "seed": seed, "seeds_sha256": dig,
            "finished": "2026-12-26T12:00:00Z", "stopped": None,
            "engine_commit": engine_commit, "engine_modified": engine_modified,
            "efforts": {setup: effort},
            **({"providers": {setup: provider}} if provider is not None else {}),
        },
        "setups": [setup_entry], "differ_in": None,
        "markets": markets_doc, "cells": {setup: cells}, "evaluator": None, "missing": [],
    }
    path.mkdir(parents=True, exist_ok=True)
    out = path / "scorecard.json"
    out.write_text(json.dumps(summarize_developer(card), indent=2))
    return out


def _finder_card(path: Path, suite: str, planted_by_seed: dict[int, list[float]],
                 empty_by_seed: dict[int, list[int]], *, setup: str = "base",
                 engine_commit: str = "aaaa1111", series: bool | list[str] = True,
                 stock_groups: bool = True, contents_sha256: str | None = "sha256-default") -> Path:
    """Build a graded, sources, marketwide or stocks scorecard (supports multiple empty seeds for reference runs)."""
    p_seeds = sorted(planted_by_seed)
    e_seeds = sorted(empty_by_seed)
    n_runs = len(planted_by_seed[p_seeds[0]])

    if suite == "graded":
        gv = GRADED_GEN
        planted_rels = [{"id": f"e{j}", "effect": "own_price", "tier": TIERS[j % 5]} for j in range(10)]
    else:
        fam = FAMILIES[suite]
        gv = fam.generator_version
        own_kinds = fam.kinds
        planted_rels = [
            {"id": f"s{j}", "effect": own_kinds[j % len(own_kinds)], "tier": TIERS[j % 5], "effect_source": fam.source}
            for j in range(5)
        ] + [
            {"id": f"p{j}", "effect": "own_price", "tier": TIERS[j % 5], "effect_source": "price"}
            for j in range(5)
        ]

    markets: dict[str, dict] = {}
    cells: dict[str, dict] = {}
    for idx, s in enumerate(p_seeds):
        mname = "planted" if idx == 0 else f"planted-{idx + 1}"
        markets[mname] = {"planted": planted_rels}
        runs = []
        for r_i, sc in enumerate(planted_by_seed[s], 1):
            if suite == "graded":
                runs.append({
                    "label": f"{r_i:02d}", "run": f"r-{s}-{r_i}", "ended": "finished", "scored": True,
                    "score": sc, "gross_capture": sc + 0.02, "found_count": 4, "in_part": 1, "in_full": 3,
                    "confirmed_count": 2, "false_registered": s % 2, "false_confirmed": 0, "built_in": 0,
                    "registered": 4, "trials": 20 + s, "turns": 12 + r_i, "cost_usd": 0.8 + 0.05 * s, "unscored": 0,
                    "best_capture": {f"e{j}": sc for j in range(10)},
                    "confirmed": {f"e{j}": int(j < 2) for j in range(10)},
                    "signals": [],
                })
            else:
                fam = FAMILIES[suite]
                own = fam.source
                row = {
                    "label": f"{r_i:02d}", "run": f"r-{s}-{r_i}", "ended": "finished", "scored": True,
                    "score": sc, f"{own}_capture": sc, "price_capture": sc * 0.8,
                    f"{own}_found": 3, f"{own}_confirmed": 2, "price_found": 3, "price_confirmed": 2,
                    "false_registered": s % 2, "false_confirmed": 0, "built_in": 0, "registered": 6,
                    "tests": 10 + s, "trials": 15 + s, "turns": 10 + r_i, "minutes": 2.0 + 0.1 * s,
                    "cost_usd": 0.7 + 0.05 * s, "unscored": 0,
                    "best_capture": {**{f"s{j}": sc for j in range(5)}, **{f"p{j}": sc * 0.8 for j in range(5)}},
                    "confirmed": {**{f"s{j}": int(j < 2) for j in range(5)}, **{f"p{j}": int(j < 2) for j in range(5)}},
                    "signals": [],
                }
                for part in fam.parts:
                    row[f"{part}_capture"] = sc * 0.9
                    row[f"{part}_found"] = 2
                    row[f"{part}_confirmed"] = 1
                    row[f"false_registered_{part}"] = s % 2
                    row[f"false_confirmed_{part}"] = 0
                runs.append(row)
        cells[mname] = {"runs": runs, "started": n_runs, "finished": n_runs, "scored": n_runs}

    for idx, s in enumerate(e_seeds):
        mname = "none" if idx == 0 else f"none-{idx + 1}"
        markets[mname] = {"planted": []}
        runs = []
        for r_i, false_reg in enumerate(empty_by_seed[s], 1):
            row = {
                "label": f"{r_i:02d}", "run": f"r-e-{s}-{r_i}", "ended": "finished", "scored": True,
                "score": None, "gross_capture": None, "false_registered": false_reg, "false_confirmed": 0,
                "built_in": 0, "nothing_found": int(false_reg == 0), "registered": false_reg,
                "trials": 12 + s, "turns": 9, "cost_usd": 0.6, "unscored": 0, "signals": [],
            }
            if suite != "graded":
                fam = FAMILIES[suite]
                row.update({f"{fam.source}_capture": None, "price_capture": None, "tests": 8 + s, "minutes": 1.5})
                for part in fam.parts:
                    row[f"false_registered_{part}"] = false_reg
                    row[f"false_confirmed_{part}"] = 0
            runs.append(row)
        cells[mname] = {"runs": runs, "started": n_runs, "finished": n_runs, "scored": n_runs}

    from engine.agents.pool import _finder_digest
    dig = _finder_digest(suite, gv, p_seeds, e_seeds, bars=BARS, held_back=HELD_BACK)
    setup_entry = {"name": setup, "from": "templates", "brought": [], "model": "test",
                   "effort": "medium", "assignment": "finder_open.md", "variants": [], "max_turns": None,
                   **({"contents_sha256": contents_sha256} if contents_sha256 is not None else {})}
    if suite in ("sources", "marketwide"):
        setup_entry["series"] = series
    if suite == "stocks":
        setup_entry["stock_groups"] = stock_groups
    bench = {
        "suite": suite, "generator_version": gv, "reserved": False, "runs": n_runs,
        "markets": len(p_seeds), "bars": BARS, "held_back": HELD_BACK,
        "sessions": (len(p_seeds) + len(e_seeds)) * n_runs,
        "seed": p_seeds[0], "seeds": p_seeds, "empty_seed": e_seeds[0],
        "seeds_sha256": dig, "finished": "2026-12-26T12:00:00Z", "stopped": None,
        "engine_commit": engine_commit, "engine_modified": False, "efforts": {setup: "medium"},
    }
    if len(e_seeds) > 1:
        bench["empty_seeds"] = e_seeds
    card = {
        "bench": bench, "setups": [setup_entry], "differ_in": None,
        "markets": markets, "cells": {setup: cells}, "evaluator": None, "missing": [],
    }
    summarized = summarize_graded(card) if suite == "graded" else summarize_sources(card)
    path.mkdir(parents=True, exist_ok=True)
    out = path / "scorecard.json"
    out.write_text(json.dumps(summarized, indent=2))
    return out


# ---------- sessions that a limit stopped, and sessions that were lost ----------

def _ended(path: Path, suite: str, ends: dict[int, str], *, old: bool = False) -> Path:
    """Three markets of two sessions each. `ends` says how a session of the first market ended, by its place.
    `old`: as a scorecard was written before the endings were counted, with a score for a session that was lost."""
    if suite in ("developer", EARLIER_SUITE):
        sits = SITUATIONS if suite == "developer" else (ROOM, "already_good")
        card = _dev_block(path, {(sit, s): [0.5, 0.7] for sit in sits for s in range(3)}, seed=0, markets=3, suite=suite)
        group, again = "overall", summarize_developer
    else:
        card = _finder_card(path, suite, {s: [0.5, 0.7] for s in range(3)}, {0: [0, 0]})
        group, again = "planted", summarize_graded if suite == "graded" else summarize_sources
    doc = json.loads(card.read_text())
    cell = next(iter(doc["cells"]["base"].values()))
    for i, end in ends.items():
        cell["runs"][i].update(ended=end, **({"score": 0.0} if end == "error" else {}))
        if end == "error" and not old:
            cell["runs"][i].update({"scored": False, "score": None, MAIN: None, "strategies": []})
    cell["finished"] -= len(ends)
    doc = again(doc)
    if old:
        doc["totals"][group]["base"].pop("stopped_by_limit", None)
        doc["bench"].pop("score_rule", None)
    card.write_text(json.dumps(doc))
    return card


SUITES = ("developer", EARLIER_SUITE, "graded", "sources", "marketwide", "stocks")


@pytest.mark.parametrize("suite", SUITES)
def test_sessions_that_a_limit_stopped_count_with_their_number(tmp_path, suite):
    whole, cut = _ended(tmp_path / "a", suite, {}), _ended(tmp_path / "b", suite, {0: "turn_limit", 1: "budget"})
    result = compare_scorecards(whole, cut)
    assert result["main"]["difference"] == 0 and not result["main"].get("bound")        # scored as any other session
    text = format_comparison(result)
    planned = sum(len(c["runs"]) for c in json.loads(cut.read_text())["cells"]["base"].values())
    assert (f"Stopped by a limit of turns, time or cost, and scored on what they did: first (base): 0 of {planned}, "
            f"second (base): 2 of {planned}.") in text
    assert "INCOMPLETE" not in text
    # the range over markets stands beside the verdict of each main score
    assert text.count("On these markets: ") == text.count("On markets like these: ") == (2 if suite in ("developer", EARLIER_SUITE) else 1)


@pytest.mark.parametrize("suite", SUITES)
def test_a_lost_session_is_never_the_agents_zero(tmp_path, suite):
    whole, lost = _ended(tmp_path / "a", suite, {}), _ended(tmp_path / "b", suite, {0: "error"})
    old = _ended(tmp_path / "old", suite, {0: "error"}, old=True)               # its row says scored, with 0
    result, again = compare_scorecards(whole, lost), compare_scorecards(whole, old)
    assert result["main"] == again["main"] and result["main"]["missing"] == [0, 1]
    for text in (format_comparison(result), format_comparison(again)):
        assert "INCOMPLETE SCORING" in text and "1 of second (base) have no score" in text


def test_an_old_reserved_scorecard_with_unfinished_sessions_is_refused(tmp_path):
    whole, cut = _ended(tmp_path / "a", "graded", {}), _ended(tmp_path / "b", "graded", {0: "turn_limit"}, old=True)
    doc = json.loads(cut.read_text())
    doc["bench"]["reserved"], doc["cells"] = True, None
    cut.write_text(json.dumps(doc))
    with pytest.raises(AgentError, match="does not say which of the others were stopped by a limit"):
        compare_scorecards(whole, cut)


# ---------- exact equivalence with one run holding all markets ----------

@pytest.mark.parametrize("suite", ["developer", EARLIER_SUITE])
def test_pooled_developer_and_earlier_match_single_run_exactly(tmp_path, suite):
    sits = (ROOM, "already_good") if suite == EARLIER_SUITE else SITUATIONS
    a_map = {(sit, s): [0.20 + 0.03 * s + 0.01 * i, 0.25 + 0.02 * s - 0.01 * i] for i, sit in enumerate(sits) for s in range(6)}
    b_map = {(sit, s): [0.65 + 0.03 * s + 0.01 * i, 0.70 + 0.02 * s - 0.01 * i] for i, sit in enumerate(sits) for s in range(6)}

    a_all = _dev_block(tmp_path / "a_all", a_map, seed=0, markets=6, setup="v1", suite=suite, engine_commit="1111aaaa")
    b_all = _dev_block(tmp_path / "b_all", b_map, seed=0, markets=6, setup="v2", suite=suite, engine_commit="2222bbbb")
    # Split differently on the two sides (2+4 vs 3+3, reversed order!)
    a1 = _dev_block(tmp_path / "a1", a_map, seed=0, markets=2, setup="v1", suite=suite, engine_commit="1111aaaa")
    a2 = _dev_block(tmp_path / "a2", a_map, seed=2, markets=4, setup="v1", suite=suite, engine_commit="1111aaaa")
    b1 = _dev_block(tmp_path / "b1", b_map, seed=0, markets=3, setup="v2", suite=suite, engine_commit="2222bbbb")
    b2 = _dev_block(tmp_path / "b2", b_map, seed=3, markets=3, setup="v2", suite=suite, engine_commit="2222bbbb")

    # Attach identical per-(situation, seed) failed-call transcripts to single and split runs
    calls_a = lambda _m, inf, i: fine(inf["seed"] * 10 + i)
    calls_b = lambda _m, inf, i: failing(inf["seed"] * 10 + i)
    for tag, p, setup, fn in (
        ("a_all", a_all, "v1", calls_a), ("a1", a1, "v1", calls_a), ("a2", a2, "v1", calls_a),
        ("b_all", b_all, "v2", calls_b), ("b1", b1, "v2", calls_b), ("b2", b2, "v2", calls_b),
    ):
        _attach_failed_calls(p, setup, tmp_path / f"fc_{tag}", fn)

    want = compare_scorecards(a_all, b_all, deals=500)
    got_both = compare_scorecards([a2, a1], [b1, b2], deals=500)
    got_mixed = compare_scorecards(a_all, [b2, b1], deals=500)

    # Every score, sampled SE / 90% range / p-value, breakdown, and failed-call figure matches exactly
    assert got_both["first"]["paths"] == [str(a2.resolve()), str(a1.resolve())]
    assert got_both["second"]["paths"] == [str(b1.resolve()), str(b2.resolve())]
    assert _strip_paths(got_both) == _strip_paths(want)
    assert _strip_paths(got_mixed) == _strip_paths(want)
    assert got_both[FAILED_CALLS]["second"]["always_failing"][0]["calls"] == want[FAILED_CALLS]["second"]["always_failing"][0]["calls"]
    assert got_both[FAILED_CALLS]["second"]["always_failing"][0]["sessions"] == want[FAILED_CALLS]["second"]["always_failing"][0]["sessions"]

    # Non-contiguous blocks (seeds 0..1 and 10..11) also pool and pair by market regardless of folder order
    gap_a = {(sit, s): [0.2 + 0.01 * s] for sit in sits for s in (0, 1, 10, 11)}
    gap_b = {(sit, s): [0.7 + 0.01 * s] for sit in sits for s in (0, 1, 10, 11)}
    ga1 = _dev_block(tmp_path / "ga1", gap_a, seed=0, markets=2, setup="v1", suite=suite, engine_commit="1111aaaa")
    ga2 = _dev_block(tmp_path / "ga2", gap_a, seed=10, markets=2, setup="v1", suite=suite, engine_commit="1111aaaa")
    gb1 = _dev_block(tmp_path / "gb1", gap_b, seed=0, markets=2, setup="v2", suite=suite, engine_commit="2222bbbb")
    gb2 = _dev_block(tmp_path / "gb2", gap_b, seed=10, markets=2, setup="v2", suite=suite, engine_commit="2222bbbb")
    gap_res = compare_scorecards([ga1, ga2], [gb2, gb1])
    assert gap_res["total_markets"] == 4 * len(sits) and gap_res["main"]["difference"] == pytest.approx(0.5)


@pytest.mark.parametrize("suite", ["graded", "sources", "marketwide", "stocks"])
def test_pooled_finder_suites_match_single_run_exactly(tmp_path, suite):
    a_p = {s: [0.20 + 0.02 * s, 0.24 + 0.02 * s] for s in range(5)}
    b_p = {s: [0.45 + 0.02 * s, 0.49 + 0.02 * s] for s in range(5)}
    a_e = {0: [0, 1], 2: [1, 0]}
    b_e = {0: [0, 0], 2: [0, 0]}

    a_all = _finder_card(tmp_path / "a_all", suite, a_p, a_e, setup="v1", engine_commit="1111aaaa")
    b_all = _finder_card(tmp_path / "b_all", suite, b_p, b_e, setup="v2", engine_commit="2222bbbb")
    a1 = _finder_card(tmp_path / "a1", suite, {s: a_p[s] for s in (0, 1)}, {0: a_e[0]}, setup="v1", engine_commit="1111aaaa")
    a2 = _finder_card(tmp_path / "a2", suite, {s: a_p[s] for s in (2, 3, 4)}, {2: a_e[2]}, setup="v1", engine_commit="1111aaaa")
    b1 = _finder_card(tmp_path / "b1", suite, {s: b_p[s] for s in (0, 1)}, {0: b_e[0]}, setup="v2", engine_commit="2222bbbb")
    b2 = _finder_card(tmp_path / "b2", suite, {s: b_p[s] for s in (2, 3, 4)}, {2: b_e[2]}, setup="v2", engine_commit="2222bbbb")

    # Attach failed_calls keyed by each market's true (planted/empty, seed) identity
    def fc_for(doc_path: Path, fn):
        doc = json.loads(doc_path.read_text())
        p_names = [m for m, v in doc["markets"].items() if v.get("planted")]
        e_names = [m for m, v in doc["markets"].items() if not v.get("planted")]
        e_seeds = doc["bench"].get("empty_seeds") or [doc["bench"]["empty_seed"]]
        key_of = {**dict(zip(p_names, doc["bench"]["seeds"])), **{m: 100 + s for m, s in zip(e_names, e_seeds)}}
        return lambda m, _inf, i: fn(key_of[m] * 10 + i)

    for tag, p, setup, fn in (
        ("a_all", a_all, "v1", fine), ("a1", a1, "v1", fine), ("a2", a2, "v1", fine),
        ("b_all", b_all, "v2", failing), ("b1", b1, "v2", failing), ("b2", b2, "v2", failing),
    ):
        _attach_failed_calls(p, setup, tmp_path / f"fc_{tag}", fc_for(p, fn))

    want = compare_scorecards(a_all, b_all, deals=500)
    got = compare_scorecards([a2, a1], [b1, b2], deals=500)

    assert _strip_paths(got) == _strip_paths(want)
    assert got["markets"] == 5 and got["seeds"] == [0, 1, 2, 3, 4]
    assert got["comparison"]["none"]["false_registered"]["markets"] == 2
    assert got["main"]["verdict"] == "better"
    text = format_comparison(got)
    assert str(a2.resolve()) in text and str(a1.resolve()) in text


def test_pooled_setup_selection_and_partial_failed_calls(tmp_path):
    """Can pool a setup extracted from a 2-setup run with a 1-setup run; missing failed_calls on one block degrades cleanly."""
    a_map = {(sit, s): [0.3] for sit in SITUATIONS for s in range(4)}
    b_map = {(sit, s): [0.7] for sit in SITUATIONS for s in range(4)}
    a1 = _dev_block(tmp_path / "a1", a_map, seed=0, markets=2, setup="v1")
    a2 = _dev_block(tmp_path / "a2", a_map, seed=2, markets=2, setup="v1")
    b1 = _dev_block(tmp_path / "b1", b_map, seed=0, markets=2, setup="v2")
    b2 = _dev_block(tmp_path / "b2", b_map, seed=2, markets=2, setup="v2")

    # Add a second setup to a1 only
    d = json.loads(a1.read_text())
    d["setups"].append(dict(d["setups"][0], name="other"))
    d["cells"]["other"] = copy.deepcopy(d["cells"]["v1"])
    d["totals"]["overall"]["other"] = copy.deepcopy(d["totals"]["overall"]["v1"])
    d["comparison_data"]["other"] = copy.deepcopy(d["comparison_data"]["v1"])
    a1.write_text(json.dumps(d))

    with pytest.raises(AgentError, match="2 set-ups"):
        compare_scorecards([a1, a2], [b1, b2])

    # Attach failed_calls only to a1 (not a2), and to both b1 & b2
    _attach_failed_calls(a1, "v1", tmp_path / "fc_a1", lambda _m, _inf, i: fine(i))
    _attach_failed_calls(b1, "v2", tmp_path / "fc_b1", lambda _m, _inf, i: failing(i))
    _attach_failed_calls(b2, "v2", tmp_path / "fc_b2", lambda _m, _inf, i: failing(i))

    res = compare_scorecards([a1, a2], [b1, b2], setup_a="v1")
    assert res["main"]["difference"] == pytest.approx(0.4)
    assert res[FAILED_CALLS]["first"] is None and res[FAILED_CALLS]["comparison"] is None
    assert res[FAILED_CALLS]["second"]["sessions"] == 20
    assert "not recorded" in format_comparison(res)


def test_pooled_disjoint_tools_in_failed_calls_and_legacy_dev_scorecard(tmp_path):
    """A tool called only in one block still matches a single run; pre-MAIN ordinary developer cards pool too."""
    a_map = {(sit, s): [0.25 + 0.02 * s] for sit in SITUATIONS for s in range(4)}
    b_map = {(sit, s): [0.75 + 0.02 * s] for sit in SITUATIONS for s in range(4)}
    a_all = _dev_block(tmp_path / "a_all", a_map, seed=0, markets=4, setup="v1", engine_commit="1111")
    b_all = _dev_block(tmp_path / "b_all", b_map, seed=0, markets=4, setup="v2", engine_commit="2222")
    a1 = _dev_block(tmp_path / "a1", a_map, seed=0, markets=2, setup="v1", engine_commit="1111")
    a2 = _dev_block(tmp_path / "a2", a_map, seed=2, markets=2, setup="v1", engine_commit="1111")
    b1 = _dev_block(tmp_path / "b1", b_map, seed=0, markets=2, setup="v2", engine_commit="2222")
    b2 = _dev_block(tmp_path / "b2", b_map, seed=2, markets=2, setup="v2", engine_commit="2222")

    # Block 1 calls `explore` + `test_signal`; block 2 calls `test_signal` only (no `explore`)
    only_test = lambda i: [c for c in fine(i) if c[0] != "explore"]
    fn_a = lambda _m, inf, i: fine(inf["seed"] * 10 + i) if inf["seed"] < 2 else only_test(inf["seed"] * 10 + i)
    fn_b = lambda _m, inf, i: failing(inf["seed"] * 10 + i) if inf["seed"] < 2 else only_test(inf["seed"] * 10 + i)
    for tag, p, setup, fn in (
        ("a_all", a_all, "v1", fn_a), ("a1", a1, "v1", fn_a), ("a2", a2, "v1", fn_a),
        ("b_all", b_all, "v2", fn_b), ("b1", b1, "v2", fn_b), ("b2", b2, "v2", fn_b),
    ):
        _attach_failed_calls(p, setup, tmp_path / f"fc_{tag}", fn)

    want = compare_scorecards(a_all, b_all, deals=500)
    got = compare_scorecards([a1, a2], [b2, b1], deals=500)
    # Every figure (shares, counts, SE, 90% range, always_failing counts) matches; only the arbitrary example mNN label differs
    def drop_example(d: dict) -> dict:
        out = _strip_paths(d)
        for side in ("first", "second"):
            for row in (out[FAILED_CALLS][side] or {}).get("always_failing") or []:
                row.pop("example", None)
        return out

    assert drop_example(got) == drop_example(want)
    assert "explore" in got[FAILED_CALLS]["first"]["worked_of_made"]["tools"]
    assert got[FAILED_CALLS]["comparison"]["tools"]["explore"]["markets"] == 10

    # Pre-MAIN ordinary developer scorecard pools cleanly with a current one
    a1_old = _written_before(a1)
    assert drop_example(compare_scorecards([a1_old, a2], [b1, b2], deals=500)) == drop_example(want)


# ---------- refusals ----------

def test_pooling_refuses_mismatched_runs_and_duplicate_markets(tmp_path):
    scores_0 = [[0.25, 0.28], [0.22, 0.24]]
    scores_2 = [[0.30, 0.32], [0.28, 0.31]]
    a0 = _fake_graded_card(tmp_path / "a0", scores_0, seeds=[0, 1])
    a2 = _fake_graded_card(tmp_path / "a2", scores_2, seeds=[2, 3])
    b0 = _fake_graded_card(tmp_path / "b0", scores_0, seeds=[0, 1])
    b2 = _fake_graded_card(tmp_path / "b2", scores_2, seeds=[2, 3])

    # Baseline sanity check: clean pool succeeds
    assert compare_scorecards([a0, a2], [b0, b2])["markets"] == 4

    # Same folder / same market twice
    with pytest.raises(AgentError, match="same market appears twice"):
        compare_scorecards([a0, a0], [b0, b2])
    overlap = _fake_graded_card(tmp_path / "overlap", scores_2, seeds=[1, 2])
    with pytest.raises(AgentError, match="same market appears twice.*planted seed 1"):
        compare_scorecards([a0, overlap], [b0, b2])

    # Same empty seed twice (disjoint planted seeds 2,3 but empty_seed=0)
    dup_empty = _fake_graded_card(tmp_path / "dup_empty", scores_2, seeds=[2, 3])
    d = json.loads(dup_empty.read_text())
    d["bench"]["empty_seed"] = 0
    dup_empty.write_text(json.dumps(d))
    with pytest.raises(AgentError, match="same market appears twice.*empty seed 0"):
        compare_scorecards([a0, dup_empty], [b0, b2])

    # Mismatched attributes within one side
    bad_variants = [
        ("different suite", _fake_sources_card(tmp_path / "diff_suite", scores_2, scores_2, seeds=[2, 3]), "different suites"),
        ("different generator", _fake_graded_card(tmp_path / "diff_gen", scores_2, seeds=[2, 3], generator_version="99"), "generator versions"),
        ("different set-up name", _fake_graded_card(tmp_path / "diff_setup", scores_2, seeds=[2, 3], setup="other"), "different set-ups"),
        ("different model", _with_setup_fields(_fake_graded_card(tmp_path / "diff_model", scores_2, seeds=[2, 3]), model="other-model"), "different model"),
        ("different assignment", _with_setup_fields(_fake_graded_card(tmp_path / "diff_assign", scores_2, seeds=[2, 3]), assignment="other.md"), "different assignment"),
        ("different effort", _with_setup_fields(_fake_graded_card(tmp_path / "diff_effort", scores_2, seeds=[2, 3]), effort="high"), "different effort"),
        ("different from", _with_setup_fields(_fake_graded_card(tmp_path / "diff_from", scores_2, seeds=[2, 3]), **{"from": "/elsewhere"}), "different from"),
        ("different variants", _with_setup_fields(_fake_graded_card(tmp_path / "diff_var", scores_2, seeds=[2, 3]), variants=["a"]), "different variants"),
        ("different max_turns", _with_setup_fields(_fake_graded_card(tmp_path / "diff_turns", scores_2, seeds=[2, 3]), max_turns=99), "different max_turns"),
        ("different runs", _fake_graded_card(tmp_path / "diff_runs", [[0.30], [0.28]], seeds=[2, 3]), "different runs"),
        ("different bars", _fake_graded_card(tmp_path / "diff_bars", scores_2, seeds=[2, 3], bars=2000), "different bars"),
        ("different engine commit", _fake_graded_card(tmp_path / "diff_commit", scores_2, seeds=[2, 3], engine_commit="9999ffff"), "different engine commits"),
        ("modified engine", _fake_graded_card(tmp_path / "diff_mod", scores_2, seeds=[2, 3], engine_modified=True), "modified and unmodified"),
        ("unfinished", _fake_graded_card(tmp_path / "unfinished", scores_2, seeds=[2, 3], finished=None), "unfinished"),
        ("reserved mixed", _fake_graded_card(tmp_path / "res_mix", scores_2, seeds=[2, 3], reserved=True), "reserved"),
    ]
    for label, other, pattern in bad_variants:
        with pytest.raises(AgentError, match=pattern):
            compare_scorecards([a0, other], [b0, b2])

    # Two reserved scorecards cannot be pooled either
    r0 = _fake_graded_card(tmp_path / "r0", scores_0, seeds=[0, 1], reserved=True)
    r2 = _fake_graded_card(tmp_path / "r2", scores_2, seeds=[2, 3], reserved=True)
    with pytest.raises(AgentError, match="cannot pool reserved scorecards"):
        compare_scorecards([r0, r2], [r0, r2])

    # Sources series mismatch & stocks stock_groups mismatch
    s0 = _finder_card(tmp_path / "s0", "sources", {0: [0.3], 1: [0.3]}, {0: [0]}, series=True)
    s2 = _finder_card(tmp_path / "s2", "sources", {2: [0.3], 3: [0.3]}, {2: [0]}, series=False)
    with pytest.raises(AgentError, match="different series"):
        compare_scorecards([s0, s2], [s0, s0])

    k0 = _finder_card(tmp_path / "k0", "stocks", {0: [0.3], 1: [0.3]}, {0: [0]}, stock_groups=True)
    k2 = _finder_card(tmp_path / "k2", "stocks", {2: [0.3], 3: [0.3]}, {2: [0]}, stock_groups=False)
    with pytest.raises(AgentError, match="different stock_groups"):
        compare_scorecards([k0, k2], [k0, k0])

    # Developer duplicate market and earlier count mismatch
    d_map = {(sit, s): [0.5] for sit in SITUATIONS for s in range(4)}
    d0 = _dev_block(tmp_path / "d0", d_map, seed=0, markets=2)
    d1 = _dev_block(tmp_path / "d1", d_map, seed=1, markets=2)
    with pytest.raises(AgentError, match="same market appears twice"):
        compare_scorecards([d0, d1], [d0, d1])

    e_map = {(sit, s): [0.5] for sit in (ROOM, "already_good") for s in range(4)}
    e0 = _dev_block(tmp_path / "e0", e_map, seed=0, markets=2, suite=EARLIER_SUITE, earlier=2)
    e2 = _dev_block(tmp_path / "e2", e_map, seed=2, markets=2, suite=EARLIER_SUITE, earlier=3)
    with pytest.raises(AgentError, match="different earlier"):
        compare_scorecards([e0, e2], [e0, e2])

    # Cross-side empty market mismatch: 1 run (empty seed 0) vs 2 blocks (empty seeds 0 and 2)
    one_run = _fake_graded_card(tmp_path / "one_run", scores_0 + scores_2, seeds=[0, 1, 2, 3])
    with pytest.raises(AgentError, match="empty seeds"):
        compare_scorecards(one_run, [b0, b2])


# ---------- CLI ----------

def test_cli_compare_pooling_flags_and_errors(tmp_path, capsys):
    a_map = {(sit, s): [0.30] for sit in SITUATIONS for s in range(4)}
    b_map = {(sit, s): [0.80] for sit in SITUATIONS for s in range(4)}
    a1 = _dev_block(tmp_path / "a1", a_map, seed=0, markets=2, setup="v1", engine_commit="1111")
    a2 = _dev_block(tmp_path / "a2", a_map, seed=2, markets=2, setup="v1", engine_commit="1111")
    b1 = _dev_block(tmp_path / "b1", b_map, seed=0, markets=2, setup="v2", engine_commit="2222")
    b2 = _dev_block(tmp_path / "b2", b_map, seed=2, markets=2, setup="v2", engine_commit="2222")
    b_all = _dev_block(tmp_path / "b_all", b_map, seed=0, markets=4, setup="v2", engine_commit="2222")

    # --first DIR DIR --second DIR DIR (text & --json)
    assert main(["agent", "compare", "--first", str(tmp_path / "a1"), str(tmp_path / "a2"),
                 "--second", str(tmp_path / "b1"), str(tmp_path / "b2")]) == 0
    out = capsys.readouterr().out
    assert "Verdict: better" in out and str(a1.resolve()) in out and str(a2.resolve()) in out

    # Repeatable --first / --second, and pooling 2 blocks against 1 full run
    assert main(["agent", "compare", "--first", str(a1), "--first", str(a2),
                 "--second", str(b_all), "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["main"]["verdict"] == "better" and parsed["main"]["difference"] == pytest.approx(0.5)
    assert parsed["first"]["paths"] == [str(a1.resolve()), str(a2.resolve())]
    assert "paths" not in parsed["second"]

    # Bad CLI combinations exit with code 2
    for bad in (
        ["agent", "compare"],
        ["agent", "compare", str(a1)],
        ["agent", "compare", "--first", str(a1)],
        ["agent", "compare", "--second", str(b1)],
        ["agent", "compare", str(a1), str(b1), "--first", str(a2)],
        ["agent", "compare", "--first", str(a1), str(a1), "--second", str(b1), str(b2)],
    ):
        assert main(bad) == 2
        assert capsys.readouterr().err


# ---------- review-feedback cases ----------

def test_setup_contents_fingerprint_and_legacy_fallback(tmp_path, monkeypatch):
    """Set-up contents are fingerprinted in new runs, checked via OUT/setups/<name>/ for older runs,
    and noted in one line when neither is available."""
    def fake_build(out, seed, *args, **counts):
        plan = market_plan(seed, counts["developer_markets"])
        return {
            name: {
                "instance": Instance(init_instance(out / "markets" / name, "calibration")),
                "answers": out / f"{name}.yaml", "plain": None, "planted": [],
                "situation": sit, "sub_variant": sit, "seed": key, "native_claim": RETURN,
            }
            for name, sit, key in plan
        }

    def fake_trial(source, out, store, assignment, role, variants, runs, *args, on_end, **kwargs):
        return {"scorecard": None, "runs": [{"label": "01", "run": "r-1", "ended": "finished",
                                             "instance": str(out / "01"), "summary": {"trials": 5, "turns": 4, "cost_usd": 0.2}}]}

    def fake_score(manifest, source, answers, **kwargs):
        r = manifest["runs"][0]
        row = {"label": "01", "run": "r-1", "ended": "finished", "scored": True, "situation": "tradable",
               "action": "submitted", "score": 0.5, "claims": [RETURN], "gates_passed": True,
               "trials": 5, "refused_calls": 0, "turns": 4, "cost_usd": 0.2,
               "strategies": [_strategy(NOT_RELEASED, 0.5, 0.04, RETURN)], "declines": []}
        return {"situation": "tradable", "sub_variant": "", "runs": [row], "started": 1, "finished": 1, "scored": 1}

    monkeypatch.setattr(bench, "build_markets", fake_build)
    monkeypatch.setattr(bench, "run_trial", fake_trial)
    monkeypatch.setattr(bench, "score_developer_trial", fake_score)

    # Custom set-up folder whose path and `brought` filenames stay identical across edits
    setup_dir = tmp_path / "my-setup"
    (setup_dir / "roles").mkdir(parents=True)
    (setup_dir / "roles" / "developer.md").write_text("# v1 role instructions\n", encoding="utf-8")
    (setup_dir / "bench.yaml").write_text("research:\n  min_independent_windows: 2\n", encoding="utf-8")

    def run_block(out_name: str, seed: int, setup_spec: Setup) -> Path:
        out = tmp_path / out_name
        run_bench(out, [setup_spec], suite="developer", markets=1, runs=1, seed=seed,
                  model=MODEL, keep=False, score_parallel=1, say=lambda _: None)
        return out

    r1 = run_block("r1", 0, read_setup(f"cand={setup_dir}"))
    r2 = run_block("r2", 1, read_setup(f"cand={setup_dir}"))
    ref1 = run_block("ref1", 0, Setup("base", None))
    ref2 = run_block("ref2", 1, Setup("base", None))

    c1 = json.loads((r1 / "scorecard.json").read_text())
    c2 = json.loads((r2 / "scorecard.json").read_text())
    fp1 = c1["setups"][0]["contents_sha256"]
    assert isinstance(fp1, str) and len(fp1) == 64
    assert fp1 == c2["setups"][0]["contents_sha256"]
    first_market = next(iter(c1["markets"]))
    assert fp1 == setup_fingerprint(Instance(r1 / "setups" / "cand" / first_market))

    # Same contents pool cleanly with no unchecked flag or note
    clean = compare_scorecards([r1, r2], [ref1, ref2])
    assert "contents_unchecked" not in clean["first"] and "contents_unchecked" not in clean["second"]
    assert "could not be compared" not in format_comparison(clean)

    # Edit role text at the same path -> same `from` and `brought`, different `contents_sha256` -> refused
    (setup_dir / "roles" / "developer.md").write_text("# v2 role instructions (edited)\n", encoding="utf-8")
    r3_text = run_block("r3_text", 1, read_setup(f"cand={setup_dir}"))
    c3 = json.loads((r3_text / "scorecard.json").read_text())
    assert c3["setups"][0]["from"] == c1["setups"][0]["from"]
    assert c3["setups"][0]["brought"] == c1["setups"][0]["brought"]
    assert c3["setups"][0]["contents_sha256"] != fp1
    with pytest.raises(AgentError, match="different file contents"):
        compare_scorecards([r1, r3_text], [ref1, ref2])

    # Edit bench.yaml research setting -> different `contents_sha256` -> refused
    (setup_dir / "roles" / "developer.md").write_text("# v1 role instructions\n", encoding="utf-8")
    (setup_dir / "bench.yaml").write_text("research:\n  min_independent_windows: 3\n", encoding="utf-8")
    r3_cfg = run_block("r3_cfg", 1, read_setup(f"cand={setup_dir}"))
    with pytest.raises(AgentError, match="different file contents"):
        compare_scorecards([r1, r3_cfg], [ref1, ref2])

    # Any other line of bench.yaml counts too. A comment does not.
    (setup_dir / "bench.yaml").write_text("research:\n  min_independent_windows: 2\nprovider: claude\n", encoding="utf-8")
    r3_opt = run_block("r3_opt", 1, read_setup(f"cand={setup_dir}"))
    with pytest.raises(AgentError, match="different bench.yaml"):
        compare_scorecards([r1, r3_opt], [ref1, ref2])
    (setup_dir / "bench.yaml").write_text("# the same\nresearch: {min_independent_windows: 2}\n", encoding="utf-8")
    assert compare_scorecards([r1, run_block("r3_same", 1, read_setup(f"cand={setup_dir}"))], [ref1, ref2])
    # A scorecard from before bench.yaml was in it is held against a new one by the rest
    doc = json.loads((r3_opt / "scorecard.json").read_text())
    del doc["setups"][0]["options_sha256"]
    (r3_opt / "scorecard.json").write_text(json.dumps(doc))
    assert compare_scorecards([r1, r3_opt], [ref1, ref2])

    # Older scorecards without `contents_sha256`: fall back to OUT/setups/<name>/
    def strip_hash(folder: Path, dest: Path, *, keep_setups: bool = True) -> Path:
        shutil.copytree(folder, dest)
        card_path = dest / "scorecard.json"
        doc = json.loads(card_path.read_text())
        for s in doc["setups"]:
            s.pop("contents_sha256", None)
        card_path.write_text(json.dumps(doc, indent=2))
        if not keep_setups:
            shutil.rmtree(dest / "setups", ignore_errors=True)
        return dest

    old_r1 = strip_hash(r1, tmp_path / "old_r1", keep_setups=True)
    old_r2 = strip_hash(r2, tmp_path / "old_r2", keep_setups=True)
    old_r3 = strip_hash(r3_text, tmp_path / "old_r3", keep_setups=True)

    # Matching legacy folders compare via disk copies cleanly (no note); mixed new+old works too
    res_old = compare_scorecards([old_r1, old_r2], [ref1, ref2])
    assert "contents_unchecked" not in res_old["first"]
    assert "could not be compared" not in format_comparison(res_old)

    res_mix = compare_scorecards([r1, old_r2], [ref1, ref2])
    assert "contents_unchecked" not in res_mix["first"]
    assert "could not be compared" not in format_comparison(res_mix)

    # Mismatched legacy folders (and mixed new+old mismatch) are refused via disk copies
    with pytest.raises(AgentError, match="different file contents"):
        compare_scorecards([old_r1, old_r3], [ref1, ref2])
    with pytest.raises(AgentError, match="different file contents"):
        compare_scorecards([r1, old_r3], [ref1, ref2])

    # Older scorecards lacking BOTH `contents_sha256` and `OUT/setups/`: pool with one-line note
    bare_r1 = strip_hash(r1, tmp_path / "bare_r1", keep_setups=False)
    bare_r2 = strip_hash(r2, tmp_path / "bare_r2", keep_setups=False)
    bare_ref1 = strip_hash(ref1, tmp_path / "bare_ref1", keep_setups=False)
    bare_ref2 = strip_hash(ref2, tmp_path / "bare_ref2", keep_setups=False)

    res_one = compare_scorecards([bare_r1, bare_r2], [ref1, ref2])
    assert res_one["first"].get("contents_unchecked") is True
    assert "contents_unchecked" not in res_one["second"]
    txt_one = format_comparison(res_one)
    note_lines = [line for line in txt_one.splitlines() if "set-up contents could not be compared" in line]
    assert note_lines == ["Note: set-up contents could not be compared for first (cand)."]

    res_both = compare_scorecards([bare_r1, bare_r2], [bare_ref1, bare_ref2])
    assert res_both["first"].get("contents_unchecked") is True and res_both["second"].get("contents_unchecked") is True
    note_lines_both = [line for line in format_comparison(res_both).splitlines()
                       if "set-up contents could not be compared" in line]
    assert note_lines_both == ["Note: set-up contents could not be compared for first (cand) and second (base)."]

    # Provider mismatch is refused
    d_map = {(sit, s): [0.5] for sit in SITUATIONS for s in range(2)}
    p_claude = _dev_block(tmp_path / "p_claude", d_map, seed=0, markets=1, provider="claude")
    p_openai = _dev_block(tmp_path / "p_openai", d_map, seed=1, markets=1, provider="openai")
    with pytest.raises(AgentError, match="different provider"):
        compare_scorecards([p_claude, p_openai], [p_claude, p_openai])


def test_pooled_always_failing_drops_reason_when_blocks_disagree(tmp_path):
    """Pooled `told` is kept (summed) when blocks share the top reason, and omitted when they disagree."""
    a_map = {(sit, s): [0.25] for sit in SITUATIONS for s in range(4)}
    b_map = {(sit, s): [0.75] for sit in SITUATIONS for s in range(4)}
    a1 = _dev_block(tmp_path / "a1", a_map, seed=0, markets=2, setup="v1")
    a2 = _dev_block(tmp_path / "a2", a_map, seed=2, markets=2, setup="v1")
    b1 = _dev_block(tmp_path / "b1", b_map, seed=0, markets=2, setup="v2")
    b2_same = _dev_block(tmp_path / "b2_same", b_map, seed=2, markets=2, setup="v2")
    b2_diff = _dev_block(tmp_path / "b2_diff", b_map, seed=2, markets=2, setup="v2")

    def by_ref_other(n: int) -> tuple:
        ref = f"{n:020X}"
        return failed("explore", "series is not available in this window", {"code": BY_REF.format(ref, n + 5)}, "ValueError")

    def failing_other(n: int) -> list:
        return [UNIVERSE, plain(n), plain(n + 1), plain(n + 2), TESTED, NOTHING, by_ref_other(n), by_ref_other(n + 100)]

    for tag, p, setup, fn in (
        ("a1", a1, "v1", lambda _m, _inf, i: fine(i)),
        ("a2", a2, "v1", lambda _m, _inf, i: fine(i)),
        ("b1", b1, "v2", lambda _m, _inf, i: failing(i)),
        ("b2_same", b2_same, "v2", lambda _m, _inf, i: failing(i)),
        ("b2_diff", b2_diff, "v2", lambda _m, _inf, i: failing_other(i)),
    ):
        _attach_failed_calls(p, setup, tmp_path / f"fc_{tag}", fn)

    # Same top reason across both blocks -> kept and summed
    res_same = compare_scorecards([a1, a2], [b1, b2_same])
    same_rows = res_same[FAILED_CALLS]["second"]["always_failing"]
    assert len(same_rows) == 1 and same_rows[0]["told"] is not None
    assert same_rows[0]["told"]["calls"] == 40
    assert "told in 40 of them:" in format_comparison(res_same)

    # Different top reasons on the same use across the two blocks -> `told` omitted
    res_diff = compare_scorecards([a1, a2], [b1, b2_diff])
    rows = res_diff[FAILED_CALLS]["second"]["always_failing"]
    assert len(rows) == 1
    assert rows[0]["tool"] == "explore"
    assert rows[0]["calls"] == 40 and rows[0]["failed"] == 40 and rows[0]["sessions"] == 20
    assert rows[0]["told"] is None and rows[0]["example"] is None
    text = format_comparison(res_diff)
    assert "WARNING:" in text
    assert "40 of 40 calls failed, in 20 of 20 sessions" in text
    assert "told in " not in text and "for example " not in text


def test_pooled_named_use_does_not_estimate_unlisted_block(tmp_path):
    """When one block lists a named failing use and another block called the tool without listing it,
    do not add the unlisted block's calls to `others`; report that the figure covers only listed runs."""
    a_map = {(sit, s): [0.25] for sit in SITUATIONS for s in range(4)}
    b_map = {(sit, s): [0.75] for sit in SITUATIONS for s in range(4)}
    a1 = _dev_block(tmp_path / "a1", a_map, seed=0, markets=2, setup="v1")
    a2 = _dev_block(tmp_path / "a2", a_map, seed=2, markets=2, setup="v1")
    b1 = _dev_block(tmp_path / "b1", b_map, seed=0, markets=2, setup="v2")
    b2 = _dev_block(tmp_path / "b2", b_map, seed=2, markets=2, setup="v2")

    # b1 calls explore with failing `by_ref` (2 failed + 3 working per session -> 20 failed, 30 others across 10 sessions)
    # b2 calls explore with working `plain` calls only (20 calls across 10 sessions; does NOT list `by_ref`)
    for tag, p, setup, fn in (
        ("a1", a1, "v1", lambda _m, _inf, i: fine(i)),
        ("a2", a2, "v1", lambda _m, _inf, i: fine(i)),
        ("b1", b1, "v2", lambda _m, _inf, i: failing(i)),
        ("b2", b2, "v2", lambda _m, _inf, i: fine(i)),
    ):
        _attach_failed_calls(p, setup, tmp_path / f"fc_{tag}", fn)

    b1_row = json.loads(b1.read_text())[FAILED_CALLS]["setups"]["v2"]["always_failing"][0]
    res = compare_scorecards([a1, a2], [b1, b2])
    pooled_row = res[FAILED_CALLS]["second"]["always_failing"][0]

    # Exact numbers from the listed block only — b2's explore calls were NOT estimated into `others`
    assert pooled_row["calls"] == b1_row["calls"]
    assert pooled_row["failed"] == b1_row["failed"]
    assert pooled_row["sessions"] == b1_row["sessions"]
    assert pooled_row["others"] == b1_row["others"]
    assert pooled_row["others_failed"] == b1_row["others_failed"]
    assert pooled_row["blocks_listed"] == 1
    assert pooled_row["blocks_total"] == 2
    assert pooled_row["listed_sessions"] == 10

    text = format_comparison(res)
    assert f"in {b1_row['sessions']} of 10 sessions" in text
    assert "second (v2): figures cover only the 1 of 2 pooled runs (10 of 20 sessions) that listed this use" in text


def test_pooled_any_use_rechecks_threshold(tmp_path):
    """Whole-tool (`ANY_USE`) warnings are re-checked against NEARLY/FEWEST_CALLS/FEWEST_SESSIONS on pooled totals."""
    a_map = {(sit, s): [0.25] for sit in SITUATIONS for s in range(4)}
    b_map = {(sit, s): [0.75] for sit in SITUATIONS for s in range(4)}

    # Subcase A: b1 fails 100% of explore calls (20/20 -> ANY_USE), b2 succeeds 100% (20/20) -> 50% < 90% -> dropped!
    a1 = _dev_block(tmp_path / "a1", a_map, seed=0, markets=2, setup="v1")
    a2 = _dev_block(tmp_path / "a2", a_map, seed=2, markets=2, setup="v1")
    b1 = _dev_block(tmp_path / "b1", b_map, seed=0, markets=2, setup="v2")
    b2 = _dev_block(tmp_path / "b2", b_map, seed=2, markets=2, setup="v2")
    for tag, p, setup, fn in (
        ("a1", a1, "v1", lambda _m, _inf, i: fine(i)),
        ("a2", a2, "v1", lambda _m, _inf, i: fine(i)),
        ("b1", b1, "v2", lambda _m, _inf, i: [UNIVERSE, TESTED, by_ref(i), by_ref(i + 100)]),
        ("b2", b2, "v2", lambda _m, _inf, i: fine(i)),
    ):
        _attach_failed_calls(p, setup, tmp_path / f"fcA_{tag}", fn)

    assert json.loads(b1.read_text())[FAILED_CALLS]["setups"]["v2"]["always_failing"][0]["use"] == ANY_USE
    res_drop = compare_scorecards([a1, a2], [b1, b2])
    assert res_drop[FAILED_CALLS]["second"]["always_failing"] == []
    assert "WARNING:" not in format_comparison(res_drop)

    # Subcase B: b1 fails 20/20 explore calls (ANY_USE); b2 makes 1 working explore call in 1 market -> 20/21 >= 90% -> kept with told!
    b2_one_ok = _dev_block(tmp_path / "b2_one_ok", b_map, seed=2, markets=2, setup="v2")
    _attach_failed_calls(
        b2_one_ok, "v2", tmp_path / "fcB_b2",
        lambda m, _inf, i: [UNIVERSE, TESTED, plain(i)] if m == "m01" else [UNIVERSE, TESTED],
    )
    res_keep_ok = compare_scorecards([a1, a2], [b1, b2_one_ok])
    kept_ok = res_keep_ok[FAILED_CALLS]["second"]["always_failing"]
    assert len(kept_ok) == 1 and kept_ok[0]["use"] == ANY_USE
    assert kept_ok[0]["calls"] == 21 and kept_ok[0]["failed"] == 20 and kept_ok[0]["sessions"] == 10
    assert kept_ok[0]["told"] is not None  # 0 unlisted failures -> b1's told is still exact

    # Subcase C: b1 fails 20/20 explore calls (ANY_USE); b2 makes 1 working + 1 failing call in 1 session -> 21/22 >= 90% -> kept, told omitted!
    b2_one_mix = _dev_block(tmp_path / "b2_one_mix", b_map, seed=2, markets=2, setup="v2")
    _attach_failed_calls(
        b2_one_mix, "v2", tmp_path / "fcC_b2",
        lambda m, _inf, i: [UNIVERSE, TESTED, plain(i), by_ref(i)] if m == "m01" else [UNIVERSE, TESTED],
    )
    res_keep_mix = compare_scorecards([a1, a2], [b1, b2_one_mix])
    kept_mix = res_keep_mix[FAILED_CALLS]["second"]["always_failing"]
    assert len(kept_mix) == 1 and kept_mix[0]["use"] == ANY_USE
    assert kept_mix[0]["calls"] == 22 and kept_mix[0]["failed"] == 21 and kept_mix[0]["sessions"] == 11
    assert kept_mix[0]["told"] is None and kept_mix[0]["example"] is None
