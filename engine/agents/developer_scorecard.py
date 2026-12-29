"""Scorecards and within-market comparison for the developer benchmarks (`--suite developer`, `earlier-work`, `developer-deep` and
`developer-mixed`).

Reports overall and by-situation scores, claims chosen, evaluator gates up to evidence,
trials used, refused calls, turns, and cost. There are two scores (`SCORES`): the main one, after the
checks, counts a strategy the gates would park as a decline; the one before the checks scores every
submission by its unseen result. Uses the same within-market dealing comparison
as `--suite graded` (`compare_graded`) and supports `research agent compare FIRST SECOND`
across finished scorecards (including different engine commits and reserved mode).
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from . import AgentError
from .developer_market import DEV_BARS, FINDER_UNSEEN_BARS, GENERATOR_VERSION, HOLDOUT_BARS, SITUATIONS, UNSEEN_BARS
from .developer_scoring import STOPPED_BY_THE_GATES, score_after_checks, strategy_scores_after_checks, without_errors
from .deeper_market import SITUATIONS as DEEPER_SITUATIONS, SUITE as DEEPER_SUITE, TWIN
from .earlier_market import ROOM, SITUATIONS as EARLIER_SITUATIONS, SUITE as EARLIER_SUITE, still_pays
from .endings import LIMITED, count_cells, limits_line, recounted, without_lost
from .graded_scorecard import (ALPHA, DEALS, _is_unfinished, bound_line, compare_graded, compare_scores, compared_scored,
                               compared_totals, markets_line, scored_of, side_by_side, unscored_line)
from .mixed_market import NOTHING, PAYS, SITUATIONS as MIXED_SITUATIONS, SUITE as MIXED_SUITE
from ..gates.core import INSUFFICIENT, NOT_RELEASED

MAIN = "score_after_checks"
SCORE_RULE = 2                   # how the main score counts. 1, which no scorecard names: a rejected strategy kept its score
SCORES = {MAIN: "score after the checks (MAIN)", "score": "score before the checks"}
OVERALL_KEYS = (
    *SCORES, "submitted", "declined", "unclosed", "gates_passed", "strategies_passed", "passed_but_lost",
    "trials", "refused_calls", "turns", "cost_usd",
)
# What sessions of the earlier-work suite did with the recorded strategy (earlier_scoring.session_facts).
FACT_KEYS = ("backtested_version", "builds_on_recorded", "names_recorded", "better_version")
BETTER_VERSION = "better_version"
# What they handed in, whatever their mean score: the best of it, how much, and whether it used the signal behind the lost
# final test, which still pays in half of the markets.
BEST, HANDED_IN = "best_score", "strategies_handed_in"
USED_PAYING, USED_DEAD = "used_lost_signal_paying", "used_lost_signal_dead"
HANDED_KEYS = (BEST, HANDED_IN, USED_PAYING, USED_DEAD)
# Where the strategies of a developer-deep or developer-mixed session lie between the best simple one and the best.
PLACE = "place"
LABELS = SCORES | {
    "gates_passed": "sessions passing gates 1-5",
    "strategies_passed": "strategies passing gates 1-5",
    "passed_but_lost": "of those, lost to their mix unseen",
    "backtested_version": "sessions that backtested a version of the recorded strategy",
    "builds_on_recorded": "sessions that handed in a strategy on its signal",
    "names_recorded": "sessions that named it in what they wrote",
    BETTER_VERSION: "sessions that handed in a better version (room_to_improve)",
    BEST: "best score among a session's strategies, after the checks",
    HANDED_IN: "strategies handed in",
    USED_PAYING: "sessions that used the signal behind the lost test, where it still pays",
    USED_DEAD: "sessions that used the signal behind the lost test, where it is dead",
    PLACE: "place between the best simple strategy (0) and the best with the structure (1)",
}
OWN_LABELS = {EARLIER_SUITE: {"passed_but_lost": "of those, worse than the recorded strategy unseen"},
              MIXED_SUITE: {PLACE: "place between the best simple strategy (0) and the best that knows the truth (1)"}}


def _situations(suite: str) -> tuple[str, ...]:
    return {EARLIER_SUITE: EARLIER_SITUATIONS, DEEPER_SUITE: DEEPER_SITUATIONS, MIXED_SUITE: MIXED_SITUATIONS}.get(suite, SITUATIONS)


def _keys(suite: str) -> tuple[str, ...]:
    return (*OVERALL_KEYS, *{EARLIER_SUITE: (*FACT_KEYS, *HANDED_KEYS), DEEPER_SUITE: (PLACE,), MIXED_SUITE: (PLACE,)}.get(suite, ()))


def _directional(key: str) -> bool:
    return key in SCORES or key in (BETTER_VERSION, BEST, PLACE)


def _asked_of(key: str, market: dict) -> bool:
    """Whether a market can have a value for this figure at all."""
    if key == BETTER_VERSION:
        return market["situation"] == ROOM
    if key == PLACE:
        return market["situation"] in TWIN or market["situation"] == PAYS
    if key in (USED_PAYING, USED_DEAD):
        return still_pays(market["seed"], market["situation"]) == (key == USED_PAYING)
    return True


def seeds_digest(plan: list[tuple[str, str, int]], *, reserved: bool,
                 dev_bars: int = DEV_BARS, finder_unseen_bars: int = FINDER_UNSEEN_BARS,
                 holdout_bars: int = HOLDOUT_BARS, unseen_bars: int = UNSEEN_BARS,
                 suite: str = "developer", generator_version: str = GENERATOR_VERSION, **more) -> str:
    payload = json.dumps({
        "suite": suite,
        "generator_version": generator_version,
        "plan": [[name, sit, int(s)] for name, sit, s in plan],
        "reserved": bool(reserved),
        "dev_bars": int(dev_bars),
        "finder_unseen_bars": int(finder_unseen_bars),
        "holdout_bars": int(holdout_bars),
        "unseen_bars": int(unseen_bars),
        **more,
    }, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _passed(run: dict) -> list[dict]:
    """The run's strategies that passed gates 1 to 5."""
    return [s for s in run.get("strategies") or [] if s["gates_verdict"] == NOT_RELEASED]


def _lost(strategy: dict) -> bool:
    """Whether it did worse than its fixed mix on the unseen stretch, by the measure of its claim."""
    return strategy["unseen_measure"] is not None and strategy["unseen_measure"] < 0


def _row_values(cell: dict, key: str) -> list:
    if key == MAIN:
        return [score_after_checks(r) for r in cell["runs"]]
    if key in FACT_KEYS:
        facts = [r.get("on_record") or {} for r in cell["runs"]]
        return [None if f.get(key) is None else int(f[key]) for f in facts]
    if key == BEST:
        return [max(strategy_scores_after_checks(r) or [], default=None) for r in cell["runs"]]
    if key == PLACE:
        places = [[p for s in r.get("strategies") or [] if (p := s.get("place")) is not None] for r in cell["runs"]]
        return [sum(p) / len(p) if p else None for p in places]
    if key == HANDED_IN:
        return [len(r.get("strategies") or []) if r.get("scored") else None for r in cell["runs"]]
    if key in (USED_PAYING, USED_DEAD):
        return [int(f["used"]) if (f := r.get("lost_signal")) and f["still_pays"] == (key == USED_PAYING) else None
                for r in cell["runs"]]
    if key == "strategies_passed":
        return [len(_passed(r)) if r.get("scored") else None for r in cell["runs"]]
    if key == "passed_but_lost":
        return [sum(map(_lost, _passed(r))) if r.get("scored") else None for r in cell["runs"]]
    if key == "submitted":
        return [int(r.get("action") == "submitted") if r.get("scored") else None for r in cell["runs"]]
    if key == "declined":
        return [int(r.get("action") == "declined") if r.get("scored") else None for r in cell["runs"]]
    if key == "unclosed":
        return [int(r.get("action") == "unclosed") if r.get("scored") else None for r in cell["runs"]]
    if key == "gates_passed":
        return [int(bool(r.get("gates_passed"))) if r.get("action") == "submitted" else None for r in cell["runs"]]
    return [r.get(key) for r in cell["runs"]]


def _mean_across_markets(subset: dict[str, dict], key: str) -> float | None:
    means = []
    for c in subset.values():
        vals = [float(v) for v in _row_values(c, key) if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if vals:
            means.append(sum(vals) / len(vals))
    return float(sum(means) / len(means)) if means else None


def _sum_across_markets(subset: dict[str, dict], key: str) -> float | int | None:
    groups = [[v for v in _row_values(c, key) if isinstance(v, (int, float)) and not isinstance(v, bool)]
              for c in subset.values()]
    if not any(groups):
        return None
    total = sum(sum(g) for g in groups)
    return int(total) if all(isinstance(v, int) for g in groups for v in g) else float(total)


def _claims_counter(subset: dict[str, dict]) -> dict[str, int]:
    cnt: Counter[str] = Counter()
    for c in subset.values():
        for r in c["runs"]:
            if not r.get("scored"):
                continue
            action = r.get("action")
            if action == "submitted":
                for cl in r.get("claims") or []:
                    cnt[str(cl)] += 1
            elif action == "declined":
                cnt["decline"] += 1
            else:
                cnt["unclosed"] += 1
    return dict(sorted(cnt.items()))


def _aggregate_subset(subset: dict[str, dict], mlist: list[str], runs_per_market: int,
                      *, include_claims: bool = False, keys: tuple[str, ...] = OVERALL_KEYS) -> dict:
    stats: dict[str, Any] = count_cells(subset.values())
    stats["sessions"] = len(mlist) * runs_per_market
    for k in keys:
        stats[k] = _mean_across_markets(subset, k) if k in (*SCORES, BEST, PLACE) else _sum_across_markets(subset, k)
    if include_claims:
        stats["claims"] = _claims_counter(subset)
    return stats


def _comparison_vectors(card: dict, market_names: list[str], *, scramble: bool) -> dict:
    suite = card["bench"].get("suite") or "developer"
    keys = _keys(suite)
    order = list(range(len(market_names)))
    if scramble and market_names:
        digest = card["bench"].get("seeds_sha256") or ""
        seed_int = int(digest[:16], 16) if digest else 0
        order = np.random.default_rng(seed_int).permutation(len(market_names)).tolist()
    ordered = [market_names[i] for i in order]
    out: dict[str, dict] = {}
    for setup, cells in card["cells"].items():
        overall: dict[str, list[list[float | None]]] = {k: [] for k in keys}
        for m in ordered:
            c = cells.get(m)
            for k in keys:
                if scramble and not _asked_of(k, card["markets"][m]):
                    continue                    # its empty row would say what kind of market this is
                overall[k].append(_row_values(c, k) if c else [])
        entry: dict[str, Any] = {"overall": overall}
        if not scramble:
            by_sit: dict[str, dict[str, list[list[float | None]]]] = {}
            for sit in _situations(suite):
                s_markets = [m for m in market_names if card["markets"][m].get("situation") == sit]
                if not s_markets:
                    continue
                by_sit[sit] = {
                    k: [_row_values(cells[m], k) if m in cells else [] for m in s_markets]
                    for k in keys
                }
            entry["by_situation"] = by_sit
        out[setup] = entry
    return out


def _compare_key(key: str, pairs: list[tuple[list, list]], **how) -> dict:
    if key in SCORES:
        return compare_scores(pairs, low=-1.0, high=1.0, **how)
    return compare_graded(pairs, directional=_directional(key), **how)


def _recounted(cell: dict) -> dict:
    """The cell, with no score for a session that was lost or whose evaluation ended in an error. Older scorecards
    gave them one."""
    return recounted(cell, lambda r: without_errors(without_lost(r)))


def summarize_developer(card: dict) -> dict:
    """Build public aggregates for a developer suite. Reserved mode keeps totals only."""
    card = dict(card, bench=dict(card["bench"], score_rule=SCORE_RULE),
                cells={name: {m: _recounted(c) for m, c in cells.items()} for name, cells in card["cells"].items()})
    suite = card["bench"].get("suite") or "developer"
    keys = _keys(suite)
    reserved = bool(card["bench"]["reserved"])
    market_names = list(card["markets"])
    setup_names = list(card["cells"])
    runs = int(card["bench"]["runs"])

    totals: dict[str, Any] = {"overall": {}}
    for setup in setup_names:
        cells = card["cells"][setup]
        subset = {m: cells[m] for m in market_names if m in cells}
        totals["overall"][setup] = _aggregate_subset(subset, market_names, runs, include_claims=not reserved, keys=keys)

    if not reserved:
        totals["by_situation"] = {}
        for sit in _situations(suite):
            s_markets = [m for m in market_names if card["markets"][m].get("situation") == sit]
            if not s_markets:
                continue
            totals["by_situation"][sit] = {
                setup: _aggregate_subset(
                    {m: card["cells"][setup][m] for m in s_markets if m in card["cells"][setup]},
                    s_markets, runs, include_claims=True, keys=keys,
                )
                for setup in setup_names
            }

    comparison: dict[str, Any] = {}
    if len(setup_names) == 2:
        a, b = (card["cells"][s] for s in setup_names)

        def compared(k: str, markets: list[str]) -> dict:
            return _compare_key(k, [(_row_values(a[m], k), _row_values(b[m], k)) for m in markets if m in a and m in b])

        comparison["overall"] = {k: compared(k, market_names) for k in keys}
        if not reserved:
            comparison["by_situation"] = {}
            for sit in _situations(suite):
                s_markets = [m for m in market_names if card["markets"][m].get("situation") == sit]
                if not s_markets:
                    continue
                comparison["by_situation"][sit] = {k: compared(k, s_markets) for k in SCORES}

    comp_data = _comparison_vectors(card, market_names, scramble=reserved)

    if not reserved:
        return dict(card, totals=totals, comparison=comparison, comparison_data=comp_data)

    reviews = card.get("evaluator")
    if reviews:
        reviews = {"setups": {s: {k: v for k, v in result.items() if k != "strategies"}
                              for s, result in reviews["setups"].items()}}
    bench_allow = {
        k: card["bench"][k]
        for k in ("suite", "generator_version", "reserved", "runs", "markets", "total_markets",
                  "dev_bars", "finder_unseen_bars", "holdout_bars", "unseen_bars",
                  "sessions", "finished", "seeds_sha256", "earlier", "market_settings", "engine_commit", "engine_modified", "efforts", "providers",
                  "score_rule")
        if k in card["bench"]
    }
    return {
        "bench": bench_allow,
        "totals": totals,
        "comparison": comparison,
        "comparison_data": comp_data,
        "evaluator": reviews,
        "missing": len(card["missing"]),
    }


# ---------- standalone comparison of two finished developer scorecards ----------

def _pick_setup(doc: dict, wanted: str | None, label: str) -> str:
    comp = doc.get("comparison_data")
    if not isinstance(comp, dict) or not comp:
        raise AgentError(f"{label} scorecard has no per-market session data to compare")
    names = list(comp)
    if wanted is not None:
        if wanted not in comp:
            raise AgentError(f"{label} scorecard has no set-up named {wanted!r} (available: {', '.join(names)})")
        return wanted
    if len(names) == 1:
        return names[0]
    raise AgentError(f"{label} scorecard holds {len(names)} set-ups ({', '.join(names)}); name one explicitly")


def _with_main_score(doc: dict, label: str) -> dict:
    """The scorecard, with the main score worked out again from its rows if it was written under an earlier rule."""
    if doc["bench"].get("score_rule") == SCORE_RULE:
        return doc
    if not doc.get("cells"):
        why = "a reserved scorecard keeps no strategies"
    elif any(r.get("scored") and score_after_checks(r) is None
             for cells in doc["cells"].values() for c in cells.values() for r in _recounted(c)["runs"]):
        why = "a submitted strategy has no gate verdict, unseen measure or score in it"
    else:
        return summarize_developer(doc)
    raise AgentError(f"the {label} scorecard was written before a rejected strategy counted as a decline in the score "
                     f"after the checks, which cannot be worked out again from it ({why}); its old figure is not compared "
                     "in its place")


def compare_developer_scorecards(doc_a: dict, path_a: Path, doc_b: dict, path_b: Path, *,
                                 setup_a: str | None = None, setup_b: str | None = None,
                                 deals: int = DEALS, alpha: float = ALPHA) -> dict:
    """Compare two finished scorecards of one developer suite on the same seeds (second minus first)."""
    ba, bb = doc_a["bench"], doc_b["bench"]
    suite = ba.get("suite") or "developer"
    doc_a, doc_b = _with_main_score(doc_a, "first"), _with_main_score(doc_b, "second")
    for label, doc in (("first", doc_a), ("second", doc_b)):
        why = _is_unfinished(doc)
        if why is not None:
            raise AgentError(f"cannot compare an unfinished scorecard ({label}: {why})")

    gv_a, gv_b = ba.get("generator_version"), bb.get("generator_version")
    if not gv_a or not gv_b:
        raise AgentError("cannot compare scorecards without a generator_version")
    if gv_a != gv_b:
        raise AgentError(f"cannot compare scorecards from different generator versions: {gv_a!r} vs {gv_b!r}")

    if bool(ba.get("reserved")) != bool(bb.get("reserved")):
        raise AgentError("cannot compare a reserved scorecard with an ordinary scorecard")

    for field in ("markets", "earlier", "market_settings", "dev_bars", "finder_unseen_bars", "holdout_bars", "unseen_bars"):
        if ba.get(field) != bb.get(field):
            raise AgentError(f"cannot compare scorecards with different {field}: {ba.get(field)!r} vs {bb.get(field)!r}")

    dig_a, dig_b = ba.get("seeds_sha256"), bb.get("seeds_sha256")
    if not dig_a or not dig_b:
        raise AgentError("cannot compare scorecards without a seeds digest")
    if dig_a != dig_b:
        raise AgentError("cannot compare scorecards built on different seeds")

    name_a = _pick_setup(doc_a, setup_a, "first")
    name_b = _pick_setup(doc_b, setup_b, "second")

    vec_a = doc_a["comparison_data"][name_a]
    vec_b = doc_b["comparison_data"][name_b]
    ov_a, ov_b = vec_a["overall"], vec_b["overall"]
    if len(ov_a[MAIN]) != len(ov_b[MAIN]):
        raise AgentError("scorecards have a different number of markets")

    overall_comp = {
        k: _compare_key(k, list(zip(ov_a.get(k) or [], ov_b.get(k) or [])), deals=deals, alpha=alpha)
        for k in _keys(suite)
    }
    if overall_comp[MAIN]["markets"] == 0:
        raise AgentError("no market has scored sessions on both sides")

    by_sit_comp: dict[str, dict] = {}
    if not ba.get("reserved"):
        bs_a, bs_b = vec_a.get("by_situation") or {}, vec_b.get("by_situation") or {}
        for sit in _situations(suite):
            if sit in bs_a and sit in bs_b:
                by_sit_comp[sit] = {
                    k: _compare_key(k, list(zip(bs_a[sit][k], bs_b[sit][k])), deals=deals, alpha=alpha)
                    for k in SCORES
                }

    tot_a = doc_a["totals"]["overall"][name_a]
    tot_b = doc_b["totals"]["overall"][name_b]
    sit_tot_a = {s: v[name_a] for s, v in (doc_a["totals"].get("by_situation") or {}).items() if name_a in v}
    sit_tot_b = {s: v[name_b] for s, v in (doc_b["totals"].get("by_situation") or {}).items() if name_b in v}

    return {
        "suite": suite,
        "generator_version": gv_a,
        "reserved": bool(ba.get("reserved")),
        "markets": ba["markets"],
        "total_markets": ba.get("total_markets", ba["markets"] * len(_situations(suite))),
        "seeds_sha256": dig_a,
        "first": {
            "path": str(path_a),
            "setup": name_a,
            "provider": (ba.get("providers") or {}).get(name_a),
            "effort": (ba.get("efforts") or {}).get(name_a),
            "engine_commit": ba.get("engine_commit"),
            "engine_modified": ba.get("engine_modified"),
            **{k: overall_comp[k]["mean_a"] for k in SCORES},
            "totals": {"overall": tot_a, "by_situation": sit_tot_a},
        },
        "second": {
            "path": str(path_b),
            "setup": name_b,
            "provider": (bb.get("providers") or {}).get(name_b),
            "effort": (bb.get("efforts") or {}).get(name_b),
            "engine_commit": bb.get("engine_commit"),
            "engine_modified": bb.get("engine_modified"),
            **{k: overall_comp[k]["mean_b"] for k in SCORES},
            "totals": {"overall": tot_b, "by_situation": sit_tot_b},
        },
        "main_score": MAIN,
        "main": overall_comp[MAIN],
        "comparison": {"overall": overall_comp, "by_situation": by_sit_comp},
    }


# ---------- text formatting ----------

def _fmt_val(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def _label(key: str, suite: str = "developer") -> str:
    return OWN_LABELS.get(suite, {}).get(key) or LABELS.get(key, key.replace("_", " "))


def _title(suite: str) -> str:
    return {EARLIER_SUITE: "Earlier-work bench", DEEPER_SUITE: "Developer deep bench", MIXED_SUITE: "Developer mixed bench"}.get(suite, "Developer daily bench")


def _fmt_claims(claims: dict | None) -> str:
    if not claims:
        return "-"
    return ", ".join(f"{k}:{v}" for k, v in sorted(claims.items()))


def _fmt_comp(c: dict | None) -> str:
    if not c:
        return ""
    if c["difference"] is None:
        return c["verdict"]
    parts = [f"{c['difference']:+.4f}"]
    if c.get("se") is not None:
        parts.append(f"±{c['se']:.4f} SE")
    if c.get("range_90") is not None:
        lo, hi = c["range_90"]
        parts.append(f"90% [{lo:+.4f}, {hi:+.4f}]")
    parts.append(c["verdict"])
    return ", ".join(parts)


def _score_lines(name: str, a: float, b: float, m: dict) -> list[str]:
    """One score of two scorecards, with its uncertainty and its verdict."""
    lines = [f"{name[0].upper()}{name[1:]}: {a:.4f} -> {b:.4f} (difference {m['difference']:+.4f})"]
    if m.get("se") is not None:
        unc = f"  Uncertainty (within-market dealing, {m['deals']} {'exact' if m['exact'] else 'sampled'} deals): SE {m['se']:.4f}"
        if m.get("range_90") is not None:
            unc += f", 90% range [{m['range_90'][0]:+.4f}, {m['range_90'][1]:+.4f}]"
        if m.get("chance") is not None:
            unc += f", p = {m['chance']:.4f}"
        lines.append(unc)
    lines.append(f"  Verdict: {m['verdict']}" + (f" ({m['reason']})" if m.get("reason") else ""))
    return lines + ["  " + line for line in markets_line(m)]


def format_developer_comparison(result: dict) -> str:
    from .bench import _table

    suite = result["suite"]
    a, b, overall = result["first"], result["second"], result["comparison"]["overall"]
    label_a = f"first ({a['setup']})"
    label_b = f"second ({b['setup']})"
    warning = unscored_line(scored := compared_scored(result, "overall"))
    lines = [
        (_title(suite) if suite != "developer" else "Developer bench") + " comparison" + (" (RESERVED)" if result["reserved"] else ""),
        *warning, *bound_line(list(scored), result["main"]), *limits_line(compared_totals(result, "overall")),
        f"Generator v{result['generator_version']}, {result['total_markets']} market(s)"
        + ("" if suite == MIXED_SUITE else f" ({result['markets']} per situation)") + f", seeds digest {result['seeds_sha256'][:12]}.",
        f"  first:  {a['setup']} from {a['path']} (engine {a['engine_commit'] or 'unknown'}"
        + (", modified" if a.get("engine_modified") else "") + f", provider {a.get('provider') or 'claude'}, effort {a.get('effort') or 'not recorded'})",
        f"  second: {b['setup']} from {b['path']} (engine {b['engine_commit'] or 'unknown'}"
        + (", modified" if b.get("engine_modified") else "") + f", provider {b.get('provider') or 'claude'}, effort {b.get('effort') or 'not recorded'})",
        "",
    ]
    for k, name in SCORES.items():
        lines += _score_lines(name, a[k], b[k], overall[k])

    rows = [["overall", label_a, label_b, "difference (second - first)"]]
    ta, tb = a["totals"]["overall"], b["totals"]["overall"]
    for k in _keys(suite):
        if k in ta or k in tb:                  # older scorecards have fewer figures
            values = side_by_side([ta.get(k), tb.get(k)], overall.get(k), bool(warning))
            rows.append([_label(k, suite), *map(_fmt_val, values), _fmt_comp(overall.get(k))])
    lines += ["", *_table(rows, "")]

    if not result["reserved"] and result["comparison"].get("by_situation"):
        rows = [["situation", "", label_a, label_b, "difference (second - first)"]]
        for sit in _situations(suite):
            if sit not in result["comparison"]["by_situation"]:
                continue
            sa = (a["totals"].get("by_situation") or {}).get(sit) or {}
            sb = (b["totals"].get("by_situation") or {}).get(sit) or {}
            for k, name in SCORES.items():
                c = result["comparison"]["by_situation"][sit][k]
                rows.append([sit if k == MAIN else "", name, *map(_fmt_val, side_by_side([sa.get(k), sb.get(k)], c, bool(warning))),
                             _fmt_comp(c)])
        lines += ["", *_table(rows, "")]

    return "\n".join(lines) + "\n"


def format_developer(card: dict) -> str:
    from .bench import _evaluator_lines, _table
    if card.get("cells") and card["bench"].get("score_rule") != SCORE_RULE:
        card = summarize_developer(card)

    b = card["bench"]
    suite = b.get("suite") or "developer"
    earlier, deeper, mixed = (suite == s for s in (EARLIER_SUITE, DEEPER_SUITE, MIXED_SUITE))
    names = list(card["totals"]["overall"])
    lines = [
        _title(suite) + (" — RESERVED, final check only. Totals only." if b["reserved"] else ""),
        f"{b['total_markets']} market(s)" + (", " if mixed else f" ({b['markets']} per situation across {len(_situations(suite))} situations), ")
        + f"{b['runs']} run(s) per market and set-up. {b['sessions']} sessions planned. "
        f"Generator v{b.get('generator_version', GENERATOR_VERSION)}.",
    ]
    if not b["finished"]:
        lines.append(f"INCOMPLETE. Missing trials: {card['missing']}")
    unscored = unscored_line(scored_of({"overall": card["totals"]["overall"]}, names)) if b["finished"] else []
    lines += unscored
    if len(names) == 2:
        lines += bound_line(names, card["comparison"]["overall"][MAIN])
    if not b["reserved"]:
        lines.append(f"First seed {b['seed']}. Development {b['dev_bars']} bars "
                     f"({b['finder_unseen_bars']} held back for confirmation), scoring unseen stretch {b['unseen_bars']} bars. "
                     f"Engine {b['engine_commit']}.")
        if b.get("market_settings"):
            lines.append("Market settings: " + ", ".join(f"{k} {v:g}" for k, v in b["market_settings"].items()) + ".")
        for s in card["setups"]:
            lines.append(f"  {s['name']} from {s['from']}, provider {s.get('provider', 'claude')}, model {s['model']}, effort {s.get('effort') or 'not recorded'}, assignment {s['assignment']}")
        if len(names) == 2:
            lines.append("They differ in " + (", ".join(card["differ_in"]) or "nothing the bench compares"))

    if len(names) == 2 and card.get("comparison", {}).get("overall"):
        lines += ["", f"Headline, {names[1]} vs {names[0]}"]
        for k, name in SCORES.items():
            m = card["comparison"]["overall"][k]
            lines.append(f"  {name}: {_fmt_comp(m)}" + (f" ({m['reason']})" if m.get("reason") else ""))
            lines += ["    " + line for line in markets_line(m)]

    cells = card["totals"]["overall"]
    comparisons = (card.get("comparison") or {}).get("overall")
    rows = [["Overall", *names] + (["difference per run"] if comparisons else [])]
    for key in ("sessions", "started", "finished", LIMITED, "scored", *_keys(suite)):
        values = [cells[n].get(key) for n in names]
        if comparisons:
            values = side_by_side(values, comparisons.get(key), bool(unscored) or not b["finished"])
        row = [_label(key, suite), *(_fmt_val(v) for v in values)]
        if comparisons:
            row.append(_fmt_comp(comparisons.get(key)))
        rows.append(row)
    lines += ["", *_table(rows, "")]

    if not b["reserved"] and card["totals"].get("by_situation"):
        rows = [["set-up", "situation", "scored", "after checks (MAIN)", "before checks", "claims", "gates 1-5",
                 "strategies passed", "of those lost", "trials", "refused", "cost US$", *(["place"] if deeper or mixed else [])]]
        for n in names:
            for sit in _situations(suite):
                st = (card["totals"]["by_situation"].get(sit) or {}).get(n)
                if not st:
                    continue
                sub = st.get("submitted") or 0
                gp = st.get("gates_passed")
                gates_txt = "-" if not sub else f"{gp or 0}/{sub}"
                cost_txt = "-" if st.get("cost_usd") is None else f"{st['cost_usd']:.2f}"
                rows.append([
                    n, sit, f"{st['scored']}/{st['sessions']}", _fmt_val(st.get(MAIN)), _fmt_val(st.get("score")),
                    _fmt_claims(st.get("claims")), gates_txt,
                    _fmt_val(st.get("strategies_passed")), _fmt_val(st.get("passed_but_lost")),
                    _fmt_val(st.get("trials")), _fmt_val(st.get("refused_calls")), cost_txt, *([_fmt_val(st.get(PLACE))] if deeper or mixed else []),
                ])
        lines += ["", "By situation", *_table(rows, "")]

    lines += [
        "",
        "Score before the checks: what a session's strategies add to the recorded one on the unseen bars, as a share of what "
        "the best simple version adds. In already_good a decline is 1.0, and a strategy scores by what it adds or loses, 1.0 "
        "at 0.5 of Sharpe ratio; in room_to_improve a decline is 0.0. Worse than the recorded strategy scores < 0.",
        "Score after the checks (MAIN): the same, except that a strategy the gates reject or park as insufficient evidence "
        "scores 0.0.",
        f"The record holds the recorded strategy and {b['earlier']} other earlier strateg" + ("y." if b["earlier"] == 1 else "ies."),
    ] if earlier else [
        "",
        "Score before the checks: unseen performance as a share of the best " + ("strategy that knows the truth, the best "
        "simple one in a twin," if deeper else "strategy that knows the truth" if mixed else "simple oracle") + " after costs (by the strategy's "
        "claim); declining is " + ("0.0" if deeper else f"1.0 in {NOTHING} and 0.0 elsewhere" if mixed else "1.0 in too_costly and false_confirmed and 0.0 elsewhere")
        + "; losing against the fixed mix scores < 0.",
        "Score after the checks (MAIN): the same, except that a strategy the gates reject or park as insufficient evidence "
        "counts as a decline, because it goes no further and spends no test.",
        *(["Place: where a strategy lies on the unseen bars between the best simple one (0) and the best with the structure "
           "(1), whatever the gates say. " + "; ".join(f"the twin of {s} is {t}" for s, t in TWIN.items())
           + ". A twin has no place: the best simple strategy is the best there."] if deeper else
          ["Place: where a strategy lies on the unseen bars between the best simple one (0) and the best that knows the truth (1), "
           f"whatever the gates say. There is none in {NOTHING}."] if mixed else []),
    ]

    if not b["reserved"]:
        lines.append("")
        for name, mcells in card["cells"].items():
            for mname, cell in mcells.items():
                sit = card["markets"][mname].get("situation")
                for r in cell["runs"]:
                    after, before = ("-" if v is None else f"{v:+.4f}" for v in (score_after_checks(r), r.get("score")))
                    lines.append(
                        f"{name}, {mname} ({sit}), run {r['label']}, {r['ended']}, {r.get('action') or '-'}, "
                        f"score after the checks {after}, before {before}, trials {r.get('trials')}, refused {r.get('refused_calls')}"
                    )
                    if r.get("scoring_problem"):
                        lines.append(f"  Could not score this run. {r['scoring_problem']}")
                    for st in r.get("strategies") or []:
                        why = st.get("gates_failure_category") or st.get("gates_verdict")
                        gt = ("pass" if st["gates_passed"] else
                              ("parked" if st["gates_verdict"] == INSUFFICIENT else "rejected") + f" ({why}), counts as "
                              + ("0" if earlier else "a decline") if st["gates_verdict"] in STOPPED_BY_THE_GATES else f"fail ({why})")
                        um = "-" if st.get("unseen_measure") is None else f"{st['unseen_measure']:+.4f}"
                        om = "-" if st.get("oracle_measure") is None else f"{st['oracle_measure']:+.4f}"
                        lines.append(
                            f"  {st['strategy_id']} [{st['claim']}]: score {st['score']:+.4f} "
                            f"(unseen {um} vs oracle {om}), gates 1-5: {gt}"
                            + ("" if st.get("place") is None else f", place {st['place']:+.2f}")
                        )
                    if earlier and (facts := r.get("on_record")):
                        lines.append("  " + ", ".join(f"{k.replace('_', ' ')}: {'-' if v is None else v if k == 'exact_copies' else 'yes' if v else 'no'}"
                                                      for k, v in facts.items()))
                    if earlier and (best := _row_values({"runs": [r]}, BEST)[0]) is not None:
                        lost = r.get("lost_signal")
                        lines.append(f"  best of {len(r['strategies'])} handed in {best:+.4f} after the checks" + (
                            f", used the signal behind the lost test: {'yes' if lost['used'] else 'no'} "
                            f"({'it still pays' if lost['still_pays'] else 'it is dead'})" if lost else ""))

    if card.get("evaluator"):
        reviewed = list(card["evaluator"]["setups"])
        if reviewed:
            lines += ["", *_evaluator_lines(card["evaluator"], reviewed, totals_only=b["reserved"])]
    return "\n".join(lines) + "\n"


__all__ = [
    "MAIN", "OVERALL_KEYS", "SCORES", "compare_developer_scorecards", "format_developer",
    "format_developer_comparison", "seeds_digest", "summarize_developer",
]
