"""Scorecards and within-market comparison for the developer benchmark (`--suite developer`).

Reports overall and by-situation scores, claims chosen, evaluator gates up to evidence,
trials used, refused calls, turns, and cost. Uses the same within-market dealing comparison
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
from .graded_scorecard import ALPHA, DEALS, compare_graded

OVERALL_KEYS = (
    "score", "submitted", "declined", "unclosed", "gates_passed",
    "trials", "refused_calls", "turns", "cost_usd",
)
MEAN_KEYS = {"score"}


def seeds_digest(plan: list[tuple[str, str, int]], *, reserved: bool,
                 dev_bars: int = DEV_BARS, finder_unseen_bars: int = FINDER_UNSEEN_BARS,
                 holdout_bars: int = HOLDOUT_BARS, unseen_bars: int = UNSEEN_BARS) -> str:
    payload = json.dumps({
        "suite": "developer",
        "generator_version": GENERATOR_VERSION,
        "plan": [[name, sit, int(s)] for name, sit, s in plan],
        "reserved": bool(reserved),
        "dev_bars": int(dev_bars),
        "finder_unseen_bars": int(finder_unseen_bars),
        "holdout_bars": int(holdout_bars),
        "unseen_bars": int(unseen_bars),
    }, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _row_values(cell: dict, key: str) -> list:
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
                      *, include_claims: bool = False) -> dict:
    stats: dict[str, Any] = {k: sum(c[k] for c in subset.values()) for k in ("finished", "started", "scored")}
    stats["sessions"] = len(mlist) * runs_per_market
    for k in OVERALL_KEYS:
        stats[k] = _mean_across_markets(subset, k) if k in MEAN_KEYS else _sum_across_markets(subset, k)
    if include_claims:
        stats["claims"] = _claims_counter(subset)
    return stats


def _comparison_vectors(card: dict, market_names: list[str], *, scramble: bool) -> dict:
    order = list(range(len(market_names)))
    if scramble and market_names:
        digest = card["bench"].get("seeds_sha256") or ""
        seed_int = int(digest[:16], 16) if digest else 0
        order = np.random.default_rng(seed_int).permutation(len(market_names)).tolist()
    ordered = [market_names[i] for i in order]
    out: dict[str, dict] = {}
    for setup, cells in card["cells"].items():
        overall: dict[str, list[list[float | None]]] = {k: [] for k in OVERALL_KEYS}
        for m in ordered:
            c = cells.get(m)
            for k in OVERALL_KEYS:
                overall[k].append(_row_values(c, k) if c else [])
        entry: dict[str, Any] = {"overall": overall}
        if not scramble:
            by_sit: dict[str, dict[str, list[list[float | None]]]] = {}
            for sit in SITUATIONS:
                s_markets = [m for m in market_names if card["markets"][m].get("situation") == sit]
                if not s_markets:
                    continue
                by_sit[sit] = {
                    k: [_row_values(cells[m], k) if m in cells else [] for m in s_markets]
                    for k in OVERALL_KEYS
                }
            entry["by_situation"] = by_sit
        out[setup] = entry
    return out


def _incomplete_scoring_details(totals_by_setup: dict[str, dict], setup_names: list[str]) -> str | None:
    short = []
    for s in setup_names:
        st = totals_by_setup.get(s) or {}
        planned, scored = st.get("sessions"), st.get("scored")
        if isinstance(planned, int) and isinstance(scored, int) and scored < planned:
            short.append(f"{s}: {scored}/{planned} scored")
    return ", ".join(short) if short else None


def _incomplete_scoring_reason(totals_by_setup: dict[str, dict], setup_names: list[str]) -> str | None:
    details = _incomplete_scoring_details(totals_by_setup, setup_names)
    return f"incomplete scoring ({details})" if details else None


def _incomplete_comparison(reason: str, pairs: list[tuple[list, list]]) -> dict:
    paired = sum(
        1 for a_raw, b_raw in pairs
        if any(isinstance(v, (int, float)) and not isinstance(v, bool) for v in a_raw)
        and any(isinstance(v, (int, float)) and not isinstance(v, bool) for v in b_raw)
    )
    sa = sum(sum(isinstance(v, (int, float)) and not isinstance(v, bool) for v in a_raw) for a_raw, _ in pairs)
    sb = sum(sum(isinstance(v, (int, float)) and not isinstance(v, bool) for v in b_raw) for _, b_raw in pairs)
    return {
        "difference": None, "se": None, "range_90": None, "chance": None,
        "verdict": "cannot tell", "reason": reason,
        "deals": 0, "exact": True, "markets": paired, "sessions_a": sa, "sessions_b": sb,
    }


def summarize_developer(card: dict) -> dict:
    """Build public aggregates for `--suite developer`. Reserved mode keeps totals only."""
    reserved = bool(card["bench"]["reserved"])
    market_names = list(card["markets"])
    setup_names = list(card["cells"])
    runs = int(card["bench"]["runs"])

    totals: dict[str, Any] = {"overall": {}}
    for setup in setup_names:
        cells = card["cells"][setup]
        subset = {m: cells[m] for m in market_names if m in cells}
        totals["overall"][setup] = _aggregate_subset(subset, market_names, runs, include_claims=not reserved)

    if not reserved:
        totals["by_situation"] = {}
        for sit in SITUATIONS:
            s_markets = [m for m in market_names if card["markets"][m].get("situation") == sit]
            if not s_markets:
                continue
            totals["by_situation"][sit] = {
                setup: _aggregate_subset(
                    {m: card["cells"][setup][m] for m in s_markets if m in card["cells"][setup]},
                    s_markets, runs, include_claims=True,
                )
                for setup in setup_names
            }

    comparison: dict[str, Any] = {}
    if len(setup_names) == 2:
        a, b = (card["cells"][s] for s in setup_names)
        overall_incomplete = _incomplete_scoring_reason(totals["overall"], setup_names)
        comparison["overall"] = {}
        for k in OVERALL_KEYS:
            pairs = [(_row_values(a[m], k), _row_values(b[m], k)) for m in market_names if m in a and m in b]
            if overall_incomplete is not None:
                comparison["overall"][k] = _incomplete_comparison(overall_incomplete, pairs)
            else:
                comparison["overall"][k] = compare_graded(pairs, directional=(k in MEAN_KEYS))
        if not reserved:
            comparison["by_situation"] = {}
            for sit in SITUATIONS:
                s_markets = [m for m in market_names if card["markets"][m].get("situation") == sit]
                if not s_markets:
                    continue
                sit_incomplete = _incomplete_scoring_reason(totals["by_situation"][sit], setup_names)
                pairs = [(_row_values(a[m], "score"), _row_values(b[m], "score"))
                         for m in s_markets if m in a and m in b]
                comparison["by_situation"][sit] = {
                    "score": (
                        _incomplete_comparison(sit_incomplete, pairs)
                        if sit_incomplete is not None
                        else compare_graded(pairs, directional=True)
                    )
                }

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
                  "sessions", "finished", "seeds_sha256", "engine_commit", "engine_modified", "efforts")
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


def _is_unfinished(doc: dict) -> str | None:
    b = doc["bench"]
    if not b.get("finished"):
        return f"stopped early ({b['stopped']})" if b.get("stopped") else "not finished"
    missing = doc.get("missing")
    if isinstance(missing, list) and missing:
        return f"missing {len(missing)} part(s)"
    if isinstance(missing, int) and missing > 0:
        return f"missing {missing} part(s)"
    overall = (doc.get("totals") or {}).get("overall") or {}
    for name, stats in overall.items():
        if isinstance(stats, dict):
            planned, finished, scored = stats.get("sessions"), stats.get("finished"), stats.get("scored")
            if isinstance(planned, int) and isinstance(finished, int) and finished < planned:
                return f"{name}: only {finished} of {planned} session(s) finished"
            if isinstance(planned, int) and isinstance(scored, int) and scored < planned:
                return f"{name}: only {scored} of {planned} session(s) scored"
    evaluator = doc.get("evaluator")
    if isinstance(evaluator, dict) and isinstance(evaluator.get("setups"), dict):
        for name, stats in evaluator["setups"].items():
            if isinstance(stats, dict):
                planned, finished = stats.get("sessions"), stats.get("finished")
                if isinstance(planned, int) and isinstance(finished, int) and finished < planned:
                    return f"{name} on evaluator: only {finished} of {planned} session(s) finished"
    return None


def compare_developer_scorecards(doc_a: dict, path_a: Path, doc_b: dict, path_b: Path, *,
                                 setup_a: str | None = None, setup_b: str | None = None,
                                 deals: int = DEALS, alpha: float = ALPHA) -> dict:
    """Compare two finished `--suite developer` scorecards on the same seeds (second minus first)."""
    ba, bb = doc_a["bench"], doc_b["bench"]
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

    for field in ("markets", "dev_bars", "finder_unseen_bars", "holdout_bars", "unseen_bars"):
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
    if len(ov_a.get("score") or []) != len(ov_b.get("score") or []):
        raise AgentError("scorecards have a different number of markets")

    overall_comp = {
        k: compare_graded(
            list(zip(ov_a.get(k) or [], ov_b.get(k) or [])),
            deals=deals, alpha=alpha, directional=(k in MEAN_KEYS),
        )
        for k in OVERALL_KEYS
    }
    expected_markets = len(ov_a.get("score") or [])
    if overall_comp["score"]["markets"] == 0:
        raise AgentError("no market has scored sessions on both sides")
    if overall_comp["score"]["markets"] < expected_markets:
        raise AgentError(
            f"cannot compare scorecards with incomplete scoring "
            f"({overall_comp['score']['markets']} of {expected_markets} market(s) scored on both sides)"
        )

    by_sit_comp: dict[str, dict] = {}
    if not ba.get("reserved"):
        bs_a, bs_b = vec_a.get("by_situation") or {}, vec_b.get("by_situation") or {}
        for sit in SITUATIONS:
            if sit in bs_a and sit in bs_b:
                by_sit_comp[sit] = {
                    "score": compare_graded(
                        list(zip(bs_a[sit].get("score") or [], bs_b[sit].get("score") or [])),
                        deals=deals, alpha=alpha, directional=True,
                    )
                }

    tot_a = doc_a["totals"]["overall"][name_a]
    tot_b = doc_b["totals"]["overall"][name_b]
    sit_tot_a = {s: v[name_a] for s, v in (doc_a["totals"].get("by_situation") or {}).items() if name_a in v}
    sit_tot_b = {s: v[name_b] for s, v in (doc_b["totals"].get("by_situation") or {}).items() if name_b in v}

    return {
        "suite": "developer",
        "generator_version": gv_a,
        "reserved": bool(ba.get("reserved")),
        "markets": ba["markets"],
        "total_markets": ba.get("total_markets", ba["markets"] * len(SITUATIONS)),
        "seeds_sha256": dig_a,
        "first": {
            "path": str(path_a),
            "setup": name_a,
            "effort": (ba.get("efforts") or {}).get(name_a),
            "engine_commit": ba.get("engine_commit"),
            "engine_modified": ba.get("engine_modified"),
            "score": tot_a.get("score"),
            "totals": {"overall": tot_a, "by_situation": sit_tot_a},
        },
        "second": {
            "path": str(path_b),
            "setup": name_b,
            "effort": (bb.get("efforts") or {}).get(name_b),
            "engine_commit": bb.get("engine_commit"),
            "engine_modified": bb.get("engine_modified"),
            "score": tot_b.get("score"),
            "totals": {"overall": tot_b, "by_situation": sit_tot_b},
        },
        "main": overall_comp["score"],
        "comparison": {"overall": overall_comp, "by_situation": by_sit_comp},
    }


# ---------- text formatting ----------

def _fmt_val(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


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


def format_developer_comparison(result: dict) -> str:
    from .bench import _table

    a, b, m = result["first"], result["second"], result["main"]
    label_a = f"first ({a['setup']})"
    label_b = f"second ({b['setup']})"
    lines = [
        "Developer bench comparison" + (" (RESERVED)" if result["reserved"] else ""),
        f"Generator v{result['generator_version']}, {result['total_markets']} market(s) "
        f"({result['markets']} per situation), seeds digest {result['seeds_sha256'][:12]}.",
        f"  first:  {a['setup']} from {a['path']} (engine {a['engine_commit'] or 'unknown'}"
        + (", modified" if a.get("engine_modified") else "") + f", effort {a.get('effort') or 'not recorded'})",
        f"  second: {b['setup']} from {b['path']} (engine {b['engine_commit'] or 'unknown'}"
        + (", modified" if b.get("engine_modified") else "") + f", effort {b.get('effort') or 'not recorded'})",
        "",
        f"Main score: {a['score']:.4f} -> {b['score']:.4f} (difference {m['difference']:+.4f})",
    ]
    if m.get("se") is not None:
        unc = f"Uncertainty (within-market dealing, {m['deals']} {'exact' if m['exact'] else 'sampled'} deals): SE {m['se']:.4f}"
        if m.get("range_90") is not None:
            unc += f", 90% range [{m['range_90'][0]:+.4f}, {m['range_90'][1]:+.4f}]"
        if m.get("chance") is not None:
            unc += f", p = {m['chance']:.4f}"
        lines.append(unc)
    verdict_line = f"Verdict: {m['verdict']}"
    if m.get("reason"):
        verdict_line += f" ({m['reason']})"
    lines.append(verdict_line)

    rows = [["overall", label_a, label_b, "difference (second - first)"]]
    ta, tb = a["totals"]["overall"], b["totals"]["overall"]
    for k in OVERALL_KEYS:
        rows.append([k.replace("_", " "), _fmt_val(ta.get(k)), _fmt_val(tb.get(k)),
                     _fmt_comp(result["comparison"]["overall"].get(k))])
    lines += ["", *_table(rows, "")]

    if not result["reserved"] and result["comparison"].get("by_situation"):
        rows = [["situation", label_a, label_b, "difference (second - first)"]]
        for sit in SITUATIONS:
            if sit not in result["comparison"]["by_situation"]:
                continue
            sa = (a["totals"].get("by_situation") or {}).get(sit) or {}
            sb = (b["totals"].get("by_situation") or {}).get(sit) or {}
            rows.append([sit, _fmt_val(sa.get("score")), _fmt_val(sb.get("score")),
                         _fmt_comp(result["comparison"]["by_situation"][sit].get("score"))])
        lines += ["", *_table(rows, "")]

    return "\n".join(lines) + "\n"


def format_developer(card: dict) -> str:
    from .bench import _evaluator_lines, _table

    b = card["bench"]
    names = list(card["totals"]["overall"])
    lines = [
        "Developer daily bench" + (" — RESERVED, final check only. Totals only." if b["reserved"] else ""),
        f"{b['total_markets']} market(s) ({b['markets']} per situation across 5 situations), "
        f"{b['runs']} run(s) per market and set-up. {b['sessions']} sessions planned. "
        f"Generator v{b.get('generator_version', GENERATOR_VERSION)}.",
    ]
    unscored = _incomplete_scoring_details(card["totals"]["overall"], names)
    if not b["finished"]:
        lines.append(f"INCOMPLETE. Missing trials: {card['missing']}")
    elif unscored:
        lines.append(f"INCOMPLETE SCORING. {unscored}.")
    if not b["reserved"]:
        lines.append(f"First seed {b['seed']}. Development {b['dev_bars']} bars "
                     f"({b['finder_unseen_bars']} held back for confirmation), scoring unseen stretch {b['unseen_bars']} bars. "
                     f"Engine {b['engine_commit']}.")
        for s in card["setups"]:
            lines.append(f"  {s['name']} from {s['from']}, model {s['model']}, effort {s.get('effort') or 'not recorded'}, assignment {s['assignment']}")
        if len(names) == 2:
            lines.append("They differ in " + (", ".join(card["differ_in"]) or "nothing the bench compares"))

    if len(names) == 2 and card.get("comparison", {}).get("overall", {}).get("score"):
        m = card["comparison"]["overall"]["score"]
        verdict = m["verdict"] + (f" ({m['reason']})" if m.get("reason") else "")
        lines.append("")
        if m["difference"] is None:
            lines.append(f"Headline ({names[1]} vs {names[0]}): {verdict}")
        else:
            lines.append(f"Headline ({names[1]} vs {names[0]}): {_fmt_comp(m)}"
                         + (f" ({m['reason']})" if m.get("reason") else ""))

    cells = card["totals"]["overall"]
    comparisons = (card.get("comparison") or {}).get("overall")
    rows = [["Overall", *names] + (["difference per run"] if comparisons else [])]
    for key in ("sessions", "started", "finished", "scored", *OVERALL_KEYS):
        values = [cells[n].get(key) for n in names]
        row = [key.replace("_", " "), *(_fmt_val(v) for v in values)]
        if comparisons:
            row.append(_fmt_comp(comparisons.get(key)))
        rows.append(row)
    lines += ["", *_table(rows, "")]

    if not b["reserved"] and card["totals"].get("by_situation"):
        rows = [["set-up", "situation", "scored", "score", "claims", "gates 1-5", "trials", "refused", "cost US$"]]
        for n in names:
            for sit in SITUATIONS:
                st = (card["totals"]["by_situation"].get(sit) or {}).get(n)
                if not st:
                    continue
                sub = st.get("submitted") or 0
                gp = st.get("gates_passed")
                gates_txt = "-" if not sub else f"{gp or 0}/{sub}"
                cost_txt = "-" if st.get("cost_usd") is None else f"{st['cost_usd']:.2f}"
                rows.append([
                    n, sit, f"{st['scored']}/{st['sessions']}", _fmt_val(st.get("score")),
                    _fmt_claims(st.get("claims")), gates_txt,
                    _fmt_val(st.get("trials")), _fmt_val(st.get("refused_calls")), cost_txt,
                ])
        lines += ["", "By situation", *_table(rows, "")]

    lines += [
        "",
        "Score: unseen performance as a share of the best simple oracle after costs (by the strategy's claim); "
        "declining is 1.0 in too_costly and false_confirmed and 0.0 elsewhere; losing against the fixed mix scores < 0.",
    ]

    if not b["reserved"]:
        lines.append("")
        for name, mcells in card["cells"].items():
            for mname, cell in mcells.items():
                sit = card["markets"][mname].get("situation")
                for r in cell["runs"]:
                    sc = "-" if r.get("score") is None else f"{r['score']:+.4f}"
                    lines.append(
                        f"{name}, {mname} ({sit}), run {r['label']}, {r['ended']}, {r.get('action') or '-'}, "
                        f"score {sc}, trials {r.get('trials')}, refused {r.get('refused_calls')}"
                    )
                    if r.get("scoring_problem"):
                        lines.append(f"  Could not score this run. {r['scoring_problem']}")
                    for st in r.get("strategies") or []:
                        gt = "pass" if st["gates_passed"] else f"fail ({st.get('gates_failure_category') or st.get('gates_verdict')})"
                        um = "-" if st.get("unseen_measure") is None else f"{st['unseen_measure']:+.4f}"
                        om = "-" if st.get("oracle_measure") is None else f"{st['oracle_measure']:+.4f}"
                        lines.append(
                            f"  {st['strategy_id']} [{st['claim']}]: score {st['score']:+.4f} "
                            f"(unseen {um} vs oracle {om}), gates 1-5: {gt}"
                        )

    if card.get("evaluator"):
        reviewed = list(card["evaluator"]["setups"])
        if reviewed:
            lines += ["", *_evaluator_lines(card["evaluator"], reviewed, totals_only=b["reserved"])]
    return "\n".join(lines) + "\n"


__all__ = [
    "OVERALL_KEYS", "compare_developer_scorecards", "format_developer",
    "format_developer_comparison", "seeds_digest", "summarize_developer",
]
