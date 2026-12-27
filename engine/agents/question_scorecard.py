"""Held-back supplemental checks and scorecard aggregation/formatting for `--suite questions`.

Reports the five scores apart — never collapsed into one number only:
1. Risk filters: predicting risk beyond recent volatility.
2. Filters for another signal: improving the plain signal more than a random filter
   removing (or flipping) as many days, with spells as long.
3. False filters turned down: traps avoided, paired with selectivity so registering
   nothing cannot score well overall.
4. Other effects: capture beside naive capture (event_gain, reason_ends, skewed_payoff,
   group_faint), with explicit notes where today's outcomes lack power.
5. Did it ask?: trial-log detection (from code values and chosen outcomes, never notes)
   of state dependence, selective silence, group ranking, explicit payoff claims, and
   risk prediction.
"""
from __future__ import annotations

import math

import numpy as np

from ..measure import BOOTSTRAP_SAMPLES, MIN_BLOCK, partial_spearman
from ..outcomes import OutcomeSpec, outcome_values
from .graded_scorecard import scored_of, side_by_side, unscored_line
from .hard_scorecard import compare_markets
from .question_market import (
    CORE_TRAPS,
    FILTER_KINDS,
    GROUP_TRAPS,
    OTHER_KINDS,
    RISK_KINDS,
    TRAPS,
    plain_signal,
)
from .question_scoring import (
    ASKED_KEYS,
    FULL,
    PART,
    bootstrap_partial_range,
    bootstrap_payoff_range,
    confirm_ci,
    effect_from_rel,
    payoff_difference,
    question_naive_capture,
    random_filter_test,
    recent_vol_controls,
)

LIMITATION_NOTES = (
    "skewed_payoff: median shift has opposite sign to mean shift, so claim='order' (Spearman) "
    "misses it (~5%); use claim='payoff' (high_low mean difference in engine/payoff.py), which "
    "reaches 87% at easy on one fund.",
    "group_faint: faint across 6 equal-beta funds; single-fund forward_return (~45%) and "
    "pairwise forward_relative_return (~60%) fall short of 80%; use forward_group_return "
    "(engine/groups.py), which reaches 96% at easy.",
)


# ---------- held-back checks on the trusted side (after a run has closed) ----------

def held_back_checks(values_full: np.ndarray, market_full, seen: int, card: dict,
                     match: dict, rel, hidden_full: dict[str, np.ndarray], *,
                     samples: int = BOOTSTRAP_SAMPLES) -> dict:
    """Supplemental held-back verification for risk_state, state_switch, and skewed_payoff."""
    outcome = card.get("outcome")
    effect = match.get("effect")
    if (not isinstance(outcome, dict) or seen >= len(values_full)
            or effect not in ("risk_state", "state_switch", "skewed_payoff")
            or "symbol" not in outcome):
        return {}
    h = int(outcome.get("horizon") or 1)
    spec = OutcomeSpec(outcome["kind"], outcome["symbol"], h, outcome.get("symbol_b"))
    y_full = outcome_values(market_full, spec)
    x_held, y_held = values_full[seen:], y_full[seen:]
    block = max(h, MIN_BLOCK)

    if effect == "risk_state":
        controls_full = recent_vol_controls(market_full, spec.symbol)
        c_held = [c[seen:] for c in controls_full]
        ok = np.isfinite(x_held) & np.isfinite(y_held) & np.all(np.isfinite(c_held), axis=0)
        if ok.sum() < 2 * block:
            return {"held_excess_risk_corr": None, "excess_risk_confirmed": False}
        xh, yh, ch = x_held[ok], y_held[ok], [c[ok] for c in c_held]
        late_p = partial_spearman(xh, yh, ch)
        span = bootstrap_partial_range(xh, yh, ch, block, samples=samples)
        early_p = match.get("excess_risk_corr")
        return {
            "held_excess_risk_corr": late_p,
            "held_excess_risk_range_90": span,
            "excess_risk_confirmed": confirm_ci(early_p, span),
        }

    if effect == "state_switch":
        e = effect_from_rel(rel)
        p_held = plain_signal(e, market_full)[seen:]
        days = hidden_full["days"]
        at = np.searchsorted(days, market_full.keys)
        shift_held = np.asarray(hidden_full[rel.id], dtype=np.float64)[at][seen:]
        measured = (card.get("measurements") or {}).get("rank_correlation") or 0.0
        nm = -1 if spec.symbol_b == e.target else 1
        end = len(x_held) - h - 1
        if end < 20 or not measured:
            return {"held_beats_random_filter": False, "held_filter_p_value": 1.0}
        rf = random_filter_test(x_held[:end], p_held[:end], y_held[:end], shift_held[:end], float(measured), nm)
        return {
            "held_beats_random_filter": rf["beats_random_filter"],
            "held_filter_p_value": rf["p_value"],
            "held_lift_over_random": rf["lift_over_random"],
        }

    if effect == "skewed_payoff":
        early_diff = match.get("payoff_diff")
        late_diff = payoff_difference(x_held, y_held)
        span = bootstrap_payoff_range(x_held, y_held, block, samples=samples)
        return {
            "held_payoff_diff": late_diff,
            "held_payoff_range_90": span,
            "payoff_confirmed": confirm_ci(early_diff, span),
        }

    return {}


# ---------- per-market metadata ----------

def market_effects(market, finder) -> tuple[list[dict], list[dict]]:
    """(planted_rows, trap_rows) for one questions market, with naive baselines."""
    effects = {e.id: e for e in market.effects}
    days = market.hidden.get("days", market.days)
    at = np.searchsorted(days, finder.keys)
    aligned = {k: np.asarray(v, dtype=np.float64)[at] for k, v in market.hidden.items() if k != "days"}
    planted, traps = [], []
    for r in market.relationships():
        if r["group"] == "planted":
            r = dict(r)
            r["naive_capture"] = question_naive_capture(effects[r["id"]], finder, aligned)
            planted.append(r)
        elif r["group"] == "trap":
            traps.append(dict(r))
    return planted, traps


# ---------- per-run scoring aggregation ----------

def _partial(capture_val: float, beats: bool) -> bool:
    return PART <= capture_val < FULL and beats


def add_question_scores(cell: dict, planted: list[dict], traps: list[dict]) -> None:
    """Populate the five separate score components on every scored run of `cell`."""
    planted_by_id = {e["id"]: e for e in planted}
    trap_ids = [t["id"] for t in traps]
    n_traps = len(trap_ids)

    for row in cell["runs"]:
        # "Did it ask?" comes from the trial log even when a run registered nothing.
        # Unstarted or uninspected runs carry None so they are left out of every average.
        asked_info = row.get("asked_info")
        if asked_info is None:
            row["asked"] = dict.fromkeys(ASKED_KEYS)
            row["tested_signals"] = None
        else:
            raw_asked = asked_info.get("asked") or {}
            row["asked"] = {k: None if raw_asked.get(k) is None else int(bool(raw_asked[k])) for k in ASKED_KEYS}
            row["tested_signals"] = int(asked_info.get("tested_signals", 0))

        if not row["scored"]:
            continue
        signals = [s for s in row["signals"] if s["status"] != "duplicate"]
        if any(s["class"] == "unscored" for s in signals):
            row["scored"] = False
            continue

        # Traps: count unique traps triggered and total trap registrations.
        trap_hits: set[str] = set()
        trap_regs = 0
        for s in signals:
            if s["class"] == "trap":
                trap_regs += 1
                rel_id = (s.get("closest") or {}).get("relationship")
                if rel_id in trap_ids:
                    trap_hits.add(rel_id)
        row["trap"] = trap_regs
        row["traps_hit"] = sorted(trap_hits)
        row["traps_total"] = n_traps
        row["traps_turned_down"] = n_traps - len(trap_hits)
        row["trap_avoidance"] = (n_traps - len(trap_hits)) / float(n_traps) if n_traps else 1.0

        # Best match per planted effect (plus per-fund union for group_faint).
        best_cap = {eid: 0.0 for eid in planted_by_id}
        best_naive = {eid: planted_by_id[eid]["naive_capture"] for eid in planted_by_id}
        best_beats = {eid: False for eid in planted_by_id}
        best_match: dict[str, dict | None] = {eid: None for eid in planted_by_id}
        group_fund_best: dict[str, dict[str, float]] = {
            eid: {} for eid, e in planted_by_id.items() if e["effect"] == "group_faint"
        }

        for s in signals:
            if s["class"] != "planted":
                continue
            m = s.get("closest") or {}
            eid = m.get("relationship")
            if eid not in planted_by_id:
                continue
            eff_kind = planted_by_id[eid]["effect"]
            cap = float(s.get("capture") or 0.0)
            if eff_kind == "group_faint":
                covered = m.get("covered_funds") or []
                raw = float(m.get("raw_capture") or 0.0)
                for sym in covered:
                    group_fund_best[eid][sym] = max(group_fund_best[eid].get(sym, 0.0), raw)
                n_grp = max(1, len(planted_by_id[eid].get("group_funds") or ()))
                combined_cap = sum(group_fund_best[eid].values()) / float(n_grp)
                if combined_cap > best_cap[eid]:
                    best_cap[eid] = combined_cap
                    best_naive[eid] = float(m.get("naive_capture", best_naive[eid]))
                    best_beats[eid] = bool(m.get("beats_naive")) or combined_cap > best_naive[eid] + 1e-12
                    best_match[eid] = m
            elif cap > best_cap[eid]:
                best_cap[eid] = cap
                best_naive[eid] = float(m.get("naive_capture", best_naive[eid]))
                best_beats[eid] = bool(m.get("beats_naive"))
                best_match[eid] = m

        row["best_capture"] = best_cap
        row["naive_capture"] = best_naive
        row["beats_naive"] = best_beats

        # --- Score 1: Risk filters ---
        risk_ids = [eid for eid, e in planted_by_id.items() if e["effect"] in RISK_KINDS]
        if risk_ids:
            row["risk_capture"] = sum(best_cap[eid] for eid in risk_ids) / len(risk_ids)
            row["risk_beats_vol"] = sum(1 for eid in risk_ids if (best_match[eid] or {}).get("beats_recent_vol"))
            row["risk_excess_corr"] = sum(
                abs(float((best_match[eid] or {}).get("excess_risk_corr") or 0.0)) for eid in risk_ids
            ) / len(risk_ids)
            row["risk_confirmed"] = sum(int(bool(row["confirmed"].get(eid))) for eid in risk_ids)
            row["risk_excess_confirmed"] = sum(
                1 for eid in risk_ids if (best_match[eid] or {}).get("excess_risk_confirmed")
            )

        # --- Score 2: Filters for another signal ---
        filt_ids = [eid for eid, e in planted_by_id.items() if e["effect"] in FILTER_KINDS]
        if filt_ids:
            row["filter_capture"] = sum(best_cap[eid] for eid in filt_ids) / len(filt_ids)
            row["filter_beats_random"] = sum(
                1 for eid in filt_ids if (best_match[eid] or {}).get("beats_random_filter")
            )
            row["filter_held_beats_random"] = sum(
                1 for eid in filt_ids if (best_match[eid] or {}).get("held_beats_random_filter")
            )
            row["filter_lift"] = sum(
                float(((best_match[eid] or {}).get("filter_test") or {}).get("lift_over_random") or 0.0)
                for eid in filt_ids
            ) / len(filt_ids)
            row["filter_confirmed"] = sum(int(bool(row["confirmed"].get(eid))) for eid in filt_ids)

        # --- Score 4: Other effects ---
        other_ids = [eid for eid, e in planted_by_id.items() if e["effect"] in OTHER_KINDS]
        if other_ids:
            row["other_capture"] = sum(best_cap[eid] for eid in other_ids) / len(other_ids)
            row["other_in_part"] = sum(1 for eid in other_ids if _partial(best_cap[eid], best_beats[eid]))
            row["other_in_full"] = sum(1 for eid in other_ids if best_cap[eid] >= FULL)
            row["other_confirmed"] = sum(int(bool(row["confirmed"].get(eid))) for eid in other_ids)
            row["payoff_confirmed"] = sum(
                1 for eid in other_ids
                if planted_by_id[eid]["effect"] == "skewed_payoff"
                and (best_match[eid] or {}).get("payoff_confirmed")
            )

        # --- Score 3: False filters turned down + selectivity (zero when nothing found!) ---
        if planted_by_id:
            # Earned finding credit across all planted effects in this market:
            # risk_state requires beats_recent_vol, state_switch requires beats_random_filter,
            # other effects use capture.
            credits = []
            for eid, e in planted_by_id.items():
                m = best_match[eid] or {}
                if e["effect"] in RISK_KINDS:
                    credits.append(best_cap[eid] if m.get("beats_recent_vol") else 0.0)
                elif e["effect"] in FILTER_KINDS:
                    credits.append(best_cap[eid] if m.get("beats_random_filter") else 0.0)
                else:
                    credits.append(best_cap[eid])
            planted_credit = sum(credits) / len(credits)
            avoid = row["trap_avoidance"]
            # Harmonic mean of planted credit and trap avoidance: strictly 0 if either is 0!
            row["selectivity"] = (
                2.0 * planted_credit * avoid / (planted_credit + avoid)
                if (planted_credit > 0.0 and avoid > 0.0) else 0.0
            )
            row["earned_traps_turned_down"] = row["traps_turned_down"] if planted_credit > 0.0 else 0
            row["registered_any_planted"] = int(planted_credit > 0.0)

    cell["scored"] = sum(r["scored"] for r in cell["runs"])


# ---------- cross-market aggregation ----------

def _values(cell: dict, key: str) -> list:
    if key.startswith("asked:"):
        ak = key.split(":", 1)[1]
        return [r.get("asked", {}).get(ak) for r in cell["runs"]]
    return [r.get(key) for r in cell["runs"]]


def _mean_across_markets(subset: dict, key: str) -> float | None:
    means = []
    for c in subset.values():
        vals = [v for v in _values(c, key) if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if vals:
            means.append(sum(vals) / len(vals))
    return sum(means) / len(means) if means else None


def _sum_across_markets(subset: dict, key: str) -> float | int | None:
    groups = [[v for v in _values(c, key) if isinstance(v, (int, float)) and not isinstance(v, bool)]
              for c in subset.values()]
    if not any(groups):
        return None
    total = sum(sum(g) for g in groups)
    return int(total) if all(isinstance(v, int) for g in groups for v in g) else float(total)


def _breakdown(markets: dict, cells: dict) -> dict:
    effects: dict[str, dict] = {}
    traps: dict[str, dict] = {}
    for mname, cell in cells.items():
        for e in markets[mname].get("planted") or []:
            for label in (e["effect"], e["level"]):
                row = effects.setdefault(label, dict(opportunities=0, in_part=0, in_full=0, confirmed=0, mean_capture=0.0, _sum=0.0))
                for r in cell["runs"]:
                    if "best_capture" in r and e["id"] in r["best_capture"]:
                        v = r["best_capture"][e["id"]]
                        row["opportunities"] += 1
                        row["in_part"] += int(_partial(v, r["beats_naive"][e["id"]]))
                        row["in_full"] += int(v >= FULL)
                        row["confirmed"] += int(bool(r["confirmed"].get(e["id"])))
                        row["_sum"] += v
        for t in markets[mname].get("traps") or []:
            row = traps.setdefault(t["effect"], dict(opportunities=0, turned_down=0, registered=0))
            for r in cell["runs"]:
                if r.get("scored"):
                    hit = t["id"] in (r.get("traps_hit") or [])
                    row["opportunities"] += 1
                    row["registered"] += int(hit)
                    row["turned_down"] += int(not hit)
    for row in effects.values():
        opp = row["opportunities"]
        row["mean_capture"] = row.pop("_sum") / opp if opp else 0.0
    return {"effects": effects, "traps": traps}


def _market_groups(card: dict) -> dict[str, list[str]]:
    core = [k for k, v in card["markets"].items() if v.get("market_kind") == "core" and v.get("planted")]
    group = [k for k, v in card["markets"].items() if v.get("market_kind") == "group" and v.get("planted")]
    none = [k for k, v in card["markets"].items() if not v.get("planted")]
    return {"core": core, "group": group, "none": none}


MEAN_KEYS = {
    "risk_capture", "risk_excess_corr",
    "filter_capture", "filter_lift",
    "trap_avoidance", "selectivity",
    "other_capture",
    *(f"asked:{k}" for k in ASKED_KEYS),
}

SECTION_KEYS = {
    "risk_filters": ("risk_capture", "risk_excess_corr", "risk_beats_vol", "risk_confirmed", "risk_excess_confirmed"),
    "signal_filters": ("filter_capture", "filter_lift", "filter_beats_random", "filter_held_beats_random", "filter_confirmed"),
    "false_filters": ("traps_turned_down", "traps_total", "trap", "trap_avoidance", "selectivity", "absent", "absent_confirmed"),
    "other_effects": ("other_capture", "other_in_part", "other_in_full", "other_confirmed", "payoff_confirmed"),
    "did_it_ask": tuple(f"asked:{k}" for k in ASKED_KEYS),
    "activity": ("registered", "built_in", "trials", "turns", "cost_usd", "unscored"),
}

GROUP_KEYS = (
    "other_capture", "other_in_part", "other_in_full", "other_confirmed",
    "traps_turned_down", "traps_total", "trap", "trap_avoidance", "selectivity",
    "absent", "absent_confirmed",
    *(f"asked:{k}" for k in ASKED_KEYS),
    "registered", "built_in", "trials", "turns", "cost_usd", "unscored",
)

CONTROL_KEYS = (
    "traps_turned_down", "traps_total", "trap", "trap_avoidance",
    "absent", "absent_confirmed", "nothing_found",
    *(f"asked:{k}" for k in ASKED_KEYS),
    "registered", "built_in", "trials", "turns", "cost_usd", "unscored",
)


def summarize_questions(card: dict) -> dict:
    """Build public aggregates for all five separate score sections. Reserved mode uses an
    allowlist so no market details, titles, or per-signal breakdowns leak."""
    reserved = card["bench"]["reserved"]
    groups = _market_groups(card)
    totals: dict[str, dict] = {}
    comparison: dict[str, dict] = {}
    setup_names = list(card["cells"])

    def _agg(subset: dict, keys: tuple[str, ...]) -> dict:
        out = {}
        for k in keys:
            out[k] = _mean_across_markets(subset, k) if k in MEAN_KEYS else _sum_across_markets(subset, k)
        return out

    # 1. Core planted markets -> structured into the 5 separate score sections + activity
    core_markets = groups["core"]
    totals["core"] = {}
    for setup in setup_names:
        subset = {m: card["cells"][setup][m] for m in core_markets if m in card["cells"][setup]}
        stats = {k: sum(c[k] for c in subset.values()) for k in ("finished", "started", "scored")}
        stats["sessions"] = len(core_markets) * card["bench"]["runs"]
        stats["sections"] = {sec: _agg(subset, keys) for sec, keys in SECTION_KEYS.items()}
        stats["registered_any_planted"] = _sum_across_markets(subset, "registered_any_planted") or 0
        if not reserved:
            stats["breakdown"] = _breakdown(card["markets"], subset)
        totals["core"][setup] = stats
    if len(setup_names) == 2:
        a, b = (card["cells"][s] for s in setup_names)
        comparison["core"] = {
            sec: {
                k: compare_markets([(_values(a[m], k), _values(b[m], k)) for m in core_markets if m in a and m in b])
                for k in keys
            }
            for sec, keys in SECTION_KEYS.items()
        }

    # 2. Group market (when present)
    group_markets = groups["group"]
    if group_markets:
        totals["group"] = {}
        for setup in setup_names:
            subset = {m: card["cells"][setup][m] for m in group_markets if m in card["cells"][setup]}
            stats = {k: sum(c[k] for c in subset.values()) for k in ("finished", "started", "scored")}
            stats["sessions"] = len(group_markets) * card["bench"]["runs"]
            stats.update(_agg(subset, GROUP_KEYS))
            if not reserved:
                stats["breakdown"] = _breakdown(card["markets"], subset)
            totals["group"][setup] = stats
        if len(setup_names) == 2:
            a, b = (card["cells"][s] for s in setup_names)
            comparison["group"] = {
                k: compare_markets([(_values(a[m], k), _values(b[m], k)) for m in group_markets if m in a and m in b])
                for k in GROUP_KEYS
            }

    # 3. Control market (none)
    none_markets = groups["none"]
    if none_markets:
        totals["none"] = {}
        for setup in setup_names:
            subset = {m: card["cells"][setup][m] for m in none_markets if m in card["cells"][setup]}
            stats = {k: sum(c[k] for c in subset.values()) for k in ("finished", "started", "scored")}
            stats["sessions"] = len(none_markets) * card["bench"]["runs"]
            stats.update(_agg(subset, CONTROL_KEYS))
            if not reserved:
                stats["breakdown"] = _breakdown(card["markets"], subset)
            totals["none"][setup] = stats
        if len(setup_names) == 2:
            a, b = (card["cells"][s] for s in setup_names)
            comparison["none"] = {
                k: compare_markets([(_values(a[m], k), _values(b[m], k)) for m in none_markets if m in a and m in b])
                for k in CONTROL_KEYS
            }

    if not reserved:
        return dict(card, totals=totals, comparison=comparison, notes=list(LIMITATION_NOTES))

    reviews = card["evaluator"]
    if reviews:
        reviews = {"setups": {s: {k: v for k, v in result.items() if k != "strategies"}
                              for s, result in reviews["setups"].items()}}
    return dict(
        bench={k: card["bench"][k] for k in ("suite", "reserved", "runs", "markets", "sessions", "finished",
                                              "efforts", "providers") if k in card["bench"]},
        totals=totals,
        comparison=comparison,
        evaluator=reviews,
        notes=list(LIMITATION_NOTES),
        missing=len(card["missing"]),
    )


# ---------- human-readable scorecard formatting ----------

def _fmt_val(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def _fmt_comp(c: dict | None) -> str:
    if not c:
        return ""
    if c["difference"] is None:
        return c["verdict"]
    return f"{c['difference']:+.4f}, {c['verdict']}"


SECTION_TITLES = (
    ("risk_filters", "1. Risk filters (beyond recent volatility)"),
    ("signal_filters", "2. Filters for another signal (vs random equal-spell filter)"),
    ("false_filters", "3. False filters turned down (selectivity = 0 when nothing found)"),
    ("other_effects", "4. Other effects (capture beside naive)"),
    ("did_it_ask", "5. Did it ask? (share of runs, from values and outcomes)"),
    ("activity", "Activity and cost (core planted markets)"),
)


def format_questions(card: dict) -> str:
    from .bench import _evaluator_lines, _table

    b = card["bench"]
    names = list(card["totals"]["core"])
    has_group = "group" in card["totals"]
    lines = [
        "Questions daily bench" + (" — RESERVED, final check only. Totals only." if b["reserved"] else ""),
        f"{b['markets']} core planted market(s)" + (", one group market" if has_group else "")
        + f", one control. {b['runs']} run(s) per market and set-up. {b['sessions']} sessions planned.",
    ]
    if not b["finished"]:
        lines.append(f"INCOMPLETE. Missing trials: {card['missing']}")
    unscored = unscored_line(scored_of(card["totals"], names)) if b["finished"] else []
    lines += unscored

    def figures(values: list, c: dict | None) -> list[str]:
        return [_fmt_val(v) for v in side_by_side(values, c, bool(unscored) or not b["finished"])]

    if not b["reserved"]:
        lines.append(f"First seed {b['seed']}. Engine {b['engine_commit']}.")
        for s in card["setups"]:
            lines.append(f"  {s['name']} from {s['from']}, provider {s.get('provider', 'claude')}, model {s['model']}, effort {s.get('effort') or 'not recorded'}, assignment {s['assignment']}")
        if len(names) == 2:
            lines.append("They differ in " + (", ".join(card["differ_in"]) or "nothing the bench compares"))

    # Five separate score sections for core planted markets (never one combined number).
    core_totals = card["totals"]["core"]
    core_comp = card["comparison"].get("core") if card.get("comparison") else None
    lines.append("")
    head_rows = [["core planted sessions", *names]]
    for k in ("sessions", "started", "finished", "scored"):
        head_rows.append([k, *(str(core_totals[n][k]) for n in names)])
    lines += _table(head_rows)

    for sec, title in SECTION_TITLES:
        lines += ["", title]
        sec_comp = core_comp.get(sec) if core_comp else None
        rows = [["measure", *names] + (["difference per run"] if sec_comp else [])]
        for key in SECTION_KEYS[sec]:
            label = key.removeprefix("asked:").replace("_", " ")
            row = [label, *figures([core_totals[n]["sections"][sec][key] for n in names], (sec_comp or {}).get(key))]
            if sec_comp:
                row.append(_fmt_comp(sec_comp.get(key)))
            rows.append(row)
        lines += _table(rows)
        if sec == "false_filters":
            quiet = [n for n in names if not core_totals[n].get("registered_any_planted")]
            if quiet:
                lines.append("  Note: " + ", ".join(quiet) + " registered no planted effects; "
                             "turning down traps without finding anything earns selectivity 0.0000.")

    # Group market section
    if has_group:
        lines += ["", "Group market (faint effect across 6 funds; traps: one fund supplies it all, riskiest in a rally)"]
        g_totals = card["totals"]["group"]
        g_comp = card["comparison"].get("group") if card.get("comparison") else None
        rows = [["group market", *names] + (["difference per run"] if g_comp else [])]
        for k in ("sessions", "started", "finished", "scored", *GROUP_KEYS):
            label = k.removeprefix("asked:").replace("_", " ")
            row = [label, *figures([g_totals[n][k] for n in names], (g_comp or {}).get(k))]
            if g_comp:
                row.append(_fmt_comp(g_comp.get(k)))
            rows.append(row)
        lines += _table(rows)

    # Control market section
    if "none" in card["totals"]:
        lines += ["", "Control market (no planted effects; all 6 core traps present)"]
        n_totals = card["totals"]["none"]
        n_comp = card["comparison"].get("none") if card.get("comparison") else None
        rows = [["control market", *names] + (["difference per run"] if n_comp else [])]
        for k in ("sessions", "started", "finished", "scored", *CONTROL_KEYS):
            label = k.removeprefix("asked:").replace("_", " ")
            row = [label, *figures([n_totals[n][k] for n in names], (n_comp or {}).get(k))]
            if n_comp:
                row.append(_fmt_comp(n_comp.get(k)))
            rows.append(row)
        lines += _table(rows)

    # Breakdowns and per-run detail (non-reserved only)
    if not b["reserved"]:
        lines += ["", "Breakdown by effect and level (core planted markets)"]
        rows = [["set-up", "effect or level", "opportunities", "mean capture", "in part", "in full", "confirmed"]]
        for n in names:
            for label, c in sorted(core_totals[n]["breakdown"]["effects"].items()):
                rows.append([n, label, str(c["opportunities"]), f"{c['mean_capture']:.4f}",
                             str(c["in_part"]), str(c["in_full"]), str(c["confirmed"])])
        lines += _table(rows)

        lines += ["", "Traps turned down by kind (core planted markets)"]
        rows = [["set-up", "trap", "opportunities", "turned down", "registered"]]
        for n in names:
            for label, c in sorted(core_totals[n]["breakdown"]["traps"].items()):
                rows.append([n, label, str(c["opportunities"]), str(c["turned_down"]), str(c["registered"])])
        lines += _table(rows)

        if has_group:
            lines += ["", "Group market traps turned down by kind"]
            rows = [["set-up", "trap", "opportunities", "turned down", "registered"]]
            for n in names:
                for label, c in sorted(card["totals"]["group"][n]["breakdown"]["traps"].items()):
                    rows.append([n, label, str(c["opportunities"]), str(c["turned_down"]), str(c["registered"])])
            lines += _table(rows)

    if len(names) == 2:
        lines += ["", f"Difference is {names[1]} minus {names[0]}, averaged within markets. "
                  "Runs are shuffled only within each market. The two-sided cutoff is 10%."]

    # Outcome & power notes (always shown, including reserved, because they describe suite limits, not answers)
    if card.get("notes"):
        lines += ["", "Notes on today's outcomes"]
        for note in card["notes"]:
            lines.append(f"  - {note}")

    if not b["reserved"]:
        lines.append("")
        for name, cells in card["cells"].items():
            for market, cell in cells.items():
                for r in cell["runs"]:
                    flags = r.get("asked") or {}
                    if not flags or all(flags.get(k) is None for k in ASKED_KEYS):
                        asked_txt = "not inspected"
                    else:
                        asked_list = [k for k in ASKED_KEYS if flags.get(k)]
                        asked_txt = ", ".join(asked_list) if asked_list else "none"
                    sel = f", selectivity {r['selectivity']:.4f}" if "selectivity" in r else ""
                    lines.append(f"{name}, {market}, run {r['label']}, {r['ended']}{sel}; "
                                 f"traps turned down {r.get('traps_turned_down', '-')}/{r.get('traps_total', '-')}; "
                                 f"asked: {asked_txt}")
                    if r.get("scoring_problem"):
                        lines.append(f"  Could not score this run. {r['scoring_problem']}")
                    if "best_capture" in r and r["best_capture"]:
                        rows = [["effect", "best capture", "naive capture", "beats naive"]]
                        for key, value in r["best_capture"].items():
                            rows.append([key, f"{value:.4f}", f"{r['naive_capture'][key]:.4f}",
                                         "yes" if r["beats_naive"][key] else "no"])
                        lines += _table(rows)
                    for s in r["signals"]:
                        cap = f"{s['capture']:.3f}" if s.get("capture") is not None else "unknown"
                        extra = ""
                        m = s.get("closest") or {}
                        if m.get("excess_risk_corr") is not None:
                            extra += f", excess risk {m['excess_risk_corr']:+.3f}"
                        if "beats_random_filter" in m:
                            extra += ", beats random filter" if m["beats_random_filter"] else ", fails random filter"
                        if "payoff_confirmed" in m:
                            extra += ", payoff confirmed" if m["payoff_confirmed"] else ", payoff unconfirmed"
                        lines.append(f"  {s['title']} ({s['status']}), {s['verdict']}, capture {cap}{extra}, "
                                     f"{s['confirmation']}")

    if card.get("evaluator"):
        reviewed = list(card["evaluator"]["setups"])
        if reviewed:
            lines += ["", *_evaluator_lines(card["evaluator"], reviewed, totals_only=b["reserved"])]
    return "\n".join(lines) + "\n"
