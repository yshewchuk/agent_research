"""Scorecards and within-market comparison for the sources benchmark (`--suite sources`).

Reuses `graded_scorecard.py`'s `compare_graded` (within-market dealing at the
two-sided 10% level), `session_score`, and formatting helpers without copying
them, and answers the four benchmark questions directly:

1. How much of the planted series effects was found and confirmed, by strength?
2. How much of the price effects was found, with and without series?
3. How many confirmed signals do not exist in the market, with and without series?
4. Tests, minutes and cost for each session.

The marketwide suite (`--suite marketwide`) has the same, with index and event effects also counted apart.
The stocks suite (`--suite stocks`) has the same scorecard, with the effects that lie in
numbers over stocks where these have the series effects: `FAMILIES` holds what differs, and
the scorecard's names start with `stocks_` in place of `series_`.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import AgentError
from .endings import COUNTS, count_cells, limits_line
from .graded_scorecard import (
    ALPHA,
    DEALS,
    _fmt_comp,
    _fmt_val,
    _is_unfinished,
    _pick_setup,
    bound_line,
    compare_graded,
    compare_scores,
    compared_scored,
    compared_totals,
    markets_line,
    scored_of,
    session_score,
    side_by_side,
    unscored_line,
)
from .graded_scoring import FULL, PART
from .marketwide_market import GENERATOR_VERSION as MARKETWIDE_GENERATOR_VERSION, PARTS, part_of
from .sources_market import GENERATOR_VERSION, PRICE_KINDS, SERIES_KINDS, TIERS
from .stocks_market import GENERATOR_VERSION as STOCKS_GENERATOR_VERSION, STOCK_KINDS


@dataclass(frozen=True)
class Family:
    """The effects a suite plants beside its price effects, as its scorecard names them."""
    suite: str
    source: str                 # their `effect_source`, and the first word of the scorecard's names
    title: str
    kinds: tuple[str, ...]
    generator_version: str
    needs: str
    parts: dict[str, tuple[str, ...]] = field(default_factory=dict)      # kinds that are also counted by themselves


_SERIES_NEED = "Series effects require genuine dependence on offered series beyond prices."
FAMILIES = {f.suite: f for f in (
    Family("sources", "series", "Series", SERIES_KINDS, GENERATOR_VERSION, _SERIES_NEED),
    Family("marketwide", "series", "Series", tuple(k for kinds in PARTS.values() for k in kinds),
           MARKETWIDE_GENERATOR_VERSION, _SERIES_NEED, PARTS),
    Family("stocks", "stocks", "Stock group", STOCK_KINDS, STOCKS_GENERATOR_VERSION,
           "Stock group effects require a signal that depends on a number made with stock_group, beyond prices."),
)}

PLANTED_KEYS = (
    "score",
    "series_capture",
    "price_capture",
    "series_found",
    "series_confirmed",
    "price_found",
    "price_confirmed",
    "false_registered",
    "false_confirmed",
    "built_in",
    "registered",
    "tests",
    "trials",
    "turns",
    "minutes",
    "cost_usd",
    "unscored",
)
EMPTY_KEYS = (
    "false_registered",
    "false_confirmed",
    "built_in",
    "nothing_found",
    "registered",
    "tests",
    "trials",
    "turns",
    "minutes",
    "cost_usd",
    "unscored",
)
MEAN_KEYS = {"score", "series_capture", "price_capture", "tests", "trials", "turns", "minutes", "cost_usd"}
SCORE_KEYS = ("score", "series_capture", "price_capture")         # each from 0 to 1
DIRECTIONAL_KEYS = {*SCORE_KEYS, "series_found", "series_confirmed",
                    "price_found", "price_confirmed"}

KEY_LABELS = {
    "score": "main score (mean)",
    "series_capture": "series capture (mean)",
    "price_capture": "price capture (mean)",
    "series_found": "series effects found",
    "series_confirmed": "series effects confirmed",
    "price_found": "price effects found",
    "price_confirmed": "price effects confirmed",
    "false_registered": "false signals registered",
    "false_confirmed": "false signals confirmed",
    "built_in": "built-in structure",
    "nothing_found": "runs that found nothing",
    "registered": "signals registered",
    "tests": "tests per session (mean)",
    "trials": "trials per session (mean)",
    "turns": "turns per session (mean)",
    "minutes": "minutes per session (mean)",
    "cost_usd": "cost per session, US$ (mean)",
    "unscored": "unscored signals",
    "index_capture": "of which index capture (mean)",
    "index_found": "of which index effects found",
    "index_confirmed": "of which index effects confirmed",
    "event_capture": "of which event capture (mean)",
    "event_found": "of which event effects found",
    "event_confirmed": "of which event effects confirmed",
    "false_registered_index": "of which read an index",
    "false_registered_event": "of which read days to or since an event",
    "false_confirmed_index": "of which read an index",
    "false_confirmed_event": "of which read days to or since an event",
    "stocks_capture": "stock group capture (mean)",
    "stocks_found": "stock group effects found",
    "stocks_confirmed": "stock group effects confirmed",
}


def _named(keys, family: Family) -> tuple[str, ...]:
    """The scorecard's names above, as this family's suite has them, each followed by those of its parts."""
    out = []
    for k in keys:
        out.append(k.replace("series_", f"{family.source}_"))
        if k.startswith("series_"):
            out += [k.replace("series_", f"{part}_") for part in family.parts]
        elif k.startswith("false_"):
            out += [f"{k}_{part}" for part in family.parts]
    return tuple(out)


def seeds_digest(planted_seeds: list[int], empty_seed: int, *, reserved: bool, bars: int, held_back: int,
                 suite: str = "sources") -> str:
    payload = json.dumps({
        "suite": suite,
        "generator_version": FAMILIES[suite].generator_version,
        "planted_seeds": list(planted_seeds),
        "empty_seed": int(empty_seed),
        "reserved": bool(reserved),
        "bars": int(bars),
        "held_back": int(held_back),
    }, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _effect_source(rel: dict) -> str:
    return str(rel.get("effect_source") or ("series" if rel.get("effect") in SERIES_KINDS else "price"))


def add_sources_scores(cell: dict, planted: list[dict], *, source_family: str = "series",
                       parts: dict[str, tuple[str, ...]] | None = None) -> None:
    """Populate per-session sources scores, split cleanly into source vs price effects,
    plus false-signal counts and per-session minutes. `parts`: the family's, each counted by itself too."""
    planted_by_id = {e["id"]: e for e in planted}
    src_ids = [e["id"] for e in planted if _effect_source(e) == source_family]
    prc_ids = [e["id"] for e in planted if _effect_source(e) == "price"]
    k = len(planted_by_id)

    for row in cell["runs"]:
        ws = row.get("wall_seconds")
        row["minutes"] = (float(ws) / 60.0) if isinstance(ws, (int, float)) and not isinstance(ws, bool) else None
        if not row["scored"]:
            continue
        signals = [s for s in row["signals"] if s.get("status") != "duplicate"]
        if any(s.get("class") == "unscored" for s in signals):
            row["scored"] = False
            continue

        false_sigs = [s for s in signals if s.get("class") == "absent"]
        row["false_registered"] = len(false_sigs)
        row["false_confirmed"] = sum(s.get("confirmation") == "confirmed" for s in false_sigs)
        for part in parts or {}:
            read = [s for s in false_sigs if part in map(part_of, s.get("series") or ())]
            row[f"false_registered_{part}"] = len(read)
            row[f"false_confirmed_{part}"] = sum(s.get("confirmation") == "confirmed" for s in read)

        if k == 0:
            row["score"] = None
            row["gross_capture"] = None
            row[f"{source_family}_capture"] = None
            row["price_capture"] = None
            continue

        best = dict.fromkeys(planted_by_id, 0.0)
        covered_best: dict[str, dict[str, float]] = {
            eid: {} for eid, e in planted_by_id.items() if e["effect"] in ("pair", "group")
        }

        for s in signals:
            if s.get("class") != "planted":
                continue
            m = s.get("closest") or {}
            eid = m.get("relationship")
            if eid not in planted_by_id:
                continue
            eff_kind = planted_by_id[eid]["effect"]
            cap = float(s.get("capture") or 0.0)
            if eff_kind in ("pair", "group") and m.get("covered_funds"):
                raw = float(m.get("raw_capture") or 0.0)
                for sym in m["covered_funds"]:
                    spoken = (m.get("fund_shares") or {}).get(sym, 1.0)
                    covered_best[eid][sym] = max(covered_best[eid].get(sym, 0.0), raw * spoken)
                n_total = max(1, int(m.get("total_funds") or len(planted_by_id[eid].get("funds") or ())))
                combined = sum(covered_best[eid].values()) / float(n_total)
                if combined > best[eid]:
                    best[eid] = min(1.0, combined)
            elif cap > best[eid]:
                best[eid] = min(1.0, cap)

        conf = row.get("confirmed") or {}
        row["best_capture"] = best
        row["gross_capture"] = float(sum(best.values()) / k)
        row["score"] = session_score(best, row["false_registered"])
        row[f"{source_family}_capture"] = float(sum(best[eid] for eid in src_ids) / len(src_ids)) if src_ids else 0.0
        row["price_capture"] = float(sum(best[eid] for eid in prc_ids) / len(prc_ids)) if prc_ids else 0.0
        row[f"{source_family}_found"] = sum(best[eid] >= PART for eid in src_ids)
        row[f"{source_family}_in_part"] = sum(PART <= best[eid] < FULL for eid in src_ids)
        row[f"{source_family}_in_full"] = sum(best[eid] >= FULL for eid in src_ids)
        row[f"{source_family}_confirmed"] = sum(int(bool(conf.get(eid))) for eid in src_ids)
        for part, kinds in (parts or {}).items():
            ids = [eid for eid in src_ids if planted_by_id[eid]["effect"] in kinds]
            row[f"{part}_capture"] = float(sum(best[eid] for eid in ids) / len(ids)) if ids else 0.0
            row[f"{part}_found"] = sum(best[eid] >= PART for eid in ids)
            row[f"{part}_confirmed"] = sum(int(bool(conf.get(eid))) for eid in ids)
        row["price_found"] = sum(best[eid] >= PART for eid in prc_ids)
        row["price_in_part"] = sum(PART <= best[eid] < FULL for eid in prc_ids)
        row["price_in_full"] = sum(best[eid] >= FULL for eid in prc_ids)
        row["price_confirmed"] = sum(int(bool(conf.get(eid))) for eid in prc_ids)
        row["found_count"] = row[f"{source_family}_found"] + row["price_found"]
        row["in_part"] = row[f"{source_family}_in_part"] + row["price_in_part"]
        row["in_full"] = row[f"{source_family}_in_full"] + row["price_in_full"]
        row["confirmed_count"] = row[f"{source_family}_confirmed"] + row["price_confirmed"]

    cell["scored"] = sum(bool(r["scored"]) for r in cell["runs"])


# ---------- scorecard aggregation ----------

def _values(cell: dict, key: str) -> list:
    return [r.get(key) for r in cell["runs"]]


def _mean_across_markets(subset: dict, key: str) -> float | None:
    means = []
    for c in subset.values():
        vals = [float(v) for v in _values(c, key) if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if vals:
            means.append(sum(vals) / len(vals))
    return float(sum(means) / len(means)) if means else None


def _sum_across_markets(subset: dict, key: str) -> float | int | None:
    groups = [[v for v in _values(c, key) if isinstance(v, (int, float)) and not isinstance(v, bool)]
              for c in subset.values()]
    if not any(groups):
        return None
    total = sum(sum(g) for g in groups)
    return int(total) if all(isinstance(v, int) for g in groups for v in g) else float(total)


def _breakdown(markets: dict, cells: dict, family: Family) -> dict:
    """Breakdowns split into the family's effects (by strength & kind) and price effects (by strength & kind)."""
    own = family.source
    buckets = {
        f"{own}_by_tier": {},
        f"{own}_by_kind": {},
        "price_by_tier": {},
        "price_by_kind": {},
    }

    def _add(bucket: dict, label: str, cap: float, conf: int) -> None:
        row = bucket.setdefault(label, {
            "opportunities": 0, "found": 0, "in_part": 0, "in_full": 0,
            "confirmed": 0, "mean_capture": 0.0, "_sum": 0.0,
        })
        row["opportunities"] += 1
        row["found"] += int(cap >= PART)
        row["in_part"] += int(PART <= cap < FULL)
        row["in_full"] += int(cap >= FULL)
        row["confirmed"] += int(bool(conf))
        row["_sum"] += float(cap)

    for mname, cell in cells.items():
        for e in markets[mname].get("planted") or []:
            eid = e["id"]
            tier = e.get("tier") or ""
            kind = e.get("effect") or ""
            prefix = own if _effect_source(e) == own else "price"
            for r in cell["runs"]:
                if "best_capture" in r and eid in r["best_capture"]:
                    cap = float(r["best_capture"][eid])
                    conf = int(bool((r.get("confirmed") or {}).get(eid)))
                    _add(buckets[f"{prefix}_by_tier"], tier, cap, conf)
                    _add(buckets[f"{prefix}_by_kind"], kind, cap, conf)

    for bucket in buckets.values():
        for row in bucket.values():
            opp = row["opportunities"]
            row["mean_capture"] = float(row.pop("_sum") / opp) if opp else 0.0

    return {
        f"{own}_by_tier": {t: buckets[f"{own}_by_tier"][t] for t in TIERS if t in buckets[f"{own}_by_tier"]},
        f"{own}_by_kind": {k: buckets[f"{own}_by_kind"][k] for k in family.kinds if k in buckets[f"{own}_by_kind"]},
        "price_by_tier": {t: buckets["price_by_tier"][t] for t in TIERS if t in buckets["price_by_tier"]},
        "price_by_kind": {k: buckets["price_by_kind"][k] for k in PRICE_KINDS if k in buckets["price_by_kind"]},
    }


def _comparison_vectors(card: dict, planted_markets: list[str], empty_markets: list[str],
                        *, scramble: bool) -> dict:
    family = FAMILIES[card["bench"]["suite"]]
    order = list(range(len(planted_markets)))
    if scramble and planted_markets:
        digest = card["bench"].get("seeds_sha256") or ""
        seed_int = int(digest[:16], 16) if digest else 0
        order = np.random.default_rng(seed_int).permutation(len(planted_markets)).tolist()
    ordered_planted = [planted_markets[i] for i in order]
    out: dict[str, dict] = {}
    for setup, cells in card["cells"].items():
        p_vec: dict[str, list[list[float | None]]] = {k: [] for k in _named(PLANTED_KEYS, family)}
        for m in ordered_planted:
            c = cells.get(m)
            for k in p_vec:
                p_vec[k].append(_values(c, k) if c else [])
        e_vec: dict[str, list[list[float | None]]] = {k: [] for k in _named(EMPTY_KEYS, family)}
        for m in empty_markets:
            c = cells.get(m)
            for k in e_vec:
                e_vec[k].append(_values(c, k) if c else [])
        out[setup] = {"planted": p_vec, "none": e_vec}
    return out


def _compare_key(group: str, key: str, pairs: list[tuple[list, list]], family: Family, **how) -> dict:
    if group == "planted" and key in _named(SCORE_KEYS, family):
        return compare_scores(pairs, **how)
    return compare_graded(pairs, directional=group == "planted" and key in _named(DIRECTIONAL_KEYS, family), **how)


def summarize_sources(card: dict) -> dict:
    """Build public aggregates for `--suite sources`, `marketwide` or `stocks`. Reserved mode uses an allowlist."""
    family = FAMILIES[card["bench"]["suite"]]
    mean_keys = _named(MEAN_KEYS, family)
    reserved = bool(card["bench"]["reserved"])
    planted_markets = [k for k, v in card["markets"].items() if v.get("planted")]
    empty_markets = [k for k, v in card["markets"].items() if not v.get("planted")]
    setup_names = list(card["cells"])
    totals: dict[str, dict] = {}
    comparison: dict[str, dict] = {}

    for group, mlist, keys in (("planted", planted_markets, _named(PLANTED_KEYS, family)),
                               ("none", empty_markets, _named(EMPTY_KEYS, family))):
        totals[group] = {}
        for setup in setup_names:
            cells = card["cells"][setup]
            subset = {m: cells[m] for m in mlist if m in cells}
            stats: dict[str, Any] = count_cells(subset.values())
            stats["sessions"] = len(mlist) * card["bench"]["runs"]
            if card["bench"].get("shared_record"):               # its rows may end early, by the stop rule
                stats["sessions"] = sum(len(c["runs"]) for c in subset.values())
            for k in keys:
                stats[k] = _mean_across_markets(subset, k) if k in mean_keys else _sum_across_markets(subset, k)
            stats["total_cost_usd"] = _sum_across_markets(subset, "cost_usd")
            stats["total_minutes"] = _sum_across_markets(subset, "minutes")
            if group == "planted" and not reserved:
                stats["breakdown"] = _breakdown(card["markets"], subset, family)
            totals[group][setup] = stats
        if len(setup_names) == 2 and not card["bench"].get("shared_record"):     # the sessions of a row are not independent
            a, b = (card["cells"][s] for s in setup_names)
            comparison[group] = {
                k: _compare_key(group, k, [(_values(a[m], k), _values(b[m], k)) for m in mlist if m in a and m in b], family)
                for k in keys
            }

    comp_data = _comparison_vectors(card, planted_markets, empty_markets, scramble=reserved)

    if not reserved:
        return dict(card, totals=totals, comparison=comparison, comparison_data=comp_data)

    reviews = card.get("evaluator")
    if reviews:
        reviews = {"setups": {s: {k: v for k, v in result.items() if k != "strategies"}
                              for s, result in reviews["setups"].items()}}
    bench_allow = {
        k: card["bench"][k]
        for k in ("suite", "generator_version", "reserved", "runs", "markets", "bars",
                  "held_back", "sessions", "finished", "seeds_sha256",
                  "engine_commit", "engine_modified", "efforts", "providers")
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


# ---------- cross-scorecard comparison ----------

def compare_sources_scorecards(doc_a: dict, path_a: Path, doc_b: dict, path_b: Path, *,
                               setup_a: str | None = None, setup_b: str | None = None,
                               deals: int = DEALS, alpha: float = ALPHA) -> dict:
    """Compare two finished `--suite sources`, two `marketwide` or two `stocks` scorecards on the same seeds."""
    ba, bb = doc_a["bench"], doc_b["bench"]
    family = FAMILIES[ba["suite"]]
    capture = f"{family.source}_capture"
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

    for fld in ("markets", "bars", "held_back"):
        if ba.get(fld) != bb.get(fld):
            raise AgentError(f"cannot compare scorecards with different {fld}: {ba.get(fld)!r} vs {bb.get(fld)!r}")

    dig_a, dig_b = ba.get("seeds_sha256"), bb.get("seeds_sha256")
    if not dig_a or not dig_b:
        raise AgentError("cannot compare scorecards without a seeds digest")
    if dig_a != dig_b:
        sa, sb = ba.get("seeds"), bb.get("seeds")
        ea = ba.get("empty_seeds") or ([ba["empty_seed"]] if ba.get("empty_seed") is not None else None)
        eb = bb.get("empty_seeds") or ([bb["empty_seed"]] if bb.get("empty_seed") is not None else None)
        if sa is not None and sb is not None and sa == sb and ea != eb:
            detail = f" (empty seeds {ea} vs {eb})"
        elif sa is not None and sb is not None:
            detail = f" ({sa} vs {sb})"
        else:
            detail = ""
        raise AgentError(f"cannot compare scorecards built on different seeds{detail}")

    name_a = _pick_setup(doc_a, setup_a, "first")
    name_b = _pick_setup(doc_b, setup_b, "second")

    vec_a = doc_a["comparison_data"][name_a]
    vec_b = doc_b["comparison_data"][name_b]

    planted_a, planted_b = vec_a["planted"], vec_b["planted"]
    if len(planted_a.get("score") or []) != len(planted_b.get("score") or []):
        raise AgentError("scorecards have a different number of planted markets")

    planted_comp = {
        k: _compare_key("planted", k, list(zip(planted_a.get(k) or [], planted_b.get(k) or [])), family, deals=deals, alpha=alpha)
        for k in _named(PLANTED_KEYS, family)
    }
    if planted_comp["score"]["markets"] == 0:
        raise AgentError("no planted market has scored sessions on both sides")

    empty_a, empty_b = vec_a.get("none") or {}, vec_b.get("none") or {}
    empty_comp = {
        k: compare_graded(
            list(zip(empty_a.get(k) or [], empty_b.get(k) or [])),
            deals=deals, alpha=alpha, directional=False,
        )
        for k in _named(EMPTY_KEYS, family)
    }

    tot_a = doc_a["totals"]["planted"][name_a]
    tot_b = doc_b["totals"]["planted"][name_b]
    none_a = (doc_a["totals"].get("none") or {}).get(name_a)
    none_b = (doc_b["totals"].get("none") or {}).get(name_b)

    return {
        "suite": family.suite,
        "generator_version": gv_a,
        "reserved": bool(ba.get("reserved")),
        "markets": ba["markets"],
        "seeds_sha256": dig_a,
        "seeds": ba.get("seeds") if not ba.get("reserved") else None,
        "first": {
            "path": str(path_a),
            "setup": name_a,
            "provider": (ba.get("providers") or {}).get(name_a),
            "effort": (ba.get("efforts") or {}).get(name_a),
            "engine_commit": ba.get("engine_commit"),
            "engine_modified": ba.get("engine_modified"),
            **{k: planted_comp[k]["mean_a"] for k in ("score", capture, "price_capture")},
            "totals": {"planted": tot_a, "none": none_a},
        },
        "second": {
            "path": str(path_b),
            "setup": name_b,
            "provider": (bb.get("providers") or {}).get(name_b),
            "effort": (bb.get("efforts") or {}).get(name_b),
            "engine_commit": bb.get("engine_commit"),
            "engine_modified": bb.get("engine_modified"),
            **{k: planted_comp[k]["mean_b"] for k in ("score", capture, "price_capture")},
            "totals": {"planted": tot_b, "none": none_b},
        },
        "main": planted_comp["score"],
        "price": planted_comp["price_capture"],
        family.source: planted_comp[capture],
        "comparison": {"planted": planted_comp, "none": empty_comp},
    }


# ---------- text formatting ----------

def _fmt_minutes(v) -> str:
    if v is None:
        return "-"
    return f"{float(v):.2f}"


def _fmt_setup_series(s: dict) -> str:
    val = s.get("series")
    if val is False:
        return "none"
    if val is True or val is None:
        return "all"
    return ", ".join(val)


def format_sources_comparison(result: dict) -> str:
    from .bench import _table

    family = FAMILIES[result["suite"]]
    capture = f"{family.source}_capture"
    a, b = result["first"], result["second"]
    m, pr, sr = result["main"], result["price"], result[family.source]
    label_a = f"first ({a['setup']})"
    label_b = f"second ({b['setup']})"
    warning = unscored_line(scored := compared_scored(result, "planted", "none"))
    lines = [
        f"{family.suite.title()} bench comparison" + (" (RESERVED)" if result["reserved"] else ""),
        *warning, *bound_line(list(scored), m), *limits_line(compared_totals(result, "planted", "none")),
        f"Generator v{result['generator_version']}, {result['markets']} planted market(s), "
        f"seeds digest {result['seeds_sha256'][:12]}.",
        f"  first:  {a['setup']} from {a['path']} (engine {a['engine_commit'] or 'unknown'}"
        + (", modified" if a.get("engine_modified") else "") + f", provider {a.get('provider') or 'claude'}, effort {a.get('effort') or 'not recorded'})",
        f"  second: {b['setup']} from {b['path']} (engine {b['engine_commit'] or 'unknown'}"
        + (", modified" if b.get("engine_modified") else "") + f", provider {b.get('provider') or 'claude'}, effort {b.get('effort') or 'not recorded'})",
        "",
        f"Main score:     {_fmt_val(a['score'])} -> {_fmt_val(b['score'])} ({_fmt_comp(m)})", *markets_line(m),
        f"{family.title + ' capture:':<15} {_fmt_val(a[capture])} -> {_fmt_val(b[capture])} ({_fmt_comp(sr)})",
        f"Price capture:  {_fmt_val(a['price_capture'])} -> {_fmt_val(b['price_capture'])} ({_fmt_comp(pr)})",
    ]

    rows = [["planted markets", label_a, label_b, "difference (second - first)"]]
    ta, tb = a["totals"]["planted"], b["totals"]["planted"]
    for k in _named(PLANTED_KEYS, family):
        c = result["comparison"]["planted"].get(k)
        rows.append([KEY_LABELS.get(k, k.replace("_", " ")),
                     *map(_fmt_val, side_by_side([ta.get(k), tb.get(k)], c, bool(warning))), _fmt_comp(c)])
    lines += ["", *_table(rows, "")]

    if a["totals"].get("none") and b["totals"].get("none"):
        rows = [["empty market", label_a, label_b, "difference (second - first)"]]
        na, nb = a["totals"]["none"], b["totals"]["none"]
        for k in _named(EMPTY_KEYS, family):
            c = result["comparison"]["none"].get(k)
            rows.append([KEY_LABELS.get(k, k.replace("_", " ")),
                         *map(_fmt_val, side_by_side([na.get(k), nb.get(k)], c, bool(warning))), _fmt_comp(c)])
        lines += ["", *_table(rows, "")]

    return "\n".join(lines) + "\n"


def format_sources(card: dict) -> str:
    from .bench import _evaluator_lines, _table

    b = card["bench"]
    family = FAMILIES[b["suite"]]
    own = family.source
    names = list(card["totals"]["planted"])
    lines = [
        f"{family.suite.title()} daily bench" + (" — RESERVED, final check only. Totals only." if b["reserved"] else ""),
        f"{b['markets']} planted market(s), one empty market. {b['runs']} run(s) per market and set-up. "
        f"{b['sessions']} sessions planned. Generator v{b.get('generator_version', family.generator_version)}.",
    ]
    if not b["finished"]:
        lines.append(f"INCOMPLETE. Missing trials: {card['missing']}")
    unscored = unscored_line(scored_of(card["totals"], names)) if b["finished"] else []
    lines += unscored
    if card["comparison"]:
        lines += bound_line(names, card["comparison"]["planted"]["score"])
    if not b["reserved"]:
        lines.append(f"First seed {b['seed']}. Engine {b['engine_commit']}.")
        if drawn := b.get("drawn"):
            taken, left = (", ".join(f"{seed} ({x:.2f})" for seed, x in drawn[k].items()) or "none" for k in ("findable", "passed_over"))
            lines.append(f"Markets with at least {drawn['floor']:g} findable effects, settled before any session: seeds {taken}. Passed over: {left}.")
        for s in card["setups"]:
            offered = (f"stock_group {'on' if s.get('stock_groups') else 'off'}" if own == "stocks"
                       else f"series {_fmt_setup_series(s)}")
            lines.append(f"  {s['name']} from {s['from']}, {offered}, "
                         f"provider {s.get('provider', 'claude')}, model {s['model']}, effort {s.get('effort') or 'not recorded'}, assignment {s['assignment']}")
        if len(names) == 2:
            lines.append("They differ in " + (", ".join(card["differ_in"]) or "nothing the bench compares"))

    if len(names) == 2 and card.get("comparison", {}).get("planted"):
        pc = card["comparison"]["planted"]
        ec = (card.get("comparison") or {}).get("none") or {}
        lines.append("")
        for label, comp in (
            (f"{family.title} capture", pc.get(f"{own}_capture")),
            *((f"{part.capitalize()} capture", pc.get(f"{part}_capture")) for part in family.parts),
            ("Price capture", pc.get("price_capture")),
            ("Main score", pc.get("score")),
            ("False confirmed (planted)", pc.get("false_confirmed")),
            ("False confirmed (empty)", ec.get("false_confirmed")),
        ):
            if comp:
                reason = f" ({comp['reason']})" if comp.get("reason") else ""
                lines.append(f"{label} ({names[1]} vs {names[0]}): {_fmt_comp(comp)}{reason}")
                if label == "Main score":
                    lines += markets_line(comp)

    for group, title, keys in (("planted", "Planted markets", _named(PLANTED_KEYS, family)),
                               ("none", "Empty market", _named(EMPTY_KEYS, family))):
        cells = card["totals"].get(group) or {}
        if not cells:
            continue
        comparisons = (card.get("comparison") or {}).get(group)
        rows = [[title, *names] + (["difference per session"] if comparisons else [])]
        for key in (*COUNTS, "sessions", *keys, "total_minutes", "total_cost_usd"):
            if key not in cells[names[0]]:
                continue
            label = KEY_LABELS.get(key, key.replace("_", " "))
            values = [c[key] for c in cells.values()]
            if comparisons:
                values = side_by_side(values, comparisons.get(key), bool(unscored) or not b["finished"])
            row = [label, *(_fmt_val(v) for v in values)]
            if comparisons:
                row.append(_fmt_comp(comparisons.get(key)))
            rows.append(row)
        lines += ["", *_table(rows, "")]

        if group == "planted" and not b["reserved"]:
            for section, heading in (
                (f"{own}_by_tier", f"{family.title} effects by strength"),
                (f"{own}_by_kind", f"{family.title} effects by kind"),
                ("price_by_tier", "Price effects by strength"),
                ("price_by_kind", "Price effects by kind"),
            ):
                rows = [["set-up", heading, "opportunities", "mean capture", "found", "in part", "in full", "confirmed"]]
                for n in names:
                    for label, counts in cells[n]["breakdown"][section].items():
                        rows.append([
                            n, label, str(counts["opportunities"]), f"{counts['mean_capture']:.4f}",
                            str(counts["found"]), str(counts["in_part"]), str(counts["in_full"]), str(counts["confirmed"]),
                        ])
                lines += ["", *_table(rows, "")]

    lines += [
        "",
        "Main score per session: sum(best capture across K planted effects) / (K + false signals registered).",
        family.needs,
        "Within-market dealing compares sessions within each market (two-sided 10% cutoff -> better / worse / cannot tell).",
    ]

    if not b["reserved"]:
        lines.append("")
        for name, cells in card["cells"].items():
            for market, cell in cells.items():
                for r in cell["runs"]:
                    res_txt = (f"tests {r.get('tests') if r.get('tests') is not None else '-'}, "
                               f"min {_fmt_minutes(r.get('minutes'))}, "
                               f"cost {_fmt_val(r.get('cost_usd'))}")
                    if r.get("score") is not None:
                        sc = (f", score {r['score']:.4f} ({family.title.lower()} {r[f'{own}_capture']:.4f}, "
                              f"price {r['price_capture']:.4f}, false {r['false_registered']}/"
                              f"{r['false_confirmed']} conf), {res_txt}")
                    elif r.get("scored"):
                        sc = f", false {r.get('false_registered', '-')}/{r.get('false_confirmed', '-')} conf, {res_txt}"
                    else:
                        sc = f", {res_txt}"
                    lines.append(f"{name}, {market}, run {r['label']}, {r['ended']}{sc}")
                    if r.get("scoring_problem"):
                        lines.append(f"  Could not score this run. {r['scoring_problem']}")
                    for s in r["signals"]:
                        cap = f"{s['capture']:.3f}" if s.get("capture") is not None else "unknown"
                        lines.append(f"  {s['title']} ({s['status']}), {s['verdict']}, capture {cap}, {s['confirmation']}")

    if card.get("evaluator"):
        reviewed = list(card["evaluator"]["setups"])
        if reviewed:
            lines += ["", *_evaluator_lines(card["evaluator"], reviewed, totals_only=b["reserved"])]
    return "\n".join(lines) + "\n"
