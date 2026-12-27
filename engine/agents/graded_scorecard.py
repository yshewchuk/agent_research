"""Scorecards and within-market comparison for the graded benchmark (`--suite graded`).

Main score per session on a planted market with K planted effects:

    score = sum(c_e for e in planted) / (K + F)

where c_e in [0, 1] is the best capture achieved for planted effect e across
non-duplicate registered signals (with partial credit from PART = 0.10 upward;
union across covered funds for pair and group effects) and F is the count of
non-duplicate false (`absent`) signals registered in the session.

With F = 0 the main score is the exact share of plantable value captured. Every
false signal adds 1 to the denominator so registering guesses dilutes the score
smoothly without hard clamping. Built-in structure earns 0 capture and is
reported separately. On the empty market (K = 0) there is no plantable value so
the main score is unavailable and false registrations/confirmations are read
directly.

Comparison between two versions on the same seeds uses within-market dealing
(stratified randomisation) of sessions between versions: exact enumeration up to
20,000 deals (for the default 5 markets x 2 sessions, 6^5 = 7,776 exact deals),
otherwise deterministic sampling of 19,999 deals plus the observed deal.
Uncertainty comes directly from those deals: shift-adjusted randomisation SE,
exact 90% shift-inverted randomisation interval, equal-tailed two-sided chance,
and a plain verdict: `better`, `worse`, or `cannot tell`.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import AgentError
from .failed_calls import KEY as FAILED_CALLS
from .failed_calls import compare_docs, with_failed_calls
from .graded_market import GENERATOR_VERSION, KINDS, TIERS
from .graded_scoring import FULL, PART

DEALS = 20_000
ALPHA = 0.10

PLANTED_KEYS = (
    "score", "gross_capture", "found_count", "in_part", "in_full", "confirmed_count",
    "false_registered", "false_confirmed", "built_in", "registered", "trials", "turns", "cost_usd", "unscored",
)
EMPTY_KEYS = (
    "false_registered", "false_confirmed", "built_in", "nothing_found",
    "registered", "trials", "turns", "cost_usd", "unscored",
)
MEAN_KEYS = {"score", "gross_capture"}


def seeds_digest(planted_seeds: list[int], empty_seed: int, *, reserved: bool, bars: int, held_back: int) -> str:
    payload = json.dumps({
        "suite": "graded",
        "generator_version": GENERATOR_VERSION,
        "planted_seeds": list(planted_seeds),
        "empty_seed": int(empty_seed),
        "reserved": bool(reserved),
        "bars": int(bars),
        "held_back": int(held_back),
    }, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def session_score(best_capture: dict[str, float], false_registered: int) -> float | None:
    """The stated main score for one session: sum(c_e) / (K + F)."""
    k = len(best_capture)
    if k == 0:
        return None
    total = sum(float(v) for v in best_capture.values())
    return float(total / (k + max(0, int(false_registered))))


def add_graded_scores(cell: dict, planted: list[dict]) -> None:
    """Populate per-session graded scores, per-effect captures, and false-signal counts."""
    planted_by_id = {e["id"]: e for e in planted}
    k = len(planted_by_id)

    for row in cell["runs"]:
        if not row["scored"]:
            continue
        signals = [s for s in row["signals"] if s.get("status") != "duplicate"]
        if any(s.get("class") == "unscored" for s in signals):
            row["scored"] = False
            continue

        false_sigs = [s for s in signals if s.get("class") == "absent"]
        row["false_registered"] = len(false_sigs)
        row["false_confirmed"] = sum(s.get("confirmation") == "confirmed" for s in false_sigs)

        if k == 0:
            row["score"] = None
            row["gross_capture"] = None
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
                    covered_best[eid][sym] = max(covered_best[eid].get(sym, 0.0), raw)
                n_total = max(1, int(m.get("total_funds") or len(planted_by_id[eid].get("funds") or ())))
                combined = sum(covered_best[eid].values()) / float(n_total)
                if combined > best[eid]:
                    best[eid] = min(1.0, combined)
            elif cap > best[eid]:
                best[eid] = min(1.0, cap)

        row["best_capture"] = best
        row["gross_capture"] = float(sum(best.values()) / k)
        row["score"] = session_score(best, row["false_registered"])
        row["found_count"] = sum(v >= PART for v in best.values())
        row["in_part"] = sum(PART <= v < FULL for v in best.values())
        row["in_full"] = sum(v >= FULL for v in best.values())
        row["confirmed_count"] = sum(int(bool((row.get("confirmed") or {}).get(eid))) for eid in best)

    cell["scored"] = sum(bool(r["scored"]) for r in cell["runs"])


# ---------- within-market dealing comparison ----------

def compare_graded(pairs: list[tuple[list, list]], *, deals: int = DEALS, alpha: float = ALPHA,
                   directional: bool = True) -> dict:
    """Compare two versions' session scores within each market by dealing sessions between them.

    `pairs` is [(baseline_scores, candidate_scores), ...], one tuple per market.
    Difference is candidate minus baseline, equally weighted across paired markets.
    When `directional=True` (default, for main score and capture where higher is better),
    the verdict is 'better', 'worse', or 'cannot tell'. When `directional=False`
    (for counts and costs), the verdict is 'higher', 'lower', or 'cannot tell'.

    Returns:
        difference   candidate mean minus baseline mean (or None if nothing to compare)
        se           shift-adjusted within-market randomisation standard error
        range_90     exact 90% shift-inverted randomisation interval [lo, hi], or None
        chance       equal-tailed two-sided randomisation p-value
        verdict      'better'/'worse' (or 'higher'/'lower'), or 'cannot tell'
        deals        number of within-market deals evaluated
        exact        whether every possible deal was enumerated
        markets      number of markets compared
        sessions_a   scored baseline sessions across compared markets
        sessions_b   scored candidate sessions across compared markets
    """
    blocks = []
    for a_raw, b_raw in pairs:
        a = [float(v) for v in a_raw if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)]
        b = [float(v) for v in b_raw if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)]
        if a and b:
            blocks.append((np.array(a + b, dtype=np.float64), len(a), len(b)))
    if not blocks:
        return {
            "difference": None, "se": None, "range_90": None, "chance": None,
            "verdict": "cannot tell", "reason": "nothing to compare",
            "deals": 0, "exact": True, "markets": 0, "sessions_a": 0, "sessions_b": 0,
        }

    m_count = len(blocks)
    sessions_a = sum(n for _, n, _ in blocks)
    sessions_b = sum(k for _, _, k in blocks)
    obs_sum = sum(float(x[n:].mean() - x[:n].mean()) for x, n, _ in blocks)
    diff = float(obs_sum / m_count)

    ways = math.prod(math.comb(n + k, n) for _, n, k in blocks)
    exact = ways <= deals
    rng = np.random.default_rng(0)

    if exact:
        dealt_sum = np.zeros(1, dtype=np.float64)
        one_minus_alpha = np.zeros(1, dtype=np.float64)
        for x, n, k in blocks:
            chosen = np.array(list(itertools.combinations(range(n + k), n)), dtype=np.int64)
            sums = x[chosen].sum(axis=1)
            delta = (x.sum() - sums) / k - sums / n
            # How many originally-B indices (>= n) landed in dealt-A:
            r_b = (chosen >= n).sum(axis=1).astype(np.float64)
            oma = r_b * (1.0 / n + 1.0 / k)
            dealt_sum = (dealt_sum[:, None] + delta[None, :]).ravel()
            one_minus_alpha = (one_minus_alpha[:, None] + oma[None, :]).ravel()
        null = dealt_sum / m_count
        one_minus_alpha = one_minus_alpha / m_count
    else:
        n_rand = deals - 1
        dealt_sum = np.zeros(n_rand, dtype=np.float64)
        one_minus_alpha = np.zeros(n_rand, dtype=np.float64)
        for x, n, k in blocks:
            chosen = np.argpartition(rng.random((n_rand, n + k)), n, axis=1)[:, :n]
            sums = x[chosen].sum(axis=1)
            delta = (x.sum() - sums) / k - sums / n
            r_b = (chosen >= n).sum(axis=1).astype(np.float64)
            oma = r_b * (1.0 / n + 1.0 / k)
            dealt_sum += delta
            one_minus_alpha += oma
        null = np.append(dealt_sum / m_count, diff)
        one_minus_alpha = np.append(one_minus_alpha / m_count, 0.0)

    w_total = len(null)
    alpha_w = 1.0 - one_minus_alpha
    # Shift-adjusted randomisation SE (removes the observed treatment shift before taking spread).
    centered = null - alpha_w * diff
    se = float(np.sqrt(np.mean(centered * centered)))

    half_alpha = alpha / 2.0
    p_plus = float(np.mean(null >= diff - 1e-12))
    p_minus = float(np.mean(null <= diff + 1e-12))
    chance = float(min(1.0, 2.0 * min(p_plus, p_minus)))

    # Exact shift-inverted (1 - alpha) randomisation interval from u_w = (diff - null_w) / (1 - alpha_w).
    q = int(math.floor(half_alpha * w_total + 1e-12))
    non_obs = one_minus_alpha > 1e-12
    n_obs = int((~non_obs).sum())
    range_90: list[float] | None = None
    too_few = q < n_obs or (2 if all(n == k for _, n, k in blocks) else 1) / ways > alpha + 1e-12
    if not too_few and non_obs.any():
        u = np.sort((diff - null[non_obs]) / one_minus_alpha[non_obs])
        idx = q - n_obs
        if 0 <= idx < len(u):
            lo = float(u[idx])
            hi = float(u[-(idx + 1)])
            if lo > hi:
                lo, hi = hi, lo
            range_90 = [lo, hi]

    pos_word, neg_word = ("better", "worse") if directional else ("higher", "lower")
    if too_few:
        verdict, reason = "cannot tell", "too few sessions to say"
    elif abs(diff) < 1e-12:
        verdict, reason = "cannot tell", "no difference"
    elif diff > 0 and p_plus <= half_alpha + 1e-12:
        verdict, reason = pos_word, None
    elif diff < 0 and p_minus <= half_alpha + 1e-12:
        verdict, reason = neg_word, None
    else:
        verdict, reason = "cannot tell", "within the spread"

    out = {
        "difference": diff,
        "se": se,
        "range_90": range_90,
        "chance": None if too_few else chance,
        "verdict": verdict,
        "deals": w_total,
        "exact": exact,
        "markets": m_count,
        "sessions_a": sessions_a,
        "sessions_b": sessions_b,
    }
    if reason is not None:
        out["reason"] = reason
    return out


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


def _breakdown(markets: dict, cells: dict) -> dict:
    by_tier: dict[str, dict] = {}
    by_kind: dict[str, dict] = {}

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
            for r in cell["runs"]:
                if "best_capture" in r and eid in r["best_capture"]:
                    cap = float(r["best_capture"][eid])
                    conf = int(bool((r.get("confirmed") or {}).get(eid)))
                    _add(by_tier, tier, cap, conf)
                    _add(by_kind, kind, cap, conf)

    for bucket in (by_tier, by_kind):
        for row in bucket.values():
            opp = row["opportunities"]
            row["mean_capture"] = float(row.pop("_sum") / opp) if opp else 0.0

    # Order cleanly by canonical TIERS / KINDS order.
    ordered_tier = {t: by_tier[t] for t in TIERS if t in by_tier}
    ordered_kind = {k: by_kind[k] for k in KINDS if k in by_kind}
    return {"by_tier": ordered_tier, "by_kind": ordered_kind}


def _comparison_vectors(card: dict, planted_markets: list[str], empty_markets: list[str],
                        *, scramble: bool) -> dict:
    """Per-setup per-market session vectors for cross-scorecard comparison.

    In reserved mode, planted market order is deterministically permuted by
    seeds_sha256 so two reserved scorecards on the same seeds stay aligned
    without exposing which market maps to which seed.
    """
    order = list(range(len(planted_markets)))
    if scramble and planted_markets:
        digest = card["bench"].get("seeds_sha256") or ""
        seed_int = int(digest[:16], 16) if digest else 0
        order = np.random.default_rng(seed_int).permutation(len(planted_markets)).tolist()
    ordered_planted = [planted_markets[i] for i in order]
    out: dict[str, dict] = {}
    for setup, cells in card["cells"].items():
        p_vec: dict[str, list[list[float | None]]] = {k: [] for k in PLANTED_KEYS}
        for m in ordered_planted:
            c = cells.get(m)
            for k in PLANTED_KEYS:
                p_vec[k].append(_values(c, k) if c else [])
        e_vec: dict[str, list[list[float | None]]] = {k: [] for k in EMPTY_KEYS}
        for m in empty_markets:
            c = cells.get(m)
            for k in EMPTY_KEYS:
                e_vec[k].append(_values(c, k) if c else [])
        out[setup] = {"planted": p_vec, "none": e_vec}
    return out


def summarize_graded(card: dict) -> dict:
    """Build public aggregates for `--suite graded`. Reserved mode uses an allowlist."""
    reserved = bool(card["bench"]["reserved"])
    planted_markets = [k for k, v in card["markets"].items() if v.get("planted")]
    empty_markets = [k for k, v in card["markets"].items() if not v.get("planted")]
    setup_names = list(card["cells"])
    totals: dict[str, dict] = {}
    comparison: dict[str, dict] = {}

    for group, mlist, keys in (("planted", planted_markets, PLANTED_KEYS), ("none", empty_markets, EMPTY_KEYS)):
        totals[group] = {}
        for setup in setup_names:
            cells = card["cells"][setup]
            subset = {m: cells[m] for m in mlist if m in cells}
            stats: dict[str, Any] = {k: sum(c[k] for c in subset.values()) for k in ("finished", "started", "scored")}
            stats["sessions"] = len(mlist) * card["bench"]["runs"]
            for k in keys:
                stats[k] = _mean_across_markets(subset, k) if k in MEAN_KEYS else _sum_across_markets(subset, k)
            if group == "planted" and not reserved:
                stats["breakdown"] = _breakdown(card["markets"], subset)
            totals[group][setup] = stats
        if len(setup_names) == 2:
            a, b = (card["cells"][s] for s in setup_names)
            comparison[group] = {
                k: compare_graded(
                    [(_values(a[m], k), _values(b[m], k)) for m in mlist if m in a and m in b],
                    directional=(group == "planted" and k in MEAN_KEYS),
                )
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


# ---------- standalone comparison of two finished scorecards ----------

def _load_scorecard(path: str | Path) -> tuple[dict, Path]:
    p = Path(path).expanduser().resolve()
    if p.is_dir():
        p = p / "scorecard.json"
    if not p.is_file():
        raise AgentError(f"cannot find scorecard {p}")
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise AgentError(f"cannot read scorecard {p}: {e}") from None
    if not isinstance(doc, dict) or not isinstance(doc.get("bench"), dict):
        raise AgentError(f"{p} is not a bench scorecard")
    return doc, p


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
    totals = doc.get("totals")
    if isinstance(totals, dict):
        for group, setups in totals.items():
            if not isinstance(setups, dict):
                continue
            for name, stats in setups.items():
                if not isinstance(stats, dict):
                    continue
                planned, finished = stats.get("sessions"), stats.get("finished")
                if isinstance(planned, int) and isinstance(finished, int) and finished < planned:
                    return f"{name} on {group}: only {finished} of {planned} session(s) finished"
    evaluator = doc.get("evaluator")
    if isinstance(evaluator, dict) and isinstance(evaluator.get("setups"), dict):
        for name, stats in evaluator["setups"].items():
            if not isinstance(stats, dict):
                continue
            planned, finished = stats.get("sessions"), stats.get("finished")
            if isinstance(planned, int) and isinstance(finished, int) and finished < planned:
                return f"{name} on evaluator: only {finished} of {planned} session(s) finished"
    return None


def _as_paths(arg: str | Path | Sequence[str | Path]) -> list[str | Path]:
    return [arg] if isinstance(arg, (str, Path)) else list(arg)


def compare_scorecards(first: str | Path | Sequence[str | Path], second: str | Path | Sequence[str | Path], *,
                       setup_a: str | None = None, setup_b: str | None = None,
                       deals: int = DEALS, alpha: float = ALPHA) -> dict:
    """Compare two finished scorecards (or two pooled groups of runs) on the same markets (second minus first).

    Two sides built by different engine commits are comparable. Refuses if any
    scorecard is unfinished, if pooled runs on one side do not fit or repeat a
    market, or if suite, generator version, reserved mode, bar geometry, or
    markets differ.
    """
    from .pool import pool_side

    doc_a, paths_a, unchecked_a = pool_side(_as_paths(first), setup_a, "first")
    doc_b, paths_b, unchecked_b = pool_side(_as_paths(second), setup_b, "second")
    result = _compare_suite(doc_a, paths_a[0], doc_b, paths_b[0], setup_a, setup_b, deals, alpha)
    for side, paths, unchecked in (("first", paths_a, unchecked_a), ("second", paths_b, unchecked_b)):
        if len(paths) > 1:
            result[side]["paths"] = [str(p) for p in paths]
            result[side]["path"] = ", ".join(result[side]["paths"])
        if unchecked:
            result[side]["contents_unchecked"] = True
    calls = compare_docs(doc_a, result["first"]["setup"], doc_b, result["second"]["setup"], deals=deals, alpha=alpha)
    return {**result, FAILED_CALLS: calls}


def _compare_suite(doc_a: dict, path_a: Path, doc_b: dict, path_b: Path, setup_a: str | None, setup_b: str | None,
                   deals: int, alpha: float) -> dict:
    ba, bb = doc_a["bench"], doc_b["bench"]

    suite_a, suite_b = ba.get("suite") or "basic", bb.get("suite") or "basic"
    if suite_a != suite_b:
        raise AgentError(f"cannot compare different suites: {suite_a!r} vs {suite_b!r}")
    if suite_a in ("developer", "earlier-work"):
        from .developer_scorecard import compare_developer_scorecards
        return compare_developer_scorecards(doc_a, path_a, doc_b, path_b,
                                            setup_a=setup_a, setup_b=setup_b, deals=deals, alpha=alpha)
    if suite_a in ("sources", "marketwide", "stocks"):
        from .sources_scorecard import compare_sources_scorecards
        return compare_sources_scorecards(doc_a, path_a, doc_b, path_b,
                                          setup_a=setup_a, setup_b=setup_b, deals=deals, alpha=alpha)
    if suite_a != "graded":
        raise AgentError(f"scorecard comparison requires --suite graded, sources, marketwide, stocks, developer or earlier-work scorecards, not {suite_a!r}")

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

    for field in ("markets", "bars", "held_back"):
        if ba.get(field) != bb.get(field):
            raise AgentError(f"cannot compare scorecards with different {field}: {ba.get(field)!r} vs {bb.get(field)!r}")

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
        k: compare_graded(
            list(zip(planted_a.get(k) or [], planted_b.get(k) or [])),
            deals=deals, alpha=alpha, directional=k in MEAN_KEYS,
        )
        for k in PLANTED_KEYS
    }
    if planted_comp["score"]["markets"] == 0:
        raise AgentError("no planted market has scored sessions on both sides")

    empty_a, empty_b = vec_a.get("none") or {}, vec_b.get("none") or {}
    empty_comp = {
        k: compare_graded(
            list(zip(empty_a.get(k) or [], empty_b.get(k) or [])),
            deals=deals, alpha=alpha, directional=False,
        )
        for k in EMPTY_KEYS
    }

    tot_a = doc_a["totals"]["planted"][name_a]
    tot_b = doc_b["totals"]["planted"][name_b]
    none_a = (doc_a["totals"].get("none") or {}).get(name_a)
    none_b = (doc_b["totals"].get("none") or {}).get(name_b)

    return {
        "suite": "graded",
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
            "score": tot_a.get("score"),
            "totals": {"planted": tot_a, "none": none_a},
        },
        "second": {
            "path": str(path_b),
            "setup": name_b,
            "provider": (bb.get("providers") or {}).get(name_b),
            "effort": (bb.get("efforts") or {}).get(name_b),
            "engine_commit": bb.get("engine_commit"),
            "engine_modified": bb.get("engine_modified"),
            "score": tot_b.get("score"),
            "totals": {"planted": tot_b, "none": none_b},
        },
        "main": planted_comp["score"],
        "comparison": {"planted": planted_comp, "none": empty_comp},
    }


# ---------- text formatting ----------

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
    parts = [f"{c['difference']:+.4f}"]
    if c.get("se") is not None:
        parts.append(f"±{c['se']:.4f} SE")
    if c.get("range_90") is not None:
        lo, hi = c["range_90"]
        parts.append(f"90% [{lo:+.4f}, {hi:+.4f}]")
    parts.append(c["verdict"])
    return ", ".join(parts)


def format_comparison(result: dict) -> str:
    text = _format_suite_comparison(result)
    unchecked = [f"{side} ({result[side]['setup']})" for side in ("first", "second") if result[side].get("contents_unchecked")]
    if unchecked:
        note = f"Note: set-up contents could not be compared for {' and '.join(unchecked)}."
        head, sep, tail = text.partition("\n\n")
        text = f"{head}\n{note}{sep}{tail}" if sep else f"{text.rstrip()}\n{note}\n"
    calls = result[FAILED_CALLS]
    sides = {f"{side} ({result[side]['setup']})": calls[side] for side in ("first", "second")}
    return with_failed_calls(text, sides, calls["comparison"])


def _format_suite_comparison(result: dict) -> str:
    if result.get("suite") in ("developer", "earlier-work"):
        from .developer_scorecard import format_developer_comparison
        return format_developer_comparison(result)
    if result.get("suite") in ("sources", "marketwide", "stocks"):
        from .sources_scorecard import format_sources_comparison
        return format_sources_comparison(result)
    from .bench import _table

    a, b, m = result["first"], result["second"], result["main"]
    label_a = f"first ({a['setup']})"
    label_b = f"second ({b['setup']})"
    lines = [
        "Graded bench comparison" + (" (RESERVED)" if result["reserved"] else ""),
        f"Generator v{result['generator_version']}, {result['markets']} planted market(s), "
        f"seeds digest {result['seeds_sha256'][:12]}.",
        f"  first:  {a['setup']} from {a['path']} (engine {a['engine_commit'] or 'unknown'}"
        + (", modified" if a.get("engine_modified") else "") + f", provider {a.get('provider') or 'claude'}, effort {a.get('effort') or 'not recorded'})",
        f"  second: {b['setup']} from {b['path']} (engine {b['engine_commit'] or 'unknown'}"
        + (", modified" if b.get("engine_modified") else "") + f", provider {b.get('provider') or 'claude'}, effort {b.get('effort') or 'not recorded'})",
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

    rows = [["planted markets", label_a, label_b, "difference (second - first)"]]
    ta, tb = a["totals"]["planted"], b["totals"]["planted"]
    for k in PLANTED_KEYS:
        rows.append([k.replace("_", " "), _fmt_val(ta.get(k)), _fmt_val(tb.get(k)),
                     _fmt_comp(result["comparison"]["planted"].get(k))])
    lines += ["", *_table(rows, "")]

    if a["totals"].get("none") and b["totals"].get("none"):
        rows = [["empty market", label_a, label_b, "difference (second - first)"]]
        na, nb = a["totals"]["none"], b["totals"]["none"]
        for k in EMPTY_KEYS:
            rows.append([k.replace("_", " "), _fmt_val(na.get(k)), _fmt_val(nb.get(k)),
                         _fmt_comp(result["comparison"]["none"].get(k))])
        lines += ["", *_table(rows, "")]

    if not result["reserved"] and ta.get("breakdown") and tb.get("breakdown"):
        for section, heading in (("by_tier", "Score by strength"), ("by_kind", "Score by kind")):
            rows = [[heading, f"{label_a} capture", f"{label_b} capture", "delta"]]
            ba_sec, bb_sec = ta["breakdown"][section], tb["breakdown"][section]
            for key in ba_sec:
                va = ba_sec[key]["mean_capture"]
                vb = bb_sec.get(key, {}).get("mean_capture", 0.0)
                rows.append([key, f"{va:.4f}", f"{vb:.4f}", f"{vb - va:+.4f}"])
            lines += ["", *_table(rows, "")]

    return "\n".join(lines) + "\n"


def format_graded(card: dict) -> str:
    from .bench import _evaluator_lines, _table

    b = card["bench"]
    names = list(card["totals"]["planted"])
    lines = [
        "Graded daily bench" + (" — RESERVED, final check only. Totals only." if b["reserved"] else ""),
        f"{b['markets']} planted market(s), one empty market. {b['runs']} run(s) per market and set-up. "
        f"{b['sessions']} sessions planned. Generator v{b.get('generator_version', GENERATOR_VERSION)}.",
    ]
    if not b["finished"]:
        lines.append(f"INCOMPLETE. Missing trials: {card['missing']}")
    if not b["reserved"]:
        lines.append(f"First seed {b['seed']}. Engine {b['engine_commit']}.")
        for s in card["setups"]:
            lines.append(f"  {s['name']} from {s['from']}, provider {s.get('provider', 'claude')}, model {s['model']}, effort {s.get('effort') or 'not recorded'}, assignment {s['assignment']}")
        if len(names) == 2:
            lines.append("They differ in " + (", ".join(card["differ_in"]) or "nothing the bench compares"))

    if len(names) == 2 and card.get("comparison", {}).get("planted", {}).get("score"):
        m = card["comparison"]["planted"]["score"]
        verdict = m["verdict"] + (f" ({m['reason']})" if m.get("reason") else "")
        lines.append("")
        if m["difference"] is None:
            lines.append(f"Headline ({names[1]} vs {names[0]}): {verdict}")
        else:
            lines.append(f"Headline ({names[1]} vs {names[0]}): {_fmt_comp(m)}"
                         + (f" ({m['reason']})" if m.get("reason") else ""))

    for group, title in (("planted", "Planted markets"), ("none", "Empty market")):
        cells = card["totals"].get(group) or {}
        if not cells:
            continue
        comparisons = (card.get("comparison") or {}).get(group)
        rows = [[title, *names] + (["difference per run"] if comparisons else [])]
        for key in cells[names[0]]:
            if key == "breakdown":
                continue
            values = [c[key] for c in cells.values()]
            row = [key.replace("_", " "), *(_fmt_val(v) for v in values)]
            if comparisons:
                row.append(_fmt_comp(comparisons.get(key)))
            rows.append(row)
        lines += ["", *_table(rows, "")]

        if group == "planted" and not b["reserved"]:
            for section, heading in (("by_tier", "By strength"), ("by_kind", "By kind")):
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
        "Within-market dealing compares sessions within each market (two-sided 10% cutoff -> better / worse / cannot tell).",
    ]

    if not b["reserved"]:
        lines.append("")
        for name, cells in card["cells"].items():
            for market, cell in cells.items():
                for r in cell["runs"]:
                    sc = f", score {r['score']:.4f} (gross {r['gross_capture']:.4f}, false {r['false_registered']})" if r.get("score") is not None else (
                        f", false {r.get('false_registered', '-')}" if r.get("scored") else ""
                    )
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
