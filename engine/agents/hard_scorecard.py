"""Hard bench summaries. Runs may exchange labels only inside their own market."""
from __future__ import annotations

import itertools
import math

import numpy as np

from .graded_scorecard import scored_of, side_by_side, unscored_line
from .scoring import FULL, PART, naive_capture

COMMON = ("trap", "built_in", "absent", "absent_confirmed", "registered", "trials", "turns", "cost_usd", "unscored")
PLANTED = ("capture", "in_part", "in_full", "confirmed", *COMMON)


def planted_effects(market, finder):
    """One-bar comparisons for all effects, including those with no registration."""
    effects = {e.id: e for e in market.effects}
    rows = [r for r in market.relationships() if r["group"] == "planted"]
    for r in rows:
        key = r["id"]
        r["naive_capture"] = naive_capture(effects[key], finder, market.hidden[key])
    return rows


def _partial(row, key):
    return PART <= row["best_capture"][key] < FULL and row["beats_naive"][key]


def add_scores(cell, effects):
    """Keep the headline independent of the stricter test for a partial find."""
    for row in cell["runs"]:
        if not row["scored"]:
            continue
        signals = [s for s in row["signals"] if s["status"] != "duplicate"]
        row["trap"] = sum(s["class"] == "trap" for s in signals)
        if any(s["class"] == "unscored" for s in signals):
            row["scored"] = False  # The missing signal could have been the best one.
            continue
        if not effects:
            continue
        baseline = {e["id"]: e["naive_capture"] for e in effects}
        best = dict.fromkeys(baseline, 0.)
        beats = dict.fromkeys(baseline, False)
        for s in signals:
            if s["class"] == "planted":
                match = s["closest"]
                key = match["relationship"]
                if s["capture"] > best[key]:
                    best[key] = s["capture"]
                    baseline[key] = match["naive_capture"]
                    beats[key] = match["beats_naive"]
        row["best_capture"] = best
        row["naive_capture"] = baseline
        row["beats_naive"] = beats
        row["capture"] = sum(best.values()) / len(best)
        row["in_part"] = sum(_partial(row, k) for k in best)
        row["in_full"] = sum(v >= FULL for v in best.values())
        row["confirmed_count"] = sum(row["confirmed"].values())
    cell["scored"] = sum(r["scored"] for r in cell["runs"])


def compare_markets(pairs, *, deals=20_000, chance=.10):
    """Two-sided randomisation test of the equally weighted market differences."""
    blocks = []
    for a, b in pairs:
        a, b = ([v for v in group if v is not None] for group in (a, b))
        if a and b:
            blocks.append((np.array(a + b, dtype=float), len(a), len(b)))
    if not blocks:
        return dict(difference=None, chance=None, verdict="nothing to compare")
    observed = sum(x[n:].mean() - x[:n].mean() for x, n, m in blocks)
    diff = float(observed / len(blocks))
    means = dict(mean_a=float(sum(x[:n].mean() for x, n, _ in blocks) / len(blocks)),
                 mean_b=float(sum(x[n:].mean() for x, n, _ in blocks) / len(blocks)))
    if abs(diff) < 1e-12:
        return dict(difference=0., chance=1., verdict="no difference", **means)
    ways = math.prod(math.comb(n + m, n) for _, n, m in blocks)
    if (2 if all(n == m for _, n, m in blocks) else 1) / ways > chance:
        return dict(difference=diff, chance=None, verdict="too few runs to say", **means)
    rng = np.random.default_rng(0)
    null = np.zeros(1 if ways <= deals else deals - 1)
    for x, n, m in blocks:
        if ways <= deals:
            chosen = np.array(list(itertools.combinations(range(n + m), n)))
        else:
            # Each row independently picks n of the pooled runs, without replacement.
            chosen = np.argpartition(rng.random((deals - 1, n + m)), n, axis=1)[:, :n]
        sums = x[chosen].sum(axis=1)
        delta = (x.sum() - sums) / m - sums / n
        null = (null[:, None] + delta).ravel() if ways <= deals else null + delta
    if ways > deals:
        null = np.append(null, observed)
    p = float(np.mean(np.abs(null) >= abs(observed) - 1e-10))
    return dict(difference=diff, chance=p, verdict="larger than the spread" if p <= chance else "within the spread", **means)


def _values(cell, key):
    field = "confirmed_count" if key == "confirmed" else key
    return [r.get(field) for r in cell["runs"]]


def _breakdown(markets, cells):
    out = {}
    for name, cell in cells.items():
        for e in markets[name]["planted"]:
            for label in (e["effect"], e["level"]):
                counts = out.setdefault(label, dict(opportunities=0, in_part=0, in_full=0, confirmed=0))
                for r in cell["runs"]:
                    if "best_capture" in r:
                        value = r["best_capture"][e["id"]]
                        counts["opportunities"] += 1
                        counts["in_part"] += _partial(r, e["id"])
                        counts["in_full"] += value >= FULL
                        counts["confirmed"] += r["confirmed"][e["id"]]
    return out


def summarize(card):
    """Build the public fields afresh, including on interruption. Reserved
    scorecards use an allowlist, so no cell, exception text or answer slips in."""
    reserved = card["bench"]["reserved"]
    totals, comparison = {}, {}
    for group in ("planted", "none"):
        markets = [k for k, v in card["markets"].items() if bool(v["planted"]) == (group == "planted")]
        keys = PLANTED if group == "planted" else COMMON
        totals[group] = {}
        for setup, cells in card["cells"].items():
            subset = {m: cells[m] for m in markets if m in cells}
            stats = {k: sum(c[k] for c in subset.values()) for k in ("finished", "started", "scored")}
            stats["sessions"] = len(markets) * card["bench"]["runs"]
            for k in keys:
                groups = [[v for v in _values(c, k) if v is not None] for c in subset.values()]
                if k == "capture":
                    means = [sum(g) / len(g) for g in groups if g]
                    stats[k] = sum(means) / len(means) if means else None
                else:
                    stats[k] = sum(map(sum, groups)) if any(groups) else None
            if group == "planted" and not reserved:
                stats["breakdown"] = _breakdown(card["markets"], subset)
            totals[group][setup] = stats
        if len(card["cells"]) == 2:
            a, b = card["cells"].values()
            comparison[group] = {k: compare_markets([(_values(a[m], k), _values(b[m], k))
                                                      for m in markets if m in a and m in b]) for k in keys}
    if not reserved:
        return dict(card, totals=totals, comparison=comparison)
    reviews = card["evaluator"]
    if reviews:
        reviews = {"setups": {s: {k: v for k, v in result.items() if k != "strategies"}
                              for s, result in reviews["setups"].items()}}
    return dict(bench={k: card["bench"][k] for k in ("suite", "reserved", "runs", "markets", "sessions", "finished",
                                              "efforts", "providers") if k in card["bench"]},
                totals=totals, comparison=comparison, evaluator=reviews, missing=len(card["missing"]))


def format_hard(card):
    from .bench import _evaluator_lines, _table

    b = card["bench"]
    lines = ["Hard daily bench" + (" — RESERVED, final check only. Totals only." if b["reserved"] else ""),
             f"{b['markets']} planted market(s), one control. {b['runs']} run(s) per market and set-up. "
             f"{b['sessions']} sessions planned."]
    if not b["finished"]:
        lines.append(f"INCOMPLETE. Missing trials: {card['missing']}")
    names = list(card["totals"]["planted"])
    unscored = unscored_line(scored_of(card["totals"], names)) if b["finished"] else []
    lines += unscored
    if not b["reserved"]:
        lines.append(f"First seed {b['seed']}. Engine {b['engine_commit']}.")
        for s in card["setups"]:
            lines.append(f"  {s['name']} from {s['from']}, provider {s.get('provider', 'claude')}, model {s['model']}, effort {s.get('effort') or 'not recorded'}, assignment {s['assignment']}")
        if len(names) == 2:
            lines.append("They differ in " + (", ".join(card["differ_in"]) or "nothing the bench compares"))
    for group, cells in card["totals"].items():
        comparisons = card["comparison"].get(group)
        rows = [[group, *names] + (["difference per run"] if comparisons else [])]
        for key in cells[names[0]]:
            if key == "breakdown":
                continue
            values = [c[key] for c in cells.values()]
            if comparisons:
                values = side_by_side(values, comparisons.get(key), bool(unscored) or not b["finished"])
            figures = ["-" if v is None else f"{v:.4f}" if isinstance(v, float) else str(v) for v in values]
            row = [key.replace("_", " "), *figures]
            if comparisons:
                c = comparisons.get(key)
                row.append("" if not c else c["verdict"] if c["difference"] is None else
                           f"{c['difference']:+.4f}, {c['verdict']}")
            rows.append(row)
        lines += ["", *_table(rows)]
        if group == "planted" and not b["reserved"]:
            rows = [["set-up", "kind or level", "opportunities", "in part", "in full", "confirmed"]]
            for name, cell in cells.items():
                for label, counts in sorted(cell["breakdown"].items()):
                    rows.append([name, label, *map(str, counts.values())])
            lines += ["", *_table(rows)]
    if len(names) == 2:
        lines.append(f"Difference is {names[1]} minus {names[0]}, averaged within markets. "
                     "Runs are shuffled only within each market. The two-sided cutoff is 10%.")
    if not b["reserved"]:
        for name, cells in card["cells"].items():
            for market, cell in cells.items():
                for r in cell["runs"]:
                    result = f", capture {r['capture']:.4f}" if "capture" in r else ""
                    lines.append(f"{name}, {market}, run {r['label']}, {r['ended']}{result}")
                    if r.get("scoring_problem"):
                        lines.append(f"  Could not score this run. {r['scoring_problem']}")
                    if "best_capture" in r:
                        rows = [["effect", "best capture", "naive capture", "beats naive"]]
                        for key, value in r["best_capture"].items():
                            rows.append([key, f"{value:.4f}", f"{r['naive_capture'][key]:.4f}",
                                         "yes" if r["beats_naive"][key] else "no"])
                        lines += _table(rows)
                    for s in r["signals"]:
                        capture = f"{s['capture']:.3f}" if s["capture"] is not None else "unknown"
                        lines.append(f"  {s['title']} ({s['status']}), {s['verdict']}, capture {capture}, "
                                     f"{s['confirmation']}")
    if card["evaluator"]:
        reviewed = list(card["evaluator"]["setups"])
        if reviewed:
            lines += ["", *_evaluator_lines(card["evaluator"], reviewed, totals_only=b["reserved"])]
    return "\n".join(lines) + "\n"
