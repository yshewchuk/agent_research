"""Hard bench summaries. Runs may exchange labels only inside their own market."""
from __future__ import annotations

import itertools
import math

import numpy as np

from .scoring import FULL, PART

COMMON = ("trap", "built_in", "absent", "absent_confirmed", "registered", "trials", "turns", "cost_usd", "unscored")
PLANTED = ("capture", "in_part", "in_full", "confirmed", *COMMON)


def add_scores(cell, effects):
    """Reduce the trial scorer's matches to one best capture per run and effect."""
    for row in cell["runs"]:
        if not row["scored"]:
            continue
        signals = [s for s in row["signals"] if s["status"] != "duplicate"]
        row["trap"] = sum(s["class"] == "trap" for s in signals)
        if not effects:
            continue
        best = dict.fromkeys((e["id"] for e in effects), 0.)
        for s in signals:
            if s["class"] == "planted":
                key = s["closest"]["relationship"]
                best[key] = max(best[key], s["capture"])
        row["best_capture"] = best
        row["capture"] = sum(best.values()) / len(best)
        row["in_part"] = sum(PART <= v < FULL for v in best.values())
        row["in_full"] = sum(v >= FULL for v in best.values())
        row["confirmed_count"] = sum(row["confirmed"].values())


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
    if abs(diff) < 1e-12:
        return dict(difference=0., chance=1., verdict="no difference")
    ways = math.prod(math.comb(n + m, n) for _, n, m in blocks)
    if (2 if all(n == m for _, n, m in blocks) else 1) / ways > chance:
        return dict(difference=diff, chance=None, verdict="too few runs to say")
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
    return dict(difference=diff, chance=p, verdict="larger than the spread" if p <= chance else "within the spread")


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
                    if r["scored"]:
                        value = r["best_capture"][e["id"]]
                        counts["opportunities"] += 1
                        counts["in_part"] += PART <= value < FULL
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
    return dict(bench={k: card["bench"][k] for k in ("suite", "reserved", "runs", "markets", "sessions", "finished")},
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
    if not b["reserved"]:
        lines.append(f"First seed {b['seed']}. Engine {b['engine_commit']}.")
        for s in card["setups"]:
            lines.append(f"  {s['name']} from {s['from']}, model {s['model']}, assignment {s['assignment']}")
        if len(names) == 2:
            lines.append("They differ in " + (", ".join(card["differ_in"]) or "nothing the bench compares"))
    for group, cells in card["totals"].items():
        comparisons = card["comparison"].get(group)
        rows = [[group, *names] + (["difference per run"] if comparisons else [])]
        for key in cells[names[0]]:
            if key == "breakdown":
                continue
            values = [c[key] for c in cells.values()]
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
                    for s in r["signals"]:
                        lines.append(f"  {s['title']} ({s['status']}), {s['verdict']}, capture {s['capture']:.3f}, "
                                     f"{s['confirmation']}")
    if card["evaluator"]:
        reviewed = list(card["evaluator"]["setups"])
        if reviewed:
            lines += ["", *_evaluator_lines(card["evaluator"], reviewed, totals_only=b["reserved"])]
    return "\n".join(lines) + "\n"
