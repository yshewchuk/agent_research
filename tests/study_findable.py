"""How findable the effects of the marketwide markets are (engine/agents/findable.py), market by market.

No model is called and no session is read, so it says of a market what could be known before a benchmark ran on it:

    uv run python -m tests.study_findable --seeds 5-9 10-29             # one line a market
    uv run python -m tests.study_findable --seeds 5-9 --effects          # and one for each effect
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from engine.agents.bench_market import HELD_BACK
from engine.agents.findable import STANDS_OUT, of_seed, total
from engine.agents.marketwide_market import marketwide_market
from engine.agents.shared_record import confirmable
from engine.measure import rank

OTHER_BARS = (2.5, 3.5)


def _seed(seed: int, stands_out: float) -> dict:
    market = marketwide_market(seed)
    return {"seed": seed, "rows": of_seed(seed, HELD_BACK, stands_out=stands_out), "confirmable": confirmable(market, HELD_BACK),
            "other": {bar: total(of_seed(seed, HELD_BACK, stands_out=bar))["findable"] for bar in OTHER_BARS}}


def _numbers(text: str) -> list[int]:
    first, _, last = text.partition("-")
    return list(range(int(first), int(last or first) + 1))


def line(found: dict) -> dict:
    rows, of = found["rows"], lambda *kinds: [r["id"] for r in found["rows"] if r["kind"].startswith(kinds)]
    everything, prices = total(rows), total(rows, [r["id"] for r in rows if r["source"] == "price"])
    return {"seed": found["seed"], "findable": everything["findable"], "without_series": prices["findable"],
            "indices": total(rows, of("index_"))["findable"], "events": total(rows, of("event_"))["findable"],
            "within_reach": everything["within_reach"], "ideal_stands_out": everything["ideal_stands_out"],
            "confirmable": len(found["confirmable"]), "strong_or_clear": sum(r["tier"] in ("strong", "clear") for r in rows),
            **{f"at_{bar}": x for bar, x in found["other"].items()}}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", nargs="+", default=["5-9", "10-29"], metavar="N or N-M")
    p.add_argument("--effects", action="store_true", help="also one line for each effect")
    p.add_argument("--stands-out", type=float, default=STANDS_OUT, help=f"standard errors at which a try stands out (default {STANDS_OUT:g})")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--json", metavar="FILE", help="also write everything here")
    args = p.parse_args(argv)
    seeds = [n for text in args.seeds for n in _numbers(text)]
    with ProcessPoolExecutor(args.workers) as pool:
        found = list(pool.map(partial(_seed, stands_out=args.stands_out), seeds))
    lines = [line(f) for f in found]
    names = list(lines[0])
    print("  ".join(f"{n:>16}" for n in names))
    for f, row in zip(found, lines):
        print("  ".join(f"{row[n]:>16.2f}" if isinstance(row[n], float) else f"{row[n]:>16}" for n in names))
        for r in f["rows"] if args.effects else ():
            best = max(r["found"], key=lambda x: x["times_error"], default={"try": "-"})["try"]
            print(f"      {r['kind']:18}{r['tier']:9} {len(r['found']):>2} of {r['tries']:<2} tries find it; a try needs a correlation of "
                  f"{r['closeness']:.2f} with the ideal one; best: {best}")
    if len(lines) > 2:
        table = np.array([[row[n] for n in names] for row in lines], dtype=float)
        print("\nmean, spread and rank correlation with `findable`:")
        for i, n in enumerate(names[1:], 1):
            ranks = [rank(table[:, j]) for j in (1, i)]
            together = np.corrcoef(*ranks)[0, 1] if min(map(np.ptp, ranks)) > 0 else np.nan      # nothing to say of a constant
            print(f"  {n:18}{table[:, i].mean():6.2f} {table[:, i].std(ddof=1):6.2f} {together:+6.2f}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump([dict(f, line=x) for f, x in zip(found, lines)], fh, default=float)


if __name__ == "__main__":
    main()
