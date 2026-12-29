"""Do signals picked by a web source that had seen their test do as well later as their expected strength says? The figures in
docs/ranking.md come from here. From the repository root,

    uv run python -m tests.study_web_strength [--records N] [--seed N]

Made-up records of 60 signals of our own and 30 from the web. Ours were searched on 10 years, and the 3 years after those are
unseen. The source had seen all 13 years, or 11.5, or only the first 10. Two ways of making a record, since nobody knows
how good web ideas are:

- "as often real": as the ranking's own check makes them (proof.py). Three registered signals in ten are real, ours and the web's alike. The
  t of each is drawn until it is high enough: at least 2 on the 10 years, and for the web's also on all years its source had seen (at
  least 2 there, or 3 for a source that picked harder)
- "best of N": the source tries N ideas on the years it had seen and names the best; our sessions try ten on the 10 years. One idea in 25
  is real for both, which makes about a third of our own registered signals real

What comes later is the true strength, which is what further years show on average. The strengths come from `entry` and `Forecast`, as
in the owner's list with --cards-only, with the date of the idea on the card and without it.
"""
import argparse
import math
from datetime import date

import numpy as np

from engine.ranking.evidence import YEAR, entry
from engine.ranking.strength import Forecast
from engine.sessions import sessions_between
from tests.test_ranking import card

SEARCHED, UNSEEN = 10, 3
FIRST, LAST = date(2021, 1, 4), date(2023, 12, 29)
SIZE = 0.25, 0.75                      # the true strength of a real one, in t a year
BAR, HARDER = 2.0, 3.0                 # the least t: ours on the searched years, a source's on all it had seen
REAL_REGISTERED, REAL_IDEAS, OUR_IDEAS = 0.3, 0.04, 10


def dated(share: float) -> str:
    """The date up to which a source saw this share of the unseen days."""
    days = sessions_between(FIRST, LAST)
    return days[round(share * len(days)) - 1].isoformat() if share else "2020-12-31"


def picked(rng, share: float, ideas: int | None, bar: float) -> tuple[float, float, float]:
    """(true strength, t on the searched years, t on the unseen ones) of one registered signal. `ideas`: how many the best was
    chosen from, or None for "as often real", with `bar` the least t on all years that chose it."""
    count, real, true = ideas or 1, REAL_IDEAS if ideas else REAL_REGISTERED, None
    while True:
        if true is None or ideas:                                      # else the same signal is drawn again until it passes
            true = np.where(rng.random(count) < real, rng.uniform(*SIZE, count), 0.0)
        own, seen, rest = (true * years + rng.normal(size=count) * math.sqrt(years) for years in (SEARCHED, share * UNSEEN, (1 - share) * UNSEEN))
        best = int(np.argmax(own + seen))
        t, all_seen = own[best] / math.sqrt(SEARCHED), (own + seen)[best] / math.sqrt(SEARCHED + share * UNSEEN)
        if t >= BAR and (ideas or all_seen >= bar):
            return float(true[best]), t, (seen[best] + rest[best]) / math.sqrt(UNSEEN)


def record(rng, share: float, ideas: int | None = None, bar: float = BAR, own: int = 60, web: int = 30) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """(cards, their true strengths, which of them came from the web)."""
    cards, true, from_web = [], [], np.arange(own + web) >= own
    for n, source in enumerate(from_web):
        strength, t, later = picked(rng, share if source else 0.0, ideas and (ideas if source else OUR_IDEAS), bar if source else BAR)
        made = card(n + 1, t, later, symbol=f"F{n}", run=f"run-{n // 2}", **({"idea": {"date": dated(share), "dated": True, "source_years": None}} if source else {}))
        made["measurements"]["usable_bars"], made["unseen"]["measurements"]["usable_bars"] = SEARCHED * YEAR, UNSEEN * YEAR
        made["unseen"].update(first_day=FIRST.isoformat(), last_day=LAST.isoformat())
        cards.append(made)
        true.append(strength)
    return cards, np.array(true), from_web


def expected(cards: list[dict]) -> np.ndarray:
    forecast = Forecast([entry([c]).pair for c in cards])
    return np.array([forecast.strength(i).expected for i in range(len(cards))])


def _with_range(by_record: list[float]) -> tuple[float, float, float]:
    middle, half = float(np.mean(by_record)), 1.645 * float(np.std(by_record, ddof=1)) / math.sqrt(len(by_record))
    return middle, middle - half, middle + half


def compared(records: int, share: float, ideas: int | None = None, bar: float = BAR, seed: int = 0) -> dict:
    """{"with" and "without" the date: {"expected", "came": means of the web's signals, "off": what came less what was expected, and
    "beside ours": what came less what came of our own at the same expected strength, both with a 90% range}}."""
    rng, rows, out = np.random.default_rng(seed), {"with": [], "without": []}, {}
    for r in range(records):
        cards, true, web = record(rng, share, ideas, bar)
        for name, some in (("with", cards), ("without", [{k: v for k, v in c.items() if k != "idea"} for c in cards])):
            rows[name].extend(zip([r] * len(true), expected(some), true, web))
    for name, found in rows.items():
        r, said, true, web = np.array(found, dtype=float).T
        web, order = web > 0, np.argsort(said[web == 0])
        parts = np.array_split(order, 20)                             # our own by expected strength, and what came of them
        ours = np.interp(said, *([own[p].mean() for p in parts] for own in (said[~web], true[~web])))
        each = [web & (r == n) for n in range(records)]
        out[name] = {"expected": float(said[web].mean()), "came": float(true[web].mean()), "off": _with_range([(true - said)[e].mean() for e in each]),
                     "beside ours": _with_range([(true - ours)[e].mean() for e in each])}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    for name, ideas, bar in (("as often real, picked as hard as ours", None, BAR), ("as often real, picked harder", None, HARDER), ("best of 10", 10, BAR), ("best of 93", 93, BAR)):
        print(name)
        for share in (1.0, 0.5, 0.0):
            for name, r in compared(args.records, share, ideas, bar, args.seed).items():
                off, beside = (f"{m:+.3f} ({low:+.3f} to {high:+.3f})" for m, low, high in (r["off"], r["beside ours"]))
                print(f"  {share:4.0%} of the test seen, {name:7} the date: expected {r['expected']:+.3f} came {r['came']:+.3f}, off {off}; beside ours {beside}")


if __name__ == "__main__":
    main()
