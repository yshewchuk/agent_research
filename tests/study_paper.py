"""How long does a paper account take to tell a working strategy from an empty one?

    uv run python tests/study_paper.py [STRATEGIES]

Not a test: it takes about a minute and prints three tables; docs/paper-trading.md gives the first two.
Every strategy is made up here: a daily lead over the fair benchmark with fat tails, quiet and wild
stretches, 8% a year of spread and a known mean. The ratio is that mean over a year, divided by the
spread over a year; the answers depend on the ratio and not on the 8%. The evaluator's gates let a
strategy through on a ratio measured over years, and the true one is usually lower."""
from __future__ import annotations

import math
import sys

import numpy as np

YEAR, SPREAD = 252, 0.08
RATIOS = (0.0, 0.25, 0.5, 1.0, 2.0)
SPANS = {"20 sessions": 20, "60 sessions": 60, "6 months": 126, "1 year": 252, "3 years": 756, "5 years": 1260}
REVIEW = 63                       # sessions between two looks at a strategy


def leads(rng, count: int, days: int) -> np.ndarray:
    """Daily leads with no mean and the stated spread: a row for each strategy."""
    size, sizes = rng.normal(0, 0.55, count), np.empty((count, days))
    for t in range(days):
        size = 0.985 * size + 0.1 * rng.normal(size=count)
        sizes[:, t] = size
    x = np.exp(sizes) * rng.standard_t(5, size=(count, days))
    return x / x.std() * SPREAD / math.sqrt(YEAR)


def table(title: str, head: list[str], rows: list[list[str]]):
    print(f"\n{title}\n")
    print("| " + " | ".join(head) + " |\n|" + " --- |" * len(head))
    for row in rows:
        print("| " + " | ".join(row) + " |")


def main(count: int = 20_000):
    rng = np.random.default_rng(0)
    luck = np.cumsum(leads(rng, count, 5 * YEAR), axis=1)
    session = np.arange(1, 5 * YEAR + 1)
    daily = SPREAD / math.sqrt(YEAR)

    def total(ratio):
        return luck + ratio * SPREAD / YEAR * session

    table("Share of strategies ahead of the fair benchmark", ["True ratio", *SPANS],
          [[f"{r:g}", *(f"{np.mean(total(r)[:, n - 1] > 0):.0%}" for n in SPANS.values())] for r in RATIOS])
    table("Time until a test wrong one time in twenty finds four in five", ["True ratio", "Years"],
          [[f"{r:g}", f"{(2.487 / r) ** 2:.1f}"] for r in RATIOS if r])

    # Retire when, at a quarterly look, the lead is under what a strategy that keeps half of its
    # measured ratio would show all but rarely: z standard deviations below its mean.
    looks = np.arange(REVIEW, 5 * YEAR + 1, REVIEW)
    rows = []
    for measured in (1.0, 2.0):
        for z in (1.645, 2.0):
            limit = measured / 2 * SPREAD / YEAR * looks - z * daily * np.sqrt(looks)
            for true, name in ((measured / 2, "keeps half"), (0.0, "empty"), (-measured / 2, "loses")):
                gone = np.cumsum(total(true)[:, looks - 1] < limit, axis=1) > 0
                rows.append([f"{measured:g}", f"{z:g}", name,
                             *(f"{gone[:, y * YEAR // REVIEW - 1].mean():.0%}" for y in (1, 2, 3, 5))])
    table("Share retired by a quarterly look at the lead", ["Measured ratio", "Limit, standard deviations", "In truth",
                                                          "1 year", "2 years", "3 years", "5 years"], rows)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
