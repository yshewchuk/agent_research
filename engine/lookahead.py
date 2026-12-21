"""The look-ahead test for signals.

The signal function is run once on the full (capped) data, then again in fresh processes on
data cut off at several bars. For every cut-off, the outputs for all bars up to and including
it must equal the full run's outputs for those bars. If they differ, the value for a past bar
depended on later bars (or the function does not give the same answer twice), and the signal
is rejected.

The truncation is real: each truncated process is given only truncated files, so there is no
later data in it to find.

Cut-offs: four drawn at random so that between 40% and 98% of the bars are kept, plus the
second-to-last bar. They come from a seed drawn fresh for every call. The seed is recorded in
the trial log and never shown to the caller, so code cannot be written around the cut-offs.
"""
from __future__ import annotations

import math
import secrets
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .runner import JobData, JobResult, Runner

RANDOM_CUTOFFS = 4
KEEP_FROM, KEEP_TO = 0.40, 0.98
RELATIVE_TOLERANCE = 1e-9
MIN_BARS = 10


@dataclass
class LookaheadResult:
    passed: bool
    full: JobResult | None = None          # the full run (arrays and free-form result)
    error: dict | None = None              # a run failed: {"type", "message", "line"}
    message: str | None = None             # why the signal was rejected
    seed: int = 0
    cutoffs: list[int] = field(default_factory=list)   # position of the last bar kept, per run
    bars_differing: int = 0

    def record(self) -> dict:
        """What goes into the trial log (never returned to the caller)."""
        return {"seed": self.seed, "cutoffs": self.cutoffs, "bars_differing": self.bars_differing}


def choose_cutoffs(bars: int, seed: int) -> list[int]:
    """Positions (0-based) of the last bar kept in each truncated run, in order."""
    if bars < MIN_BARS:
        raise ValueError(f"the look-ahead test needs at least {MIN_BARS} bars")
    low = max(math.ceil(KEEP_FROM * bars), 1) - 1      # keep at least 40% of the bars
    high = min(math.floor(KEEP_TO * bars), bars - 1) - 1   # keep at most 98%
    high = max(high, low)
    rng = np.random.default_rng(seed)
    count = min(RANDOM_CUTOFFS, high - low + 1)
    picks = rng.choice(np.arange(low, high + 1), size=count, replace=False)
    return sorted({int(p) for p in picks} | {bars - 2})


def same_values(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element by element: equal within the relative tolerance, NaN equal to NaN."""
    return np.isclose(a, b, rtol=RELATIVE_TOLERANCE, atol=0.0, equal_nan=True)


def run_lookahead_test(runner: Runner, code: str, data: JobData, tag: str = "",
                       seed: int | None = None) -> LookaheadResult:
    seed = secrets.randbits(63) if seed is None else int(seed)
    out = LookaheadResult(passed=False, seed=seed)
    market = data.market()
    bars = len(market)
    try:
        out.cutoffs = choose_cutoffs(bars, seed)
    except ValueError as e:
        out.error = {"type": "NotEnoughData", "message": str(e), "line": None}
        return out

    full = runner.run("signal", code, data, tag=tag)
    out.full = full
    if not full.ok:
        out.error = full.error
        return out
    reference = full.arrays["signal"]

    def truncated_run(cut: int) -> JobResult:
        return runner.run("signal", code, data.truncated(int(market.keys[cut])), tag=tag)

    with ThreadPoolExecutor(max_workers=len(out.cutoffs)) as pool:
        results = list(pool.map(truncated_run, out.cutoffs))

    differing = np.zeros(bars, dtype=bool)
    for cut, res in zip(out.cutoffs, results):
        if not res.ok:
            err = dict(res.error or {})
            err["message"] = ("when re-run on shortened history: " + str(err.get("message", "")))[:300]
            out.error = err
            return out
        differing[: cut + 1] |= ~same_values(reference[: cut + 1], res.arrays["signal"])
    out.bars_differing = int(differing.sum())
    if out.bars_differing:
        out.message = (
            f"look-ahead or non-determinism detected: the output for {out.bars_differing} bar(s) changed when "
            "later bars were withheld. A value for a bar may depend only on that bar and earlier ones, and the "
            "code must give the same output every time it runs.")
        return out
    out.passed = True
    return out
