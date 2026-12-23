"""The look-ahead test for signals.

The signal function is run on the full (capped) data, then again in fresh processes:

- once more on the full data, where every bar including the last must come out the same (a
  function that does not give the same answer twice is rejected), and
- on data cut off at several bars, where the outputs for all bars up to and including the
  cut-off must equal the full run's outputs for those bars. If they differ, the value for a
  past bar depended on later bars.

The truncation is real: each truncated process is given only truncated files, so there is no
later data in it to find.

Cut-offs are spread over the whole history, one drawn at random inside each band of the share
of bars kept, plus the second-to-last bar:

- for `test_signal`, five bands: 10-25%, 25-45%, 45-65%, 65-85% and 85-98% (another number of
  bands, if configured, divides 10-98% equally);
- when `register_signal` accepts a trial, the test is repeated with a denser set: sixteen
  equal bands between 5% and 99%.

They come from a seed drawn fresh for every call. The seed is recorded in the trial log and
never shown to the caller, so code cannot be written around the cut-offs.

What this test is, and is not. It is a screen. Look-ahead that touches every bar is caught
with certainty: next-bar values, whole-sample statistics, parameters fitted on a leading
window. So is look-ahead over a stretch of bars that covers a whole band, because that band's
cut-off must then fall inside the stretch; give or take a bar, any stretch as long as two
neighbouring bands together covers one (40% of the history in `test_signal`, about 12% at
registration). Look-ahead confined to a shorter stretch is caught only if a cut-off happens to
fall inside it, even when the stretch is wider than one band: two neighbouring cut-offs can
lie almost two bands apart. Look-ahead confined to the bars before the first band (the first
10% of the history, 5% at registration) is not seen at all. Closing that would take one run
per bar; the bar-by-bar strategy simulation is the check that cannot be fooled this way.

On five-minute bars the same cut-offs are drawn over bars and then made into two kinds
(`session_cutoffs`): every other one ends the history inside a session, so code that reads a
later bar of the same day is caught, and the rest end it exactly at a session's close, so code
that reads the next session (its open, the overnight gap) at the close is caught. Both kinds
are in every test. The shortened history's schedule ends at the cut too.
"""
from __future__ import annotations

import math
import secrets
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .runner import JobData, JobResult, Runner

# share of the bars kept, band by band, for test_signal
TEST_BANDS = (0.10, 0.25, 0.45, 0.65, 0.85, 0.98)
TEST_RANGE = (0.10, 0.98)                 # divided equally when another number of bands is configured
REGISTRATION_RANGE = (0.05, 0.99)         # divided equally into the bands used at registration
DEFAULT_BANDS = len(TEST_BANDS) - 1       # 5
DEFAULT_REGISTRATION_BANDS = 16
RELATIVE_TOLERANCE = 1e-9
MIN_BARS = 2                              # one bar can be withheld from two; fewer leaves nothing to test
MAX_PARALLEL = DEFAULT_BANDS + 2          # the widest test_signal runs: its cut-offs and the repeat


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


def equal_bands(count: int, low: float, high: float) -> tuple[float, ...]:
    """Edges of `count` equal bands of the share of bars kept, from `low` to `high`."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("the number of bands must be a whole number of at least 1")
    return tuple(low + (high - low) * i / count for i in range(count + 1))


def test_bands(count: int = DEFAULT_BANDS) -> tuple[float, ...]:
    """Band edges for test_signal: the five standard bands, or 10-98% divided equally."""
    return TEST_BANDS if count == DEFAULT_BANDS else equal_bands(count, *TEST_RANGE)


def registration_bands(count: int = DEFAULT_REGISTRATION_BANDS) -> tuple[float, ...]:
    """Band edges for the denser test at registration: 5-99% divided equally."""
    return equal_bands(count, *REGISTRATION_RANGE)


test_bands.__test__ = False       # not a pytest test, whatever its name


def choose_cutoffs(bars: int, seed: int, edges: tuple[float, ...] = TEST_BANDS) -> list[int]:
    """Positions (0-based) of the last bar kept in each truncated run, in order: one drawn at
    random inside each band of the share of bars kept, plus the second-to-last bar. A band too
    narrow to hold a whole number of bars is skipped, so short histories simply get fewer runs."""
    if bars < MIN_BARS:
        raise ValueError(f"the look-ahead test needs at least {MIN_BARS} bars")
    rng = np.random.default_rng(seed)
    picks = {bars - 2}
    for low, high in zip(edges[:-1], edges[1:]):
        first = max(math.ceil(low * bars), 1)              # bars kept: at least one,
        last = min(math.floor(high * bars), bars - 1)      # and at least one withheld
        if first <= last:
            picks.add(int(rng.integers(first, last + 1)) - 1)
    return sorted(picks)


def session_cutoffs(cutoffs: list[int], since_open: np.ndarray, to_close: np.ndarray) -> list[int]:
    """On five-minute bars: the drawn cut-offs made into both kinds a session calls for. Taken
    in order, the first, third, ... end the history inside a session (one that falls on a
    session's last bar moves to the bar before it), and the second, fourth, ... end it exactly at
    a session's close (one that falls inside a session moves to the last bar of the session
    before, or of its own session when there is none before). A value that reads a later bar of
    its own day (the day's close, its high, a mean over the whole session) changes at a cut inside
    the session; a value at the close that reads the next session (its open, its gap) changes at
    a cut at the close. The second-to-last bar, which every test keeps, stays inside the last
    session. When one cut-off only was drawn (one band), it is used for both kinds, so that every
    test has both whatever the number of bands."""
    bars = len(to_close)

    def inside(c: int) -> int:
        return c - 1 if c >= 1 and to_close[c] == 0 and to_close[c - 1] > 0 else c

    def at_close(c: int) -> int:
        if to_close[c] == 0:
            return c
        if c - since_open[c] >= 0:
            return int(c - since_open[c])
        if c + to_close[c] <= bars - 2:
            return int(c + to_close[c])
        return c

    drawn = [c for c in sorted(cutoffs) if c != bars - 2]
    out = {c for c in cutoffs if c == bars - 2}
    out.update(inside(c) if i % 2 == 0 else at_close(c) for i, c in enumerate(drawn))
    if len(drawn) == 1:
        out.add(at_close(drawn[0]))
    return sorted(out)


def same_values(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element by element: equal within the relative tolerance, NaN equal to NaN."""
    return np.isclose(a, b, rtol=RELATIVE_TOLERANCE, atol=0.0, equal_nan=True)


def same_bars(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Bar by bar: whether a signal's values are the same. The values of a signal that ranks a
    group have one column per fund, and a bar is the same only when every fund's value is."""
    same = same_values(a, b)
    return same if same.ndim == 1 else same.all(axis=1)


def run_lookahead_test(runner: Runner, code: str, data: JobData, tag: str = "", seed: int | None = None,
                       edges: tuple[float, ...] = TEST_BANDS, cutoffs: list[int] | None = None,
                       group: tuple[str, ...] | None = None) -> LookaheadResult:
    """Run the test. `edges` are the band edges the cut-offs are drawn from; `cutoffs`, if given,
    replaces the draw (positions of the last bar kept), which is how tests make it exact.
    `group`: the funds of a signal that ranks a group; every fund's values are compared."""
    ranked = {"group": group} if group else {}
    seed = secrets.randbits(63) if seed is None else int(seed)
    out = LookaheadResult(passed=False, seed=seed)
    market = data.market()
    bars = len(market)
    try:
        out.cutoffs = choose_cutoffs(bars, seed, edges) if cutoffs is None else sorted({int(c) for c in cutoffs})
        if cutoffs is None and market.clock is not None:
            out.cutoffs = session_cutoffs(out.cutoffs, market.clock["since_open"], market.clock["to_close"])
    except ValueError as e:
        out.error = {"type": "NotEnoughData", "message": str(e), "line": None}
        return out
    if any(not 0 <= c <= bars - 2 for c in out.cutoffs):
        raise ValueError("a cut-off must keep at least one bar and withhold at least one")

    full = runner.run("signal", code, data, tag=tag, **ranked)
    out.full = full
    if not full.ok:
        out.error = full.error
        return out
    reference = full.arrays["signal"]

    def rerun(cut: int | None) -> JobResult:
        """A fresh process: on everything (None), or on the bars up to and including `cut`."""
        subset = data if cut is None else data.truncated(int(market.keys[cut]))
        return runner.run("signal", code, subset, tag=tag, **ranked)

    jobs: list[int | None] = [None] + out.cutoffs
    with ThreadPoolExecutor(max_workers=min(len(jobs), MAX_PARALLEL)) as pool:
        results = list(pool.map(rerun, jobs))

    differing = np.zeros(bars, dtype=bool)
    for cut, res in zip(jobs, results):
        if not res.ok:
            err = dict(res.error or {})
            where = "when run a second time: " if cut is None else "when re-run on shortened history: "
            err["message"] = (where + str(err.get("message", "")))[:300]
            out.error = err
            return out
        kept = bars if cut is None else cut + 1
        differing[:kept] |= ~same_bars(reference[:kept], res.arrays["signal"])
    out.bars_differing = int(differing.sum())
    if out.bars_differing:
        out.message = (
            f"look-ahead or non-determinism detected: the output for {out.bars_differing} bar(s) changed when the "
            "code was run again or later bars were withheld. A value for a bar may depend only on that bar and "
            "earlier ones, and the code must give the same output every time it runs.")
        return out
    out.passed = True
    return out
