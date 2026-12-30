"""The standard signal measurements: the same set for every signal.

Computed by the engine (never by submitted code) from three series with one value per bar:
the signal, the outcome it is meant to predict, and the baseline predictor for that outcome.
The exact definitions are below and, in words, in docs/measurements.md. All correlations
are Spearman rank correlations: the Pearson correlation of average ranks (ties share the mean
of the ranks they span).

usable bars            bars where the signal and the outcome are both finite; N of them
independent obs.       the outcome windows of those bars that do not overlap: about N / horizon without gaps
rank correlation       between signal and outcome over the usable bars
  90% range            moving-block bootstrap over the usable bars in time order, block length
                       L = max(horizon, 10): draw ceil(N / L) block starts uniformly from
                       0 .. N - L with numpy's default_rng(seed).integers, one row of starts per
                       resample; join the blocks and keep the first N observations; re-rank and
                       correlate. The range is the 5th to 95th percentile (linear interpolation)
                       of the resampled correlations. Not given when N < 2 L.
baseline               on the bars where signal, outcome and baseline are all finite: the
                       baseline's rank correlation with the outcome (and its 90% range), the
                       signal's on the same bars, the difference signal minus baseline, the
                       difference of their absolute values (strength, whatever the sign), and the
                       signal's partial rank correlation with the outcome after removing the
                       baseline (correlation of the residuals of the ranks regressed on the
                       baseline's ranks), with its 90% range by the same moving-block bootstrap
quintiles              usable bars are ranked by signal (average ranks r = 1 .. N); a bar is in
                       quintile min(4, floor(5 (r - 1) / N)); mean outcome per quintile, and the
                       top quintile's mean minus the bottom's
turnover               over bars with a finite signal: one minus the rank correlation between
                       the signal and its value one bar earlier; and the share of consecutive
                       bars on which the signal's quintile (assigned as above, over those bars)
                       changes
stability              rank correlation and partial rank correlation within each period (calendar
                       year, or blocks of 250 bars where days are numbers), for periods with at
                       least 10 usable bars, and how many of those share the sign of the overall
                       correlation (and of the overall partial correlation)
registered signals     rank correlation of the new signal with each registered signal of the
                       same store (over bars where both are finite), listed most similar first
                       by absolute value (the ten most similar when there are more), the most
                       similar one on its own, and the signal's partial rank correlation with the
                       outcome after removing every registered signal that targets the same
                       outcome
coverage               first usable bar, and counts of missing (NaN) and non-finite signal values

On five-minute bars (`sessions` given: each bar's session, and `end_sessions`: the session of the
last bar its outcome reads) the 78 bars of a session move together, so whole sessions are the
unit wherever independence matters:

independent obs.       an upper bound: the number of outcome windows that share no session,
                       taken greedily in time order (the first usable bar, then the first usable
                       bar in a session after the last session of its window, and so on). Never
                       counted from bars
90% range              the block bootstrap above, over the usable SESSIONS in time order, with
                       L = max(10, the longest outcome span in sessions) sessions; each drawn
                       session brings all of its usable bars. The resampled correlation re-ranks
                       the drawn bars (a session drawn twice counts twice) exactly as above.
                       Not given with fewer than 2 L usable sessions
stability              by calendar year, for years with at least 10 usable sessions
everything else        as above, over bars
"""
from __future__ import annotations

import math

import numpy as np

from .sandbox import later

BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 20240229
MIN_BLOCK = 10
MIN_PERIOD_BARS = 10
BARS_PER_BLOCK = 250
MIN_PAIRS = 3
MAX_SIMILAR_LISTED = 10     # registered signals listed with their rank correlation, most similar first


def rank(x: np.ndarray) -> np.ndarray:
    """Average ranks, 1-based: tied values share the mean of the ranks they span."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    new_group = np.concatenate(([True], xs[1:] != xs[:-1]))
    group = np.cumsum(new_group) - 1                    # group number of each sorted element
    starts = np.flatnonzero(new_group)
    ends = np.concatenate((starts[1:], [n]))
    mean_rank = (starts + ends + 1) / 2.0               # mean of ranks starts+1 .. ends
    out = np.empty(n, dtype=np.float64)
    out[order] = mean_rank[group]
    return out


def pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < MIN_PAIRS:
        return None
    dx, dy = x - x.mean(), y - y.mean()
    denom = math.sqrt(float(dx @ dx) * float(dy @ dy))
    if denom == 0.0 or not math.isfinite(denom):
        return None
    return float(max(-1.0, min(1.0, float(dx @ dy) / denom)))


def spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    """Rank correlation of two series without missing values. None if undefined."""
    if len(x) < MIN_PAIRS:
        return None
    return pearson(rank(x), rank(y))


def bootstrap_range(x: np.ndarray, y: np.ndarray, block: int, seed: int = BOOTSTRAP_SEED,
                    samples: int = BOOTSTRAP_SAMPLES) -> list[float] | None:
    """5th and 95th percentile of the rank correlation under a moving-block bootstrap."""
    n = len(x)
    if n < 2 * block or samples < 1:
        return None
    blocks = math.ceil(n / block)
    starts = np.random.default_rng(seed).integers(0, n - block + 1, size=(samples, blocks))
    offsets = np.arange(block)
    values = []
    for row in starts:
        idx = (row[:, None] + offsets[None, :]).ravel()[:n]
        r = spearman(x[idx], y[idx])
        if r is not None:
            values.append(r)
    if not values:
        return None
    lo, hi = np.quantile(np.array(values), [0.05, 0.95])
    return [float(lo), float(hi)]


class _Ranker:
    """The average ranks of one fixed series under any multiset of its elements, given as a count
    per element: what `rank` gives on the resampled series, without sorting again."""

    def __init__(self, x: np.ndarray):
        order = np.argsort(x, kind="mergesort")
        xs = x[order]
        new_group = np.concatenate(([True], xs[1:] != xs[:-1]))
        self.group = np.empty(len(x), dtype=np.int64)
        self.group[order] = np.cumsum(new_group) - 1
        self.groups = int(new_group.sum())

    def ranks(self, weights: np.ndarray) -> np.ndarray:
        size = np.bincount(self.group, weights=weights, minlength=self.groups)
        before = np.cumsum(size) - size
        return (before + (size + 1.0) / 2.0)[self.group]


def _weighted_pearson(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> float | None:
    # plain sums, not matrix products: a product goes to the BLAS library, whose threads
    # contend badly with other work on the machine for so small a sum
    total = w.sum()
    if total < MIN_PAIRS:
        return None
    da, db = a - (w * a).sum() / total, b - (w * b).sum() / total
    wa, wb = w * da, w * db
    denom = math.sqrt(float((wa * da).sum()) * float((wb * db).sum()))
    if denom == 0.0 or not math.isfinite(denom):
        return None
    return float(max(-1.0, min(1.0, float((wa * db).sum()) / denom)))


def session_bootstrap_range(x: np.ndarray, y: np.ndarray, sessions: np.ndarray, block: int,
                            seed: int = BOOTSTRAP_SEED, samples: int = BOOTSTRAP_SAMPLES) -> list[float] | None:
    """5th and 95th percentile of the rank correlation under a moving-block bootstrap of whole
    sessions. `sessions` gives each observation's session, in time order. The S distinct sessions
    are resampled as `bootstrap_range` resamples observations: ceil(S / L) block starts from
    numpy's default_rng(seed).integers(0, S - L + 1), the first S sessions kept; every
    observation of a drawn session comes along, once per draw. The correlation of the resample is
    the Pearson correlation of its average ranks, computed from counts per observation."""
    sessions = np.asarray(sessions)
    if len(x) == 0 or samples < 1:
        return None
    position = np.concatenate(([0], np.cumsum(sessions[1:] != sessions[:-1])))   # 0 .. S-1, in order
    count = int(position[-1]) + 1
    if count < 2 * block:
        return None
    blocks = math.ceil(count / block)
    starts = np.random.default_rng(seed).integers(0, count - block + 1, size=(samples, blocks))
    offsets = np.arange(block)
    rx, ry = _Ranker(x), _Ranker(y)
    values = []
    for row in starts:
        drawn = (row[:, None] + offsets[None, :]).ravel()[:count]
        w = np.bincount(drawn, minlength=count).astype(np.float64)[position]
        r = _weighted_pearson(rx.ranks(w), ry.ranks(w), w)
        if r is not None:
            values.append(r)
    if not values:
        return None
    lo, hi = np.quantile(np.array(values), [0.05, 0.95])
    return [float(lo), float(hi)]


def _weighted_partial_pearson(a: np.ndarray, b: np.ndarray, controls: list[np.ndarray], w: np.ndarray) -> float | None:
    """Weighted Pearson correlation of a and b after removing a linear fit on a constant and the controls: matches
    `partial_spearman` when w holds integer observation counts. The controls are taken out one after another, each
    without what the ones before it say already; one that says nothing new is passed over."""
    total = float(w.sum())
    if total < MIN_PAIRS + 1:
        return None
    ea = a - float((w * a).sum()) / total
    eb = b - float((w * b).sum()) / total
    taken = []
    for c in controls:
        dc = c - float((w * c).sum()) / total
        for before, weighted, size in taken:
            dc = dc - float((weighted * dc).sum()) / size * before
        wc = w * dc
        scc = float((wc * dc).sum())
        if scc > 1e-9 * total:
            ea = ea - float((wc * ea).sum()) / scc * dc
            eb = eb - float((wc * eb).sum()) / scc * dc
            taken.append((dc, wc, scc))
    wa, wb = w * ea, w * eb
    saa, sbb = float((wa * ea).sum()), float((wb * eb).sum())
    if saa < 1e-9 * total or sbb < 1e-9 * total:
        return None
    denom = math.sqrt(saa * sbb)
    if denom == 0.0 or not math.isfinite(denom):
        return None
    return float(max(-1.0, min(1.0, float((wa * eb).sum()) / denom)))


def partial_bootstrap_range(x: np.ndarray, y: np.ndarray, controls: list[np.ndarray], block: int,
                            seed: int = BOOTSTRAP_SEED, samples: int = BOOTSTRAP_SAMPLES,
                            sessions: np.ndarray | None = None) -> list[float] | None:
    """5th and 95th percentile of the partial rank correlation of x and y given the controls under a
    moving-block bootstrap over observations, or over whole sessions when `sessions` is given."""
    n = len(x)
    if n < MIN_PAIRS + 1 or samples < 1:
        return None
    if sessions is None:
        position, count = None, n
    else:
        sessions = np.asarray(sessions)
        position = np.concatenate(([0], np.cumsum(sessions[1:] != sessions[:-1])))
        count = int(position[-1]) + 1
    if count < 2 * block:
        return None
    blocks = math.ceil(count / block)
    starts = np.random.default_rng(seed).integers(0, count - block + 1, size=(samples, blocks))
    offsets = np.arange(block)
    rx, ry, rest = _Ranker(x), _Ranker(y), [_Ranker(c) for c in controls]
    values = []
    for row in starts:
        drawn = (row[:, None] + offsets[None, :]).ravel()[:count]
        counts = np.bincount(drawn, minlength=count).astype(np.float64)
        w = counts if position is None else counts[position]
        r = _weighted_partial_pearson(rx.ranks(w), ry.ranks(w), [c.ranks(w) for c in rest], w)
        if r is not None:
            values.append(r)
    if not values:
        return None
    lo, hi = np.quantile(np.array(values), [0.05, 0.95])
    return [float(lo), float(hi)]


def independent_windows(sessions: np.ndarray, end_sessions: np.ndarray) -> int:
    """How many outcome windows share no session, taken greedily in time order: the first, then
    the first whose session comes after the last session of the one before, and so on."""
    count, i, n = 0, 0, len(sessions)
    while i < n:
        count += 1
        i = int(np.searchsorted(sessions, end_sessions[i], side="right"))
    return count


def windows_apart(bars: np.ndarray, horizon: int) -> float:
    """How many outcome windows that do not overlap the bars at these positions give: their number over the horizon,
    or where there are gaps between them the windows counted as they lie."""
    if not len(bars) or bars[-1] - bars[0] + 1 == len(bars):
        return len(bars) / float(horizon)
    return float(independent_windows(bars, bars + int(horizon) - 1))


def partial_spearman(x: np.ndarray, y: np.ndarray, controls: list[np.ndarray]) -> float | None:
    """Rank correlation of x and y after removing the controls: both are ranked, regressed on
    the controls' ranks (with a constant) by least squares, and the residuals correlated."""
    taken = later.design(len(x), controls)               # shared with `study`
    ex, ey = later.left_over(later.rank(x), taken), later.left_over(later.rank(y), taken)
    return None if ex is None or ey is None else pearson(ex, ey)


def quintile(x: np.ndarray) -> np.ndarray:
    """Quintile 0 (lowest) to 4 (highest) of each value among the values given."""
    n = len(x)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    return np.minimum(4, np.floor(5.0 * (rank(x) - 1.0) / n)).astype(np.int64)


def _sign(v: float | None) -> int:
    return 0 if v is None or v == 0 else (1 if v > 0 else -1)


def period_labels(labels: list, calendar: bool) -> tuple[list[str], str]:
    """The period each bar belongs to, and what a period is."""
    if calendar:
        return [str(lab)[:4] for lab in labels], "calendar year"
    return [f"block {i // BARS_PER_BLOCK + 1}" for i in range(len(labels))], f"{BARS_PER_BLOCK}-bar block"


def shared_bars(mine: np.ndarray, other: np.ndarray) -> dict:
    """How much two signals have in common in time: `mine` and `other` say on which bars (days, for a group) each has a
    value. The shares are of each one's own bars: a correlation on a small share of either says little about the rest."""
    both, own, its = (int(m.sum()) for m in (mine & other, mine, other))
    return {"shared_bars": both, "share_of_this": round(both / own, 4) if own else None,
            "share_of_other": round(both / its, 4) if its else None}


COMPARED = ("signal_id", "title", "rank_correlation", "shared_bars", "share_of_this", "share_of_other")


def leading(each: list[dict], fields: tuple[str, ...] = COMPARED, same_outcome: bool = False) -> dict | None:
    """The first of the compared signals, most similar first, that has a correlation; or of those with the same outcome."""
    for e in each:
        if e["rank_correlation"] is not None and (e["same_outcome"] or not same_outcome):
            return {k: e[k] for k in fields}
    return None


def against_registered(signal: np.ndarray, outcome: np.ndarray, registered: list[dict]) -> dict:
    """The `registered` block of measure_signal: the signal beside each of these registered signals."""
    finite_signal = np.isfinite(signal)
    each, controls, control_ids = [], [], []
    for other in registered:
        values = np.asarray(other["values"], dtype=np.float64)
        both = finite_signal & np.isfinite(values)
        each.append({"signal_id": other["signal_id"], "title": other.get("title"),
                     "rank_correlation": spearman(signal[both], values[both]),
                     **shared_bars(finite_signal, np.isfinite(values)),
                     "same_outcome": bool(other.get("same_outcome"))})
        if other.get("same_outcome"):
            controls.append(values)
            control_ids.append(other["signal_id"])
    # most similar first, by absolute value; those with no correlation to speak of come last.
    # The sort keeps the given order among equals, so the first of two equally similar leads.
    each.sort(key=lambda e: (e["rank_correlation"] is None, -abs(e["rank_correlation"] or 0.0)))
    partial = bars = None
    if controls:
        every = finite_signal & np.isfinite(outcome)
        for c in controls:
            every &= np.isfinite(c)
        partial, bars = partial_spearman(signal[every], outcome[every], [c[every] for c in controls]), int(every.sum())
    return {"compared": len(registered), "most_similar": leading(each), "closest_same_outcome": leading(each, same_outcome=True),
            "rank_correlations": each[:MAX_SIMILAR_LISTED], "same_outcome_signals": control_ids,
            "partial_rank_correlation": partial, "partial_usable_bars": bars}


def measure_signal(signal: np.ndarray, outcome: np.ndarray, baseline: np.ndarray, labels: list, calendar: bool,
                   horizon: int, registered: list[dict] | None = None, seed: int = BOOTSTRAP_SEED,
                   samples: int = BOOTSTRAP_SAMPLES, sessions: np.ndarray | None = None,
                   end_sessions: np.ndarray | None = None) -> dict:
    """All standard measurements.

    signal, outcome, baseline: one value per bar. labels: the bars' day labels ('YYYY-MM-DD' or
    numbers). registered: [{"signal_id", "title", "values", "same_outcome"}] for registered
    signals of the same store, their values recomputed on the same bars.

    sessions, end_sessions (five-minute bars only): per bar, the ordinal of its session and of the
    session of the last bar its outcome reads (see the module text).
    """
    if sessions is not None:
        return _measure_intraday(signal, outcome, baseline, labels, calendar, horizon, registered, seed, samples,
                                 np.asarray(sessions, dtype=np.int64), np.asarray(end_sessions, dtype=np.int64))
    signal = np.asarray(signal, dtype=np.float64)
    outcome = np.asarray(outcome, dtype=np.float64)
    baseline = np.asarray(baseline, dtype=np.float64)
    n = len(signal)
    if not (len(outcome) == len(baseline) == len(labels) == n):
        raise ValueError("signal, outcome, baseline and labels must have one entry per bar")
    block = max(int(horizon), MIN_BLOCK)
    finite_signal = np.isfinite(signal)
    usable = finite_signal & np.isfinite(outcome)
    count = int(usable.sum())
    x, y = signal[usable], outcome[usable]
    rho = spearman(x, y)

    # baseline, on the bars where all three exist
    common = usable & np.isfinite(baseline)
    xs, ys, bs = signal[common], outcome[common], baseline[common]
    base_rho, same_rho = spearman(bs, ys), spearman(xs, ys)
    partial_rho = partial_spearman(xs, ys, [bs])
    base = {
        "usable_bars": int(common.sum()),
        "rank_correlation": base_rho,
        "rank_correlation_range_90": bootstrap_range(bs, ys, block, seed, samples),
        "signal_rank_correlation": same_rho,
        "difference": None if base_rho is None or same_rho is None else same_rho - base_rho,
        # strength whatever the sign: a signal at -0.10 beats a baseline at +0.04 by 0.06
        "abs_difference": None if base_rho is None or same_rho is None else abs(same_rho) - abs(base_rho),
        "partial_rank_correlation": partial_rho,
        "partial_rank_correlation_range_90": partial_bootstrap_range(xs, ys, [bs], block, seed, samples),
    }

    # quintiles of the signal over the usable bars
    q = quintile(x)
    means = [float(y[q == k].mean()) if (q == k).any() else None for k in range(5)]
    quintiles = {
        "mean_outcome": means,
        "counts": [int((q == k).sum()) for k in range(5)],
        "top_minus_bottom": None if means[4] is None or means[0] is None else means[4] - means[0],
    }

    # turnover, over bars with a finite signal
    pairs = finite_signal[1:] & finite_signal[:-1]
    auto = spearman(signal[1:][pairs], signal[:-1][pairs])
    q_all = np.full(n, -1, dtype=np.int64)
    q_all[finite_signal] = quintile(signal[finite_signal])
    changes = (q_all[1:] != q_all[:-1])[pairs]
    turnover = {
        "rank_autocorrelation_lag1": auto,
        "turnover": None if auto is None else 1.0 - auto,
        "quintile_change_share": float(changes.mean()) if len(changes) else None,
    }

    # stability by period
    periods, kind = period_labels(labels, calendar)
    rows, seen = [], []
    for p in periods:
        if p not in seen:
            seen.append(p)
    period_of = np.array(periods, dtype=object)
    for p in seen:
        inside = usable & (period_of == p)
        inside_common = common & (period_of == p)
        k, kc = int(inside.sum()), int(inside_common.sum())
        rows.append({"period": p, "usable_bars": k,
                     "rank_correlation": spearman(signal[inside], outcome[inside]) if k >= MIN_PERIOD_BARS else None,
                     "partial_rank_correlation": (partial_spearman(signal[inside_common], outcome[inside_common],
                                                                   [baseline[inside_common]])
                                                  if kc >= MIN_PERIOD_BARS else None)})
    measured = [r for r in rows if r["rank_correlation"] is not None]
    partial_measured = [r for r in rows if r["partial_rank_correlation"] is not None]
    stability = {
        "period": kind, "periods": rows, "periods_measured": len(measured),
        "periods_same_sign": sum(1 for r in measured if _sign(rho) != 0 and _sign(r["rank_correlation"]) == _sign(rho)),
        "partial_periods_measured": len(partial_measured),
        "partial_periods_same_sign": sum(1 for r in partial_measured
                                         if _sign(partial_rho) != 0 and _sign(r["partial_rank_correlation"]) == _sign(partial_rho)),
    }

    first = int(np.flatnonzero(usable)[0]) if count else None
    return {
        "bars": n,
        "usable_bars": count,
        "independent_observations": windows_apart(np.flatnonzero(usable), horizon),
        "rank_correlation": rho,
        "rank_correlation_range_90": bootstrap_range(x, y, block, seed, samples),
        "bootstrap": {"samples": int(samples), "block_length": block},
        "baseline": base,
        "quintiles": quintiles,
        "turnover": turnover,
        "stability": stability,
        "registered": against_registered(signal, outcome, registered or []),
        "coverage": {
            "first_usable_bar": None if first is None else labels[first],
            "signal_missing": int(np.isnan(signal).sum()),
            "signal_non_finite": int(np.isinf(signal).sum()),
            "outcome_missing": int((~np.isfinite(outcome)).sum()),
        },
    }


def _measure_intraday(signal, outcome, baseline, labels, calendar, horizon, registered, seed, samples,
                      sessions, end_sessions) -> dict:
    """measure_signal on five-minute bars: the bar-level measurements as they are, and whole
    sessions in place of bars for the range, the independent count and the stability periods."""
    out = measure_signal(signal, outcome, baseline, labels, calendar, horizon or 1, registered, seed, 0)
    signal = np.asarray(signal, dtype=np.float64)
    outcome = np.asarray(outcome, dtype=np.float64)
    baseline = np.asarray(baseline, dtype=np.float64)
    usable = np.isfinite(signal) & np.isfinite(outcome)
    spans = (end_sessions - sessions + 1)[usable]
    block = max(MIN_BLOCK, int(spans.max()) if len(spans) else 1)
    out["usable_sessions"] = len(np.unique(sessions[usable]))
    out["independent_observations"] = independent_windows(sessions[usable], end_sessions[usable])
    out["independent_observations_rule"] = ("an upper bound: outcome windows that share no session, counted in "
                                            "time order")
    out["rank_correlation_range_90"] = session_bootstrap_range(signal[usable], outcome[usable], sessions[usable],
                                                               block, seed, samples)
    out["bootstrap"] = {"samples": int(samples), "block_length": block, "block_unit": "sessions"}
    common = usable & np.isfinite(baseline)
    out["baseline"]["rank_correlation_range_90"] = session_bootstrap_range(
        baseline[common], outcome[common], sessions[common], block, seed, samples)
    out["baseline"]["partial_rank_correlation_range_90"] = partial_bootstrap_range(
        signal[common], outcome[common], [baseline[common]], block, seed, samples, sessions=sessions[common])
    out["baseline"]["usable_sessions"] = len(np.unique(sessions[common]))
    rho = out["rank_correlation"]
    partial_rho = out["baseline"]["partial_rank_correlation"]
    periods, kind = period_labels(labels, calendar)
    period_of = np.array(periods, dtype=object)
    rows = []
    for p in dict.fromkeys(periods):
        inside = usable & (period_of == p)
        inside_common = common & (period_of == p)
        k, days = int(inside.sum()), len(np.unique(sessions[inside]))
        common_days = len(np.unique(sessions[inside_common]))
        rows.append({"period": p, "usable_bars": k, "usable_sessions": days,
                     "rank_correlation": spearman(signal[inside], outcome[inside]) if days >= MIN_PERIOD_BARS
                     else None,
                     "partial_rank_correlation": (partial_spearman(signal[inside_common], outcome[inside_common],
                                                                   [baseline[inside_common]])
                                                  if common_days >= MIN_PERIOD_BARS else None)})
    measured = [r for r in rows if r["rank_correlation"] is not None]
    partial_measured = [r for r in rows if r["partial_rank_correlation"] is not None]
    out["stability"] = {
        "period": kind, "periods": rows, "periods_measured": len(measured),
        "minimum_sessions": MIN_PERIOD_BARS,
        "periods_same_sign": sum(1 for r in measured if _sign(rho) != 0 and _sign(r["rank_correlation"]) == _sign(rho)),
        "partial_periods_measured": len(partial_measured),
        "partial_periods_same_sign": sum(1 for r in partial_measured
                                         if _sign(partial_rho) != 0 and _sign(r["partial_rank_correlation"]) == _sign(partial_rho)),
    }
    return out


def beyond_periods(rows: list[dict], whole: float | None) -> dict:
    """The periods of a `beyond` block, and how many have a result and the sign of the whole."""
    found = [r["partial_rank_correlation"] for r in rows if r["partial_rank_correlation"] is not None]
    return {"periods": rows, "periods_measured": len(found),
            "periods_same_sign": sum(1 for r in found if _sign(whole) != 0 and _sign(r) == _sign(whole))}


def measure_beyond(signal: np.ndarray, outcome: np.ndarray, controls: list[np.ndarray], labels: list, calendar: bool,
                   horizon: int | None, seed: int = BOOTSTRAP_SEED, samples: int = BOOTSTRAP_SAMPLES,
                   sessions: np.ndarray | None = None, end_sessions: np.ndarray | None = None) -> dict:
    """What `baseline.partial_rank_correlation` is for the baseline alone, for all these controls together, on the
    bars where everything has a value; period by period too. `sessions`, `end_sessions` as in measure_signal."""
    usable = np.isfinite(signal) & np.isfinite(outcome) & np.all([np.isfinite(c) for c in controls], axis=0)
    where = np.flatnonzero(usable)

    def partial(bars: np.ndarray) -> float | None:
        return partial_spearman(signal[bars], outcome[bars], [c[bars] for c in controls])

    if sessions is None:
        unit, block, units = np.arange(len(signal)), max(int(horizon), MIN_BLOCK), {}
        windows = windows_apart(where, horizon)
    else:
        unit, spans = sessions, (end_sessions - sessions + 1)[usable]
        block = max(MIN_BLOCK, int(spans.max()) if len(spans) else 1)
        units = {"usable_sessions": len(np.unique(sessions[usable]))}
        windows = independent_windows(sessions[usable], end_sessions[usable])
    rho = partial(where)
    periods = np.array(period_labels(labels, calendar)[0], dtype=object)[where]
    rows = []
    for p in dict.fromkeys(periods):
        bars = where[periods == p]
        rows.append({"period": p, "usable_bars": len(bars),
                     "partial_rank_correlation": partial(bars) if len(np.unique(unit[bars])) >= MIN_PERIOD_BARS else None})
    return {"usable_bars": len(where), **units, "independent_observations": windows, "partial_rank_correlation": rho,
            "partial_rank_correlation_range_90": partial_bootstrap_range(
                signal[where], outcome[where], [c[where] for c in controls], block, seed, samples,
                sessions=None if sessions is None else sessions[where]),
            **beyond_periods(rows, rho)}
