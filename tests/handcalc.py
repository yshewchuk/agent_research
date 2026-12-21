"""The standard signal measurements worked out the long way.

Plain Python loops over lists, written from the definitions in docs/measurements.md and not
from engine/measure.py. numpy is used only for the documented random draws of the bootstrap.
"""
from __future__ import annotations

import math

import numpy as np


def finite(v) -> bool:
    return not (math.isnan(v) or math.isinf(v))


def ranks(values: list[float]) -> list[float]:
    """Average ranks by counting: values below, plus half of the ties including itself."""
    out = []
    for v in values:
        below = sum(1 for w in values if w < v)
        equal = sum(1 for w in values if w == v)
        out.append(below + (equal + 1) / 2)
    return out


def correlation(a: list[float], b: list[float]):
    n = len(a)
    if n < 3:
        return None
    ma, mb = sum(a) / n, sum(b) / n
    saa = sum((x - ma) ** 2 for x in a)
    sbb = sum((y - mb) ** 2 for y in b)
    sab = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    if saa == 0 or sbb == 0:
        return None
    return sab / math.sqrt(saa * sbb)


def rank_correlation(a: list[float], b: list[float]):
    return correlation(ranks(a), ranks(b)) if len(a) >= 3 else None


def percentile(ordered: list[float], p: float) -> float:
    pos = p * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (pos - lo) * (ordered[hi] - ordered[lo])


def bootstrap(a: list[float], b: list[float], block: int, seed: int, samples: int):
    n = len(a)
    if n < 2 * block:
        return None
    blocks = math.ceil(n / block)
    starts = np.random.default_rng(seed).integers(0, n - block + 1, size=(samples, blocks))
    found = []
    for row in starts:
        idx: list[int] = []
        for s in row:
            idx.extend(range(int(s), int(s) + block))
        idx = idx[:n]
        r = rank_correlation([a[i] for i in idx], [b[i] for i in idx])
        if r is not None:
            found.append(r)
    found.sort()
    return [percentile(found, 0.05), percentile(found, 0.95)]


def partial(r_xy: float, r_xz: float, r_yz: float) -> float:
    """First-order partial correlation of x and y given z."""
    return (r_xy - r_xz * r_yz) / math.sqrt((1 - r_xz ** 2) * (1 - r_yz ** 2))


def quintiles(values: list[float]) -> list[int]:
    n = len(values)
    return [min(4, math.floor(5 * (r - 1) / n)) for r in ranks(values)]


def expected_measurements(signal, outcome, baseline, labels, calendar: bool, horizon: int, seed: int,
                          samples: int) -> dict:
    """Everything `test_signal` reports for a signal with no registered signals to compare with."""
    signal, outcome, baseline = [float(v) for v in signal], [float(v) for v in outcome], [float(v) for v in baseline]
    n = len(signal)
    block = max(horizon, 10)
    usable = [i for i in range(n) if finite(signal[i]) and finite(outcome[i])]
    x, y = [signal[i] for i in usable], [outcome[i] for i in usable]
    rho = rank_correlation(x, y)

    common = [i for i in usable if finite(baseline[i])]
    xs, ys, bs = [signal[i] for i in common], [outcome[i] for i in common], [baseline[i] for i in common]
    r_by, r_xy, r_xb = rank_correlation(bs, ys), rank_correlation(xs, ys), rank_correlation(xs, bs)

    q = quintiles(x)
    means, counts = [], []
    for k in range(5):
        members = [y[j] for j in range(len(x)) if q[j] == k]
        counts.append(len(members))
        means.append(sum(members) / len(members) if members else None)

    with_signal = [i for i in range(n) if finite(signal[i])]
    q_all = dict(zip(with_signal, quintiles([signal[i] for i in with_signal])))
    pairs = [i for i in range(1, n) if finite(signal[i]) and finite(signal[i - 1])]
    auto = rank_correlation([signal[i] for i in pairs], [signal[i - 1] for i in pairs])
    changed = sum(1 for i in pairs if q_all[i] != q_all[i - 1]) / len(pairs)

    period = [str(lab)[:4] for lab in labels] if calendar else [f"block {i // 250 + 1}" for i in range(n)]
    rows = []
    for p in dict.fromkeys(period):
        inside = [i for i in usable if period[i] == p]
        r = rank_correlation([signal[i] for i in inside], [outcome[i] for i in inside]) if len(inside) >= 10 else None
        rows.append({"period": p, "usable_bars": len(inside), "rank_correlation": r})
    measured = [r["rank_correlation"] for r in rows if r["rank_correlation"] is not None]

    return {
        "bars": n,
        "usable_bars": len(usable),
        "independent_observations": len(usable) / horizon,
        "rank_correlation": rho,
        "rank_correlation_range_90": bootstrap(x, y, block, seed, samples),
        "bootstrap": {"samples": samples, "block_length": block},
        "baseline": {
            "usable_bars": len(common),
            "rank_correlation": r_by,
            "rank_correlation_range_90": bootstrap(bs, ys, block, seed, samples),
            "signal_rank_correlation": r_xy,
            "difference": r_xy - r_by,
            "abs_difference": abs(r_xy) - abs(r_by),
            "partial_rank_correlation": partial(r_xy, r_xb, r_by),
        },
        "quintiles": {"mean_outcome": means, "counts": counts, "top_minus_bottom": means[4] - means[0]},
        "turnover": {"rank_autocorrelation_lag1": auto, "turnover": 1 - auto, "quintile_change_share": changed},
        "stability": {
            "period": "calendar year" if calendar else "250-bar block",
            "periods": rows,
            "periods_measured": len(measured),
            "periods_same_sign": sum(1 for r in measured if (r > 0) == (rho > 0) and r != 0),
        },
        "registered": {"compared": 0, "most_similar": None, "rank_correlations": [], "same_outcome_signals": [],
                       "partial_rank_correlation": None},
        "coverage": {
            "first_usable_bar": labels[usable[0]],
            "signal_missing": sum(1 for v in signal if math.isnan(v)),
            "signal_non_finite": sum(1 for v in signal if math.isinf(v)),
            "outcome_missing": sum(1 for v in outcome if not finite(v)),
        },
    }


def assert_same(got, want, path="measurements", rel=1e-9):
    """Compare two nested results: same keys, same shapes, numbers within a relative tolerance."""
    if isinstance(want, dict):
        assert isinstance(got, dict) and sorted(got) == sorted(want), f"{path}: keys {sorted(got)} != {sorted(want)}"
        for k in want:
            assert_same(got[k], want[k], f"{path}.{k}", rel)
    elif isinstance(want, list):
        assert isinstance(got, list) and len(got) == len(want), f"{path}: length"
        for i, (g, w) in enumerate(zip(got, want)):
            assert_same(g, w, f"{path}[{i}]", rel)
    elif isinstance(want, float):
        assert isinstance(got, (int, float)) and abs(got - want) <= rel * max(1.0, abs(want)), f"{path}: {got} != {want}"
    else:
        assert got == want, f"{path}: {got!r} != {want!r}"
