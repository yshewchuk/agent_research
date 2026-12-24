"""Signals that rank a group of funds: how one is measured.

The outcome names the funds (engine/outcomes.py, GroupSpec) and the signal gives one value per
fund per day. Everything here works on arrays with one row per bar and one column per fund, in
the spec's order. In words, in docs/measurements.md, "Groups of funds".

A day's result is the Spearman rank correlation, across the funds that have both a value and an
outcome that day, between the values and the outcomes. A day counts when at least MIN_FUNDS
funds have both and neither side is the same for all of them; its result is one observation,
however many funds are behind it. The signal's result is the mean over the days that count.

The 90% range resamples days, never funds: a day brings all of its funds with it, so whatever
the funds have in common stays in every resample. See `date_range`.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from .measure import (BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, MAX_SIMILAR_LISTED, MIN_BLOCK, MIN_PAIRS, MIN_PERIOD_BARS,
                      _sign, overlap_kept, period_labels)
from .outcomes import MIN_GROUP, GroupSpec, forward_return
from .sandbox import later

# funds that must have a value and an outcome for a day to count: the smallest group with one
# fund missing, or left out
MIN_FUNDS = MIN_GROUP - 1
POSITIONS = 10        # places in a baseline's daily ranking that `remainder` tells apart
MEASURED = ("Each day the funds are ranked by the signal's value and by their later return, and the two orders are "
            "compared by rank correlation. rank_correlation is the mean over the days. A day is one observation, "
            "however many funds are ranked: the range resamples whole days.")


# ---------- the values as other code reads them ----------
#
# Outside the measurements a group signal's values are {fund: one value per bar}, where any other
# signal's are one array. Submitted code reads one fund at a time, under the name
# "sig-0001:AAA", so what reaches the sandbox is one value per bar for every signal.

def by_fund(values: np.ndarray, group: tuple[str, ...] | None):
    """A signal's values as strategies, explore and chart are given them."""
    return {fund: values[:, i] for i, fund in enumerate(group)} if group else values


def table(values) -> np.ndarray:
    """The values in one array: a column per fund for a group."""
    return np.column_stack(list(values.values())) if isinstance(values, Mapping) else np.asarray(values, dtype=float)


def columns(signals: Mapping | None) -> dict[str, np.ndarray]:
    """{name submitted code reads: one value per bar}: a group signal gives one for each fund."""
    out = {}
    for sid, values in (signals or {}).items():
        if isinstance(values, Mapping):
            out.update({f"{sid}:{fund}": v for fund, v in values.items()})
        else:
            out[sid] = values
    return out


def first_day(values) -> int | None:
    """The first bar on which a signal says something: for a group, one with enough funds to rank."""
    has = np.isfinite(table(values))
    found = np.flatnonzero(has if has.ndim == 1 else has.sum(axis=1) >= MIN_FUNDS)
    return int(found[0]) if len(found) else None


# ---------- one day's ranking ----------

def centred_ranks(x: np.ndarray, use: np.ndarray) -> np.ndarray:
    """Each row's average ranks among the entries in `use`, less their mean; 0 elsewhere."""
    x = np.where(use, x, np.nan)
    below = (x[:, None, :] < x[:, :, None]).sum(axis=2)
    tied = (x[:, None, :] == x[:, :, None]).sum(axis=2)
    middle = (use.sum(axis=1, keepdims=True) + 1) / 2.0
    return np.where(use, below + (tied + 1) / 2.0 - middle, 0.0)


def daily_terms(x: np.ndarray, y: np.ndarray, least: int = MIN_FUNDS) -> tuple[np.ndarray, np.ndarray]:
    """(terms, counts): `counts` says which days count, and each such day's row of `terms` adds
    up to its rank correlation, a term being what one fund contributes to it."""
    use = np.isfinite(x) & np.isfinite(y)
    a, b = centred_ranks(x, use), centred_ranks(y, use)
    size = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    counts = (use.sum(axis=1) >= least) & (size > 0)
    return np.where(counts[:, None], a * b / np.where(size > 0, size, 1.0)[:, None], 0.0), counts


def daily_correlations(x: np.ndarray, y: np.ndarray, least: int = MIN_FUNDS) -> np.ndarray:
    """The rank correlation of each day that counts, in time order."""
    terms, counts = daily_terms(x, y, least)
    return terms[counts].sum(axis=1)


def usable_days(values: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    """Positions of the days that count."""
    return np.flatnonzero(daily_terms(values, outcomes)[1])


# ---------- the mean over days, and its range ----------

def _mean(daily: np.ndarray) -> float | None:
    return float(daily.mean()) if len(daily) else None


def widening(days: int, horizon: int, block: int) -> float:
    """How much further from the result the resampled means are placed. Resampling blocks gives
    too narrow a range when outcomes overlap, because a block cuts the overlap at its ends, and
    when there are few blocks. With N days, horizon h and block length L the factor is

        sqrt( 1 / (1 - (h^2 - 1) / (3 h L)) * N / (N - L) ) * (1 + 0.93 / (N / L - 1))

    The first part is exact for a ranking that stays the same while its outcomes overlap, the
    second is the usual one for a variance about an estimated mean, and the third is the 95th
    percentile of Student's t over that of the normal distribution, to first order. At a horizon of 1
    with 500 days it is about 1.03; at 20, about 1.24. Without it chance alone confirmed 8 to 10%
    of slow rankings at a horizon of 20."""
    return math.sqrt(1.0 / overlap_kept(horizon, block) * days / (days - block)) * (1.0 + 0.93 / (days / block - 1.0))


def date_range(daily: np.ndarray, horizon: int, seed: int = BOOTSTRAP_SEED,
               samples: int = BOOTSTRAP_SAMPLES) -> list[float] | None:
    """The 90% range of the mean over days: a moving-block bootstrap over the days that count,
    in time order, with blocks of L = max(2 x horizon, 10) days. As in measure.bootstrap_range,
    ceil(N / L) block starts are drawn uniformly from 0 .. N - L, the blocks joined and the
    first N days kept. The range is the 5th to the 95th percentile of the resampled means, each
    placed `widening` times as far from the result. Not given when N < 2 L."""
    n, block = len(daily), max(2 * int(horizon), MIN_BLOCK)
    if n < 2 * block or samples < 1:
        return None
    blocks = math.ceil(n / block)
    starts = np.random.default_rng(seed).integers(0, n - block + 1, size=(samples, blocks))
    ends = starts + block
    ends[:, -1] -= blocks * block - n                       # the last block is cut to keep n days
    total = np.concatenate(([0.0], np.cumsum(daily)))
    mean = float(daily.mean())
    spread = widening(n, int(horizon), block) * ((total[ends] - total[starts]).sum(axis=1) / n - mean)
    low, high = np.quantile(spread, [0.05, 0.95])
    return [min(1.0, max(-1.0, mean + float(end))) for end in (low, high)]


# ---------- what is left once other rankings are removed ----------

def _unit_ranks(x: np.ndarray, use: np.ndarray) -> np.ndarray:
    ranks = centred_ranks(x, use)
    size = np.sqrt((ranks * ranks).sum(axis=1, keepdims=True))
    return ranks / np.where(size > 0, size, 1.0)


def remainder(x: np.ndarray, y: np.ndarray, controls: list[np.ndarray]) -> np.ndarray | None:
    """One value per day whose mean is the partial rank correlation of x and y across the funds
    once the controls' rankings are removed; None when nothing of x or y is left, or no day
    counts.

    A control is removed by place: the average rank (of x, and of y) of the funds that hold each
    place in the control's daily ranking is taken out, over all days at once, for all controls
    together. A straight line through the places would not do: when one fund is far riskier than
    the rest, which are alike, a signal that only puts it first would seem to add to a ranking
    by risk. A group of up to POSITIONS funds has a place for each; a larger one shares them."""
    use = np.isfinite(x) & np.isfinite(y)
    for c in controls:
        use &= np.isfinite(c)
    use &= use.sum(axis=1, keepdims=True) >= MIN_FUNDS
    a, b = _unit_ranks(x, use), _unit_ranks(y, use)
    counts = (a != 0).any(axis=1) & (b != 0).any(axis=1)
    use &= counts[:, None]
    if not counts.any():
        return None
    held = use.sum(axis=1, keepdims=True)
    design = []
    for c in controls:
        share = (centred_ranks(c, use) + held / 2.0) / np.maximum(held, 1)          # (rank - 1/2) / funds
        place = np.minimum(np.floor(POSITIONS * share + 1e-9), POSITIONS - 1)[use]
        design.append((place[:, None] == np.arange(POSITIONS)).astype(np.float64))
    columns = np.hstack(design)
    both = np.column_stack([a[use], b[use]])
    left = both - columns @ np.linalg.lstsq(columns, both, rcond=None)[0]
    days = int(counts.sum())
    power = (left * left).sum(axis=0)
    if power.min() < 1e-9 * days:
        return None
    each = np.zeros(use.shape)
    each[use] = left[:, 0] * left[:, 1]
    return each[counts].sum(axis=1) * days / math.sqrt(float(power[0] * power[1]))


# ---------- on a market ----------

def group_outcomes(market, spec: GroupSpec) -> np.ndarray:
    return np.column_stack([forward_return(market.column(s, "open"), spec.horizon) for s in spec.symbols])


def group_baselines(market, spec: GroupSpec) -> dict[str, np.ndarray]:
    return later.group_baselines(market, len(market), spec.symbols, spec.horizon)


def mirrored(spec: GroupSpec, inverse_of: dict[str, str]) -> list[tuple[str, str]]:
    """Pairs of the group in which one fund is the inverse of the other. `inverse_of` maps an
    inverse fund to the fund it mirrors, in the store's own names."""
    return [(i, f) for i, f in sorted(inverse_of.items()) if i in spec.symbols and f in spec.symbols]


# ---------- against other group signals ----------

def similarity(values: np.ndarray, funds: tuple[str, ...], other: np.ndarray,
               other_funds: tuple[str, ...]) -> tuple[int, float | None]:
    """(funds in common, mean daily rank correlation of the two signals across them).

    Two groups are compared when they share at least half of the smaller one; otherwise there is
    no correlation. The same formula on a group with a fund added or dropped is then the same
    signal, and on mostly other funds it is a new question with evidence of its own. Half of the
    smallest group is three funds, the fewest whose order says more than a sign."""
    shared = [f for f in funds if f in other_funds]
    if 2 * len(shared) < min(len(funds), len(other_funds)):
        return len(shared), None
    daily = daily_correlations(values[:, [funds.index(f) for f in shared]],
                               other[:, [other_funds.index(f) for f in shared]], least=MIN_PAIRS)
    return len(shared), _mean(daily)


def compared(values: np.ndarray, spec: GroupSpec, registered: list[dict]) -> list[dict]:
    """The registered group signals with their similarity to this one, most similar first."""
    each = []
    for r in registered:
        shared, rho = similarity(values, spec.symbols, r["values"], r["group"])
        each.append({"signal_id": r["signal_id"], "title": r.get("title"), "rank_correlation": rho,
                     "same_outcome": r.get("outcome_key") == spec.key(), "shared_funds": shared})
    each.sort(key=lambda e: (e["rank_correlation"] is None, -abs(e["rank_correlation"] or 0.0)))
    return each


def most_similar(each: list[dict]) -> dict | None:
    if not each or each[0]["rank_correlation"] is None:
        return None
    return {k: each[0][k] for k in ("signal_id", "title", "rank_correlation", "shared_funds")}


# ---------- all of it ----------

def _result(daily: np.ndarray, horizon: int, seed: int, samples: int) -> dict:
    return {"rank_correlation": _mean(daily), "rank_correlation_range_90": date_range(daily, horizon, seed, samples)}


def measure_group(values: np.ndarray, outcomes: np.ndarray, baselines: dict[str, np.ndarray], labels: list,
                  calendar: bool, spec: GroupSpec, registered: list[dict] | None = None, seed: int = BOOTSTRAP_SEED,
                  samples: int = BOOTSTRAP_SAMPLES) -> dict:
    """The standard measurements of a group signal. All arrays have one row per bar and one
    column per fund of `spec`. `rank_correlation` and its range mean what they do for any
    signal, so a card is confirmed by the same rule (engine/confirmation.py)."""
    h = spec.horizon
    if not (values.shape == outcomes.shape == (len(labels), len(spec.symbols))):
        raise ValueError("values and outcomes must have one row per bar and one column per fund")
    terms, counts = daily_terms(values, outcomes)
    days = int(counts.sum())
    daily = terms[counts].sum(axis=1)
    rho = _mean(daily)
    ranked = np.isfinite(values) & np.isfinite(outcomes)

    # each fund's share: the terms of a day add up to its result, so these add up to the mean
    share = terms[counts].sum(axis=0) / days if days else np.zeros(len(spec.symbols))
    funds = [{"symbol": s, "days": int((ranked[:, i] & counts).sum()),
              "contribution": float(share[i]) if days else None} for i, s in enumerate(spec.symbols)]
    without = None
    if days:
        largest = int(np.argmax(share * (-1.0 if rho < 0 else 1.0)))
        rest = [i for i in range(len(spec.symbols)) if i != largest]
        without = {"symbol": spec.symbols[largest],
                   **_result(daily_correlations(values[:, rest], outcomes[:, rest]), h, seed, samples)}

    # against the simple rankings, over the funds and days where all of them exist
    every = ranked.copy()
    for b in baselines.values():
        every &= np.isfinite(b)
    x, y = np.where(every, values, np.nan), np.where(every, outcomes, np.nan)
    same = daily_correlations(x, y)
    left = remainder(x, y, list(baselines.values()))
    base = {"usable_bars": len(same), "signal_rank_correlation": _mean(same)}
    for name, b in baselines.items():
        b = np.where(every, b, np.nan)
        base[name] = {**_result(daily_correlations(b, y), h, seed, samples),
                      "rank_correlation_with_signal": _mean(daily_correlations(b, x))}
    base["partial_rank_correlation"] = None if left is None else _mean(left)
    base["partial_rank_correlation_range_90"] = None if left is None else date_range(left, h, seed, samples)

    periods, kind = period_labels(labels, calendar)
    period_all = np.array(periods, dtype=object)
    period_of = period_all[counts]
    controls = list(baselines.values())
    rows = []
    for p in dict.fromkeys(periods):
        inside = daily[period_of == p]
        in_p = period_all == p
        left_p = remainder(x[in_p], y[in_p], [b[in_p] for b in controls]) if in_p.any() else None
        rows.append({
            "period": p, "usable_bars": len(inside),
            "rank_correlation": _mean(inside) if len(inside) >= MIN_PERIOD_BARS else None,
            "partial_rank_correlation": (_mean(left_p) if left_p is not None and len(left_p) >= MIN_PERIOD_BARS else None),
        })
    measured = [r for r in rows if r["rank_correlation"] is not None]
    partial_measured = [r for r in rows if r["partial_rank_correlation"] is not None]
    partial_rho = base["partial_rank_correlation"]
    stability = {
        "period": kind, "periods": rows, "periods_measured": len(measured),
        "periods_same_sign": sum(1 for r in measured
                                 if _sign(rho) != 0 and _sign(r["rank_correlation"]) == _sign(rho)),
        "partial_periods_measured": len(partial_measured),
        "partial_periods_same_sign": sum(1 for r in partial_measured
                                         if _sign(partial_rho) != 0 and _sign(r["partial_rank_correlation"]) == _sign(partial_rho)),
    }

    registered = registered or []
    each = compared(values, spec, registered)
    same_outcome = [r for r in registered if r.get("outcome_key") == spec.key()]
    beyond = remainder(values, outcomes, [r["values"] for r in same_outcome]) if same_outcome else None
    first = np.flatnonzero(counts)
    enough = ranked.sum(axis=1) >= MIN_FUNDS
    return {
        "measured": MEASURED,
        "bars": len(labels),
        "usable_bars": days,
        "independent_observations": days / float(h),
        "rank_correlation": rho,
        "rank_correlation_range_90": date_range(daily, h, seed, samples),
        "bootstrap": {"samples": int(samples), "block_length": max(2 * h, MIN_BLOCK), "block_unit": "days"},
        "funds": funds,
        "without_largest_contributor": without,
        "baseline": base,
        "stability": stability,
        "registered": {"compared": sum(e["rank_correlation"] is not None for e in each), "most_similar": most_similar(each),
                       "rank_correlations": each[:MAX_SIMILAR_LISTED],
                       "same_outcome_signals": [r["signal_id"] for r in same_outcome],
                       "partial_rank_correlation": None if beyond is None else _mean(beyond)},
        "coverage": {
            "first_usable_bar": labels[int(first[0])] if days else None,
            "funds_needed_per_day": MIN_FUNDS,
            "funds_per_usable_day": float(ranked[counts].sum(axis=1).mean()) if days else None,
            "days_with_too_few_funds": int((~enough).sum()),
            "days_without_an_order": int((enough & ~counts).sum()),
            "signal_missing": int(np.isnan(values).sum()),
            "signal_non_finite": int(np.isinf(values).sum()),
            "outcome_missing": int((~np.isfinite(outcomes)).sum()),
        },
    }
