"""Signal scoring for the sources benchmark (`--suite sources`).

Reuses `graded_scoring.py` for price-only effects (`own_price`, `lead`, `pair`,
`group`, `part_time`), trailing yardsticks and built-in structure, and adds
strict beyond-prices scoring for series-only effects (`rate_move`,
`rate_spread`, `iv_vrp`, `iv_surface`, `iv_excess_vol`).

A finding counts for a series effect ONLY if:
1. The run was offered series (`bool(market.reference)`), the registered signal
   read at least one offered series (when card metadata is present), and
   counterfactual constant-series evaluation (when run by `score_run`) confirms
   the signal actually varies with the series.
2. The signal predicts the outcome beyond the target fund's price-and-volume
   basis (`partial_spearman` with the same sign as the signal's measured
   direction).
3. Its capture against the planted shift *residualised against that price-and-
   volume basis* reaches `PART = 0.10` (for `iv_excess_vol`, also checked
   through `graded_scoring.excess_yardstick_capture`).

Pure price formulas, and series formulas that mostly repeat prices (such as raw
`F.IV30` on an `iv_vrp` or `iv_excess_vol` target), therefore earn zero credit
on series effects.

The effects of the stocks suite (`stocks_market.py`) are judged by the same rules. There a
"series" is a daily number over stocks that the run made with `stock_group`, and an effect
may also lie in the later volatility or volume of a fund, or in its return against another's.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from ..measure import partial_spearman, spearman
from ..outcomes import OutcomeSpec, outcome_values, trailing_volatility, trailing_volume
from ..sandbox.market import MarketData
from . import AgentError
from .graded_market import _bars_of, _pct
from .graded_scoring import (
    FULL,
    PART,
    YARDSTICK_WINDOWS,
    _align_hidden,
    _graded_outcome_fits,
    _measured_direction,
    excess_yardstick_capture,
    graded_judge,
    ideal_order,
    residualize_against_yardsticks,
)
from .sources_market import SERIES_KINDS, SourcesEffect


def effect_from_rel(rel) -> SourcesEffect:
    """Reconstruct a SourcesEffect from a loaded answers Relationship."""
    m = rel.meta
    funds = tuple(m.get("funds") or ())
    target = funds[0] if funds else rel.symbols[0]
    eff_src = str(m.get("effect_source") or ("series" if rel.effect in SERIES_KINDS else "price"))
    return SourcesEffect(
        kind=rel.effect,
        tier=str(m.get("tier") or rel.level or ""),
        target=target,
        source=rel.source or target,
        effect_source=eff_src,
        version=int(m.get("version", 0)),
        sign=int(m.get("sign", 1)),
        window=int(m.get("window", 20)),
        horizon=int(m.get("horizon", 1)),
        mode=str(m.get("mode", "")),
        state_sign=int(m.get("state_sign", 1)),
        funds=funds,
        series_used=tuple(m.get("series_used") or ()),
    )


def price_controls(market: MarketData, symbol: str) -> list[np.ndarray]:
    """Rich causal price-and-volume basis for `symbol`, used to verify that a
    series finding genuinely adds information beyond what prices give."""
    _, _, _, c, v, body, upper, lower, width, gap = _bars_of(market, symbol)
    rvs = [trailing_volatility(c, w) for w in YARDSTICK_WINDOWS]
    rv_slope = rvs[0] - rvs[-1]            # rv5 - rv60 (captures vol term-slope)
    r1 = _pct(c, 1)
    r5 = _pct(c, 5)
    r20 = _pct(c, 20)
    with np.errstate(divide="ignore", invalid="ignore"):
        shadow = np.where((upper + lower) > 1e-12, (lower - upper) / (upper + lower), np.nan)
    lv = np.log(np.maximum(v, 1.0))
    tv20 = trailing_volume(v, 20)
    return [*rvs, rv_slope, r1, r5, r20, body, gap, width, shadow, lv, tv20]


def _signal_uses_series(card: dict, market: MarketData) -> bool:
    """Whether the signal was evaluated with offered series, or with the run's own numbers over stocks,
    and actually depended on them."""
    if not market.reference and not card.get("stock_groups"):
        return False
    if card.get("_series_dependent") is False:
        return False
    # For real run cards (which carry `series` or run/signal metadata), require at least one series read.
    if "series" in card or "signal_id" in card or "run" in card:
        return bool(card.get("series"))
    return True


def beyond_prices_capture(values: np.ndarray, market: MarketData, outcome: dict,
                          measured: float, nm: int, shift: np.ndarray, *targets: str) -> dict:
    """Measure capture of a series return shift beyond the target funds' price basis."""
    from .scoring import capture

    h = int(outcome.get("horizon") or 1)
    end = len(values) - h - 1
    if end < 20:
        return {"capture": 0.0, "beyond_corr": None, "bars": 0, "rank_correlation": None}
    spec = OutcomeSpec(outcome["kind"], outcome["symbol"], h, outcome.get("symbol_b"))
    x = values[:end]
    y = outcome_values(market, spec)[:end]
    controls = [c[:end] for target in targets for c in price_controls(market, target)]
    ok_all = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(controls), axis=0)
    beyond_corr = (
        partial_spearman(x[ok_all], y[ok_all], [c[ok_all] for c in controls])
        if ok_all.sum() >= 20 else None
    )
    if beyond_corr is None or beyond_corr * measured <= 0.0:
        return {"capture": 0.0, "beyond_corr": beyond_corr, "bars": int(ok_all.sum()), "rank_correlation": None}

    s_perp, ok_c = residualize_against_yardsticks(shift[:end], controls)
    if ok_c.sum() < 20:
        return {"capture": 0.0, "beyond_corr": beyond_corr, "bars": 0, "rank_correlation": None}
    xc = x[ok_c]
    share = capture(xc, s_perp, measured * nm, ideal_order(shift[:end][ok_c]))
    have = np.isfinite(xc)
    rho = spearman(xc[have], s_perp[have]) if have.sum() >= 3 else None
    return {
        "capture": float(share),
        "beyond_corr": float(beyond_corr),
        "bars": int(ok_c.sum()),
        "rank_correlation": None if rho is None else float(rho),
    }


def series_dependence_check(code: str, data, runner, values: np.ndarray, group=None) -> bool | None:
    """Counterfactual check: replace every offered series' values with its finite median and
    recompute. Returns whether the signal's outputs actually depend on the series values, or
    None when the job failed: that says neither, whatever stopped it, so the caller must leave
    the signal unscored."""
    if not data.series_names or len(data.series["value"]) == 0:
        return False
    vals = np.asarray(data.series["value"], dtype=np.float64).copy()
    names = np.asarray(data.series["name"], dtype=np.int64)
    for idx in range(len(data.series_names)):
        mask = names == idx
        if not mask.any():
            continue
        fin = vals[mask]
        fin = fin[np.isfinite(fin)]
        if len(fin):
            vals[mask] = float(np.median(fin))
    const_series = dict(data.series, value=vals)
    const_data = type(data)(
        data.symbols, data.calendar, data.store_kind, data.bars, data.splits, data.dividends,
        data.signals, data.clock, const_series, data.series_names, data.placement_bars,
    )
    res = runner.run("signal", code, const_data, tag="score-series-dep", group=group)
    if not res.ok:
        return None
    alt = res.arrays["signal"]
    if alt.shape != values.shape:
        return True
    return not bool(np.allclose(values, alt, rtol=1e-6, atol=1e-9, equal_nan=True))


def sources_judge(values: np.ndarray, card: dict, answers, references: dict, *, market: MarketData) -> dict:
    """Judge one registered signal against all relationships in a sources market.

    Reuses `graded_judge` directly for price-only effects and built-in structure,
    then scores series-only effects with strict series-dependence and beyond-
    prices capture checks.
    """
    from .scoring import capture, net_move

    outcome = card.get("outcome")
    measured = _measured_direction(card)
    empty: dict[str, Any] = {"fits": [], "matches": None, "closest_fit": None, "closest": None}
    if not isinstance(outcome, dict) or market is None or measured is None or measured == 0.0:
        return empty

    series_rels = [r for r in answers.relationships
                   if r.effect and (r.meta.get("effect_source") in ("series", "stocks") or r.effect in SERIES_KINDS)]
    other_rels = tuple(r for r in answers.relationships if r not in series_rels)

    # 1. Price-only planted effects and built-in structure via graded_judge (no copied code).
    base_answers = replace(answers, relationships=other_rels, graded=True, sources=False)
    result = graded_judge(values, card, base_answers, references, market=market)
    best_match = result["matches"]
    if best_match is not None and best_match.get("group") == "planted":
        best_match.setdefault("effect_source", "price")
        best_key: tuple[int, float] | None = (1, float(best_match["capture"]))
    elif best_match is not None:
        best_key = (0, abs(float(best_match["rank_correlation"])))
    else:
        best_key = None

    # 2. Series-only effects (only if series were offered and truly used beyond prices).
    if not series_rels or values.ndim != 1:
        return result

    aligned = _align_hidden(answers.hidden, market)
    uses_series = _signal_uses_series(card, market)

    for rel in series_rels:
        if not _graded_outcome_fits(rel, outcome):
            continue
        result["fits"].append(rel.id)
        if not uses_series:
            continue

        e = effect_from_rel(rel)
        # An effect of an event also has what it brings over the bars of the outcome, when they are more
        # than its own: a signal is credited for the one it follows best.
        over = f"{rel.id}:{int(outcome.get('horizon') or 1)}"
        shifts = [aligned[rel.id], *([aligned[over]] if over in aligned else [])]
        if rel.predicts in ("forward_volatility", "forward_volume"):
            what = rel.predicts.removeprefix("forward_")
            h = int(outcome.get("horizon") or 1)
            end = len(values) - h
            controls = [c[:end] for c in price_controls(market, e.target)]
            share, ex = 0.0, {}
            for shift in shifts:
                found = excess_yardstick_capture(values, market, outcome, measured, shift, what)
                if found["capture"] < PART:
                    continue
                # Also confirm capture holds against the broader price basis.
                s_perp, ok_c = residualize_against_yardsticks(shift[:end], controls)
                order = ideal_order(shift[:end][ok_c])
                bp = capture(values[:end][ok_c], s_perp, measured, order) if ok_c.sum() >= 20 else 0.0
                if min(float(found["capture"]), float(bp)) > share:
                    share, ex = min(float(found["capture"]), float(bp)), found
            if share < PART:
                continue
            match = {
                "reference": f"excess {e.effect_source} {what} {rel.id}",
                "capture": share,
                "excess_corr": ex["excess_corr"],
                "bars": ex["bars"],
                "rank_correlation": ex["rank_correlation"],
                "group": "planted",
                "relationship": rel.id,
                "effect": e.kind,
                "effect_source": e.effect_source,
                "tier": e.tier,
            }
            key = (1, share)
            if best_key is None or key > best_key:
                best_key = key
                result["matches"] = match
            continue
        if rel.predicts != "forward_return":
            raise AgentError(f"no rule scores an effect on {rel.predicts!r} ({rel.id})")

        # A return, or the return of one fund against another's: `moves` then holds both funds, and
        # the signal has to say more than the prices and the volume of each of them.
        nm = net_move(rel, outcome)
        if nm == 0:
            continue
        bp_res = max((beyond_prices_capture(values, market, outcome, measured, nm, shift, *rel.symbols)
                      for shift in shifts), key=lambda found: found["capture"])
        if bp_res["capture"] < PART:
            continue
        match = {
            "reference": f"{e.effect_source} shift {rel.id}",
            "capture": bp_res["capture"],
            "beyond_corr": bp_res["beyond_corr"],
            "bars": bp_res["bars"],
            "rank_correlation": bp_res["rank_correlation"],
            "group": "planted",
            "relationship": rel.id,
            "effect": e.kind,
            "effect_source": e.effect_source,
            "tier": e.tier,
        }
        key = (1, bp_res["capture"])
        if best_key is None or key > best_key:
            best_key = key
            result["matches"] = match

    return result
