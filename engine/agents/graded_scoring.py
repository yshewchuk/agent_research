"""Signal scoring for the graded benchmark (`--suite graded`).

Every planted effect earns continuous capture in [0, 1] once a non-duplicate
registered signal reaches the match floor `PART = 0.10`:

- Single-fund return effects (`own_price`, `lead`, `part_time`): share of the
  scheduled shift variance explained by the oriented signal ranks relative to
  the ideal ranks (identical to `engine.agents.scoring.capture`).
- `pair`: same capture against the pair's relative shift, scaled by leg
  coverage (1.0 for `forward_relative_return` on the pair, 0.5 for one leg;
  separate registrations on both legs union cleanly in the scorecard).
- `group`: cross-sectional capture for `forward_group_return` (or single-fund /
  pair capture scaled by group coverage), unioned across covered funds in the
  scorecard. A day on which the signal says nothing counts as 0 in the mean over
  the days on which the effect is there, and a fund earns only by the share of
  days on which the signal has a value for it.
- `volatility` and `volume`: capture against the planted excess shift after
  residualising it against trailing yardsticks (5, 10, 20 and 60 bars), and
  requiring positive agreement between the signal's measured sign and its
  partial rank correlation beyond those yardsticks. Plain trailing volatility
  or volume therefore earns 0 planted capture and falls cleanly to `built_in`.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..groups import daily_terms
from ..measure import partial_spearman, rank, spearman
from ..outcomes import GROUP_KIND, OutcomeSpec, outcome_values, trailing_volatility, trailing_volume
from ..sandbox.market import MarketData
from . import AgentError
from .graded_market import GradedEffect

PART, FULL = 0.10, 0.65
YARDSTICK_WINDOWS = (5, 10, 20, 60)


def effect_from_rel(rel) -> GradedEffect:
    """Reconstruct a GradedEffect from a loaded answers Relationship."""
    m = rel.meta
    funds = tuple(m.get("funds") or ())
    target = funds[0] if funds else rel.symbols[0]
    return GradedEffect(
        kind=rel.effect,
        tier=str(m.get("tier") or rel.level or ""),
        target=target,
        source=rel.source or target,
        version=int(m.get("version", 0)),
        sign=int(m.get("sign", 1)),
        window=int(m.get("window", 20)),
        horizon=int(m.get("horizon", 1)),
        mode=str(m.get("mode", "")),
        state_sign=int(m.get("state_sign", 1)),
        funds=funds,
    )


def _align_hidden(hidden: dict, market: MarketData) -> dict[str, np.ndarray]:
    days = hidden["days"]
    at = np.searchsorted(days, market.keys)
    return {k: np.asarray(v, dtype=np.float64)[at] for k, v in hidden.items() if k != "days"}


def _measured_direction(card: dict) -> float | None:
    meas = card.get("measurements") or {}
    outcome = card.get("outcome") or {}
    if isinstance(outcome, dict) and outcome.get("claim") == "payoff":
        hl = meas.get("high_low") or {}
        val = hl.get("mean_difference")
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            return float(val)
    val = meas.get("rank_correlation")
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
        return float(val)
    return None


def _yardstick_controls(market: MarketData, symbol: str, kind: str) -> list[np.ndarray]:
    if kind == "volatility":
        close = market.column(symbol, "close")
        return [trailing_volatility(close, w) for w in YARDSTICK_WINDOWS]
    if kind == "volume":
        vol = market.column(symbol, "volume")
        return [trailing_volume(vol, w) for w in YARDSTICK_WINDOWS]
    raise AgentError(f"no trailing yardstick for an effect on {kind!r}")


def residualize_against_yardsticks(shift: np.ndarray, controls: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Remove the linear span of the trailing yardsticks' ranks from `shift`."""
    ok = np.isfinite(shift)
    for c in controls:
        ok &= np.isfinite(c)
    if ok.sum() < 10:
        return np.zeros(0, dtype=np.float64), ok
    s = shift[ok]
    cols = [np.ones(len(s), dtype=np.float64)]
    for c in controls:
        rc = rank(c[ok])
        sd = float(rc.std())
        if sd > 1e-12:
            cols.append((rc - float(rc.mean())) / sd)
    design = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(design, s, rcond=None)
    return s - design @ coef, ok


def ideal_order(shift: np.ndarray) -> np.ndarray | None:
    """What an ideal signal follows when the shift holds one value on most bars, as that of a
    scheduled event does: the shift as planted. What is left of such a shift beyond the yardsticks
    differs a little on every bar, and its ranks would count those differences as much as the event."""
    return shift if np.mean(shift == np.median(shift)) > 0.5 else None


def excess_yardstick_capture(values: np.ndarray, market: MarketData, outcome: dict,
                             measured: float, shift: np.ndarray, kind: str) -> dict:
    """Measure excess capture beyond the trailing volatility or volume yardsticks."""
    from .scoring import capture

    h = int(outcome.get("horizon") or 1)
    spec = OutcomeSpec(outcome["kind"], outcome["symbol"], h, outcome.get("symbol_b"))
    end = len(values) - h
    if end < 10:
        return {"capture": 0.0, "excess_corr": None, "bars": 0, "rank_correlation": None}
    x = values[:end]
    y = outcome_values(market, spec)[:end]
    controls = [c[:end] for c in _yardstick_controls(market, spec.symbol, kind)]
    ok_all = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(controls), axis=0)
    excess_corr = (
        partial_spearman(x[ok_all], y[ok_all], [c[ok_all] for c in controls])
        if ok_all.sum() >= 10 else None
    )
    if excess_corr is None or excess_corr * measured <= 0.0:
        return {"capture": 0.0, "excess_corr": excess_corr, "bars": int(ok_all.sum()), "rank_correlation": None}
    s_perp, ok_c = residualize_against_yardsticks(shift[:end], controls)
    if ok_c.sum() < 10:
        return {"capture": 0.0, "excess_corr": excess_corr, "bars": 0, "rank_correlation": None}
    xc = x[ok_c]
    share = capture(xc, s_perp, measured, ideal_order(shift[:end][ok_c]))
    have = np.isfinite(xc)
    rho = spearman(xc[have], s_perp[have]) if have.sum() >= 3 else None
    return {
        "capture": float(share),
        "excess_corr": float(excess_corr),
        "bars": int(ok_c.sum()),
        "rank_correlation": None if rho is None else float(rho),
    }


def _graded_outcome_fits(rel, outcome: dict | None) -> bool:
    from .scoring import outcome_fits

    if not isinstance(outcome, dict):
        return False
    if rel.kind != "hidden_series":
        return outcome_fits(rel, outcome)
    horizon = outcome.get("horizon")
    inside = rel.horizons is None or (isinstance(horizon, int) and rel.horizons[0] <= horizon <= rel.horizons[1])
    if not inside:
        return False
    if rel.effect == "group":
        gset = set(rel.meta.get("funds") or ())
        kind = outcome.get("kind")
        if kind == GROUP_KIND:
            return bool(gset.intersection(outcome.get("symbols") or ()))
        if kind == "forward_return":
            return outcome.get("symbol") in gset
        if kind == "forward_relative_return":
            return (outcome.get("symbol") in gset) or (outcome.get("symbol_b") in gset)
        return False
    if rel.effect == "pair":
        pset = set(rel.meta.get("funds") or ())
        kind = outcome.get("kind")
        if kind == "forward_return":
            return outcome.get("symbol") in pset
        if kind == "forward_relative_return":
            return (outcome.get("symbol") in pset) or (outcome.get("symbol_b") in pset)
        return False
    if (rel.effect == "volatility" or rel.predicts == "forward_volatility") and outcome.get("kind") == "forward_downside_volatility":
        return outcome.get("symbol") in rel.symbols
    return outcome_fits(rel, outcome)


def _graded_net_move(rel, outcome: dict | None) -> int:
    from .scoring import net_move

    if (rel.kind == "hidden_series" and isinstance(outcome, dict)
            and rel.predicts == "forward_volatility"
            and outcome.get("kind") == "forward_downside_volatility"):
        return dict(rel.moves).get(outcome.get("symbol"), 0)
    return net_move(rel, outcome)


def _graded_sign_follows(rel, card: dict, best: dict) -> bool:
    if rel.kind != "hidden_series":
        return True
    measured = (card.get("measurements") or {}).get("rank_correlation")
    if not isinstance(measured, (int, float)) or isinstance(measured, bool) or measured == 0:
        return False
    nm = _graded_net_move(rel, card.get("outcome"))
    if nm == 0:
        return False
    return (measured > 0) == (best["rank_correlation"] * nm > 0)


def graded_judge(values: np.ndarray, card: dict, answers, references: dict, *, market: MarketData) -> dict:
    """Judge one registered signal against all relationships in a graded market."""
    from .scoring import best_reference, capture, net_move

    outcome = card.get("outcome")
    measured = _measured_direction(card)
    result: dict[str, Any] = {"fits": [], "matches": None, "closest_fit": None, "closest": None}
    if not isinstance(outcome, dict) or market is None or measured is None or measured == 0.0:
        return result

    aligned = _align_hidden(answers.hidden, market)
    best_key = None

    for rel in answers.relationships:
        if not _graded_outcome_fits(rel, outcome):
            continue
        result["fits"].append(rel.id)

        # Built-in structure (lower priority than planted effects)
        if not rel.effect:
            if values.ndim != 1:
                continue
            best = best_reference(values, references[rel.id])
            if not best:
                continue
            follows = _graded_sign_follows(rel, card, best)
            if abs(best["rank_correlation"]) >= answers.threshold and follows:
                key = (0, abs(best["rank_correlation"]))
                if best_key is None or key > best_key:
                    best_key = key
                    result["matches"] = dict(best, group=rel.group, relationship=rel.id)
            continue

        e = effect_from_rel(rel)
        h = int(outcome.get("horizon") or 1)

        if e.kind in ("volatility", "volume"):
            if values.ndim != 1:
                continue
            ex = excess_yardstick_capture(values, market, outcome, measured, aligned[rel.id], e.kind)
            if ex["capture"] < PART:
                continue
            match = {
                "reference": f"excess {e.kind} {rel.id}",
                "capture": ex["capture"],
                "excess_corr": ex["excess_corr"],
                "bars": ex["bars"],
                "rank_correlation": ex["rank_correlation"],
                "group": "planted",
                "relationship": rel.id,
                "effect": e.kind,
                "tier": e.tier,
            }
            key = (1, ex["capture"])
            if best_key is None or key > best_key:
                best_key = key
                result["matches"] = match
            continue

        end = len(values) - h - 1
        if end < 5:
            continue

        if e.kind == "group":
            gfunds = e.funds
            gset = set(gfunds)
            if outcome.get("kind") == GROUP_KIND:
                if values.ndim != 2:
                    continue
                syms = tuple(outcome.get("symbols") or ())
                if len(syms) != values.shape[1]:
                    continue
                if not gset.intersection(syms):
                    continue
                x_mat = values[:end]
                s_mat = np.column_stack([
                    aligned[f"{rel.id}:{s}"][:end] if s in gset else np.zeros(end, dtype=np.float64)
                    for s in syms
                ])
                terms_s, counts_s = daily_terms(x_mat, s_mat)
                terms_id, counts_id = daily_terms(s_mat, s_mat)
                if int(counts_s.sum()) < 3 or int(counts_id.sum()) < 3:
                    continue
                dc_s = terms_s.sum(axis=1)[counts_id]
                dc_id = terms_id.sum(axis=1)[counts_id]
                ms, mid = float(dc_s.mean()), float(dc_id.mean())
                if ms * measured <= 0.0 or mid <= 0.0:
                    continue
                raw_share = min(1.0, (ms / mid) ** 2)
                if raw_share < PART:
                    continue
                # a day counts with one fund left out: each fund earns by the share of those days on which it has a value
                spoken = np.isfinite(x_mat[counts_s & counts_id]).mean(axis=0)
                shares = {s: float(v) for s, v in zip(syms, spoken) if s in gset and v > 0}
                covered = list(shares)
                share = raw_share * sum(shares.values()) / float(len(gfunds))
                match = {
                    "reference": f"group shift {rel.id}",
                    "capture": float(share),
                    "raw_capture": float(raw_share),
                    "covered_funds": covered,
                    "fund_shares": shares,
                    "total_funds": len(gfunds),
                    "bars": int(counts_s.sum()),
                    "rank_correlation": float(ms),
                    "group": "planted",
                    "relationship": rel.id,
                    "effect": e.kind,
                    "tier": e.tier,
                }
            else:
                if values.ndim != 1:
                    continue
                x = values[:end]
                if outcome.get("kind") == "forward_return":
                    sym = outcome["symbol"]
                    if sym not in gset:
                        continue
                    shift = aligned[f"{rel.id}:{sym}"][:end]
                    covered = [sym]
                else:
                    sa, sb = outcome["symbol"], outcome["symbol_b"]
                    in_a, in_b = sa in gset, sb in gset
                    if not (in_a or in_b):
                        continue
                    shift = (aligned[f"{rel.id}:{sa}"][:end] if in_a else 0.0) - (
                        aligned[f"{rel.id}:{sb}"][:end] if in_b else 0.0
                    )
                    covered = [s for s in (sa, sb) if s in gset]
                raw_share = capture(x, shift, measured)
                if raw_share < PART:
                    continue
                cov = len(covered) / float(len(gfunds))
                share = raw_share * cov
                have = np.isfinite(x)
                match = {
                    "reference": f"group shift {rel.id}",
                    "capture": float(share),
                    "raw_capture": float(raw_share),
                    "covered_funds": covered,
                    "total_funds": len(gfunds),
                    "bars": int(end),
                    "rank_correlation": spearman(x[have], shift[have]) if have.sum() >= 3 else None,
                    "group": "planted",
                    "relationship": rel.id,
                    "effect": e.kind,
                    "tier": e.tier,
                }
            key = (1, match["capture"])
            if best_key is None or key > best_key:
                best_key = key
                result["matches"] = match
            continue

        if values.ndim != 1:
            continue
        x = values[:end]

        if e.kind == "pair":
            nm = net_move(rel, outcome)
            if nm == 0:
                continue
            pset = set(e.funds)
            if outcome.get("kind") == "forward_return":
                covered = [outcome["symbol"]] if outcome["symbol"] in pset else []
            else:
                covered = [s for s in (outcome["symbol"], outcome["symbol_b"]) if s in pset]
            if not covered:
                continue
            shift = aligned[rel.id][:end]
            raw_share = capture(x, shift, measured * nm)
            if raw_share < PART:
                continue
            cov = len(covered) / 2.0
            share = raw_share * cov
            have = np.isfinite(x)
            match = {
                "reference": f"pair shift {rel.id}",
                "capture": float(share),
                "raw_capture": float(raw_share),
                "covered_funds": covered,
                "total_funds": 2,
                "bars": int(end),
                "rank_correlation": spearman(x[have], shift[have]) if have.sum() >= 3 else None,
                "group": "planted",
                "relationship": rel.id,
                "effect": e.kind,
                "tier": e.tier,
            }
            key = (1, share)
            if best_key is None or key > best_key:
                best_key = key
                result["matches"] = match
            continue

        # Single-fund return effects: own_price, lead, part_time
        nm = net_move(rel, outcome)
        if nm == 0:
            continue
        shift_key = f"{rel.id}:2" if (e.kind == "lead" and e.version == 1 and h >= 2 and f"{rel.id}:2" in aligned) else rel.id
        shift = aligned[shift_key][:end]
        share = capture(x, shift, measured * nm)
        if share < PART:
            continue
        have = np.isfinite(x)
        match = {
            "reference": f"shift {shift_key}",
            "capture": float(share),
            "bars": int(end),
            "rank_correlation": spearman(x[have], shift[have]) if have.sum() >= 3 else None,
            "group": "planted",
            "relationship": rel.id,
            "effect": e.kind,
            "tier": e.tier,
        }
        key = (1, share)
        if best_key is None or key > best_key:
            best_key = key
            result["matches"] = match

    return result
