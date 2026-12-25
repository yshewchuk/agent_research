"""What the marketwide benchmark (`--suite marketwide`) can and cannot show, measured on its own markets.

No model is called and no real data is read:

    uv run python -m tests.study_marketwide_bench --part effects     # planted strengths, the empty markets, event sizes
    uv run python -m tests.study_marketwide_bench --part prices      # what prices tell of these effects
    uv run python -m tests.study_marketwide_bench --part formulas    # plain formulas, on their effect and on empty markets
    uv run python -m tests.study_marketwide_bench --part finders     # scripted finders, by the series they are offered
    uv run python -m tests.study_marketwide_bench --part power       # what a number of sessions can tell
"""
from __future__ import annotations

import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from engine.agents.bench import write_answers
from engine.agents.marketwide_market import (EVENT_KINDS, EVENTS, INDEX_KINDS, STRENGTH, _event_bars, marketwide_market,
                                             observable)
from engine.agents.scoring import load_answers, reference_series
from engine.agents.sources_market import TIERS, _trailing_rv
from engine.agents.sources_scoring import price_controls, sources_judge
from engine.measure import partial_spearman, spearman
from engine.outcomes import OutcomeSpec, baseline_values, outcome_values
from tests.study_sources_bench import (BARS, CAP, HELD_BACK, _build_markets, _confirm_single, fit_price_only_ridge,
                                       strong_price_feature_matrix)

SERIES_KINDS = INDEX_KINDS + EVENT_KINDS


def _spec(e) -> OutcomeSpec:
    return OutcomeSpec(e.predicts or "forward_return", e.target, e.horizon)


def _series_effects(m) -> list:
    return [e for e in m.effects if e.effect_source == "series"]


def _measure(x: np.ndarray, full, finder, spec: OutcomeSpec, *, beyond: bool = False) -> dict:
    """The rank correlation on all bars and on the held-back ones, for volatility beyond the engine's
    yardstick, and whether the engine would confirm the signal. With `beyond` it is asked to confirm
    only what the signal says beyond that yardstick."""
    y, at, own = outcome_values(full, spec), np.arange(BARS), spec.kind == "forward_volatility"
    base = baseline_values(full, spec) if own else np.zeros(BARS)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(base)
    seen, held = ok & (at < CAP - spec.horizon - 1), ok & (at >= CAP)
    plain = lambda part: spearman(x[part], y[part])
    rho = (lambda part: partial_spearman(x[part], y[part], [base[part]])) if own else plain
    asked = rho if beyond else plain
    return {"rho": rho(ok), "seen": plain(seen), "held_back": rho(held),
            "confirmed": _confirm_single(x, finder, full, spec, asked(seen), asked(held), excess=beyond and own)}


def _each(fn, seeds: int, workers: int) -> pd.DataFrame:
    if workers == 1:
        return pd.DataFrame([row for seed in range(seeds) for row in fn(seed)])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return pd.DataFrame([row for rows in pool.map(fn, range(seeds)) for row in rows])


def _answers(m, finder, seed: int):
    with TemporaryDirectory() as folder:
        answers = load_answers(write_answers(Path(folder) / "key", m, seed, HELD_BACK, None))
    return answers, {r.id: reference_series(finder, r, answers.windows, answers.hidden) for r in answers.relationships}


def _share(x: np.ndarray, rho: float | None, e, finder, answers, refs) -> float:
    """What the benchmark credits a registered signal with, of effect `e`."""
    card = {"outcome": _spec(e).as_dict(), "measurements": {"rank_correlation": rho or 0.0},
            "series": [{"name": s} for s in e.series_used]}
    match = sources_judge(x[:CAP], card, answers, refs, market=finder)["matches"] or {}
    return float(match["capture"]) if match.get("relationship") == e.id else 0.0


# ---------- the planted strengths ----------

def _effects_seed(seed: int) -> list[dict]:
    m, rows = marketwide_market(seed), []
    full, finder = _build_markets(m)
    empty_full, empty_finder = _build_markets(marketwide_market(seed, planted=False))
    answers, refs = _answers(m, finder, seed)
    for e in _series_effects(m):
        x = observable(e, full)
        row = dict(kind=e.kind, tier=e.tier, source=e.source, version=e.version, window=e.window)
        if e.kind in EVENT_KINDS:
            to, since = (full.reference[f"{e.source}.{side}"] for side in ("TO", "SINCE"))
            days = _event_bars(e, to, since)
            row.update(events_seen=int((to[:CAP] == 0).sum()), days_share=float(days.mean()),
                       size=STRENGTH[e.kind][TIERS.index(e.tier)] / float(days.std()))
        found = _measure(x, full, finder, _spec(e))
        rows += [dict(row, market="planted", share=_share(x, found["seen"], e, finder, answers, refs), **found),
                 dict(row, market="empty", **_measure(observable(e, empty_full), empty_full, empty_finder, _spec(e)))]
    return rows


def run_effects(seeds: int, workers: int) -> None:
    d = _each(_effects_seed, seeds, workers)
    planted, empty = d[d["market"] == "planted"], d[d["market"] == "empty"]
    print(f"=== {seeds} markets, {len(planted)} effects. `rho` is on all bars ===")
    print(planted.pivot_table(index="kind", columns="tier", values=["rho", "confirmed", "share"])
          .reindex(columns=TIERS, level=1).reindex(list(SERIES_KINDS)).round(3).to_string())
    aim = planted["tier"].map(dict(zip(TIERS, (0.15, 0.11, 0.075, 0.05, 0.03))))
    print("\nMean rho over mean aim:\n" + (planted.groupby("kind")["rho"].mean() / aim.groupby(planted["kind"]).mean()).round(3).to_string())
    print(f"\nEmpty markets, the same formulas: mean {empty['rho'].mean():+.4f}, confirmed {empty['confirmed'].mean():.1%}\n"
          + empty.groupby("kind")["confirmed"].mean().round(3).to_string())
    events = planted[planted["kind"].isin(EVENT_KINDS)].assign(a_year=lambda f: f["source"].map(
        lambda s: {"QEXPIRY": 4, "QTR_END": 4, "RATE_DAY": 8}.get(s, 12)))
    events["on"] = np.where(events["kind"].str.endswith("_vol"), "volatility", "return")
    print("\nEvents: `size` is what one bar of the event carries, in the fund's daily moves for a return, in logs for volatility")
    print(events.pivot_table(index=["on", "a_year"], columns="tier", values=["size", "confirmed"]).reindex(columns=TIERS, level=1).round(3).to_string())
    print(events.groupby(["on", "a_year"])[["events_seen", "days_share"]].mean().round(3).to_string())


def main() -> None:
    parts = {"effects": run_effects}
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--part", choices=(*parts, "power", "all"), default="all")
    p.add_argument("--seeds", type=int, default=100)
    p.add_argument("--experiments", type=int, default=400)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    warnings.simplefilter("ignore", RuntimeWarning)
    for name, run in parts.items():
        if args.part in (name, "all"):
            run(args.seeds, args.workers)


if __name__ == "__main__":
    main()
