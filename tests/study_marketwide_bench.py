"""What the marketwide benchmark (`--suite marketwide`) can and cannot show, measured on its own markets.

No model is called and no real data is read:

    uv run python -m tests.study_marketwide_bench --part effects     # planted strengths, the empty markets, event sizes
    uv run python -m tests.study_marketwide_bench --part prices      # what prices tell of these effects
    uv run python -m tests.study_marketwide_bench --part formulas    # plain formulas, on their effect and on empty markets
    uv run python -m tests.study_marketwide_bench --part finders     # scripted finders, by the series they are offered
    uv run python -m tests.study_marketwide_bench --part power       # what a number of sessions can tell
    uv run python -m tests.study_marketwide_bench --part layouts     # few markets with many sessions, or more with fewer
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
from engine.agents.graded_scorecard import compare_graded
from engine.agents.graded_scoring import ideal_order
from engine.agents.marketwide_market import (EVENT_KINDS, EVENTS, INDEX_KINDS, PARTS, STRENGTH, _event_bars, marketwide_market,
                                             observable, part_of)
from engine.agents.scoring import capture, load_answers, reference_series
from engine.agents.sources_market import TIERS, _trailing_rv
from engine.agents.sources_scorecard import add_sources_scores
from engine.agents.sources_scoring import price_controls, sources_judge
from engine.measure import partial_spearman, spearman
from engine.outcomes import OutcomeSpec, baseline_values, outcome_values
from tests.study_sources_bench import (BARS, CAP, HELD_BACK, PROFILES, _build_markets, _confirm_single, _draw_price_capture,
                                       _score_registration_list, fit_price_only_ridge, strong_price_feature_matrix)
from tests.study_stocks_bench import _rate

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


# ---------- what prices tell ----------

def _month_back(market, target: str) -> np.ndarray:
    """The fund's moves and their sizes 19 to 23 bars ago, where the last monthly event would lie."""
    close = pd.Series(market.column(target, "close"))
    moves = np.log(close).diff()
    return np.column_stack([x.shift(k) for x in (moves, moves.abs()) for k in range(19, 24)])


def _prices_seed(seed: int) -> list[dict]:
    m = marketwide_market(seed)
    full, finder = _build_markets(m, include_series=False)
    _, offered = _build_markets(m)
    answers, refs = _answers(m, offered, seed)
    rows = []
    for e in _series_effects(m):
        x = np.column_stack([strong_price_feature_matrix(full, e.target, m.references),
                             *price_controls(full, m.references[0]), _month_back(full, e.target)])
        end, shift = CAP - e.horizon - 1, m.hidden[e.id]
        for model, aim in (("fitted to the outcome", outcome_values(full, _spec(e))), ("fitted to the effect itself", shift)):
            guess = fit_price_only_ridge(x, aim, end)
            found = _measure(guess, full, finder, _spec(e), beyond=True)
            rows.append(dict(model=model, kind=e.kind, tier=e.tier, credited=_share(guess, found["seen"], e, offered, answers, refs),
                             share=capture(guess[CAP:], shift[CAP:], 1.0, ideal_order(shift[CAP:])), **found))
    return rows


def run_prices(seeds: int, workers: int) -> None:
    d = _each(_prices_seed, seeds, workers)
    print(f"=== {seeds} markets: a regression on 46 price and volume features of the fund and the market fund, fitted on the "
          "visible bars.\n`share`: of the effect, on the held-back bars. `credited`: what the benchmark would give for it, "
          "were it to name the series ===")
    print(d.groupby("model")[["share", "credited", "held_back", "confirmed"]].mean().round(4).to_string())
    print(d.pivot_table(index="kind", columns="model", values=["share", "confirmed"]).reindex(list(SERIES_KINDS)).round(3).to_string())


# ---------- plain formulas ----------

def _z(x: np.ndarray, n: int) -> np.ndarray:
    s = pd.Series(x)
    return ((s - s.rolling(n).mean()) / s.rolling(n).std()).to_numpy()


def plain_formulas(market, market_fund: str) -> dict[str, dict[str, np.ndarray]]:
    """What anyone might try first with each kind of series."""
    ref = lambda name: pd.Series(market.reference[name]).ffill().to_numpy()
    vix, rv = ref("MVOL.30D"), 100.0 * _trailing_rv(market.column(market_fund, "close"), 20)
    index = {"level of MVOL.30D": vix, "MVOL.30D against its 60 days": _z(vix, 60), "MVOL.30D over realised volatility": vix / rv,
             "that ratio against its 60 days": _z(vix / rv, 60), "MVOL.30D over MVOL.3M": vix / ref("MVOL.3M"),
             "MVOL.30D over MVOL.3M against its 60 days": _z(vix / ref("MVOL.3M"), 60), "MVOL.TAIL": ref("MVOL.TAIL"),
             "MVOL.TAIL against its 60 days": _z(ref("MVOL.TAIL"), 60), "MVOL.VOL": ref("MVOL.VOL"),
             "5-bar change of MVOL.30D": pd.Series(vix).diff(5).to_numpy()}
    event = {}
    for kind in EVENTS:
        to, since = ref(f"{kind}.TO"), ref(f"{kind}.SINCE")
        event |= {f"{kind}: days to": to, f"{kind}: days since": since, f"{kind}: at most 3 days to": (to <= 3) * 1.0,
                  f"{kind}: at most 5 days to": (to <= 5) * 1.0, f"{kind}: at most 2 days since": (since <= 2) * 1.0,
                  f"{kind}: at most 5 days since": (since <= 5) * 1.0}
    return {"index": index, "event": event}


def _formulas_seed(seed: int) -> list[dict]:
    m, empty, rows = marketwide_market(seed), marketwide_market(seed, planted=False), []
    full, finder = _build_markets(m)
    answers, refs = _answers(m, finder, seed)
    formulas = plain_formulas(full, m.references[0])                # the same on the empty market
    for e in _series_effects(m):
        tried = formulas["index"] if e.kind in INDEX_KINDS else {
            name.split(": ")[1]: x for name, x in formulas["event"].items() if name.startswith(f"{e.source}:")}
        y = outcome_values(full, _spec(e))[:CAP - e.horizon - 1]
        for name, x in tried.items():
            ok = np.isfinite(x[:len(y)]) & np.isfinite(y)
            rows.append(dict(part="on its effect", kind=e.kind, name=name, tier=e.tier,
                             share=_share(x, spearman(x[:len(y)][ok], y[ok]), e, finder, answers, refs)))
    full, finder = _build_markets(empty)
    rng = np.random.default_rng([seed, 11])
    for kind, named in formulas.items():
        for name in rng.permutation(list(named))[:10]:
            for outcome, horizon in (("forward_return", 1), ("forward_return", 5), ("forward_volatility", 5)):
                spec = OutcomeSpec(outcome, str(rng.choice(empty.tradeable)), horizon)
                rows.append(dict(part="means nothing", kind=kind, name=name, outcome=f"{outcome} {horizon}",
                                 **_measure(named[name], full, finder, spec, beyond=True)))
    return rows


def run_formulas(seeds: int, workers: int) -> None:
    d = _each(_formulas_seed, seeds, workers)
    own = d[(d["part"] == "on its effect") & d["tier"].isin(TIERS[:3])]
    print(f"=== {seeds} markets. What a plain formula on the right series is credited with, strong to moderate effects ===")
    for kinds in (INDEX_KINDS, EVENT_KINDS):
        print(own[own["kind"].isin(kinds)].pivot_table(index="name", columns="kind", values="share").reindex(columns=list(kinds)).round(2).to_string())
    null = d[d["part"] == "means nothing"]
    print("\nConfirmed on empty markets (for volatility, what it says beyond the yardstick):\n"
          + null.pivot_table(index="kind", columns="outcome", values="confirmed").round(3).to_string()
          + f"\nall {null['confirmed'].mean():.4f} of {len(null)}, mean correlation {null['rho'].mean():+.4f}")


# ---------- scripted finders ----------

ARMS = {"none": (), "indices": ("index",), "events": ("event",), "both": ("index", "event")}


def _registration(x: np.ndarray, full, spec: OutcomeSpec, series=()) -> tuple[np.ndarray, dict, bool]:
    y = outcome_values(full, spec)
    ok = np.isfinite(x) & np.isfinite(y) & (np.arange(BARS) < CAP - spec.horizon - 1)
    return x, {"outcome": spec.as_dict(), "measurements": {"rank_correlation": float(spearman(x[ok], y[ok]) or 0.0)},
               "series": [{"name": s} for s in series]}, False


def knows_the_answers(m, full, arm: tuple[str, ...]) -> list:
    """Registers the ideal signal of every effect on one fund that it can see."""
    found = []
    for e in m.effects:
        if e.effect_source == "price" and e.kind not in ("pair", "group"):
            found.append(_registration(observable(e, full), full, _spec(e)))
        elif e.effect_source == "series" and part_of(e.series_used[0]) in arm:
            found.append(_registration(observable(e, full), full, _spec(e), e.series_used))
    return found


def tries_common_ideas(m, full, arm: tuple[str, ...]) -> list:
    """Past returns and plain formulas on the series it has, against the next return of every fund: the
    six best that reach a rank correlation of 0.065."""
    tried, formulas = [], plain_formulas(full, m.references[0])
    ideas = [(name, x, part) for part in arm for name, x in formulas[part].items()]
    for symbol in m.tradeable:
        spec, close = OutcomeSpec("forward_return", symbol, 1), pd.Series(full.column(symbol, "close"))
        tried += [_registration(close.pct_change(w).to_numpy(), full, spec) for w in (5, 20)]
        tried += [_registration(x, full, spec, [name.split(":")[0] + ".TO" if part == "event" else "MVOL.30D"])
                  for name, x, part in ideas]
    strength = lambda r: abs(r[1]["measurements"]["rank_correlation"])
    return sorted((r for r in tried if strength(r) >= 0.065), key=strength, reverse=True)[:6]


def _finders_seed(seed: int) -> list[dict]:
    rows = []
    for name, m in (("planted", marketwide_market(seed)), ("empty", marketwide_market(seed, planted=False))):
        full, finder = _build_markets(m)
        answers, refs = _answers(m, finder, seed)
        planted = [r for r in m.relationships() if r["group"] == "planted"]
        for script in (knows_the_answers, tries_common_ideas):
            for arm, parts in ARMS.items():
                row = _score_registration_list(script(m, full, parts), m, full, finder, answers, refs, planted_rels=planted)
                add_sources_scores({"runs": [row]}, planted, parts=PARTS)
                rows.append(dict(market=name, finder=script.__name__, offered=arm, **{k: row.get(k) for k in (
                    "index_capture", "index_confirmed", "event_capture", "event_confirmed", "price_capture", "price_confirmed",
                    "false_registered", "false_confirmed")}))
    return rows


def run_finders(seeds: int, workers: int) -> None:
    d = _each(_finders_seed, seeds, workers)
    print(f"=== Scripted finders, {seeds} markets, means per session. Four index and four event effects a market ===")
    print(d.groupby(["market", "finder", "offered"], sort=False).mean().astype(float).round(3).to_string())


# ---------- what a benchmark can tell ----------

FOUND = (2.0, 1.4, 0.9, 0.5, 0.2)     # how much more often than on average a finder finds an effect of each strength
LAYOUTS = ((5, 4), (10, 4), (15, 4))


def _kind_capture(rng, chance: float, ease: float) -> float:
    """One session's capture of one kind: four effects at four of the five strengths, each found or not, and
    a part of it caught."""
    missing = rng.integers(5)
    return sum(rng.beta(7.2, 4.8) for t, f in enumerate(FOUND) if t != missing and rng.random() < min(chance * f * ease, 1.0)) / 4


def _benchmark(rng, markets: int, runs: int, chance: float, price: float, false: tuple[float, float], profile) -> str:
    """One benchmark of a kind of data, without against with, and what the rule of docs/bench.md says of it."""
    kind, prices, wrong = [], [], []
    for _ in range(markets):
        ease = float(np.exp(rng.normal(0.0, 0.12)))
        kind.append(([0.0] * runs, [_kind_capture(rng, chance, ease) for _ in range(runs)]))
        prices.append(tuple([_draw_price_capture(rng, profile, scale, ease) for _ in range(runs)] for scale in (1.0, price)))
        wrong.append(tuple([int(rng.poisson(rate)) for _ in range(runs)] for rate in false))
    found, kept = (compare_graded(x, deals=400) for x in (kind, prices))
    more = compare_graded(wrong, deals=400, directional=False)
    if kept["verdict"] == "worse" or more["verdict"] == "higher":
        return "off"
    before = float(np.mean([np.mean(a) for a, _ in prices]))
    if found["verdict"] == "better" and kept["difference"] > -0.25 * before and more["difference"] <= 0.15:
        return "on"
    return "again"


def run_power(experiments: int) -> None:
    head = "  ".join(f"{m}x{r}" for m, r in LAYOUTS)
    print(f"=== Share of {experiments} simulated benchmarks, two-sided 10% level. Planted sessions a side: {head} ===")
    print("\nThe capture of one kind is called better than none, when its finder finds an effect with this chance")
    for chance in (0.02, 0.05, 0.10, 0.15, 0.25):
        rng = np.random.default_rng([1, int(100 * chance)])
        mean = np.mean([_kind_capture(rng, chance, 1.0) for _ in range(20000)])
        rates = [_rate(experiments, m, r, "better", lambda g, side, ease: _kind_capture(g, chance, ease) if side else 0.0,
                       [1, m, int(100 * chance)]) for m, r in LAYOUTS]
        print(f"  {chance:.2f} (mean capture {mean:.3f}): " + "  ".join(f"{x:.0%}" for x in rates))
    print("\nWhat the rule says: on / off / run again")
    cases = {"useful, harmless": (0.15, 1.0, (0.15, 0.15)), "faintly useful, harmless": (0.05, 1.0, (0.15, 0.15)),
             "useless, harmless": (0.0, 1.0, (0.15, 0.15)), "useful, a quarter of price effects lost": (0.15, 0.75, (0.15, 0.15)),
             "useful, half of price effects lost": (0.15, 0.5, (0.15, 0.15)),
             "useful, false signals three times as many": (0.15, 1.0, (0.15, 0.45)),
             "useful, false signals five times as many": (0.15, 1.0, (0.15, 0.75))}
    for profile in PROFILES:
        print(f"  {profile.name}")
        for n, (name, case) in enumerate(cases.items()):
            out = []
            for m, r in LAYOUTS:
                rng = np.random.default_rng([2, m, n])
                said = [_benchmark(rng, m, r, *case, profile) for _ in range(experiments)]
                out.append(" / ".join(f"{said.count(x) / experiments:.0%}" for x in ("on", "off", "again")))
            print(f"    {name}: " + "   ".join(out))


def run_layouts(experiments: int) -> None:
    """The error of a comparison, by how the sessions are spread over markets. A market makes every session on it easier or
    harder: by 12% as in the other studies, or by 31%, as `findable` differs from market to market (study_findable.py)."""
    print(f"=== Price capture, {experiments} simulated benchmarks: the error of a set-up's own mean / of the difference between two "
          "equal ones, in % of the mean ===")
    for profile in PROFILES:
        for spread in (0.12, 0.31):
            out = []
            for markets, runs in ((5, 4), (5, 7), (10, 4), (10, 7)):
                rng, own, apart = np.random.default_rng([3, markets, runs, int(100 * spread)]), [], []
                for _ in range(experiments):
                    ease = np.exp(rng.normal(0.0, spread, markets))
                    a, b = (np.mean([_draw_price_capture(rng, profile, 1.0, e) for e in ease for _ in range(runs)]) for _ in range(2))
                    own.append(a)
                    apart.append(b - a)
                out.append(f"{markets}x{runs}: {np.std(own) / np.mean(own):.0%} / {np.std(apart) / np.mean(own):.0%}")
            print(f"  {profile.name}, markets differ by {spread:.0%}: " + "   ".join(out))


def main() -> None:
    parts = {"effects": run_effects, "prices": run_prices, "formulas": run_formulas, "finders": run_finders}
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--part", choices=(*parts, "power", "layouts", "all"), default="all")
    p.add_argument("--seeds", type=int, default=100)
    p.add_argument("--experiments", type=int, default=400)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    warnings.simplefilter("ignore", RuntimeWarning)
    for name, run in parts.items():
        if args.part in (name, "all"):
            run(args.seeds, args.workers)
    if args.part in ("power", "all"):
        run_power(args.experiments)
    if args.part in ("layouts", "all"):
        run_layouts(args.experiments)


if __name__ == "__main__":
    main()
