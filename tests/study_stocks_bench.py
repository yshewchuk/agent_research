"""What the stocks benchmark (`--suite stocks`) can and cannot show, measured on its own markets.

No model is called and no real data is read. Each part takes a few minutes with three workers:

    uv run python -m tests.study_stocks_bench --part effects     # planted strengths, and the empty markets
    uv run python -m tests.study_stocks_bench --part prices      # what fund prices tell of the group effects
    uv run python -m tests.study_stocks_bench --part formulas    # one formula for all, near misses, numbers that mean nothing
    uv run python -m tests.study_stocks_bench --part finders     # scripted finders, with and without the tool
    uv run python -m tests.study_stocks_bench --part power       # what 24 sessions a side can tell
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
from engine.agents.graded_market import _bars_of
from engine.agents.graded_scorecard import compare_graded
from engine.agents.scoring import capture, load_answers, reference_series
from engine.agents.sources_market import PRICE_KINDS, observable
from engine.agents.sources_scorecard import add_sources_scores
from engine.agents.stocks_market import (HABITS, STOCK_KINDS, STOCK_TIERS, daily_number, held_against_past, number_code,
                                         stocks_market)
from engine.groups import daily_correlations
from engine.measure import partial_spearman, spearman
from engine.outcomes import OutcomeSpec, baseline_values, outcome_values
from engine.runner import JobData
from tests.study_sources_bench import (BARS, CAP, HELD_BACK, PROFILES, _confirm_single, _draw_price_capture,
                                       _score_registration_list, fit_price_only_ridge, strong_price_feature_matrix)

# What anyone might try first, beside the fifteen numbers.
COMMON = {
    "average return": ("finite(s.close_return)", "s.close_return", "mean"),
    "share that rose": ("finite(s.close_return)", "s.close_return", "share_positive"),
    "average size of a move": ("finite(s.close_return)", "abs(s.close_return)", "mean"),
    "average volume against its own past": ("s.volume > 0", "log(s.volume / lag(mean(s.volume, 20), 1))", "mean"),
    "share above their 50-day average": ("finite(mean(s.close, 50))", "s.close - mean(s.close, 50)", "share_positive"),
}


def _codes() -> dict[str, dict]:
    codes = {f"{kind} {version}": number_code(kind, version) for kind, version in HABITS}
    for name, (select, value, combine) in COMMON.items():
        codes[name] = {"code": f"def select(s): return {select}\ndef value(s): return {value}", "combine": combine}
    return codes


def _views(m):
    """The market with every bar, and as a finder sees it."""
    last = m.days[CAP - 1].astype("datetime64[D]").item()
    return [JobData.from_frames(bars, m.splits, m.dividends, "real").market()
            for bars in (m.bars, m.bars[m.bars["date"] <= last])]


def _spec(e) -> OutcomeSpec:
    return OutcomeSpec(e.predicts, e.target, e.horizon, e.funds[1] if e.funds else None)


def _groups(m) -> list:
    return [e for e in m.effects if e.effect_source == "stocks"]


def _measure(x: np.ndarray, full, finder, spec: OutcomeSpec, *, beyond: bool = False) -> dict:
    """The rank correlation on all bars and on the held-back ones, for volatility and volume beyond the
    engine's yardstick, and whether the engine would confirm the signal. With `beyond` it is asked to
    confirm only what the signal says beyond that yardstick."""
    y, at, own = outcome_values(full, spec), np.arange(BARS), spec.kind in ("forward_volatility", "forward_volume")
    base = baseline_values(full, spec) if own else np.zeros(BARS)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(base)
    seen, held = ok & (at < CAP - spec.horizon - 1), ok & (at >= CAP)
    plain = lambda part: spearman(x[part], y[part])
    rho = (lambda part: partial_spearman(x[part], y[part], [base[part]])) if own else plain
    asked = rho if beyond else plain
    return {"rho": rho(ok), "held_back": rho(held),
            "confirmed": _confirm_single(x, finder, full, spec, asked(seen), asked(held), excess=beyond and own)}


def _each(fn, seeds: int, workers: int) -> pd.DataFrame:
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return pd.DataFrame([row for rows in pool.map(fn, range(seeds)) for row in rows])


# ---------- the planted strengths ----------

def _effects_seed(seed: int) -> list[dict]:
    rows, planted = [], stocks_market(seed)
    for name, m in (("planted", planted), ("empty", stocks_market(seed, planted=False))):
        full, finder = _views(m)
        for e in _groups(planted):
            x = held_against_past(planted.numbers[e.id], e.sign)
            rows.append(dict(market=name, tier=e.tier, kind=e.kind, outcome=e.predicts, **_measure(x, full, finder, _spec(e))))
    return rows


def run_effects(seeds: int, workers: int) -> None:
    d = _each(_effects_seed, seeds, workers)
    planted, empty = d[d["market"] == "planted"], d[d["market"] == "empty"]
    print(f"=== {seeds} markets, {len(planted)} group effects ===")
    for by in ("outcome", "kind"):
        print(planted.pivot_table(index=by, columns="tier", values=["rho", "confirmed"])
              .reindex(columns=STOCK_TIERS, level=1).round(3).to_string())
    print(f"Empty markets: mean {empty['rho'].mean():+.4f}, confirmed {empty['confirmed'].mean():.1%}")


# ---------- what prices tell ----------

def crowd_features(market, funds: list[str]) -> np.ndarray:
    """What the funds' own bars tell of a day for the whole market: its moves overnight and in the session,
    their size, their products and yesterday's, the spread between funds, and trading."""
    bars = {s: _bars_of(market, s) for s in funds}
    night, day = (np.array([b[k] for b in bars.values()]) for k in (9, 5))
    volume = np.log(np.maximum(np.array([b[4] for b in bars.values()]), 1.0))
    moves = night + day
    n, d, m, v = night.mean(axis=0), day.mean(axis=0), moves.mean(axis=0), volume.mean(axis=0)
    back = lambda a: np.r_[np.nan, a[:-1]]
    return np.column_stack([n, d, m, np.abs(n), np.abs(d), np.abs(m), n * d, np.sign(n * d), m * back(m), np.sign(m * back(m)),
                            back(m), (moves > 0).mean(axis=0), moves.std(axis=0), night.std(axis=0), v, back(v), np.sign(m) * v])


def _prices_seed(seed: int) -> list[dict]:
    m = stocks_market(seed)
    full, finder = _views(m)
    crowd, rows = crowd_features(full, m.tradeable), []
    for e in _groups(m):
        spec = _spec(e)
        x = np.column_stack([strong_price_feature_matrix(full, e.target, m.references), crowd])
        end, shift = CAP - e.horizon - 1, m.hidden[e.id]
        for model, aim in (("fitted to the outcome", outcome_values(full, spec)), ("fitted to the effect itself", shift)):
            guess = fit_price_only_ridge(x, aim, end)
            rows.append(dict(model=model, kind=e.kind, version=e.version, tier=e.tier,
                             share=capture(guess[CAP:], shift[CAP:], 1.0), **_measure(guess, full, finder, spec, beyond=True)))
    return rows


def run_prices(seeds: int, workers: int) -> None:
    d = _each(_prices_seed, seeds, workers)
    print(f"=== {seeds} markets: a regression on 39 price and volume features, fitted on the visible bars. `share` is the share "
          "of the effect it catches on the held-back bars ===")
    print(d.groupby("model")[["share", "held_back", "confirmed"]].mean().round(4).to_string())
    print(d.pivot_table(index=["kind", "version"], columns="model", values="share").round(3).to_string())


# ---------- one formula for all, near misses, and numbers that mean nothing ----------

def _formulas_seed(seed: int) -> list[dict]:
    m, empty, rows = stocks_market(seed), stocks_market(seed, planted=False), []
    numbers = {name: daily_number(m.table, m.days, code) for name, code in _codes().items()}
    signals = {name: held_against_past(x) for name, x in numbers.items()}

    def share(x, e):
        shift = m.hidden[e.id]
        ok = np.isfinite(x)
        return capture(x, shift, np.sign(spearman(x[ok], shift[ok]) or 1.0))

    for e in _groups(m):
        right = f"{e.kind} {e.version}"
        rows += [dict(part="one for all", name=name, share=share(x, e), right=name == right) for name, x in signals.items()]
        raw = pd.Series(numbers[right])
        for name, x in (("its plain level", raw), ("against its last 20 days", (raw - raw.rolling(20).mean()) / raw.rolling(20).std()),
                        ("against its last 120 days", (raw - raw.rolling(120).mean()) / raw.rolling(120).std()),
                        ("its average over 3 days", raw.rolling(3).mean())):
            rows.append(dict(part="near miss", name=name, share=share(x.to_numpy(), e)))
    full, finder = _views(empty)
    rng = np.random.default_rng([seed, 11])
    for name, x in signals.items():
        for kind, horizon in (("forward_return", 1), ("forward_return", 5), ("forward_volatility", 5), ("forward_volume", 5)):
            spec = OutcomeSpec(kind, str(rng.choice(empty.tradeable)), horizon)
            rows.append(dict(part="means nothing", name=name, outcome=f"{kind} {horizon}", **_measure(x, full, finder, spec)))
    return rows


def run_formulas(seeds: int, workers: int) -> None:
    d = _each(_formulas_seed, seeds, workers)
    one = d[d["part"] == "one for all"]
    print(f"=== {seeds} markets. Share of an effect that each number catches: on average over all effects, and on those not its own ===")
    print(pd.DataFrame({"all": one.groupby("name")["share"].mean(), "not its own": one[~one["right"].astype(bool)].groupby("name")["share"].mean(),
                        "caught in part": one.groupby("name")["share"].agg(lambda x: (x >= 0.10).mean())}).round(3)
          .sort_values("all", ascending=False).to_string())
    print("\nThe right number, used otherwise:\n" + d[d["part"] == "near miss"].groupby("name")["share"].mean().round(3).to_string())
    null = d[d["part"] == "means nothing"]
    print("\nConfirmed on empty markets, by outcome:\n" + null.groupby("outcome")["confirmed"].mean().round(4).to_string()
          + f"\nall {null['confirmed'].mean():.4f}; by number from {null.groupby('name')['confirmed'].mean().min():.3f} "
          f"to {null.groupby('name')['confirmed'].mean().max():.3f}")


# ---------- scripted finders ----------

def _registration(x: np.ndarray, full, outcome: dict, *, stocks: bool = False) -> tuple[np.ndarray, dict, bool]:
    y = outcome_values(full, OutcomeSpec(outcome["kind"], outcome["symbol"], outcome["horizon"], outcome.get("symbol_b")))
    ok = np.isfinite(x) & np.isfinite(y) & (np.arange(BARS) < CAP - outcome["horizon"] - 1)
    card = {"outcome": outcome, "measurements": {"rank_correlation": float(spearman(x[ok], y[ok]) or 0.0)}}
    return x, dict(card, series=[{"name": "SG"}], stock_groups={"SG": {}}) if stocks else dict(card, series=[]), False


def knows_the_answers(m, full, finder, numbers: dict | None) -> list:
    found = []
    for e in m.effects:
        if e.effect_source == "stocks":
            if numbers is not None:
                found.append(_registration(held_against_past(m.numbers[e.id], e.sign), full, _spec(e).as_dict(), stocks=True))
        elif e.kind == "group":
            symbols, seen = sorted(e.funds), observable(e, full)
            x = np.column_stack([seen[s] for s in symbols])
            y = np.column_stack([outcome_values(full, OutcomeSpec("forward_return", s, 1)) for s in symbols])
            rho = float(daily_correlations(x[:CAP - 2], y[:CAP - 2]).mean())
            found.append((x, {"outcome": {"kind": "forward_group_return", "symbols": symbols, "horizon": 1}, "series": [],
                              "measurements": {"rank_correlation": rho}}, True))
        else:
            two = {"kind": "forward_relative_return", "symbol_b": e.funds[1]} if e.kind == "pair" else {"kind": "forward_return"}
            found.append(_registration(observable(e, full), full, dict(two, symbol=e.target, horizon=e.horizon)))
    return found


def tries_common_ideas(m, full, finder, numbers: dict | None) -> list:
    """Each fund's own past return, and five common numbers over stocks, against the next return of every
    fund: the six best that reach a rank correlation of 0.065."""
    tried = []
    for symbol in m.tradeable:
        close, outcome = pd.Series(full.column(symbol, "close")), {"kind": "forward_return", "symbol": symbol, "horizon": 1}
        tried += [_registration(close.pct_change(w, fill_method=None).to_numpy(), full, outcome) for w in (5, 20)]
        tried += [_registration(held_against_past(x), full, outcome, stocks=True) for x in (numbers or {}).values()]
    strength = lambda r: abs(r[1]["measurements"]["rank_correlation"])
    return sorted((r for r in tried if strength(r) >= 0.065), key=strength, reverse=True)[:6]


def _finders_seed(seed: int) -> list[dict]:
    rows = []
    for name, m in (("planted", stocks_market(seed)), ("empty", stocks_market(seed, planted=False))):
        full, finder = _views(m)
        with TemporaryDirectory() as folder:
            answers = load_answers(write_answers(Path(folder) / "key", m, seed, HELD_BACK, None))
        refs = {r.id: reference_series(finder, r, answers.windows, answers.hidden) for r in answers.relationships}
        planted = [r for r in m.relationships() if r["group"] == "planted"]
        common = {n: daily_number(m.table, m.days, code) for n, code in _codes().items() if n in COMMON}
        for script in (knows_the_answers, tries_common_ideas):
            for numbers in (None, common):
                row = _score_registration_list(script(m, full, finder, numbers), m, full, finder, answers, refs, planted_rels=planted)
                add_sources_scores({"runs": [row]}, planted, source_family="stocks")
                rows.append(dict(market=name, finder=script.__name__, tool=numbers is not None, **{
                    k: row.get(k) for k in ("stocks_capture", "stocks_confirmed", "price_capture", "price_confirmed",
                                            "false_registered", "false_confirmed")}))
    return rows


def run_finders(seeds: int, workers: int) -> None:
    d = _each(_finders_seed, seeds, workers)
    print(f"=== Scripted finders, {seeds} markets, means per session ===")
    print(d.groupby(["market", "finder", "tool"]).mean().astype(float).round(3).to_string())


# ---------- what a benchmark can tell ----------

FOUND = (1.3, 1.0, 0.7)         # how much more often than on average a finder finds the strong, clear and moderate effect


def _group_capture(rng, chance: float) -> float:
    """One session's group capture: it finds each of the three effects or not, and catches a part of what it finds."""
    return sum(rng.beta(7.2, 4.8) for f in FOUND if rng.random() < min(chance * f, 1.0)) / 3


def _rate(experiments: int, markets: int, runs: int, want: str, draw, seed, directional=True) -> float:
    rng, hits = np.random.default_rng(seed), 0
    for _ in range(experiments):
        pairs = []
        for _ in range(markets):
            ease = float(np.exp(rng.normal(0.0, 0.12)))
            pairs.append(tuple([draw(rng, side, ease) for _ in range(runs)] for side in (0, 1)))
        verdict = compare_graded(pairs, deals=500, directional=directional)["verdict"]
        hits += verdict == want if want else verdict != "cannot tell"
    return hits / experiments


def run_power(experiments: int) -> None:
    layouts = [(5, 4), (10, 4), (15, 4), (25, 4)]
    print(f"=== Share of {experiments} simulated benchmarks that say so, at the two-sided 10% level. {', '.join(f'{m}x{r}' for m, r in layouts)} "
          "planted sessions a side; 5x4 is the default (24 a side with the empty market) ===")
    print("\nGroup capture, none without the tool against a finder that finds each effect with this chance")
    for chance in (0.02, 0.05, 0.10, 0.15, 0.20, 0.30):
        rng = np.random.default_rng(1)
        mean = np.mean([_group_capture(rng, chance) for _ in range(20000)])
        rates = [_rate(experiments, m, r, "better", lambda g, side, ease: _group_capture(g, chance * ease) if side else 0.0, [1, m, int(chance * 100)])
                 for m, r in layouts]
        print(f"  {chance:.2f} (mean capture {mean:.3f}): " + "  ".join(f"{x:.0%}" for x in rates))
    print("\nGroup capture, two versions that both have the tool; the first finds each effect with chance 0.20")
    for scale, want in ((1.0, ""), (1.5, "better"), (2.0, "better"), (0.5, "worse")):
        rates = [_rate(experiments, m, r, want, lambda g, side, ease: _group_capture(g, 0.20 * ease * (scale if side else 1.0)), [2, m, int(scale * 100)])
                 for m, r in layouts]
        print(f"  x{scale}: " + "  ".join(f"{x:.0%}" for x in rates))
    print("\nPrice capture, the finders of the sources study")
    for profile in PROFILES:
        for scale, want in ((1.0, ""), (0.75, "worse"), (0.5, "worse"), (0.25, "worse")):
            rates = [_rate(experiments, m, r, want, lambda g, side, ease: _draw_price_capture(g, profile, scale if side else 1.0, ease),
                           [3, m, int(scale * 100)]) for m, r in layouts]
            print(f"  {profile.name} x{scale}: " + "  ".join(f"{x:.0%}" for x in rates))
    print("\nFalse signals confirmed per session, planted markets")
    for before, after in ((0.10, 0.10), (0.10, 0.30), (0.10, 0.50), (0.25, 0.25), (0.25, 0.50), (0.25, 0.75), (0.25, 1.00)):
        want = "higher" if after > before else ""
        rates = [_rate(experiments, m, r, want, lambda g, side, ease: int(g.poisson((after if side else before) * ease)),
                       [4, m, int(after * 100)], directional=False) for m, r in layouts]
        print(f"  {before} to {after}: " + "  ".join(f"{x:.0%}" for x in rates))


def main() -> None:
    parts = {"effects": run_effects, "prices": run_prices, "formulas": run_formulas, "finders": run_finders}
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--part", choices=(*parts, "power", "all"), default="all")
    p.add_argument("--seeds", type=int, default=60)
    p.add_argument("--experiments", type=int, default=400)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    warnings.simplefilter("ignore", RuntimeWarning)
    for name, run in parts.items():
        if args.part in (name, "all"):
            run(args.seeds, args.workers)
    if args.part in ("power", "all"):
        run_power(args.experiments)


if __name__ == "__main__":
    main()
