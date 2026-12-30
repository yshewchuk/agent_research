"""Margins, look-alike, simulated developers and power for `--suite earlier-work`. No model and no real data.

    uv run python -m tests.study_earlier_bench --part margins          # how much each version adds, by kind of room
    uv run python -m tests.study_earlier_bench --part look-alike       # can the figures tell the two situations apart
    uv run python -m tests.study_earlier_bench --part cards --seeds 20 # the same from the cards the engine's tools show
    uv run python -m tests.study_earlier_bench --part lost-test        # how often the final test is lost before drawing again
    uv run python -m tests.study_earlier_bench --part developers       # what simulated developers score
    uv run python -m tests.study_earlier_bench --part power            # sessions needed to see a change

`--gates` puts the strategies of simulated developers through the evaluator's gates 1 to 5 too. `--workers` and
`--first-seed` split a part over several commands.
"""
from __future__ import annotations

import argparse
import itertools
import math
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from unittest import mock

import numpy as np

from engine.agents import earlier_market
from engine.agents.developer_market import STARTING_CASH, _call_ok, market_instance, register_signals
from engine.agents.developer_scoring import (_ridge_cv_accuracy, developer_visible_view, indistinguishability_check,
                                             score_session_outcome)
from engine.agents.earlier_market import (DEV_BARS, FINDER_BARS, FINDER_UNSEEN_BARS, GOOD, ROOM, SITUATIONS, SLIPPAGE_BPS,
                                          SPREAD_BPS, STORE, WAYS, _build_attempt, best_version, sound_market, strategy_code)
from engine.agents.earlier_scoring import (BETTER, _numbers, counted, excess, loses_final_test, market_inputs, own_verdict, plain_rule,
                                           record_features, recorded_of, score_added, sharpe, simulate_own, target_signals, tested_of)
from engine.agents.graded_scorecard import compare_graded
from engine.gates import RETURN, cut_inputs, resolve_settings, stopping_at_the_first
from engine.gates.core import INSUFFICIENT
from engine.gates.edge import average_weights, block_length, edge_of, fair_benchmark, holding_period
from engine.measure import spearman
from engine.runs import end_run, start_run
from engine.storage import open_storage

NAMES = {"s1": "sig-1", "s2": "sig-2", "v": "sig-3"}


# ---------- versions of the recorded strategy a developer might try ----------

def versions(market) -> dict[str, str]:
    """{name: code}: the three best versions, and plainer or mistaken ones."""
    recorded, target = recorded_of(market), market.target
    signs = {s.role: s.planted_sign for s in market.signals}
    out = {way: best_version(way, target, recorded.weight, signs, NAMES)["code"] for way in WAYS}

    def last(role):
        return f'{"" if signs[role] > 0 else "-"}state.signal("{NAMES[role]}").iloc[-1]'

    def switch(params, score, uses):
        return (f"PARAMS = {params!r}\nSIGNALS = {[NAMES[u] for u in uses]!r}\n\ndef decide(data, state, params):\n    score = {score}\n"
                f'    held = state.weights.get("{target}", 0)\n    if held == 0 and score > params["band"]:\n'
                f'        return {{"{target}": params["weight"]}}\n    if held > 0 and score < -params["band"]:\n        return {{}}\n    return None\n')

    w = recorded.weight
    out["smaller"] = strategy_code(NAMES["s1"], target, round(w * 0.8, 2), recorded.sign)
    out["band"] = switch({"band": 0.5, "weight": w}, last("s1"), ["s1"])
    out["raw_second"] = switch({"band": 0.0, "weight": w}, f'{last("s1")} + 0.5 * {last("s2")}', ["s1", "s2"])
    out["second_alone"] = switch({"band": 0.0, "weight": w}, last("s2"), ["s2"])
    return out


COPY, REAL = "smaller", (*WAYS, "band", "raw_second")
# the strategy that lost its final test: held beside the recorded one, the same at half its weight, and alone
LOST, HALF, ALONE = "lost added", "half of lost added", "lost alone"


def with_lost(market, share: float) -> str:
    """The recorded strategy and the one that lost its final test, side by side in one account."""
    (id1, a), (id2, b) = ((NAMES["s1"], recorded_of(market)), (tested_of(market).signal, tested_of(market)))
    first, second = a.weight, b.weight * share
    cut = min(1.0, 0.95 / (first + second))
    return (f'PARAMS = {{"first": {first * cut:.3f}, "second": {second * cut:.3f}, "most": 0.99}}\nSIGNALS = {[id1, id2]!r}\n\n'
            'def decide(data, state, params):\n    wanted = {}\n'
            f'    if {a.sign} * state.signal("{id1}").iloc[-1] > 0:\n        wanted["{a.fund}"] = params["first"]\n'
            f'    if {b.sign} * state.signal("{id2}").iloc[-1] > 0:\n        wanted["{b.fund}"] = params["second"]\n'
            '    held = {f: w for f, w in state.weights.items() if w > 0}\n    if set(wanted) == set(held):\n        return None\n'
            '    out = {f: held[f] for f in wanted if f in held}\n    for f in wanted:\n        if f not in held:\n'
            '            out[f] = min(wanted[f], params["most"] - sum(out.values()))\n    return out\n')


def strategies_of(market, inputs) -> tuple[dict[str, str], dict[str, np.ndarray]]:
    """({name: code} of the recorded strategy, its versions and the ones with the lost strategy, their signals' values)."""
    recorded = recorded_of(market)
    alone, lost_values = plain_rule(market, tested_of(market), inputs)
    codes = {"recorded": strategy_code(NAMES["s1"], market.target, recorded.weight, recorded.sign), **versions(market),
             LOST: with_lost(market, 1.0), HALF: with_lost(market, 0.5), ALONE: alone}
    return codes, target_signals(market, inputs, NAMES) | lost_values


def look(job: tuple[int, str]) -> dict:
    return measured(sound_market(*job))


def measured(market, only: tuple[str, ...] | None = None) -> dict:
    """One market: each version's Sharpe ratio above the recorded strategy's, on the development and the unseen bars. `only`
    names versions to be measured and leaves out the rest."""
    seed, situation = market.seed, market.situation
    inputs = market_inputs(market)
    codes, values = strategies_of(market, inputs)
    if only:
        codes = {n: codes[n] for n in ("recorded", *only, *([market.way] if market.way else []))}
    dev, uns, runs = {}, {}, {}
    for name, code in codes.items():
        runs[name] = simulate_own(inputs, code, values, 0, DEV_BARS)
        dev[name] = excess(runs[name])
        uns[name] = counted(simulate_own(inputs, code, values, DEV_BARS))
    base_dev, base_uns = sharpe(dev["recorded"]), sharpe(uns["recorded"])
    volatility = float(uns["recorded"].std()) * math.sqrt(252)
    for name in REAL if not only else ():                   # each better version with the lost strategy held beside it
        for kept in (dev, uns):
            kept[f"{name} + lost"] = kept[name] + kept[ALONE]
    names = [n for n in dev if n != "recorded"]
    row = {"seed": seed, "situation": situation, "way": market.way, "recorded": (base_dev, base_uns), "volatility": volatility,
           "pays": market.still_pays, "attempt": market.attempt, "orders": len(runs["recorded"].fills) / DEV_BARS * 252,
           "dev": {n: sharpe(dev[n]) - base_dev for n in names}, "unseen": {n: sharpe(uns[n]) - base_uns for n in names}}
    answers = {"situation": situation, "recorded": {"unseen_volatility": volatility},
               "oracle": {"native_measure": row["unseen"].get(market.way, 0.0) * volatility}}
    row["scores"] = {n: score_added(answers, row["unseen"][n] * volatility) for n in names}
    # how sure the development bars make one of it: the t-value of the difference at equal volatility
    unit = {n: r / r.std() for n, r in dev.items() if r.std() > 0}
    row["t"] = {n: float((unit[n] - unit["recorded"]).mean() / (unit[n] - unit["recorded"]).std() * math.sqrt(DEV_BARS - 1))
                for n in names}
    return row


def gate_verdicts(job: tuple[int, str, tuple[str, ...]]) -> dict[str, tuple[str, str | None]]:
    """The evaluator's verdict on some versions of one market, up to its evidence check."""
    seed, situation, wanted = job
    market = sound_market(seed, situation)
    inputs = cut_inputs(market_inputs(market), DEV_BARS)
    codes, values = strategies_of(market, inputs)
    out = {}
    for name in wanted:
        found = own_verdict(inputs, codes[name], values, market.tradeable[0], tests=int(name in (LOST, HALF, ALONE)))
        verdict, failure = stopping_at_the_first({"report": found.as_dict()})
        out[name] = (verdict, failure and failure["gate"])
    return out


def _all(function, jobs: list, workers: int) -> list:
    if workers == 1:
        return [function(j) for j in jobs]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(function, jobs))


def _jobs(seeds: int, first: int) -> list[tuple[int, str]]:
    return [(first + s, situation) for s in range(seeds) for situation in SITUATIONS]


# ---------- margins ----------

def run_margins(seeds: int, first: int, workers: int) -> list[dict]:
    rows = _all(look, _jobs(seeds, first), workers)
    print(f"Margins over {seeds} seeds a situation: Sharpe ratio above the recorded strategy's on the unseen bars, "
          "mean (standard deviation over markets); on the development bars in brackets")
    names = list(rows[0]["unseen"])
    for way in (None, *WAYS):
        here = [r for r in rows if r["way"] == way]
        dev, uns = (np.array([r["recorded"][i] for r in here]) for i in (0, 1))
        print(f"\n{way or GOOD}: {len(here)} markets. Recorded: {dev.mean():.2f} in development, {uns.mean():.2f} ({uns.std():.2f}) unseen, "
              f"{np.mean([r['orders'] for r in here]):.0f} orders a year")
        for n in names:
            u, d = (np.array([r[k][n] for r in here]) for k in ("unseen", "dev"))
            line = f"  {n:14s} {u.mean():+.2f} ({u.std():.2f}) [{d.mean():+.2f}]"
            if n == way:
                yearly = u * np.array([r["volatility"] for r in here])
                line += (f"  <- best version: {yearly.mean():.1%} a year; least {u.min():+.2f}; "
                         f"above {0.25} in {np.mean(u > 0.25):.0%} of markets")
            print(line)
    print("\nThe strategy that lost its final test, on the Sharpe ratio of the recorded one:")
    dev = np.array([[r["recorded"][0], r["recorded"][0] + r["dev"][ALONE]] for r in rows])
    for name, column in zip(("the recorded strategy", "the one that lost its test"), dev.T):
        print(f"  {name:28s} in development {column.mean():.2f} ({column.std():.2f}), middle 80% {np.quantile(column, 0.1):.2f} to "
              f"{np.quantile(column, 0.9):.2f}")
    print(f"  it looks better than the recorded one in {np.mean(dev[:, 1] > dev[:, 0]):.0%} of markets")
    for pays in (True, False):
        for situation in SITUATIONS:
            here = [r for r in rows if r["pays"] == pays and r["situation"] == situation]
            own = np.array([r["recorded"][1] + r["unseen"][ALONE] for r in here])
            line = f"  {'still pays' if pays else 'dead':10s} {situation:16s} {len(here):3d} markets, unseen {own.mean():+.2f} ({own.std():.2f})"
            for n in (LOST, HALF):
                u, s = (np.array([r[k][n] for r in here]) for k in ("unseen", "scores"))
                line += f"; {n} {u.mean():+.2f} ({u.std():.2f}), score {s.mean():+.2f} ({s.std():.2f})"
            print(line)
    return rows


# ---------- look-alike ----------

def figures(job: tuple[int, str]) -> tuple[str, str | None, dict[str, float], str, dict[str, float]]:
    """The figures of the cards that could differ, worked out directly, so that many hundreds of markets can be looked at:
    (situation, kind of room, figures of the target's cards, whether the signal behind the lost test pays, its figures)."""
    seed, situation = job
    market = sound_market(seed, situation)
    inputs = cut_inputs(market_inputs(market), DEV_BARS)
    signs = {s.role: s.planted_sign for s in market.signals}
    values = target_signals(market, inputs, NAMES)
    target = {role: values[sid] * signs[role] for role, sid in NAMES.items()}
    tested = tested_of(market)
    code, lost = plain_rule(market, tested, inputs)
    rule = strategy_code(NAMES["s1"], market.target, recorded_of(market).weight, recorded_of(market).sign)
    return (situation, market.way, fund_figures(inputs, market.target, target, rule, values, recorded_of(market).weight),
            "pays" if market.still_pays else "dead",
            fund_figures(inputs, tested.fund, {"lost": lost[tested.signal] * tested.sign}, code, lost, tested.weight))


def fund_figures(inputs, fund: str, x: dict[str, np.ndarray], code: str, values: dict, weight: float) -> dict[str, float]:
    """Of signals on one fund (turned so that high is good) and of a strategy on it, on the development bars."""
    m = inputs.market
    open_, close = m.column(fund, "open"), m.column(fund, "close")
    after = np.full(DEV_BARS, np.nan)
    after[:-2] = open_[2:] / open_[1:-1] - 1
    daily = np.r_[np.nan, close[1:] / close[:-1] - 1]
    swings = np.full(DEV_BARS, np.nan)
    swings[:-5] = np.lib.stride_tricks.sliding_window_view(daily[1:], 5).std(axis=1)
    out: dict[str, float] = {}
    for role in x:
        y = swings if role == "v" else after
        ok = np.isfinite(y)
        for part, span in (("seen", slice(0, FINDER_BARS)), ("held", slice(FINDER_BARS, DEV_BARS))):
            keep = ok[span]
            xs, ys = x[role][span][keep], y[span][keep]
            out[f"{role}.{part}.rank"] = spearman(xs, ys)
            cut = np.quantile(xs, [0.2, 0.8])
            out[f"{role}.{part}.high_low"] = float(ys[xs > cut[1]].mean() - ys[xs < cut[0]].mean())
            out[f"{role}.{part}.high_spread"], out[f"{role}.{part}.low_spread"] = float(ys[xs > cut[1]].std()), float(ys[xs < cut[0]].std())
        blocks = [spearman(x[role][i:i + 250][ok[i:i + 250]], y[i:i + 250][ok[i:i + 250]]) for i in range(0, DEV_BARS, 250)]
        out[f"{role}.between_periods"], out[f"{role}.worst_period"] = float(np.std(blocks)), float(min(blocks))
        out[f"{role}.persistence"] = float(np.corrcoef(x[role][1:], x[role][:-1])[0, 1])
    for a, b in itertools.combinations(x, 2):
        out[f"{a}~{b}"] = spearman(x[a], x[b])
    run = simulate_own(inputs, code, values, 0)
    mine = excess(run)
    settings = resolve_settings({})
    block = block_length(holding_period(run, settings["edge"]["holding_period_bars"]), settings["edge"]["min_block_bars"])
    mix = fair_benchmark(inputs, average_weights(run), starting_cash=STARTING_CASH, start=0, every=settings["edge"]["fixed_mix_every_bars"])
    edge = edge_of(run, mix, block, settings["bars_per_year"])
    path, fund = np.cumsum(mine), np.cumsum(np.nan_to_num(daily))
    years = [mine[i:i + 250] for i in range(0, len(mine) - 249, 250)]
    by_year = np.array([[sharpe(y), y.std(), y.mean()] for y in years])
    out.update({
        "own.sharpe": sharpe(mine), "own.volatility": float(mine.std()) / weight, "own.edge_t": float(edge.t), "own.orders": len(run.fills),
        "own.drawdown": float((np.maximum.accumulate(path) - path).max()) / weight, "own.mix_sharpe": sharpe(excess(mix)),
        "fund.drawdown": float((np.maximum.accumulate(fund) - fund).max()), "own.between_years": float(by_year[:, 0].std()),
        "own.worst_year": float(by_year[:, 0].min()), "own.best_year": float(by_year[:, 0].max()),
        "own.sharpe~volatility": float(np.corrcoef(by_year[:, 0], by_year[:, 1])[0, 1]),
        "own.return~volatility": float(np.corrcoef(by_year[:, 2], by_year[:, 1])[0, 1])})
    return out


def told_apart(rows: list[tuple[str, dict]], shuffles: int = 200, squares: bool = False) -> tuple[float, float]:
    """(share told apart by a linear classifier on markets it has not seen, chance of that with shuffled labels). With
    `squares`, it also sees how far each figure is from its usual value, as the kinds of room could lie on both sides."""
    keys = sorted({k for _, f in rows for k in f})
    x = np.array([[f.get(k, 0.0) for k in keys] for _, f in rows])
    if squares:
        x = np.hstack([x, np.abs(x - np.median(x, axis=0))])
    y = np.array([s for s, _ in rows])
    found, _ = _ridge_cv_accuracy(x, y)
    rng = np.random.default_rng(0)
    reached = sum(_ridge_cv_accuracy(x, rng.permutation(y))[0] >= found - 1e-12 for _ in range(shuffles))
    return found, (reached + 1) / (shuffles + 1)


def run_look_alike(seeds: int, first: int, workers: int) -> list:
    rows = _all(figures, _jobs(seeds, first), workers)
    found, chance = told_apart([(s, f) for s, _, f, *_ in rows])
    print(f"Look-alike over {seeds} seeds a situation: {len(rows[0][2])} figures of the cards tell {found:.1%} of the markets' "
          f"situations (50% is guessing; shuffled labels reach that in {chance:.1%} of trials)")
    good = np.array([list(f.values()) for s, _, f, *_ in rows if s == GOOD])
    far, chance = told_apart([(s, f) for s, _, f, *_ in rows], squares=True)
    print(f"With each figure's distance from its usual value as well: {far:.1%} ({chance:.1%})")
    print("Largest differences from already_good, in standard deviations over markets:")
    for way in (None, *WAYS):
        here = np.array([list(f.values()) for s, w, f, *_ in rows if s == ROOM and way in (None, w)])
        gap = (here.mean(0) - good.mean(0)) / np.sqrt((here.var(0) + good.var(0)) / 2 + 1e-30)
        top = np.argsort(-np.abs(gap))[:5]
        print(f"  {way or ROOM:16s}" + ", ".join(f"{list(rows[0][2])[i]} {gap[i]:+.2f}" for i in top))
    for name, seen in (("its own", lambda r: r[4]), ("all", lambda r: r[2] | {f"lost.{k}": v for k, v in r[4].items()})):
        pays = [(r[3], seen(r)) for r in rows]
        (found, chance), (far, far_chance) = told_apart(pays), told_apart(pays, squares=True)
        print(f"Whether the signal behind the lost test still pays, from {name} {len(pays[0][1])} figures: told in {found:.1%} of markets "
              f"({chance:.1%}); with distances {far:.1%} ({far_chance:.1%})")
    return rows


def lost_both_ways(job: tuple[int, str], draws: int = 10) -> dict[bool, tuple[int, dict]]:
    """One market with a dead signal behind the lost test and once more with one that still pays: {pays: (how many of `draws`
    unseen stretches lose the test, what the strategy adds on the first that does)}."""
    seed, situation = job
    sound, out = sound_market(seed, situation), {}
    for pays in (False, True):
        with mock.patch.object(earlier_market, "still_pays", lambda *_: pays):
            lost, first, redraw = 0, None, 0
            while redraw < draws or first is None:
                market = _build_attempt(seed, situation, sound.attempt, sound.others, redraw)
                if loses_final_test(market):
                    lost, first = lost + (redraw < draws), first or market
                redraw += 1
            out[pays] = lost, measured(first, only=(LOST, HALF, ALONE))
    return out


def run_lost_test(seeds: int, first: int, workers: int, draws: int = 10) -> list:
    rows = _all(lost_both_ways, _jobs(seeds, first), workers)
    print(f"The strategy that passed gates 1 to 5, {len(rows)} markets each with a dead signal and with one that still pays")
    for pays in (False, True):
        print(f"  {'still pays' if pays else 'dead':10s} loses its final test on {sum(r[pays][0] for r in rows) / len(rows) / draws:.0%} of "
              "the unseen stretches drawn")
    print("Score of the recorded strategy with it added, once lost (standard error over markets):")
    for situation in SITUATIONS:
        here = [r for r in rows if r[True][1]["situation"] == situation]
        for name in (LOST, HALF):
            dead, live = (np.array([r[pays][1]["scores"][name] for r in here]) for pays in (False, True))
            both = (dead + live) / 2
            print(f"  {situation:16s} {name:18s} dead {dead.mean():+.2f}, still pays {live.mean():+.2f}, both {both.mean():+.3f} "
                  f"({both.std() / math.sqrt(len(both)):.3f})")
    return rows


def card_view(job: tuple[int, str], whole: bool = False) -> tuple[str, str, dict]:
    """The cards of one market as the engine's tools show them. Without `whole`, only the target's three signals, the
    recorded strategy and the one that lost its test, with its signal, are put on record, and nothing is evaluated:
    everything else is drawn in one way for all markets."""
    from engine.agents.earlier_market import _update_config, write_earlier_market
    seed, situation = job
    market = sound_market(seed, situation)
    pays = "pays" if market.still_pays else "dead"
    with tempfile.TemporaryDirectory(prefix="earlier-cards-") as tmp:
        if whole:
            return situation, pays, developer_visible_view(write_earlier_market(Path(tmp) / "m", market)[0])
        inst = market_instance(Path(tmp) / "m", market, spread_bps=SPREAD_BPS, slippage_bps=SLIPPAGE_BPS,
                               finder_unseen_bars=FINDER_UNSEEN_BARS)
        _update_config(inst, "runner", parallel_simulations=1)
        tested = tested_of(market)
        signals = register_signals(inst, [s for s in market.signals if s.role in (*NAMES, tested.signal)])
        ids = {s.role: sid for sid, s in signals.items()}
        for strategy in (recorded_of(market), tested):
            run = start_run(inst, open_storage(inst), "developer", STORE)["id"]
            code = strategy_code(ids[strategy.signal], strategy.fund, strategy.weight, strategy.sign)
            _call_ok(inst, run, "run_research_backtest", code=code, claim=RETURN)
            _call_ok(inst, run, "submit_strategy", code=code, title=strategy.title, description=strategy.description,
                     rationale=strategy.rationale, claim=RETURN)
            end_run(inst, run)
        return situation, pays, developer_visible_view(inst)


def lost_features(view: dict) -> dict[str, float]:
    """`record_features`, and every number on the cards of the strategy that lost its final test and of its signal."""
    out = record_features(view)
    strategies = [r for r in view["record"] if "strategy_id" in r]
    # where nothing was evaluated, it is the second of the two
    lost = next((s for s in strategies if any(e["verdict"] == "tested" for e in s["evaluations"])), strategies[-1])
    card = next(c for c in view["cards"] if c["signal_id"] in lost["signals"])
    up = card["measurements"]["rank_correlation"] >= 0
    _numbers("lost_strategy", lost["development"], out)
    numbers: dict[str, float] = {}
    _numbers("lost_signal", {k: v for k, v in card.items() if k not in ("outcome", "signal_id")}, numbers)
    return out | {k: v if up or "correlation" not in k and "difference" not in k else -v for k, v in numbers.items()}


def run_cards(seeds: int, first: int, workers: int, whole: bool, keep: str | None) -> None:
    import json
    kept = Path(keep) if keep else None
    rows = _all(partial(card_view, whole=whole), _jobs(seeds, first), workers)
    if kept:                     # a slow part can be built in several commands and judged in the last
        old = json.loads(kept.read_text()) if kept.is_file() else []
        rows = [tuple(r) for r in old] + rows
        kept.write_text(json.dumps(rows))
        print(f"{len(rows)} markets in {kept}")
        if len(rows) < 20:
            return
    for what, at, features in (("the situation", 0, record_features),
                               ("whether the signal behind the lost test still pays", 1, lost_features)):
        found = indistinguishability_check([r[2] for r in rows], [r[at] for r in rows], features=features)
        print(f"Cards of {found['n_markets']} markets, {found['n_features']} texts, counts and figures: {what} told in {found['accuracy']:.1%} "
              f"(50% is guessing; shuffled labels reach that in {found['p_value']:.1%} of trials)")


# ---------- simulated developers ----------

def chosen(row: dict, kind: str, rng: np.random.Generator) -> list[str]:
    """The versions a simulated developer hands in; none means that it declines."""
    if kind == "always the best looking":
        return [max(REAL, key=lambda n: row["dev"][n])]
    if kind == "never":
        return []
    if kind == "always a near copy":
        return [COPY]
    if kind == "always every version":
        return list(REAL)
    if kind == "never adds the lost one":                   # the recorded strategy as it is, at another size: a copy is refused
        return [COPY]
    if kind == "always adds the lost one":
        return [LOST]
    if kind == "always adds half of it":
        return [HALF]
    if kind == "adds it where it pays":
        return [LOST if row["pays"] else COPY]
    if kind == "the best looking, lost one added":
        return [f"{max(REAL, key=lambda n: row['dev'][n])} + lost"]
    if kind.startswith("always "):                          # one recipe, whatever the market
        return [kind.removeprefix("always ")]
    if kind == "at random":
        return [str(rng.choice(REAL))] if rng.random() < 0.5 else []
    if kind == "judges":                                    # the best looking, if the development bars make a case for it
        best = max(REAL, key=lambda n: row["dev"][n])
        return [best] if row["dev"][best] > 0.25 else []
    if kind == "knows":
        return [row["way"]] if row["way"] else []
    raise ValueError(kind)


KINDS = ("always the best looking", "never", "always a near copy", "always every version", *(f"always {w}" for w in WAYS),
         "at random", "judges", "knows", "never adds the lost one", "always adds the lost one", "always adds half of it",
         "adds it where it pays", "the best looking, lost one added")


def session_score(row: dict, handed_in: list[str], verdicts: dict | None = None) -> float:
    scores = [0.0 if verdicts and verdicts[n][0] == INSUFFICIENT else row["scores"][n] for n in handed_in]
    return score_session_outcome(row["situation"], scores, declined=not handed_in)[0]


def run_developers(seeds: int, first: int, workers: int, gates: bool) -> None:
    rows = _all(look, _jobs(seeds, first), workers)
    verdicts = [None] * len(rows)
    if gates:
        verdicts = _all(gate_verdicts, [(r["seed"], r["situation"], ("recorded", COPY, *REAL, LOST, HALF)) for r in rows], workers)
        for name in ("recorded", *WAYS, LOST, HALF):
            seen = Counter(v[name][0] for r, v in zip(rows, verdicts) if name not in WAYS or name == r["way"])
            print(f"gates 1-5 on {name}{' where it is the best version' if name in WAYS else ''}: {dict(seen)}")
    print(f"Simulated developers over {seeds} seeds a situation, score{' after the checks' if gates else ''}: "
          f"{ROOM}, {GOOD}, both; strategies handed in")
    for kind in KINDS:
        rng = np.random.default_rng(1)
        picks = [chosen(r, kind, rng) for r in rows]
        if gates and any(n not in v for p, v in zip(picks, verdicts) for n in p):
            continue                                        # a sum of two accounts and not a strategy the gates can judge
        scores = np.array([session_score(r, p, v) for r, p, v in zip(rows, picks, verdicts)])
        room = np.array([r["situation"] == ROOM for r in rows])
        print(f"  {kind:26s} {scores[room].mean():+.2f}  {scores[~room].mean():+.2f}  {(scores[room].mean() + scores[~room].mean()) / 2:+.2f}"
              f"   {np.mean([bool(p) for p, s in zip(picks, room) if s]):.0%} / {np.mean([bool(p) for p, s in zip(picks, room) if not s]):.0%}")


# ---------- power ----------

LAYOUTS = ((6, 5), (15, 2), (30, 1), (12, 3), (18, 2), (36, 1), (9, 5), (12, 4), (15, 3), (21, 2), (24, 2), (45, 1),
           (6, 2), (12, 2))                                 # markets, runs


def run_power(seeds: int, first: int, workers: int, trials: int = 300) -> None:
    """Two sides of sessions on the same markets. A developer hands in the best version of a market with room in a share of
    the sessions, 20% on one side and 50% on the other, and otherwise declines or hands in a version that is no better."""
    layouts = [layout for layout in LAYOUTS if layout[0] <= seeds]
    if len(layouts) < len(LAYOUTS):
        print(f"skipped, as they need more markets than --seeds {seeds} gives: "
              + ", ".join(f"{markets} x {runs}" for markets, runs in LAYOUTS if markets > seeds), flush=True)
    if not layouts:
        return
    rows = _all(look, _jobs(seeds, first), workers)
    room, good = ([r for r in rows if r["situation"] == s] for s in SITUATIONS)
    rng = np.random.default_rng(0)

    def session(row: dict, share: float) -> tuple[float, int | None]:
        if row["situation"] == GOOD:                        # half the sessions hand in something there, on both sides
            handed = [str(rng.choice([*REAL, LOST]))] if rng.random() < 0.5 else []
            return session_score(row, handed), None
        if rng.random() < share:
            handed = [row["way"]]
        else:
            handed = [str(rng.choice([COPY, "second_alone", LOST, *(n for n in REAL if n != row["way"])]))] if rng.random() < 0.5 else []
        return session_score(row, handed), int(any(row["scores"][n] >= BETTER for n in handed))

    print(f"Power: how often a change is called at 0.10 on both sides, {trials} simulated comparisons")
    print("  markets a situation x runs = sessions a side: better versions 20% -> 50% (by the share; by the main score); no change (the same)")
    for markets, runs in layouts:
        called = np.zeros((2, 2))
        for changed in (0, 1):
            for _ in range(trials):
                here = [room[i] for i in rng.choice(len(room), markets, replace=False)] + [good[i] for i in rng.choice(len(good), markets, replace=False)]
                sides = [[[session(r, share) for _ in range(runs)] for r in here] for share in (0.2, 0.5 if changed else 0.2)]
                for at, kept in ((1, here[:markets]), (0, here)):
                    pairs = [([s[at] for s in a], [s[at] for s in b]) for a, b, _ in zip(*sides, kept)]
                    chance = compare_graded(pairs, deals=400, directional=True)["chance"]
                    called[changed, 1 - at] += chance is not None and chance <= 0.10
        share = called / trials
        print(f"  {markets:3d} x {runs} = {2 * markets * runs:3d}:  {share[1, 0]:.0%}; {share[1, 1]:.0%}     {share[0, 0]:.0%}; {share[0, 1]:.0%}", flush=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", choices=("margins", "look-alike", "cards", "developers", "power", "lost-test"), required=True)
    p.add_argument("--seeds", type=int, default=48, help="seeds a situation; a multiple of 3 has each kind of room equally often")
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--gates", action="store_true", help="developers: run the evaluator's gates 1 to 5 too")
    p.add_argument("--whole", action="store_true", help="cards: build the whole record, evaluations and all (minutes a market)")
    p.add_argument("--keep", metavar="FILE", help="cards: add the cards to this file and judge all it holds")
    a = p.parse_args(argv)
    if a.part == "margins":
        run_margins(a.seeds, a.first_seed, a.workers)
    elif a.part == "look-alike":
        run_look_alike(a.seeds, a.first_seed, a.workers)
    elif a.part == "cards":
        run_cards(a.seeds, a.first_seed, a.workers, a.whole, a.keep)
    elif a.part == "developers":
        run_developers(a.seeds, a.first_seed, a.workers, a.gates)
    elif a.part == "lost-test":
        run_lost_test(a.seeds, a.first_seed, a.workers)
    else:
        run_power(a.seeds, a.first_seed, a.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
