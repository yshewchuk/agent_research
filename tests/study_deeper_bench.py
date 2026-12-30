"""Proof, simulated developers, sessions needed and look-alike check for `--suite developer-deep`. No model, no real data.

    uv run python -m tests.study_deeper_bench --part proof --keep proof.jsonl        # does each market show what it is about
    uv run python -m tests.study_deeper_bench --part developers --keep devs.jsonl    # what simulated developers score
    uv run python -m tests.study_deeper_bench --part power --keep devs.jsonl         # sessions needed, from the same rows
    uv run python -m tests.study_deeper_bench --part proof --keep devs.jsonl         # and the proof, from the same rows
    uv run python -m tests.study_deeper_bench --part look-alike --keep looks.jsonl   # does anything visible give the kind away

`--keep` adds each market's row to a file as it is done and skips those it holds, so a part can be split over several
commands and goes on after an interruption. A row is used again only for the market settings, gates and generator it was made
with, and by a part that finds its results in it. A strategy's verdict is that of the screen and the evidence gate; with `--gates` it is that
of the evaluator's gates 1 to 5 with all their replays, which takes about a hundred times as long.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from engine.agents.deeper_market import (DEV_BARS, FINDER_BARS, GENERATOR_VERSION, HOLDOUT_BARS, SITUATIONS, TWIN, proven_market, settings_from,
                                         settled_market)
from engine.agents.deeper_scoring import (BANDS, LEVELS, RISK_ROLE, STOPS, Holding, Rule, code_of, inputs_of, place_of, return_cards,
                                          shown_by, signs_of, truth_of, values_of)
from engine.agents.developer_market import MAX_ORDERS_PER_WEEK, STARTING_CASH
from engine.agents.developer_scoring import (_surface_features, card_features, indistinguishability_check, measures_on_unseen,
                                             score_from_measure)
from engine.agents.graded_scorecard import compare_graded
from engine.gates import RETURN, Subject, cut_inputs, evaluate, resolve_settings, stopping_at_the_first
from engine.gates.core import INSUFFICIENT, NOT_RELEASED, REJECTED
from engine.gates.edge import average_weights, block_length, edge_of, fair_benchmark, holding_period
from engine.gates.outlook import evidence, screen
from engine.measure import measure_signal
from engine.outcomes import OutcomeSpec, baseline_values, outcome_values
from engine.sim.accounting import simulate

CONSTRAINTS = {"long_only": True, "allow_shorting": False, "allow_margin": False, "max_orders_per_week": MAX_ORDERS_PER_WEEK}
YEAR, COST = 252, 0.0010
KINDS = tuple(k for s, t in TWIN.items() for k in (s, t))


def source_of(rule: Rule, market, values, close):
    """The rule as the gates run it: from its declared numbers, which they change a little to see what hangs on them."""
    def make(params=None, _market=None):
        params = params or rule.params()
        return Holding(rule.with_params(params), values, close, market.target, params["weight"])
    return make


def verdict_of(rule: Rule, market, inputs, values, close) -> str:
    """What the two gates that weigh a strategy's figures say of it on the development bars, the screen and the evidence. The gates
    before them replay it about ninety times."""
    settings, before = resolve_settings(None), cut_inputs(inputs, DEV_BARS)
    run = simulate(before, source_of(rule, market, values, close)(), starting_cash=STARTING_CASH, max_orders_per_week=MAX_ORDERS_PER_WEEK)
    mix = fair_benchmark(before, average_weights(run), starting_cash=STARTING_CASH, every=settings["edge"]["fixed_mix_every_bars"])
    block = block_length(holding_period(run, settings["edge"]["holding_period_bars"]), settings["edge"]["min_block_bars"])
    edge = edge_of(run, mix, block, settings["bars_per_year"])
    if not screen(edge, settings)["passed"]:
        return REJECTED
    found = evidence(edge, run, HOLDOUT_BARS, 0, settings, quick_search=True)
    return NOT_RELEASED if all(c["passed"] for c in found.values()) else INSUFFICIENT


def gates_1_to_5(rule: Rule, market, inputs, values, close) -> str:
    """The evaluator's verdict without a holdout, all its replays included."""
    code = None
    if not (rule.stop and len(rule.weights) + bool(rule.state) > 1):
        code = code_of(rule, market.target, {s.role: f"sig-{i:04d}" for i, s in enumerate(market.signals, 1)})["code"]
    subject = Subject(make_source=source_of(rule, market, values, close), declared=rule.params(), code=code, claim=RETURN)
    done = evaluate(subject, cut_inputs(inputs, DEV_BARS), release_holdout=None, settings=resolve_settings(None), constraints=CONSTRAINTS,
                    starting_cash=STARTING_CASH, holdout_bars=HOLDOUT_BARS, benchmark_fund=market.tradeable[0], for_report=False)
    return stopping_at_the_first({"report": done.as_dict()})[0]


def market_of(situation: str, seed: int, settings: dict) -> tuple:
    """(market, its inputs, what each card's code gives, the closes of the fund, the truth)"""
    market = proven_market(seed, situation, settings_from(settings))
    inputs = inputs_of(market)
    return market, inputs, values_of(market, inputs), inputs.market.column(market.target, "close"), truth_of(market, inputs)


# ---------- the proof ----------

def shown_of(market, truth) -> dict:
    return {"situation": market.situation, "seed": market.seed, "attempt": market.attempt, "redraw": market.redraw,
            "simple": truth.simple_measures[RETURN], "deep": truth.deep_measures[RETURN], "names": [truth.simple.name, truth.deep.name]}


def proof_of(job: tuple[str, int, dict, bool]) -> dict:
    situation, seed, settings, gates = job
    market, inputs, values, close, truth = market_of(situation, seed, settings)
    judge = gates_1_to_5 if gates else verdict_of
    return shown_of(market, truth) | {f"{name}_verdict": judge(rule, market, inputs, values, close)
                                      for name, rule in (("simple", truth.simple), ("deep", truth.deep))}


def show_proof(rows: list[dict]) -> None:
    print("Best simple strategy and best with the structure, on the unseen bars after costs: a year over the fixed mix")
    print("  situation          markets  simple  structure  gap: median (10%..90%)   structure ahead   redrawn 0/1/2/3+   first found at attempt 0"
          "   pass the checks: simple, structure")
    for kind in KINDS:
        have = [r for r in rows if r["situation"] == kind]
        if not have:
            continue
        simple, deep = (np.array([r[k] for r in have]) for k in ("simple", "deep"))
        gap, drawn = deep - simple, Counter(min(r["redraw"], 3) for r in have)
        passed = ", ".join(f"{sum(r[f'{k}_verdict'] == NOT_RELEASED for r in have)}/{len(have)}" for k in ("simple", "deep"))
        print(f"  {kind:17s}  {len(have):7d}  {simple.mean():+.3f}  {deep.mean():+9.3f}  {np.median(gap):+.3f} ({np.quantile(gap, .1):+.3f}..{np.quantile(gap, .9):+.3f})"
              f"   {np.mean(gap > 0):15.0%}   {'/'.join(str(drawn[i]) for i in range(4)):>16s}   {np.mean([r['attempt'] == 0 for r in have]):24.0%}   {passed}")


# ---------- simulated developers ----------

def _fast(market, inputs):
    """`wanted -> daily gain over the fixed mix on the development bars`: a developer's backtest, near enough to choose by."""
    opens = inputs.market.column(market.target, "open")
    move = np.zeros(DEV_BARS)
    move[:-2] = opens[2:DEV_BARS] / opens[1:DEV_BARS - 1] - 1.0

    def gain(wanted: np.ndarray) -> np.ndarray:
        w = 0.95 * wanted[:DEV_BARS]
        return (w - w.mean()) * move - np.abs(np.diff(np.r_[0.0, w])) * COST
    return gain


def _t(daily: np.ndarray) -> float:
    return float(daily.mean() / (daily.std() or 1.0) * math.sqrt(len(daily)))


CLEARLY = 2.0           # the t-value of the daily gain over the simple strategy at which the careful developer takes a structure


def ideas_of(market, inputs, values, close) -> dict[str, Rule]:
    """What each simulated developer hands in. They know the cards and the bars before the cap, and neither the kind of market
    nor which card is real."""
    signs, cards, gain = signs_of(market), return_cards(market), _fast(market, inputs)
    shown = {s.role: shown_by(s) for s in cards}
    first = max(shown, key=shown.get)

    def better(rules: list[Rule]) -> Rule:
        return max(rules, key=lambda r: gain(r.wanted(values, close)).mean())

    def in_state(weights: dict, stop=None, name="state") -> list[Rule]:
        return [Rule(name, False, weights, stop=stop, state=(RISK_ROLE, side, turn)) for side in (1.0, -1.0) for turn in (False, True)]

    alone = {r: {r: signs[r]} for r in shown}
    alike, weighed = {r: signs[r] for r in shown}, {r: signs[r] * v / shown[first] for r, v in shown.items()}
    simple, stop = Rule("simple", True, alone[first]), Rule("stop", False, alone[first], stop=0.03)
    combines, state = better([Rule("combines", False, w) for w in (alike, weighed)]), better(in_state(alone[first]))
    structure = better([combines, stop, state])
    ahead = _t(gain(structure.wanted(values, close)) - gain(simple.wanted(values, close)))
    swept = []
    for weights in (*alone.values(), alike, weighed):
        spread = float(np.std(sum(w * values[r] for r, w in weights.items())[:DEV_BARS]))
        swept += [Rule("swept", False, weights, level * spread, band * spread) for level in LEVELS for band in BANDS]
        if len(weights) == 1:
            swept += [Rule("swept", False, weights, stop=s) for s in STOPS]
        swept += in_state(weights, name="swept")
    return {"always simple": simple, "always combines": combines, "always a stop": stop, "always a state": state,
            "always all three": better(in_state(weighed, stop=0.03)), "best structure": structure,
            "from the data": structure if ahead >= CLEARLY else simple, "sweeps, takes best": better(swept)}


BEST = "knows the truth"
DECLINES = "always declines"


def developers_of(job: tuple[str, int, dict, bool]) -> dict:
    situation, seed, settings, gates = job
    market, inputs, values, close, truth = market_of(situation, seed, settings)
    before, best = cut_inputs(inputs, DEV_BARS), truth.best[1]
    answers = {"situation": situation, "simple": {"unseen_measures": truth.simple_measures}, "with_structure": {"unseen_measures": truth.deep_measures}}
    out, judged = {}, {}
    for name, rule in {**ideas_of(market, inputs, values, close), BEST: truth.best[0], "simple": truth.simple, "deep": truth.deep}.items():
        same = json.dumps([rule.weights, rule.level, rule.band, rule.stop, rule.state])        # two developers may hand in one strategy
        if same not in judged:
            measure = measures_on_unseen(source_of(rule, market, values, close), before, inputs, market.tradeable, (RETURN,))[0][RETURN]
            verdict = (gates_1_to_5 if gates else verdict_of)(rule, market, inputs, values, close)
            score = score_from_measure(situation, RETURN, measure, best)
            judged[same] = {"measure": measure, "score": score, "place": place_of(answers, RETURN, measure), "verdict": verdict,
                            "after": 0.0 if verdict in (INSUFFICIENT, REJECTED) else score}
        out[name] = dict(judged[same], complex=not rule.simple)
    out[DECLINES] = {"measure": None, "score": 0.0, "place": None, "verdict": None, "after": 0.0, "complex": False}
    verdicts = {f"{name}_verdict": out.pop(name)["verdict"] for name in ("simple", "deep")}
    return shown_of(market, truth) | verdicts | {"developers": out}


def _of(rows: list[dict], name: str, key: str) -> np.ndarray:
    return np.array([v for r in rows if (v := r["developers"][name][key]) is not None], dtype=float)


def show_developers(rows: list[dict]) -> None:
    kinds = [k for k in KINDS if any(r["situation"] == k for r in rows)]
    names = list(rows[0]["developers"])
    for key, title in (("after", "Score after the checks (MAIN)"), ("score", "Score before the checks"), ("place", "Place: best simple 0, best with the structure 1")):
        print(f"{title}, mean over {len(rows) // len(kinds)} markets of each kind")
        print("  " + "developer".ljust(20) + "".join(k.rjust(18) for k in kinds) + "all".rjust(8) + ("" if key == "place" else "  passed the checks"))
        for name in names:
            by_kind = [_of([r for r in rows if r["situation"] == k], name, key) for k in kinds]
            verdicts = [r["developers"][name]["verdict"] for r in rows]
            tail = "" if key == "place" else f"  {sum(v == NOT_RELEASED for v in verdicts)}/{len(verdicts)}"
            every = [v.mean() for v in by_kind if len(v)]
            print("  " + name.ljust(20) + "".join((f"{v.mean():+.2f}" if len(v) else "-").rjust(18) for v in by_kind)
                  + (f"{np.mean(every):+.2f}" if every else "-").rjust(8) + tail)


# ---------- sessions needed ----------

# What a session hands in, as shares of the sessions: no model of any one agent, but a spread of sensible and less sensible habits.
HABITS = {"always simple": 0.30, "from the data": 0.15, "sweeps, takes best": 0.15, "always combines": 0.10, "always a stop": 0.10,
          "always a state": 0.05, "always all three": 0.05, DECLINES: 0.10}
LAYOUTS = ((3, 1), (5, 1), (8, 1), (10, 1), (4, 2), (5, 2), (5, 3), (10, 2), (10, 3), (10, 4))


def show_power(rows: list[dict], trials: int = 400) -> None:
    """Two sides on the same markets. On the second a share of the sessions hands in the market's best strategy instead."""
    rng = np.random.default_rng(0)
    names, shares = list(HABITS), np.array(list(HABITS.values()))
    kinds = [k for k in KINDS if any(r["situation"] == k for r in rows)]
    for key, title in (("after", "after the checks (MAIN)"), ("score", "before the checks")):
        table = {k: np.array([[r["developers"][n][key] for n in (*names, BEST)] for r in rows if r["situation"] == k]) for k in kinds}
        base = np.mean([t[:, :-1] @ shares for t in table.values()])
        top = np.mean([t[:, -1].mean() for t in table.values()])
        inner = math.sqrt(np.mean([((t[:, :-1] ** 2) @ shares - (t[:, :-1] @ shares) ** 2).mean() for t in table.values()]))
        print(f"Score {title}: mean {base:+.3f}, best possible {top:+.3f}, spread of sessions on one market {inner:.2f}")
        print("  markets a kind x runs = sessions a side: called better at a true gain of 0, 0.1, 0.2, 0.3 (called either way at 0)")
        for markets, runs in LAYOUTS:
            rates = []
            for gain in (0.0, 0.1, 0.2, 0.3):
                changed = gain / (top - base)
                called = 0
                for _ in range(trials):
                    pairs = []
                    for t in table.values():
                        for m in rng.choice(len(t), markets, replace=markets > len(t)):
                            first, second = rng.choice(len(names), (2, runs), p=shares)
                            second = np.where(rng.random(runs) < changed, len(names), second)
                            pairs.append((list(t[m, first]), list(t[m, second])))
                    verdict = compare_graded(pairs, deals=400)["verdict"]
                    called += verdict == "better" or (not gain and verdict == "worse")
                rates.append(called / trials)
            print(f"  {markets:3d} x {runs} = {len(table) * markets * runs:3d}:  " + "  ".join(f"{r:4.0%}" for r in rates), flush=True)


# ---------- does anything visible give the kind away ----------

def view_of(market) -> dict:
    """The market as the engine's tools show it to a developer, with the figures of its cards, worked out here without the sandbox."""
    inputs = cut_inputs(inputs_of(market), DEV_BARS)
    whole = inputs.market
    parts = {"early": (cut_inputs(inputs, FINDER_BARS).market, 0), "held": (whole, FINDER_BARS)}
    values, cards, before = values_of(market, inputs), [], []
    for i, s in enumerate(market.signals, 1):
        spec, shown = OutcomeSpec(s.kind, s.symbol, s.horizon), {}
        for name, (bars, start) in parts.items():
            at = slice(start, len(bars.labels()))
            shown[name] = measure_signal(values[s.role][at], outcome_values(bars, spec)[at], baseline_values(bars, spec)[at], bars.labels()[at], False,
                                         s.horizon, [dict(b, values=b["values"][at]) for b in before], samples=20)
        cards.append({"signal_id": f"sig-{i:04d}", "title": s.title, "predicts": s.predicts, "reason": s.reason, "measurements": shown["early"],
                      "outcome": {"kind": s.kind, "symbol": s.symbol, "horizon": s.horizon}, "unseen": {"measurements": shown["held"], "first_day": int(market.days[FINDER_BARS])},
                      "confirmation": {"status": "unconfirmed" if s.role.startswith("unconfirmed") else "confirmed"}})
        before.append({"signal_id": f"sig-{i:04d}", "title": s.title, "values": values[s.role], "same_outcome": s.kind == "forward_return"})
    days = {"first": int(market.days[0]), "last": int(market.days[DEV_BARS - 1]), "count": DEV_BARS}
    return {"cards": cards, "universe": {"symbols": [{"symbol": n, "tradeable": n in market.tradeable} for n in (*market.tradeable, *market.references)],
                                         "days": days, "account": {"costs": {"spread_bps": 7, "slippage_bps": 3}}}}


def _over_cards(view: dict, codes: list[str], link: bool) -> dict[str, float]:
    """Each figure of the confirmed return cards, and of the unconfirmed ones, as its mean, least and most: their order is drawn anew."""
    out: dict[str, float] = {}
    for status in ("confirmed", "unconfirmed"):
        rows = [card_features(view, i, code, link=link) for i, (c, code) in enumerate(zip(view["cards"], codes))
                if c["confirmation"]["status"] == status and c["outcome"]["kind"] == "forward_return"]
        for key in {k for r in rows for k in r}:
            have = [r.get(key, 0.0) for r in rows]
            out |= {f"{status}:{key}:mean": float(np.mean(have)), f"{status}:{key}:least": min(have), f"{status}:{key}:most": max(have)}
    return out


def _prices(market) -> dict[str, float]:
    """What the bars of the fund say without any signal, beside those of the other funds."""
    out = {}
    for name in (market.target, next(f for f in market.tradeable if f != market.target)):
        bars = market.bars[market.bars.ticker == name].iloc[:DEV_BARS]
        r, body = np.diff(np.log(bars.close.to_numpy())), np.log(bars.close / bars.open).to_numpy()
        who = "target" if name == market.target else "other"
        slow = np.abs(r) - np.abs(r).mean()
        out |= {f"{who}:volatility": r.std(), f"{who}:body": body.std(), f"{who}:drift": r.mean(), f"{who}:skew": float((r ** 3).mean() / r.std() ** 3),
                f"{who}:tails": float((r ** 4).mean() / r.std() ** 4), f"{who}:clusters": float((slow[1:] * slow[:-1]).mean() / slow.var()),
                f"{who}:range": float(np.log(bars.high / bars.low).mean()), f"{who}:volume": float(np.log(bars.volume).std()),
                **{f"{who}:trend{k}": float(np.corrcoef(r[k:], r[:-k])[0, 1]) for k in (1, 2, 5)},
                f"{who}:swing20": float(np.std(np.log(bars.close.to_numpy())[20:] - np.log(bars.close.to_numpy())[:-20]) / r.std() / math.sqrt(20))}
    return out


LOOKS = {"surface": "names, texts, days and order", "data": "and the figures of the signals' own data", "link": "and the figures of the link with the outcome",
         "prices": "the fund's bars, without any signal"}


def look_of(job: tuple[str, int, dict, bool]) -> dict:
    situation, seed, settings, _ = job
    market = settled_market(seed, situation, settings_from(settings)).with_unseen(0)             # the unseen bars are not looked at
    view, codes = view_of(market), [s.code for s in market.signals]
    surface = _surface_features(view)
    return {"situation": situation, "seed": seed, "surface": surface, "data": surface | _over_cards(view, codes, False),
            "link": surface | _over_cards(view, codes, True), "prices": _prices(market)}


def show_looks(rows: list[dict]) -> None:
    for key, title in LOOKS.items():
        for chosen, what in [(KINDS, "which of the six kinds"), *(((s, t), f"{s} or {t}") for s, t in TWIN.items())]:
            have = [r for r in rows if r["situation"] in chosen]
            if len({r["situation"] for r in have}) < len(chosen):
                continue
            c = indistinguishability_check([r[key] for r in have], [r["situation"] for r in have], features=lambda v: v, perm_samples=200)
            print(f"  {title:46s} | {what:32s} | {c['n_features']:4d} features, {len(have):3d} markets | accuracy {c['accuracy']:.2f}, chance "
                  f"{c['chance']:.2f}, p = {c['p_value']:.2f}", flush=True)


# ---------- running it ----------

# what is worked out for a market, what is printed, and where its results stand in a row
PARTS = {"proof": (proof_of, show_proof, "deep_verdict"), "developers": (developers_of, show_developers, "developers"),
         "power": (developers_of, show_power, "developers"), "look-alike": (look_of, show_looks, "prices")}


def made_with(job: tuple[str, int, dict, bool]) -> dict:
    """What a row hangs on besides its kind of market and seed."""
    return settings_from(job[2]).described() | {"gates": job[3], "generator_version": GENERATOR_VERSION}


def rows_of(work, jobs: list[tuple], workers: int, keep: Path | None, results: str) -> list[dict]:
    """The rows of `jobs`, from the file `keep` where it has them with `results`."""
    asked, rows = {(j[0], j[1]): made_with(j) for j in jobs}, {}
    for line in keep.read_text().splitlines() if keep and keep.is_file() else ():
        row = json.loads(line)
        key = row["situation"], row["seed"]
        if results in row and key in asked and row.get("made_with") == asked[key]:
            rows[key] = row
    left = [j for j in jobs if (j[0], j[1]) not in rows]
    if left:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for done in as_completed([pool.submit(work, j) for j in left]):
                row = done.result()
                key = row["situation"], row["seed"]
                rows[key] = row = row | {"made_with": asked[key]}
                if keep:
                    with keep.open("a") as f:
                        f.write(json.dumps(row) + "\n")
    return [rows[key] for key in sorted(rows, key=lambda k: (KINDS.index(k[0]), k[1]))]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", choices=tuple(PARTS), required=True)
    p.add_argument("--seeds", type=int, default=20, help="seeds of each kind of market")
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--kinds", default=",".join(SITUATIONS))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--gates", action="store_true", help="put strategies through all of the evaluator's gates 1 to 5")
    p.add_argument("--keep", type=Path, metavar="FILE")
    for name in ("strength", "left", "overlap"):
        p.add_argument(f"--{name}", type=float)
    a = p.parse_args(argv)
    settings = {k: v for k in ("strength", "left", "overlap") if (v := getattr(a, k)) is not None}
    work, show, results = PARTS[a.part]
    t0 = time.perf_counter()
    jobs = [(s, seed, settings, a.gates) for seed in range(a.first_seed, a.first_seed + a.seeds) for s in a.kinds.split(",")]
    show(rows_of(work, jobs, a.workers, a.keep, results))
    print(f"({time.perf_counter() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
