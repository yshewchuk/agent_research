"""The calibration set: random strategies with no real edge, planted flaws and a known-good
strategy, all run through evaluate: how often one without an edge has no weakness, how high such strategies
would rank, and how often the final test's bar is cleared by luck, next to its target.

Calibration strategies are trusted code. Each computes its target weights for every bar
with numpy from data up to that bar (except the flaws, which are built to look ahead), and
a TargetSource replays them bar by bar.
"""
from __future__ import annotations

import math
import os
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial

import numpy as np
import yaml

from engine.instance import TEMPLATES
from engine.sim.accounting import Inputs, simulate
from engine.sim.measured import funds_from
from .core import GATES, NOT_RELEASED, REJECTED, TESTED, Subject, cut_inputs, evaluate, z_upper
from .edge import (Edge, average_weights, block_length, edge_of, evidence_share, fair_benchmark, holding_period,
                   length_needed)
from .findings import read, stopping_at_the_first
from .market import Planted, synthetic_market
from .settings import resolve_settings


class TargetSource:
    """Replay precomputed target weights. A row of NaN means no decision.

    A target is sent when it changes, or when the holdings do not match it (a fund held
    that should not be, or the reverse), so a missed order is placed again at the next close.
    """

    def __init__(self, targets: np.ndarray, funds: Sequence[str]):
        self.targets = targets
        self.funds = list(funds)
        self.last = None

    def decide(self, bar, holdings):
        row = self.targets[bar]
        if np.isnan(row).any():
            return None
        held = np.array([holdings.shares[f] > 0 for f in self.funds])
        if self.last is not None and np.array_equal(row, self.last) and np.array_equal(held, row > 0):
            return None
        self.last = row
        return {f: float(w) for f, w in zip(self.funds, row) if w > 0}


def _mean(x: np.ndarray, window: int) -> np.ndarray:
    """Trailing mean over `window` bars, NaN until the window is full."""
    out = np.full(len(x), np.nan)
    if 1 <= window <= len(x):
        sums = np.concatenate(([0.0], np.cumsum(x)))
        out[window - 1:] = (sums[window:] - sums[:-window]) / window
    return out


def _change(x: np.ndarray, window: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if 1 <= window < len(x):
        out[window:] = x[window:] / x[:-window] - 1
    return out


@dataclass(frozen=True)
class Context:
    """Adjusted closes and opens of the tradeable funds and of an optional reference series."""
    funds: tuple[str, ...]
    closes: np.ndarray                  # bars x funds
    opens: np.ndarray
    reference: np.ndarray | None

    @classmethod
    def of(cls, inputs: Inputs, reference: str | None = None) -> "Context":
        m = inputs.market
        closes = np.column_stack([m.column(f, "close") for f in inputs.tradeable])
        opens = np.column_stack([m.column(f, "open") for f in inputs.tradeable])
        ref = m.column(reference, "close").copy() if reference in m.symbols else None
        return cls(tuple(inputs.tradeable), closes, opens, ref)

    @property
    def bars(self) -> int:
        return self.closes.shape[0]


def _hold(ctx: Context, fund: int, condition: np.ndarray, weight: float) -> np.ndarray:
    """Hold one fund at the weight while the condition holds; no decision while it is undefined."""
    targets = np.zeros((ctx.bars, len(ctx.funds)))
    targets[:, fund] = np.where(condition > 0, weight, 0.0)
    targets[np.isnan(condition)] = np.nan
    return targets


def _noise(seed, persistence: float, n: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    shocks = rng.standard_normal(n)
    out = np.empty(n)
    out[0] = shocks[0]
    for t in range(1, n):
        out[t] = persistence * out[t - 1] + math.sqrt(1 - persistence ** 2) * shocks[t]
    return out


# Rule families for random strategies. Each takes (context, fixed choices, parameters).
def _noise_timing(ctx, fixed, p):
    z_ = _noise(fixed["seed"], fixed["persistence"], ctx.bars)
    smooth = _mean(z_, p["lookback"]) * math.sqrt(p["lookback"])
    return _hold(ctx, fixed["fund"], np.where(np.isnan(smooth), np.nan, smooth - p["threshold"]), p["weight"])


def _momentum(ctx, fixed, p):
    change = _change(ctx.closes[:, fixed["fund"]], p["lookback"])
    return _hold(ctx, fixed["fund"], change - p["threshold"], p["weight"])


def _reversal(ctx, fixed, p):
    change = _change(ctx.closes[:, fixed["fund"]], p["lookback"])
    return _hold(ctx, fixed["fund"], -change - p["threshold"], p["weight"])


def _crossover(ctx, fixed, p):
    prices = ctx.closes[:, fixed["fund"]]
    return _hold(ctx, fixed["fund"], _mean(prices, p["fast"]) - _mean(prices, p["slow"]), p["weight"])


def _rotation(ctx, fixed, p):
    a, b = fixed["fund"], fixed["other"]
    lead = _change(ctx.closes[:, a], p["lookback"]) - _change(ctx.closes[:, b], p["lookback"])
    targets = np.zeros((ctx.bars, len(ctx.funds)))
    targets[:, a] = np.where(lead > 0, p["weight"], 0.0)
    targets[:, b] = np.where(lead > 0, 0.0, p["weight"])
    targets[np.isnan(lead)] = np.nan
    return targets


def _expanding_std(x: np.ndarray, minimum: int = 20) -> np.ndarray:
    """Standard deviation of the finite values up to each bar, NaN until there are `minimum`."""
    finite = np.isfinite(x)
    values = np.where(finite, x, 0.0)
    count = np.cumsum(finite)
    mean = np.cumsum(values) / np.maximum(count, 1)
    variance = np.cumsum(values ** 2) / np.maximum(count, 1) - mean ** 2
    out = np.sqrt(np.maximum(variance, 0.0))
    out[count < minimum] = np.nan
    return out


def _reference(ctx, fixed, p):
    series = ctx.reference if ctx.reference is not None else 100 + _noise(fixed["seed"], 0.95, ctx.bars)
    change = _change(series, p["lookback"])
    # Scale by what is known at each bar, so later data cannot change an earlier target.
    scale = _expanding_std(change)
    scale[scale == 0] = 1.0
    return _hold(ctx, fixed["fund"], change / scale - p["threshold"], p["weight"])


FAMILIES: dict[str, Callable] = {"noise_timing": _noise_timing, "momentum": _momentum, "reversal": _reversal,
                                 "crossover": _crossover, "rotation": _rotation, "reference": _reference}


def _draw_variant(rng: np.random.Generator, family: str, funds: int) -> tuple[dict, dict]:
    """Fixed choices (fund, noise seed) and declared parameters for one random variant.
    Weights stay at or below 0.8, so a 20% step up never asks for more than the account holds."""
    def integer(low, high):
        return int(round(math.exp(rng.uniform(math.log(low), math.log(high)))))

    fund = int(rng.integers(0, funds))
    fixed = {"fund": fund, "seed": int(rng.integers(0, 2 ** 31)), "persistence": float(rng.uniform(0, 0.98))}
    weight = round(float(rng.uniform(0.3, 0.8)), 3)
    if family in ("noise_timing", "reference"):
        params = {"lookback": integer(2, 60), "threshold": round(float(rng.uniform(-0.5, 0.5)), 3)}
    elif family == "momentum":
        params = {"lookback": integer(5, 250), "threshold": round(float(rng.uniform(-0.03, 0.03)), 4)}
    elif family == "reversal":
        params = {"lookback": integer(2, 20), "threshold": round(float(rng.uniform(0.0, 0.03)), 4)}
    elif family == "crossover":
        params = {"fast": integer(3, 40), "slow": integer(50, 250)}
    elif family == "rotation":
        fixed["other"] = int((fund + 1 + rng.integers(0, funds - 1)) % funds) if funds > 1 else fund
        params = {"lookback": integer(10, 250)}
    else:
        raise ValueError(f"unknown family {family!r}")
    return fixed, {**params, "weight": weight}


def factory(ctx: Context, build: Callable[[dict], np.ndarray]):
    """A source factory over precomputed targets, cut to the market it is given."""
    cache: dict = {}

    def make(params, market):
        key = tuple(sorted(params.items()))
        if key not in cache:
            cache[key] = build(params)
        return TargetSource(cache[key][:len(market)], ctx.funds)

    return make


def _first_bar(inputs: Inputs) -> int:
    """The first bar from which the gates measure a calibration strategy: it may hold every
    tradeable fund, so the first bar by which each has had a price (engine/sim/measured.py)."""
    return funds_from(inputs.market, inputs.tradeable) or 0


def _dev_t(development: Inputs, source, settings, starting_cash) -> float:
    """The development edge t-statistic, as gate 4 measures it, for choosing among variants."""
    start = _first_bar(development)
    run = simulate(development, source, starting_cash=starting_cash, start=start)
    holding = holding_period(run, settings["edge"]["holding_period_bars"])
    block = block_length(holding, settings["edge"]["min_block_bars"])
    mix = fair_benchmark(development, average_weights(run), starting_cash=starting_cash, start=start,
                         every=settings["edge"]["fixed_mix_every_bars"])
    t = edge_of(run, mix, block, settings["bars_per_year"]).t
    return -math.inf if t is None else t


def random_strategy(inputs: Inputs, cap: int, *, seed, settings: Mapping, starting_cash: float,
                    max_variants: int = 300, reference: str | None = None) -> tuple[Subject, dict]:
    """The best of m random variants of one rule family by development edge t-statistic.

    m is drawn log-uniformly from 1 to max_variants and recorded as the trial count, which the
    gates report and do not use: the search is what a developer's search would be.
    """
    rng = np.random.default_rng(seed)
    ctx = Context.of(inputs, reference)
    development = cut_inputs(inputs, cap)
    family = str(rng.choice(sorted(FAMILIES)))
    m = max(1, int(round(math.exp(rng.uniform(0, math.log(max_variants))))))
    variants, ts = [], []
    for _ in range(m):
        fixed, params = _draw_variant(rng, family, len(ctx.funds))
        targets = FAMILIES[family](ctx, fixed, params)
        ts.append(_dev_t(development, TargetSource(targets[:cap], ctx.funds), settings, starting_cash))
        variants.append((fixed, params))
    best = int(np.argmax(ts))
    fixed, params = variants[best]
    make = factory(ctx, lambda p: FAMILIES[family](ctx, fixed, p))
    info = {"family": family, "trials": m, "variant_t": [t if math.isfinite(t) else None for t in ts]}
    return Subject(make, params, trials=m), info


def _oracle(ctx: Context, fund: int, horizon: int, noise: float, rng: np.random.Generator,
            cap: int) -> np.ndarray:
    """A noisy forecast of the fund's return from the next open over `horizon` bars: it looks
    ahead by design. Its scale comes from the development period only."""
    n = ctx.bars
    forward = np.zeros(n)
    if n > horizon:
        forward[:n - horizon] = ctx.closes[horizon:, fund] / ctx.opens[1:n - horizon + 1, fund] - 1
    scale = forward[:max(1, cap - horizon)].std() or 1.0
    return forward / scale + noise * rng.standard_normal(n)


def planted_flaws(inputs: Inputs, cap: int, *, seed: int = 0, fund: str | None = None,
                  weight: float = 0.8) -> dict[str, tuple[Subject, str]]:
    """Strategies with planted flaws, built on any inputs, and the gate that should catch each.

    All three trade one fund: `fund`, or by default the calmest fund of the development
    period. There trading costs are large next to the noise, so a strategy with nothing to
    go on shows a negative edge after costs rather than a coin flip at the holdout bar.

    - lookahead: fed a forecast built with knowledge of returns up to five bars ahead, but
      only inside the development period. After the cap the signal is noise. Caught by the holdout.
    - exact_parameter: a parameter that acts like a random seed. At the declared value it
      gives the look-ahead forecast in development, as if found by a search over very many
      values; at any other value, unrelated noise. Caught by the nearby-parameter stress.
    - short_lived: a forecast of the next bar's open-to-close move only, in both periods.
      A fill one bar late finds nothing and pays the costs. Caught by stress.
    """
    ctx = Context.of(inputs)
    if fund is None:
        returns = np.diff(np.log(ctx.closes[:cap]), axis=0)
        index = int(np.argmin(np.nanstd(returns, axis=0)))
    else:
        index = ctx.funds.index(fund)
    rng = np.random.default_rng([seed, 99])
    five = _oracle(ctx, index, 5, 0.5, rng, cap)
    noise = rng.standard_normal(ctx.bars)
    inside = np.arange(ctx.bars) < cap - 5            # the forecast's window ends inside development
    lookahead = np.where(inside, five, noise)
    one = _oracle(ctx, index, 1, 0.7, rng, cap)
    key = 1009

    def exact(params):
        if params["key"] == key:
            signal = lookahead
        else:
            signal = np.random.default_rng([seed, 7, int(params["key"])]).standard_normal(ctx.bars)
        return _hold(ctx, index, signal, weight)

    return {
        "lookahead": (Subject(factory(ctx, lambda p: _hold(ctx, index, lookahead, p["weight"])),
                              {"weight": weight}), "holdout"),
        "exact_parameter": (Subject(factory(ctx, exact), {"key": key}), "stress"),
        "short_lived": (Subject(factory(ctx, lambda p: _hold(ctx, index, one, p["weight"])),
                                {"weight": weight}), "stress"),
    }


KNOWN_GOOD_PLANT = Planted(fund="SC", strength=0.45, persistence=0.8)


def known_good(n_bars: int = 2520, *, seed: int = 0, plant: Planted = KNOWN_GOOD_PLANT,
               costs: dict | None = None) -> tuple[Inputs, Subject]:
    """A made-up market with a planted relationship, and a strategy that uses it honestly:
    hold the planted fund while the reference series' short mean is above its 250-bar mean."""
    market = synthetic_market(n_bars, seed=seed, planted=plant)
    inputs = market.inputs(costs)
    ctx = Context.of(inputs, market.reference)
    index = ctx.funds.index(plant.fund)

    def build(p):
        signal = _mean(ctx.reference, p["lookback"]) - _mean(ctx.reference, 250)
        return _hold(ctx, index, signal, p["weight"])

    return inputs, Subject(factory(ctx, build), {"lookback": 3, "weight": 0.8})


def _template_constraints() -> dict:
    return yaml.safe_load((TEMPLATES / "config" / "constraints.yaml").read_text())


# ---------- running the set ----------

_STATE: dict = {}
FLAWS = ("lookahead", "exact_parameter", "short_lived")


def _init(state):
    _STATE.clear()
    _STATE.update(state)
    good_inputs, good_cap, good_subject = state["known_good_market"]()
    _STATE["known_good"] = (good_inputs, good_cap, len(good_inputs.market) - good_cap)
    _STATE["known_good_subject"] = good_subject
    _STATE["flaws"] = planted_flaws(state["inputs"], state["cap"], seed=state["seed"], fund=state["flaw_fund"])


def _summary(evaluation, kind: str, **extra) -> dict:
    """One strategy's row. `stopped_at` is the first gate that held something against it, a fault or a weakness, with the
    checks that did; the gates themselves stop nothing. For the holdout it means that the result there does not clear the
    bar, which the verdict does not say. `spotless`: gates 1 to 5 found neither a fault nor a weakness, whatever the holdout then found."""
    report = evaluation.as_dict()
    found, first = read({"report": report}), stopping_at_the_first({"report": report})[1]
    last = report["gates"][-1]
    clears = last["numbers"]["clears_bar"] if report["verdict"] == TESTED else None
    numbers = {g["name"]: g for g in report["gates"]}
    t = None
    if "screen" in numbers:
        t = numbers["screen"]["checks"][0]["numbers"]["t"]
    elif "audit" in numbers:
        t = (numbers["audit"]["numbers"].get("edge") or {}).get("t")
    evidence = numbers.get("evidence", {}).get("checks", [{}])[0].get("numbers", {}).get("share")
    return {"kind": kind, "verdict": report["verdict"], "clears_bar": clears,
            "stopped_at": None if clears else first["gate"] if first else last["name"],
            "failed_checks": (first or {}).get("checks", []),
            "faults": [check for _, check in found.faults], "weaknesses": [w["check"] for w in found.weaknesses],
            "spotless": found.spotless,
            "development_t": t, "evidence_share": evidence, "holdout_released": report["holdout_released"],
            **extra}


def _holdout_t(subject: Subject, full: Inputs, cap: int, weights: dict, block: int, settings, cash) -> float | None:
    """For calibration only: the holdout edge t of a strategy, whatever the gates decided."""
    start = max(cap, _first_bar(full))
    run = simulate(full, subject.make_source(dict(subject.declared), full.market), starting_cash=cash, start=start)
    mix = fair_benchmark(full, weights, starting_cash=cash, start=start,
                         every=settings["edge"]["fixed_mix_every_bars"])
    return edge_of(run, mix, block, settings["bars_per_year"]).t


def _task(task):
    s = _STATE
    kind, key = task
    started = time.perf_counter()
    if kind == "known_good":
        inputs, cap, holdout = s["known_good"]
        subject = s["known_good_subject"]
    else:
        inputs, cap = s["inputs"], s["cap"]
        holdout = len(inputs.market) - cap
    common = dict(settings=s["settings"], constraints=s["constraints"], starting_cash=s["starting_cash"],
                  benchmark_fund=s["benchmark_fund"] if kind != "known_good" else None)
    extra = {}
    if kind == "random":
        subject, info = random_strategy(inputs, cap, seed=[s["seed"], key], settings=s["settings"],
                                        starting_cash=s["starting_cash"], max_variants=s["max_variants"],
                                        reference=s["reference"])
        extra.update(info)
    elif kind == "flaw":
        subject, expected = s["flaws"][key]
        extra["expected_gate"] = expected
    full = inputs
    evaluation = evaluate(subject, cut_inputs(inputs, cap), release_holdout=lambda: full, holdout_bars=holdout,
                          **common)
    summary = _summary(evaluation, kind, name=key, **extra)
    if kind == "random" and s["holdout_diagnostic"]:
        audit = next((g for g in evaluation.gates if g["name"] == "audit"), None)
        if audit and audit["passed"]:
            t = _holdout_t(subject, full, cap, audit["numbers"]["average_weights"], audit["numbers"]["block_bars"],
                           s["settings"], s["starting_cash"])
            summary["holdout_t_diagnostic"] = t
    if s["ranked"] is not None:
        summary["ranked"] = s["ranked"](evaluation, subject)
    summary["seconds"] = time.perf_counter() - started
    return summary


def default_known_good(seed: int = 0) -> tuple[Inputs, int, Subject]:
    """The known-good strategy on its planted market: 2520 bars, the last 504 as holdout."""
    inputs, subject = known_good(seed=seed)
    return inputs, len(inputs.market) - 504, subject


def run_calibration(inputs: Inputs, development_cap: int, *, n: int = 200, seed: int = 0,
                    settings: Mapping | None = None, constraints: Mapping | None = None,
                    starting_cash: float = 100_000.0, benchmark_fund: str | None = None,
                    reference: str | None = None, max_variants: int = 300, flaw_fund: str | None = None,
                    known_good_market: Callable[[], tuple[Inputs, int, Subject]] | None = None,
                    holdout_diagnostic: bool = False, workers: int | None = None,
                    ranked: Callable | None = None) -> dict:
    """Run n random strategies, the planted flaws and the known-good strategy through evaluate.

    The random strategies and the flaws use `inputs`, cut at `development_cap`; the rest is
    the holdout. The known-good strategy runs on the market that `known_good_market` builds:
    by default a made-up market with a planted relationship. With several workers that
    callable must be importable (a module-level function or a functools.partial of one).

    With holdout_diagnostic, every random strategy that passes the audit is also run on the
    holdout, whatever the gates decided, to measure the holdout bar's own false-pass rate.
    Leave it off on real data: it spends the real holdout on calibration. Even without it,
    any calibration strategy without a weakness in gates 1 to 5 is run on the holdout by evaluate.

    `ranked(evaluation, subject)` gives the figure that `research strategies rank` would order it by
    (engine.ranking.strategies.figure_of), with several workers an importable one.
    """
    s = resolve_settings(settings)
    state = {"inputs": inputs, "cap": development_cap, "settings": s, "seed": seed,
             "constraints": dict(constraints) if constraints is not None else _template_constraints(),
             "starting_cash": starting_cash, "benchmark_fund": benchmark_fund, "reference": reference,
             "max_variants": max_variants, "flaw_fund": flaw_fund, "holdout_diagnostic": holdout_diagnostic, "ranked": ranked,
             "known_good_market": known_good_market or partial(default_known_good, seed)}
    tasks = [("known_good", "known_good")] + [("flaw", name) for name in FLAWS]
    tasks += [("random", i) for i in range(n)]
    started = time.perf_counter()
    workers = workers or os.cpu_count() or 1
    if workers == 1:
        _init(state)
        rows = [_task(t) for t in tasks]
    else:
        # Subjects hold closures, so each process builds its own from the shared state.
        with ProcessPoolExecutor(workers, initializer=_init, initargs=(state,)) as pool:
            rows = list(pool.map(_task, tasks, chunksize=1))
    result = {"rows": rows, "seconds": time.perf_counter() - started, "n": n, "seed": seed,
              "development_bars": development_cap, "holdout_bars": len(inputs.market) - development_cap,
              "settings": s}
    result["summary"] = summarize(result)
    return result


def _interval(k: int, n: int) -> tuple[float, float]:
    """Wilson 95% interval for a proportion."""
    if n == 0:
        return (0.0, 1.0)
    zz = 1.959963984540054
    p = k / n
    centre = (p + zz * zz / (2 * n)) / (1 + zz * zz / n)
    half = zz * math.sqrt(p * (1 - p) / n + zz * zz / (4 * n * n)) / (1 + zz * zz / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def summarize(result: dict) -> dict:
    rows = result["rows"]
    random_rows = [r for r in rows if r["kind"] == "random"]
    n = len(random_rows)
    stopped = Counter(r["stopped_at"] or "none (passed)" for r in random_rows)
    verdicts = Counter(r["verdict"] for r in random_rows)
    return {
        "random": {"n": n,
                   "stopped_at": {g: stopped.get(g, 0) / n if n else 0.0 for g in (*GATES, "none (passed)")},
                   "passed_gate": passed_each_gate(random_rows),
                   "verdicts": {v: verdicts.get(v, 0) / n if n else 0.0 for v in (REJECTED, TESTED, NOT_RELEASED)},
                   "failed_checks": dict(Counter(c for r in random_rows for c in r["failed_checks"]))},
        "flaws": {r["name"]: {"verdict": r["verdict"], "stopped_at": r["stopped_at"],
                              "failed_checks": r["failed_checks"], "expected_gate": r["expected_gate"],
                              "caught_where_expected": (bool(r["failed_checks"]) or r["clears_bar"] is False)
                              and r["stopped_at"] == r["expected_gate"]}
                  for r in rows if r["kind"] == "flaw"},
        "known_good": next(({"verdict": r["verdict"], "stopped_at": r["stopped_at"],
                             "failed_checks": r["failed_checks"], "development_t": r["development_t"],
                             "evidence_share": r["evidence_share"]} for r in rows if r["kind"] == "known_good"),
                           None),
        "false_pass": false_pass_report(result),
        "ranked": where_they_rank(rows),
    }


def where_they_rank(rows: list[dict]) -> dict | None:
    """The figures that the ranking would order the strategies by: of those without an edge, all together and those without a
    weakness, beside the known-good one and the flaws. None where they were not worked out."""
    def of(some):
        return sorted(r["ranked"] for r in some if r.get("ranked") is not None)

    none = [r for r in rows if r["kind"] == "random"]
    found, spotless = of(none), of(r for r in none if r["spotless"])
    if not found:
        return None
    good = next(iter(of(r for r in rows if r["kind"] == "known_good")), None)
    return {"n": len(found), "median": float(np.median(found)), "best_tenth_from": float(np.quantile(found, 0.9)), "highest": found[-1],
            "above_zero": sum(x > 0 for x in found), "spotless": {"n": len(spotless), "figures": spotless},
            "known_good": good, "above_known_good": None if good is None else sum(x > good for x in found),
            "flaws": {r["name"]: r.get("ranked") for r in rows if r["kind"] == "flaw"}}


def passed_each_gate(rows: list[dict]) -> dict:
    """{gate: of how many of `rows` it and every gate before it held nothing against them}, and `whole_chain`: how many came
    through every gate, where for the holdout it means that the result clears its bar. One whose holdout was not run (no
    release given, or no test left) has not come through the holdout."""
    def passed(row, gate):
        return row["stopped_at"] is None or GATES.index(row["stopped_at"]) > GATES.index(gate)
    out = {g: sum(passed(r, g) for r in rows) for g in GATES}
    out["whole_chain"] = sum(r["clears_bar"] is True for r in rows)
    out["n"] = len(rows)
    return out


# the tail for the diagnostic of every variant's t-statistic, before any selection
VARIANT_TAIL = 0.05


def family_bound(alpha_holdout: float, tests: int) -> float:
    """The chance that a family with no edge passes some test, at most, when its k-th test's bar is
    z(1 - alpha_holdout / k) and it gets `tests` of them: the sum of alpha_holdout / k (the union
    bound, which holds however the tests depend on one another, as tests on one block do)."""
    return min(1.0, sum(alpha_holdout / k for k in range(1, tests + 1)))


def false_pass_report(result: dict) -> dict:
    """The measured false-pass rates of the random strategies next to their targets.

    The screen and the evidence check have no target of their own: no trial count enters the screen, so how many
    no-edge strategies have no weakness (`reach_holdout`: only those are run on the holdout here) is reported as measured.
    The target is the holdout's (docs/evaluation.md): a strategy with no edge, on its family's
    first test, clears the bar at most alpha_holdout of the time; a family over all its tests at most
    `family_bound`. Diagnostics check the pieces: the t-statistic of every variant tried (no
    selection) against z(1 - VARIANT_TAIL), the screen applied to every random strategy's chosen
    variant and to those that reached it, and the holdout bar applied to every random strategy's
    holdout.
    """
    s = result["settings"]
    alpha_hold, level = s["evidence"]["alpha_holdout"], s["screen"]["min_t"]
    rows = [r for r in result["rows"] if r["kind"] == "random"]
    n = len(rows)

    def rate(k, total, target):
        low, high = _interval(k, total)
        return {"count": k, "n": total, "share": k / total if total else None, "interval_95": [low, high],
                "target_at_most": target, "consistent": None if target is None else low <= target}

    reached = sum(r["spotless"] for r in rows)
    passed = sum(r["clears_bar"] is True for r in rows)
    variants = [t for r in rows for t in r.get("variant_t", []) if t is not None]
    one_sided = z_upper(VARIANT_TAIL)
    at_screen = [r for r in rows if r["stopped_at"] not in ("account_fit", "audit", "stress")]
    screen_passed = sum(r["stopped_at"] != "screen" for r in at_screen)
    # The chosen variant is the one with the highest t, so this is the screen applied to every
    # random strategy, whatever the stress gate decided.
    best = [max((t for t in r.get("variant_t", []) if t is not None), default=None) for r in rows]
    clears = sum(t is not None and t >= level for t in best)
    holdout_t = [r["holdout_t_diagnostic"] for r in rows if r.get("holdout_t_diagnostic") is not None]
    hold_bar = z_upper(alpha_hold)
    tests = s["holdout"]["max_tests_per_family"]
    return {
        "reach_holdout": rate(reached, n, None),
        "pass_overall": rate(passed, n, alpha_hold),
        "family_bound": {"tests": tests, "alpha_holdout": alpha_hold, "at_most": family_bound(alpha_hold, tests)},
        "diagnostics": {
            "variant_t": {**rate(sum(t >= one_sided for t in variants), len(variants), VARIANT_TAIL),
                          "bar": one_sided, "mean": float(np.mean(variants)) if variants else None,
                          "standard_deviation": float(np.std(variants, ddof=1)) if len(variants) > 1 else None},
            "screen_on_all": {**rate(clears, n, None), "level": level},
            "screen_given_reached": {**rate(screen_passed, len(at_screen), None), "level": level},
            "holdout_bar_on_all": {**rate(sum(t >= hold_bar for t in holdout_t), len(holdout_t), alpha_hold),
                                   "bar": hold_bar},
        },
    }


def rough_guide_check(*, seed: int = 0, samples: int = 4000, block: int = 10, settings: Mapping | None = None,
                      threshold: float = 0.7) -> dict:
    """Compare the evidence check with the architecture's rough guide.

    An edge whose yearly mean is 2.5 times its yearly volatility should be confirmed by two
    years at the 70% threshold, and one whose mean equals its volatility should need about
    thirteen years. Uses 50 years of independent normal daily edges, rescaled to the exact
    ratio, so the development estimate adds no noise. The guide is stated at 70%, so that is
    the `threshold` used, whatever evidence.threshold is set to.
    """
    s = resolve_settings(settings)
    ev = s["evidence"]
    year = s["bars_per_year"]
    bar = z_upper(ev["alpha_holdout"])
    rng = np.random.default_rng(seed)
    out = {}
    for ratio in (2.5, 1.0):
        x = rng.standard_normal(50 * year)
        x = (x - x.mean()) / x.std(ddof=1) * 0.01 + ratio * 0.01 / math.sqrt(year)
        edge = Edge(x, block, year)
        share = evidence_share(edge, 2 * year - 1, bar, share=ev["edge_share"], samples=samples, seed=seed)
        needed = length_needed(edge, bar, share=ev["edge_share"], threshold=threshold, samples=samples // 2,
                               seed=seed, start=2 * year, limit=40 * year)
        out[ratio] = {"share_two_years": share, "years_needed": needed / year if needed else None}
    return out


def synthetic_calibration(*, n: int = 200, seed: int = 0, n_bars: int = 2520, holdout_bars: int = 504,
                          workers: int | None = None, settings: Mapping | None = None, ranked: Callable | None = None) -> dict:
    """The default calibration: a made-up market with no planted edge (ten years, the last two
    as holdout), and the known-good strategy on a market with a planted relationship."""
    market = synthetic_market(n_bars, seed=seed)
    result = run_calibration(market.inputs(), n_bars - holdout_bars, n=n, seed=seed, settings=settings,
                             benchmark_fund=market.tradeable[0], reference=market.reference,
                             holdout_diagnostic=True, workers=workers, ranked=ranked)
    result["market"] = {"generator": "engine.gates.market.synthetic_market", "bars": n_bars, "seed": seed,
                        "planted": None, "known_good_plant": dict(vars(KNOWN_GOOD_PLANT))}
    return result
