"""Owner-only comparison of a lower-risk strategy with the plain volatility rule.

Fit one target to actual closing weights in development. The test gets that number
and the fund's name, never another fit. Neither period decides a gate.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from engine.sim.accounting import Inputs, RuleBreach, Simulation, simulate
from engine.sim.benchmarks import VOLATILITY_INTERVAL, volatility_at, volatility_weight
from engine.sim.stats import performance_frame
from .claims import MONTH, ROUNDING, worst_months, yearly
from .edge import daily_returns, max_drawdowns, resample_rows


class _Rule:
    """Keep the same weekly volatility readings for every target tried."""

    def __init__(self, inputs, fund, start, stop):
        self.fund = fund
        self.target = 0.10
        self.vol = {}
        for bar in range(start, stop - 1, VOLATILITY_INTERVAL):
            vol = volatility_at(inputs.market.view(bar), fund)
            if math.isfinite(vol):
                self.vol[bar] = vol

    def decide(self, bar, holdings):
        if bar in self.vol:
            return {self.fund: volatility_weight(self.vol[bar], self.target)}
        return None


def _fit(rule, replay, wanted):
    """Bisect between cash and the first target that asks for full investment every week.
    Whole shares make the answer a step function. Keep the closest run, starting at 10%."""
    low, high = 0.0, max(0.10, max(rule.vol.values()))
    target = 0.10
    best, distance = None, math.inf
    for _ in range(25):
        run = replay(target)
        gap = run.weights[rule.fund].mean() - wanted
        if abs(gap) < distance:
            best, distance = (target, run), abs(gap)
        if distance < ROUNDING or low == high:
            break
        if gap < 0:
            low = target
        else:
            high = target
        target = (low + high) / 2
    return best


def _measures(run, year):
    frame = performance_frame(run)
    returns = daily_returns(run)
    orders = frame.orders.to_numpy()[1:]
    traded = frame.traded.to_numpy()[1:]
    equity = frame.equity.to_numpy()

    def measure(rows):
        r = returns[rows]
        # The opening cash balance belongs to the mean equity once. The first close has no fills.
        mean_equity = (equity[0] + equity[1:][rows].sum(axis=1)) / len(equity)
        return {"yearly_return": yearly(r, year),
                "downside_swings": np.sqrt(year * np.mean(np.minimum(r, 0) ** 2, axis=1)),
                "worst_fall": max_drawdowns(r), "worst_months": worst_months(r),
                "orders": orders[rows].sum(axis=1), "turnover": traded[rows].sum(axis=1) / mean_equity}

    return measure


def _differences(strategy, plain, block, settings):
    """Draw both accounts' returns and fills together, in the same blocks as the claim."""
    n = len(strategy.equity) - 1
    stress = settings["stress"]
    rng = np.random.default_rng(stress["seed"])
    own, rule = (_measures(run, settings["bars_per_year"]) for run in (strategy, plain))

    def differences(rows):
        a, b = own(rows), rule(rows)
        return {key: a[key] - b[key] for key in a}

    actual = differences(np.arange(n)[None])
    samples = stress["resampling_samples"]
    draws = [differences(resample_rows(rng, n, n, block, min(100, samples - i)))
             for i in range(0, samples, 100)]
    return {key: {"difference": value[0],
                  "range_90": np.percentile(np.concatenate([d[key] for d in draws]), [5, 95]).tolist()}
            for key, value in actual.items()}


def _conclusion(found):
    # A clear gain in return or downside, with no clear loss on the other or either tail measure.
    def direction(key):
        low, high = found[key]["range_90"]
        return 1 if low > ROUNDING else -1 if high < -ROUNDING else 0

    main = [direction("yearly_return"), -direction("downside_swings")]
    all_four = main + [-direction("worst_fall"), direction("worst_months")]
    if 1 in main and -1 not in all_four:
        return "The strategy is better than the plain rule."
    if -1 in main and 1 not in all_four:
        return "The strategy is worse than the plain rule."
    return "The strategy and the plain rule cannot be told apart."


def compare_plain(run: Simulation, inputs: Inputs, block: int, settings: dict, limit: int,
                  development: dict | None = None) -> dict:
    held = list(run.weights.columns[run.weights.any()])
    if development is not None and "target" not in development:
        return {"unavailable": "no target could be set in development"}
    if len(held) != 1 or (development is not None and held[0] != development["fund"]):
        return {"unavailable": "the strategy must hold a single fund, the same one in both periods"}
    fund = held[0]
    if fund not in inputs.tradeable or len(run.equity) <= MONTH:
        return {"unavailable": "the rule needs a tradeable fund and a complete month"}
    stop = run.start + len(run.equity)
    rule = _Rule(inputs, fund, run.start, stop)
    if not rule.vol:
        return {"unavailable": "no complete volatility window before a trade"}
    account = replace(inputs, tradeable=(fund,))

    def replay(target):
        rule.target = target
        return simulate(account, rule, starting_cash=float(run.equity.iloc[0]), start=run.start, stop=stop,
                        max_orders_per_week=limit)

    wanted = run.weights[fund].mean()
    try:
        if development is None:
            target, plain = _fit(rule, replay, wanted)
        else:
            target = development["target"]
            plain = replay(target)
    except RuleBreach as exc:
        return {"unavailable": f"the plain rule broke the account rule {exc.rule}"}
    matched = plain.weights[fund].mean()
    if development is None:
        price = inputs.market.column(fund, "raw_close")[run.start:stop]
        one_share = np.nanmean(price / plain.equity.to_numpy())
        if not matched or abs(matched - wanted) > one_share:
            return {"unavailable": "the rule cannot match the development holding within one share"}
    differences = _differences(run, plain, block, settings)
    return {"fund": fund, "target": target, "average_holding": wanted, "rule_average_holding": matched,
            "block_bars": block, "samples": settings["stress"]["resampling_samples"], "metrics": differences,
            "conclusion": _conclusion(differences)}


def plain_lines(periods: dict) -> list[str]:
    if not periods:
        return []
    lines = ["What does the strategy add to the plain volatility rule?"]
    for period, found in periods.items():
        when = "Development" if period == "development" else "Test"
        if "unavailable" in found:
            lines.append(f"{when} — not applicable ({found['unavailable']}).")
            continue
        lines += [f"{when} — {found['fund']} at the development target of {found['target']:.4%}. "
                  f"Average holding {found['average_holding']:.3%} against {found['rule_average_holding']:.3%}.",
                  f"  Strategy minus rule, with 90% ranges from {found['samples']} draws of "
                  f"{found['block_bars']}-bar blocks"]
        for key in ("yearly_return", "downside_swings", "worst_fall", "worst_months", "orders", "turnover"):
            label = "average of the worst 5% of months" if key == "worst_months" else key.replace("_", " ")
            fmt = "+.0f" if key == "orders" else "+.2%"
            metric = found["metrics"][key]
            low, high = metric["range_90"]
            lines.append(f"  {label} {metric['difference']:{fmt}} ({low:{fmt}} to {high:{fmt}})")
        lines.append(found["conclusion"])
    return lines + [""]
