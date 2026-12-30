"""What a strategy claims, and how the claim of lower risk is measured.

A strategy makes one of four claims, stated when it is submitted and frozen with it:

- `return` (the default): it earns more a day than its fair benchmark, the fixed mix at its own
  average holdings. engine/gates/core.py and engine/gates/outlook.py measure it.
- `lower_risk`: it loses clearly less than that mix on falling days, for little or no lost
  return. It is measured here.
- `steady_growth`: it beats cash in most years, more dependably than that mix or a plain one.
  engine/gates/steady.py measures it.
- `falling_markets`: it earns while the market falls. engine/gates/declines.py measures it.

`Comparison` holds the strategy's daily returns, the mix's and cash's, side by side.
`numbers` works out every figure of the claim, `rules` judges them, and `lower_risk_evidence`
asks how often a shrunk version would pass the same rules on a stretch as long as the holdout. All
three use one function on rows of returns (`_measure`), so the resampled holdouts are judged
exactly as the real one is. `figures` gives both claims' figures for any strategy.
docs/evaluation.md, "The lower-risk claim", explains the choices.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from engine.sim.accounting import Simulation
from .edge import bar_by_length, daily_returns, max_drawdowns, resample_rows, shortest_length, standard_errors, t_statistic, t_statistics

RETURN, LOWER_RISK, STEADY, FALLING = "return", "lower_risk", "steady_growth", "falling_markets"
CLAIMS = (RETURN, LOWER_RISK, STEADY, FALLING)
DESCRIBED = {RETURN: "return (more a day than the fixed mix at its own average holdings)",
             LOWER_RISK: "lower_risk (clearly smaller losses than that mix, for little or no lost return)",
             STEADY: "steady_growth (beats cash in most 12-month stretches, more dependably than that mix or a plain one)",
             FALLING: "falling_markets (earns while the market falls, beyond that mix, and keeps it at other times)"}
MONTH = 21                       # bars in a "month" of the worst-months figure, on any store
WORST_MONTHS = 0.05              # the share of months that figure averages
Z90 = 1.6449                     # two-sided 90% range
ROUNDING = 1e-9                  # two accounts that differ by less than this are the same
SEARCH_SAMPLES, SEARCH_PRECISION = 500, 20      # the search for the holdout length that would be enough


def claim_of(record: Mapping) -> str:
    """The claim of a spec or a trial. One written before claims existed names none: `return`."""
    return record.get("claim") or RETURN


@dataclass(frozen=True)
class Comparison:
    """A strategy and its fair benchmark on the same bars and costs, one return a day."""
    strategy: np.ndarray
    mix: np.ndarray
    cash: np.ndarray
    block: int                   # bars in a block, for the t-statistic and for resampling
    bars_per_year: int
    return_weight: float = 2.0          # lower_risk.return_weight, for the return that may be given up
    slack_errors: float = 0.5           # lower_risk.return_slack_errors and
    max_slack: float = 0.01             # lower_risk.max_return_slack, for what is added to it because returns are noisy
    fullest: float | None = None        # the largest share of the account the strategy had invested
    mix_fullest: float | None = None    # and the mix

    @cached_property
    def numbers(self) -> dict:
        found = {name: float(v[0]) for name, v in
                 _measure(self.strategy[None], self.mix[None], self.cash[None], self.block, self.bars_per_year).items()}
        found["return_may_be_given_up"] = float(may_be_given_up(
            found["mix_yearly_return"], found["downside_change"], self.return_weight))
        found["return_slack"] = float(return_slack(found["return_error"], self.slack_errors, self.max_slack))
        # the 90% range of the difference in yearly return, which is wide: a yearly return is a noisy figure
        logs = math.log1p(max(found["yearly_return"], -0.999)) - math.log1p(max(found["mix_yearly_return"], -0.999))
        grown = 1 + found["mix_yearly_return"]
        either = Z90 * found["return_error"] / grown if grown > 0 else math.nan
        ends = [grown * math.expm1(logs + side * either) for side in (-1, 1)] if math.isfinite(either) else None
        # a figure that does not exist, or a change against a mix that never fell, is None and fails its rule
        return {k: v if math.isfinite(v) else None for k, v in found.items()} | {
            "return_difference_range_90": ends, "returns": len(self.strategy), "block_bars": self.block}


def compare(run: Simulation, mix: Simulation, block: int, settings: Mapping) -> Comparison:
    """`block` is the evaluation's own block length; the claim's is never shorter than
    `lower_risk.min_block_bars`, because calm and wild stretches last for months."""
    if run.interval == "5m":              # the mix is cost-free and has no account of its own
        cash, mix_fullest = run.session_cash_returns, None
    else:
        cash, mix_fullest = run.cash_returns[1:], float(mix.weights.sum(axis=1).max())
    return Comparison(daily_returns(run), daily_returns(mix), cash.to_numpy(float),
                      max(block, settings["lower_risk"]["min_block_bars"]), settings["bars_per_year"],
                      *(settings["lower_risk"][k] for k in ("return_weight", "return_slack_errors", "max_return_slack")),
                      float(run.weights.sum(axis=1).max()), mix_fullest)


def may_be_given_up(mix_return, change, weight: float):
    """The yearly return a strategy may give up for its smaller swings. With R the strategy's yearly return
    over the mix's and S its downside swings over the mix's, the trade is worth it while
    R^weight / S is at least 1, so a share 1 - S^(1/weight) of the mix's return may go. Nothing
    may be given up when the swings are no smaller, or when the mix itself earned nothing or
    lost, where the ratio R means nothing."""
    smaller = np.clip(1 + np.asarray(change, dtype=float), 0.0, 1.0)
    return np.maximum(mix_return, 0.0) * (1 - smaller ** (1 / weight))


def return_slack(error, errors: float, most: float):
    """What a yearly return may be short of its limit because it is a noisy figure: `errors` standard errors of
    its difference from the mix's, and at most `most`, so that the wildest strategy does not get
    the most room. Nothing where the error cannot be measured."""
    return np.minimum(np.nan_to_num(np.asarray(error, dtype=float), nan=0.0) * errors, most)


def yearly(returns: np.ndarray, year: int) -> np.ndarray:
    """Compound yearly return of each row."""
    with np.errstate(divide="ignore"):
        return np.exp(np.log1p(np.maximum(returns, -1.0)).sum(axis=1) * year / returns.shape[1]) - 1


def _measure(s: np.ndarray, b: np.ndarray, cash: np.ndarray, block: int, year: int) -> dict[str, np.ndarray]:
    """Every figure of the claim for each row of paired daily returns (strategy, mix, cash).

    Downside swings are sqrt(year * mean(min(return, 0)^2)). The t-statistic is that of
    log(the mix's swings / the strategy's): the effect of each day on that ratio is
    half of (its share of the mix's squared losses less its share of the strategy's), and the
    standard error comes from block means of those daily effects, as every t-statistic of the
    evaluator does (edge.t_statistics). The two returns of a day stay together throughout."""
    n = s.shape[1]
    if n < 2:
        return dict.fromkeys(("downside_swings", "mix_downside_swings", "downside_change", "downside_t",
                              "yearly_return", "mix_yearly_return", "return_difference", "return_error", "worst_fall",
                              "mix_worst_fall", "holding_less_share", "holding_less_return", "over_holding_less"),
                             np.full(s.shape[0], np.nan))
    x, y = np.minimum(s, 0.0) ** 2, np.minimum(b, 0.0) ** 2
    mean_x, mean_y = x.mean(axis=1), y.mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.sqrt(mean_x / mean_y)
        effect = 0.5 * (y / mean_y[:, None] - x / mean_x[:, None]) - np.log(ratio)[:, None]
    known = np.isfinite(ratio) & (ratio > 0)
    t = np.full(len(s), np.nan)
    if known.any():
        t[known] = t_statistics(effect[known], block)
    own, mixed = yearly(s, year), yearly(b, year)
    # of the difference in yearly return, from that of the mean daily difference in log growth
    error = year * (1 + mixed) * standard_errors(np.log1p(np.maximum(s, -0.999)) - np.log1p(np.maximum(b, -0.999)), block)
    # the mix scaled down to the strategy's volatility, the rest in cash: simply holding less
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.nan_to_num(np.minimum(1.0, s.std(axis=1) / b.std(axis=1)), nan=1.0)
    less = yearly(share[:, None] * b + (1 - share)[:, None] * cash, year)
    return {"downside_swings": np.sqrt(year * mean_x), "mix_downside_swings": np.sqrt(year * mean_y),
            "downside_change": ratio - 1, "downside_t": t,
            "yearly_return": own, "mix_yearly_return": mixed, "return_difference": own - mixed, "return_error": error,
            "worst_fall": max_drawdowns(s), "mix_worst_fall": max_drawdowns(b),
            "holding_less_share": share, "holding_less_return": less, "over_holding_less": own - less}


def _passes(found: Mapping[str, np.ndarray], bar: float, limits: Mapping) -> dict[str, np.ndarray]:
    """Each rule of the claim, for each row. A figure that is missing (NaN) fails its rule."""
    slack = return_slack(found["return_error"], limits["return_slack_errors"], limits["max_return_slack"])
    return {"downside_size": found["downside_change"] <= -limits["min_reduction"] + ROUNDING,
            "downside_t": found["downside_t"] >= bar,
            "yearly_return": found["return_difference"] >= -may_be_given_up(
                found["mix_yearly_return"], found["downside_change"], limits["return_weight"]) - slack - ROUNDING,
            "worst_fall": found["worst_fall"] <= found["mix_worst_fall"] + ROUNDING,
            "holding_less": found["over_holding_less"] >= -limits["max_behind_holding_less"] - slack - ROUNDING}


def rules(comparison: Comparison, bar: float, settings: Mapping) -> dict[str, dict]:
    """The claim's rules on one stretch of bars, each {"passed", "rule", and its numbers}. `bar` is
    `lower_risk.min_t` on development bars and the holdout's bar in the strategy test."""
    limits, n = settings["lower_risk"], comparison.numbers
    passed = {k: bool(v[0]) for k, v in _passes({k: np.array([np.nan if v is None else v]) for k, v in n.items()},
                                                bar, limits).items()}
    pick = {"downside_size": ("downside_change", "downside_swings", "mix_downside_swings"),
            "downside_t": ("downside_t", "returns", "block_bars"),
            "yearly_return": ("return_difference", "return_may_be_given_up", "return_slack", "return_difference_range_90", "yearly_return",
                              "mix_yearly_return"),
            "worst_fall": ("worst_fall", "mix_worst_fall"),
            "holding_less": ("over_holding_less", "return_slack", "holding_less_share", "holding_less_return")}
    words = {"downside_size": f"downside swings at least {limits['min_reduction']:.1%} smaller than the fixed mix's",
             "downside_t": f"t-statistic of the smaller swings at least {bar:.4g}",
             "yearly_return": return_rule(comparison, settings),
             "worst_fall": "worst fall no deeper than the fixed mix's",
             "holding_less": f"yearly return at most {limits['max_behind_holding_less'] + n['return_slack']:.2%} below that of holding "
                             f"less: the fixed mix scaled down to the strategy's volatility, the rest in cash{_for_noise(n)}"}
    return {k: {"passed": passed[k], "rule": words[k], **{name: n[name] for name in pick[k]},
                **({"bar": bar} if k == "downside_t" else {})} for k in passed}


def _for_noise(numbers: Mapping) -> str:
    slack = numbers["return_slack"]
    return f"; {slack:.2%} of this is for the margin of error of the yearly return" if slack else ""


def allowed(numbers: Mapping) -> float | None:
    """How far below the mix's the yearly return may be: what the smaller swings are worth and the slack."""
    may = numbers["return_may_be_given_up"]
    return None if may is None else may + numbers["return_slack"]


def return_rule(comparison: Comparison, settings: Mapping) -> str:
    n, most = comparison.numbers, allowed(comparison.numbers)
    return (f"yearly return at most {'-' if most is None else f'{most:.2%}'} below the fixed mix's: what its smaller swings "
            f"are worth with return weighing {settings['lower_risk']['return_weight']:g} times as much{_for_noise(n)}")


def stands(comparison: Comparison, settings: Mapping) -> bool:
    """Whether the claim still points the right way under stress, as `edge positive` does for the
    return claim: swings smaller than the mix's, and no more return given up than they are worth, with the slack."""
    n = comparison.numbers
    return (n["downside_change"] is not None and n["downside_change"] < 0
            and n["return_difference"] >= -allowed(n) - ROUNDING)


def _shrunk(c: Comparison, settings: Mapping) -> np.ndarray:
    """The strategy's daily returns with only part of its result kept: `reduction_share` of the
    smaller swings and, of a return above the mix's, `evidence.edge_share` as for the return
    claim (a return below it is kept whole). Falling days are scaled to give exactly that change in swings,
    and rising days to give exactly that mean return, so each day keeps its place and sign."""
    change = c.numbers["downside_change"]
    down, up = np.minimum(c.strategy, 0.0), np.maximum(c.strategy, 0.0)
    kept = change * settings["lower_risk"]["reduction_share"] if change is not None and change < 0 else change
    down = down if change is None or change <= -1 else down * (1 + kept) / (1 + change)
    edge = float((c.strategy - c.mix).mean())
    wanted = float(c.mix.mean()) + (edge * settings["evidence"]["edge_share"] if edge > 0 else edge)
    rising = float(up.mean())
    return down + up * (max(0.0, (wanted - float(down.mean())) / rising) if rising > 0 else 1.0)


def _share_passing(c: Comparison, shrunk: np.ndarray, length: int, bar: float, settings: Mapping, samples: int,
                   chunk: int = 250) -> float:
    n = len(shrunk)
    if n < 2 or length < 2 * c.block:
        return 0.0
    rng, hits = np.random.default_rng(settings["evidence"]["seed"]), 0
    for done in range(0, samples, chunk):
        rows = resample_rows(rng, n, length, c.block, min(chunk, samples - done))
        found = _measure(shrunk[rows], c.mix[rows], c.cash[rows], c.block, c.bars_per_year)
        hits += int(np.logical_and.reduce(list(_passes(found, bar, settings["lower_risk"]).values())).sum())
    return hits / samples


def lower_risk_evidence(c: Comparison, holdout_bars: int, bar: float, settings: Mapping, discount: float = 0.0) -> dict:
    """The claim's part of gate 5: the share of resampled holdouts, each as long as the real one
    and with only part of the development result kept, that pass every rule of the claim together.
    `discount`: the part of `bar` that a web source takes off, which is less for a longer holdout."""
    ev = settings["evidence"]
    shrunk = _shrunk(c, settings)
    share = _share_passing(c, shrunk, holdout_bars - 1, bar, settings, ev["samples"])
    needed = None
    if share < ev["threshold"]:
        samples, limit = min(ev["samples"], SEARCH_SAMPLES), ev["max_holdout_bars"]
        by_length = bar_by_length(bar, discount, holdout_bars)
        needed = shortest_length(
            lambda bars: _share_passing(c, shrunk, bars - 1, by_length(bars), settings, samples) >= ev["threshold"],
            start=min(holdout_bars + 1, limit), limit=limit, precision=SEARCH_PRECISION)
    return {"passed": share >= ev["threshold"], "share": share, "holdout_bars": holdout_bars, "bar": bar,
            "holdout_bars_needed": needed, "searched_up_to_bars": ev["max_holdout_bars"], "samples": ev["samples"],
            "block_bars": c.block}


def worst_months(returns: np.ndarray) -> np.ndarray:
    """Average of the worst 5% of complete 21-bar months (at least one) in each row."""
    months = returns.shape[1] // MONTH
    if months < 1:
        return np.full(len(returns), np.nan)
    each = np.prod(1 + returns[:, :months * MONTH].reshape(-1, months, MONTH), axis=2) - 1
    return np.sort(each, axis=1)[:, :max(1, math.ceil(WORST_MONTHS * months - ROUNDING))].mean(axis=1)


def figures(c: Comparison, edge_block: int) -> dict:
    """Both claims' figures side by side, as plain data, whichever claim the strategy makes:
    {"strategy", "fixed_mix", "difference"}. Reported, deciding nothing here."""
    n, edge = c.numbers, c.strategy - c.mix
    months = [float(v) if math.isfinite(v) else None for v in worst_months(np.stack([c.strategy, c.mix]))]
    return {
        "strategy": {"yearly_return": n["yearly_return"], "downside_swings": n["downside_swings"],
                     "worst_fall": n["worst_fall"], "worst_months": months[0], "most_invested": c.fullest},
        "fixed_mix": {"yearly_return": n["mix_yearly_return"], "downside_swings": n["mix_downside_swings"],
                      "worst_fall": n["mix_worst_fall"], "worst_months": months[1], "most_invested": c.mix_fullest},
        "difference": {"yearly_return": n["return_difference"],
                       "yearly_return_range_90": n["return_difference_range_90"],
                       "return_may_be_given_up": n["return_may_be_given_up"], "return_slack": n["return_slack"],
                       "annual_edge": float(edge.mean() * c.bars_per_year) if len(edge) else None,
                       "edge_t": t_statistic(edge, edge_block) if len(edge) else None,
                       "downside_swings": n["downside_change"], "downside_t": n["downside_t"],
                       "over_holding_less": n["over_holding_less"]},
    }


def figure_lines(found: Mapping) -> list[str]:
    """`figures` as lines of text."""
    def percent(value, signed=False, places=1):
        return "-" if value is None else f"{value:{'+' if signed else ''}.{places}%}"

    def t(value):
        return "-" if value is None else f"{value:.2f}"

    reach = found["difference"]["yearly_return_range_90"]
    s, m, d = found["strategy"], found["fixed_mix"], found["difference"]
    return [
        f"  yearly return: {percent(s['yearly_return'])}, fixed mix {percent(m['yearly_return'])}; daily edge "
        f"{percent(d['annual_edge'], True)} a year (t {t(d['edge_t'])})",
        f"  yearly return given up: {percent(None if d['yearly_return'] is None else max(0.0, -d['yearly_return']), places=2)}"
        f"; the smaller swings are worth giving up {percent(d['return_may_be_given_up'], places=2)}, and the margin of error allows "
        f"{percent(d.get('return_slack'), places=2)} more; 90% range of the difference "
        + ("-" if reach is None else f"{percent(reach[0], True)} to {percent(reach[1], True)}"),
        f"  downside swings: {percent(s['downside_swings'])}, fixed mix {percent(m['downside_swings'])}; change "
        f"{percent(d['downside_swings'], True)} (t of a reduction {t(d['downside_t'])})",
        f"  worst fall: {percent(s['worst_fall'])}, fixed mix {percent(m['worst_fall'])}",
        f"  average of the worst 5% of months: {percent(s['worst_months'])}, fixed mix {percent(m['worst_months'])}",
        f"  yearly return over simply holding less of the mix: {percent(d['over_holding_less'], True)}",
        f"  most invested at any close: {percent(s['most_invested'])}, fixed mix {percent(m['most_invested'])}",
        *_steady_lines(found.get("steady")), *_decline_lines(found.get("declines")),
    ]


def _steady_lines(n: Mapping | None) -> list[str]:
    if not n or n["steadiness"] is None:
        return []
    return [f"  12-month stretches that beat cash: {n['share_beating_cash']:.0%}, fixed mix {n['mix_share_beating_cash']:.0%}, plain "
            f"mix {n['plain_share_beating_cash']:.0%}; the worst {n['worst_stretch']:+.1%} against cash, plain mix at the same "
            f"volatility {n['plain_worst_stretch']:+.1%}",
            f"  yearly growth above cash over its variation: {n['steadiness']:.2f}, fixed mix {n['mix_steadiness']:.2f}, plain mix "
            f"{n['plain_steadiness']:.2f}"]


def _decline_lines(n: Mapping | None) -> list[str]:
    if not n:
        return []
    if not n["declines"]:
        return ["  declines of the benchmark fund: none"]
    return [f"  declines of the benchmark fund: {n['declines']}; more than cash in {n['declines_beating_cash']:.0%} of them; growth "
            f"above cash during them {math.expm1(n['above_cash']):+.1%} in all, beyond the fixed mix {math.expm1(n['beyond_mix']):+.1%}; "
            f"above cash at other times {math.expm1(n['outside']):+.1%}"]
