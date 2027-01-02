"""The walk-forward test beside a fixed mix, in run_research_backtest's reply (`beside_fixed_mix`).

The outlook compares the full period with the fixed mix at the strategy's own average weights. This
does the same for the walk-forward test blocks, one at a time and joined into one account, with the
outlook's own functions (engine/gates). The mix is held as the strategy was: from cash at the first
bar of each block, with the same costs, at the strategy's average weights over all the blocks. One
set of weights for every block means that being in or out of the market for a whole block counts.

It runs no strategy code and counts no trial: its only simulation is the mix (and, for the claim
`steady_growth`, the plain mix) over the test bars. The five-minute tool builds its own from the
helpers here (engine/tools/intraday.py). A view that cannot be worked out is {"unavailable": reason};
it never makes a backtest fail.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace

import numpy as np

from ..gates.claims import FALLING, LOWER_RISK, RETURN, STEADY, Z90, Comparison, compare
from ..gates.edge import average_weights, fair_benchmark
from ..gates.jobs import Judge
from ..gates.outlook import DevelopmentEdge, development_edge
from ..gates.part_of_stress import measured_nearby
from ..sim.accounting import Inputs, Simulation
from ..sim.stats import stats, years_of
from ..sim.walkforward import WalkForward, one_account

COLUMNS = ("first_day", "bars", "yearly_return", "mix_yearly_return", "sharpe", "mix_sharpe", "downside_swings",
           "mix_downside_swings", "worst_fall", "mix_worst_fall", "annual_edge")
CHAINED = "chained"              # the label of the last row
# the claim's own figures for the chained blocks, under the names its measure gives them
SHOWN = {LOWER_RISK: ("downside_change", "downside_t", "return_difference", "return_difference_range_90",
                      "return_may_be_given_up", "return_slack", "worst_fall", "mix_worst_fall", "over_holding_less"),
         STEADY: ("share_beating_cash", "mix_share_beating_cash", "plain_share_beating_cash", "worst_stretch",
                  "plain_worst_stretch", "over_mix", "over_mix_t", "over_plain", "over_plain_t"),
         FALLING: ("declines", "declines_beating_cash", "above_cash", "above_cash_t", "beyond_mix", "beyond_mix_t",
                   "outside")}
BY_YEAR = {LOWER_RISK: "downside_change", FALLING: "beyond_mix"}       # and beside the edge, year by year
NOTE = ("Each test block beside the fixed mix over the same bars and at the same costs, from cash at the block's first bar as the "
        "strategy was. The mix holds mix_weights, the strategy's average weights over all test blocks, so being in or out "
        "for a whole block counts. annual_edge is the mean daily return over the mix, per year. The last row joins the "
        "blocks into one account, and claim_figures measures that account as the outlook does the full period, under the same "
        "names. by_year "
        "is the full period: `edge` is the daily return over the outlook's mix added up within each year.")
NOTE_BY_YEAR = " Its last column is the claim's own figure for that year."


@dataclass(frozen=True)
class Measures:
    """What the outlook was worked out with, so that this view measures with the same."""
    settings: Mapping
    dev: DevelopmentEdge
    judge: Judge


def short(value, name: str = ""):
    """Rounded for the reply: ratios and t-statistics to 2 places, shares and returns to 4."""
    if isinstance(value, (list, tuple)):
        return [short(v, name) for v in value]
    if value is None or isinstance(value, (int, str)):
        return value
    value = float(value)
    return round(value, 2 if name in ("t", "sharpe", "over_mix", "over_plain") or name.endswith("_t") else 4) + 0.0


def shown_of(claim: str, measured: Mapping) -> dict | None:
    """The claim's own figures of one setting, from what `measured_nearby` gives; None where they could not be worked out."""
    names = ("annual_edge", "t") if claim == RETURN else tuple(measured)
    return {name: short(measured[name], name) for name in names} if measured else None


def claim_figures(strategy, run: Simulation, inputs: Inputs) -> dict | None:
    """The same of a run that was made anyway. `strategy`: of engine/gates/part_of_stress.py."""
    return shown_of(strategy.subject.claim, measured_nearby(strategy, run, inputs))


def row(label, bars: int, sharpe: float | None, mix_sharpe: float | None, found: Comparison) -> list:
    n = found.numbers
    edge = float((found.strategy - found.mix).mean() * found.bars_per_year) if len(found.strategy) else None
    return [label, bars, *map(short, (n["yearly_return"], n["mix_yearly_return"])), short(sharpe, "sharpe"),
            short(mix_sharpe, "sharpe"), *map(short, (n["downside_swings"], n["mix_downside_swings"], n["worst_fall"],
                                                      n["mix_worst_fall"], edge))]


def by_year(edge: np.ndarray, years: np.ndarray, found=None, name: str | None = None) -> dict:
    """The edge added up within each year, so the years add up to the whole and a part year is not
    scaled up. `found` and `name`: a claim's measure, and the figure of it to give for each year too."""
    rows = []
    for year in np.unique(years):
        own = years == year
        line = [int(year), short(edge[own].sum())]
        if name is not None:
            part = replace(found, **{k: getattr(found, k)[own] for k in ("strategy", "mix", "cash", "market", "days")
                                     if hasattr(found, k)})
            line.append(short(part.numbers[name], name))
        rows.append(line)
    return {"columns": ["year", "edge", *([] if name is None else [name])], "rows": rows}


def one_block(bars: int, block: int, returns: int, size: float | None, t: float | None, *, unit: str = "bars",
              figure: str = "yearly edge", logs: bool = False) -> str:
    """How noisy one test block is: the chained figure's standard error (size / t, from `returns`
    returns) at the length of one block. With `logs`, `size` is the log of one plus the figure, and
    the range is given at both ends, which are not equally far from it."""
    whole = bars / block
    text = f"its {bars} {unit} hold about {whole:.0f}" if whole >= 2 else f"its {bars} {unit} hold only {whole:.1f}"
    text += f" independent stretches of {block} {unit}"
    if not size or not t or bars < 2:
        return f"One test block is a small sample: {text}."
    reach = Z90 * abs(size / t) * math.sqrt(returns / (bars - 1))
    if logs:
        low, high = (math.expm1(size + side * reach) for side in (-1, 1))
        return (f"One test block is a small sample: {text}, and by chance alone its {figure} lies anywhere from {low:+.1%} "
                f"to {high:+.1%} nine times in ten.")
    return (f"One test block is a small sample: {text}, and chance alone moves its {figure} by up to {reach:.1%} either way "
            "nine times in ten.")


def view(note: str, rows: Iterable[list], claim: str, figures: Mapping, noise: str, years: dict, **more) -> dict:
    return {"note": note, **more, "columns": list(COLUMNS), "rows": list(rows),
            "claim_figures": {"claim": claim, **{k: short(v, k) for k, v in figures.items()}},
            "one_block": noise, "by_year": years}


def or_unavailable(make: Callable[..., dict], *args) -> dict:
    try:
        return make(*args)
    except Exception as exc:  # noqa: BLE001 - the view must never make a backtest fail
        return {"unavailable": f"the comparison could not be worked out ({type(exc).__name__})"}


def beside_mix(run: Simulation, walk: WalkForward, inputs: Inputs, local: Mapping, claim: str,
               measures: Measures | None) -> dict:
    """The view for a daily backtest. `run` is the full period, which `measures` was worked out from."""
    if measures is None:
        return {"unavailable": "it is measured as the outlook is, and the outlook is unavailable"}
    return or_unavailable(_beside_mix, run, walk, inputs, local, claim, measures)


def _beside_mix(run, walk, inputs, local, claim, measures) -> dict:
    settings, full, cash = measures.settings, measures.dev, local["starting_cash"]

    def held(weights) -> list[Simulation]:
        return [fair_benchmark(inputs, weights, starting_cash=cash, start=b.start, stop=b.stop,
                               every=settings["edge"]["fixed_mix_every_bars"]) for b in walk.blocks]

    tests = one_account([b.run for b in walk.blocks], cash)
    mixes = held(average_weights(tests))
    dev = development_edge(tests, inputs, starting_cash=cash, settings=settings, mix=one_account(mixes, cash))
    whole = compare(tests, dev.mix, dev.block, settings)
    label = inputs.market.label
    rows = [row(label(b.start), b.stop - b.start, stats(b.run)["sharpe"], stats(mix)["sharpe"],
                compare(b.run, mix, dev.block, settings)) for b, mix in zip(walk.blocks, mixes)]
    rows.append(row(CHAINED, len(tests.equity), walk.stats["sharpe"], stats(dev.mix)["sharpe"], whole))

    longest = max(b.stop - b.start for b in walk.blocks)
    count, size, t, block, figure = len(dev.edge.returns), dev.edge.annual_mean, dev.edge.t, dev.block, "yearly edge"
    if claim == RETURN:
        figures = {"annual_edge": size, "t": t, "block_bars": block}
    else:
        judge = Judge(claim, settings, local["benchmark_fund"], cash, hold=lambda weights: one_account(held(weights), cash))
        n = judge.measure(tests, dev.mix, inputs, dev.block).numbers
        figures = {k: n[k] for k in SHOWN[claim]}
        if claim == LOWER_RISK and n["downside_change"] is not None and n["downside_change"] > -1:
            size, t = math.log1p(n["downside_change"]), n["downside_t"]
            block, figure = whole.block, "change in downside swings"
    name = BY_YEAR.get(claim)
    years = by_year(full.edge.returns, years_of(run.equity.index)[1:],
                    None if name is None else measures.judge.measure(run, full.mix, inputs, full.block), name)
    noise = one_block(longest, block, count, size, t, figure=figure, logs=figure != "yearly edge")
    return view(NOTE + (NOTE_BY_YEAR if name else ""), rows, claim, figures, noise, years,
                mix_weights={fund: short(w) for fund, w in dev.weights.items() if w})
