"""A new strategy beside one already on the record, over the same days: `compared_with` in
run_research_backtest's reply, there only when the call named a strategy in `compare_with`.

The recorded strategy is run again, with its recorded code, parameters, signals and stand-ins, on this
run's own capped data and account. Both start from cash on the later of their two first measured days, so
the new strategy is run again too when the earlier one starts later. Nothing else is read of the earlier
strategy but the claim it made: not its recorded results, and nothing of its evaluations or of a
holdout. These runs count no trial and write nothing to the ledger. That the earlier strategy lost its final test,
which search_ledger shows, is added by the caller (strategies._with_lost_test).

Two strategies nearly always differ, mostly by chance, so each difference has a range from resampling
the same blocks of days for both (engine.gates.edge.resample_rows), and the verdict follows from the
range of one figure, the one that fits the job the new strategy claims (JUDGED). None of them rewards
holding more or less of the same thing.
docs/simulator.md, "Beside an earlier strategy", explains the choices and gives the chance rates.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping

import numpy as np

from ..gates import claims, declines, steady
from ..gates.claims import FALLING, LOWER_RISK, RETURN, STEADY, claim_of
from ..gates.edge import daily_returns, resample_rows
from ..gates.outlook import development_edge
from ..ledger import LedgerError
from ..runner import StrategyError
from ..runs import RunContext
from ..sim.accounting import Inputs, RuleBreach, Simulation, simulate
from ..sim.stats import BARS_PER_YEAR, stats, years_of
from .beside_mix import Measures, short
from .common import Rejected, no_later
from .strategies import _factory, prepared

BETTER, WORSE, UNCLEAR = "clearly better", "clearly worse", "cannot be told apart"
COLUMNS = ("annualised_return", "annualised_volatility", "sharpe", "max_drawdown", "average_invested")
RANGED = 3                       # how many of them, from the first, get a range
# 90%, as the engine's other ranges. A wider one gives fewer verdicts by chance, but misses more strategies that are truly
# worse, and that costs more here than a verdict between two equal ones
LEVEL, SAMPLES, SEED, CHUNK = 0.90, 2000, 0, 250
LEAST_DAYS = 504                 # common returns: two years
LEAST_BLOCKS = 10                # independent stretches behind a verdict
FLAT = 1e-9                      # a daily spread below this is an account that only holds cash
# the figure each claim is judged on, the least difference that counts, and what the figure is
JUDGED = {
    RETURN: ("sharpe", 0.05, "Sharpe ratio: yearly return above cash for each unit of swings"),
    LOWER_RISK: ("downside_reduction", 0.03, "how much smaller its swings on falling days are than its own fixed mix's, as a "
                                             "share, in returns above cash"),
    STEADY: ("steadiness", 0.1, "yearly gain above cash over its variation, from 21-day months, without compounding"),
    FALLING: ("sharpe_in_declines", 0.05, "the part of its Sharpe ratio earned in the benchmark fund's declines: yearly gain above "
                                          "cash in them for each unit of its swings over all the days"),
}
IN_DECLINES = ("declines", "declines_beating_cash", "above_cash", "beyond_mix", "outside")
# why the better of two at a claim's figure is not called better when it does not do the claimed job itself
FALLS_SHORT = {
    LOWER_RISK: "beside its own fixed mix its swings are no smaller, or it gives up more return than the smaller swings are worth",
    FALLING: "it beat cash in too few of the declines, or earned too little in them beyond its own fixed mix, or lost more than "
             "that outside them",
}
NOTE = ("Both strategies over the same days, each from cash on the first of them, with this run's data, account and costs. The "
        "earlier one was run again as recorded, so its figures can differ from its card. The range is where the "
        f"difference lies in {LEVEL:.0%} of resamplings of the same stretches of days for both; the worst fall is a single "
        "event and gets none. better_years counts the years, part years included, in which this strategy earned more above "
        "cash for its swings. The verdict is about the claim alone and comes from the range in judged_on, whose figure does "
        "not reward holding more or less of the same thing. Chance alone gives two equally good strategies a verdict in about "
        "one comparison in nine. \"Cannot be told apart\" is the usual answer for two "
        "versions of one idea and does not say that they are equal. This counts no trial.")


class CannotCompare(ValueError):
    """Why the two cannot be set side by side, in one sentence for the reply."""


def beside_earlier(ctx: RunContext, strategy_id: str, run: Simulation, make_source: Callable, declared: Mapping,
                   inputs: Inputs, local: Mapping, claim: str, measures: Measures | None) -> dict:
    """The section for a daily backtest whose full period is `run`. Never raises: the backtest stands whatever
    happens here."""
    head = {"strategy_id": strategy_id}
    try:
        if measures is None:
            raise CannotCompare("it is measured as the outlook is, and the outlook is unavailable")
        spec, p, make_earlier = _recorded(ctx, strategy_id, inputs)
        start = max(run.start, p.start)
        if len(inputs.market) - start - 1 < LEAST_DAYS:
            raise CannotCompare(f"the two have only {len(inputs.market) - start} days in common, and at least {LEAST_DAYS + 1} "
                                "are needed")

        def again(make, params, who):
            return _simulated(inputs, make(params), who, start=start, starting_cash=local["starting_cash"],
                              max_orders_per_week=local["max_orders_per_week"])

        earlier = again(make_earlier, spec["params"], strategy_id)
        mine = run if start == run.start else again(make_source, declared, "this strategy")
        found = side_by_side(mine, earlier, strategy_id, inputs, claim, measures, local["starting_cash"])
        theirs = claim_of(spec)
        head["claim"] = theirs
        if theirs != claim:
            head["other_claim"] = f"{strategy_id} claims {theirs}, another job; the comparison is by this strategy's claim, {claim}."
        return {**head, **found, "note": NOTE}
    except CannotCompare as exc:
        return {**head, "unavailable": str(exc)}
    except Exception as exc:  # noqa: BLE001 - the comparison must never make a backtest fail
        return {**head, "unavailable": f"the comparison could not be worked out ({type(exc).__name__})"}


def _recorded(ctx: RunContext, strategy_id: str, inputs: Inputs):
    """(its spec, what the checks before a run leave, its source factory), for a strategy this run may see."""
    try:
        spec, code = ctx.ledger.read_strategy(strategy_id), ctx.ledger.read_strategy_code(strategy_id)
    except LedgerError:
        spec = {}
    if not spec or spec.get("store") != ctx.store:
        raise CannotCompare(f"this store's ledger has no strategy {strategy_id}")
    if not no_later(spec.get("seen_through"), ctx.cap):
        raise CannotCompare(f"{strategy_id} was made on data seen through a later date than this run's cap")
    try:
        p = prepared(ctx, code)
    except Rejected as exc:
        raise CannotCompare(f"{strategy_id} cannot be run here: {' '.join(exc.message.split()).split('. ')[0][:300]}") from None
    return spec, p, _factory(ctx, code, inputs, p.signals, p.funds)[0]


def _simulated(inputs: Inputs, source, who: str, **options) -> Simulation:
    try:
        return simulate(inputs, source, **options)
    except RuleBreach as exc:
        raise CannotCompare(f"{who} breaks a rule of this account on day {inputs.market.label(exc.bar)}: {exc.rule}") from None
    except StrategyError as exc:
        raise CannotCompare(f"the code of {who} stopped with {exc.error.get('type')} when it was run over these days") from None
    finally:
        source.close()


# ---------- the comparison ----------

def side_by_side(run: Simulation, earlier: Simulation, name: str, inputs: Inputs, claim: str, measures: Measures,
                 starting_cash: float) -> dict:
    """Two accounts of the same bars side by side, judged by `claim`. Runs no strategy code: the only
    simulations are the accounts' fixed mixes."""
    settings, accounts = measures.settings, (run, earlier)
    # the outlook measured the new strategy's full period: that is this account when both start on its first day
    devs = [measures.dev if r is run and measures.dev.mix.start == r.start else
            development_edge(r, inputs, starting_cash=starting_cash, settings=settings) for r in accounts]
    label, days, block = inputs.market.label, len(run.equity), max(d.block for d in devs)
    returns, cash = np.stack([daily_returns(r) for r in accounts]), run.cash_returns.to_numpy(float)[1:]
    above = returns - cash

    table = [[stats(r)[k] for k in COLUMNS] for r in accounts]
    difference = [None if None in pair else pair[0] - pair[1] for pair in zip(*table)]
    spread = np.subtract(*_ranged(_resampled(np.concatenate([_daily(r, a) for r, a in zip(returns, above)]), block), days - 1))
    blank = [None] * (len(COLUMNS) - RANGED)
    rows = [["this strategy", *table[0]], [name, *table[1]], ["difference", *difference],
            *([end, *values, *blank] for end, values in zip(("range_from", "range_to"), _ends(spread)))]
    better, years = _years(above, years_of(run.equity.index)[1:])
    varies = (returns.std(axis=1) > FLAT).all()
    out = {"first_day": label(run.start), "last_day": label(run.start + days - 1), "bars": days,
           "columns": ["", *COLUMNS], "rows": [[r[0], *map(short, r[1:], COLUMNS)] for r in rows],
           "daily_correlation": round(float(np.corrcoef(returns)[0, 1]), 2) if varies else None,
           "better_years": better, "years": years}
    found = None
    if claim == FALLING:
        found = [measures.judge.measure(r, d.mix, inputs, d.block, FALLING) for r, d in zip(accounts, devs)]
        out["in_declines"] = {k: [short(x.numbers[k]) for x in found] for k in IN_DECLINES}
    return {**out, **judged(claim, returns, np.stack([daily_returns(d.mix) for d in devs]), cash, block, settings, found)}


def judged(claim: str, returns: np.ndarray, mixes: np.ndarray, cash: np.ndarray, block: int, settings: Mapping,
           in_declines: list[declines.Declines] | None = None) -> dict:
    """The verdict by one claim, with the figure behind it, from daily returns alone: two rows each, the new
    strategy first, and `mixes` those of their own fixed mixes. `block` is the longer of the two strategies' own.
    `in_declines`, for falling_markets, is what the claim's own rules read of each."""
    figure, least, meaning = JUDGED[claim]
    does_the_job, days, above = (True, True), returns.shape[1], returns - cash
    if claim == RETURN:
        per_day = np.concatenate([[a, a ** 2] for a in above])
        resampled = [_sharpe(m, mm, days) for m, mm in _pairs(_resampled(per_day, block))]
        both = [_sharpe(m, mm, days) for m, mm in _pairs(per_day.mean(axis=1))]
    elif claim == LOWER_RISK:
        limits = settings["lower_risk"]
        block = max(block, limits["min_block_bars"])
        # above cash: interest softens the falls of a small holding, and size must not count
        per_day = np.concatenate([np.minimum(x, 0.0) ** 2 for x in zip(above, mixes - cash)])
        resampled = [_reduction(own, mix) for own, mix in _pairs(_resampled(per_day, block))]
        both = [_reduction(own, mix) for own, mix in _pairs(per_day.mean(axis=1))]
        does_the_job = [claims.stands(claims.Comparison(r, m, cash, block, settings["bars_per_year"], limits["return_weight"]),
                                      settings) for r, m in zip(returns, mixes)]
    elif claim == FALLING:
        block = max(block, settings["falling_markets"]["min_block_bars"])
        per_day = np.concatenate([[a, a ** 2, a * (d.days > 0)] for a, d in zip(above, in_declines)])
        resampled, both = ([_sharpe(m[..., k], m[..., k + 1], days, m[..., k + 2]) for k in (0, 3)]
                           for m in (_resampled(per_day, block), per_day.mean(axis=1)))
        does_the_job = [_earns_in_declines(d) for d in in_declines]
    else:
        # the claim's own months, but added up and not compounded, which costs a large holding more than a small one
        months = steady.monthly(np.expm1(above), np.zeros_like(above))
        days = months.shape[1]
        block = math.ceil(max(block, settings["steady_growth"]["min_block_bars"]) / steady.MONTH)
        rows = resample_rows(np.random.default_rng(SEED), days, days, block, SAMPLES)
        resampled, both = [steady.steadiness(m[rows]) for m in months], steady.steadiness(months)
    gain, (low, high) = float(both[0] - both[1]), _ends(resampled[0] - resampled[1])
    places = 4 if claim == LOWER_RISK else 2
    shown = [round(float(v), places) + 0.0 for v in (*both, gain, low, high)]
    out = {"judged_on": {"claim": claim, "figure": figure, "meaning": meaning, "this_strategy": shown[0], "earlier": shown[1],
                         "difference": shown[2], "range": shown[3:]}}
    if days / block < LEAST_BLOCKS:
        return {**out, "verdict": None, "why": f"There is no verdict: the common days hold only {days / block:.0f} independent "
                f"stretches as long as these strategies hold, and at least {LEAST_BLOCKS} are needed."}
    if claim == FALLING and not in_declines[0].enough(holdout=False):
        return {**out, "verdict": None, "why": f"There is no verdict: the common days hold {in_declines[0].numbers['declines']} declines, "
                f"and the claim needs at least {settings['falling_markets']['min_declines']}."}
    verdict, why = decide(gain, low, high, least, does_the_job, FALLS_SHORT.get(claim, ""))
    return {**out, "verdict": verdict, **({} if why is None else {"why": why})}


def _earns_in_declines(found: declines.Declines) -> bool:
    """The claim's own rules but for the t-statistics. That most declines must beat cash keeps one lucky decline from
    deciding a verdict."""
    passed = found.rules(0.0)
    return all(passed[k]["passed"] for k in ("beats_cash", "own_choice", "given_back"))


def decide(gain: float, low: float, high: float, least: float, does_the_job=(True, True), falls_short="") -> tuple[str, str | None]:
    """(the verdict, and why it is not the one the range alone would give). Better or worse needs a range that leaves
    out zero, a difference large enough to matter, and that the better of the two does the claimed job at all, by the
    claim's own rules for the direction of its figures; `falls_short` is what to say when it does not."""
    if low <= 0 <= high:
        return UNCLEAR, None
    if abs(gain) < least:
        return UNCLEAR, f"The range leaves out zero, but a difference below {least:g} is too small to matter."
    if not does_the_job[gain < 0]:
        return UNCLEAR, (f"{'This' if gain > 0 else 'The earlier'} strategy has the clearly higher figure, but is not called better, "
                         f"because it does not do the claimed job itself: {falls_short}.")
    return (BETTER if gain > 0 else WORSE), None


# ---------- figures from daily means, so that thousands of resamplings take a moment ----------

def _daily(returns: np.ndarray, above: np.ndarray) -> np.ndarray:
    """What the figures of _ranged are means of, one row each."""
    return np.stack([np.log1p(np.maximum(returns, -0.999)), returns, returns ** 2, above, above ** 2])


def _resampled(per_day: np.ndarray, block: int) -> np.ndarray:
    """The mean of every row over each resampling, samples x rows: the same blocks of days for all rows, so that what
    the two strategies have in common stays in common."""
    days, rng, out = per_day.shape[1], np.random.default_rng(SEED), []
    for _ in range(0, SAMPLES, CHUNK):
        rows = resample_rows(rng, days, days, block, CHUNK)
        times = np.bincount((rows + days * np.arange(CHUNK)[:, None]).ravel(), minlength=rows.size).reshape(rows.shape)
        out.append(times.astype(float) @ per_day.T / days)
    return np.concatenate(out)


def _pairs(means: np.ndarray):
    """The two means of each strategy, the new one first."""
    return [(means[..., k], means[..., k + 1]) for k in (0, 2)]


def _spread(mean, square, days: int):
    return np.sqrt(np.maximum(square - mean ** 2, 0.0) * days / (days - 1))


def _sharpe(mean, square, days: int, part=None):
    """The Sharpe ratio, or the `part` of the mean that was earned on some of the days over the same swings."""
    spread = _spread(mean, square, days)
    return np.divide(mean if part is None else part, spread, out=np.zeros_like(spread), where=spread > FLAT) * math.sqrt(BARS_PER_YEAR)


def _reduction(own, mix):
    """1 - the strategy's downside swings over its mix's; 0 where the mix never fell."""
    return 1 - np.sqrt(np.divide(own, mix, out=np.ones_like(own), where=mix > 0))


def _ranged(means: np.ndarray, days: int) -> np.ndarray:
    """2 x samples x (yearly return, volatility, Sharpe ratio), as engine.sim.stats works them out."""
    growth, r, rr, a, aa = np.moveaxis(means.reshape(-1, 2, 5), 2, 0)
    return np.stack([np.expm1(growth * BARS_PER_YEAR), _spread(r, rr, days) * math.sqrt(BARS_PER_YEAR), _sharpe(a, aa, days)],
                    axis=2).swapaxes(0, 1)


def _ends(values: np.ndarray) -> np.ndarray:
    return np.quantile(values, [(1 - LEVEL) / 2, (1 + LEVEL) / 2], axis=0)


def _years(above: np.ndarray, years: np.ndarray) -> tuple[int, int]:
    """In how many years the new strategy earned more above cash, each account at the swings of its whole period: at
    the same swings, the size of the holdings does not count."""
    _, which = np.unique(years, return_inverse=True)
    spread = above.std(axis=1, keepdims=True)
    each = np.divide(above, spread, out=np.zeros_like(above), where=spread > FLAT)
    ahead = np.bincount(which, each[0] - each[1])
    return int((ahead > 1e-6).sum()), len(ahead)
