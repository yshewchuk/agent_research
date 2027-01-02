"""Five-minute backtests. The daily tools own admission, trials and submission."""
from __future__ import annotations

import time
from dataclasses import replace
from functools import partial

import numpy as np

from ..config import ConfigError
from ..gates import claims
from ..gates.core import Timing
from ..gates.edge import Edge
from ..gates.outlook import DevelopmentEdge, development_edge
from ..gates.part_of_stress import measured_nearby, strategy_of
from ..gates.settings import default_settings, for_sessions
from ..sim.accounting import RuleBreach, simulate
from ..sim.decisions import close_source
from ..sim.declared import undeclared_numbers
from ..sim.stats import BARS_PER_YEAR, stats, summarize, years_of
from ..sim.time_of_day import buy_hold, session_returns
from ..sim.walkforward import Pool, chain_frames, nearby_parameters, neighbours, session_windows, walk_forward_sessions
from .beside_mix import CHAINED, by_year, one_block, or_unavailable, row, shown_of, view
from .common import Rejected, Reply
from .how_strong import FROM_HERE, from_here
from .how_strong import STRENGTH as STRENGTH_SHOWN
from .strategies import (HEADLINE, MAX_GRID_POINTS, Prepared, _breach, _distinct_points, _factory, _funds_record,
                         _funds_refused, _time_shift, account, execution)
from .time_shift import MOVES, alone
from .what_it_did import SETTING as DETAILS
from .what_it_did import what_it_did

# A deterministic bound on exchanges with a locked-down child. The runner's
# time limits still apply independently to unusually expensive decisions.
MAX_DECISIONS = 1_000_000
OUTLOOK_NOTE = ("Net session returns less a cost-free mix at average weights by time of day, including cash and overnight gaps. "
                "The evaluator's checks for five-minute strategies run after submission and are not part of this.")
METRICS = (*HEADLINE, "sessions", "cost", "flat_breaches", "missed_orders", "max_orders_per_week")


def _headline(report):
    return {k: report[k] for k in METRICS if k in report}


def _budget(market, p, windows, grid, points) -> int:
    """How many more full runs fit in the limit beside the backtest's own simulations, which are refused where they do not fit."""
    bars = p.schedule.resolve(market, p.start)
    # Full, three stresses, each neighbour, disjoint tests, and the longest
    # expanding training prefix per grid point.
    full_runs = 4 + len(neighbours(p.declared))
    fixed = full_runs * len(bars) + len(bars) - bars.searchsorted(windows[0][0])
    per_point = bars.searchsorted(windows[-1][2])
    # Reserve a fit for each point even if the declared run could supply one.
    total = fixed + (points * per_point if grid else 0)
    if total > MAX_DECISIONS:
        fit = min(MAX_GRID_POINTS, (MAX_DECISIONS - fixed) // max(1, per_point))
        advice = (f"at most {fit} grid points fit" if fit > 0 else "omit the grid" if fixed <= MAX_DECISIONS
                  else "even without a grid, reduce decision times or the number of parameters")
        # Tests are disjoint. Counting each run as full length gives a safe alternative.
        slots = MAX_DECISIONS // ((full_runs + 1 + (points if grid else 0)) * p.measured["sessions"])
        alternative = (f"With the requested parameters, up to {slots} times per session fit." if slots else
                       "Reduce the number of parameters or grid points to fit even one time per session.")
        raise Rejected("simulation_limit", f"this backtest budgets {total} scheduled decisions across all "
                       f"simulations, above the limit of {MAX_DECISIONS}. With this schedule, {advice}. "
                       + alternative)
    return (MAX_DECISIONS - total) // len(bars)


def _workload(market, run):
    """A person acts on the decision, including when the resulting order never fills."""
    orders = {f.decision_bar for f in [*run.fills, *run.unfilled] if f.decision_bar is not None}
    days = np.unique(market.clock["session"][run.start:])
    action = np.isin(days, market.clock["session"][sorted(orders)])
    return {"days_per_five_sessions": float(5 * action.mean()),
            "max_days_in_five_sessions": int(np.convolve(action, np.ones(5, dtype=int)).max()),
            "decision_times_new_york": sorted({market.label(bar)[-5:] for bar in orders}),
            "fill_times_new_york": sorted({fill.time.strftime("%H:%M") for fill in run.fills})}


def _settings(ctx) -> dict:
    """The evaluator's settings for this track, of which only those of the edge are used here."""
    from ..evaluation import evaluation_config

    try:
        return for_sessions(evaluation_config(ctx.inst)[0])
    except ConfigError:                          # the evaluator says so when it is asked to run
        return for_sessions(default_settings())


def _edge(edge: Edge, longest: int) -> dict:
    return {"annual_edge": edge.annual_mean, "annual_edge_volatility": edge.annual_volatility,
            "t": edge.t, "sessions": len(edge.returns), "block_sessions": edge.block,
            "longest_holding_sessions": longest}


def _edge_of(dev: DevelopmentEdge) -> dict:
    """The edge as the evaluator's gates measure it, from their own function."""
    return _edge(dev.edge, dev.mix.holding_sessions)


BESIDE_NOTE = ("Each test block beside a cost-free time-of-day mix over the same sessions, as in the outlook. Each block's mix "
               "holds the strategy's average weights by time of day in that block alone, so being in or out for a whole "
               "block does not count. annual_edge is the mean session return over the mix, per year. The last row joins the "
               "blocks into one account, and claim_figures measures it as the outlook does the full period. Falls are "
               "from session closes. by_year is the full period: `edge` is the session return over the outlook's mix "
               "added up within each year.")


def _beside(market, full, dev, wf, devs, starting_cash) -> dict:
    """The walk-forward blocks beside their time-of-day mixes, one at a time and joined, by the outlook's `_edge`.
    The joined account is resampled in blocks as long as the longest any of its parts calls for."""
    def paired(returns, mixed, block, runs):
        cash = np.concatenate([r.session_cash_returns.to_numpy(float) for r in runs])
        return claims.Comparison(returns, mixed, cash, block, BARS_PER_YEAR)

    runs, mixes = [b.run for b in wf.blocks], [d.mix for d in devs]
    each = [session_returns(run) for run in runs]
    returns, mixed = np.concatenate(each), np.concatenate([mix.returns for mix in mixes])
    whole, block = summarize(chain_frames([mix.frame for mix in mixes], starting_cash)), max(d.block for d in devs)
    rows = [row(market.session_label(b.start), len(r), stats(b.run)["sharpe"], d.mix.stats["sharpe"],
                paired(r, d.mix.returns, d.block, [b.run])) for b, r, d in zip(wf.blocks, each, devs)]
    rows.append(row(CHAINED, len(returns), wf.stats["sharpe"], whole["sharpe"], paired(returns, mixed, block, runs)))
    edge = _edge(Edge(returns - mixed, block, BARS_PER_YEAR), max(mix.holding_sessions for mix in mixes))
    noise = one_block(max(map(len, each)), edge["block_sessions"], len(returns), edge["annual_edge"], edge["t"],
                      unit="sessions")
    years = by_year(dev.edge.returns, years_of(full.session_equity.index))
    return view(BESIDE_NOTE, rows, claims.RETURN, {k: edge[k] for k in ("annual_edge", "t", "block_sessions")}, noise, years)


def _double(inputs):
    costs = {name: replace(c, rate=2 * c.rate, per_order=2 * c.per_order, per_share=2 * c.per_share,
                           open_rate=None if c.open_rate is None else 2 * c.open_rate)
             for name, c in inputs.costs.items()}
    return replace(inputs, costs=costs)


def _rerun(inputs, make_source, declared, options, settings, start, delay, double=False):
    """A task (engine/sim/walkforward.py): the declared parameters with another delay, or at double the costs."""
    data = _double(inputs) if double else inputs
    source = make_source(declared)
    try:
        run = simulate(data, source, start=start, **dict(options, placement_bars=delay))
    except RuleBreach as exc:
        return {"placement_bars": delay, "breach": _breach(inputs.market, exc)}
    finally:
        close_source(source)
    return {"placement_bars": delay, **_headline(stats(run)),
            "edge": _edge_of(development_edge(run, data, starting_cash=options["starting_cash"], settings=settings))}


def _stress(inputs, make_source, declared, options, settings, parallel, full, dev, apart=None):
    """No re-selection. Delays affect the actual account the next decision observes."""
    delay = options["placement_bars"]
    cases = {"immediate": (0,), "two_bars_later": (delay + 2,), "double_costs": (delay, True)}
    with Pool(inputs, make_source, parallel, apart) as pool:
        futures = {name: pool.submit(_rerun, declared, options, settings, full.start, *args) for name, args in cases.items()}
        results = {name: future.result() for name, future in futures.items()}
    returns = session_returns(full)
    keep = np.ones(len(returns), dtype=bool)
    keep[np.argsort(-returns, kind="stable")[:5]] = False
    results["without_best_five"] = {
        "removed": full.session_equity.index[~keep].strftime("%Y-%m-%d").tolist(),
        "sessions": int(keep.sum()),
        "total_return": float(np.prod(1 + returns[keep]) - 1) if keep.any() else None,
        "annual_edge": float(dev.edge.returns[keep].mean() * BARS_PER_YEAR) if keep.any() else None,
    }
    return results


def _late(ctx, p, inputs, make_source, settings, options, parallel, apart) -> dict:
    """How much of the edge is left with the signals late, within the bound on decisions that the backtest itself keeps."""
    versions = 1 + MOVES * (1 + len(alone(p.ids)))
    asked = versions * len(p.schedule.resolve(inputs.market, p.start))
    if asked > MAX_DECISIONS:
        return {"unavailable": f"its {versions} simulations would ask for up to {asked} scheduled decisions, above the limit of {MAX_DECISIONS}: up to "
                               f"{MAX_DECISIONS // (versions * p.measured['sessions'])} times a session fit"}
    return _time_shift(ctx, p, inputs, make_source, claims.RETURN, settings, options, parallel, apart)


def backtest(ctx, code: str, p: Prepared, grid, apart=None, shift: bool = False) -> Reply:
    inputs, local = account(ctx)
    m, settings = inputs.market, ctx.intraday_settings
    train, test, gap = (settings[f"walk_forward_{k}_sessions"] for k in ("train", "test", "gap"))
    if train >= p.measured["sessions"]:
        raise Rejected("walk_forward", f"from {m.label(p.start)} only {p.measured['sessions']} sessions remain. "
                       f"Walk-forward needs more than {train} sessions for training and a test.")
    windows = session_windows(m, p.start, train, test, gap)
    points = _distinct_points(p.declared, grid)
    room = _budget(m, p, windows, grid, points)
    parallel = ctx.runner.config.parallel
    make_source, declared = _factory(ctx, code, inputs, p.signals, p.funds)
    timing = execution(ctx, p.schedule)
    options = dict(starting_cash=local["starting_cash"], max_orders_per_week=local["max_orders_per_week"],
                   schedule=p.schedule, placement_bars=timing["placement_bars"])
    ctx.cache["trials_once_run"] = points
    record = {**timing, "declared": declared, "signals": p.ids, "stand_ins": p.stand_ins, "grid": grid,
              "grid_points": points, "measured_from": p.measured}

    where = "with the declared parameters"
    try:
        source = make_source(declared)
        try:
            full = simulate(inputs, source, start=p.start, enforce_flat=True, **options)
        finally:
            close_source(source)
        where = "in walk-forward"
        wf = walk_forward_sessions(inputs, make_source, declared, windows=windows, start=p.start, grid=grid, full=full,
                                   parallel=parallel, apart=apart, **options)
    except RuleBreach as exc:
        _funds_refused(p.funds, record)
        raise Rejected("constraints", f"rule broken {where} at {m.label(exc.bar)}: {exc.rule}: {exc.detail[:300]}",
                       record=dict(record, breach=_breach(m, exc))) from None

    judged = _settings(ctx)

    def measured(run) -> DevelopmentEdge:
        return development_edge(run, inputs, starting_cash=local["starting_cash"], settings=judged)

    dev = measured(full)
    strategy = strategy_of(full, dev.block, claim=claims.RETURN, declared=declared, settings=judged, starting_cash=local["starting_cash"],
                           benchmark_fund=local["benchmark_fund"], timing=Timing(p.schedule, timing["placement_bars"]))
    near = nearby_parameters(inputs, make_source, declared, parallel=parallel, start=p.start, apart=apart,
                             measure=partial(measured_nearby, strategy), **options)
    _funds_refused(p.funds, record)
    stress = _stress(inputs, make_source, declared, options, judged, parallel, full, dev, apart)
    _funds_refused(p.funds, record)
    try:
        buy = buy_hold(inputs, local["benchmark_fund"], p.start, starting_cash=local["starting_cash"],
                       placement_bars=timing["placement_bars"], max_orders_per_week=local["max_orders_per_week"])
        held = _headline(stats(buy))
    except RuleBreach as exc:
        held = {"breach": _breach(m, exc)}

    blocks, devs = [], [measured(b.run) for b in wf.blocks]
    for b, found in zip(wf.blocks, devs):
        blocks.append({"test_first_day": m.session_label(b.start), "test_last_day": m.session_label(b.stop - 1),
                       "train_last_day": m.session_label(b.train_stop - 1), "params": b.params,
                       "train_sharpe": b.train_sharpe, "test": _headline(stats(b.run)),
                       "edge": _edge_of(found)})
    nearby = []
    for row in near.rows:
        item = {"parameter": row["parameter"], "value": row["value"], "stats": None}
        if "breach" in row:
            breach = row["breach"]
            item["breach"] = {"day": m.label(breach["bar"]), "rule": breach["rule"], "detail": breach["detail"][:300]}
        else:
            item["stats"] = _headline(row["stats"])
            item["claim_figures"] = shown_of(claims.RETURN, row["measured"])
        nearby.append(item)
    simulations = 4 + wf.simulations + near.simulations
    undeclared = [{"line": n.line, "value": n.value} for n in undeclared_numbers(code)]
    result = {
        **timing, "bars": len(m), "sessions": len(np.unique(m.clock["session"])),
        "first_day": m.label(0), "last_day": m.label(len(m) - 1), "measured_from": p.measured,
        "parameters": declared, "signals": p.ids, "stand_ins": p.stand_ins, "benchmark_fund": local["benchmark_fund"],
        "starting_cash": local["starting_cash"], "full_period": stats(full),
        **({"what_it_did": what_it_did(full, inputs, dev)} if ctx.settings.get(DETAILS) else {}),
        "manual_orders": _workload(m, full),
        "benchmarks": {"buy_and_hold": held, "time_of_day": dev.mix.stats},
        "walk_forward": {"train_sessions": train, "test_sessions": test, "gap_sessions": gap, "grid": grid,
                         "blocks": blocks, "chained": wf.stats,
                         "beside_fixed_mix": or_unavailable(
                             _beside, m, full, dev, wf, devs, local["starting_cash"])},
        "nearby_parameters": nearby, "stress": stress, "undeclared_numbers": undeclared,
        "simulations": simulations, "grid_points": points, "grid_points_tried": wf.grid_points_tried,
        "trials_counted": points,
        "outlook": {"edge": _edge_of(dev),
                    "benchmark": "time_of_day",
                    "note": OUTLOOK_NOTE},
    }
    record.update(simulations=simulations, grid_points_tried=wf.grid_points_tried, undeclared_numbers=len(undeclared),
                  backtest=result, funds=_funds_record(p.funds))
    if shift:
        clock = time.perf_counter()
        result["time_shift"] = _late(ctx, p, inputs, make_source, judged, options, parallel, apart)
        record["time_shift_seconds"] = round(time.perf_counter() - clock, 3)
    if ctx.settings.get(STRENGTH_SHOWN):
        clock = time.perf_counter()

        def figures() -> dict:
            return strategy.judge.figures(claims.compare(full, dev.mix, dev.block, judged), full, dev.mix, inputs, dev.block)

        with Pool(inputs, make_source, parallel, apart) as pool:
            result[FROM_HERE] = from_here(ctx, strategy, full, figures, result, near.rows, points, pool.submit, room)
        record["from_here_seconds"] = round(time.perf_counter() - clock, 3)
    return Reply(result=result, trials=points, record=record)
