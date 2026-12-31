"""Owner-only comparisons of submitted strategies and registered signals.

Rebuild each run's development copy, even when the run has ended. Compare pairs
on common dates in the same store. New links exist only in this listing. The
count of tests left comes from the families already recorded in the ledger.
"""
from __future__ import annotations

import contextlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from itertools import combinations

import numpy as np
import pandas as pd

from . import groups, intraday
from .config import Instance
from .evaluation import EvaluationError, checked_spec, evaluation_config, signal_codes
from .gates import family_tests
from .ledger import LedgerError, read_ledger
from .measure import MIN_PAIRS, spearman
from .outcomes import group_of
from .runner import RunnerError, StrategyError
from .runs import RunError, one_copy, research_settings, same_data, store_cap
from .sim.accounting import simulate
from .sim.decisions import close_source
from .sim.sandboxed import sandbox_factory
from .sim.schedule import read_schedule
from .stops import stopped
from .storage import open_storage
from .toolrequests import printable
from .tools.common import Rejected
from .tools.signals import values_of
from .tools.strategies import account, fund_record, measured_bar
from .workingcopy import parse_cap

HOLDING_OVERLAP = 0.90


def replay(ctx, sid):
    """A recorded strategy run again as it was recorded, on this run's data and account, from its own first measured day."""
    spec, code = checked_spec(ctx.ledger, sid)
    signal_codes(ctx.ledger, spec)  # check the hashes and the store before replay
    signals = values_of(ctx, spec["signals"])
    funds = fund_record(ctx, spec["signals"])
    start, _ = measured_bar(ctx, signals, spec.get("stand_ins"), funds)
    inputs, local = account(ctx)
    make, _ = sandbox_factory(ctx.runner, code, inputs.market, signals, tag=ctx.run_id)
    options = {}
    if ctx.interval == "5m":
        options.update(schedule=read_schedule(code), placement_bars=spec["placement_bars"], enforce_flat=True)
    source = make(spec["params"])
    try:
        return simulate(inputs, funds.guard(source) if funds else source, start=start,
                        starting_cash=local["starting_cash"], max_orders_per_week=local["max_orders_per_week"],
                        **options)
    finally:
        close_source(source)


def _holdings(ctx, sid):
    return held(ctx, replay(ctx, sid))


def held(ctx, run):
    """The closing weights of the funds a run held, one row a day."""
    weights = run.weights
    if ctx.interval == "5m":
        weights = weights.groupby(weights.index.normalize()).mean()
    return weights.loc[:, weights.any()]


def _values(ctx, sid):
    card = ctx.ledger.read_signal(sid)
    signal_codes(ctx.ledger, dict(card, signals=[sid]))
    values = values_of(ctx, [sid])[sid]
    return pd.DataFrame(groups.table(values), index=ctx.market.days, columns=group_of(card.get("outcome")))


def _replay(inst, ledger, entries, store, strategies, read=None, parallel=1):
    """Work from the submitted runs' settings and caps, with only transient working copies: one at a time, which serves
    every run on the same data. `read`: what to keep of each instead of its holdings or values. `parallel`: how many of a
    copy's entries are read at a time. One that the machine stopped beside others (engine/stops.py) is read once more, alone."""
    read = read or (_holdings if strategies else _values)
    if store == intraday.TRACK:
        cap = intraday.blocks(inst)["signal_test_end" if strategies else "finder_cap"]
    else:
        cap, _ = store_cap(inst, open_storage(inst), store)
    by_run, by_data = defaultdict(list), defaultdict(list)
    for sid, entry in entries.items():
        by_run[entry.get("run")].append(sid)
    series, errors = {}, {}
    failures = (EvaluationError, LedgerError, RunError, Rejected, RunnerError, StrategyError, ValueError)

    def one(item, again=parallel > 1):
        ctx, sid = item
        try:
            series[sid] = read(ctx, sid)
        except failures as exc:
            if again and stopped(exc):
                return item
            errors[sid] = str(exc)

    for rid, ids in by_run.items():
        try:
            record = ledger.read_run(rid)
            if record["store"] != store or parse_cap(record["cap"]) > cap:
                raise ValueError("the run is outside this store's development period")
            if any(record["cap"] != entries[sid]["seen_through"] for sid in ids):
                raise ValueError("the submission and run caps disagree")
            by_data[same_data(inst, record)].append((record, ids))
        except failures as exc:
            errors.update(dict.fromkeys(ids, str(exc)))
    for some in by_data.values():
        try:
            with one_copy(inst, some[0][0], ledger) as context:
                work = []
                for record, ids in some:
                    try:
                        ctx = context(record, work[0][0] if work else None)
                        work.extend((ctx, sid) for sid in ids)
                    except failures as exc:
                        errors.update(dict.fromkeys(ids, str(exc)))
                with contextlib.suppress(*failures):
                    work and work[0][0].market               # once, before several ask for it. If it fails, each entry says why
                pool = ThreadPoolExecutor(parallel)
                try:
                    late = list(pool.map(one, work))
                finally:
                    pool.shutdown(cancel_futures=True)       # an interrupted list does not go on to its end
                for item in filter(None, late):
                    one(item, again=False)
        except failures as exc:
            errors.update(dict.fromkeys((sid for _, ids in some for sid in ids), str(exc)))
    order = [sid for ids in by_run.values() for sid in ids]
    return {sid: series[sid] for sid in order if sid in series}, errors


def holdings_overlap(a, b):
    """Common weight divided by the larger weight, summed over dates and funds.
    Shared time in cash alone must not make two different trades look alike."""
    a, b = a.align(b, join="outer", axis=1, fill_value=0.0)
    x, y = a.to_numpy(), b.to_numpy()
    total = np.maximum(x, y).sum()
    return float(np.minimum(x, y).sum() / total) if total else None


def _correlation(a, b):
    if a.shape[1] == b.shape[1] == 1:
        x, y = a.to_numpy()[:, 0], b.to_numpy()[:, 0]
        both = np.isfinite(x) & np.isfinite(y)
        return spearman(x[both], y[both])
    if min(a.shape[1], b.shape[1]) > 1:
        return groups.similarity(a.to_numpy(), tuple(a.columns), b.to_numpy(), tuple(b.columns))[1]
    return None


def _groups(series, strategies, threshold):
    """Connected groups and their strongest pair. Keep singletons visible too."""
    links = {sid: {} for sid in series}
    for left, right in combinations(sorted(series), 2):
        a, b = series[left].align(series[right], join="inner", axis=0)
        if len(a) < MIN_PAIRS:
            continue
        value = holdings_overlap(a, b) if strategies else _correlation(a, b)
        if value is not None and abs(value) > threshold:
            links[left][right] = links[right][left] = value
    seen = set()
    for sid in sorted(links):
        if sid in seen:
            continue
        members, pending = set(), [sid]
        while pending:
            here = pending.pop()
            if here in members:
                continue
            members.add(here)
            pending.extend(links[here].keys() - members)
        seen.update(members)
        pairs = ((a, b, score) for a in sorted(members) for b, score in links[a].items() if a < b)
        yield sorted(members), max(pairs, key=lambda p: abs(p[2]), default=None)


def _reason(entries, ids, strategies):
    """Give the rationale with the strongest recorded development evidence, never a test result."""
    scores = {}
    for sid in ids:
        entry = entries[sid]
        if strategies:
            outlook = (entry.get("development") or {}).get("outlook") or {}
            score = (outlook.get("screen") or outlook.get("edge") or {}).get("t")
        else:
            score = (entry.get("measurements") or {}).get("rank_correlation")
        if score is not None:
            scores[sid] = score if strategies else abs(score)
    field = "rationale" if strategies else "reason"
    if scores:
        best = max(scores, key=scores.get)
        measure = "development t" if strategies else "absolute rank correlation with outcome"
        return [f"  Strongest development evidence, {best} ({measure} {scores[best]:.3g})",
                f"    | {entries[best].get(field) or 'No reason recorded'}"]
    return ["  No comparable development scores."] + [
        f"    | {sid}  {entries[sid][field]}" for sid in ids if entries[sid].get(field)]


def _line(text):
    return " ".join(printable(text).split())


def listing(inst: Instance, kind: str, store: str | None = None, since: date | None = None) -> list[str]:
    strategies = kind == "strategies"
    threshold = HOLDING_OVERLAP if strategies else research_settings(inst)["duplicate_threshold"]
    settings, _, _ = evaluation_config(inst)
    by_store = defaultdict(dict)
    with read_ledger(inst.ledger_dir) as ledger:
        for item in ledger.strategies() if strategies else ledger.signals():
            if store and item["store"] != store:
                continue
            if strategies and item.get("status") != "submitted":
                continue
            if since and item["registered"][:10] < since.isoformat():
                continue
            sid = item["strategy_id" if strategies else "signal_id"]
            by_store[item["store"]][sid] = item
        signals = {sid for entries in by_store.values() for key, item in entries.items()
                   for sid in (item["signals"] if strategies else [key])}
        families = ledger.signal_families(signals)
    if not by_store:
        return [f"No matching {kind}."]
    measure = "daily holdings overlap" if strategies else "absolute rank correlation"
    lines = [f"{kind.capitalize()} grouped by {measure} above {threshold:.1%} on shared development bars."]
    for name, entries in sorted(by_store.items()):
        series, errors = _replay(inst, ledger, entries, name, strategies)
        lines.append(f"\n{name} — {len(entries)} {kind}")
        for number, (ids, pair) in enumerate(_groups(series, strategies, threshold), 1):
            lines.append(f"Group {number}  {', '.join(ids)}")
            if pair:
                a, b, score = pair
                why = f"{score:.2%} holdings overlap" if strategies else f"rank correlation {score:+.4f}"
                lines.append(f"  Closest pair {a} and {b} with {why}")
            for sid in ids:
                item = entries[sid]
                uses = f"  signals {', '.join(item['signals']) or 'none'}" if strategies else ""
                lines.append(f"  {sid} through {item['seen_through']}{uses}  | {_line(item.get('title', ''))}")
            lines.extend("  " + _line(line) for line in _reason(entries, ids, strategies))
        for sid, error in sorted(errors.items()):
            lines.append(f"  {sid} could not be compared  | {_line(error)}")
    lines.append("\nRecorded signal families")
    for ids, used in families:
        tests = family_tests(used, settings)
        lines.append(f"  {', '.join(ids)}  {tests['left']} of {tests['limit']} tests left")
    if not families:
        lines.append("  No signal families.")
    return lines
