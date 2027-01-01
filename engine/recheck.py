"""The owner's re-check: registered signals judged again by the rule in force (engine/heldback.py).

A card keeps the status it was registered with. When the rule changes, `research recheck-signals`
runs each card's stored code once on the bars it was measured on, checks that this gives the
result the card records, and applies the rule in force for what it predicts. By default it only lists
what would change, with the plain result and the one judged, and writes nothing. With
--record the outcome is added beside the card (`rechecks.jsonl`, engine/ledger.py), with its date
and the rule's number, and from then on decides which strategies may read the signal
(engine/confirmation.py). The card itself, its first status included, stays as it was.

Each card is measured as its own run was: a new working copy through that run's cap, the longer
history through the end of its held-back stretch and no further, and that run's settings. So a
card from an earlier or a later cut-off is judged on its own stretch, as is a duplicate. The
stored code ran in the sandbox when it was registered and does so again. No trial is counted, and
no run, strategy or evaluation is changed.
"""
from __future__ import annotations

import math
from collections.abc import Iterator, Mapping

import numpy as np

from .config import Instance
from .confirmation import confirmation, discount_of, status_text
from .heldback import ADDED_RULE, RULE, rule_of
from .ledger import Ledger, LedgerError
from .measure import spearman
from .outcomes import group_of, outcome_values, stored_outcome
from .payoff import high_and_low
from .runs import RunError, UnseenUnavailable, engine_commit, rebuilt
from .stock_groups import GroupError
from .storage import Unreachable
from .tools.signals import held_back_block


class LeftAlone(Exception):
    """Why a card is not re-checked, in plain words."""


def _same(a, b) -> bool:
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    return a == b


def _figures(unseen: Mapping) -> dict:
    """What a held-back measurement must give again. The figures of `high_low` are compared where
    the card has them: a card from before they existed does not."""
    m = unseen["measurements"]
    out = {k: unseen.get(k) for k in ("first_day", "last_day", "bars")}
    out.update({k: m.get(k) for k in ("usable_bars", "rank_correlation", "rank_correlation_range_90")})
    for k in ("mean_difference", "mean_difference_range_90"):
        if m.get("high_low"):
            out[k] = m["high_low"].get(k)
    return out


def _own_figures(m: Mapping, payoff: bool) -> dict:
    return {"usable_bars": m.get("usable_bars"),
            "result": (m.get("high_low") or {}).get("mean_difference") if payoff else m.get("rank_correlation")}


def _refuse(card: Mapping) -> None:
    """The cards that need no data to be left alone."""
    if group_of(card.get("outcome")):
        raise LeftAlone("it ranks a group of funds, and the rule for those has not changed")
    unseen = card.get("unseen")
    if not isinstance(unseen, Mapping):
        raise LeftAlone("it was registered in a run that held no bars back, so there is no measurement to re-check")
    if "measurements" not in unseen:
        raise LeftAlone(f"its held-back measurement is unavailable ({unseen.get('unavailable')}), so there is nothing to "
                        "reproduce")
    rule = rule_of(card["outcome"]["kind"])
    if (unseen.get("judged") or {}).get("rule") == rule:
        raise LeftAlone(f"it was registered under rule {rule} already")
    for r in card.get("rechecks") or []:
        if r.get("rule") == rule:
            raise LeftAlone(f"it was re-checked by rule {rule} on {r['date'][:10]} already")


def _judged(ctx, card: Mapping) -> tuple[dict, float | None]:
    """The `judged` block for the card, once its recorded results have been reproduced, and its plain rank
    correlation on the held-back bars."""
    try:
        data = ctx.signal_data(card, ctx.unseen_data(), fresh=True)
        market = data.market()
    except (UnseenUnavailable, GroupError) as e:
        raise LeftAlone(f"its bars cannot be read again: {e}") from None
    try:
        spec = stored_outcome(card, market.symbols, ctx.settings["max_horizon"], ctx.interval)
    except ValueError as e:
        raise LeftAlone(f"its outcome cannot be measured on this store: {e}") from None
    run = ctx.runner.run("signal", ctx.ledger.read_code(card["code_sha256"]), data,
                         tag=f"recheck-{ctx.run_id}")
    if not run.ok:
        raise LeftAlone("its stored code does not run to the end on this store")
    longer = np.asarray(run.arrays["signal"], dtype=np.float64)
    values = longer[:len(ctx.market)]
    block = held_back_block(ctx, market, values, longer, spec)
    outcomes = outcome_values(ctx.market, spec)
    usable = np.isfinite(values) & np.isfinite(outcomes)
    own, outcomes = values[usable], outcomes[usable]
    if spec.claim == "payoff":
        sides = high_and_low(own, np.ones(len(own), dtype=bool))
        result = None if sides is None else float(outcomes[sides[0]].mean() - outcomes[sides[1]].mean())
    else:
        result = spearman(own, outcomes)
    recorded, again = _figures(card["unseen"]), _figures(block)
    differ = [f"{k} was {recorded[k]} and is now {again.get(k)}" for k in recorded if not _same(recorded[k], again.get(k))]
    before = _own_figures(card["measurements"], spec.claim == "payoff")
    differ += [f"{k} on the finder's bars was {before[k]} and is now {v}"
               for k, v in {"usable_bars": len(own), "result": result}.items() if not _same(before[k], v)]
    if differ:
        raise LeftAlone("it does not reproduce what its card records (" + "; ".join(differ[:3]) + ")")
    return block["judged"], block["measurements"]["rank_correlation"]


def recheck(inst: Instance, store: str, ids: list[str] | None = None, record: bool = False) -> Iterator[dict]:
    """One row per signal of the store (or of `ids`), in the order of their runs: {"signal_id", "title", "duplicate_of",
    "before", "after", "plain", "judged", "recorded"}, or "left_alone" with the reason."""
    ledger = Ledger(inst.ledger_dir)
    cards = [ledger.read_signal(i) for i in ids] if ids else ledger.signals()
    other = [c["signal_id"] for c in cards if ids and c.get("store") != store]
    if other:
        raise RunError(f"not signals of the {store} store: {', '.join(other)}")
    by_run: dict = {}
    for card in cards:
        if card.get("store") == store:
            by_run.setdefault(card.get("run"), []).append(card)
    commit = engine_commit()[0]

    def row(card, **more):
        return {"signal_id": card["signal_id"], "title": card.get("title"), "duplicate_of": card.get("duplicate_of"),
                "before": status_text(confirmation(card)), "discount": discount_of(card), **more}

    for run_id, group in by_run.items():
        due = []
        for card in group:
            try:
                _refuse(card)
                due.append(card)
            except LeftAlone as e:
                yield row(card, left_alone=str(e))
        if not due:
            continue
        try:
            context = rebuilt(inst, ledger.read_run(run_id), ledger)
        except LedgerError:
            for card in due:
                yield row(card, left_alone="the record of the run that registered it is missing")
            continue
        with context as ctx:
            for card in due:
                try:
                    judged, plain = _judged(ctx, card)
                except (LeftAlone, Unreachable) as e:
                    yield row(card, left_alone=str(e))
                    continue
                entry = {"rule": judged["rule"], "judged": judged, "engine_commit": commit}
                after = confirmation({**card, "rechecks": [entry]})
                saved = record and ledger.add_recheck(card["signal_id"], dict(entry, confirmation=after))
                yield row(card, after=status_text(after), plain=plain, judged=judged, recorded=saved)


def report(rows: Iterator[dict], store: str, record: bool) -> Iterator[str]:
    """The command's output, line by line."""
    changed = same = left = 0
    yield f"Signals of the {store} store, judged by rule {RULE} (returns) or {ADDED_RULE} (volatility and volume):"
    for r in rows:
        name = f"{r['signal_id']} ({r['title']}" + (f"; duplicate of {r['duplicate_of']})" if r["duplicate_of"] else ")")
        if "left_alone" in r:
            left += 1
            yield f"  {name}: left alone, {r['before'] or 'no status'}. {r['left_alone'][:1].upper()}{r['left_alone'][1:]}."
            continue
        if r["after"] == r["before"]:
            same += 1
            text = f"{r['after']}, as before"
        else:
            changed += 1
            text = f"{r['before']} -> {r['after']}"
        j = r["judged"]
        if "unavailable" in j:
            detail = j["unavailable"]
        else:
            low, high = j["range_90"]
            both = "" if j["rule"] != ADDED_RULE else (f"plain rank_correlation {r['plain']:.4g} on the held-back bars. Beyond "
                                                       f"the baseline: {j['finder_result']:.4g} on the finder's bars, ")
            detail = (f"{both or j['statistic'] + ' '}{j['result']:.4g} on the held-back bars, {j['result_less_lean']:.4g} without its lean, "
                      f"90% range {low:.4g} to {high:.4g}")
            if r["discount"]:
                detail += f", less {r['discount']['d']:.2f} standard errors for its web source"
        yield f"  {name}: {text}. {detail[:1].upper()}{detail[1:]}."
    yield f"{changed} changed, {same} as before, {left} left alone."
    yield ("The outcomes are recorded beside the cards and now decide which signals a strategy may read." if record
           else "Nothing was written. Add --record to record these outcomes.")
