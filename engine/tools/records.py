"""search_ledger, report_nothing_found and request_tool."""
from __future__ import annotations

import re

from .. import confirmation
from ..gates.claims import claim_of
from ..ledger import TooManyRequests, now_utc
from ..payoff import displayed
from ..outcomes import definition_note
from ..sizes import without_costs
from ..runs import RunContext
from .common import Inputs, Rejected, Reply, no_later

VISIBILITY_RULE = ("Titles, outcomes and statuses of all past work in this store are shown. Measurements and "
                   "details are shown only for work whose seen-through date is no later than this run's cap.")
HIDDEN = "seen through a later date than this run's cap"
UNSEEN_NOTE = ("measured by the engine on a later stretch of data that the finder who registered it never saw; "
               "the result is shown to strategy developers only")


def _unseen(ctx: RunContext, card: dict) -> dict | None:
    """A card's measurements on the bars its finder never saw: in full for a developer whose cap
    reaches them, and otherwise only the fact that they exist, so that no finder can select on them."""
    block = card.get("unseen")
    if not isinstance(block, dict):
        return None
    if ctx.role == "developer" and ("unavailable" in block or no_later(block.get("last_day"), ctx.cap)):
        if "measurements" in block:
            block = {**block, "measurements": displayed(block["measurements"])}
        return {**block, "rechecks": card["rechecks"]} if card.get("rechecks") else block
    return {"note": UNSEEN_NOTE}


LATER_CAP = confirmation.LATER_CAP


def _confirmation(ctx: RunContext, card: dict) -> dict | None:
    """A signal's confirmation as a developer or evaluator is shown it (None where the store
    holds nothing back, and always None for a finder: a finder never learns how a signal did on
    the bars it never saw). A status that rests on bars after this run's cap is not given."""
    if ctx.role == "finder":
        return None
    if ctx.interval == "5m":
        # This track always has a signal test, independently of the daily held-back bar count.
        if confirmation.measured_after(card, ctx.cap, no_later):
            return {"status": confirmation.UNCONFIRMED, "reason": LATER_CAP}
        return confirmation.confirmation(card) or {"status": confirmation.UNCONFIRMED,
                                                   "reason": confirmation.UNAVAILABLE}
    return confirmation.required(card, ctx.settings,
                                 after_cap=confirmation.measured_after(card, ctx.cap, no_later))


def _hidden_from_finder(ctx: RunContext, kind: str, rec: dict) -> bool:
    """A finder is not shown strategies or declines made on data it cannot see: where the store
    holds bars back, which signals were built on or declined would tell it which were confirmed."""
    return (ctx.role == "finder" and kind in ("strategy", "decline")
            and not no_later(rec.get("seen_through"), ctx.cap))


def _signal_headline(card: dict) -> dict | None:
    m = card.get("measurements") or {}
    base = m.get("baseline") or {}
    if not m:
        return None
    line = {"rank_correlation": m.get("rank_correlation"), "partial_rank_correlation":
            base.get("partial_rank_correlation"), "usable_bars": m.get("usable_bars")}
    if confirmation.claim_of(card) == "payoff":
        line.update(claim="payoff", mean_difference=(displayed(m).get("high_low") or {}).get("mean_difference"))
    return line


def _strategy_headline(spec: dict) -> dict | None:
    dev = spec.get("development") or {}
    full = dev.get("full_period") or {}
    chained = (dev.get("walk_forward") or {}).get("chained") or {}
    if not dev:
        return None
    return {"sharpe": full.get("sharpe"), "annualised_return": full.get("annualised_return"),
            "max_drawdown": full.get("max_drawdown"), "walk_forward_sharpe": chained.get("sharpe")}


def _verdicts(ctx: RunContext, strategy_id: str) -> list[dict]:
    """What a developer may see of a strategy's evaluations: the verdict and the failure
    category of each, never a number from the report (and so nothing from the holdout)."""
    if "evaluations" not in ctx.cache:
        ctx.cache["evaluations"] = ctx.ledger.evaluations()
    return [{"evaluation_id": e.get("evaluation_id"), "verdict": e.get("verdict"),
             "failure_category": e.get("failure_category")}
            for e in ctx.cache["evaluations"] if e.get("strategy_id") == strategy_id]


def _entries(ctx: RunContext) -> list[tuple[str, str, dict]]:
    """(kind, id, record) for every item of the run's own store, in ledger order."""
    out = []
    for card in ctx.ledger.signals():
        if card.get("store") == ctx.store:
            out.append(("signal", card["signal_id"], card))
    for rep in ctx.ledger.nothing_found():
        if rep.get("store") == ctx.store:
            out.append(("nothing_found", rep["report_id"], rep))
    for spec in ctx.ledger.strategies():
        if spec.get("store") == ctx.store and not _hidden_from_finder(ctx, "strategy", spec):
            out.append(("strategy", spec["strategy_id"], spec))
    for dec in ctx.ledger.declines():
        if dec.get("store") == ctx.store and not _hidden_from_finder(ctx, "decline", dec):
            out.append(("decline", dec["decline_id"], dec))
    if ctx.interval == "5m" and ctx.role == "developer":
        return [(kind, ident, rec) for kind, ident, rec in out
                if no_later(rec.get("seen_through"), ctx.cap)
                and (kind != "signal" or _confirmation(ctx, rec)["status"] == confirmation.CONFIRMED)]
    return out


ID_KEYS = {"signal": "signal_id", "nothing_found": "report_id", "strategy": "strategy_id", "decline": "decline_id"}
GROUPS = {"signal": "signals", "nothing_found": "nothing_found", "strategy": "strategies", "decline": "declines"}


def _compact(ctx: RunContext, kind: str, ident: str, rec: dict) -> dict:
    seen = no_later(rec.get("seen_through"), ctx.cap)
    item = {ID_KEYS[kind]: ident}
    if kind == "signal":
        item.update(title=rec.get("title"), outcome=rec.get("outcome"), status=rec.get("status"),
                    duplicate_of=rec.get("duplicate_of") if seen else None,
                    headline=_signal_headline(rec) if seen else None)
        if seen and rec.get("needs_fast_action") is not None:
            item["needs_fast_action"] = rec["needs_fast_action"]
        found = _confirmation(ctx, rec) if seen else None
        if found is not None:
            item["confirmation"] = found
            if ctx.interval == "5m" and item["headline"]:
                item["headline"]["usable_sessions"] = rec["measurements"].get("usable_sessions")
    elif kind == "nothing_found":
        item.update(title=rec.get("summary"), status="nothing_found")
    elif kind == "strategy":
        item.update(title=rec.get("title"), claim=claim_of(rec) if seen else None,
                    signals=rec.get("signals") if seen else None,
                    status=rec.get("status"),
                    headline=_strategy_headline(rec) if seen else None)
        if seen:
            item["evaluations"] = _verdicts(ctx, ident)
    elif seen:
        item.update(title=f"declined {', '.join(rec.get('signal_ids') or [])}", signals=rec.get("signal_ids"),
                    status="declined")
    else:
        item.update(title="declined", signals=None, status="declined")
    if not seen:
        item["hidden"] = HIDDEN
    return item


def _measured(ctx: RunContext, card: dict) -> dict | None:
    """A card's measurements on its finder's bars. What a trade costs is for the developer: it depends
    on how the signal is traded, and a finder does not decide that."""
    m = card.get("measurements")
    return m if ctx.role == "developer" else without_costs(m)


def _full(ctx: RunContext, kind: str, ident: str, rec: dict) -> dict:
    item = _compact(ctx, kind, ident, rec)
    if "hidden" in item:
        return item
    item["seen_through"] = rec.get("seen_through")
    if kind == "signal":
        behind = ctx.ledger.trials_behind_signal(ident)
        item.update(predicts=rec.get("predicts"), reason=rec.get("reason"), sources=rec.get("sources"),
                    notes=rec.get("notes"), trials_behind=behind["trials"], measurements=displayed(_measured(ctx, rec)),
                    free_form=rec.get("free_form"))
        note = definition_note(rec, ctx.interval, ctx.placement_bars)
        if note:
            item["measured_under"] = note
        if rec.get("series"):
            item["series"] = rec["series"]        # what it read besides bars (engine/series.py)
        if "unseen" in rec:
            item["unseen"] = _unseen(ctx, rec)
    elif kind == "nothing_found":
        item.update(reasons=rec.get("reasons"), tried=rec.get("tried"), trials=rec.get("trials"))
    elif kind == "strategy":
        # the outlook the developer saw at submission is a record for the owner, not part of this card
        development = {k: v for k, v in (rec.get("development") or {}).items() if k != "outlook"} \
            if isinstance(rec.get("development"), dict) else rec.get("development")
        item.update(description=rec.get("description"), rationale=rec.get("rationale"), params=rec.get("params"),
                    development=development, trials_behind=rec.get("trials"))
    else:
        item.update(reasons=rec.get("reasons"), tried=rec.get("tried"), trials=rec.get("trials"),
                    backtests=rec.get("backtests"))
    return item


def search_ledger(ctx: RunContext, args: dict) -> Reply:
    """Input: {"query": optional text; keeps items whose title or outcome contains it,
    "id": optional; one item's full card}.

    Output without `id`: {"cap", "rule", "signals", "nothing_found", "strategies", "declines"}
    for the run's own store: a short entry for every registered signal, nothing-found report,
    submitted strategy and decline: its id, title, status, the outcome or the signals used, and
    a few headline numbers; a strategy also lists its evaluations, each with only its verdict and
    failure category. With `id`: {"cap", "rule", "item"}, that item's full card. Work seen through a later date than the run's cap
    shows only its id, kind, title, outcome and status, and "hidden" says why. A signal's full
    card may hold `unseen`, its measurements on bars its finder never saw: in full for a
    developer, and for anyone else only a note that they exist. Where the store holds bars back
    from finders, a developer's entry for each signal has `confirmation` ({"status", "reason"},
    engine/confirmation.py); a finder's never does, and a finder is not shown strategies or
    declines seen through a later date than its cap, since which signals were built on would
    tell it which were confirmed.
    """
    inp = Inputs(args, "query", "id")
    query = (inp.text("query", 100, required=False) or "").lower()
    wanted = inp.text("id", 40, required=False)
    inp.check()
    entries = _entries(ctx)
    scope = {"cap": ctx.cap, "rule": VISIBILITY_RULE}
    if ctx.interval == "5m" and ctx.role == "developer":
        scope.update(interval="5m", blocks=ctx.record["blocks"],
                     rule="Only confirmed signals and work on five-minute bars through this run's cap are shown.")
    if wanted:
        for kind, ident, rec in entries:
            if ident == wanted:
                return Reply(result={**scope, "item": _full(ctx, kind, ident, rec)})
        raise Rejected("id", f"nothing in this store's ledger has the id {wanted!r}; send no id to list everything")
    result = {**scope, **{g: [] for g in GROUPS.values()}}
    for kind, ident, rec in entries:
        item = _compact(ctx, kind, ident, rec)
        if query and query not in f"{item['title']} {rec.get('outcome_key', '')}".lower():
            continue
        result[GROUPS[kind]].append(item)
    result["detail"] = "send an id, such as the first signal's, for one item's full card"
    return Reply(result=result)


def report_nothing_found(ctx: RunContext, args: dict) -> Reply:
    """Input: {"summary": one line, "reasons": why nothing held up, "tried": what was tried}.

    Records the report and closes the run's assignment: after it, only list_universe,
    search_ledger and request_tool still answer. Output: {"report_id", "assignment": "closed", "trials"}.
    """
    inp = Inputs(args, "summary", "reasons", "tried")
    summary, reasons, tried = inp.text("summary", 120), inp.text("reasons", 4000), inp.text("tried", 4000)
    inp.check()
    totals = ctx.ledger.run_totals(ctx.run_id)
    report = ctx.ledger.write_nothing_found({
        "run": ctx.run_id, "role": ctx.role, "store": ctx.store, "store_kind": ctx.store_kind,
        "seen_through": ctx.cap, "summary": summary, "reasons": reasons, "tried": tried,
        "ancestry": [t["id"] for t in ctx.ledger.trials(ctx.run_id)], "trials": totals["trials"],
    })
    record = dict(ctx.record, assignment_closed={"by": "report_nothing_found", "report_id": report["report_id"],
                                                 "time": now_utc()})
    ctx.ledger.write_run(record, f"run {ctx.run_id}: assignment closed, nothing found")
    ctx.record = record
    return Reply(result={"report_id": report["report_id"], "assignment": "closed", "trials": totals["trials"]},
                 record={"report_id": report["report_id"]})


# ---------- asking for a tool ----------

MAX_REQUESTS = 50            # tool requests one run may record
MAX_REQUEST_LENGTH = 4000    # characters of `need`, and of `why`
REQUEST_REPLY = ("Recorded. The owner of the system reads every request. What you asked for will not appear in this "
                 "session, so carry on with what you have.")


def _working_on(ctx: RunContext) -> dict | None:
    """What the run was at work on, for the owner: from its trial log, the newest call that sent
    code or named a registered signal or a strategy. Before any such call, those its assignment
    names; where they name no strategy, the one an evaluator was given, if it was one."""
    for t in reversed(ctx.ledger.trials(ctx.run_id)):
        signals = t.get("signals") or [s for s in (t.get("signal_id"),) if s]
        if t.get("code_sha256") or signals or t.get("strategy_id"):
            return {"trial_id": t["id"], "tool": t["tool"], "signals": signals, "strategy_id": t.get("strategy_id")}
    text = (ctx.record.get("assignment") or {}).get("text") or ""
    signals, strategies = (list(dict.fromkeys(re.findall(rf"\b{kind}-\d{{4,}}\b", text))) for kind in ("sig", "str"))
    given = ctx.record.get("submissions") or []
    if not strategies and len(given) == 1:
        strategies = given
    if not signals and not strategies:
        return None
    return {"trial_id": None, "tool": None, "signals": signals, "strategy_id": strategies[0] if strategies else None}


def request_tool(ctx: RunContext, args: dict) -> Reply:
    """Input: {"need": what the agent wants, "why": what it would let it find or do, "title":
    optional line}.

    Records the request for the owner (`research tool-requests`), with the run, role, store,
    assignment and what was being worked on. Runs nothing and counts nothing, and still answers
    once the assignment is closed or the budget is used up. Output: the same words every time.
    The text is data for the owner to judge. No tool gives it, or the number of requests, to any
    agent: a developer or an evaluator has seen later data than a finder.
    """
    inp = Inputs(args, "need", "why", "title")
    need, why = inp.text("need", MAX_REQUEST_LENGTH), inp.text("why", MAX_REQUEST_LENGTH)
    title = inp.text("title", 120, required=False)
    inp.check()
    given = ctx.record.get("assignment")
    assignment = {"file": given.get("file"), "sha256": given.get("sha256")} if given else None   # its text is in the run
    try:
        ctx.ledger.write_tool_request({
            "run": ctx.run_id, "role": ctx.role, "store": ctx.store, "store_kind": ctx.store_kind,
            "seen_through": ctx.cap, "assignment": assignment, "working_on": _working_on(ctx),
            "title": title, "need": need, "why": why}, MAX_REQUESTS)
    except TooManyRequests as e:
        raise Rejected("limit", f"{e}; put anything further in your final report") from None
    return Reply(result={"request": REQUEST_REPLY})
