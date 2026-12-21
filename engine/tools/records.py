"""search_ledger and report_nothing_found."""
from __future__ import annotations

from ..ledger import now_utc
from ..runs import RunContext
from .common import Inputs, Reply, no_later

VISIBILITY_RULE = ("Titles, outcomes and statuses of all past work in this store are shown. Measurements and "
                   "details are shown only for work whose seen-through date is no later than this run's cap.")
HIDDEN = "seen through a later date than this run's cap"


def search_ledger(ctx: RunContext, args: dict) -> Reply:
    """Input: {"query": optional text; keeps items whose title or outcome contains it}.

    Output: {"cap", "rule", "signals": [...], "nothing_found": [...]} for the run's own store.
    Every signal shows signal_id, title, outcome and status. Work seen through a date no later
    than the run's cap also shows seen_through, predicts, reason, sources, notes, duplicate_of,
    trials_behind, measurements and free_form; for later work those are withheld and "hidden"
    says why. Nothing-found reports show report_id, title and status, and their reasons and
    what was tried under the same rule.
    """
    inp = Inputs(args, "query")
    query = (inp.text("query", 100, required=False) or "").lower()
    inp.check()
    signals, reports = [], []
    for card in ctx.ledger.signals():
        if card.get("store") != ctx.store:
            continue
        item = {"signal_id": card["signal_id"], "title": card.get("title"), "outcome": card.get("outcome"),
                "status": card.get("status")}
        if query and query not in f"{item['title']} {card.get('outcome_key')}".lower():
            continue
        if no_later(card.get("seen_through"), ctx.cap):
            behind = ctx.ledger.trials_behind_signal(card["signal_id"])
            item.update(seen_through=card.get("seen_through"), predicts=card.get("predicts"), reason=card.get("reason"),
                        sources=card.get("sources"), notes=card.get("notes"), duplicate_of=card.get("duplicate_of"),
                        trials_behind=behind["trials"], measurements=card.get("measurements"),
                        free_form=card.get("free_form"))
        else:
            item.update(measurements=None, hidden=HIDDEN)
        signals.append(item)
    for rep in ctx.ledger.nothing_found():
        if rep.get("store") != ctx.store:
            continue
        item = {"report_id": rep["report_id"], "title": rep.get("summary"), "status": "nothing_found"}
        if query and query not in str(item["title"]).lower():
            continue
        if no_later(rep.get("seen_through"), ctx.cap):
            item.update(seen_through=rep.get("seen_through"), reasons=rep.get("reasons"), tried=rep.get("tried"),
                        trials=rep.get("trials"))
        else:
            item.update(hidden=HIDDEN)
        reports.append(item)
    return Reply(result={"cap": ctx.cap, "rule": VISIBILITY_RULE, "signals": signals, "nothing_found": reports})


def report_nothing_found(ctx: RunContext, args: dict) -> Reply:
    """Input: {"summary": one line, "reasons": why nothing held up, "tried": what was tried}.

    Records the report and closes the run's assignment: after it, only list_universe and
    search_ledger still answer. Output: {"report_id", "assignment": "closed", "trials"}.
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
