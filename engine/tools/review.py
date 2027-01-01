"""Review a frozen submission, then either stop it or ask the fixed gates for a verdict."""
from __future__ import annotations

import fcntl
import re
from contextlib import contextmanager

from ..gates.claims import claim_of
from ..gates.tested import for_agents, report_for_agents
from ..ledger import HoldoutCountChanged, LedgerError, now_utc
from ..storage import Unreachable
from .common import NOT_LOADED, Inputs, Rejected, Reply, no_later
from .records import _confirmation
from .redaction import HIDDEN, Scrubber

CATEGORIES = ("history", "hidden_number", "special_case", "neighbours", "description", "signal_use", "other")


def _remaining(ctx):
    from ..evaluation import awaiting

    done = {e["strategy_id"] for e in ctx.ledger.evaluations() if e.get("run") == ctx.run_id}
    return [s for s in awaiting(ctx.ledger, ctx.store, ctx.cap)
            if s["strategy_id"] in ctx.record["submissions"] and s["strategy_id"] not in done]


def _pending(ctx):
    return [s for s in _remaining(ctx) if s["strategy_id"] not in ctx.record["evaluations_started"]]


def list_submissions(ctx, args):
    Inputs(args).check()
    earlier = ctx.ledger.evaluations()
    rows = []
    for spec in _pending(ctx):
        sid = spec["strategy_id"]
        rows.append({"strategy_id": sid, "title": spec["title"], "claim": claim_of(spec), "max_risk": spec.get("max_risk"), "signals": spec["signals"],
                     "evaluations": [{k: v for k, v in for_agents(e).items() if k != "evaluation_id"}
                                     for e in earlier if e["strategy_id"] == sid]})
    return Reply(result={"submissions": rows})


def _submission(ctx, sid):
    from ..evaluation import EvaluationError, checked_spec, signal_codes

    if sid in ctx.record["evaluations_started"]:
        raise Rejected("evaluated", "evaluate was already called for this strategy in this run")
    if not re.fullmatch(r"str-[0-9]{4,}", sid):
        raise Rejected("submission", "unknown strategy id")
    try:
        spec = ctx.ledger.read_strategy(sid)
    except LedgerError:
        raise Rejected("submission", "unknown strategy id") from None
    if spec["store"] != ctx.store or not no_later(spec["seen_through"], ctx.cap):
        raise Rejected("submission", "that strategy belongs to another store or was seen beyond this run's cap")
    if not any(s["strategy_id"] == sid for s in _pending(ctx)):
        raise Rejected("submission", "that strategy is not awaiting a verdict in this assignment")
    try:
        spec, code = checked_spec(ctx.ledger, sid)
        return spec, {"strategy": code, **signal_codes(ctx.ledger, spec)}
    except (EvaluationError, LedgerError):
        raise Rejected("submission", "the frozen submission or its signals failed the integrity check") from None


def read_submission(ctx, args):
    from ..evaluation import trials_behind

    inp = Inputs(args, "strategy_id")
    sid = inp.text("strategy_id", 40)
    inp.check()
    spec, code = _submission(ctx, sid)
    signals = []
    for signal_id in spec["signals"]:
        card = ctx.ledger.read_signal(signal_id)
        item = {"signal_id": signal_id, "code": code[signal_id], "predicts": card["predicts"],
                "reason": card["reason"]}
        found = _confirmation(ctx, card)
        if found is not None:
            item["confirmation"] = found          # the status and the reason's phrase, never a number
        signals.append(item)
    result = {key: spec[key] for key in ("strategy_id", "title", "description", "rationale", "params")}
    result.update(claim=claim_of(spec), max_risk=spec.get("max_risk"), code=code["strategy"], signals=signals, trials_behind=trials_behind(ctx.ledger, spec))
    if spec.get("interval") == "5m":
        result.update({key: spec[key] for key in ("interval", "schedule", "placement_bars")})
    if spec.get("stand_ins"):
        # {signal: its stand-in}: the code may read the stand-in only where the signal has no value
        result["stand_ins"] = spec["stand_ins"]
    return Reply(result=result, record={"strategy_id": sid})


def _evidence(pieces, code, reject):
    if not isinstance(pieces, list) or len(pieces) > 10 or (reject and not pieces):
        raise Rejected("evidence", "send a list of at most ten quotes, at least one for a rejection")
    checked = []
    for piece in pieces:
        if not isinstance(piece, dict):
            raise Rejected("evidence", "each piece of evidence needs a source, quote and why")
        inp = Inputs(piece, "source", "quote", "why")
        source = inp.text("source", 40)
        why = inp.text("why", 1000)
        inp.text("quote", 4000)
        inp.check()
        quote = piece["quote"]  # keep indentation
        if source not in code:
            raise Rejected("evidence", "source must be strategy or an id of a signal this strategy reads")
        lines, part = code[source].splitlines(), quote.splitlines()
        starts = [i + 1 for i in range(len(lines)) if lines[i:i + len(part)] == part]
        if not starts:
            raise Rejected("evidence", "quote must match one or more entire lines of the named code, including spaces")
        checked.append(dict(source=source, quote=quote, why=why, start_lines=starts))
    return checked


@contextmanager
def _changing(ctx):
    # Separate from the short ledger write lock. Parallel calls, even through
    # different servers, must see the previous review or evaluation before acting.
    with (ctx.ledger.path / ".git" / "review.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ctx.record = ctx.ledger.read_run(ctx.run_id)
        if ctx.record["status"] != "open":
            raise Rejected("closed", "this run has ended")
        yield


def review_code(ctx, args):
    inp = Inputs(args, "strategy_id", "finding", "category", "evidence", "notes")
    sid = inp.text("strategy_id", 40)
    finding = args.get("finding")
    category = args.get("category")
    notes = inp.text("notes", 4000, required=False)
    if finding not in ("clean", "reject"):
        inp.problem("finding must be clean or reject")
    if finding == "reject" and category not in CATEGORIES:
        inp.problem("a rejection needs a category from " + ", ".join(CATEGORIES))
    if finding == "clean" and category is not None:
        inp.problem("omit category for a clean review")
    inp.check()
    with _changing(ctx):
        spec, codes = _submission(ctx, sid)
        evidence = _evidence(args.get("evidence", []), codes, finding == "reject")
        review = dict(run=ctx.run_id, strategy_id=sid, checksum=spec["checksum"], finding=finding,
                      category=category, evidence=evidence, notes=notes, time=now_utc())
        ctx.record["reviews"][sid] = review
        ctx.record = ctx.ledger.update_run(ctx.run_id, f"review of {sid} in {ctx.run_id}: {finding}",
                                           reviews=ctx.record["reviews"])
    return Reply(result={"strategy_id": sid, "finding": finding}, record={"strategy_id": sid, "review": review})


def _close(ctx, tool):
    ctx.record = ctx.ledger.update_run(ctx.run_id, f"run {ctx.run_id}: assignment closed by {tool}",
                                       assignment_closed={"by": tool, "time": now_utc()})


def evaluate(ctx, args):
    from ..evaluation import EvaluationNotFinished, evaluate_strategy

    inp = Inputs(args, "strategy_id")
    sid = inp.text("strategy_id", 40)
    inp.check()
    with _changing(ctx):
        _submission(ctx, sid)
        review = ctx.record["reviews"].get(sid)
        if not review:
            raise Rejected("review", "call review_code for this strategy in this run before evaluate")
        # Reserve the attempt before starting any gate. Even a crash cannot give
        # this run another attempt or allow it to change its finding afterwards.
        ctx.record["evaluations_started"].append(sid)
        ctx.record = ctx.ledger.update_run(ctx.run_id, f"run {ctx.run_id}: evaluating {sid}",
                                           evaluations_started=ctx.record["evaluations_started"])
        try:
            record = evaluate_strategy(ctx.inst, sid, review=review, runner=ctx.runner)
        except Unreachable:
            if ctx.ledger.holdout_release(review["checksum"]) is not None:
                raise Rejected("not_finished", "The evaluation was not finished, because the connection to the data storage was lost during "
                               "the final test. This says nothing about the strategy, and it cannot be repeated.") from None
            # nothing was released or recorded, so the same call may be made again
            ctx.record["evaluations_started"].remove(sid)
            ctx.record = ctx.ledger.update_run(ctx.run_id, f"run {ctx.run_id}: the data to evaluate {sid} did not come",
                                               evaluations_started=ctx.record["evaluations_started"])
            raise
        except HoldoutCountChanged:
            raise Rejected("holdout", "Another strategy sharing a signal released its holdout. "
                           "This holdout is unused. A new run is needed to repeat the gates.") from None
        except EvaluationNotFinished as e:
            raise Rejected("not_finished", f"The evaluation was {e}. Nothing was recorded, and this says nothing about the "
                           "strategy. A new run is needed to repeat the gates.") from None
        if not _remaining(ctx):
            _close(ctx, "evaluate")
    result = {"strategy_id": sid, **for_agents(record), "holdout_released": record["holdout_released"],
              "report": report_for_agents(record)}
    # what the gates judged, every claim's figures side by side, and maximum risk without the kind of
    # each fund, which a disguised store keeps to itself; none when no gate ran. Only those of development: how a
    # final test went is for the owner.
    risk, figures = ({k: v for k, v in (record.get(name) or {}).items() if k == "development"} for name in ("maximum_risk", "figures"))
    risk = {period: {k: v for k, v in found.items() if k != "funds"} for period, found in risk.items()}
    result.update(claim=claim_of(ctx.ledger.read_strategy(sid)), figures=figures, maximum_risk=risk)
    return Reply(result=result, record={"strategy_id": sid, "evaluation_id": record["evaluation_id"]})


def nothing_to_evaluate(ctx, args):
    Inputs(args).check()
    with _changing(ctx):
        if ctx.record["assignment_closed"]:
            raise Rejected("closed", "this assignment is already closed")
        if _remaining(ctx):
            raise Rejected("assignment", "this assignment includes submissions to evaluate")
        _close(ctx, "nothing_to_evaluate")
    return Reply(result={"assignment": "closed"})


def _scrubber(ctx):
    """Privacy rules for evaluator replies outside frozen code."""
    if "review_scrubber" in ctx.cache:
        return ctx.cache["review_scrubber"]
    patterns = [r"(?<![\w.])(?:~|\.\.?)?/[\w.-]+(?:/[\w.-]*)+",
                r"(?<![\w.])/(?:root|home|tmp|var|opt|etc|usr|dev|proc|sys)\b"]
    private = set()
    if ctx.store_kind == "disguised":
        from .universe import disguise_names
        names = disguise_names(ctx.inst, ctx.store)
        private = (set(ctx.inst.all_tickers) | set(names)) - set(names.values())
    if private:
        patterns.append(r"(?<!\w)(?:" + "|".join(map(re.escape, private)) + r")(?!\w)")
    scrubber = Scrubber(ctx.inst, extra_patterns=patterns)
    ctx.cache["review_scrubber"] = scrubber
    return scrubber


def public_reply(ctx, doc):
    """Keep diagnostics from the engine and from submitted code on the trusted side."""
    if doc["status"] == "error" and doc["error"] != NOT_LOADED:
        doc["error"] = {"type": "EngineError", "message": "The engine could not complete this call.", "line": None}
    scrubber = _scrubber(ctx)

    def clean(value, *, report=False):
        if isinstance(value, str):
            return scrubber.text(value)
        if isinstance(value, dict):
            result = {}
            for k, v in value.items():
                # Both the field name and the id must survive a hidden string
                # such as "str". Only ids issued to this run are exempt.
                if (doc["status"] == "ok" and k == "strategy_id" and isinstance(v, str)
                        and re.fullmatch(r"str-[0-9]{4,}", v) and v in ctx.record["submissions"]):
                    result[k] = v
                elif doc["tool"] == "read_submission" and doc["status"] == "ok" and k == "code" and isinstance(v, str):
                    result[k] = v
                elif report and k in ("error", "detail") and v:
                    result[k] = HIDDEN
                else:
                    result[clean(k)] = clean(v, report=report or k == "report")
            return result
        if isinstance(value, list):
            return [clean(v, report=report) for v in value]
        return value

    return clean(doc)
