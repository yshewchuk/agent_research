"""Review a frozen submission, then either stop it or ask the fixed gates for a verdict."""
from __future__ import annotations

import fcntl
import io
import re
import tokenize
from contextlib import contextmanager

from ..ledger import HoldoutCountChanged, LedgerError, now_utc
from .common import Inputs, Rejected, Reply, no_later
from .redaction import HIDDEN, Scrubber

CATEGORIES = ("history", "hidden_number", "special_case", "neighbours", "description", "signal_use", "other")


def _pending(ctx):
    from ..evaluation import awaiting

    return [s for s in awaiting(ctx.ledger, ctx.store, ctx.cap)
            if s["strategy_id"] in ctx.record["submissions"] and s["strategy_id"] not in ctx.record["evaluations_started"]]


def list_submissions(ctx, args):
    Inputs(args).check()
    earlier = ctx.ledger.evaluations()
    rows = []
    for spec in _pending(ctx):
        sid = spec["strategy_id"]
        rows.append({"strategy_id": sid, "title": spec["title"], "signals": spec["signals"],
                     "evaluations": [{"verdict": e["verdict"], "failure_category": e["failure_category"]}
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
        signals.append({"signal_id": signal_id, "code": code[signal_id], "predicts": card["predicts"],
                        "reason": card["reason"]})
    result = {key: spec[key] for key in ("strategy_id", "title", "description", "rationale", "params")}
    result.update(code=code["strategy"], signals=signals, trials_behind=trials_behind(ctx.ledger, spec))
    return Reply(result=result, record={"strategy_id": sid})


def _source_view(code: str, scrubber: Scrubber) -> str:
    """Mask only text in comments and string literals. Preserve every other
    character, including spacing and division operators, at its original line."""
    offsets = [0] + [m.end() for m in re.finditer("\n", code)]
    parts, end = [], 0
    for token in tokenize.generate_tokens(io.StringIO(code).readline):
        # Python 3.12 and later separate the literal parts of formatted strings.
        if tokenize.tok_name[token.type] not in ("COMMENT", "STRING", "FSTRING_MIDDLE", "TSTRING_MIDDLE"):
            continue
        start = offsets[token.start[0] - 1] + token.start[1]
        parts.append(code[end:start])
        end = offsets[token.end[0] - 1] + token.end[1]
        parts.append(scrubber.text(code[start:end]))
    return "".join(parts) + code[end:]


def _evidence(pieces, code, reject, scrubber):
    if not isinstance(pieces, list) or len(pieces) > 10 or (reject and not pieces):
        raise Rejected("evidence", "send a list of at most ten quotes, at least one for a rejection")
    checked, visible = [], {}
    for piece in pieces:
        if not isinstance(piece, dict):
            raise Rejected("evidence", "each piece of evidence needs a source, quote and why")
        inp = Inputs(piece, "source", "quote", "why", "start_line")
        source = inp.text("source", 40)
        why = inp.text("why", 1000)
        inp.text("quote", 4000)
        first = piece.get("start_line")
        if "start_line" in piece and (type(first) is not int or first < 1):
            inp.problem("start_line must be a positive integer")
        inp.check()
        quote = piece["quote"]  # keep indentation
        if source not in code:
            raise Rejected("evidence", "source must be strategy or an id of a signal this strategy reads")
        if source not in visible:
            visible[source] = _source_view(code[source], scrubber).splitlines()
        lines, part = visible[source], quote.splitlines()
        starts = [i + 1 for i in range(len(lines)) if lines[i:i + len(part)] == part]
        if first is not None:
            starts = [first] if first in starts else []
        if not starts:
            raise Rejected("evidence", "quote must match one or more entire lines of the named code, including spaces")
        if len(starts) > 1 and HIDDEN in quote:
            frozen = code[source].splitlines()
            originals = {tuple(frozen[i - 1:i - 1 + len(part)]) for i in starts}
            if len(originals) > 1:
                raise Rejected("evidence", "masking makes several lines look the same. Give the first line number "
                               "in start_line (counting from 1), or quote more context.")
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
        evidence = _evidence(args.get("evidence", []), codes, finding == "reject", _scrubber(ctx))
        review = dict(run=ctx.run_id, strategy_id=sid, checksum=spec["checksum"], finding=finding,
                      category=category, evidence=evidence, notes=notes, time=now_utc())
        ctx.record["reviews"][sid] = review
        ctx.ledger.write_run(ctx.record, f"review of {sid} in {ctx.run_id}: {finding}")
    return Reply(result={"strategy_id": sid, "finding": finding}, record={"strategy_id": sid, "review": review})


def _close(ctx, tool):
    ctx.record["assignment_closed"] = {"by": tool, "time": now_utc()}
    ctx.ledger.write_run(ctx.record, f"run {ctx.run_id}: assignment closed by {tool}")


def evaluate(ctx, args):
    from ..evaluation import evaluate_strategy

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
        ctx.ledger.write_run(ctx.record, f"run {ctx.run_id}: evaluating {sid}")
        try:
            record = evaluate_strategy(ctx.inst, sid, review=review)
        except HoldoutCountChanged:
            raise Rejected("holdout", "Another strategy sharing a signal released its holdout. "
                           "This holdout is unused. A new run is needed to repeat the gates.") from None
        done = {e["strategy_id"] for e in ctx.ledger.evaluations() if e.get("run") == ctx.run_id}
        if done.issuperset(ctx.record["submissions"]):
            _close(ctx, "evaluate")
    result = {k: record[k] for k in ("strategy_id", "evaluation_id", "verdict", "failure_category",
                                      "holdout_released", "report")}
    return Reply(result=result, record={"strategy_id": sid, "evaluation_id": record["evaluation_id"]})


def nothing_to_evaluate(ctx, args):
    Inputs(args).check()
    with _changing(ctx):
        if ctx.record["assignment_closed"]:
            raise Rejected("closed", "this assignment is already closed")
        if ctx.record["submissions"]:
            raise Rejected("assignment", "this assignment includes submissions to evaluate")
        _close(ctx, "nothing_to_evaluate")
    return Reply(result={"assignment": "closed"})


def _scrubber(ctx):
    """Use the same privacy rules when publishing source and verifying evidence."""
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
    if doc["status"] == "error":
        doc["error"] = {"type": "EngineError", "message": "The engine could not complete this call.", "line": None}
    scrubber = _scrubber(ctx)

    def clean(value, *, report=False):
        if isinstance(value, str):
            return scrubber.text(value)
        if isinstance(value, dict):
            result = {}
            for k, v in value.items():
                if doc["tool"] == "read_submission" and k == "code" and isinstance(v, str):
                    result[k] = _source_view(v, scrubber)
                elif report and k in ("error", "detail") and v:
                    result[k] = HIDDEN
                else:
                    result[clean(k)] = clean(v, report=report or k == "report")
            return result
        if isinstance(value, list):
            return [clean(v, report=report) for v in value]
        return value

    return clean(doc)
