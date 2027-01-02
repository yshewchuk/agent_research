"""What every tool shares: the reply a tool gives, input validation, and the one place
where a call is written to the trial log."""
from __future__ import annotations

import math
import time
import traceback
from dataclasses import dataclass, field
from typing import Callable

from .. import looked
from ..runner import MAX_MESSAGE, RunnerError, StrategyError
from ..runs import RunContext, open_run
from ..sources import ENGINE_WEB_TOOLS
from ..staticcheck import check_code, rejection_message
from ..storage import Unreachable
from ..workingcopy import parse_cap

MAX_CODE_BYTES = 50_000
MAX_FREE_FORM = 20
MAX_NAME = 40              # how much of an unknown field's name is quoted back
# tools that stop working once the run's assignment has been closed
ENDED_BY_CLOSING = ("stock_group", "rank_stocks", "explore", "chart", "test_signal", "register_signal", "correct_signal",
                    "report_nothing_found", "check_constraints", "run_research_backtest", "submit_strategy", "decline", *ENGINE_WEB_TOOLS)
# kept by the tool itself, in the ledger (engine/ledger.py says why) or beside the transcript (tools/web.py, tools/reports.py), and left out
# of the trial log, so these calls use up no budget and change no other tool's reply
NOT_IN_THE_TRIAL_LOG = ("request_tool", "read_report", *ENGINE_WEB_TOOLS)


# what every tool says when the lake cannot be reached. Neither text says where it lies or what was asked for
NOT_LOADED = {
    "type": "DataNotLoaded", "line": None,
    "message": ("The data for this call could not be loaded, because the connection to the data storage is down or keeps breaking off. "
                "The code is not at fault, and the call counts no trial. You can make the same call again, best after a few minutes.")}
# and for a part of a reply that stands without it
NOT_LOADED_PART = ("the data for it could not be loaded, because the connection to the data storage is down or keeps breaking off; the code "
                   "is not at fault")


class ToolError(Exception):
    """The call could not be made at all (unknown tool); nothing is logged."""


class Rejected(Exception):
    """The call was refused by a check. Logged with status `rejected`. It counts no trial when
    it was refused before any submitted code ran (as the checks `input`, `static`, `closed` and
    `trial` normally are), and one when the code had run (`look_ahead`, `free_form`). What
    decides is the run context's `code_ran`, not the name of the check: see `trials_counted`."""

    def __init__(self, check: str, message: str, problems: list[dict] | None = None, outcome: dict | None = None,
                 record: dict | None = None, code: str | None = None):
        super().__init__(message)
        self.check, self.message, self.problems = check, message, problems
        self.outcome, self.record, self.code = outcome, record or {}, code

    def as_dict(self) -> dict:
        d = {"check": self.check, "message": self.message}
        if self.problems:
            d["problems"] = self.problems
        return d


@dataclass
class Reply:
    status: str = "ok"                       # ok | rejected | error
    result: dict = field(default_factory=dict)
    trials: int = 0                          # what an ok call counts; other calls are counted by `trials_counted`
    code: str | None = None                  # logged by content hash (defaults to the submitted code)
    outcome: dict | None = None
    signal_id: str | None = None
    measurements: dict | None = None
    rejection: dict | None = None
    error: dict | None = None
    record: dict = field(default_factory=dict)   # further fields for the trial log only
    output: dict | None = None               # what the call returned, kept in the ledger beside its trial (explore)
    order: list[str] | None = None           # the ids on a page of the ledger, in order: for its summary (summaries.py)


# ---------- input validation ----------

class Inputs:
    """A tool's input, read field by field. A problem with a field is noted, not raised, and
    `check` then refuses the call once with every problem in it, so that a caller does not have
    to find them one call at a time."""

    def __init__(self, args: dict, *allowed: str):
        self.args, self.problems = args, []
        unknown = sorted((str(k) for k in set(args) - set(allowed)))
        if unknown:
            self.problem(f"unknown input field(s): {', '.join(k[:MAX_NAME] for k in unknown[:10])}"
                         f"{' and more' if len(unknown) > 10 else ''}; "
                         f"this tool takes: {', '.join(allowed) if allowed else 'no input'}")

    def problem(self, message: str) -> None:
        self.problems.append(message)

    def text(self, key: str, limit: int, required: bool = True) -> str | None:
        """A text field, stripped. An optional one that is left out, null or blank (empty, or
        only spaces) is absent: None, and no problem. Anything that is not text is a problem."""
        v = self.args.get(key)
        if not required:
            if v is None or (isinstance(v, str) and not v.strip()):
                return None
            if not isinstance(v, str):
                self.problem(f"{key} is optional, and must be text when given")
                return None
        elif not isinstance(v, str) or not v.strip():
            self.problem(f"{key} is required and must be text")
            return None
        v = v.strip()
        if len(v) > limit:
            self.problem(f"{key} is longer than {limit} characters")
            return None
        return v

    def flag(self, key: str) -> bool:
        v = self.args.get(key, False)
        if not isinstance(v, bool):
            self.problem(f"{key} must be true or false")
            return False
        return v

    def code(self, entry: str, signature: str = "(data)") -> str | None:
        """The submitted code as text (before the static check), or None with the problem noted."""
        code = self.args.get("code")
        if not isinstance(code, str) or not code.strip():
            self.problem(f"code is required: the text of a Python function named {entry}{signature}")
            return None
        if len(code.encode("utf-8", "replace")) > MAX_CODE_BYTES:
            self.problem(f"code is longer than {MAX_CODE_BYTES} bytes")
            return None
        return code

    def take(self, validator: Callable, *args):
        """Run a validator that raises `Rejected` or `ValueError` for bad input. Its result, or
        None with the problem noted."""
        try:
            return validator(*args)
        except Rejected as r:
            self.problem(r.message)
        except ValueError as e:
            self.problem(str(e))
        return None

    def check(self, outcome: dict | None = None) -> None:
        """Refuse the call if anything was wrong, naming every problem."""
        if not self.problems:
            return
        if len(self.problems) == 1:
            message = self.problems[0]
        else:
            message = f"{len(self.problems)} problems with the input: " + " ".join(
                f"({i}) {m}" for i, m in enumerate(self.problems, 1))
        raise Rejected("input", message, [{"message": m} for m in self.problems], outcome=outcome)


def submitted_code(args) -> str | None:
    """The code of a call, if it carries any that is fit to store."""
    code = args.get("code") if isinstance(args, dict) else None
    if isinstance(code, str) and 0 < len(code.encode("utf-8", "replace")) <= MAX_CODE_BYTES:
        return code
    return None


def static_check(ctx: RunContext, code: str, outcome: dict | None = None, reads_later: bool = False) -> str:
    """The code, once the static check has passed it. Nothing has run at this point. reads_later:
    the code is for explore or chart, which may use `study`."""
    problems = check_code(code, ctx.day_range, reads_later)
    if problems:
        if ctx.day_range and problems != check_code(code, (ctx.day_range[0], parse_cap(ctx.cap)), reads_later):
            # a day number after this run's cap: whether it is refused says how far the store goes on
            ctx.cache["looked_further"] = True
        raise Rejected("static", rejection_message(problems), [p.as_dict() for p in problems], outcome=outcome)
    return code


FORM_CHECKS = ("input", "static", "declarations", "schedule")


def refused_for_its_form(ctx: RunContext, reply: Reply) -> bool:
    """Whether a call was refused for how it was written, before anything ran. Such a call uses up
    no tool call. It can tell nothing about the data: what these checks look at is the call's own
    text, the engine's limits, what list_universe says and which pages the session has opened. A refusal that rests on anything else
    (the ledger, how much history a signal has, a day after the run's cap) does use one up, and so
    does every call whose code ran."""
    return (reply.status == "rejected" and not ctx.code_ran and (reply.rejection or {}).get("check") in FORM_CHECKS
            and not ctx.cache.get("looked_further"))


def no_later(seen_through, cap) -> bool:
    """Whether work seen through `seen_through` may show its measurements to a run capped at `cap`."""
    if isinstance(seen_through, bool) or isinstance(cap, bool):
        return False
    if isinstance(seen_through, int) and isinstance(cap, int):
        return seen_through <= cap
    if isinstance(seen_through, str) and isinstance(cap, str):
        return seen_through <= cap                    # ISO dates order as text
    return False


def json_safe(obj):
    """A copy fit for strict JSON: non-finite numbers become null, tuples become lists."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    if hasattr(obj, "item"):                          # a numpy scalar
        return json_safe(obj.item())
    return str(obj)


# ---------- one call ----------

def trials_counted(status: str, trials: int, code_ran: bool) -> int:
    """How many trials a call counts.

    An `ok` call counts what its tool says (test_signal 1 plus 1 per free-form value, explore
    and chart 1, the others 0). Any other call counts 1 if the code submitted in it ran on data
    and 0 if it did not. A failure is not free once code has run: an exception's message, the
    number of bars a look-ahead rejection reports, or simply whether the call failed, is chosen
    by the code and can carry information about the data out.

    So: an exception raised by the code, output the engine refuses, a time, processor, memory
    or output limit, a crash, and a `look_ahead` or `free_form` rejection each count 1. A call
    refused before any code runs (`input`, `static`, `closed`, `trial`), and a call in which the
    sandbox did not start (`RunnerError`), count 0. So does one whose data could not be loaded
    (NOT_LOADED), even if code had run by then: see `call`. A refusal for the call's form also uses up no
    tool call: see `refused_for_its_form`.
    """
    if status == "ok":
        return int(trials)
    return 1 if code_ran else 0


def call(inst, run_id: str, name: str, args, tools: dict[str, Callable[[RunContext, dict], Reply]],
         role_tools: dict[str, tuple[str, ...]] | None = None) -> dict:
    """Run one tool for a run, write the call to the trial log, and return the tool's one JSON
    document. Every call is logged, whatever its fate, and `trials_counted` says what it counts
    (NOT_IN_THE_TRIAL_LOG names the exceptions, whose documents have no `trial_id`).
    A tool that is not one of the run's role's tools is refused before anything is logged."""
    if name not in tools:
        raise ToolError(f"unknown tool {name!r}; the tools are: {', '.join(tools)}")
    ctx = open_run(inst, run_id)
    if role_tools is not None and name not in role_tools.get(ctx.role, ()):
        raise ToolError(f"{name} is not a tool of the {ctx.role}; its tools are: "
                        f"{', '.join(role_tools.get(ctx.role, ()))}")
    started = time.monotonic()
    try:
        if not isinstance(args, dict):
            raise Rejected("input", "the tool's input must be a JSON object")
        if ctx.closed and name in ENDED_BY_CLOSING:
            by = (ctx.record.get("assignment_closed") or {}).get("by") or "report_nothing_found"
            raise Rejected("closed", f"this run's assignment was closed by {by}; start a new run")
        reply = tools[name](ctx, args)
    except Rejected as r:
        reply = Reply(status="rejected", rejection=r.as_dict(), outcome=r.outcome, record=r.record, code=r.code)
    except StrategyError as e:
        # the strategy's own failure (an exception, a limit, an answer out of form): its code ran
        reply = Reply(status="error", error=e.error)
    except Unreachable as e:
        reply = Reply(status="error", error=NOT_LOADED, record={"not_loaded": str(e)})
    except RunnerError as e:
        reply = Reply(status="error", error={"type": "RunnerError", "message": str(e)[:MAX_MESSAGE], "line": None})
    except Exception as e:  # noqa: BLE001 - a failed call is still a logged call
        reply = Reply(status="error",
                      error={"type": "EngineError", "message": f"{type(e).__name__}: {e}"[:MAX_MESSAGE], "line": None},
                      record={"traceback": traceback.format_exc()[-2000:]})
    counted = trials_counted(reply.status, reply.trials, ctx.code_ran)
    if ctx.code_ran and reply.status != "ok":
        # a call that asked for several parameter settings counts them all once its code has run
        counted = max(counted, int(ctx.cache.get("trials_once_run", 1)))
    if reply.error is NOT_LOADED:
        counted = 0                     # whatever had run by then, the code did not choose this failure and is told nothing by it
    entry = {
        "role": ctx.role, "tool": name, "store": ctx.store, "cap": ctx.cap,
        "outcome": reply.outcome, "status": reply.status, "trials": counted, "code_ran": ctx.code_ran,
        "signal_id": reply.signal_id, "measurements": reply.measurements,
        "seconds": round(time.monotonic() - started, 3),
    }
    if reply.rejection:
        entry["rejection"] = reply.rejection
    if reply.error:
        entry["error"] = reply.error
    entry.update(reply.record)
    if refused_for_its_form(ctx, reply):
        entry["uses_call"] = False
    if ctx.cache.get("series_named"):
        # which series the submitted code names, however the call ended after that was known
        entry.setdefault("series", ctx.cache["series_named"])
    code = reply.code if reply.code is not None else submitted_code(args)
    if ctx.code_ran:
        entry["looked"] = looked.of_call(ctx, code)
    doc = {"tool": name, "run": run_id}
    if name not in NOT_IN_THE_TRIAL_LOG:
        logged = ctx.ledger.append_trial(run_id, json_safe(entry), code,
                                         json_safe(reply.output) if reply.output is not None else None)
        doc["trial_id"] = logged["id"]
    doc.update(status=reply.status, trials=counted)
    if reply.status == "ok":
        doc["result"] = json_safe(reply.result)
        if reply.order is not None and ctx.settings.get("reply_reports") and ctx.role != "evaluator":
            doc["order"] = reply.order       # the tool server takes it out again
    elif reply.status == "rejected":
        doc["rejection"] = reply.rejection
    else:
        doc["error"] = reply.error
    totals = ctx.ledger.run_totals(run_id)
    doc["run_totals"] = {"calls": totals["calls"], "trials": totals["trials"]}
    if ctx.role == "evaluator":
        from .review import public_reply
        return public_reply(ctx, doc)
    return doc
