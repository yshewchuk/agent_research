"""What every tool shares: the reply a tool gives, input validation, and the one place
where a call is written to the trial log."""
from __future__ import annotations

import math
import time
import traceback
from dataclasses import dataclass, field
from typing import Callable

from ..runner import MAX_MESSAGE, RunnerError
from ..runs import RunContext, open_run
from ..staticcheck import check_code, rejection_message

MAX_CODE_BYTES = 50_000
MAX_FREE_FORM = 20
# tools that stop working once the run's assignment has been closed
ENDED_BY_CLOSING = ("explore", "chart", "test_signal", "register_signal", "report_nothing_found")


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


# ---------- input validation ----------

def only(args: dict, *allowed: str) -> None:
    unknown = sorted(set(args) - set(allowed))
    if unknown:
        raise Rejected("input", f"unknown input field(s): {', '.join(map(str, unknown))}; "
                                f"this tool takes: {', '.join(allowed) if allowed else 'no input'}")


def text(args: dict, key: str, limit: int, required: bool = True) -> str | None:
    v = args.get(key)
    if v is None and not required:
        return None
    if not isinstance(v, str) or not v.strip():
        raise Rejected("input", f"{key} is required and must be text")
    v = v.strip()
    if len(v) > limit:
        raise Rejected("input", f"{key} is longer than {limit} characters")
    return v


def flag(args: dict, key: str) -> bool:
    v = args.get(key, False)
    if not isinstance(v, bool):
        raise Rejected("input", f"{key} must be true or false")
    return v


def submitted_code(args) -> str | None:
    """The code of a call, if it carries any that is fit to store."""
    code = args.get("code") if isinstance(args, dict) else None
    if isinstance(code, str) and 0 < len(code.encode("utf-8", "replace")) <= MAX_CODE_BYTES:
        return code
    return None


def checked_code(ctx: RunContext, args: dict, entry: str, outcome: dict | None = None) -> str:
    """The submitted code, after the static check."""
    code = args.get("code")
    if not isinstance(code, str) or not code.strip():
        raise Rejected("input", f"code is required: the text of a Python function named {entry}(data)", outcome=outcome)
    if len(code.encode("utf-8", "replace")) > MAX_CODE_BYTES:
        raise Rejected("input", f"code is longer than {MAX_CODE_BYTES} bytes", outcome=outcome)
    problems = check_code(code, ctx.day_range)
    if problems:
        raise Rejected("static", rejection_message(problems), [p.as_dict() for p in problems], outcome=outcome)
    return code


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
    sandbox did not start (`RunnerError`), count 0.
    """
    if status == "ok":
        return int(trials)
    return 1 if code_ran else 0


def call(inst, run_id: str, name: str, args, tools: dict[str, Callable[[RunContext, dict], Reply]]) -> dict:
    """Run one tool for a run, write the call to the trial log, and return the tool's one JSON
    document. Every call is logged, whatever its fate, and `trials_counted` says what it counts."""
    if name not in tools:
        raise ToolError(f"unknown tool {name!r}; the tools are: {', '.join(tools)}")
    ctx = open_run(inst, run_id)
    started = time.monotonic()
    try:
        if not isinstance(args, dict):
            raise Rejected("input", "the tool's input must be a JSON object")
        if ctx.closed and name in ENDED_BY_CLOSING:
            raise Rejected("closed", "this run's assignment was closed by report_nothing_found; start a new run")
        reply = tools[name](ctx, args)
    except Rejected as r:
        reply = Reply(status="rejected", rejection=r.as_dict(), outcome=r.outcome, record=r.record, code=r.code)
    except RunnerError as e:
        reply = Reply(status="error", error={"type": "RunnerError", "message": str(e)[:MAX_MESSAGE], "line": None})
    except Exception as e:  # noqa: BLE001 - a failed call is still a logged call
        reply = Reply(status="error",
                      error={"type": "EngineError", "message": f"{type(e).__name__}: {e}"[:MAX_MESSAGE], "line": None},
                      record={"traceback": traceback.format_exc()[-2000:]})
    counted = trials_counted(reply.status, reply.trials, ctx.code_ran)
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
    code = reply.code if reply.code is not None else submitted_code(args)
    logged = ctx.ledger.append_trial(run_id, json_safe(entry), code)

    doc = {"tool": name, "run": run_id, "trial_id": logged["id"], "status": reply.status, "trials": counted}
    if reply.status == "ok":
        doc["result"] = json_safe(reply.result)
    elif reply.status == "rejected":
        doc["rejection"] = reply.rejection
    else:
        doc["error"] = reply.error
    totals = ctx.ledger.run_totals(run_id)
    doc["run_totals"] = {"calls": totals["calls"], "trials": totals["trials"]}
    return doc
