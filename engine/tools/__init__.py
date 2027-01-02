"""The tools of the finder, developer and evaluator.

Each tool is a function of an open run and a JSON object, and gives back one JSON document:

    {"tool", "run", "trial_id", "status": "ok" | "rejected" | "error", "trials",
     "result" (when ok) | "rejection": {"check", "message", ...} | "error": {"type", "message", "line"},
     "run_totals": {"calls", "trials"}}

`call_tool` is the one way in: it runs the tool and writes the call to the run's trial log,
whatever its fate (`request_tool`, `read_report`, `search_web` and `read_page` are kept elsewhere, and their documents have no `trial_id`).
A run is offered only its role's tools (ROLE_TOOLS); any other is refused.
The same call is available as `research tool NAME --run RUN --json TEXT`.
"""
from __future__ import annotations

from ..ledger import Ledger
from ..sources import ENGINE_WEB_TOOLS, engine_web
from . import reports, review
from .common import MAX_FREE_FORM, Rejected, Reply, ToolError, call
from .exploring import chart as _chart
from .exploring import explore as _explore
from .rank_stocks import rank_stocks as _rank_stocks
from .records import report_nothing_found as _report_nothing_found
from .records import request_tool as _request_tool
from .records import search_ledger as _search_ledger
from .signals import correct_signal as _correct_signal
from .signals import register_signal as _register_signal
from .signals import test_signal as _test_signal
from .stock_groups import stock_group as _stock_group
from .strategies import check_constraints as _check_constraints
from .strategies import decline as _decline
from .strategies import run_research_backtest as _run_research_backtest
from .strategies import submit_strategy as _submit_strategy
from .universe import list_universe as _list_universe
from .web import read_page as _read_page
from .web import search_web as _search_web

TOOLS = {
    "list_universe": _list_universe,
    "explore": _explore,
    "chart": _chart,
    "test_signal": _test_signal,
    "register_signal": _register_signal,
    "correct_signal": _correct_signal,
    "search_ledger": _search_ledger,
    "report_nothing_found": _report_nothing_found,
    "check_constraints": _check_constraints,
    "run_research_backtest": _run_research_backtest,
    "submit_strategy": _submit_strategy,
    "decline": _decline,
    "list_submissions": review.list_submissions,
    "read_submission": review.read_submission,
    "review_code": review.review_code,
    "evaluate": review.evaluate,
    "nothing_to_evaluate": review.nothing_to_evaluate,
    "request_tool": _request_tool,
}
TOOL_NAMES = tuple(TOOLS)
# those that only some runs of a role have: `tools_for` says which
SOME_RUNS_ONLY = {"stock_group": _stock_group, "rank_stocks": _rank_stocks, "search_web": _search_web, "read_page": _read_page,
                  reports.TOOL: reports.read_report}

# The tools each role is offered. A later role adds a line here.
ROLE_TOOLS: dict[str, tuple[str, ...]] = {
    "finder": ("list_universe", "explore", "chart", "test_signal", "register_signal", "correct_signal", "search_ledger",
               "report_nothing_found", "request_tool"),
    "developer": ("list_universe", "search_ledger", "explore", "chart", "check_constraints",
                  "run_research_backtest", "submit_strategy", "decline", "request_tool"),
    "evaluator": ("list_universe", "list_submissions", "read_submission", "review_code", "evaluate",
                  "nothing_to_evaluate", "request_tool"),
}


def tools_for(role: str, record: dict | None = None) -> tuple[str, ...]:
    names = ROLE_TOOLS[role]
    if role == "finder" and record and record.get("stock_groups") and record["store"] == "curated":
        names = (*names, "stock_group")
    if role == "finder" and record and record.get("stock_ranking") and record["store"] == "curated":
        names = (*names, "rank_stocks")
    if reports.on(record, role):
        names = (*names, reports.TOOL)
    return (*names, *ENGINE_WEB_TOOLS) if record and engine_web(record) else names


def call_tool(inst, run_id: str, name: str, args: dict | None = None) -> dict:
    """Run tool `name` for run `run_id` with the input `args`; returns the tool's JSON document."""
    tools, roles = TOOLS, ROLE_TOOLS
    if name in SOME_RUNS_ONLY:
        record = Ledger(inst.ledger_dir).read_run(run_id)
        if name in (offered := tools_for(record["role"], record)):
            tools = {**TOOLS, name: SOME_RUNS_ONLY[name]}
            roles = {**ROLE_TOOLS, record["role"]: offered}
    return call(inst, run_id, name, {} if args is None else args, tools, roles)


def list_universe(inst, run_id: str, args: dict | None = None) -> dict:
    return call_tool(inst, run_id, "list_universe", args)


def explore(inst, run_id: str, args: dict) -> dict:
    return call_tool(inst, run_id, "explore", args)


def chart(inst, run_id: str, args: dict) -> dict:
    return call_tool(inst, run_id, "chart", args)


def test_signal(inst, run_id: str, args: dict) -> dict:
    return call_tool(inst, run_id, "test_signal", args)


def register_signal(inst, run_id: str, args: dict) -> dict:
    return call_tool(inst, run_id, "register_signal", args)


def correct_signal(inst, run_id: str, args: dict) -> dict:
    return call_tool(inst, run_id, "correct_signal", args)


def search_ledger(inst, run_id: str, args: dict | None = None) -> dict:
    return call_tool(inst, run_id, "search_ledger", args)


def report_nothing_found(inst, run_id: str, args: dict) -> dict:
    return call_tool(inst, run_id, "report_nothing_found", args)


def check_constraints(inst, run_id: str, args: dict) -> dict:
    return call_tool(inst, run_id, "check_constraints", args)


def run_research_backtest(inst, run_id: str, args: dict) -> dict:
    return call_tool(inst, run_id, "run_research_backtest", args)


def submit_strategy(inst, run_id: str, args: dict) -> dict:
    return call_tool(inst, run_id, "submit_strategy", args)


def decline(inst, run_id: str, args: dict) -> dict:
    return call_tool(inst, run_id, "decline", args)


def request_tool(inst, run_id: str, args: dict) -> dict:
    return call_tool(inst, run_id, "request_tool", args)


test_signal.__test__ = False       # not a pytest test, whatever its name

__all__ = ["TOOLS", "TOOL_NAMES", "SOME_RUNS_ONLY", "ROLE_TOOLS", "MAX_FREE_FORM", "Rejected", "Reply", "ToolError", "call_tool", "list_universe",
           "explore", "chart", "test_signal", "register_signal", "correct_signal", "search_ledger", "report_nothing_found",
           "check_constraints", "run_research_backtest", "submit_strategy", "decline", "request_tool"]
