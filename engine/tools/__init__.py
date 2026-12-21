"""The signal finder's tools.

Each tool is a function of an open run and a JSON object, and gives back one JSON document:

    {"tool", "run", "trial_id", "status": "ok" | "rejected" | "error", "trials",
     "result" (when ok) | "rejection": {"check", "message", ...} | "error": {"type", "message", "line"},
     "run_totals": {"calls", "trials"}}

`call_tool` is the one way in: it runs the tool and writes the call to the run's trial log,
whatever its fate. The same call is available as `research tool NAME --run RUN --json TEXT`.
"""
from __future__ import annotations

from .common import MAX_FREE_FORM, Rejected, Reply, ToolError, call
from .exploring import chart as _chart
from .exploring import explore as _explore
from .records import report_nothing_found as _report_nothing_found
from .records import search_ledger as _search_ledger
from .signals import register_signal as _register_signal
from .signals import test_signal as _test_signal
from .universe import list_universe as _list_universe

TOOLS = {
    "list_universe": _list_universe,
    "explore": _explore,
    "chart": _chart,
    "test_signal": _test_signal,
    "register_signal": _register_signal,
    "search_ledger": _search_ledger,
    "report_nothing_found": _report_nothing_found,
}
TOOL_NAMES = tuple(TOOLS)


def call_tool(inst, run_id: str, name: str, args: dict | None = None) -> dict:
    """Run tool `name` for run `run_id` with the input `args`; returns the tool's JSON document."""
    return call(inst, run_id, name, {} if args is None else args, TOOLS)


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


def search_ledger(inst, run_id: str, args: dict | None = None) -> dict:
    return call_tool(inst, run_id, "search_ledger", args)


def report_nothing_found(inst, run_id: str, args: dict) -> dict:
    return call_tool(inst, run_id, "report_nothing_found", args)


test_signal.__test__ = False       # not a pytest test, whatever its name

__all__ = ["TOOLS", "TOOL_NAMES", "MAX_FREE_FORM", "Rejected", "Reply", "ToolError", "call_tool", "list_universe",
           "explore", "chart", "test_signal", "register_signal", "search_ledger", "report_nothing_found"]
