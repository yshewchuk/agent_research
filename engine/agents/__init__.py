"""Agents: a language model working through a role's tools and nothing else.

    toolserver   a local MCP server over stdio that offers one run's tools for its role
    launcher     starts one headless agent process for one run, checks what it was given, records it
    scoring      trusted side: compares what a run registered with relationships known to be in a store
    controls     builds a synthetic store with frozen submissions and private answers
    review_scoring  compares the evaluator's reviews and verdicts to those answers
    trial        runs independent agents, each on its own ledger, and reports

Nothing here is reachable by an agent except the tool server's replies.
"""
from __future__ import annotations

from ..intraday import EVALUATOR_REFUSAL, TRACK
from ..tools import ROLE_TOOLS, tools_for
from ..workingcopy import STORE_ROOTS

STORES = sorted((*STORE_ROOTS, TRACK))

SERVER_NAME = "research"           # the MCP server's name, so tools reach the agent as mcp__research__<tool>
SUMMARY_FILE = "agent_summary.json"        # below reports/runs/<run>/

# ROLE_TOOLS (engine/tools): the tools each role is offered


class AgentError(Exception):
    """An agent run could not be set up, or ended in a way the caller must act on."""


def text_prefix(role: str, store: str) -> str:
    """Select a role's texts before either command creates a run or a trial copy."""
    if store == TRACK:
        if role == "evaluator":
            raise AgentError(EVALUATOR_REFUSAL)
        return f"{role}_intraday"
    return role


def agent_tool_names(role: str, record: dict | None = None) -> list[str]:
    """The names an agent of this role sees its tools under."""
    if role not in ROLE_TOOLS:
        raise AgentError(f"no tools are defined for role {role!r}; the roles are: {', '.join(ROLE_TOOLS)}")
    return [f"mcp__{SERVER_NAME}__{name}" for name in tools_for(role, record)]
