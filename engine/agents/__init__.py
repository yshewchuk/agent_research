"""Agents: a language model working through a role's tools and nothing else.

    toolserver   a local MCP server over stdio that offers one run's tools for its role
    launcher     starts one headless agent process for one run, checks what it was given, records it
    scoring      trusted side: compares what a run registered with relationships known to be in a store
    trial        runs several independent agents, each on its own empty ledger, and reports

Nothing here is reachable by an agent except the tool server's replies.
"""
from __future__ import annotations

from ..tools import TOOL_NAMES

SERVER_NAME = "research"           # the MCP server's name, so tools reach the agent as mcp__research__<tool>

# The tools each role is offered. A later role adds a line here.
ROLE_TOOLS: dict[str, tuple[str, ...]] = {
    "finder": tuple(TOOL_NAMES),
}


class AgentError(Exception):
    """An agent run could not be set up, or ended in a way the caller must act on."""


def agent_tool_names(role: str) -> list[str]:
    """The names an agent of this role sees its tools under."""
    if role not in ROLE_TOOLS:
        raise AgentError(f"no tools are defined for role {role!r}; the roles are: {', '.join(ROLE_TOOLS)}")
    return [f"mcp__{SERVER_NAME}__{name}" for name in ROLE_TOOLS[role]]
