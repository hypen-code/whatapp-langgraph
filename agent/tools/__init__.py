"""Tool registry.

Populate ``TOOLS`` with LangChain ``@tool``-decorated callables and bind them
to the model in ``agent.llm.get_model`` via ``model.bind_tools(TOOLS)``.
Then add a ``tool_node`` in ``agent.graph`` to actually execute tool calls.

Kept empty by default so the single-agent graph runs without tools.
"""
from __future__ import annotations

from langchain_core.tools import BaseTool

# Module-level mutable list. Populated at FastAPI startup with:
#   * static @tool-decorated callables (add them below), and
#   * dynamically loaded MCP tools (see ``agent.mcp_client``).
# The chat node and graph read from this list, so updating it before the
# graph is built is sufficient to enable tool-use.
TOOLS: list[BaseTool] = []


def set_tools(tools: list[BaseTool]) -> None:
    """Replace the registered tool list in-place."""
    TOOLS.clear()
    TOOLS.extend(tools)


__all__ = ["TOOLS", "set_tools"]
