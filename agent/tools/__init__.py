"""Tool registry.

Populate ``TOOLS`` with LangChain ``@tool``-decorated callables and bind them
to the model in ``agent.llm.get_model`` via ``model.bind_tools(TOOLS)``.
Then add a ``tool_node`` in ``agent.graph`` to actually execute tool calls.

Kept empty by default so the single-agent graph runs without tools.
"""
from __future__ import annotations

from langchain_core.tools import BaseTool

# Uncomment to enable the example tool:
# from agent.tools.example_time import get_current_time
# TOOLS: list[BaseTool] = [get_current_time]

TOOLS: list[BaseTool] = []

__all__ = ["TOOLS"]
