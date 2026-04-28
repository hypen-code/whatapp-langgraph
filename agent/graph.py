"""LangGraph graph construction.

Exposes two public symbols:

* :func:`build_graph` — construct and compile a graph with a given checkpointer.
* ``graph`` — a module-level compiled graph using an in-memory checkpointer.
  This symbol is the entrypoint referenced by ``langgraph.json`` for
  ``langgraph dev`` / LangSmith Deployment.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from agent.config import get_settings
from agent.nodes import chat_node
from agent.state import AgentState
from agent.tools import TOOLS

if TYPE_CHECKING:
    from langgraph.checkpoint.base import BaseCheckpointSaver
    from langgraph.graph.state import CompiledStateGraph


def _build_checkpointer() -> BaseCheckpointSaver:
    """Build a checkpointer based on ``CHECKPOINTER`` env setting.

    ``memory`` (default) — ``InMemorySaver``; wiped on restart.
    ``sqlite``           — ``SqliteSaver`` backed by a file on disk.
    """
    settings = get_settings()

    if settings.checkpointer == "sqlite":
        try:
            import sqlite3

            from langgraph.checkpoint.sqlite import SqliteSaver
        except ImportError as exc:  # pragma: no cover - optional extra
            raise RuntimeError(
                "CHECKPOINTER=sqlite requires `pip install langgraph-checkpoint-sqlite`."
            ) from exc

        db_path = Path(settings.sqlite_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False lets FastAPI's thread pool use the connection.
        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        saver = SqliteSaver(conn)
        saver.setup()
        return saver

    return InMemorySaver()


def build_graph(
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """Build and compile the agent graph.

    Args:
        checkpointer: optional ``BaseCheckpointSaver``. When ``None``, one is
            constructed from environment settings.
    """
    builder = StateGraph(AgentState)
    builder.add_node("chat", chat_node)
    builder.add_edge(START, "chat")

    # When any tools are registered (e.g. via MCP) wire a ToolNode and let the
    # LLM decide each turn whether to call a tool or finish. With no tools the
    # graph stays a single-node chat agent.
    if TOOLS:
        builder.add_node("tools", ToolNode(TOOLS))
        builder.add_conditional_edges("chat", tools_condition)
        builder.add_edge("tools", "chat")
    else:
        builder.add_edge("chat", END)

    return builder.compile(checkpointer=checkpointer or _build_checkpointer())


# ``langgraph dev`` / LangSmith Deployment load this symbol. Use an
# ``InMemorySaver`` at import time so the module is import-safe without any
# env vars (tests). The FastAPI app rebuilds with the configured checkpointer.
graph = build_graph(checkpointer=InMemorySaver())
