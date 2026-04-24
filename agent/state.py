"""Graph state definition.

We use the LangGraph canonical ``MessagesState`` shape: a list of messages
accumulated via the :func:`add_messages` reducer so each node can return only
its new messages and LangGraph will append them.

Extend this schema freely (add channels like ``user_profile``, ``tools_used``,
etc.) — just make sure any non-list channel has a sensible default or reducer.
"""
from __future__ import annotations

from typing import Annotated

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict):
    """State shared across all nodes of the agent graph."""

    messages: Annotated[list[AnyMessage], add_messages]
