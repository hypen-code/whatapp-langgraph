"""Chat node — the single LLM-calling node of the agent.

To extend into a tool-using agent:

1. Register tools in ``agent/tools/__init__.py``.
2. Bind them in ``agent/llm.py`` via ``model.bind_tools(tools)``.
3. Add a ``tool_node`` and conditional edge in ``agent/graph.py``.

The chat node itself only needs to change if you want to alter the system prompt
or how the LLM is invoked.
"""
from __future__ import annotations

from langchain_core.messages import AnyMessage, SystemMessage

from agent.config import get_settings
from agent.llm import get_model
from agent.state import AgentState
from agent.tools import TOOLS

SYSTEM_PROMPT = (
    "You are Holocron, a helpful WhatsApp assistant. "
    "Keep replies short, friendly, and conversational — ideally 1–3 sentences. "
    "Use plain text only. Do NOT use markdown, bullet symbols, asterisks, "
    "backticks, or headings — WhatsApp does not render them. "
    "You have access to tools (including MCP tools); call them when they help "
    "you answer accurately, otherwise reply directly. "
    "If the user asks something you cannot answer, say so honestly."
)


def _trim(messages: list[AnyMessage], keep: int) -> list[AnyMessage]:
    """Return at most ``keep`` most-recent messages, anchored on a HumanMessage.

    We slice from the tail and then drop any leading non-human messages so the
    LLM doesn't see a conversation that starts with an orphan AI / tool
    response (some providers reject that).
    """
    if len(messages) <= keep:
        return messages
    window = messages[-keep:]
    while window and window[0].type not in ("human", "system"):
        window = window[1:]
    return window or messages[-1:]


async def chat_node(state: AgentState) -> dict:
    """Invoke the LLM with the system prompt prepended to a trimmed history.

    ``async`` + ``ainvoke`` lets FastAPI serve other requests concurrently and
    avoids blocking the event loop on the OpenRouter HTTP call.
    """
    settings = get_settings()
    trimmed = _trim(state["messages"], settings.history_max_messages)
    model = get_model()
    if TOOLS:
        model = model.bind_tools(TOOLS)
    response = await model.ainvoke([SystemMessage(content=SYSTEM_PROMPT), *trimmed])
    return {"messages": [response]}
