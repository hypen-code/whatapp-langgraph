"""Graph-level tests with a stubbed LLM so we never hit the network."""
from __future__ import annotations

from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage

from agent import graph as graph_module
from agent.graph import build_graph


@pytest.fixture
def fake_model(monkeypatch: pytest.MonkeyPatch) -> FakeMessagesListChatModel:
    """Replace ``agent.llm.get_model`` and ``agent.nodes.chat.get_model``."""
    fake = FakeMessagesListChatModel(
        responses=[AIMessage(content="Hi, I'm Holocron. How can I help?")]
    )

    def _factory() -> Any:
        return fake

    # Patch both the canonical location and the one imported inside the node.
    monkeypatch.setattr("agent.llm.get_model", _factory)
    monkeypatch.setattr("agent.nodes.chat.get_model", _factory)
    # Also invalidate the lru_cache in case get_model was called earlier.
    graph_module  # noqa: B018 - ensure module is imported
    return fake


async def test_graph_invoke_returns_ai_reply(fake_model):
    g = build_graph()
    result = await g.ainvoke(
        {"messages": [HumanMessage(content="hello")]},
        config={"configurable": {"thread_id": "t-1"}},
    )

    msgs = result["messages"]
    # Human message in, AI message appended by the chat node.
    assert len(msgs) == 2
    assert msgs[0].content == "hello"
    assert isinstance(msgs[-1], AIMessage)
    assert msgs[-1].content.startswith("Hi, I'm Holocron")


async def test_graph_checkpoint_accumulates_history(fake_model):
    """Same thread_id must accumulate messages across invocations."""
    fake_model.responses = [
        AIMessage(content="Nice to meet you, Bob."),
        AIMessage(content="Your name is Bob."),
    ]

    g = build_graph()
    config = {"configurable": {"thread_id": "t-42"}}

    await g.ainvoke({"messages": [HumanMessage(content="I'm Bob.")]}, config=config)
    result = await g.ainvoke(
        {"messages": [HumanMessage(content="What is my name?")]},
        config=config,
    )

    contents = [m.content for m in result["messages"]]
    assert "I'm Bob." in contents
    assert "What is my name?" in contents
    # Second AI turn is the last message.
    assert contents[-1] == "Your name is Bob."
