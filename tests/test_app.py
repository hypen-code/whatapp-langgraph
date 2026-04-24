"""FastAPI smoke tests with a stubbed LLM."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    fake = FakeMessagesListChatModel(responses=[AIMessage(content="pong")])

    def _factory():
        return fake

    monkeypatch.setattr("agent.llm.get_model", _factory)
    monkeypatch.setattr("agent.nodes.chat.get_model", _factory)

    # Import here so the monkeypatch is active when the lifespan builds the graph.
    from agent.app import app

    with TestClient(app) as c:
        yield c


def test_health(client: TestClient):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "model" in body and "checkpointer" in body


def test_chat_roundtrip(client: TestClient):
    r = client.post(
        "/chat",
        json={"session_id": "test-user", "message": "ping", "sender_name": "Tester"},
    )
    assert r.status_code == 200
    assert r.json() == {"reply": "pong"}


def test_chat_rejects_empty_message(client: TestClient):
    r = client.post("/chat", json={"session_id": "x", "message": ""})
    # Pydantic validation returns 422.
    assert r.status_code == 422
