"""FastAPI service exposing ``/chat`` for the Node WhatsApp bridge.

Contract (matches ``bridge/whatsapp_bridge.js``):

* Request:  ``POST /chat``  — ``{session_id, message, sender_name?}``
* Response: ``200``          — ``{reply}``

Errors are caught and returned as 200 with a friendly fallback reply so the
bridge can always deliver *something* to the user.
"""
from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from agent.config import get_settings
from agent.graph import build_graph
from agent.llm import get_model
from agent.logging_conf import configure_logging, get_logger
from agent.mcp_client import load_mcp_tools
from agent.tools import set_tools

log = get_logger(__name__)


class ChatRequest(BaseModel):
    """Incoming payload from the WhatsApp bridge."""

    session_id: str = Field(..., description="Stable thread id, typically the WhatsApp chat id.")
    message: str = Field(..., min_length=1, description="User message body.")
    sender_name: str = Field(default="", description="Display name from WhatsApp, if any.")


class ChatResponse(BaseModel):
    """Reply delivered back to the WhatsApp user."""

    reply: str


class HealthResponse(BaseModel):
    status: str
    model: str
    checkpointer: str


FALLBACK_REPLY = "Sorry, I hit a snag answering that. Please try again in a moment."


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Wire up settings, logging and the compiled graph on startup."""
    settings = get_settings()
    configure_logging(settings.log_level)

    app.state.settings = settings

    # Load MCP tools BEFORE building the graph so the ToolNode and the
    # tool-bound model see them. Failures here are non-fatal.
    mcp_tools = await load_mcp_tools(settings.mcp_config_path)
    set_tools(mcp_tools)

    app.state.graph = build_graph()

    # Eagerly construct the model so the keep-alive HTTP pool is ready, then
    # optionally fire a tiny request to open the TLS connection before the
    # first real user message (saves ~100–200ms on first turn).
    model = get_model()
    if settings.warmup_on_startup:
        try:
            warm_started = time.perf_counter()
            # ``bind`` overrides generation params for this single call so the
            # warmup produces at most one token.
            await model.bind(max_tokens=1).ainvoke([HumanMessage(content="ping")])
            warm_ms = int((time.perf_counter() - warm_started) * 1000)
            log.info("llm_warmup_ok", warmup_ms=warm_ms)
        except Exception as exc:  # noqa: BLE001 — warmup is best-effort
            log.warning("llm_warmup_failed", error=str(exc))

    log.info(
        "agent_started",
        model=settings.openrouter_model,
        checkpointer=settings.checkpointer,
        host=settings.agent_host,
        port=settings.agent_port,
        max_tokens=settings.llm_max_tokens,
        history_max=settings.history_max_messages,
        providers=settings.openrouter_providers or "auto",
        mcp_tools=len(mcp_tools),
    )
    try:
        yield
    finally:
        log.info("agent_stopping")


app = FastAPI(
    title="Holocron WhatsApp Agent",
    version="0.1.0",
    description="LangGraph agent with OpenRouter-backed LLM, called by the whatsapp-web.js bridge.",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        status="ok",
        model=settings.openrouter_model,
        checkpointer=settings.checkpointer,
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    """Run the agent graph for one user turn and return the assistant reply."""
    request_id = uuid.uuid4().hex[:12]
    started = time.perf_counter()

    config: dict[str, Any] = {"configurable": {"thread_id": req.session_id}}

    log.info(
        "chat_request",
        request_id=request_id,
        session_id=req.session_id,
        sender_name=req.sender_name or None,
        message_len=len(req.message),
    )

    try:
        # ``ainvoke`` runs in the event loop without blocking uvicorn workers.
        result = await app.state.graph.ainvoke(
            {"messages": [HumanMessage(content=req.message)]},
            config=config,
        )
        reply = _extract_reply(result)
    except Exception as exc:  # noqa: BLE001 — we log+fallback on purpose
        log.error(
            "chat_error",
            request_id=request_id,
            session_id=req.session_id,
            error=str(exc),
            exc_info=True,
        )
        return ChatResponse(reply=FALLBACK_REPLY)

    latency_ms = int((time.perf_counter() - started) * 1000)
    log.info(
        "chat_response",
        request_id=request_id,
        session_id=req.session_id,
        latency_ms=latency_ms,
        reply_len=len(reply),
    )
    return ChatResponse(reply=reply)


def _extract_reply(result: dict) -> str:
    """Pull the last assistant message text out of the graph result."""
    messages = result.get("messages") or []
    if not messages:
        return FALLBACK_REPLY
    content = messages[-1].content
    if isinstance(content, str):
        return content.strip() or FALLBACK_REPLY
    # Some providers return a list of content blocks — concatenate text parts.
    if isinstance(content, list):
        parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        joined = "\n".join(p for p in parts if p).strip()
        return joined or FALLBACK_REPLY
    return str(content)


@app.exception_handler(Exception)
async def _global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Last-resort handler so the bridge always gets a well-formed JSON reply."""
    log.error("unhandled_exception", path=request.url.path, error=str(exc), exc_info=True)
    return JSONResponse(status_code=200, content={"reply": FALLBACK_REPLY})
