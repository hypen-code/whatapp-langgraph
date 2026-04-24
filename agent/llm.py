"""OpenRouter chat model factory.

OpenRouter exposes an OpenAI-compatible Chat Completions API, so we wire it via
``ChatOpenAI`` pointed at the OpenRouter base URL. This avoids a hard dependency
on the optional ``langchain-openrouter`` package while giving full tool-calling
support across every model OpenRouter fronts.

If you prefer the dedicated package, you can swap ``_build_openrouter_model``
for:

    from langchain.chat_models import init_chat_model
    return init_chat_model(
        settings.openrouter_model,
        model_provider="openrouter",
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
    )
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from agent.config import Settings, get_settings

# Shared HTTP client tuned for low latency: persistent connection pool with
# HTTP keep-alive so subsequent LLM calls skip TCP + TLS handshakes (~100–200ms
# saved on the second request and beyond).
_HTTPX_LIMITS = httpx.Limits(
    max_connections=50,
    max_keepalive_connections=20,
    keepalive_expiry=60.0,
)


def _build_http_client(timeout: float) -> httpx.Client:
    return httpx.Client(
        timeout=httpx.Timeout(timeout, connect=5.0),
        limits=_HTTPX_LIMITS,
        http2=False,  # OpenRouter is HTTP/1.1; enabling http2 wastes a negotiation round-trip.
    )


def _build_async_http_client(timeout: float) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=httpx.Timeout(timeout, connect=5.0),
        limits=_HTTPX_LIMITS,
        http2=False,
    )


def _openrouter_extra_body(settings: Settings) -> dict[str, Any]:
    """Build the OpenRouter ``provider`` routing block.

    Pinning a subset of providers (Groq, Cerebras, Together) can slash TTFT
    from ~1 s to ~150 ms for Llama-class models. ``allow_fallbacks`` lets
    OpenRouter switch away from a pinned provider if it is degraded.
    """
    providers = [p.strip() for p in settings.openrouter_providers.split(",") if p.strip()]
    if not providers:
        return {}
    return {
        "provider": {
            "order": providers,
            "allow_fallbacks": settings.openrouter_allow_fallbacks,
        }
    }


def _build_openrouter_model(settings: Settings) -> BaseChatModel:
    """Construct a ``ChatOpenAI`` instance pointed at OpenRouter."""
    # OpenRouter recommends these headers so usage shows up under your app.
    default_headers = {
        "HTTP-Referer": settings.openrouter_app_url,
        "X-Title": settings.openrouter_app_name,
    }

    kwargs: dict[str, Any] = dict(
        model=settings.openrouter_model,
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        default_headers=default_headers,
        timeout=settings.llm_timeout_seconds,
        max_retries=1,  # Snappier failure; the bridge shows a friendly fallback.
        http_client=_build_http_client(settings.llm_timeout_seconds),
        http_async_client=_build_async_http_client(settings.llm_timeout_seconds),
    )

    extra_body = _openrouter_extra_body(settings)
    if extra_body:
        kwargs["extra_body"] = extra_body

    return ChatOpenAI(**kwargs)


@lru_cache(maxsize=1)
def get_model() -> BaseChatModel:
    """Return the shared chat model instance.

    Cached at module level because ``ChatOpenAI`` is safe to reuse across
    requests and it owns a keep-alive HTTP connection pool that we want to
    reuse across every turn.
    """
    return _build_openrouter_model(get_settings())
