"""Typed application settings loaded from environment / .env."""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration for the agent.

    Values come from environment variables and/or a local ``.env`` file.
    Unknown keys are ignored so the same ``.env`` can be shared with the Node bridge.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---- OpenRouter ----
    openrouter_api_key: str = Field(..., description="OpenRouter API key")
    openrouter_model: str = Field(
        default="google/gemini-3-flash-preview",
        description="OpenRouter model id (e.g. 'google/gemini-3-flash-preview').",
    )
    openrouter_app_name: str = Field(default="holocron-whatsapp-agent")
    openrouter_app_url: str = Field(default="https://github.com/your-org/holocron")
    openrouter_base_url: str = Field(default="https://openrouter.ai/api/v1")
    # Comma-separated provider slugs (e.g. "Groq,Cerebras,Together") to pin the
    # fastest backend for your model. https://openrouter.ai/docs/provider-routing
    openrouter_providers: str = Field(default="")
    openrouter_allow_fallbacks: bool = Field(default=True)

    # ---- LLM generation ----
    llm_temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    # Keep output tight — replies are 1–3 sentences. Fewer tokens to
    # generate = lower wall-clock latency.
    llm_max_tokens: int = Field(default=256, ge=1)
    # How many most-recent messages are passed to the LLM each turn. The full
    # history is still checkpointed; this only bounds prompt size (and
    # therefore TTFT) for long conversations.
    history_max_messages: int = Field(default=12, ge=2)
    # Per-request LLM HTTP timeout.
    llm_timeout_seconds: float = Field(default=30.0, ge=1.0)
    # Fire a tiny request at startup to open the TLS connection to OpenRouter
    # so the very first real user message doesn't pay the handshake cost.
    warmup_on_startup: bool = Field(default=True)

    # ---- Server ----
    agent_host: str = Field(default="0.0.0.0")
    agent_port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = Field(default="INFO")

    # ---- Persistence ----
    checkpointer: Literal["memory", "sqlite"] = Field(default="memory")
    sqlite_path: str = Field(default="./data/checkpoints.sqlite")

    # ---- MCP (Model Context Protocol) ----
    # Path to a JSON file with the standard ``{"mcpServers": {...}}`` shape.
    # If the file does not exist, MCP integration is silently disabled.
    mcp_config_path: str = Field(default="./mcp_servers.json")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached ``Settings`` instance.

    Cached so every module reads the same values without re-parsing ``.env``.
    Tests can call ``get_settings.cache_clear()`` between runs.
    """
    return Settings()  # type: ignore[call-arg]
