"""Shared test fixtures.

We set safe default env vars *before* ``agent.config`` is imported anywhere so
``Settings`` validation does not fail for missing ``OPENROUTER_API_KEY``.
"""
from __future__ import annotations

import os

# Defaults applied to every test run. Real values can still be overridden
# externally if you want to hit OpenRouter for integration tests.
os.environ.setdefault("OPENROUTER_API_KEY", "sk-or-test-key")
os.environ.setdefault("OPENROUTER_MODEL", "google/gemini-3-flash-preview")
os.environ.setdefault("CHECKPOINTER", "memory")
os.environ.setdefault("LOG_LEVEL", "WARNING")
# Tests stub the LLM; skip the real warmup HTTP call.
os.environ.setdefault("WARMUP_ON_STARTUP", "false")

import pytest  # noqa: E402

from agent.config import get_settings  # noqa: E402


@pytest.fixture(autouse=True)
def _clear_settings_cache():
    """Ensure each test sees a fresh ``Settings`` instance if env changes."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
