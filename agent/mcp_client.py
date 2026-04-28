"""MCP integration — turn Model Context Protocol servers into LangChain tools.

Reads a JSON config in the standard ``mcpServers`` shape (same format used by
Claude Desktop, Windsurf, etc.) and exposes every tool from every configured
server as a LangChain ``BaseTool`` that the LangGraph agent can call.

Config example (``mcp_servers.json`` at the project root)::

    {
      "mcpServers": {
        "mcp-code-execution": {
          "command": "/path/to/mce",
          "args": ["serve"],
          "env": {"FOO": "bar"}
        }
      }
    }

The path is configurable via ``MCP_CONFIG_PATH``. If the file is missing or
empty, ``load_mcp_tools`` returns an empty list — the agent then runs as a
plain LLM with no tools.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool

from agent.logging_conf import get_logger

log = get_logger(__name__)


def _load_config(path: Path) -> dict[str, dict[str, Any]]:
    """Parse and normalise the ``mcpServers`` block from a JSON file."""
    if not path.exists():
        log.info("mcp_config_missing", path=str(path))
        return {}

    try:
        raw = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        log.error("mcp_config_invalid_json", path=str(path), error=str(exc))
        return {}

    servers = raw.get("mcpServers") or {}
    if not isinstance(servers, dict):
        log.error("mcp_config_bad_shape", path=str(path))
        return {}
    return servers


def _to_connections(servers: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Convert standard ``mcpServers`` config to ``MultiServerMCPClient`` connections.

    The standard config uses ``command``/``args``/``env`` (stdio transport).
    HTTP / SSE servers can be added later by checking for a ``url`` key.
    """
    connections: dict[str, dict[str, Any]] = {}
    for name, sc in servers.items():
        if not isinstance(sc, dict):
            continue

        # HTTP / SSE transports — pass-through.
        if "url" in sc:
            transport = sc.get("transport", "streamable_http")
            connections[name] = {
                "transport": transport,
                "url": sc["url"],
                **{k: v for k, v in sc.items() if k not in ("transport", "url")},
            }
            continue

        command = sc.get("command")
        if not command:
            log.warning("mcp_server_skipped_no_command", server=name)
            continue

        connections[name] = {
            "transport": "stdio",
            "command": command,
            "args": sc.get("args", []) or [],
            "env": sc.get("env", {}) or {},
        }
    return connections


async def load_mcp_tools(config_path: str | Path) -> list[BaseTool]:
    """Spawn every configured MCP server and collect their tools.

    Returns an empty list (and logs) on any error so the agent stays online
    even if an MCP server is misconfigured or unreachable.
    """
    path = Path(config_path)
    servers = _load_config(path)
    if not servers:
        return []

    connections = _to_connections(servers)
    if not connections:
        return []

    try:
        # Imported lazily so the dependency is optional at import time.
        from langchain_mcp_adapters.client import MultiServerMCPClient
    except ImportError as exc:  # pragma: no cover - optional extra
        log.error("mcp_adapter_missing", error=str(exc))
        return []

    try:
        client = MultiServerMCPClient(connections)
        tools = await client.get_tools()
    except Exception as exc:  # noqa: BLE001 — never crash the agent on MCP errors
        log.error("mcp_load_failed", error=str(exc), exc_info=True)
        return []

    log.info(
        "mcp_tools_loaded",
        servers=list(connections.keys()),
        tool_count=len(tools),
        tools=[t.name for t in tools],
    )
    return list(tools)
