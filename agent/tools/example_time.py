"""Example tool demonstrating the extension pattern.

Not wired by default. To enable:

1. In ``agent/tools/__init__.py`` add this tool to ``TOOLS``.
2. In ``agent/llm.py`` call ``model.bind_tools(TOOLS)`` before returning.
3. In ``agent/graph.py`` add a ``ToolNode`` and a conditional edge.
"""
from __future__ import annotations

from datetime import datetime, timezone

from langchain_core.tools import tool


@tool
def get_current_time(timezone_name: str = "UTC") -> str:
    """Return the current ISO-8601 timestamp.

    Args:
        timezone_name: IANA timezone name. Only ``UTC`` is implemented here —
            extend with ``zoneinfo.ZoneInfo`` as needed.
    """
    if timezone_name.upper() != "UTC":
        return f"Timezone '{timezone_name}' not supported by the example tool; returning UTC."
    return datetime.now(tz=timezone.utc).isoformat()
