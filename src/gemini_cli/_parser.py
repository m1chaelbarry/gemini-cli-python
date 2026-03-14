"""Low-level JSON-line parser for Gemini CLI ``stream-json`` output.

This module is internal; consumers should not import from it directly.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from gemini_cli._models import Event, EventType

logger = logging.getLogger(__name__)

# Lines matching any of these prefixes are silently ignored.
_NOISE_PREFIXES: tuple[str, ...] = (
    "Loaded cached credentials",
    "Using project",
)


def parse_event(line: str) -> Event:
    """Parse a single line of ``stream-json`` output into an :class:`Event`."""
    stripped = line.strip()
    if not stripped:
        return Event(type=EventType.OTHER, data=None)

    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        return _handle_non_json(stripped)

    return _classify_json_data(data)


def _handle_non_json(line: str) -> Event:
    """Handle lines that are not valid JSON."""
    if any(line.startswith(prefix) for prefix in _NOISE_PREFIXES):
        return Event(type=EventType.OTHER, data=line)
    return Event(type=EventType.CONTENT, data=line)


def _classify_json_data(data: Any) -> Event:
    """Classify parsed JSON data into an Event."""
    if not isinstance(data, dict):
        return Event(type=EventType.CONTENT, data=str(data))

    # Known event type.
    evt_type = str(data.get("type", "")).lower()
    mapped_type = _map_event_type(evt_type)

    if mapped_type:
        return Event(type=mapped_type, data=data)

    # Fallback: look for content/message keys.
    if "content" in data or "message" in data:
        return Event(
            type=EventType.CONTENT,
            data=data.get("content") or data.get("message"),
        )

    return Event(type=EventType.OTHER, data=data)


def _map_event_type(evt_type: str) -> EventType | None:
    """Map a string type to an EventType enum."""
    type_map = {
        "init": EventType.INIT,
        "message": EventType.MESSAGE,
        "result": EventType.RESULT,
        "tool_call": EventType.TOOL_CALL,
    }
    return type_map.get(evt_type)


def extract_results(
    lines: list[str],
) -> tuple[list[Event], str, dict[str, Any], list[dict[str, Any]]]:
    """Parse all stdout lines and extract response text, stats, and tool calls.

    Args:
        lines: Raw stdout lines from the Gemini CLI subprocess.

    Returns:
        A 4-tuple of ``(events, response_text, stats_dict, tool_calls)``.
    """
    events: list[Event] = []
    response_parts: list[str] = []
    stats: dict[str, Any] = {}
    tool_calls: list[dict[str, Any]] = []

    for line in lines:
        event = parse_event(line)
        if event.data is None:
            continue
        events.append(event)

        if event.type == EventType.MESSAGE:
            data = event.data
            if isinstance(data, dict) and data.get("role") == "assistant" and "content" in data:
                response_parts.append(data["content"])

        elif event.type == EventType.RESULT:
            if isinstance(event.data, dict):
                stats = event.data.get("stats", {})

        elif event.type == EventType.TOOL_CALL:
            if isinstance(event.data, dict):
                tool_calls.append(event.data)

        elif event.type == EventType.CONTENT:
            if isinstance(event.data, str):
                response_parts.append(event.data)

    return events, "".join(response_parts), stats, tool_calls
