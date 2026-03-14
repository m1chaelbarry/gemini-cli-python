"""Shared fixtures for gemini_cli tests."""

from __future__ import annotations

import pytest


@pytest.fixture()
def stream_json_message() -> str:
    """A valid assistant message line in stream-json format."""
    return '{"type":"message","role":"assistant","content":"Hello, world!"}'


@pytest.fixture()
def stream_json_tool_call() -> str:
    """A valid tool_call line."""
    return '{"type":"tool_call","name":"readFile","args":{"path":"/tmp/x.txt"}}'


@pytest.fixture()
def stream_json_result() -> str:
    """A valid result line with stats."""
    return '{"type":"result","stats":{"tokens_in":42,"tokens_out":100}}'


@pytest.fixture()
def stream_json_init() -> str:
    """A valid init line."""
    return '{"type":"init","model":"gemini-2.5-pro","version":"0.1.0"}'
