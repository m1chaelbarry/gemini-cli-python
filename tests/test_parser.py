"""Tests for gemini_cli._parser."""

from __future__ import annotations

import pytest

from gemini_cli._models import EventType
from gemini_cli._parser import extract_results, parse_event

# ───────────────────────── parse_event ─────────────────────────


class TestParseEventEmpty:
    """Empty / whitespace lines become OTHER with None data."""

    @pytest.mark.parametrize("line", ["", "   ", "\n", "\r\n"])
    def test_empty_lines(self, line: str) -> None:
        evt = parse_event(line)
        assert evt.type == EventType.OTHER
        assert evt.data is None


class TestParseEventTypedJson:
    """JSON dicts with a known ``type`` field are classified correctly."""

    def test_init(self, stream_json_init: str) -> None:
        evt = parse_event(stream_json_init)
        assert evt.type == EventType.INIT
        assert evt.data["model"] == "gemini-2.5-pro"

    def test_message(self, stream_json_message: str) -> None:
        evt = parse_event(stream_json_message)
        assert evt.type == EventType.MESSAGE
        assert evt.data["content"] == "Hello, world!"

    def test_result(self, stream_json_result: str) -> None:
        evt = parse_event(stream_json_result)
        assert evt.type == EventType.RESULT
        assert evt.data["stats"]["tokens_in"] == 42

    def test_tool_call(self, stream_json_tool_call: str) -> None:
        evt = parse_event(stream_json_tool_call)
        assert evt.type == EventType.TOOL_CALL
        assert evt.data["name"] == "readFile"

    def test_type_case_insensitive(self) -> None:
        evt = parse_event('{"type":"MESSAGE","role":"assistant","content":"hi"}')
        assert evt.type == EventType.MESSAGE


class TestParseEventFallbacks:
    """Non-typed JSON and non-JSON lines."""

    def test_json_with_content_key(self) -> None:
        evt = parse_event('{"content":"raw content"}')
        assert evt.type == EventType.CONTENT
        assert evt.data == "raw content"

    def test_json_non_dict(self) -> None:
        evt = parse_event('"just a string"')
        assert evt.type == EventType.CONTENT
        assert evt.data == "just a string"

    def test_json_array(self) -> None:
        evt = parse_event("[1, 2, 3]")
        assert evt.type == EventType.CONTENT

    def test_json_unknown_type(self) -> None:
        evt = parse_event('{"type":"unknown_type","data":1}')
        assert evt.type == EventType.OTHER

    def test_plain_text_becomes_content(self) -> None:
        evt = parse_event("Some raw text from CLI")
        assert evt.type == EventType.CONTENT
        assert evt.data == "Some raw text from CLI"

    def test_noise_prefix_suppressed(self) -> None:
        evt = parse_event("Loaded cached credentials.")
        assert evt.type == EventType.OTHER

    def test_using_project_noise(self) -> None:
        evt = parse_event("Using project my-project")
        assert evt.type == EventType.OTHER


# ───────────────────────── extract_results ─────────────────────


class TestExtractResults:
    """Integration tests for the full extraction pipeline."""

    def test_empty_input(self) -> None:
        events, response, stats, tool_calls = extract_results([])
        assert events == []
        assert response == ""
        assert stats == {}
        assert tool_calls == []

    def test_full_conversation(
        self,
        stream_json_init: str,
        stream_json_message: str,
        stream_json_tool_call: str,
        stream_json_result: str,
    ) -> None:
        lines = [
            stream_json_init,
            stream_json_message,
            stream_json_tool_call,
            stream_json_result,
        ]
        events, response, stats, tool_calls = extract_results(lines)

        assert len(events) == 4
        assert response == "Hello, world!"
        assert stats["tokens_in"] == 42
        assert len(tool_calls) == 1
        assert tool_calls[0]["name"] == "readFile"

    def test_multiple_messages_concatenated(self) -> None:
        lines = [
            '{"type":"message","role":"assistant","content":"Part 1"}',
            '{"type":"message","role":"assistant","content":" Part 2"}',
        ]
        _, response, _, _ = extract_results(lines)
        assert response == "Part 1 Part 2"

    def test_user_messages_ignored(self) -> None:
        lines = [
            '{"type":"message","role":"user","content":"prompt"}',
            '{"type":"message","role":"assistant","content":"reply"}',
        ]
        _, response, _, _ = extract_results(lines)
        assert response == "reply"

    def test_blank_lines_filtered(self) -> None:
        lines = ["", "   ", '{"type":"message","role":"assistant","content":"ok"}']
        events, response, _, _ = extract_results(lines)
        assert response == "ok"
        # Blank lines produce OTHER with None data and are skipped
        assert all(e.data is not None for e in events)

    def test_raw_content_lines_collected(self) -> None:
        lines = ["This is raw text\n", "More text\n"]
        _, response, _, _ = extract_results(lines)
        assert "This is raw text" in response
        assert "More text" in response
