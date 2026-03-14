"""Tests for gemini_cli._models."""

from __future__ import annotations

from gemini_cli._models import (
    ApprovalMode,
    Event,
    EventType,
    OutputFormat,
    RunConfig,
    RunResult,
)


class TestEventType:
    """EventType enum values match Gemini CLI stream-json spec."""

    def test_values(self) -> None:
        assert EventType.INIT.value == "init"
        assert EventType.MESSAGE.value == "message"
        assert EventType.RESULT.value == "result"
        assert EventType.TOOL_CALL.value == "tool_call"

    def test_is_str(self) -> None:
        assert isinstance(EventType.INIT, str)


class TestApprovalMode:
    def test_values(self) -> None:
        assert ApprovalMode.DEFAULT.value == "default"
        assert ApprovalMode.AUTO_EDIT.value == "auto_edit"
        assert ApprovalMode.YOLO.value == "yolo"


class TestOutputFormat:
    def test_values(self) -> None:
        assert OutputFormat.TEXT.value == "text"
        assert OutputFormat.JSON.value == "json"
        assert OutputFormat.STREAM_JSON.value == "stream-json"


class TestEvent:
    def test_frozen(self) -> None:
        evt = Event(type=EventType.INIT, data={"model": "pro"})
        try:
            evt.type = EventType.MESSAGE  # type: ignore[misc]
            raised = False
        except AttributeError:
            raised = True
        assert raised, "Event should be frozen"


class TestRunConfig:
    def test_defaults(self) -> None:
        cfg = RunConfig()
        assert cfg.model is None
        assert cfg.sandbox is False
        assert cfg.yolo is False
        assert cfg.approval_mode is None
        assert cfg.output_format == OutputFormat.STREAM_JSON

    def test_frozen(self) -> None:
        cfg = RunConfig()
        try:
            cfg.model = "x"  # type: ignore[misc]
            raised = False
        except AttributeError:
            raised = True
        assert raised, "RunConfig should be frozen"


class TestRunResult:
    def test_defaults(self) -> None:
        r = RunResult()
        assert r.response == ""
        assert r.events == []
        assert r.tool_calls == []
        assert r.exit_code == 0
        assert r.error is None

    def test_mutable(self) -> None:
        r = RunResult()
        r.response = "hello"
        assert r.response == "hello"
