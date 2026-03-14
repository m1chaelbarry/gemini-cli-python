"""Data models for the Gemini CLI wrapper.

All public types used by :class:`GeminiCLI` are defined here so that
consumers can import them directly from the package root::

    from gemini_cli import RunConfig, RunResult, Event, EventType
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class EventType(str, Enum):
    """Event types emitted by Gemini CLI in ``stream-json`` mode."""

    INIT = "init"
    MESSAGE = "message"
    RESULT = "result"
    TOOL_CALL = "tool_call"
    CONTENT = "content"
    OTHER = "other"


class ApprovalMode(str, Enum):
    """Approval modes supported by ``--approval-mode``."""

    DEFAULT = "default"
    AUTO_EDIT = "auto_edit"
    YOLO = "yolo"


class OutputFormat(str, Enum):
    """Output formats supported by ``-o / --output-format``."""

    TEXT = "text"
    JSON = "json"
    STREAM_JSON = "stream-json"


class ErrorCategory(str, Enum):
    """Broad categories of failures."""

    NONE = "none"
    TIMEOUT = "timeout"
    BINARY_NOT_FOUND = "binary_not_found"
    AUTH_FAILURE = "auth_failure"
    QUOTA_EXCEEDED = "quota_exceeded"
    PROCESS_ERROR = "process_error"
    UNEXPECTED = "unexpected"


@dataclass(frozen=True, slots=True)
class Event:
    """A single parsed event from the Gemini CLI ``stream-json`` output.

    Attributes:
        type: The classified event type.
        data: The raw parsed payload (dict for JSON, str for plain text).
    """

    type: EventType
    data: Any


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Configuration for a single :meth:`GeminiCLI.run` invocation.

    All fields map directly to Gemini CLI flags documented at
    https://geminicli.com/docs/cli/cli-reference/.

    Attributes:
        model: Model name or alias (``"pro"``, ``"flash"``, ``"flash-lite"``,
            or a full model name like ``"gemini-2.5-pro"``).
        sandbox: Enable sandbox mode (``-s``).
        yolo: Skip all approval prompts (``-y``, alias for ``--approval-mode=yolo``).
        approval_mode: Approval mode (``--approval-mode``).
        debug: Enable debug output (``-d``).
        output_format: Output format (``-o``). Defaults to ``stream-json``
            for structured parsing.
        resume: Resume a previous session by ID or ``"latest"`` (``-r``).
        include_directories: Directories to include (``--include-directories``).
        allowed_tools: Restrict available tools (``--allowed-tools``).
        allowed_mcp_servers: Restrict MCP servers (``--allowed-mcp-server-names``).
        screen_reader: Enable screen reader mode (``--screen-reader``).
    """

    model: str | None = None
    sandbox: bool = False
    yolo: bool = False
    approval_mode: ApprovalMode | None = None
    debug: bool = False
    output_format: OutputFormat = OutputFormat.STREAM_JSON
    resume: str | None = None
    include_directories: list[str] | None = None
    allowed_tools: list[str] | None = None
    allowed_mcp_servers: list[str] | None = None
    screen_reader: bool = False


@dataclass(slots=True)
class RunResult:
    """Result of a :meth:`GeminiCLI.run` invocation.

    Attributes:
        response: Concatenated assistant response text.
        events: All parsed :class:`Event` objects in order.
        tool_calls: Extracted tool-call event payloads.
        exit_code: Process exit code (0 = success).
        error: Error description if the run failed, else ``None``.
        error_category: Categorized failure type.
        exception: The original exception object, if any.
        stats: Statistics dict from the ``result`` event, if present.
        duration_seconds: Wall-clock duration of the subprocess.
        model_used: The actual model name passed to the CLI.
    """

    response: str = ""
    events: list[Event] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    exit_code: int = 0
    error: str | None = None
    error_category: ErrorCategory = ErrorCategory.NONE
    exception: Exception | None = None
    stats: dict[str, Any] = field(default_factory=dict)
    duration_seconds: float = 0.0
    model_used: str = ""
