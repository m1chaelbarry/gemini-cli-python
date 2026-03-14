"""Tests for gemini_cli._client."""

from __future__ import annotations

import asyncio
import sys
from unittest.mock import AsyncMock, patch

import pytest

from gemini_cli._client import GeminiCLI, _check_stderr
from gemini_cli._models import ApprovalMode, ErrorCategory, OutputFormat, RunConfig

# ───────────────────────── _check_stderr ───────────────────────


class TestCheckStderr:
    """Module-level stderr error detection."""

    def test_returns_none_for_clean_stderr(self) -> None:
        assert _check_stderr("") is None
        assert _check_stderr("All good\n") is None

    def test_auth_error_detected(self) -> None:
        result = _check_stderr("Error: not authenticated\n")
        assert result is not None
        err, cat = result
        assert "auth" in err.lower()
        assert "auth" in cat.value.lower()

    def test_login_required_detected(self) -> None:
        result = _check_stderr("login required to continue")
        assert result is not None
        err, _ = result
        assert "auth" in err.lower()

    def test_quota_error_detected(self) -> None:
        result = _check_stderr("quota exceeded for gemini-2.5-pro")
        assert result is not None
        err, _ = result
        assert "quota" in err.lower()

    def test_429_detected(self) -> None:
        result = _check_stderr("HTTP 429 Too Many Requests")
        assert result is not None

    def test_preserves_original_casing(self) -> None:
        """Regression: old code lowercased stderr before returning it."""
        msg = "QUOTA Exhausted for Model XYZ"
        result = _check_stderr(msg)
        assert result is not None
        err, _ = result
        # Original casing must be preserved in the error.
        assert "QUOTA Exhausted" in err


# ───────────────────────── _build_args ─────────────────────────


class TestBuildArgs:
    """Verify CLI argument construction from RunConfig."""

    def setup_method(self) -> None:
        self.cli = GeminiCLI()

    def test_minimal_config(self) -> None:
        args = self.cli._build_args("hello", RunConfig())
        assert args[0] == "gemini"
        assert "-o" in args
        assert "stream-json" in args
        assert args[-2:] == ["-p", "hello"]

    def test_model_flag(self) -> None:
        args = self.cli._build_args("x", RunConfig(model="flash"))
        idx = args.index("-m")
        assert args[idx + 1] == "flash"

    def test_sandbox_flag(self) -> None:
        args = self.cli._build_args("x", RunConfig(sandbox=True))
        assert "-s" in args

    def test_yolo_overrides_approval_mode(self) -> None:
        cfg = RunConfig(yolo=True, approval_mode=ApprovalMode.AUTO_EDIT)
        args = self.cli._build_args("x", cfg)
        idx = args.index("--approval-mode")
        assert args[idx + 1] == "yolo"

    def test_approval_mode_without_yolo(self) -> None:
        cfg = RunConfig(approval_mode=ApprovalMode.AUTO_EDIT)
        args = self.cli._build_args("x", cfg)
        idx = args.index("--approval-mode")
        assert args[idx + 1] == "auto_edit"

    def test_debug_flag(self) -> None:
        args = self.cli._build_args("x", RunConfig(debug=True))
        assert "-d" in args

    def test_resume_flag(self) -> None:
        args = self.cli._build_args("x", RunConfig(resume="latest"))
        idx = args.index("-r")
        assert args[idx + 1] == "latest"

    def test_screen_reader_flag(self) -> None:
        args = self.cli._build_args("x", RunConfig(screen_reader=True))
        assert "--screen-reader" in args

    def test_include_directories(self) -> None:
        cfg = RunConfig(include_directories=["/a", "/b"])
        args = self.cli._build_args("x", cfg)
        count = args.count("--include-dir")
        assert count == 2

    def test_allowed_tools(self) -> None:
        cfg = RunConfig(allowed_tools=["readFile", "writeFile"])
        args = self.cli._build_args("x", cfg)
        count = args.count("--allowed-tool")
        assert count == 2

    def test_allowed_mcp_servers(self) -> None:
        cfg = RunConfig(allowed_mcp_servers=["server1"])
        args = self.cli._build_args("x", cfg)
        assert "--allowed-mcp-server-name" in args

    def test_output_format_json(self) -> None:
        cfg = RunConfig(output_format=OutputFormat.JSON)
        args = self.cli._build_args("x", cfg)
        idx = args.index("-o")
        assert args[idx + 1] == "json"


# ───────────────────── run (integration-ish) ───────────────────


class TestRunBinaryNotFound:
    """When the binary isn't in PATH, run returns an error result."""

    @pytest.mark.asyncio
    async def test_missing_binary(self) -> None:
        cli = GeminiCLI(gemini_bin="__nonexistent_binary__")
        result = await cli.run("hello")
        assert result.error is not None
        assert "not found" in result.error

    @pytest.mark.asyncio
    async def test_custom_binary_name_in_error(self) -> None:
        cli = GeminiCLI(gemini_bin="my_custom_gemini")
        result = await cli.run("hello")
        assert result.error is not None
        assert "my_custom_gemini" in result.error


class TestRunTimeout:
    """Timeout handling."""

    @pytest.mark.asyncio
    @pytest.mark.skipif(sys.platform == "win32", reason="sleep not available on Windows")
    async def test_timeout_returns_error(self) -> None:
        cli = GeminiCLI(gemini_bin="sleep", timeout=0.1)
        # This will try to run `sleep` — on non-Windows, it should exist.
        # We mock shutil.which to return a path so the pre-flight check passes.
        with patch("gemini_cli._client.shutil.which", return_value="/usr/bin/sleep"):
            result = await cli.run("100")
        assert result.error is not None
        assert "timed out" in result.error


class TestRunSubprocess:
    """Test run with a mocked subprocess."""

    @pytest.mark.asyncio
    async def test_successful_run(self) -> None:
        """Mock create_subprocess_exec to simulate a successful gemini run."""
        cli = GeminiCLI()

        stdout_data = (
            b'{"type":"message","role":"assistant","content":"Hello!"}\n{"type":"result","stats":{"tokens":10}}\n'
        )
        stderr_data = b""

        mock_proc = AsyncMock()
        mock_proc.returncode = 0
        mock_proc.stdout = _fake_stream(stdout_data)
        mock_proc.stderr = _fake_stream(stderr_data)
        mock_proc.wait = AsyncMock()

        with (
            patch("gemini_cli._client.shutil.which", return_value="/usr/bin/gemini"),
            patch("gemini_cli._client.asyncio.create_subprocess_exec", return_value=mock_proc),
        ):
            result = await cli.run("test prompt")

        assert result.error is None
        assert result.response == "Hello!"
        assert result.stats.get("tokens") == 10
        assert result.exit_code == 0

    @pytest.mark.asyncio
    async def test_nonzero_exit_with_no_response(self) -> None:
        """Non-zero exit + no assistant text → error."""
        cli = GeminiCLI()

        mock_proc = AsyncMock()
        mock_proc.returncode = 1
        mock_proc.stdout = _fake_stream(b"")
        mock_proc.stderr = _fake_stream(b"Some internal error\n")
        mock_proc.wait = AsyncMock()

        with (
            patch("gemini_cli._client.shutil.which", return_value="/usr/bin/gemini"),
            patch("gemini_cli._client.asyncio.create_subprocess_exec", return_value=mock_proc),
        ):
            result = await cli.run("test prompt")

        assert result.error is not None
        assert "exit" in result.error.lower()

    @pytest.mark.asyncio
    async def test_stderr_auth_error_short_circuits(self) -> None:
        """Auth errors in stderr are caught before stdout parsing."""
        cli = GeminiCLI()

        mock_proc = AsyncMock()
        mock_proc.returncode = 1
        mock_proc.stdout = _fake_stream(b"")
        mock_proc.stderr = _fake_stream(b"Error: not authenticated\n")
        mock_proc.wait = AsyncMock()

        with (
            patch("gemini_cli._client.shutil.which", return_value="/usr/bin/gemini"),
            patch("gemini_cli._client.asyncio.create_subprocess_exec", return_value=mock_proc),
        ):
            result = await cli.run("test prompt")

        assert result.error is not None
        assert "auth" in result.error.lower()


    @pytest.mark.asyncio
    async def test_execute_timeout_captured(self) -> None:
        cli = GeminiCLI(timeout=0.01)
        mock_proc = AsyncMock()
        mock_proc.stdout = _fake_stream(b"")
        mock_proc.stderr = _fake_stream(b"")
        
        with (
            patch("gemini_cli._client.shutil.which", return_value="/usr/bin/gemini"),
            patch("gemini_cli._client.asyncio.create_subprocess_exec", return_value=mock_proc),
            patch("gemini_cli._client.asyncio.timeout", side_effect=TimeoutError()),
        ):
            result = await cli.run("test")
        
        assert result.error_category == ErrorCategory.TIMEOUT
        assert "timed out" in result.error

    @pytest.mark.asyncio
    async def test_execute_cleanup_on_exception(self) -> None:
        cli = GeminiCLI()
        mock_proc = AsyncMock()
        mock_proc.returncode = None
        mock_proc.kill = patch("unittest.mock.Mock").start()
        
        # Trigger an exception during stream reading.
        with (
            patch("gemini_cli._client.shutil.which", return_value="/usr/bin/gemini"),
            patch("gemini_cli._client.asyncio.create_subprocess_exec", return_value=mock_proc),
            patch("gemini_cli._client.GeminiCLI._read_streams", side_effect=RuntimeError("fail")),
        ):
            await cli.run("test")
        
        assert mock_proc.kill.called

class TestClientInternals:
    """Internal helper methods."""

    @pytest.mark.asyncio
    async def test_kill_process(self) -> None:
        mock_proc = AsyncMock()
        mock_proc.kill = patch("unittest.mock.Mock").start() # Make it synchronous
        await GeminiCLI._kill(mock_proc)
        assert mock_proc.kill.called
        assert mock_proc.wait.called

    @pytest.mark.asyncio
    async def test_kill_process_lookup_error(self) -> None:
        mock_proc = AsyncMock()
        mock_proc.kill = patch("unittest.mock.Mock", side_effect=ProcessLookupError()).start()
        await GeminiCLI._kill(mock_proc)  # Should not raise

    @pytest.mark.asyncio
    async def test_kill_process_generic_error(self) -> None:
        mock_proc = AsyncMock()
        mock_proc.kill = patch("unittest.mock.Mock", side_effect=RuntimeError("fail")).start()
        await GeminiCLI._kill(mock_proc)  # Should log and continue

    @pytest.mark.asyncio
    async def test_read_streams_timeout(self) -> None:
        cli = GeminiCLI()
        mock_proc = AsyncMock()
        mock_proc.stdout = AsyncMock()
        mock_proc.stderr = AsyncMock()
        # Mock readline to hang
        mock_proc.stdout.readline.side_effect = asyncio.CancelledError()
        
        with patch("gemini_cli._client.asyncio.timeout", side_effect=TimeoutError()):
            stdout, stderr, timed_out = await cli._read_streams(mock_proc, timeout=0.01)
        
        assert timed_out
        assert stdout == []
        assert stderr == []

    @pytest.mark.asyncio
    async def test_read_streams_missing_capture(self) -> None:
        cli = GeminiCLI()
        mock_proc = AsyncMock()
        mock_proc.stdout = None
        mock_proc.stderr = None
        with pytest.raises(RuntimeError, match="not captured"):
            await cli._read_streams(mock_proc, timeout=1.0)

    @pytest.mark.asyncio
    async def test_execute_unexpected_exception(self) -> None:
        cli = GeminiCLI()
        with (
            patch("gemini_cli._client.shutil.which", return_value="/usr/bin/gemini"),
            patch("gemini_cli._client.asyncio.create_subprocess_exec", side_effect=ValueError("boom")),
        ):
            result = await cli.run("test")
        assert result.error == "boom"
        assert result.exception is not None


# ───────────────────────── Helpers ─────────────────────────────


def _fake_stream(data: bytes) -> AsyncMock:
    """Create a mock asyncio.StreamReader that yields *data* line by line."""
    lines = data.split(b"\n")
    # readline() returns b"" on EOF.
    queue: list[bytes] = [line + b"\n" for line in lines if line] + [b""]

    stream = AsyncMock()
    stream.readline = AsyncMock(side_effect=queue)
    return stream
