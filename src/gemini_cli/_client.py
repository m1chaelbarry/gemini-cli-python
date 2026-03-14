"""Async client for the Gemini CLI.

This is the primary public interface of the ``gemini-cli`` package.
Typical usage::

    from gemini_cli import GeminiCLI, RunConfig

    cli = GeminiCLI()
    result = await cli.run("Summarise this file", config=RunConfig(model="flash"))
    print(result.response)
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import time
from typing import TYPE_CHECKING

from gemini_cli._models import ApprovalMode, ErrorCategory, RunConfig, RunResult
from gemini_cli._parser import extract_results

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# Default binary name — can be overridden in the constructor.
_DEFAULT_BIN = "gemini"


class GeminiCLI:
    """Async wrapper around the ``gemini`` CLI binary.

    Args:
        gemini_bin: Path or name of the ``gemini`` executable.
            Resolved via ``PATH`` by default.
        timeout: Default timeout in seconds for subprocess execution.
            ``None`` means no timeout.
    """

    __slots__ = ("_bin", "_timeout")

    def __init__(
        self,
        gemini_bin: str = _DEFAULT_BIN,
        timeout: float | None = None,
    ) -> None:
        self._bin = gemini_bin
        self._timeout = timeout

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(
        self,
        prompt: str,
        *,
        config: RunConfig | None = None,
        timeout: float | None = None,
    ) -> RunResult:
        """Execute a prompt against the Gemini CLI.

        Args:
            prompt: The user prompt to send.
            config: Optional :class:`RunConfig` controlling model, sandbox,
                approval mode, etc.  Defaults to sensible defaults if ``None``.
            timeout: Per-call timeout override.  Falls back to the
                instance-level timeout if ``None``.

        Returns:
            A :class:`RunResult` with the parsed response, events, tool calls,
            and diagnostics.
        """
        cfg = config or RunConfig()
        effective_timeout = timeout if timeout is not None else self._timeout
        return await self._execute(prompt, cfg, effective_timeout)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _build_args(self, prompt: str, config: RunConfig) -> list[str]:
        """Build the CLI argument list from *config*.

        Args:
            prompt: User prompt text.
            config: Run configuration.

        Returns:
            Full argument list suitable for ``create_subprocess_exec``.
        """
        args: list[str] = [self._bin]

        # Output format (always first — may be overridden by caller).
        args.extend(["-o", config.output_format.value])

        # Model.
        if config.model:
            args.extend(["-m", config.model])

        # Approval mode / yolo shortcut.
        if config.yolo:
            args.extend(["--approval-mode", ApprovalMode.YOLO.value])
        elif config.approval_mode is not None:
            args.extend(["--approval-mode", config.approval_mode.value])

        # Boolean flags.
        if config.sandbox:
            args.append("-s")
        if config.debug:
            args.append("-d")
        if config.screen_reader:
            args.append("--screen-reader")

        # Resume.
        if config.resume:
            args.extend(["-r", config.resume])

        # List flags.
        if config.include_directories:
            for d in config.include_directories:
                args.extend(["--include-dir", d])
        if config.allowed_tools:
            for t in config.allowed_tools:
                args.extend(["--allowed-tool", t])
        if config.allowed_mcp_servers:
            for s in config.allowed_mcp_servers:
                args.extend(["--allowed-mcp-server-name", s])

        # The prompt is always last, via -p.
        args.extend(["-p", prompt])

        return args

    async def _execute(
        self,
        prompt: str,
        config: RunConfig,
        timeout: float | None,
    ) -> RunResult:
        """Run the subprocess, read streams, and build a :class:`RunResult`."""
        start = time.monotonic()

        if not shutil.which(self._bin):
            return RunResult(
                error=f"Gemini binary '{self._bin}' not found in PATH.",
                error_category=ErrorCategory.BINARY_NOT_FOUND,
                duration_seconds=time.monotonic() - start,
                model_used=config.model or "",
            )

        args = self._build_args(prompt, config)
        logger.debug("Spawning: %s", args)

        proc: asyncio.subprocess.Process | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            stdout_lines, stderr_lines, timed_out = await self._read_streams(proc, timeout)

            if timed_out:
                return self._make_error_result(
                    f"Process timed out after {timeout} seconds.",
                    ErrorCategory.TIMEOUT,
                    start,
                    config,
                )

            elapsed = time.monotonic() - start
            stderr_raw = "".join(stderr_lines)
            stderr_info = _check_stderr(stderr_raw)
            if stderr_info:
                err_str, err_cat = stderr_info
                return self._make_error_result(err_str, err_cat, start, config, elapsed=elapsed)

            events, response, stats, tool_calls = extract_results(stdout_lines)

            exit_code = proc.returncode or 0
            if not response and exit_code != 0:
                return self._make_error_result(
                    f"Process exited with code {exit_code}. Stderr: {stderr_raw.strip()}",
                    ErrorCategory.PROCESS_ERROR,
                    start,
                    config,
                    elapsed=elapsed,
                    exit_code=exit_code,
                )

            return RunResult(
                response=response,
                events=events,
                tool_calls=tool_calls,
                exit_code=exit_code,
                stats=stats,
                duration_seconds=elapsed,
                model_used=config.model or "",
            )

        except Exception as exc:
            logger.exception("Unexpected error running gemini CLI.")
            return self._make_error_result(
                str(exc),
                ErrorCategory.UNEXPECTED,
                start,
                config,
                exception=exc,
            )
        finally:
            if proc is not None and proc.returncode is None:
                await self._kill(proc)

    def _make_error_result(
        self,
        error: str,
        category: ErrorCategory,
        start_time: float,
        config: RunConfig,
        *,
        elapsed: float | None = None,
        exit_code: int = 0,
        exception: Exception | None = None,
    ) -> RunResult:
        """Helper to build a failure RunResult."""
        return RunResult(
            error=error,
            error_category=category,
            exit_code=exit_code,
            exception=exception,
            duration_seconds=elapsed if elapsed is not None else (time.monotonic() - start_time),
            model_used=config.model or "",
        )

    async def _read_streams(
        self,
        proc: asyncio.subprocess.Process,
        timeout: float | None,
    ) -> tuple[list[str], list[str], bool]:
        """Read stdout and stderr from *proc* concurrently."""
        stdout_lines: list[str] = []
        stderr_lines: list[str] = []
        timed_out = False

        async def _drain(
            stream: asyncio.StreamReader,
            dest: list[str],
        ) -> None:
            while True:
                raw = await stream.readline()
                if not raw:
                    break
                dest.append(raw.decode(errors="replace"))

        try:
            async with asyncio.timeout(timeout):
                if proc.stdout is None or proc.stderr is None:
                    raise RuntimeError("Subprocess streams not captured.")

                await asyncio.gather(
                    _drain(proc.stdout, stdout_lines),
                    _drain(proc.stderr, stderr_lines),
                )
                await proc.wait()
        except TimeoutError:
            logger.warning("Process timed out — killing.")
            await self._kill(proc)
            timed_out = True

        return stdout_lines, stderr_lines, timed_out

    @staticmethod
    async def _kill(proc: asyncio.subprocess.Process) -> None:
        """Best-effort kill and reap."""
        try:
            proc.kill()
            await proc.wait()
        except ProcessLookupError:
            pass
        except Exception:
            logger.debug("Process cleanup failed.", exc_info=True)


# ------------------------------------------------------------------
# Module-level helpers
# ------------------------------------------------------------------

_STDERR_AUTH_MARKERS = ("not authenticated", "login required")
_STDERR_QUOTA_MARKERS = ("quota", "429", "exhausted")


def _check_stderr(raw: str) -> tuple[str, ErrorCategory] | None:
    """Check *raw* stderr for known error patterns.

    Unlike the original implementation, we compare case-insensitively
    **without** mutating the original string so the returned error
    message preserves the original casing.

    Returns:
        Tuple of (error description, category) or ``None``.
    """
    lower = raw.lower()
    if any(m in lower for m in _STDERR_AUTH_MARKERS):
        return "Authentication failure: run `gemini auth login`.", ErrorCategory.AUTH_FAILURE
    if any(m in lower for m in _STDERR_QUOTA_MARKERS):
        return f"API quota / rate-limit error: {raw.strip()}", ErrorCategory.QUOTA_EXCEEDED
    return None
