"""Async Python wrapper for the Gemini CLI.

Usage::

    from gemini_cli import GeminiCLI, RunConfig

    cli = GeminiCLI()
    result = await cli.run("Hello, Gemini!", config=RunConfig(model="flash"))
    print(result.response)
"""

from gemini_cli._client import GeminiCLI
from gemini_cli._models import Event, EventType, RunConfig, RunResult

__all__ = [
    "Event",
    "EventType",
    "GeminiCLI",
    "RunConfig",
    "RunResult",
]
