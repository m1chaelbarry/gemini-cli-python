# gemini-cli-python

Async Python wrapper for [Google's Gemini CLI](https://geminicli.com/) — parse `stream-json` output, route models, handle timeouts, and build LLM pipelines.

<img src="scorecard.png" width="100%">

## Installation

```bash
pip install gemini-cli-python
```

**Prerequisite:** The `gemini` CLI must be installed and authenticated. See [geminicli.com](https://geminicli.com/).

## Quick Start

```python
import asyncio
from gemini_cli import GeminiCLI, RunConfig

async def main() -> None:
    cli = GeminiCLI()
    result = await cli.run("Explain Python's GIL in two sentences.")
    print(result.response)

asyncio.run(main())
```

## Features

- **Async subprocess execution** with configurable timeouts
- **`stream-json` event parsing** — structured `Event` objects for every CLI output line
- **Model selection** — pass any model name or use built-in aliases (`pro`, `flash`, `flash-lite`)
- **CLI option coverage** — sandbox, yolo, approval mode, session resume, debug, include-directories
- **Typed dataclasses** — `RunResult`, `Event`, `RunConfig` with full type annotations
- **Streaming callback** — process events as they arrive via `on_event` callback
- **Robust error handling** — auth failures, quota errors, timeouts, missing binary

## API Reference

### `GeminiCLI`

```python
cli = GeminiCLI(
    gemini_bin="gemini",  # Path to gemini binary
    timeout=60.0,         # Subprocess timeout in seconds
)
```

### `RunConfig`

```python
config = RunConfig(
    model="pro",               # Model name or alias
    sandbox=False,             # Run in sandbox mode
    yolo=False,                # Skip all approval prompts
    approval_mode=None,        # "default" | "auto_edit" | "yolo"
    debug=False,               # Enable debug output
    output_format="stream-json",  # "text" | "json" | "stream-json"
    resume=None,               # Session ID or "latest"
    include_directories=None,  # List of directories to include
    allowed_tools=None,        # Restrict available tools
)
```

### `RunResult`

```python
result = await cli.run("prompt", config=RunConfig(model="flash"))

result.response          # str — concatenated response text
result.events            # list[Event] — all parsed events
result.tool_calls        # list[dict] — extracted tool call events
result.exit_code         # int — process exit code
result.error             # str | None — error message if failed
result.stats             # dict — stats from result event
result.duration_seconds  # float — wall-clock time
result.model_used        # str — actual model that was used
```

## Development

```bash
git clone https://github.com/m1chaelbarry/gemini-cli-python.git
cd gemini-cli-python
pip install -e ".[dev]"
pytest
ruff check src/ tests/
mypy src/
```

## License

MIT
