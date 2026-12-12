"""Asks the local Codex CLI, with its own login. Meant for testing: no API key needed."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from analyzer.ingestion.scrapers.audience.backends.base import Answer, BackendError

# Codex is an agent that can run commands and read files, and fan comments are written by strangers.
# With only the read-only sandbox, a comment could make it open any file. So its tools are switched
# off.
_TOOLS_OFF = (
    "shell_tool",
    "unified_exec",
    "apps",
    "browser_use",
    "browser_use_external",
    "computer_use",
)


class CodexBackend:
    name = "codex"

    def __init__(self, model: str | None, timeout_s: float, executable: str = "codex") -> None:
        self.model = model or "codex default"
        self._model_option = ["--model", model] if model else []
        self._timeout_s = timeout_s
        self._executable = executable

    def ask(self, instructions: str, data: str, schema: dict[str, Any]) -> Answer:
        with TemporaryDirectory(prefix="audience-") as folder:
            schema_file, answer_file = Path(folder, "schema.json"), Path(folder, "answer.json")
            schema_file.write_text(json.dumps(schema), encoding="utf-8")
            empty = Path(folder, "empty")
            empty.mkdir()
            command = [
                *(self._executable, "exec", "--json", "--ephemeral", "--skip-git-repo-check"),
                *(
                    "--ignore-user-config",
                    "--ignore-rules",
                    "--sandbox",
                    "read-only",
                    "--cd",
                    str(empty),
                ),
                *(option for tool in _TOOLS_OFF for option in ("--disable", tool)),
                *("--output-schema", str(schema_file), "--output-last-message", str(answer_file)),
                *(*self._model_option, "-"),
            ]
            try:
                run = subprocess.run(
                    command,
                    input=f"{instructions}\n\n{data}",
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=self._timeout_s,
                )
            except FileNotFoundError:
                raise BackendError(
                    "The codex command was not found. Is it installed?", fatal=True
                ) from None
            except subprocess.TimeoutExpired:
                raise BackendError(f"Codex didn't answer within {self._timeout_s:.0f} s") from None

            events = [json.loads(line) for line in run.stdout.splitlines() if line.startswith("{")]
            if run.returncode != 0 or not answer_file.exists():
                raise BackendError(f"Codex failed: {_reason(events)}")
            try:
                content = json.loads(answer_file.read_text(encoding="utf-8"))
            except ValueError:
                raise BackendError("Codex didn't answer with JSON") from None

        usage: dict[str, int] = next(
            (e["usage"] for e in events if e.get("type") == "turn.completed"), {}
        )
        return Answer(content, usage.get("input_tokens", 0), usage.get("output_tokens", 0))


def _reason(events: list[dict[str, Any]]) -> str:
    """Codex's own error message. It never quotes what we sent."""
    messages = [e["error"]["message"] for e in events if e.get("type") == "turn.failed"]
    return messages[-1] if messages else "no reason given, try `codex login status`"
