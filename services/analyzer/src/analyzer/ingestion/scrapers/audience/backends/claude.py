"""Asks Claude through the Anthropic API."""

import json
from typing import Any

import anthropic

from analyzer.ingestion.scrapers.audience.backends.base import Answer, BackendError

DEFAULT_MODEL = "claude-haiku-5-5"
MAX_OUTPUT_TOKENS = 16_000


class ClaudeBackend:
    name = "anthropic"

    def __init__(
        self,
        model: str | None,
        timeout_s: float,
        api_key: str | None,
        client: anthropic.Anthropic | None = None,
    ) -> None:
        self.model = model or DEFAULT_MODEL
        # Without a key, the SDK looks for other credentials, such as `ant auth login`. It retries
        # by itself.
        self._client = client or anthropic.Anthropic(api_key=api_key, timeout=timeout_s)

    def ask(self, instructions: str, data: str, schema: dict[str, Any]) -> Answer:
        try:
            response = self._client.messages.create(
                model=self.model,
                max_tokens=MAX_OUTPUT_TOKENS,
                system=instructions,
                messages=[{"role": "user", "content": data}],
                # Short texts and a fixed list of answers: more thinking costs more without helping
                # much.
                output_config={
                    "effort": "low",
                    "format": {"type": "json_schema", "schema": schema},
                },
            )
        except (
            anthropic.AuthenticationError,
            anthropic.PermissionDeniedError,
            anthropic.NotFoundError,
            anthropic.BadRequestError,
        ) as exc:
            raise BackendError(
                f"Claude refused the request: {type(exc).__name__}", fatal=True
            ) from exc
        except anthropic.APIError as exc:
            raise BackendError(f"Claude didn't answer: {type(exc).__name__}") from exc

        if response.stop_reason != "end_turn":
            raise BackendError(f"Claude stopped early: {response.stop_reason}")
        text = next((block.text for block in response.content if block.type == "text"), "")
        try:
            content = json.loads(text)
        except ValueError:
            raise BackendError("Claude didn't answer with JSON") from None
        return Answer(content, response.usage.input_tokens, response.usage.output_tokens)
