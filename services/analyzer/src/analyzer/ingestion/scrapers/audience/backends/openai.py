"""Asks OpenAI through its API (chat completions, strict JSON schema). Plain httpx, no SDK."""

import json
from typing import Any

import httpx

from analyzer.ingestion.scrapers.audience.backends.base import Answer, BackendError

DEFAULT_MODEL = "gpt-6-luna"
BASE_URL = "https://api.openai.com/v1"
MAX_OUTPUT_TOKENS = 16_000
# A wrong key, model or request fails the same way on every call.
_FATAL_STATUS = {400, 401, 403, 404, 422}


class OpenAIBackend:
    name = "openai"

    def __init__(
        self,
        model: str | None,
        timeout_s: float,
        api_key: str | None,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key:
            raise BackendError("OPENAI_API_KEY is not set.", fatal=True)
        self.model = model or DEFAULT_MODEL
        self._client = client or httpx.Client(base_url=BASE_URL, timeout=timeout_s)
        self._headers = {"Authorization": f"Bearer {api_key}"}

    def ask(self, instructions: str, data: str, schema: dict[str, Any]) -> Answer:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": data},
            ],
            "max_completion_tokens": MAX_OUTPUT_TOKENS,
            # Short texts and a fixed list of answers: more thinking costs more without helping
            # much.
            "reasoning_effort": "low",
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": schema, "strict": True},
            },
        }
        try:
            response = self._client.post("/chat/completions", json=body, headers=self._headers)
        except httpx.HTTPError as exc:
            raise BackendError(f"OpenAI didn't answer: {type(exc).__name__}") from exc
        if response.status_code in _FATAL_STATUS:
            raise BackendError(
                f"OpenAI refused the request: {response.status_code} {_error_text(response)}",
                fatal=True,
            )
        if response.status_code >= 400:
            raise BackendError(f"OpenAI didn't answer: {response.status_code}")

        payload = response.json()
        choice = (payload.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        if message.get("refusal"):
            raise BackendError("OpenAI refused to answer")
        if choice.get("finish_reason") != "stop":
            raise BackendError(f"OpenAI stopped early: {choice.get('finish_reason')}")
        try:
            content = json.loads(message.get("content") or "")
        except ValueError:
            raise BackendError("OpenAI didn't answer with JSON") from None
        usage = payload.get("usage") or {}
        return Answer(content, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))


def _error_text(response: httpx.Response) -> str:
    """OpenAI's own error message: about the request, never about the comments."""
    try:
        return str(response.json()["error"]["message"])[:200]
    except (ValueError, KeyError, TypeError):
        return ""
