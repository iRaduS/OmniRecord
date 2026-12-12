"""The AIs that can read the comments. Which one is used is a setting."""

from analyzer.ingestion.scrapers.audience.backends.base import Answer, Backend, BackendError
from analyzer.ingestion.scrapers.audience.backends.claude import ClaudeBackend
from analyzer.ingestion.scrapers.audience.backends.codex import CodexBackend
from analyzer.ingestion.scrapers.settings import ScraperSettings

__all__ = ["Answer", "Backend", "BackendError", "create_backend"]


def create_backend(settings: ScraperSettings) -> Backend:
    if settings.review_backend == "codex":
        return CodexBackend(settings.review_model, settings.review_call_timeout_s)
    key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else None
    return ClaudeBackend(settings.review_model, settings.review_call_timeout_s, key)
