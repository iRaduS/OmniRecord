"""A fake YouTube API that answers from tests/fixtures.

The fixtures have the real API's shape, but the comments and commenters are invented: recorded ones
would put real fans' names and channel ids in git.
"""

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from analyzer.ingestion.scrapers.settings import ScraperSettings

FIXTURES = Path(__file__).parent / "fixtures"
API_KEY = "test-api-key"
NOW = datetime(2026, 12, 12, 13, 0, tzinfo=UTC)


def fixture(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((FIXTURES / f"{name}.json").read_text())
    return data


class FakeYouTube(httpx.MockTransport):
    """Records every request; `overrides` are tried before the fixtures."""

    def __init__(self) -> None:
        super().__init__(self._answer)
        self.requests: list[httpx.Request] = []
        self.overrides: list[Callable[[str, httpx.QueryParams], httpx.Response | None]] = []

    def fail(self, resource: str, status: int, error: str | None = None, **params: str) -> None:
        """Answer matching requests with an error fixture, or with an empty body."""

        def override(requested: str, query: httpx.QueryParams) -> httpx.Response | None:
            if requested != resource or any(query.get(k) != v for k, v in params.items()):
                return None
            return httpx.Response(status, json=fixture(error)) if error else httpx.Response(status)

        self.overrides.append(override)

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        assert request.headers["X-Goog-Api-Key"] == API_KEY
        resource, query = request.url.path.rsplit("/", 1)[-1], request.url.params
        for override in self.overrides:
            if (response := override(resource, query)) is not None:
                return response
        return httpx.Response(200, json=self._fixture_for(resource, query))

    def _fixture_for(self, resource: str, query: httpx.QueryParams) -> dict[str, Any]:
        if resource == "channels":
            known = query.get("forHandle") == "@antoniaofficial" or query.get("id", "").startswith(
                "UCmDm"
            )
            return fixture("channels" if known else "channels_not_found")
        if resource == "playlistItems":
            return fixture("playlist_items_p2" if query.get("pageToken") else "playlist_items_p1")
        if resource == "search":
            return fixture("search")
        if resource == "videos":
            wanted = query["id"].split(",")
            data = fixture("videos")
            data["items"] = [item for item in data["items"] if item["id"] in wanted]
            return data
        if resource == "commentThreads":
            if query["videoId"] == "vid_closed1":
                raise AssertionError("set up commentsDisabled for vid_closed1 first")
            return fixture(
                f"comments_{query['videoId']}_{'p2' if query.get('pageToken') else 'p1'}"
            )
        raise AssertionError(f"unexpected call to {resource}")


def make_settings(**values: Any) -> ScraperSettings:
    """Never reads a real .env."""
    secrets = {"youtube_api_key": API_KEY, "anon_salt": "test-salt"}
    return ScraperSettings(_env_file=None, **{**secrets, **values})  # type: ignore[call-arg]


@pytest.fixture
def youtube() -> FakeYouTube:
    """The default scenario: comments were turned off on one video after its count was published."""
    fake = FakeYouTube()

    def closed(resource: str, query: httpx.QueryParams) -> httpx.Response | None:
        if resource == "commentThreads" and query["videoId"] == "vid_closed1":
            return httpx.Response(403, json=fixture("error_comments_disabled"))
        return None

    fake.overrides.append(closed)
    return fake


@pytest.fixture
def scraper_settings() -> ScraperSettings:
    return make_settings()


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Replaces time.sleep and records the delays."""
    delays: list[float] = []
    monkeypatch.setattr("time.sleep", delays.append)
    return delays
