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


class FakeApify(httpx.MockTransport):
    """Apify with invented TikTok and Instagram data. Keeps what was asked for and deleted."""

    UID = "777"

    def __init__(self, people: int = 12) -> None:
        super().__init__(self._answer)
        self.people = people
        self.tasks: list[tuple[str, dict[str, Any], dict[str, str]]] = []
        self.deleted: list[str] = []
        self.failures: dict[str, httpx.Response] = {}
        self.status = "SUCCEEDED"

    def _answer(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer apify-token"
        assert "apify-token" not in str(request.url)
        path = request.url.path.removeprefix("/v2/")
        kind, name, *_ = path.split("/")
        if request.method == "DELETE":
            self.deleted.append(path)
            return httpx.Response(204)
        if kind == "acts":
            if name in self.failures:
                return self.failures[name]
            self.tasks.append((name, json.loads(request.content), dict(request.url.params)))
            return httpx.Response(201, json={"data": self._run(len(self.tasks), "RUNNING")})
        if kind == "actor-runs":
            return httpx.Response(200, json={"data": self._run(int(name[3:]), self.status)})
        tool, task, _ = self.tasks[int(name[4:]) - 1]
        rows = {
            "clockworks~tiktok-profile-scraper": self._videos,
            "clockworks~tiktok-comments-scraper": self._comments,
            "apify~instagram-scraper": self._profile,
            "apify~instagram-post-scraper": self._posts,
            "apify~instagram-comment-scraper": self._post_comments,
        }[tool](task)
        for name in filter(None, request.url.params.get("flatten", "").split(",")):
            rows = [{**r, **{f"{name}.{k}": v for k, v in r[name].items()}} for r in rows]
        wanted = request.url.params["fields"].split(",")
        return httpx.Response(200, json=[{k: r[k] for k in wanted if k in r} for r in rows])

    def _run(self, number: int, status: str) -> dict[str, Any]:
        storages = {
            "defaultDatasetId": f"data{number}",
            "defaultKeyValueStoreId": f"store{number}",
            "defaultRequestQueueId": f"queue{number}",
        }
        return {"id": f"run{number}", "status": status, **storages}

    def _videos(self, task: dict[str, Any]) -> list[dict[str, Any]]:
        if task["profiles"] != ["antonia"]:
            return [{"error": "not found", "input": task["profiles"][0]}]

        def video(number: int, uid: str = self.UID, name: str = "antonia") -> dict[str, Any]:
            return {
                "id": f"90{number}",
                "text": f"Clip {number} \n from the show",
                "createTimeISO": "2026-11-01T10:00:00.000Z",
                "webVideoUrl": f"https://www.tiktok.com/@{name}/video/90{number}",
                "playCount": 1000 * number,
                "diggCount": 10,
                "commentCount": 100 * number,
                "authorMeta": {"id": uid, "name": name, "nickName": "Antonia", "fans": 300000},
            }

        return [video(1), video(2), video(3, "888", "somebody.else")]

    def _comments(self, task: dict[str, Any]) -> list[dict[str, Any]]:
        def comment(number: int, url: str, **values: Any) -> dict[str, Any]:
            return {
                "cid": f"{url[-3:]}{number}",
                "uid": f"UCfan-tt{number}",
                "uniqueId": f"fan-name-{number}",
                "avatarThumbnail": "https://example.com/face.jpg",
                "text": f"What a chorus, number {number} from video {url[-1]}",
                "mentions": [],
                "createTimeISO": "2026-11-02T10:00:00.000Z",
                "videoWebUrl": url,
                "repliesToId": None,
                "diggCount": number,
                "replyCommentTotal": 0,
                **values,
            }

        rows = []
        for url in task["postURLs"]:
            rows += [comment(n, url) for n in range(min(self.people, task["commentsPerPost"]))]
            rows.append(comment(100, url, text="Thank you all!", uid=self.UID))
            rows.append(comment(101, url, text="a reply", repliesToId="1"))
            tagged = {"text": "@Jane Doe we have to go", "mentions": ["@Jane Doe", "the show"]}
            rows.append(comment(102, url, **tagged))
        return rows

    def _profile(self, task: dict[str, Any]) -> list[dict[str, Any]]:
        name = task["directUrls"][0].rstrip("/").rsplit("/", 1)[-1]
        if name == "nobody":
            return [{"error": "not_found"}]
        return [
            {
                "id": self.UID,
                "username": name,
                "fullName": "Antonia",
                "followersCount": 200000,
                "postsCount": 0 if name == "empty" else 3,
                "private": name == "private",
            }
        ]

    def _posts(self, task: dict[str, Any]) -> list[dict[str, Any]]:
        if task["username"] == ["empty"]:
            return [{"error": "no_items"}]

        def post(number: int, owner: str = self.UID) -> dict[str, Any]:
            return {
                "id": f"50{number}",
                "shortCode": f"Abc{number}",
                "ownerId": owner,
                "caption": f"Photo {number}",
                "timestamp": "2026-11-01T10:00:00.000Z",
                "likesCount": -1,
                "commentsCount": 50 * number,
                "displayUrl": "https://example.com/face.jpg",
            }

        return [post(1), post(2), post(3, "888")]  # the last one was made with somebody else

    def _post_comments(self, task: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {
                "id": f"{url[-2]}{n}",
                "text": "Thank you!" if n == 0 else f"So proud of you, {n} times! @best.friend",
                "timestamp": "2026-11-02T10:00:00.000Z",
                "postUrl": url,
                "likesCount": n,
                "repliesCount": 0,
                "ownerUsername": f"fan-name-{n}",
                "owner": {
                    "id": self.UID if n == 0 else f"UCfan-ig{n}",
                    "full_name": f"Jane Doe {n}",
                    "profile_pic_url": "https://example.com/face.jpg",
                },
            }
            for url in task["directUrls"]
            for n in range(task["resultsLimit"])
        ]


@pytest.fixture
def apify() -> FakeApify:
    return FakeApify()


class FakeInternet(httpx.MockTransport):
    """Sends each request to the fake platform it is meant for."""

    def __init__(self, youtube: FakeYouTube, apify: FakeApify) -> None:
        def route(request: httpx.Request) -> httpx.Response:
            fake = apify if request.url.host == "api.apify.com" else youtube
            return fake.handle_request(request)

        super().__init__(route)
