"""YouTube Data API v3 collector (API key only, no OAuth, no scraping)."""

import logging
import re
import time
from collections.abc import Sequence
from datetime import datetime
from typing import Any
from urllib.parse import unquote, urlsplit

import httpx

from analyzer.ingestion.errors import IngestionError
from analyzer.ingestion.scrapers.collecting.collectors.base import (
    Account,
    CollectorError,
    CommentsDisabled,
    Post,
    QuotaExceeded,
    RawComment,
)
from analyzer.ingestion.scrapers.collecting.quota import QuotaTracker

log = logging.getLogger(__name__)

API_URL = "https://www.googleapis.com/youtube/v3"
RETRY_DELAYS_S = (1, 2, 4)
VIDEOS_PER_CALL = 50
COMMENTS_PER_CALL = 100
SEARCH_RESULTS = 50

_CHANNEL_ID = re.compile(r"UC[A-Za-z0-9_-]{22}")
_HANDLE = re.compile(r"@[\w.·-]{1,30}")


def parse_channel_ref(raw: str) -> tuple[str, str] | None:
    """Turn a handle, channel URL or channel id into a `channels.list` filter. None: neither."""
    ref = raw.strip()
    if "/" in ref:
        try:
            url = urlsplit(ref if "://" in ref else f"https://{ref}")
            host = url.hostname or ""
        except ValueError:
            return None
        if host != "youtube.com" and not host.endswith(".youtube.com"):
            return None
        path = [unquote(part) for part in url.path.split("/") if part]
        if path[:1] == ["channel"]:
            path = path[1:]
        ref = path[0] if path else ""
    if _CHANNEL_ID.fullmatch(ref):
        return "id", ref
    if _HANDLE.fullmatch(ref):
        return "forHandle", ref
    return None


class YouTubeCollector:
    platform = "youtube"
    via = "api"
    not_found = (
        "No YouTube channel was found for this link. "
        "Use the channel's own link, such as youtube.com/@artist."
    )

    def __init__(self, client: httpx.Client, api_key: str, quota: QuotaTracker) -> None:
        self._client = client
        self._api_key = api_key
        self._quota = quota

    def resolve_accounts(self, handles: list[str]) -> list[Account]:
        accounts: list[Account] = []
        for handle in handles:
            ref = parse_channel_ref(handle)
            if ref is None:
                continue
            filter_name, value = ref
            data = self._get(
                "channels", {"part": "id,snippet,contentDetails,statistics", filter_name: value}
            )
            # "items" is missing altogether when nothing matches.
            accounts.extend(_to_account(item) for item in data.get("items", []))
        return accounts

    def list_posts(self, account: Account, limit: int) -> list[Post]:
        return self._video_details(self._upload_ids(account, limit))

    def search_posts(
        self, query: str, *, published_after: datetime | None = None, country: str | None = None
    ) -> list[Post]:
        params = {"part": "snippet", "type": "video", "q": query, "maxResults": SEARCH_RESULTS}
        if published_after:
            params["publishedAfter"] = published_after.strftime("%Y-%m-%dT%H:%M:%SZ")
        if country:
            params["regionCode"] = country
        found = self._get("search", params).get("items", [])
        return self._video_details([item["id"]["videoId"] for item in found])

    def _video_details(self, video_ids: list[str]) -> list[Post]:
        posts: list[Post] = []
        for start in range(0, len(video_ids), VIDEOS_PER_CALL):
            batch = video_ids[start : start + VIDEOS_PER_CALL]
            data = self._get("videos", {"part": "snippet,statistics", "id": ",".join(batch)})
            by_id = {item["id"]: item for item in data.get("items", [])}
            # Private and deleted videos are listed in the playlist but have no details.
            posts.extend(_to_post(by_id[video_id]) for video_id in batch if video_id in by_id)
        return posts

    def prepare(self, wanted: Sequence[tuple[Post, int]]) -> None:
        """Nothing to do: YouTube answers per video, and quickly."""

    def fetch_comments(self, post: Post, budget: int) -> list[RawComment]:
        comments: list[RawComment] = []
        page_token: str | None = None
        while len(comments) < budget:
            params = {
                "part": "snippet",
                "videoId": post.native_id,
                "order": "relevance",
                "maxResults": COMMENTS_PER_CALL,
                "textFormat": "plainText",
            }
            if page_token:
                params["pageToken"] = page_token
            try:
                data = self._get("commentThreads", params)
            except CollectorError as exc:
                exc.collected = comments[:budget]
                raise
            comments.extend(_to_comment(thread, post) for thread in data.get("items", []))
            next_token = data.get("nextPageToken")
            if not next_token or next_token == page_token:
                break
            page_token = next_token
        return comments[:budget]

    def explain(self, error: CollectorError) -> IngestionError:
        if isinstance(error, QuotaExceeded) and not error.retryable:
            return IngestionError(
                "quota_exceeded",
                "YouTube's daily limit is used up. It resets at 10:00 Romania time.",
            )
        if error.retryable:
            return IngestionError(
                "youtube_unavailable", "YouTube isn't answering. Try again later.", retryable=True
            )
        return IngestionError(
            "youtube_refused",
            f"YouTube refused the request ({error.reason}). Check YOUTUBE_API_KEY.",
        )

    def _upload_ids(self, account: Account, limit: int) -> list[str]:
        if not account.feed_id:
            return []
        video_ids: list[str] = []
        page_token: str | None = None
        while len(video_ids) < limit:
            params = {
                "part": "contentDetails",
                "playlistId": account.feed_id,
                "maxResults": VIDEOS_PER_CALL,
            }
            if page_token:
                params["pageToken"] = page_token
            try:
                data = self._get("playlistItems", params)
            except CollectorError as exc:
                if exc.reason == "playlistNotFound":  # the channel has never uploaded anything
                    return []
                raise
            video_ids.extend(item["contentDetails"]["videoId"] for item in data.get("items", []))
            next_token = data.get("nextPageToken")
            if not next_token or next_token == page_token:
                break
            page_token = next_token
        return list(dict.fromkeys(video_ids))[:limit]

    def _get(self, resource: str, params: dict[str, Any]) -> dict[str, Any]:
        """GET one page. Retries what may pass (5xx, timeouts, rate limits), then raises."""
        for delay in (*RETRY_DELAYS_S, None):
            self._quota.record(resource)
            try:
                # The key goes in a header, so it never shows up in a URL, an exception or an access
                # log.
                response = self._client.get(
                    f"{API_URL}/{resource}",
                    params=params,
                    headers={"X-Goog-Api-Key": self._api_key},
                )
            except httpx.TransportError as exc:
                reason = type(exc).__name__
                error = CollectorError(
                    f"YouTube {resource}: {reason}", reason=reason, retryable=True
                )
            else:
                log.debug("YouTube %s: HTTP %d", resource, response.status_code)
                if response.is_success:
                    data: dict[str, Any] = response.json()
                    return data
                error = _to_error(resource, response)
            if delay is None or not error.retryable:
                raise error
            log.warning("YouTube %s: %s, trying again in %d s", resource, error.reason, delay)
            time.sleep(delay)
        raise AssertionError("unreachable: the last attempt returns or raises")


def _to_error(resource: str, response: httpx.Response) -> CollectorError:
    try:
        body = response.json()["error"]
        reasons = [
            e["reason"]
            for e in (*body.get("details", []), *body.get("errors", []))
            if "reason" in e
        ]
    except (ValueError, KeyError, TypeError):
        reasons = []
    status = response.status_code
    reason = reasons[0] if reasons else f"http_{status}"
    message = f"YouTube {resource}: HTTP {status} ({reason})"

    if "commentsDisabled" in reasons:
        return CommentsDisabled(message, reason=reason)
    if "quotaExceeded" in reasons or "dailyLimitExceeded" in reasons:
        return QuotaExceeded(message, reason=reason)
    if status == 429 or "rateLimitExceeded" in reasons or "userRateLimitExceeded" in reasons:
        return QuotaExceeded(message, reason=reason, retryable=True)
    return CollectorError(message, reason=reason, retryable=status >= 500)


def _to_account(item: dict[str, Any]) -> Account:
    stats = item.get("statistics", {})
    return Account(
        id=item["id"],
        platform="youtube",
        handle=item["snippet"].get("customUrl"),
        title=item["snippet"]["title"],
        followers=None
        if stats.get("hiddenSubscriberCount")
        else _int_or_none(stats.get("subscriberCount")),
        post_count=_int_or_none(stats.get("videoCount")),
        country=item["snippet"].get("country"),
        feed_id=item.get("contentDetails", {}).get("relatedPlaylists", {}).get("uploads"),
    )


def _to_post(item: dict[str, Any]) -> Post:
    snippet, stats = item["snippet"], item.get("statistics", {})
    return Post(
        id=f"yt_{item['id']}",
        native_id=item["id"],
        platform="youtube",
        account_id=snippet["channelId"],
        url=f"https://www.youtube.com/watch?v={item['id']}",
        title=snippet["title"],
        description=snippet.get("description", ""),
        published_at=datetime.fromisoformat(snippet["publishedAt"]),
        views=_int_or_none(stats.get("viewCount")),
        likes=_int_or_none(stats.get("likeCount")),
        comment_count=_int_or_none(stats.get("commentCount")),
    )


def _to_comment(thread: dict[str, Any], post: Post) -> RawComment:
    """Reads only the fields we need: names, avatars and channel URLs are never loaded."""
    comment = thread["snippet"]["topLevelComment"]
    snippet = comment["snippet"]
    return RawComment(
        id=f"yt_c_{comment['id']}",
        post_id=post.id,
        platform="youtube",
        text=snippet.get("textDisplay", ""),
        likes=int(snippet.get("likeCount", 0)),
        reply_count=int(thread["snippet"].get("totalReplyCount", 0)),
        created_at=datetime.fromisoformat(snippet["publishedAt"]),
        author_id=(snippet.get("authorChannelId") or {}).get("value"),
    )


def _int_or_none(value: str | int | None) -> int | None:
    return None if value is None else int(value)
