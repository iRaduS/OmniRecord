"""Instagram, read with a scraping service. For the demo only: in the product, the artist connects
their own account (ADR-0010)."""

import re
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from analyzer.ingestion.errors import IngestionError
from analyzer.ingestion.scrapers.collecting.collectors.apify import ApifyClient, explain
from analyzer.ingestion.scrapers.collecting.collectors.base import (
    Account,
    CollectorError,
    Post,
    RawComment,
    short_title,
)

PROFILES = "apify~instagram-scraper"
POSTS = "apify~instagram-post-scraper"
COMMENTS = "apify~instagram-comment-scraper"
PROFILE_FIELDS = ("id", "username", "fullName", "followersCount", "postsCount", "private")
POST_FIELDS = ("id", "shortCode", "ownerId", "url", "caption", "timestamp")
POST_COUNTS = ("videoPlayCount", "likesCount", "commentsCount")
# Usernames and pictures are not asked for, so they never reach us.
COMMENT_FIELDS = ("id", "owner.id", "text", "timestamp", "postUrl", "likesCount", "repliesCount")

_HANDLE = re.compile(r"(?:^|instagram\.com/)@?([\w.]{1,30})/?(?:\?.*)?$", re.IGNORECASE)


class InstagramCollector:
    platform = "instagram"
    via = "scraper"
    not_found = (
        "No public Instagram account was found for this link. "
        "Use the artist's own link, such as instagram.com/artist."
    )

    def __init__(self, apify: ApifyClient) -> None:
        self._apify = apify
        self._comments: dict[str, list[RawComment]] = defaultdict(list)

    def resolve_accounts(self, handles: list[str]) -> list[Account]:
        names = [found[1] for handle in handles if (found := _HANDLE.search(handle.strip()))]
        if not names:
            return []
        task = {
            "directUrls": [f"https://www.instagram.com/{name}/" for name in names],
            "resultsType": "details",
            "resultsLimit": 1,
        }
        rows = self._apify.run(PROFILES, task, PROFILE_FIELDS)
        return [_to_account(row) for row in rows if row.get("id") and not row.get("private")]

    def list_posts(self, account: Account, limit: int) -> list[Post]:
        task = {
            "username": [(account.handle or "").lstrip("@")],
            "resultsLimit": limit,
            "dataDetailLevel": "basicData",
        }
        rows = self._apify.run(POSTS, task, (*POST_FIELDS, *POST_COUNTS))
        # A profile also shows posts made together with others. Those fans came for somebody else.
        return [
            _to_post(row, account)
            for row in rows
            if row.get("shortCode") and f"instagram:{row.get('ownerId')}" == account.id
        ]

    def search_posts(
        self, query: str, *, published_after: datetime | None = None, country: str | None = None
    ) -> list[Post]:
        return []

    def prepare(self, wanted: Sequence[tuple[Post, int]]) -> None:
        """One run for all posts: starting one for each would take many minutes."""
        task = {
            "directUrls": [post.url for post, _ in wanted],
            "resultsLimit": max(1, sum(budget for _, budget in wanted) // len(wanted)),
            "includeNestedComments": False,
        }
        posts = {post.native_id: post for post, _ in wanted}
        for row in self._apify.run(COMMENTS, task, COMMENT_FIELDS):
            post = posts.get((row.get("postUrl") or "").rstrip("/").rsplit("/", 1)[-1])
            if post and row.get("id") and row.get("timestamp"):
                self._comments[post.id].append(_to_comment(row, post))

    def fetch_comments(self, post: Post, budget: int) -> list[RawComment]:
        return self._comments[post.id]

    def explain(self, error: CollectorError) -> IngestionError:
        return explain(error, self.platform, "Instagram")


def _to_account(row: dict[str, Any]) -> Account:
    return Account(
        id=f"instagram:{row['id']}",
        platform="instagram",
        handle=f"@{row['username']}",
        title=row.get("fullName") or row["username"],
        followers=row.get("followersCount"),
        post_count=row.get("postsCount"),
        country=None,
        feed_id=None,
    )


def _to_post(row: dict[str, Any], account: Account) -> Post:
    likes = row.get("likesCount")
    return Post(
        id=f"ig_{row['id']}",
        native_id=row["shortCode"],
        platform="instagram",
        account_id=account.id,
        url=f"https://www.instagram.com/p/{row['shortCode']}/",
        title=short_title(row.get("caption")),
        description="",
        published_at=datetime.fromisoformat(row["timestamp"]),
        views=row.get("videoPlayCount"),
        likes=likes if likes is not None and likes >= 0 else None,  # -1: hidden by the owner
        comment_count=row.get("commentsCount"),
    )


def _to_comment(row: dict[str, Any], post: Post) -> RawComment:
    owner = row.get("owner.id")
    return RawComment(
        id=f"ig_c_{row['id']}",
        post_id=post.id,
        platform="instagram",
        text=row.get("text") or "",
        likes=row.get("likesCount") or 0,
        reply_count=row.get("repliesCount") or 0,
        created_at=datetime.fromisoformat(row["timestamp"]),
        author_id=f"instagram:{owner}" if owner else None,
    )
