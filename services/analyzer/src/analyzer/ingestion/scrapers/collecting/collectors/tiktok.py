"""TikTok, read with a scraping service. For the demo only: in the product, the artist connects
their own account (ADR-0010)."""

import re
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from analyzer.ingestion.errors import IngestionError
from analyzer.ingestion.scrapers.collecting.collectors.apify import ApifyClient
from analyzer.ingestion.scrapers.collecting.collectors.base import (
    Account,
    CollectorError,
    Post,
    QuotaExceeded,
    RawComment,
)

PROFILES = "clockworks~tiktok-profile-scraper"
COMMENTS = "clockworks~tiktok-comments-scraper"
POST_FIELDS = ("id", "text", "createTimeISO", "webVideoUrl", "authorMeta")
POST_COUNTS = ("playCount", "diggCount", "commentCount")
# Usernames and pictures are not asked for, so they never reach us.
COMMENT_FIELDS = ("cid", "uid", "text", "mentions", "createTimeISO", "videoWebUrl", "repliesToId")
COMMENT_COUNTS = ("diggCount", "replyCommentTotal")
MAX_TITLE = 120

_HANDLE = re.compile(r"(?:^|tiktok\.com/)@?([\w.]{2,24})/?(?:\?.*)?$", re.IGNORECASE)


class TikTokCollector:
    platform = "tiktok"
    via = "scraper"
    not_found = (
        "No TikTok account was found for this link. "
        "Use the artist's own link, such as tiktok.com/@artist."
    )

    def __init__(self, apify: ApifyClient, posts_to_list: int) -> None:
        self._apify = apify
        self._posts_to_list = posts_to_list
        self._posts: dict[str, list[Post]] = {}
        self._comments: dict[str, list[RawComment]] = defaultdict(list)

    def resolve_accounts(self, handles: list[str]) -> list[Account]:
        """Also brings the latest posts: the tool returns both at once."""
        names = [found[1] for handle in handles if (found := _HANDLE.search(handle.strip()))]
        if not names:
            return []
        task = {
            "profiles": names,
            "resultsPerPage": self._posts_to_list,
            "profileScrapeSections": ["videos"],
            "profileSorting": "latest",
        }
        rows = self._apify.run(PROFILES, task, (*POST_FIELDS, *POST_COUNTS))
        accounts: dict[str, Account] = {}
        for row in rows:
            author = row.get("authorMeta") or {}
            # A repost belongs to somebody else.
            if not author.get("id") or author.get("name", "").lower() not in map(str.lower, names):
                continue
            account = _to_account(author)
            accounts.setdefault(account.id, account)
            if row.get("id"):
                self._posts.setdefault(account.id, []).append(_to_post(row, account))
        return list(accounts.values())

    def list_posts(self, account: Account, limit: int) -> list[Post]:
        return self._posts.get(account.id, [])[:limit]

    def search_posts(
        self, query: str, *, published_after: datetime | None = None, country: str | None = None
    ) -> list[Post]:
        return []

    def prepare(self, wanted: Sequence[tuple[Post, int]]) -> None:
        """One run for all posts: starting one for each would take many minutes."""
        per_post = max(1, sum(budget for _, budget in wanted) // len(wanted))
        task = {
            "postURLs": [post.url for post, _ in wanted],
            "commentsPerPost": per_post,
            "topLevelCommentsPerPost": per_post,
            "maxRepliesPerComment": 0,
        }
        posts = {post.native_id: post for post, _ in wanted}
        for row in self._apify.run(COMMENTS, task, (*COMMENT_FIELDS, *COMMENT_COUNTS)):
            post = posts.get((row.get("videoWebUrl") or "").rstrip("/").rsplit("/", 1)[-1])
            if post and row.get("cid") and not row.get("repliesToId"):
                self._comments[post.id].append(_to_comment(row, post))

    def fetch_comments(self, post: Post, budget: int) -> list[RawComment]:
        return self._comments[post.id]

    def explain(self, error: CollectorError) -> IngestionError:
        if isinstance(error, QuotaExceeded):
            return IngestionError(
                "scraper_credit_used", "The credit for reading TikTok is used up (Apify)."
            )
        if error.retryable:
            return IngestionError(
                "tiktok_unavailable", "TikTok can't be read right now. Try again.", retryable=True
            )
        return IngestionError(
            "tiktok_refused", f"Reading TikTok was refused ({error.reason}). Check APIFY_TOKEN."
        )


def _to_account(author: dict[str, Any]) -> Account:
    return Account(
        id=f"tiktok:{author['id']}",
        platform="tiktok",
        handle=f"@{author['name']}",
        title=author.get("nickName") or author["name"],
        followers=author.get("fans"),
        post_count=author.get("video"),
        country=None,
        feed_id=None,
    )


def _to_post(row: dict[str, Any], account: Account) -> Post:
    caption = " ".join((row.get("text") or "").split())
    return Post(
        id=f"tt_{row['id']}",
        native_id=str(row["id"]),
        platform="tiktok",
        account_id=account.id,
        url=row["webVideoUrl"],
        title=caption if len(caption) <= MAX_TITLE else f"{caption[: MAX_TITLE - 1]}…",
        description="",
        published_at=datetime.fromisoformat(row["createTimeISO"]),
        views=row.get("playCount"),
        likes=row.get("diggCount"),
        comment_count=row.get("commentCount"),
    )


def _to_comment(row: dict[str, Any], post: Post) -> RawComment:
    uid = row.get("uid")
    return RawComment(
        id=f"tt_c_{row['cid']}",
        post_id=post.id,
        platform="tiktok",
        text=hide_tagged_people(row.get("text") or "", row.get("mentions") or []),
        likes=row.get("diggCount") or 0,
        reply_count=row.get("replyCommentTotal") or 0,
        created_at=datetime.fromisoformat(row["createTimeISO"]),
        author_id=f"tiktok:{uid}" if uid else None,
    )


def hide_tagged_people(text: str, mentions: Sequence[str]) -> str:
    """TikTok shows a tagged friend as "@Jane Doe". The general cleaning stops at the space."""
    for name in sorted((m.lstrip("@") for m in mentions), key=len, reverse=True):
        if name:
            text = text.replace(f"@{name}", "@user")
    return text
