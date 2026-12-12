"""What every platform collector provides, and the platform-agnostic data it returns.

Discovery and cleaning only use these types, so a new platform only needs a new `Collector`.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Protocol

from analyzer.ingestion.errors import IngestionError

MAX_TITLE = 120


@dataclass(frozen=True, slots=True)
class Account:
    id: str
    platform: str
    handle: str | None
    title: str
    followers: int | None
    post_count: int | None
    country: str | None  # ISO 3166-1 code, e.g. "RO"
    feed_id: str | None  # what the platform needs to list this account's posts


@dataclass(frozen=True, slots=True)
class Post:
    id: str  # id used in the output, e.g. "yt_LBFcZoNaRoI"
    native_id: str  # id on the platform, e.g. "LBFcZoNaRoI"
    platform: str
    account_id: (
        str  # who uploaded it; an artist's channel can also list videos of their VEVO channel
    )
    url: str
    title: str
    description: str
    published_at: datetime
    views: int | None
    likes: int | None
    comment_count: int | None  # None: hidden, or comments are turned off


@dataclass(frozen=True, slots=True)
class RawComment:
    id: str
    post_id: str
    platform: str
    text: str
    likes: int
    reply_count: int
    created_at: datetime
    # Only for hashing and spotting the artist's own comments. Kept out of repr so it can't reach a
    # log line.
    author_id: str | None = field(repr=False)


def short_title(caption: str | None) -> str:
    """A caption as a title: one line, not too long."""
    line = " ".join((caption or "").split())
    return line if len(line) <= MAX_TITLE else f"{line[: MAX_TITLE - 1]}…"


class CollectorError(Exception):
    """A platform request failed. `collected` holds the comments fetched before the failure."""

    code = "api_error"

    def __init__(self, message: str, *, reason: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.reason = reason
        self.retryable = retryable
        self.collected: list[RawComment] = []


class QuotaExceeded(CollectorError):
    """No more requests are possible in this run."""

    code = "quota_exceeded"


class CommentsDisabled(CollectorError):
    """This post doesn't accept comments."""

    code = "comments_disabled"


class Collector(Protocol):
    platform: str
    # How the data is read: the platform's own API, or a scraping service.
    via: Literal["api", "scraper"]
    # What the organizer reads when the account doesn't exist.
    not_found: str

    def resolve_accounts(self, handles: list[str]) -> list[Account]:
        """Look up accounts; the ones that don't exist are left out."""
        ...

    def list_posts(self, account: Account, limit: int) -> list[Post]:
        """The account's latest posts, newest first."""
        ...

    def search_posts(
        self, query: str, *, published_after: datetime | None = None, country: str | None = None
    ) -> list[Post]:
        """Posts by anyone that match the query, best match first. [] when there is no search."""
        ...

    def prepare(self, wanted: Sequence[tuple[Post, int]]) -> None:
        """Told which posts are read next and how many comments from each, never an empty list.

        A platform that can fetch them all at once does it here.
        """
        ...

    def fetch_comments(self, post: Post, budget: int) -> list[RawComment]:
        """Up to `budget` top-level comments, most relevant first."""
        ...

    def explain(self, error: CollectorError) -> IngestionError:
        """What the organizer reads when the platform gives us nothing."""
        ...
