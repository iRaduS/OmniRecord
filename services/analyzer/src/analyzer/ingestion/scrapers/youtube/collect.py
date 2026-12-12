"""The collection run: channel → videos → comments → fans."""

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

import httpx

from analyzer.ingestion.errors import IngestionError
from analyzer.ingestion.scrapers.settings import ScraperSettings
from analyzer.ingestion.scrapers.youtube import cleaning, discovery
from analyzer.ingestion.scrapers.youtube.collectors.base import (
    Account,
    Collector,
    CollectorError,
    CommentsDisabled,
    Post,
    QuotaExceeded,
    RawComment,
)
from analyzer.ingestion.scrapers.youtube.collectors.youtube import YouTubeCollector
from analyzer.ingestion.scrapers.youtube.quota import QuotaTracker
from analyzer.ingestion.scrapers.youtube.schema import (
    ChannelOut,
    Collected,
    DroppedCounts,
    Fan,
    MatchedBy,
    PostOut,
    Stats,
)

log = logging.getLogger(__name__)

LOW_DATA_COMMENTS = 200
# With YouTube down, every post would cost a full round of retries and timeouts. Stop early instead.
MAX_CONSECUTIVE_FAILURES = 3


def collect(
    request_id: str,
    artist_name: str,
    channel: str,
    settings: ScraperSettings,
    *,
    transport: httpx.BaseTransport | None = None,
    now: datetime | None = None,
) -> Collected:
    """Collect what one artist's fans write, cleaned and grouped by person.

    `channel` is a @handle, a channel URL or a UC... id. When a step fails, the rest is still
    returned, with `warnings`. Raises IngestionError when there is nothing to return. `transport`
    and `now` exist for tests.
    """
    quota = QuotaTracker()
    with httpx.Client(timeout=settings.youtube_timeout_s, transport=transport) as client:
        collector = YouTubeCollector(client, settings.youtube_api_key.get_secret_value(), quota)
        run = _Run(collector, artist_name, settings, now or datetime.now(UTC))
        run.execute(channel)
        return run.output(request_id, quota)


def to_ingestion_error(error: CollectorError) -> IngestionError:
    """What the organizer reads when YouTube gives us nothing."""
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
        "youtube_refused", f"YouTube refused the request ({error.reason}). Check YOUTUBE_API_KEY."
    )


@dataclass
class _Harvest:
    """The comments fetched so far, and how many each post gave."""

    counts: list[tuple[Post, int]] = field(default_factory=list)
    comments: list[RawComment] = field(default_factory=list)
    last_error: CollectorError | None = None


class _Run:
    """One run's progress. `output()` works at any point, so a failed step keeps what we have."""

    def __init__(
        self, collector: Collector, artist_name: str, settings: ScraperSettings, now: datetime
    ) -> None:
        self._collector = collector
        self._artist_name = artist_name
        self._settings = settings
        self._now = now
        self._started = time.monotonic()

        self._accounts: list[Account] = []
        self._own_posts: list[Post] = []  # everything scanned: song titles come from here
        self._latest_posts: list[Post] = []  # the newest of those: comments come from here
        self._matches: dict[str, MatchedBy] = {}  # concerts on other channels, by post id
        self._harvest = _Harvest()
        self._fans: list[Fan] = []
        self._dropped = DroppedCounts()
        self._warnings: list[str] = []
        self._incomplete = False

    def execute(self, channel: str) -> None:
        try:
            self._accounts = self._collector.resolve_accounts([channel])
            if not self._accounts:
                raise IngestionError(
                    "channel_not_found",
                    "No YouTube channel was found for this link. "
                    "Use the channel's own link, such as youtube.com/@artist.",
                )
            self._scan_posts()
        except CollectorError as error:
            raise to_ingestion_error(error) from error
        own = self._select(self._latest_posts, self._settings.youtube_max_videos)
        self._fetch_comments(own, self._settings.youtube_max_comments)
        if self._harvest.last_error and not self._harvest.comments:
            raise to_ingestion_error(self._harvest.last_error)

        out_of_quota = isinstance(self._harvest.last_error, QuotaExceeded)
        if self._settings.youtube_concert_searches and not out_of_quota:
            concerts = self._select(
                self._find_concerts(), self._settings.youtube_max_concert_videos
            )
            self._fetch_comments(concerts, self._settings.youtube_max_concert_comments)
        self._clean()

    def _scan_posts(self) -> None:
        for_comments = self._settings.youtube_uploads_scan
        for_songs = (
            self._settings.youtube_song_scan if self._settings.youtube_concert_searches else 0
        )
        for account in self._accounts:
            posts = self._collector.list_posts(account, max(for_comments, for_songs))
            self._own_posts += posts
            self._latest_posts += posts[:for_comments]
        log.info("videos listed: %d", len(self._own_posts))

    def _find_concerts(self) -> list[Post]:
        """Videos of the artist on other channels. A failed search doesn't stop the run."""
        country = next((account.country for account in self._accounts if account.country), None)
        found: dict[str, Post] = {}
        searches = discovery.CONCERT_SEARCHES[: self._settings.youtube_concert_searches]
        for template, only_recent in searches:
            try:
                posts = self._collector.search_posts(
                    template.format(artist=self._artist_name),
                    published_after=self._now - discovery.RECENT_WINDOW if only_recent else None,
                    country=country,
                )
            except CollectorError as exc:
                self._warn_incomplete(f"concert_search_failed: {exc.reason}")
                break
            found |= {post.id: post for post in posts}

        own = self._own_channel_ids()
        by_others = [post for post in found.values() if post.account_id not in own]
        self._matches = discovery.match_artist(
            by_others,
            self._artist_name,
            artist_handles=self._handles(),
            songs=discovery.song_titles(self._own_posts, self._artist_name),
        )
        concerts = [post for post in by_others if post.id in self._matches]
        log.info("concerts found: %d, out of %d results", len(concerts), len(by_others))
        return concerts

    def _select(self, posts: Sequence[Post], max_posts: int) -> list[Post]:
        selected = discovery.select_posts(
            posts,
            max_posts=max_posts,
            min_comments=self._settings.youtube_min_video_comments,
            now=self._now,
        )
        log.info("videos selected: %d", len(selected))
        return selected

    def _fetch_comments(self, posts: list[Post], max_comments: int) -> None:
        budgets = discovery.allocate_budgets(
            [post.comment_count or 0 for post in posts], max_comments
        )
        failures_in_a_row = 0
        for post, budget in zip(posts, budgets, strict=True):
            if budget == 0:
                continue
            error: CollectorError | None = None
            try:
                comments = self._collector.fetch_comments(post, budget)
            except CommentsDisabled:
                self._warnings.append(f"comments_disabled: {post.native_id}")
                continue
            except CollectorError as exc:
                error = self._harvest.last_error = exc
                comments = exc.collected

            if comments or not error:
                self._harvest.comments += comments
                self._harvest.counts.append((post, len(comments)))
            if isinstance(error, QuotaExceeded):
                self._warn_incomplete(error.code)
                break
            if error:
                self._warn_incomplete(f"comments_failed: {post.native_id} ({error.reason})")
            failures_in_a_row = failures_in_a_row + 1 if error else 0
            if failures_in_a_row == MAX_CONSECUTIVE_FAILURES:
                self._warn_incomplete("stopped_early: too many failed requests in a row")
                break
        log.info("comments fetched: %d", len(self._harvest.comments))

    def _clean(self) -> None:
        uploaders = {post.account_id for post, _ in self._harvest.counts}
        self._fans, self._dropped = cleaning.clean_comments(
            self._harvest.comments,
            excluded_authors=self._own_channel_ids() | uploaders,
            artist_handles=self._handles(),
            salt=self._settings.anon_salt.get_secret_value(),
        )
        if self._comment_count() < LOW_DATA_COMMENTS:
            self._warnings.append("low_data")
        log.info("fans: %d, with %d comments", len(self._fans), self._comment_count())

    def _own_channel_ids(self) -> set[str]:
        """The artist's channel, and any other whose videos it lists, such as their VEVO."""
        return {account.id for account in self._accounts} | {
            post.account_id for post in self._own_posts
        }

    def _handles(self) -> set[str]:
        return {account.handle for account in self._accounts if account.handle}

    def _comment_count(self) -> int:
        return sum(len(fan.comments) for fan in self._fans)

    def _warn_incomplete(self, warning: str) -> None:
        """A step failed: the output is partial at best."""
        self._incomplete = True
        self._warnings.append(warning)
        log.warning("step failed: %s", warning)

    def output(self, request_id: str, quota: QuotaTracker) -> Collected:
        return Collected(
            request_id=request_id,
            artist_name=self._artist_name,
            platform=self._collector.platform,
            status="partial" if self._incomplete else "done",
            generated_at=self._now.replace(microsecond=0),
            channels=[_to_channel_out(account) for account in self._accounts],
            posts=[self._to_post_out(post, count) for post, count in self._harvest.counts],
            fans=self._fans,
            stats=Stats(
                fans=len(self._fans),
                comments=self._comment_count(),
                dropped=self._dropped,
                videos_scanned=len(self._own_posts),
                concert_videos_found=len(self._matches),
                videos_used=len(self._harvest.counts),
                quota_units_used=quota.used,
                searches_used=quota.searches,
                duration_s=round(time.monotonic() - self._started, 1),
            ),
            warnings=self._warnings,
        )

    def _to_post_out(self, post: Post, comments_collected: int) -> PostOut:
        matched_by = self._matches.get(post.id)
        return PostOut(
            id=post.id,
            platform=post.platform,
            source="concert" if matched_by else "artist_channel",
            matched_by=matched_by,
            url=post.url,
            title=post.title,
            published_at=post.published_at,
            views=post.views,
            likes=post.likes,
            comment_count=post.comment_count,
            comments_collected=comments_collected,
        )


def _to_channel_out(account: Account) -> ChannelOut:
    return ChannelOut(
        channel_id=account.id,
        handle=account.handle,
        title=account.title,
        subscribers=account.followers,
        video_count=account.post_count,
    )
