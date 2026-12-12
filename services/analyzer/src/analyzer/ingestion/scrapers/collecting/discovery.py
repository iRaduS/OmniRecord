"""Decides which posts to read comments from, and how many. Pure functions, no I/O, any platform."""

import math
import re
import unicodedata
from collections.abc import Collection, Sequence
from datetime import datetime, timedelta

from analyzer.ingestion.scrapers.collecting.collectors.base import Post
from analyzer.ingestion.scrapers.collecting.schema import MatchedBy

RECENT_WINDOW = timedelta(days=730)  # 24 months
MIN_COMMENTS_PER_POST = 50
MAX_COMMENTS_PER_POST = 300

# What we type into the search box, most useful first. True: only the last 24 months, so that old
# hits don't crowd out today's audience.
CONCERT_SEARCHES = (
    ("{artist} live", True),
    ("{artist} live", False),
    ("{artist} concert", True),
    ("{artist} live festival", True),
    ("{artist} live session", False),
)
_SEARCH_WORDS = {word for template, _ in CONCERT_SEARCHES for word in template.split()}

_DASH = re.compile(r"\s[-–—]\s")
_QUOTED = re.compile(r"['‘’\"“”„«「『]([^'‘’\"“”„«»「」『』]+)['‘’\"“”»」』]")
_END_OF_SONG = re.compile(r"[|(\[#@]")
MIN_SONG_LENGTH = 4


def select_posts(
    posts: Sequence[Post], *, max_posts: int, min_comments: int, now: datetime
) -> list[Post]:
    """The posts people talk about most: half from the last 24 months, the rest from any time."""
    eligible = [p for p in posts if p.comment_count is not None and p.comment_count >= min_comments]
    eligible.sort(key=_most_discussed)
    recent = [p for p in eligible if p.published_at >= now - RECENT_WINDOW][
        : math.ceil(max_posts / 2)
    ]
    rest = [p for p in eligible if p not in recent][: max_posts - len(recent)]
    return sorted([*recent, *rest], key=_most_discussed)


def _most_discussed(post: Post) -> tuple[int, float, str]:
    """Sort key: comments, then newest, then id, so the order never depends on the API's."""
    return -(post.comment_count or 0), -post.published_at.timestamp(), post.id


def match_artist(
    posts: Sequence[Post],
    artist_name: str,
    *,
    artist_handles: Collection[str],
    songs: Collection[str],
) -> dict[str, MatchedBy]:
    """Which of these posts by other accounts are really about this artist, and how we know.

    A name in a title proves little, because other people have it too. So it has to come with a
    fact: the post tags the artist's own account, or names one of their songs. An uploader with one
    such post is then trusted for every post that names the artist. Works in any language.
    """
    name = fold(artist_name)
    handles = [fold(handle) for handle in artist_handles]
    matches: dict[str, MatchedBy] = {}
    for post in posts:
        title, description = fold(post.title), fold(post.description)
        is_named = _mentions(title, name)
        if any(_mentions(title, h) or (is_named and _mentions(description, h)) for h in handles):
            matches[post.id] = "tag"
        elif is_named and any(_mentions(title.replace(name, " ", 1), song) for song in songs):
            matches[post.id] = "song"

    trusted = {post.account_id for post in posts if post.id in matches}
    for post in posts:
        if (
            post.id not in matches
            and post.account_id in trusted
            and _mentions(fold(post.title), name)
        ):
            matches[post.id] = "uploader"
    return matches


def song_titles(posts: Sequence[Post], artist_name: str) -> set[str]:
    """Song names from the artist's own titles: what follows a dash, or stands in quotes.

    "ARTIST - Song Name | Official Video" and "ARTIST 'Song Name' Live" both give "song name".
    """
    too_common = _SEARCH_WORDS | set(
        fold(artist_name).split()
    )  # "ARTIST - Live" isn't a song called Live
    songs = set()
    for post in posts:
        title = fold(post.title)
        candidates = _QUOTED.findall(title)
        after_dash = _DASH.split(title, maxsplit=1)[1:]
        candidates += [_END_OF_SONG.split(text)[0] for text in after_dash]
        for song in (candidate.strip() for candidate in candidates):
            has_letters = any(char.isalpha() for char in song)
            if len(song) >= MIN_SONG_LENGTH and has_letters and not set(song.split()) <= too_common:
                songs.add(song)
    return songs


def fold(text: str) -> str:
    """Lowercase without accents, because titles are often typed without them."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return " ".join("".join(c for c in decomposed if not unicodedata.combining(c)).split())


def _mentions(text: str, phrase: str) -> bool:
    """Is the phrase in the text as whole words?"""
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text) is not None


def allocate_budgets(
    comment_counts: Sequence[int],
    max_total: int,
    minimum: int = MIN_COMMENTS_PER_POST,
    maximum: int = MAX_COMMENTS_PER_POST,
) -> list[int]:
    """Split `max_total` in proportion to sqrt(comment_count), between `minimum` and `maximum` each.

    The total always wins: when it can't cover every minimum, the minimum shrinks evenly.
    """
    count = len(comment_counts)
    if count == 0:
        return []
    if max_total <= count:
        return [1] * max_total + [0] * (count - max_total)
    floor = min(minimum, max_total // count)
    weights = [math.sqrt(max(c, 1)) for c in comment_counts]

    def shares(scale: float) -> list[float]:
        return [min(max(scale * w, floor), maximum) for w in weights]

    # Clamping one share changes what is left for the others, so search for the scale that uses up
    # the total.
    low, high = 0.0, maximum / min(weights)
    for _ in range(60):
        middle = (low + high) / 2
        if sum(shares(middle)) > max_total:
            high = middle
        else:
            low = middle
    return [int(share + 1e-6) for share in shares(low)]  # 99.9999999 is 100
