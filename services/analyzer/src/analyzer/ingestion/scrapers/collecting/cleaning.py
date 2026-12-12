"""Turns raw comments into fans: clean, anonymous, grouped by person. Pure, for any platform."""

import hashlib
import hmac
import re
from collections.abc import Callable, Collection, Hashable, Iterable

from analyzer.ingestion.scrapers.collecting.collectors.base import RawComment
from analyzer.ingestion.scrapers.collecting.schema import Comment, DroppedCounts, Fan

LINK_LIKES_EXCEPTION = 50

_LINK_MARKER = re.compile(r"http|\bwww\.|\.com/|\bt\.me\b")
_PHONE = re.compile(
    r"(?<!\w)\+\d(?:[\s().-]?\d){8,14}(?!\d)"  # +40 744 123 456
    r"|(?<!\d)0\d{2,3}[\s.-]?\d{3}[\s.-]?\d{3,4}(?!\d)"  # 0744 123 456
    r"|(?<!\d)0\d(?:[\s.-]\d{2}){4}(?!\d)"  # 06 12 34 56 78
    r"|(?<!\d)\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)"  # (555) 123-4567
)

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_LINK = re.compile(r"(?:https?://|www\.)\S+|\b(?:[\w-]+\.)+[a-z]{2,}/\S*", re.IGNORECASE)
_MENTION = re.compile(r"(?<!\w)@\w(?:[\w.·-]{0,28}\w)?")


def clean_comments(
    comments: Iterable[RawComment],
    *,
    excluded_authors: Collection[str],
    artist_handles: Collection[str],
    salt: str,
) -> tuple[list[Fan], DroppedCounts]:
    """Filter and anonymize the comments and group them by person; also says what was dropped.

    `excluded_authors` are the artist and whoever uploaded the videos: not fans.
    """
    fetched = list(comments)
    from_fans = [c for c in fetched if c.author_id not in excluded_authors]
    with_text = [c for c in from_fans if c.text.strip()]
    unique = keep_most_liked(with_text, key=lambda c: c.id)
    # Only per person: two people who both write "I love you" are two fans.
    unique = keep_most_liked(unique, key=lambda c: (c.author_id or c.id, normalize(c.text)))
    kept = [c for c in unique if not is_spam(c.text, c.likes)]

    dropped = DroppedCounts(
        artist_own=len(fetched) - len(from_fans),
        empty=len(from_fans) - len(with_text),
        duplicates=len(with_text) - len(unique),
        spam=len(unique) - len(kept),
    )
    by_person: dict[str, list[RawComment]] = {}
    for comment in sorted(kept, key=lambda c: (c.created_at, c.id)):
        by_person.setdefault(comment.author_id or comment.id, []).append(comment)

    fans = []
    for theirs in by_person.values():
        author_id = theirs[0].author_id
        texts = [mask_personal_data(c.text.strip(), artist_handles) for c in theirs]
        fans.append(
            Fan(
                author_hash=hash_author(author_id, salt) if author_id else None,
                comments=[_to_comment(c, text) for c, text in zip(theirs, texts, strict=True)],
            )
        )
    fans.sort(key=lambda fan: (-len(fan.comments), fan.author_hash or "~", fan.comments[0].id))
    return fans, dropped


def _to_comment(comment: RawComment, text: str) -> Comment:
    return Comment(
        id=comment.id,
        post_id=comment.post_id,
        text=text,
        likes=comment.likes,
        reply_count=comment.reply_count,
        created_at=comment.created_at,
    )


def normalize(text: str) -> str:
    """Lowercase with collapsed whitespace."""
    return " ".join(text.lower().split())


def keep_most_liked(
    comments: Iterable[RawComment], key: Callable[[RawComment], Hashable]
) -> list[RawComment]:
    """One comment per key: the most liked, or the oldest of equally liked ones."""
    best: dict[Hashable, RawComment] = {}
    for comment in sorted(comments, key=lambda c: (-c.likes, c.created_at, c.id)):
        best.setdefault(key(comment), comment)
    return list(best.values())


def is_spam(text: str, likes: int) -> bool:
    """Links and phone numbers: things we can tell by their format, in any language."""
    plain = normalize(text)
    has_link = _LINK_MARKER.search(plain) is not None and likes < LINK_LIKES_EXCEPTION
    return has_link or _PHONE.search(plain) is not None


def mask_personal_data(text: str, keep_handles: Collection[str] = ()) -> str:
    """Hide emails, links and @mentions of other users. The artist's own handles stay."""
    keep = {handle.lower() for handle in keep_handles}

    def mask_mention(match: re.Match[str]) -> str:
        return match.group() if match.group().lower() in keep else "@user"

    text = _EMAIL.sub("[email]", text)
    text = _LINK.sub("[link]", text)
    return _MENTION.sub(mask_mention, text)


def hash_author(author_id: str, salt: str) -> str:
    return hmac.new(salt.encode(), author_id.encode(), hashlib.sha256).hexdigest()[:12]
