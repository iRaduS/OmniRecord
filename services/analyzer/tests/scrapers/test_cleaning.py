import hashlib
import hmac
from datetime import timedelta

import pytest

from analyzer.ingestion.scrapers.collecting.cleaning import (
    clean_comments,
    hash_author,
    is_spam,
    keep_most_liked,
    mask_personal_data,
    normalize,
)
from analyzer.ingestion.scrapers.collecting.collectors.base import RawComment
from analyzer.ingestion.scrapers.collecting.schema import DroppedCounts, Fan
from tests.scrapers.conftest import NOW

ARTIST_ID = "UCartist"


def make_comment(
    id: str,
    text: str,
    *,
    likes: int = 0,
    author_id: str | None = "UCfan",
    post_id: str = "yt_v1",
    age: int = 0,
) -> RawComment:
    return RawComment(
        id=id,
        post_id=post_id,
        platform="youtube",
        text=text,
        likes=likes,
        reply_count=0,
        created_at=NOW - timedelta(days=age),
        author_id=author_id,
    )


def clean(*comments: RawComment) -> tuple[list[Fan], DroppedCounts]:
    return clean_comments(
        comments,
        excluded_authors={ARTIST_ID},
        artist_handles={"@antoniaofficial"},
        salt="salt",
    )


# --- spam


@pytest.mark.parametrize(
    "text",
    [
        "look https://example.com",
        "look WWW.example.org",
        "example.com/free",
        "join t.me/channel",
        "+40 744 123 456",
        "suna 0744123456",
        "0744.123.456",
        "06 12 34 56 78",
        "(555) 123-4567",
    ],
)
def test_spam(text: str) -> None:
    assert is_spam(text, likes=0)


@pytest.mark.parametrize(
    "text",
    [
        "Cea mai bună piesă din 2024",
        "I love it.me too",  # contains "t.me"
        "Wooowwwww. Top top top",  # contains "www."
        "0:45 and 2:13 are the best parts",
        "06.09.2024 13:00, I was there",
        "from 2019 2020 2021 to now",
        "100 000 000 views soon",
        "1000000000 views",
        "Îmi place foarte mult " + "❤" * 40,  # real fans, not bots
        "SUPERRRRRRRRRRRRRRRRR",
    ],
)
def test_not_spam(text: str) -> None:
    assert not is_spam(text, likes=0)


def test_only_links_are_forgiven_when_the_comment_is_popular() -> None:
    assert is_spam("https://example.com", likes=49)
    assert not is_spam("https://example.com", likes=50)
    assert is_spam("call 0744123456", likes=5000)


# --- duplicates


def test_the_most_liked_copy_is_kept() -> None:
    comments = [
        make_comment("a", "Super  piesa", likes=1),
        make_comment("b", "super piesa", likes=9),
        make_comment("c", "SUPER PIESA", likes=9, age=3),
    ]
    assert [c.id for c in keep_most_liked(comments, key=lambda c: normalize(c.text))] == [
        "c"
    ]  # older of the tie


# --- anonymizing


def test_emails_links_and_mentions_are_masked() -> None:
    text = "@john.doe-1 write to fan@mail.com or https://youtube.com/@jane, love @AntoniaOfficial"
    assert mask_personal_data(text, keep_handles=["@antoniaofficial"]) == (
        "@user write to [email] or [link] love @AntoniaOfficial"
    )
    assert mask_personal_data("Live @ Arena, 10/10") == "Live @ Arena, 10/10"


def test_hash_author() -> None:
    expected = hmac.new(b"salt", b"UCfan", hashlib.sha256).hexdigest()[:12]
    assert hash_author("UCfan", "salt") == expected
    assert hash_author("UCfan", "other salt") != expected


def test_author_id_is_not_in_the_repr() -> None:
    assert "UCfan" not in repr(make_comment("a", "hi"))


# --- everything together


def test_clean_comments_counts_what_it_drops() -> None:
    fans, dropped = clean(
        make_comment("own", "Vă mulțumesc!", author_id=ARTIST_ID),
        make_comment("empty", " \n "),
        make_comment("a", "  This song is amazing  ", likes=3),
        make_comment("a", "This song is amazing", likes=3),  # same id, seen on two pages
        make_comment(
            "b", "this song is AMAZING", likes=1, post_id="yt_v2"
        ),  # repeated on another post
        make_comment("spam", "see https://example.com"),
    )
    assert dropped == DroppedCounts(artist_own=1, empty=1, duplicates=2, spam=1)
    [fan] = fans
    assert fan.author_hash == hash_author("UCfan", "salt")
    assert [(c.id, c.text) for c in fan.comments] == [("a", "This song is amazing")]


def test_two_people_writing_the_same_are_two_fans() -> None:
    fans, dropped = clean(
        make_comment("1", "I love you", author_id="UCana"),
        make_comment("2", "i love you", author_id="UCdan"),
    )
    assert (len(fans), dropped.duplicates) == (2, 0)


def test_comments_are_grouped_by_person() -> None:
    fans, _ = clean(
        make_comment("1", "first", author_id="UCana", post_id="yt_a", age=5),
        make_comment("2", "only one", author_id="UCdan", post_id="yt_a", age=3),
        make_comment("3", "second, on another video", author_id="UCana", post_id="yt_b", age=1),
        make_comment("4", "no author id", author_id=None),
        make_comment("5", "no author id either", author_id=None),
    )
    assert [c.id for c in fans[0].comments] == [
        "1",
        "3",
    ]  # the most talkative first, in order of writing
    assert len(fans) == 4  # people we can't tell apart are not merged
    assert [fan.author_hash for fan in fans[2:]] == [None, None]
