from datetime import timedelta

import pytest

from analyzer.ingestion.scrapers.collecting.collectors.base import Post
from analyzer.ingestion.scrapers.collecting.collectors.youtube import parse_channel_ref
from analyzer.ingestion.scrapers.collecting.discovery import (
    allocate_budgets,
    match_artist,
    select_posts,
    song_titles,
)
from tests.scrapers.conftest import NOW

CHANNEL_ID = "UCmDmSSTt_4vMuPM1jk4zUtg"


def make_post(
    id: str = "v1",
    title: str = "",
    *,
    description: str = "",
    uploader: str = CHANNEL_ID,
    comments: int | None = 100,
    days_old: int = 30,
) -> Post:
    return Post(
        id=id,
        native_id=id,
        platform="youtube",
        account_id=uploader,
        url="",
        title=title,
        description=description,
        published_at=NOW - timedelta(days=days_old),
        views=1000,
        likes=1,
        comment_count=comments,
    )


# --- channel references


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("@antoniaofficial", ("forHandle", "@antoniaofficial")),
        ("  @antonia.official-1 ", ("forHandle", "@antonia.official-1")),
        ("youtube.com/@antoniaofficial", ("forHandle", "@antoniaofficial")),
        ("https://www.youtube.com/@antoniaofficial/videos?si=x", ("forHandle", "@antoniaofficial")),
        ("https://m.youtube.com/@%C8%99tefan", ("forHandle", "@ștefan")),
        (f"https://youtube.com/channel/{CHANNEL_ID}", ("id", CHANNEL_ID)),
        (CHANNEL_ID, ("id", CHANNEL_ID)),
        ("antoniaofficial", None),
        ("https://www.youtube.com/watch?v=LBFcZoNaRoI", None),
        ("https://evil.example/@antoniaofficial", None),
        ("https://notyoutube.com/@antoniaofficial", None),
        ("https://[youtube.com/@x", None),
        ("https://youtube.com/", None),
        ("", None),
    ],
)
def test_parse_channel_ref(raw: str, expected: tuple[str, str] | None) -> None:
    assert parse_channel_ref(raw) == expected


# --- which posts to read


def select(posts: list[Post], max_posts: int) -> list[str]:
    return [p.id for p in select_posts(posts, max_posts=max_posts, min_comments=20, now=NOW)]


def test_posts_without_enough_comments_are_left_out() -> None:
    posts = [
        make_post("ok", comments=20),
        make_post("few", comments=19),
        make_post("off", comments=None),
    ]
    assert select(posts, 5) == ["ok"]


def test_half_the_places_go_to_recent_posts() -> None:
    recent = [make_post(f"new{i}", comments=50 + i) for i in range(5)]
    old = [make_post(f"old{i}", comments=5000 + i, days_old=1500) for i in range(5)]
    assert select([*recent, *old], 4) == ["old4", "old3", "new4", "new3"]
    assert len(select([*recent[:1], *old], 4)) == 4  # free recent places go to the others


def test_selection_does_not_depend_on_input_order() -> None:
    posts = [make_post(f"v{i}") for i in range(10)]
    assert select(posts, 4) == select(posts[::-1], 4)


# --- is it really this artist?


def test_song_titles() -> None:
    titles = [
        "ANTONIA - Iubirea Mea | Videoclip Oficial",
        "ANTONIA - Vorbește Lumea (Live)",
        "BTS (방탄소년단) 'SWIM' Live Clip",
        "ANTONIA - Live",  # what we search for, not a song
        "ANTONIA - 2012",
        "Rawr 🐈‍⬛",
    ]
    songs = song_titles([make_post(title=title) for title in titles], "Antonia")
    assert songs == {"iubirea mea", "vorbeste lumea", "swim"}


def match(posts: list[Post], artist_name: str = "Antonia") -> dict[str, str]:
    handles = ["@antoniaofficial"]
    return dict(
        match_artist(posts, artist_name, artist_handles=handles, songs={"iubirea mea", "analog"})
    )


def test_a_post_matches_by_tag_or_song() -> None:
    posts = [
        make_post("song", "Antonia - Iubirea Mea (Live @ Kiss FM)", uploader="a"),
        make_post("diacritics", "ANTONIA „Iubirea mea” în concert", uploader="b"),
        make_post("tag", "ce se întâmplă când urcă @antoniaofficial pe scenă", uploader="c"),
        make_post("credits", "Antonia live", uploader="d", description="Follow @antoniaofficial"),
        make_post("another artist", "Iubirea mea - Someone Else", uploader="e"),
        make_post(
            "only the description", "Best of 2026", uploader="f", description="@antoniaofficial"
        ),
        make_post("part of a word", "Antoniana - Iubirea mea", uploader="g"),
    ]
    assert match(posts) == {"song": "song", "diacritics": "song", "tag": "tag", "credits": "tag"}


def test_an_uploader_with_one_proven_post_is_trusted() -> None:
    posts = [
        make_post("proof", "Antonia - Iubirea Mea (LIVE @ GALAXIA)", uploader="festival"),
        make_post("full set", "Antonia - LIVE @ GALAXIA (FULL)", uploader="festival"),
        make_post("someone else", "Delia - LIVE @ GALAXIA (FULL)", uploader="festival"),
    ]
    assert match(posts) == {"proof": "song", "full set": "uploader"}


def test_namesakes_are_refused_without_knowing_any_names() -> None:
    titles = [
        "AM ASTEPTAT-ANTONIA GRIGORE|concert Alba Iulia|",
        "Antonia aus Tirol - Hände hoch / Live mit Band",
        "Florin Salam - ANTONIA live NEW",  # a song called Antonia
        "Bebe De La Constanta-Fata mea Antonia |live cover 2025",  # somebody's daughter
        "Antonia, hai și tu pe scenă! #live #concert",  # somebody in the crowd
        "ANTONIA canta un medley | X Factor 2025 Live 2",
    ]
    assert match([make_post(title, title, uploader=title) for title in titles]) == {}


# --- budgets


def test_budgets_follow_the_square_root_of_the_comment_count() -> None:
    assert allocate_budgets([10000, 2500], 300) == [200, 100]


def test_budgets_stay_between_minimum_and_maximum_and_use_the_total() -> None:
    budgets = allocate_budgets([1_000_000, 400, 400, 25], 600)
    assert budgets == [300, 125, 125, 50]
    assert allocate_budgets([100] * 15, 1500) == [100] * 15
    assert allocate_budgets([500, 500], 1500) == [300, 300]


@pytest.mark.parametrize("total", [5, 15, 40, 300, 749, 750, 751, 1500, 9000])
def test_the_total_is_never_exceeded(total: int) -> None:
    budgets = allocate_budgets([20 * 3**i for i in range(15)], total)
    assert total * 0.95 - 15 <= sum(budgets) <= total or budgets == [300] * 15
    assert max(budgets) <= 300


def test_minimum_shrinks_when_the_total_cannot_cover_it() -> None:
    assert allocate_budgets([1000, 100, 25], 60) == [20, 20, 20]
    assert allocate_budgets([1000, 100, 25], 2) == [1, 1, 0]
    assert allocate_budgets([], 1500) == []
