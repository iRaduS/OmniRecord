"""TikTok through a scraping service, with a fake Apify and invented comments."""

import logging

import httpx
import pytest

from analyzer.ingestion.errors import IngestionError
from analyzer.ingestion.scrapers.collecting import Collected, collect
from analyzer.ingestion.scrapers.collecting.collectors.tiktok import hide_tagged_people
from analyzer.ingestion.scrapers.settings import ScraperSettings
from tests.scrapers.conftest import NOW, FakeApify, make_settings

LINK = "https://www.tiktok.com/@antonia"


def settings(**values) -> ScraperSettings:
    return make_settings(**{"tiktok_source": "apify", "apify_token": "apify-token", **values})


def run(apify: FakeApify, link: str = LINK, **values) -> Collected:
    return collect(
        "abc123", "Antonia", "tiktok", link, settings(**values), transport=apify, now=NOW
    )


def failure(apify: FakeApify, link: str = LINK, **values) -> IngestionError:
    with pytest.raises(IngestionError) as caught:
        run(apify, link, **values)
    return caught.value


def texts(output: Collected) -> list[str]:
    return [comment.text for fan in output.fans for comment in fan.comments]


def test_full_run(apify: FakeApify) -> None:
    output = run(apify)
    assert (output.platform, output.via, output.status) == ("tiktok", "scraper", "done")
    assert [(c.handle, c.subscribers) for c in output.channels] == [("@antonia", 300000)]
    # The most discussed first. The repost belongs to somebody else.
    assert [(p.id, p.title) for p in output.posts] == [
        ("tt_902", "Clip 2 from the show"),
        ("tt_901", "Clip 1 from the show"),
    ]
    assert {post.source for post in output.posts} == {"artist_channel"}
    assert output.stats.fans == 13  # 12 people on both videos, and the one who tagged a friend
    assert output.stats.dropped.artist_own == 2
    assert "a reply" not in texts(output)
    assert (output.stats.quota_units_used, output.stats.searches_used) == (0, 0)


def test_one_run_reads_all_videos_within_the_limits(apify: FakeApify) -> None:
    run(apify, tiktok_max_comments=8, apify_max_usd_per_run=0.2)
    assert [name for name, _, _ in apify.tasks] == [
        "clockworks~tiktok-profile-scraper",
        "clockworks~tiktok-comments-scraper",
    ]
    _, task, limits = apify.tasks[1]
    assert (len(task["postURLs"]), task["commentsPerPost"]) == (2, 4)
    assert task["maxRepliesPerComment"] == 0
    assert all(params["maxTotalChargeUsd"] == "0.2" for _, _, params in apify.tasks)
    assert "timeout" in limits


def test_nothing_is_left_on_apify(apify: FakeApify) -> None:
    run(apify)
    expected = [
        f"{kind}{n}"
        for n in (1, 2)
        for kind in ("datasets/data", "key-value-stores/store", "request-queues/queue")
    ]
    assert apify.deleted == expected


def test_data_is_also_deleted_when_a_run_fails(apify: FakeApify) -> None:
    apify.status = "FAILED"
    error = failure(apify)
    assert (error.code, error.retryable) == ("tiktok_unavailable", True)
    assert "datasets/data1" in apify.deleted


def test_no_personal_data_in_the_output(apify: FakeApify, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    published = run(apify).model_dump_json() + "".join(str(vars(r)) for r in caplog.records)
    for leak in ("fan-name", "UCfan", "face.jpg", "Jane", "Doe", "apify-token", "test-salt"):
        assert leak not in published
    assert "@user we have to go" in published


def test_tagged_friends_are_hidden_with_their_whole_name() -> None:
    names = ["@Ana", "@Ana Maria Pop", "the concert"]
    text = "@Ana Maria Pop and @Ana, the concert!"
    assert hide_tagged_people(text, names) == "@user and @user, the concert!"


@pytest.mark.parametrize(
    "link", [LINK, f"{LINK}/", "@antonia", "antonia", "https://tiktok.com/@Antonia?lang=en"]
)
def test_links_people_paste(link: str, apify: FakeApify) -> None:
    if "Antonia" in link:  # handles are the same in any case, but the fake isn't
        apify._videos = lambda task: FakeApify._videos(apify, {"profiles": ["antonia"]})
    assert run(apify, link).channels


@pytest.mark.parametrize("link", ["https://www.tiktok.com/@nobody", "https://example.com/x/y"])
def test_unknown_account(link: str, apify: FakeApify) -> None:
    error = failure(apify, link)
    assert (error.code, error.retryable) == ("channel_not_found", False)
    assert "TikTok" in error.message


@pytest.mark.parametrize(
    ("status", "kind", "code"),
    [
        (401, "user-or-token-not-found", "tiktok_refused"),
        (402, "not-enough-usage-to-run-paid-actor", "scraper_credit_used"),
        (403, "monthly-usage-hard-limit-exceeded", "scraper_credit_used"),
    ],
)
def test_apify_refuses(status: int, kind: str, code: str, apify: FakeApify) -> None:
    answer = httpx.Response(status, json={"error": {"type": kind, "message": "no"}})
    apify.failures["clockworks~tiktok-profile-scraper"] = answer
    error = failure(apify)
    assert (error.code, error.retryable) == (code, False)


def test_a_paid_run_is_never_started_twice(apify: FakeApify, sleeps: list[float]) -> None:
    apify.failures["clockworks~tiktok-comments-scraper"] = httpx.Response(503)
    assert failure(apify).code == "tiktok_unavailable"
    assert (len(apify.tasks), sleeps) == (1, [])  # only the list of videos


def test_the_token_is_needed(apify: FakeApify) -> None:
    error = failure(apify, apify_token=None)
    assert (error.code, "APIFY_TOKEN" in error.message) == ("not_configured", True)
