import logging

import httpx
import pytest

from analyzer.ingestion.errors import IngestionError
from analyzer.ingestion.scrapers.collecting import Collected, collect
from analyzer.ingestion.scrapers.settings import ScraperSettings
from tests.scrapers.conftest import API_KEY, NOW, FakeYouTube, fixture


@pytest.fixture
def settings(scraper_settings: ScraperSettings) -> ScraperSettings:
    return scraper_settings


def run(
    settings: ScraperSettings, youtube: FakeYouTube, channel: str = "@antoniaofficial"
) -> Collected:
    return collect("abc123", "Antonia", "youtube", channel, settings, transport=youtube, now=NOW)


def failure(settings: ScraperSettings, youtube: FakeYouTube, channel: str = "@antoniaofficial"):
    with pytest.raises(IngestionError) as caught:
        run(settings, youtube, channel)
    return caught.value


# --- a full run


def texts(output: Collected) -> list[str]:
    return [comment.text for fan in output.fans for comment in fan.comments]


def test_full_run(settings: ScraperSettings, youtube: FakeYouTube) -> None:
    output = run(settings, youtube)

    assert output.status == "done"
    assert output.warnings == ["comments_disabled: vid_closed1", "low_data"]
    assert [(c.handle, c.subscribers) for c in output.channels] == [("@antoniaofficial", 500000)]
    assert [(p.id, p.source, p.matched_by, p.comments_collected) for p in output.posts] == [
        ("yt_LBFcZoNaRoI", "artist_channel", None, 13),
        ("yt_vid_nohate1", "artist_channel", None, 2),
        ("yt_vid_teaser1", "artist_channel", None, 0),
        ("yt_vid_matame1", "artist_channel", None, 3),
        ("yt_vid_saga001", "artist_channel", None, 3),
        ("yt_vid_short01", "artist_channel", None, 2),
        # Found by search. The artist's own video and the namesake's concert are left out.
        ("yt_vid_duet001", "concert", "uploader", 2),
        ("yt_vid_radio01", "concert", "song", 4),
        ("yt_vid_fest001", "concert", "song", 2),
    ]
    stats = output.stats
    assert (stats.videos_scanned, stats.concert_videos_found, stats.videos_used) == (9, 3, 9)
    assert stats.dropped.model_dump() == {"artist_own": 2, "duplicates": 1, "spam": 2, "empty": 1}
    assert stats.comments == len(texts(output))
    assert stats.fans == len(output.fans) == stats.comments - 1  # one person wrote twice
    # 1 channels + 2 playlistItems + 1 videos + 8 commentThreads (two pages for one video), then
    # for the concerts 2 searches with 1 videos each + 3 commentThreads
    assert (stats.quota_units_used, stats.searches_used) == (12 + 2 + 3, 2)
    assert len(youtube.requests) == 12 + 4 + 3


def test_one_person_on_two_channels_is_one_fan(
    settings: ScraperSettings, youtube: FakeYouTube
) -> None:
    fan = run(settings, youtube).fans[0]
    assert [(c.post_id, c.text) for c in fan.comments] == [
        ("yt_LBFcZoNaRoI", "This song is stuck in my head all day"),
        ("yt_vid_duet001", "This duet is even better than her last song"),
    ]


def test_videos_from_the_artists_second_channel_count_as_their_own(
    settings: ScraperSettings, youtube: FakeYouTube
) -> None:
    def on_vevo(resource: str, query: httpx.QueryParams) -> httpx.Response | None:
        if resource != "videos":
            return None
        data = fixture("videos")
        data["items"] = [item for item in data["items"] if item["id"] in query["id"].split(",")]
        for item in data["items"]:
            if item["id"] in ("vid_matame1", "vid_saga001"):
                item["snippet"]["channelId"] = "UCvevo"
        return httpx.Response(200, json=data)

    youtube.overrides.append(on_vevo)
    output = run(settings, youtube)
    # The search finds vid_matame1 too, but it was already read.
    assert [p.source for p in output.posts if p.id == "yt_vid_matame1"] == ["artist_channel"]


def test_concert_searches_ask_for_recent_videos_first(
    settings: ScraperSettings, youtube: FakeYouTube
) -> None:
    run(settings, youtube)
    searches = [r.url.params for r in youtube.requests if r.url.path.endswith("/search")]
    assert [s["q"] for s in searches[:2]] == ["Antonia live", "Antonia live"]
    assert [s.get("publishedAfter") for s in searches[:2]] == ["2024-12-12T13:00:00Z", None]
    assert {s["regionCode"] for s in searches} == {"RO"}


def test_a_failed_search_keeps_everything_else(
    settings: ScraperSettings, youtube: FakeYouTube
) -> None:
    youtube.fail("search", 403, "error_quota_exceeded")
    output = run(settings, youtube)
    assert output.status == "partial"
    assert "concert_search_failed: quotaExceeded" in output.warnings
    assert output.fans


def test_no_personal_data_in_the_output(settings: ScraperSettings, youtube: FakeYouTube) -> None:
    output = run(settings, youtube)
    text = output.model_dump_json()
    for leak in (
        "fan-name",
        "UCfan",
        "ggpht",
        "example.com",
        settings.anon_salt.get_secret_value(),
        API_KEY,
    ):
        assert leak not in text
    assert "@user totally agree with you, @antoniaofficial is the best" in text
    assert "lyrics page for this one: [link]" in text
    assert "Îmi place foarte mult " + "❤" * 24 in texts(output)


def test_same_responses_give_the_same_output(
    settings: ScraperSettings, youtube: FakeYouTube
) -> None:
    first, second = (run(settings, youtube) for _ in range(2))
    for output in (first, second):
        output.stats.duration_s = 0
    assert first == second


# --- when something goes wrong


def test_quota_runs_out_midway(settings: ScraperSettings, youtube: FakeYouTube) -> None:
    youtube.fail(
        "commentThreads", 403, "error_quota_exceeded", videoId="LBFcZoNaRoI", pageToken="CP2"
    )
    output = run(settings, youtube)
    assert output.status == "partial"
    assert output.warnings == ["quota_exceeded", "low_data"]
    # The first page of the interrupted video is kept, and nothing is requested after it.
    assert [(p.id, p.comments_collected) for p in output.posts] == [("yt_LBFcZoNaRoI", 7)]
    assert youtube.requests[-1].url.params["pageToken"] == "CP2"


def test_server_errors_are_retried_then_skipped(
    settings: ScraperSettings, youtube: FakeYouTube, sleeps: list[float]
) -> None:
    youtube.fail("commentThreads", 503, videoId="vid_matame1")
    output = run(settings, youtube)
    assert sleeps == [1, 2, 4]
    assert output.status == "partial"
    assert "comments_failed: vid_matame1 (http_503)" in output.warnings
    assert "yt_vid_matame1" not in [p.id for p in output.posts]
    assert output.fans


def test_a_timeout_that_recovers_leaves_no_trace(
    settings: ScraperSettings, youtube: FakeYouTube, sleeps: list[float]
) -> None:
    attempts: list[str] = []

    def slow_once(resource: str, query: httpx.QueryParams) -> httpx.Response | None:
        if resource == "channels" and not attempts:
            attempts.append(resource)
            raise httpx.ReadTimeout("slow")
        return None

    youtube.overrides.append(slow_once)
    output = run(settings, youtube)
    assert (output.status, sleeps) == ("done", [1])
    assert output.stats.quota_units_used == 18  # one more than usual: the failed attempt counts too


def test_logs_have_no_secrets_or_author_ids(
    settings: ScraperSettings, youtube: FakeYouTube, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    run(settings, youtube)
    logged = "\n".join(str(vars(record)) for record in caplog.records)
    assert "comments fetched" in logged
    for leak in (API_KEY, "UCfan", "fan-name", settings.anon_salt.get_secret_value()):
        assert leak not in logged


def test_concert_search_can_be_turned_off(settings: ScraperSettings, youtube: FakeYouTube) -> None:
    output = run(settings.model_copy(update={"youtube_concert_searches": 0}), youtube)
    assert (output.status, output.stats.searches_used) == ("done", 0)
    assert {post.source for post in output.posts} == {"artist_channel"}


def test_limits_come_from_the_settings(settings: ScraperSettings, youtube: FakeYouTube) -> None:
    limits = {"youtube_max_videos": 2, "youtube_max_comments": 4, "youtube_concert_searches": 0}
    output = run(settings.model_copy(update=limits), youtube)
    assert len(output.posts) == 2
    assert sum(p.comments_collected for p in output.posts) <= 4


def test_no_video_has_enough_comments(settings: ScraperSettings, youtube: FakeYouTube) -> None:
    strict = settings.model_copy(update={"youtube_min_video_comments": 10**9})
    output = run(strict, youtube)
    assert (output.status, output.posts, output.fans) == ("done", [], [])


# --- what the organizer is told when nothing comes back


@pytest.mark.parametrize("channel", ["@nobody", "not a channel", "https://example.com/@artist"])
def test_unknown_channel(channel: str, settings: ScraperSettings, youtube: FakeYouTube) -> None:
    error = failure(settings, youtube, channel)
    assert (error.code, error.retryable) == ("channel_not_found", False)


@pytest.mark.parametrize("resource", ["channels", "playlistItems", "commentThreads"])
def test_quota_gone_before_any_comment(
    resource: str, settings: ScraperSettings, youtube: FakeYouTube
) -> None:
    youtube.overrides.clear()
    youtube.fail(resource, 403, "error_quota_exceeded")
    error = failure(settings, youtube)
    assert (error.code, error.retryable) == ("quota_exceeded", False)  # it won't pass in minutes


def test_invalid_key(settings: ScraperSettings, youtube: FakeYouTube) -> None:
    youtube.fail("channels", 400, "error_invalid_key")
    error = failure(settings, youtube)
    assert (error.code, error.retryable) == ("youtube_refused", False)
    assert "YOUTUBE_API_KEY" in error.message and API_KEY not in error.message
    assert len(youtube.requests) == 1  # not worth retrying


def test_an_outage_stops_the_run_early_and_is_retried(
    settings: ScraperSettings, youtube: FakeYouTube, sleeps: list[float]
) -> None:
    youtube.overrides.clear()
    youtube.fail("commentThreads", 500)
    error = failure(settings, youtube)
    assert (error.code, error.retryable) == ("youtube_unavailable", True)
    assert len(sleeps) == 9  # 3 videos x 3 retries, not all 7 videos
