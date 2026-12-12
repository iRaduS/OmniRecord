"""The whole function the app calls: YouTube and the AI are fake, the rest is real."""

import json
import logging
from typing import Any
from uuid import UUID

import pytest

from analyzer.ingestion import IngestionError, IngestionRequest, RawStore, ingest
from analyzer.ingestion.models import IngestionFailed, IngestionReady
from analyzer.ingestion.scrapers import pipeline
from analyzer.ingestion.scrapers.audience.backends import BackendError
from analyzer.ingestion.scrapers.collecting import collect
from analyzer.storage import LocalStorage
from tests.scrapers.conftest import NOW, FakeApify, FakeInternet, FakeYouTube, make_settings
from tests.scrapers.test_review import FakeBackend, entry

REQUEST_ID = UUID("a6c2b1de-1f0e-4c3b-9a2d-5e6f7a8b9c0d")


def make_request(**handles: str) -> IngestionRequest:
    return IngestionRequest(
        request_id=REQUEST_ID,
        event={"id": REQUEST_ID, "title": "Live at Arena"},
        artist={"name": "Antonia", "handles": handles or {"youtube": "@antoniaofficial"}},
        persona_count=5,
        language="en",
    )


class Mixed(FakeBackend):
    """Gives the people of a call different types, so there are several groups."""

    TYPES = ("devotee", "voice_lover", "devotee", "casual_listener", "critic", "hype_seeker")

    def ask(self, instructions: str, data: str, schema: dict[str, Any]) -> Any:
        people = json.loads(data)
        if isinstance(people, list) and not self.replies:
            answers = [entry(n, (self.TYPES[n % 6], 1)) for n in range(1, len(people) + 1)]
            self.replies.append({"people": answers})
        return super().ask(instructions, data, schema)


class App:
    """The host with a fake outside world. `run()` is one attempt of the same job."""

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, youtube: FakeYouTube, apify: FakeApify, storage
    ) -> None:
        self.youtube, self.apify, self.storage = youtube, apify, storage
        self.backend: FakeBackend = Mixed()
        self.settings = make_settings()
        internet = FakeInternet(youtube, apify)
        monkeypatch.setattr(pipeline, "load_settings", lambda: self.settings)
        monkeypatch.setattr(pipeline, "create_backend", lambda settings: self.backend)
        monkeypatch.setattr(
            pipeline, "collect", lambda *args: collect(*args, transport=internet, now=NOW)
        )

    def turn_on_tiktok(self) -> None:
        self.settings = make_settings(tiktok_source="apify", apify_token="apify-token")

    def run(self, request: IngestionRequest | None = None) -> IngestionReady | IngestionFailed:
        return ingest(request or make_request(), RawStore(self.storage, REQUEST_ID), "scrapers")


BOTH = {"youtube": "@antoniaofficial", "tiktok": "@antonia"}


@pytest.fixture
def app(
    monkeypatch: pytest.MonkeyPatch,
    youtube: FakeYouTube,
    apify: FakeApify,
    storage: LocalStorage,
) -> App:
    return App(monkeypatch, youtube, apify, storage)


def test_the_button_gives_persona_cards(app: App) -> None:
    result = app.run()
    assert isinstance(result, IngestionReady)
    assert [p.key for p in result.personas] == ["bond", "craft", "energy"]  # no card for nobody
    assert sum(p.weight for p in result.personas) == pytest.approx(1, abs=0.001)

    card = result.personas[0]
    assert (card.name, card.tagline, card.platforms) == ("Loyal Fan", "people", ["youtube"])
    assert card.hooks_that_work == ["close shots"]
    assert card.scroll_away_triggers == ["bad sound"]
    assert card.share_triggers == ["a big chorus"]
    assert card.voice_samples == ["an invented line"]
    assert card.evidence and card.evidence[0].endswith(
        "fans who said why they are here. Types: Devotee"
    )
    assert (card.age_range, card.attention_span_seconds) == (None, None)  # comments don't show it


def test_the_fan_base_facts(app: App) -> None:
    result = app.run()
    assert isinstance(result, IngestionReady)
    facts = result.fanbase
    assert (facts.artist, facts.followers) == ("Antonia", {"youtube": 500000})
    assert facts.notes == "a summary"
    audience = facts.audience
    assert audience and audience.people_found == audience.people_read
    parts = (audience.fans, audience.just_like_the_song, audience.critics, audience.unclear)
    assert sum(parts) == audience.people_read
    assert facts.top_content and len(facts.top_content) == 5
    views = [video.views or 0 for video in facts.top_content]
    assert views == sorted(views, reverse=True)
    assert "vid_fest001" not in result.model_dump_json()  # a fan's upload


def test_what_fans_wrote_stays_in_the_raw_data(app: App, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    result = app.run()
    assert isinstance(result, IngestionReady)
    assert result.raw_keys == [
        f"ingestion/{REQUEST_ID}/raw/{name}"
        for name in ("youtube/collected.json", "audience/reviews.json", "audience/profile.json")
    ]
    collected = json.loads(app.storage.get_bytes(result.raw_keys[0]))
    comments = [c["text"] for fan in collected["fans"] for c in fan["comments"]]
    published = result.model_dump_json() + caplog.text
    for key in result.raw_keys[1:]:
        published += app.storage.get_bytes(key).decode()
    assert len(comments) > 20
    assert not [text for text in comments if len(text.split()) > 3 and text in published]


def test_a_retry_never_pays_twice(app: App) -> None:
    class SilentOnce(Mixed):
        def describe(self, request: dict[str, Any]) -> dict[str, Any]:
            raise BackendError("no answer")

    app.backend = SilentOnce()
    with pytest.raises(IngestionError) as caught:  # the host lets it through, so the job is retried
        app.run()
    assert (caught.value.code, caught.value.retryable) == ("ai_incomplete", True)
    youtube_calls = len(app.youtube.requests)

    app.backend = Mixed()
    result = app.run()
    assert isinstance(result, IngestionReady)
    assert len(app.youtube.requests) == youtube_calls
    assert (app.backend.asked, len(app.backend.described)) == ([], 1)  # only what was missing
    assert len(result.raw_keys) == 3


def test_saved_data_in_an_old_format_is_collected_again(app: App) -> None:
    RawStore(app.storage, REQUEST_ID).save_json("youtube/collected.json", {"something": "else"})
    assert isinstance(app.run(), IngestionReady)


def test_only_instagram_is_not_enough_yet(app: App) -> None:
    result = app.run(make_request(instagram="antonia"))
    assert isinstance(result, IngestionFailed)
    assert result.code == "youtube_link_required"
    assert app.youtube.requests == []


def test_a_wrong_channel(app: App) -> None:
    result = app.run(make_request(youtube="@nobody"))
    assert isinstance(result, IngestionFailed)
    assert (result.code, app.backend.asked) == ("channel_not_found", [])


def test_the_ai_is_not_available(app: App) -> None:
    app.backend = FakeBackend(BackendError("not signed in", fatal=True))
    result = app.run()
    assert isinstance(result, IngestionFailed)
    assert (result.code, result.retryable) == ("ai_not_available", False)


def test_the_ai_answers_for_too_few_people(app: App) -> None:
    app.backend = FakeBackend(*[BackendError("timeout")] * 10)
    with pytest.raises(IngestionError, match="only answered for 0 of") as caught:
        app.run()
    assert caught.value.retryable


def test_nobody_says_why_they_are_here(app: App) -> None:
    class Nothing(FakeBackend):
        def ask(self, instructions: str, data: str, schema: dict[str, Any]) -> Any:
            people = json.loads(data)
            answers = [entry(n, reason="too_little") for n in range(1, len(people) + 1)]
            self.replies = [{"people": answers}]
            return super().ask(instructions, data, schema)

    app.backend = Nothing()
    result = app.run()
    assert isinstance(result, IngestionFailed)
    assert result.code == "no_audience"


# --- YouTube and TikTok together


def test_tiktok_is_off_until_somebody_turns_it_on(app: App) -> None:
    result = app.run(make_request(**BOTH))
    assert isinstance(result, IngestionReady)
    assert app.apify.tasks == []
    assert result.fanbase.scraped_platforms is None
    assert {tuple(p.platforms or []) for p in result.personas} == {("youtube",)}
    assert all(p.platform_shares is None for p in result.personas)


def test_both_platforms_make_one_set_of_personas(app: App) -> None:
    app.turn_on_tiktok()
    result = app.run(make_request(**BOTH))
    assert isinstance(result, IngestionReady)
    assert sum(p.weight for p in result.personas) == pytest.approx(1, abs=0.001)
    for platform in ("youtube", "tiktok"):
        shares = [(p.platform_shares or {}).get(platform, 0) for p in result.personas]
        assert sum(shares) == pytest.approx(1, abs=0.01)
    facts = result.fanbase
    assert facts.followers == {"youtube": 500000, "tiktok": 300000}
    assert facts.scraped_platforms == ["tiktok"]
    found = {
        name: len(json.loads(app.storage.get_bytes(key))["fans"])
        for key in result.raw_keys
        if key.endswith("collected.json")
        for name in [key.split("/")[-2]]
    }
    assert facts.audience and facts.audience.people_found == sum(found.values())
    assert set(found) == {"youtube", "tiktok"}


def test_only_tiktok_works_too(app: App) -> None:
    app.turn_on_tiktok()
    result = app.run(make_request(tiktok="@antonia"))
    assert isinstance(result, IngestionReady)
    assert app.youtube.requests == []
    assert result.personas[0].platforms == ["tiktok"]


def test_a_wrong_tiktok_link_does_not_stop_youtube(app: App) -> None:
    app.turn_on_tiktok()
    result = app.run(make_request(youtube="@antoniaofficial", tiktok="@nobody"))
    assert isinstance(result, IngestionReady)
    assert result.personas[0].platforms == ["youtube"]


def test_a_platform_that_is_down_gets_one_more_try(app: App) -> None:
    app.turn_on_tiktok()
    app.apify.status = "FAILED"
    with pytest.raises(IngestionError) as caught:
        app.run(make_request(**BOTH))
    assert caught.value.code == "tiktok_unavailable"
    youtube_calls = len(app.youtube.requests)

    result = app.run(make_request(**BOTH))  # still down: go on without it
    assert isinstance(result, IngestionReady)
    assert result.personas[0].platforms == ["youtube"]
    assert len(app.youtube.requests) == youtube_calls  # already saved


def test_when_everything_is_down_the_job_is_retried(app: App) -> None:
    app.turn_on_tiktok()
    app.apify.status = "FAILED"
    for _ in range(3):
        with pytest.raises(IngestionError) as caught:
            app.run(make_request(tiktok="@antonia"))
        assert caught.value.retryable


def test_three_platforms_make_one_set_of_personas(app: App) -> None:
    app.settings = make_settings(
        tiktok_source="apify", instagram_source="apify", apify_token="apify-token"
    )
    result = app.run(make_request(**BOTH, instagram="antonia"))
    assert isinstance(result, IngestionReady)
    assert result.fanbase.scraped_platforms == ["tiktok", "instagram"]
    assert result.fanbase.followers == {"youtube": 500000, "tiktok": 300000, "instagram": 200000}
    assert all(
        set(p.platform_shares or {}) == {"youtube", "tiktok", "instagram"} for p in result.personas
    )
    assert sum(p.weight for p in result.personas) == pytest.approx(1, abs=0.001)


def test_an_empty_instagram_does_not_stop_the_others(app: App) -> None:
    app.settings = make_settings(instagram_source="apify", apify_token="apify-token")
    result = app.run(make_request(youtube="@antoniaofficial", instagram="empty"))
    assert isinstance(result, IngestionReady)
    assert result.personas[0].platforms == ["youtube"]
    assert result.fanbase.scraped_platforms is None
