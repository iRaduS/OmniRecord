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
from analyzer.ingestion.scrapers.youtube import collect
from analyzer.storage import LocalStorage
from tests.scrapers.conftest import NOW, FakeYouTube, make_settings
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

    def __init__(self, monkeypatch: pytest.MonkeyPatch, youtube: FakeYouTube, storage) -> None:
        self.youtube, self.storage = youtube, storage
        self.backend: FakeBackend = Mixed()
        settings = make_settings()
        monkeypatch.setattr(pipeline, "load_settings", lambda: settings)
        monkeypatch.setattr(pipeline, "create_backend", lambda settings: self.backend)
        monkeypatch.setattr(
            pipeline, "collect", lambda *args: collect(*args, transport=youtube, now=NOW)
        )

    def run(self, request: IngestionRequest | None = None) -> IngestionReady | IngestionFailed:
        return ingest(request or make_request(), RawStore(self.storage, REQUEST_ID), "scrapers")


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch, youtube: FakeYouTube, storage: LocalStorage) -> App:
    return App(monkeypatch, youtube, storage)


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
