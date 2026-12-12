import json
import uuid
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from analyzer.ingestion import (
    IngestionError,
    IngestionFailed,
    IngestionReady,
    IngestionRequest,
    PersonaSet,
    RawStore,
    ingest,
)
from analyzer.ingestion.handler import RetryableIngestionError, ingestion_request
from analyzer.ingestion.links import profile_url
from analyzer.ingestion.stub import build_personas as stub_personas
from analyzer.jobs import NonRetryableJobError
from analyzer.storage import LocalStorage
from tests.conftest import envelope

REQUEST_ID = "a6c2b1de-1f0e-4c3b-9a2d-5e6f7a8b9c0d"


def payload(**overrides) -> dict:
    base = {
        "contractVersion": "0.1",
        "requestId": REQUEST_ID,
        "event": {"id": str(uuid.uuid4()), "title": "Live at Arena", "city": "Bucharest"},
        "artist": {
            "name": "Paper Lanterns",
            "handles": {"youtube": "@paperlanterns", "instagram": "paperlanterns"},
        },
        "personaCount": 5,
        "language": "en",
    }
    return {**base, **overrides}


def request(**overrides) -> IngestionRequest:
    return IngestionRequest.from_wire(payload(**overrides))


def raw_store(storage: LocalStorage) -> RawStore:
    return RawStore(storage, REQUEST_ID)


def card(key: str, weight: float = 0.5, **fields) -> dict:
    return {
        "key": key,
        "name": key.replace("-", " ").title(),
        "tagline": "a segment",
        "weight": weight,
        "hooksThatWork": ["the drop"],
        "scrollAwayTriggers": ["slow intros"],
        "shareTriggers": ["tagging friends"],
        "voiceSamples": ["this one hits"],
        **fields,
    }


def persona_set(*cards: dict) -> dict:
    return {
        "fanbase": {"artist": "Paper Lanterns", "collectedAt": "2026-12-12T10:00:00Z"},
        "personas": list(cards),
    }


# -- request payload ---------------------------------------------------------------------------


def test_request_ignores_callback_url_and_builds_profile_links():
    req = IngestionRequest.from_wire(payload(callbackUrl="https://example.com/hook"))
    assert req.links.youtube == "https://www.youtube.com/@paperlanterns"
    assert req.links.instagram == "https://www.instagram.com/paperlanterns/"
    assert req.links.tiktok is None


@pytest.mark.parametrize(
    "bad",
    [
        {"personaCount": 13},
        {"personaCount": 0},
        {"contractVersion": "9.9"},
        {"requestId": "not-a-uuid"},
        {"language": "e"},
        {"artist": {"handles": {}}},
    ],
)
def test_request_validation_rejects_bad_payloads(bad):
    with pytest.raises(ValidationError):
        request(**bad)


@pytest.mark.parametrize(
    ("platform", "value", "url"),
    [
        ("tiktok", "@artist", "https://www.tiktok.com/@artist"),
        ("tiktok", "artist", "https://www.tiktok.com/@artist"),
        ("instagram", "@artist", "https://www.instagram.com/artist/"),
        (
            "youtube",
            "UCabcdefghijklmnopqrstuv",
            "https://www.youtube.com/channel/UCabcdefghijklmnopqrstuv",
        ),
        ("youtube", "https://youtu.be/x", "https://youtu.be/x"),
        ("youtube", "www.youtube.com/@a", "https://www.youtube.com/@a"),
        (
            "spotify",
            "spotify:artist:0OdUWJ0sBjDrqHygGUXeCF",
            "https://open.spotify.com/artist/0OdUWJ0sBjDrqHygGUXeCF",
        ),
        ("instagram", "  ", None),
    ],
)
def test_profile_urls(platform, value, url):
    assert profile_url(platform, value) == url


# -- the stub ----------------------------------------------------------------------------------


def test_stub_is_deterministic_and_valid(storage):
    now = datetime(2026, 12, 12, 10, tzinfo=UTC)
    first = stub_personas(request(), raw_store(storage), now=now)
    second = stub_personas(request(), raw_store(storage), now=now)
    assert first == second
    assert len(first.personas) == 5
    assert sum(p.weight for p in first.personas) == pytest.approx(1, abs=1e-3)
    assert first.personas[0].platforms == ["youtube", "instagram"]
    assert "Bucharest" in " ".join(
        p.tagline
        for p in stub_personas(request(personaCount=12), raw_store(storage), now=now).personas
    )
    # Another artist gets the same archetypes with different weights.
    other = stub_personas(request(artist={"name": "Someone Else"}), raw_store(storage), now=now)
    assert [p.key for p in other.personas] == [p.key for p in first.personas]
    assert [p.weight for p in other.personas] != [p.weight for p in first.personas]


@pytest.mark.parametrize("count", range(1, 13))
def test_stub_returns_any_requested_count(storage, count):
    result = ingest(request(personaCount=count), raw_store(storage), "stub")
    assert isinstance(result, IngestionReady)
    assert len(result.personas) == count
    assert result.source == "stub"
    assert result.raw_keys == [f"ingestion/{REQUEST_ID}/raw/stub/links.json"]


# -- the host around a builder -----------------------------------------------------------------


def test_host_renormalizes_weights_and_keeps_the_heaviest(storage):
    def builder(_request, _raw):
        return persona_set(card("a", 0.2), card("b", 0.1), card("c", 0.1), card("d", 0.4))

    result = ingest(request(personaCount=3), raw_store(storage), "scrapers", builder=builder)
    assert isinstance(result, IngestionReady)
    assert [p.key for p in result.personas] == ["d", "a", "b"]
    assert [p.weight for p in result.personas] == [0.5714, 0.2857, 0.1429]


def test_host_reports_invalid_output_by_field_without_values(storage):
    secret = "Jane Fan said this"

    def builder(_request, _raw):
        return persona_set(card("Not Kebab", voiceSamples=[]), card("ok", humor=secret))

    result = ingest(request(), raw_store(storage), "scrapers", builder=builder)
    assert isinstance(result, IngestionFailed)
    assert result.code == "invalid_personas" and not result.retryable
    assert "personas.0.key" in result.message and "voiceSamples" in result.message
    assert secret not in result.message and "Not Kebab" not in result.message


def test_host_refuses_duplicate_keys(storage):
    def builder(_request, _raw):
        return persona_set(card("same"), card("same"))

    result = ingest(request(), raw_store(storage), "scrapers", builder=builder)
    assert isinstance(result, IngestionFailed) and result.code == "invalid_personas"


def test_host_refuses_cards_that_name_fans(storage):
    def builder(_request, _raw):
        return persona_set(
            card("a", voiceSamples=["love this @jane.doe99"], evidence=["see https://x.y/z"]),
            card("b", tagline="follows @paperlanterns everywhere"),  # the artist's own handle
            card("c", humor="mail me at fan@example.com"),
        )

    result = ingest(request(), raw_store(storage), "scrapers", builder=builder)
    assert isinstance(result, IngestionFailed)
    assert result.code == "privacy_check_failed"
    assert "personas[0].voice_samples[0] contains an @mention" in result.message
    assert "personas[0].evidence[0] contains a link" in result.message
    assert "personas[2].humor contains an email address" in result.message
    assert "personas[1]" not in result.message
    assert "jane" not in result.message and "fan@example.com" not in result.message


def test_builder_errors(storage):
    def not_found(_request, _raw):
        raise IngestionError("account_not_found", "No TikTok account for this handle.")

    result = ingest(request(), raw_store(storage), "scrapers", builder=not_found)
    assert isinstance(result, IngestionFailed)
    assert (result.code, result.retryable) == ("account_not_found", False)

    def rate_limited(_request, _raw):
        raise IngestionError("rate_limited", "Try again later.", retryable=True)

    with pytest.raises(IngestionError):
        ingest(request(), raw_store(storage), "scrapers", builder=rate_limited)


def test_a_missing_builder_is_reported(storage):
    def builder(_request, _raw):
        raise NotImplementedError

    result = ingest(request(), raw_store(storage), "scrapers", builder=builder)
    assert isinstance(result, IngestionFailed) and result.code == "not_implemented"


def test_builder_may_return_a_model_or_a_dict(storage):
    as_model = PersonaSet.from_wire(persona_set(card("a")))
    for output in (as_model, persona_set(card("a"))):

        def builder(*_, output=output):
            return output

        result = ingest(request(), raw_store(storage), "scrapers", builder=builder)
        assert isinstance(result, IngestionReady)


def test_raw_store_keeps_names_lowercase_and_under_the_request(storage):
    raw = raw_store(storage)
    key = raw.save_json("youtube/comments-0001.json", [{"text": "hi"}])
    assert key == f"ingestion/{REQUEST_ID}/raw/youtube/comments-0001.json"
    with pytest.raises(ValueError):
        raw.save_json("YouTube/Comments.json", [])
    with pytest.raises(ValueError):
        raw.save_json("../escape.json", [])


# -- the job handler ---------------------------------------------------------------------------


def test_handler_stores_request_raw_data_and_result(ctx, storage):
    result = ingestion_request(envelope("ingestion.request", payload()), ctx)
    assert isinstance(result, IngestionReady)
    prefix = f"ingestion/{REQUEST_ID}/"
    assert storage.keys() == [
        f"{prefix}raw/stub/links.json",
        f"{prefix}request.json",
        f"{prefix}result.json",
    ]
    stored = json.loads(storage.get_bytes(f"{prefix}result.json"))
    assert stored == result.to_wire()


def test_handler_republishes_a_stored_result_instead_of_scraping_again(ctx, monkeypatch):
    job = envelope("ingestion.request", payload())
    first = ingestion_request(job, ctx)

    def boom(*_args, **_kwargs):
        raise AssertionError("scraped again")

    monkeypatch.setattr("analyzer.ingestion.handler.ingest", boom)
    assert ingestion_request(job, ctx) == first


def test_handler_rejects_bad_payloads_without_retry(ctx):
    with pytest.raises(NonRetryableJobError) as raised:
        ingestion_request(envelope("ingestion.request", payload(personaCount=40)), ctx)
    assert raised.value.code == "invalid_payload"


def test_handler_turns_failures_into_results_or_retries(ctx, monkeypatch):
    job = envelope("ingestion.request", payload())

    def leaky(*_args, **_kwargs):
        raise KeyError("jane.doe99")  # a scraper bug whose message quotes a fan

    monkeypatch.setattr("analyzer.ingestion.stub.build_personas", leaky)
    with pytest.raises(RetryableIngestionError) as retry:
        ingestion_request(job, ctx)
    assert retry.value.code == "scraper_error"
    assert "KeyError" in str(retry.value) and "jane" not in str(retry.value)
    assert retry.value.__cause__ is None and retry.value.__suppress_context__

    def missing(*_args, **_kwargs):
        raise IngestionError("account_not_found", "No YouTube channel for this handle.")

    monkeypatch.setattr("analyzer.ingestion.stub.build_personas", missing)
    with pytest.raises(NonRetryableJobError) as failed:
        ingestion_request(job, ctx)
    assert isinstance(failed.value.result, IngestionFailed)
    assert failed.value.result.code == "account_not_found"
