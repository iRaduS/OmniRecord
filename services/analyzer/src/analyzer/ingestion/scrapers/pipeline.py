"""Entry point for the persona scrapers (INGESTION_IMPL=scrapers). See README.md in this folder.

    YouTube comments → who wrote them → what kind of fan each one is → five groups → persona cards

Everything around it (the queue, retries, S3, validation, the result message, the admin button) is
the host's. A retried job gets the same request id, so it continues from what was already saved.
"""

import logging

from pydantic import ValidationError

from analyzer.ingestion.errors import IngestionError
from analyzer.ingestion.models import IngestionRequest, PersonaSet
from analyzer.ingestion.raw import RawStore
from analyzer.ingestion.scrapers.audience import Evidence, Profile, Reviews, profile
from analyzer.ingestion.scrapers.audience.backends import BackendError, create_backend
from analyzer.ingestion.scrapers.audience.fan_types import load_fan_types
from analyzer.ingestion.scrapers.convert import to_persona_set
from analyzer.ingestion.scrapers.settings import ScraperSettings, load_settings
from analyzer.ingestion.scrapers.youtube import Collected, collect

log = logging.getLogger(__name__)

COLLECTED = "youtube/collected.json"
REVIEWS = "audience/reviews.json"
PROFILE = "audience/profile.json"


def build_personas(request: IngestionRequest, raw: RawStore) -> PersonaSet:
    """Read what the artist's fans write on YouTube and return who they are, as persona cards.

    Raises IngestionError for failures the organizer should see.
    """
    channel = request.links.youtube
    if channel is None:
        raise IngestionError(
            "youtube_link_required",
            "Add the artist's YouTube link. Personas are built from YouTube comments.",
        )
    settings = load_settings()
    collected = _collect(request, channel, settings, raw)
    if not collected.fans:
        raise IngestionError("no_comments", "No fan comments were found on this YouTube channel.")

    result = _profile(collected, request.language, settings, raw)
    raw.save_json(PROFILE, result.model_dump(mode="json"))
    _check(result)
    return to_persona_set(result, collected, load_fan_types())


def _collect(
    request: IngestionRequest, channel: str, settings: ScraperSettings, raw: RawStore
) -> Collected:
    if saved := _load(raw, COLLECTED, Collected):
        log.info("continuing with the %d people already collected", len(saved.fans))
        return saved
    collected = collect(str(request.request_id), request.artist.name, channel, settings)
    raw.save_json(COLLECTED, collected.model_dump(mode="json"))
    return collected


def _profile(
    collected: Collected, language: str, settings: ScraperSettings, raw: RawStore
) -> Profile:
    try:
        return profile(
            Evidence.model_validate(collected.model_dump()),
            create_backend(settings),
            settings,
            language=language,
            reviews=_load(raw, REVIEWS, Reviews),
            save=lambda reviews: raw.save_json(REVIEWS, reviews.model_dump(mode="json")),
        )
    except BackendError as error:
        log.error("the AI can't be used: %s", error)
        raise IngestionError(
            "ai_not_available",
            f"The AI that reads the comments isn't available ({settings.review_backend}). "
            "Check its sign-in or key.",
        ) from error


def _check(result: Profile) -> None:
    """Is this enough to show? If not, a retry asks only about what is missing."""
    people = result.people
    answered = people.read - people.not_reviewed
    if answered * 2 < people.read:
        raise IngestionError(
            "ai_incomplete",
            f"The AI only answered for {answered} of {people.read} people.",
            retryable=True,
        )
    if not people.audience:
        raise IngestionError(
            "no_audience", "The comments say too little about why these people are here."
        )
    if result.summary is None:
        raise IngestionError(
            "ai_incomplete", "The AI didn't describe the audience.", retryable=True
        )


def _load[T: (Collected, Reviews)](raw: RawStore, name: str, kind: type[T]) -> T | None:
    data = raw.load_json(name)
    if data is None:
        return None
    try:
        return kind.model_validate(data)
    except ValidationError:  # written by another version of this code
        log.warning("%s can't be read; starting over", name)
        return None
