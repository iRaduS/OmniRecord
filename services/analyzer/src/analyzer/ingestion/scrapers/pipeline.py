"""Entry point for the persona scrapers (INGESTION_IMPL=scrapers). See README.md in this folder.

    fans' comments → who wrote them → what kind of fan each one is → five groups → persona cards

Everything around it (the queue, retries, S3, validation, the result message, the admin button) is
the host's. A retried job gets the same request id, so it continues from what was already saved.
"""

import logging
from collections.abc import Sequence

from pydantic import ValidationError

from analyzer.ingestion.errors import IngestionError
from analyzer.ingestion.models import IngestionRequest, PersonaSet
from analyzer.ingestion.raw import RawStore
from analyzer.ingestion.scrapers.audience import Profile, Reviews, profile
from analyzer.ingestion.scrapers.audience.backends import BackendError, create_backend
from analyzer.ingestion.scrapers.audience.fan_types import load_fan_types
from analyzer.ingestion.scrapers.collecting import Collected, Platform, collect
from analyzer.ingestion.scrapers.convert import to_evidence, to_persona_set
from analyzer.ingestion.scrapers.settings import ScraperSettings, load_settings

log = logging.getLogger(__name__)

COLLECTED = "{platform}/collected.json"
FAILED = "{platform}/failed.json"
REVIEWS = "audience/reviews.json"
PROFILE = "audience/profile.json"


def build_personas(request: IngestionRequest, raw: RawStore) -> PersonaSet:
    """Read what the artist's fans write and return who they are, as persona cards.

    Raises IngestionError for failures the organizer should see.
    """
    settings = load_settings()
    collected = _collect_all(request, settings, raw)
    result = _profile(collected, request.language, settings, raw)
    raw.save_json(PROFILE, result.model_dump(mode="json"))
    _check(result)
    return to_persona_set(result, collected, load_fan_types())


def _collect_all(
    request: IngestionRequest, settings: ScraperSettings, raw: RawStore
) -> list[Collected]:
    """Every platform the artist has a link for. One that fails doesn't stop the others."""
    links: dict[Platform, str | None] = {"youtube": request.links.youtube}
    if settings.tiktok_source != "off":
        links["tiktok"] = request.links.tiktok
    if settings.instagram_source != "off":
        links["instagram"] = request.links.instagram
    wanted = {platform: link for platform, link in links.items() if link}
    if not wanted:
        raise IngestionError(
            "youtube_link_required",
            "Add the artist's YouTube link. Personas are built from what fans write there.",
        )

    found: list[Collected] = []
    errors: list[IngestionError] = []
    for platform, link in wanted.items():
        try:
            collected = _collect(request, platform, link, settings, raw)
        except IngestionError as error:
            log.warning("%s can't be read: %s", platform, error.code)
            failed = FAILED.format(platform=platform)
            if error.retryable and raw.load_json(failed) is None:
                # Worth one more try before going on without this platform.
                raw.save_json(failed, {"code": error.code})
                raise
            errors.append(error)
            continue
        if collected.fans:
            found.append(collected)
    if not found:
        raise (
            errors[0]
            if errors
            else IngestionError("no_comments", "No fan comments were found on the artist's pages.")
        )
    return found


def _collect(
    request: IngestionRequest,
    platform: Platform,
    link: str,
    settings: ScraperSettings,
    raw: RawStore,
) -> Collected:
    name = COLLECTED.format(platform=platform)
    if saved := _load(raw, name, Collected):
        log.info("%s: continuing with the %d people already collected", platform, len(saved.fans))
        return saved
    collected = collect(str(request.request_id), request.artist.name, platform, link, settings)
    raw.save_json(name, collected.model_dump(mode="json"))
    return collected


def _profile(
    collected: Sequence[Collected], language: str, settings: ScraperSettings, raw: RawStore
) -> Profile:
    try:
        return profile(
            to_evidence(collected),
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
