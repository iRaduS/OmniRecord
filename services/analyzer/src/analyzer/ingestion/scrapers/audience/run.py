"""From collected people to the artist's audience: review, count, describe."""

import hashlib
from collections.abc import Callable, Mapping
from datetime import UTC, datetime

from analyzer.ingestion.scrapers.audience.backends import Backend
from analyzer.ingestion.scrapers.audience.counting import CountedGroup, count_groups, count_people
from analyzer.ingestion.scrapers.audience.describe import describe_audience
from analyzer.ingestion.scrapers.audience.fan_types import FanTypes, load_fan_types
from analyzer.ingestion.scrapers.audience.review import review_people
from analyzer.ingestion.scrapers.audience.schema import (
    Assumed,
    AudienceGroup,
    Avoid,
    Evidence,
    Fan,
    GroupDescription,
    Known,
    MadeBy,
    Profile,
    Reviews,
)
from analyzer.ingestion.scrapers.settings import ScraperSettings


def profile(
    evidence: Evidence,
    backend: Backend,
    settings: ScraperSettings,
    *,
    language: str = "en",
    reviews: Reviews | None = None,
    save: Callable[[Reviews], None] = lambda reviews: None,
) -> Profile:
    """Review the people, count the groups and describe them in `language`.

    `reviews` holds earlier answers to continue from, and `save` is called each time there are new
    ones. Raises BackendError when the AI can't be used at all; whatever was answered is saved.
    """
    fan_types = load_fan_types()
    people = pick_people(evidence, settings.review_people)
    platform_of = {fan.key: fan.platform for fan in people}
    if reviews is None or not is_same_review(reviews, evidence, backend, fan_types):
        reviews = new_reviews(evidence, backend, fan_types)

    review_people(
        evidence,
        people,
        reviews,
        backend,
        fan_types,
        people_per_call=settings.review_people_per_call,
        calls_at_once=settings.review_calls_at_once,
        time_limit_s=settings.review_time_limit_s,
        save=save,
    )

    wanted = {fan.key for fan in people}
    answers = sorted((r for r in reviews.people if r.person in wanted), key=lambda r: r.person)
    comments = [comment for fan in people for comment in fan.comments]
    audience = count_groups(answers, fan_types, "audience", platform_of)
    critics = count_groups(answers, fan_types, "warning")
    texts = {comment.id: comment.text for comment in comments}
    describe_audience(reviews, audience, critics, texts, backend, fan_types, language)
    save(reviews)

    counted = count_people(answers, fan_types, len(people))
    description = reviews.description
    written = {group.group: group for group in description.groups} if description else {}
    likes = {comment.id: comment.likes for comment in comments}
    is_done = not counted.not_reviewed and (description is not None or not counted.audience)
    return Profile(
        request_id=evidence.request_id,
        artist=evidence.artist_name,
        generated_at=datetime.now(UTC).replace(microsecond=0),
        status="done" if is_done else "partial",
        summary=description.summary if description else None,
        people=counted,
        audience=[
            _to_audience_group(group, written.get(group.group), likes, fan_types)
            for group in audience
        ],
        avoid=Avoid(critics=counted.critics, about=description.criticism if description else []),
        made_by=MadeBy(
            backend=reviews.backend,
            model=reviews.model,
            fan_types_version=reviews.fan_types_version,
            usage=reviews.usage,
        ),
    )


def _to_audience_group(
    group: CountedGroup,
    written: GroupDescription | None,
    likes: Mapping[str, int],
    fan_types: FanTypes,
) -> AudienceGroup:
    assumed = None
    if written:
        assumed = Assumed(
            wants=written.wants, leaves_when=written.leaves_when, shares_when=written.shares_when
        )
    return AudienceGroup(
        group=group.group,
        share=group.share,
        platforms=group.platforms,
        known=Known(
            who=written.who if written else fan_types.groups[group.group].definition,
            people=len(group.proofs),
            mostly=group.main_types,
            sounds_like=written.sounds_like if written else [],
            proof=group.most_liked(likes),
        ),
        assumed=assumed,
    )


def pick_people(evidence: Evidence, limit: int) -> list[Fan]:
    """`limit` random people from each platform. 0 picks everyone.

    Each person has a fixed random place in the line, so a later run reads mostly the same people,
    even though YouTube never returns exactly the same comments twice.
    """
    line = sorted(evidence.fans, key=lambda fan: hashlib.sha256(fan.key.encode()).digest())
    if not limit:
        return line
    platforms = dict.fromkeys(fan.platform for fan in evidence.fans)
    return [
        fan
        for platform in platforms
        for fan in [fan for fan in line if fan.platform == platform][:limit]
    ]


def new_reviews(evidence: Evidence, backend: Backend, fan_types: FanTypes) -> Reviews:
    return Reviews(
        artist_name=evidence.artist_name,
        backend=backend.name,
        model=backend.model,
        fan_types_version=fan_types.version,
    )


def is_same_review(
    reviews: Reviews, evidence: Evidence, backend: Backend, fan_types: FanTypes
) -> bool:
    """Can these answers be continued? Not with another artist, AI or version of the types."""
    same = {"artist_name", "backend", "model", "fan_types_version"}
    fresh = new_reviews(evidence, backend, fan_types)
    return reviews.model_dump(include=same) == fresh.model_dump(include=same)
