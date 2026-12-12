"""Turns what we found into the app's persona cards and fan-base facts. Pure."""

from analyzer.ingestion.models import (
    AudienceFacts,
    ContentStat,
    FanbaseFacts,
    PersonaCard,
    PersonaSet,
)
from analyzer.ingestion.scrapers.audience.fan_types import FanTypes
from analyzer.ingestion.scrapers.audience.schema import AudienceGroup, Profile
from analyzer.ingestion.scrapers.youtube.schema import Collected

TOP_VIDEOS = 5


def to_persona_set(profile: Profile, collected: Collected, fan_types: FanTypes) -> PersonaSet:
    """One card per group that has people in it and was described. Needs at least one."""
    people_read = profile.people.read - profile.people.not_reviewed
    cards = [
        _to_card(group, profile.people.audience, fan_types)
        for group in profile.audience
        if group.assumed
    ]
    return PersonaSet(fanbase=_to_facts(profile, collected, people_read), personas=cards)


def _to_card(group: AudienceGroup, fans: int, fan_types: FanTypes) -> PersonaCard:
    assert group.assumed
    types = [fan_types.by_id[type_id].name.removeprefix("The ") for type_id in group.known.mostly]
    return PersonaCard(
        key=group.group,
        name=fan_types.groups[group.group].name,
        tagline=group.known.who,
        weight=group.share,
        platforms=["youtube"],
        hooks_that_work=group.assumed.wants,
        scroll_away_triggers=group.assumed.leaves_when,
        share_triggers=group.assumed.shares_when,
        voice_samples=group.known.sounds_like,
        evidence=[
            f"{group.known.people} of the {fans} fans who said why they are here. "
            f"Types: {', '.join(types)}",
            "the hooks and triggers are the AI's estimate",
        ],
    )


def _to_facts(profile: Profile, collected: Collected, people_read: int) -> FanbaseFacts:
    subscribers = sum(channel.subscribers or 0 for channel in collected.channels)
    # Only the artist's own videos: the title of a fan's upload may hold somebody's name.
    own = [post for post in collected.posts if post.source == "artist_channel"]
    own.sort(key=lambda post: -(post.views or 0))
    people = profile.people
    return FanbaseFacts(
        artist=collected.artist_name,
        collected_at=collected.generated_at,
        followers={"youtube": subscribers} if subscribers else None,
        top_content=[
            ContentStat(
                url=post.url,
                title=post.title,
                format="video",
                views=post.views,
                likes=post.likes,
                comments=post.comment_count,
                posted_at=post.published_at.date().isoformat(),
            )
            for post in own[:TOP_VIDEOS]
        ]
        or None,
        audience=AudienceFacts(
            people_found=len(collected.fans),
            people_read=people_read,
            fans=people.audience,
            just_like_the_song=people.just_like_the_song,
            critics=people.critics,
            unclear=people.unclear,
        ),
        notes=profile.summary,
    )
