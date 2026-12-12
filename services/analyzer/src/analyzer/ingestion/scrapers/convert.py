"""Turns what we found into the app's persona cards and fan-base facts. Pure."""

from collections.abc import Sequence

from analyzer.ingestion.models import (
    AudienceFacts,
    ContentStat,
    FanbaseFacts,
    PersonaCard,
    PersonaSet,
)
from analyzer.ingestion.scrapers.audience.fan_types import FanTypes
from analyzer.ingestion.scrapers.audience.schema import (
    AudienceGroup,
    Evidence,
    Fan,
    Post,
    Profile,
)
from analyzer.ingestion.scrapers.collecting.schema import Collected

TOP_VIDEOS = 5


def to_evidence(collected: Sequence[Collected]) -> Evidence:
    """Everyone from every platform, for the AI. The same person on two platforms counts twice:
    connecting them would mean identifying them."""
    first = collected[0]
    return Evidence(
        request_id=first.request_id,
        artist_name=first.artist_name,
        posts=[Post(id=post.id, title=post.title) for part in collected for post in part.posts],
        fans=[
            Fan.model_validate({**fan.model_dump(), "platform": part.platform})
            for part in collected
            for fan in part.fans
        ],
    )


def to_persona_set(
    profile: Profile, collected: Sequence[Collected], fan_types: FanTypes
) -> PersonaSet:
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
        platforms=sorted(name for name, share in group.platforms.items() if share),
        platform_shares=group.platforms if len(group.platforms) > 1 else None,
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


def _to_facts(profile: Profile, collected: Sequence[Collected], people_read: int) -> FanbaseFacts:
    followers = {
        part.platform: sum(channel.subscribers or 0 for channel in part.channels)
        for part in collected
    }
    # Only the artist's own posts: the title of a fan's upload may hold somebody's name.
    own = [post for part in collected for post in part.posts if post.source == "artist_channel"]
    own.sort(key=lambda post: -(post.views or 0))
    people = profile.people
    return FanbaseFacts(
        artist=collected[0].artist_name,
        collected_at=max(part.generated_at for part in collected),
        followers={platform: count for platform, count in followers.items() if count} or None,
        top_content=[
            ContentStat(
                url=post.url,
                title=post.title or None,
                format="post" if post.platform == "instagram" else "video",
                views=post.views,
                likes=post.likes,
                comments=post.comment_count,
                posted_at=post.published_at.date().isoformat(),
            )
            for post in own[:TOP_VIDEOS]
        ]
        or None,
        audience=AudienceFacts(
            people_found=sum(len(part.fans) for part in collected),
            people_read=people_read,
            fans=people.audience,
            just_like_the_song=people.just_like_the_song,
            critics=people.critics,
            unclear=people.unclear,
        ),
        scraped_platforms=[part.platform for part in collected if part.via == "scraper"] or None,
        notes=profile.summary,
    )
