"""Pydantic mirrors of the ingestion contract (docs/contracts/ingestion.md).

- IngestionRequest: IngestionRequestPayloadSchema in packages/contracts/src/jobs.ts
- PersonaCard, FanbaseFacts: packages/contracts/src/persona.ts
- PersonaSet, IngestionResult: packages/contracts/src/ingestion.ts

Attributes are snake_case in Python and camelCase on the wire: `PersonaCard(hooks_that_work=[...])`
is sent as `{"hooksThatWork": [...]}`.
"""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import AwareDatetime, Field, StringConstraints, model_validator

from analyzer.ingestion.links import ArtistLinks, profile_url
from analyzer.wire import CONTRACT_VERSION, InboundModel, WireModel

# -- the request -------------------------------------------------------------------------------


class EventInfo(InboundModel):
    id: UUID
    title: str
    date: str | None = None
    city: str | None = None


class ArtistHandles(InboundModel):
    """As the organizer typed them: a handle (`artist`, `@artist`) or a full profile URL."""

    instagram: str | None = None
    tiktok: str | None = None
    youtube: str | None = None
    spotify: str | None = None


class Artist(InboundModel):
    name: str
    handles: ArtistHandles = Field(default_factory=ArtistHandles)


class IngestionRequest(InboundModel):
    """What the organizer asked for. `links` has the profile URLs to scrape."""

    contract_version: Literal["0.1"] = CONTRACT_VERSION
    request_id: UUID
    event: EventInfo
    artist: Artist
    persona_count: int = Field(ge=1, le=12)
    language: str = Field(min_length=2)

    @property
    def links(self) -> ArtistLinks:
        """Profile URLs built from the handles. None where the organizer gave no handle."""
        h = self.artist.handles
        return ArtistLinks(
            youtube=profile_url("youtube", h.youtube),
            instagram=profile_url("instagram", h.instagram),
            tiktok=profile_url("tiktok", h.tiktok),
            spotify=profile_url("spotify", h.spotify),
        )


# -- what ingestion delivers -------------------------------------------------------------------

TraitScore = Annotated[int, Field(ge=1, le=10)]
Share = Annotated[float, Field(ge=0, le=1)]
NonEmpty = Annotated[list[str], Field(min_length=1)]
Url = Annotated[str, StringConstraints(pattern=r"^https?://\S+$")]


class Traits(WireModel):
    """Big Five, 1-10. Any subset."""

    openness: TraitScore | None = None
    conscientiousness: TraitScore | None = None
    extraversion: TraitScore | None = None
    agreeableness: TraitScore | None = None
    neuroticism: TraitScore | None = None


class PersonaCard(WireModel):
    """A fan-base segment, never a real person: no fan names, handles or identifying quotes."""

    key: Annotated[str, StringConstraints(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")]
    name: str = Field(min_length=1)
    tagline: str = Field(min_length=1)
    weight: Share
    age_range: str | None = None
    locales: list[str] | None = None
    platforms: list[str] | None = None
    # This segment's share of the audience on each platform, when several were read.
    platform_shares: dict[str, Share] | None = None
    traits: Traits | None = None
    values: list[str] | None = None
    humor: str | None = None
    aesthetic: str | None = None
    attention_span_seconds: float | None = Field(default=None, gt=0)
    hooks_that_work: NonEmpty
    scroll_away_triggers: NonEmpty
    share_triggers: NonEmpty
    # Paraphrased or synthesized in the segment's style, never copied from a fan.
    voice_samples: NonEmpty
    follows_artist_for: list[str] | None = None
    favorite_songs: list[str] | None = None
    # Where the card came from, in aggregate terms ("412 comments on tour posts ...").
    evidence: list[str] | None = None


class CountryShare(WireModel):
    code: Annotated[str, StringConstraints(min_length=2, max_length=2)]
    share: Share


class AgeBucket(WireModel):
    range: str
    share: Share


class ContentStat(WireModel):
    """One of the artist's own posts or videos."""

    url: Url
    title: str | None = None
    format: str
    duration_s: float | None = Field(default=None, gt=0)
    views: int | None = Field(default=None, ge=0)
    likes: int | None = Field(default=None, ge=0)
    comments: int | None = Field(default=None, ge=0)
    posted_at: str | None = None


class AudienceFacts(WireModel):
    """Who was read, in people. The last four add up to `people_read`."""

    people_found: int = Field(ge=0)
    people_read: int = Field(ge=0)
    fans: int = Field(ge=0)  # gave a reason to be here: the persona weights are out of these
    just_like_the_song: int = Field(ge=0)
    critics: int = Field(ge=0)
    unclear: int = Field(ge=0)


class FanbaseFacts(WireModel):
    artist: str
    collected_at: AwareDatetime
    followers: dict[str, Annotated[int, Field(ge=0)]] | None = None
    engagement_rate: dict[str, Share] | None = None
    top_countries: list[CountryShare] | None = None
    age_buckets: list[AgeBucket] | None = None
    top_content: list[ContentStat] | None = None
    audience: AudienceFacts | None = None
    # Read with a scraping service instead of the platform's API: for the demo only (ADR-0010).
    scraped_platforms: list[str] | None = None
    notes: str | None = None


class PersonaSet(WireModel):
    """What the scrapers return: facts about the audience plus one card per segment."""

    fanbase: FanbaseFacts
    personas: list[PersonaCard] = Field(min_length=1, max_length=12)

    @model_validator(mode="after")
    def unique_keys(self) -> "PersonaSet":
        keys = [p.key for p in self.personas]
        if len(set(keys)) != len(keys):
            raise ValueError("persona keys must be unique")
        return self


# -- the job's result --------------------------------------------------------------------------

ErrorCode = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$")]


class IngestionReady(PersonaSet):
    status: Literal["ready"] = "ready"
    request_id: UUID
    source: str = Field(min_length=1)
    raw_keys: list[str] = Field(default_factory=list)


class IngestionFailed(WireModel):
    status: Literal["failed"] = "failed"
    request_id: UUID | None = None
    code: ErrorCode
    message: str
    retryable: bool


IngestionResult = Annotated[IngestionReady | IngestionFailed, Field(discriminator="status")]
