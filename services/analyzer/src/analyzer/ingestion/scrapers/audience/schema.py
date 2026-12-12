"""The data this layer reads, keeps and returns."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

NoTypeReason = Literal["too_little", "other_artist", "advertising", "no_type_fits"]
Role = Literal["audience", "neutral", "warning"]


# --- what it reads: the parts of ingestion's output it needs


class Comment(BaseModel):
    id: str
    post_id: str
    text: str
    likes: int = 0


class Fan(BaseModel):
    platform: str = "youtube"
    author_hash: str | None
    comments: list[Comment] = Field(min_length=1)

    @property
    def key(self) -> str:
        """Identifies the person in saved reviews, also when the platform gave no author id."""
        return self.author_hash or self.comments[0].id


class Post(BaseModel):
    id: str
    title: str


class Evidence(BaseModel):
    request_id: str
    artist_name: str
    posts: list[Post]
    fans: list[Fan]


# --- what the AI said about each person


class FoundType(BaseModel):
    type: str
    comment_id: str = Field(description="The comment that shows it")


class PersonReview(BaseModel):
    person: str
    types: list[FoundType] = Field(description="Strongest first, at most three")
    no_type_reason: NoTypeReason | None


class Usage(BaseModel):
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class GroupDescription(BaseModel):
    group: str
    who: str
    sounds_like: list[str]
    wants: list[str]
    leaves_when: list[str]
    shares_when: list[str]


class Description(BaseModel):
    """What the AI wrote about the groups, after they were counted."""

    summary: str
    groups: list[GroupDescription]
    criticism: list[str]


class Reviews(BaseModel):
    """Everything the AI said, saved to a file: the same file always gives the same profile."""

    artist_name: str
    backend: str
    model: str
    fan_types_version: int
    usage: Usage = Field(default_factory=Usage)
    people: list[PersonReview] = Field(default_factory=list)
    description: Description | None = None
    description_of: str | None = Field(
        default=None, description="Fingerprint of what was described"
    )


# --- the result


class People(BaseModel):
    """Everyone is in exactly one of these, so they add up to `read`."""

    read: int
    audience: int = Field(description="Gave a reason to be here. The shares are out of these")
    just_like_the_song: int = Field(description="Said they like it, without a reason")
    critics: int
    unclear: int = Field(
        description="Too little text, somebody else's fan, advertising, or no type fits"
    )
    not_reviewed: int = Field(description="The AI gave no usable answer")


class Known(BaseModel):
    """Backed by real comments."""

    who: str
    people: int = Field(description="People with a type from this group; some are in two groups")
    mostly: list[str] = Field(description="The group's biggest fan types, biggest first")
    sounds_like: list[str] = Field(
        description="Invented lines in the group's style, never real comments"
    )
    proof: list[str] = Field(description="Ids of the most liked comments behind this")


class Assumed(BaseModel):
    """The AI's best guess from who they are. Comments rarely say this."""

    wants: list[str]
    leaves_when: list[str]
    shares_when: list[str]


class AudienceGroup(BaseModel):
    group: str
    share: float = Field(
        description="Share of the audience. Each person is one vote, split between types"
    )
    platforms: dict[str, float] = Field(
        default_factory=dict, description="The group's share on each platform"
    )
    known: Known
    assumed: Assumed | None = Field(
        description="null when nobody is in the group or the AI didn't answer"
    )


class Avoid(BaseModel):
    critics: int
    about: list[str]


class MadeBy(BaseModel):
    backend: str
    model: str
    fan_types_version: int
    usage: Usage


class Profile(BaseModel):
    request_id: str
    artist: str
    generated_at: datetime
    status: Literal["done", "partial"] = Field(
        description='"partial": some people were not reviewed, or the groups could not be described'
    )
    summary: str | None
    people: People
    audience: list[AudienceGroup] = Field(description="Always the same groups, biggest first")
    avoid: Avoid
    made_by: MadeBy
