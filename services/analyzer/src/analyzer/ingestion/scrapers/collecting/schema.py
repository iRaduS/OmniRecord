"""What one run collects. Saved in S3 as raw data: it holds what fans wrote, never who they are."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Platform = Literal["youtube", "tiktok", "instagram"]
PostSource = Literal["artist_channel", "concert"]
MatchedBy = Literal["tag", "song", "uploader"]


class ChannelOut(BaseModel):
    channel_id: str
    handle: str | None
    title: str
    subscribers: int | None = Field(description="null when the channel hides it")
    video_count: int | None


class PostOut(BaseModel):
    """A video whose comments were read."""

    id: str
    platform: str
    source: PostSource = Field(
        description='"concert": found by search, on somebody else\'s channel'
    )
    matched_by: MatchedBy | None = Field(
        description="How we know a concert is this artist's: it tags them, names one of their "
        "songs, or its uploader has another video that does. null for the artist's own videos"
    )
    url: str
    title: str
    published_at: datetime
    views: int | None
    likes: int | None
    comment_count: int | None
    comments_collected: int = Field(description="Comments fetched for this video, before cleaning")


class Comment(BaseModel):
    id: str
    post_id: str
    text: str = Field(description="Emails, links and @mentions are masked")
    likes: int
    reply_count: int
    created_at: datetime


class Fan(BaseModel):
    """One person and everything they wrote, oldest first."""

    author_hash: str | None = Field(
        description="Salted hash; null when the platform gives no author id"
    )
    comments: list[Comment]


class DroppedCounts(BaseModel):
    artist_own: int = Field(default=0, description="Written by the artist or the video's uploader")
    duplicates: int = Field(default=0, description="The same person repeating the same text")
    spam: int = 0
    empty: int = 0


class Stats(BaseModel):
    fans: int
    comments: int
    dropped: DroppedCounts
    videos_scanned: int = Field(description="The artist's own videos looked at")
    concert_videos_found: int = Field(description="Search results that are really this artist")
    videos_used: int
    quota_units_used: int = Field(
        description="Out of YouTube's 10,000 a day, searches not included"
    )
    searches_used: int = Field(description="Out of YouTube's separate 100 a day")
    duration_s: float


class Collected(BaseModel):
    request_id: str
    artist_name: str
    platform: str
    via: Literal["api", "scraper"] = Field(
        default="api", description='"scraper": read with a scraping service, for the demo only'
    )
    status: Literal["done", "partial"] = Field(
        description='"partial": a step failed, see `warnings`'
    )
    generated_at: datetime
    channels: list[ChannelOut]
    posts: list[PostOut]
    fans: list[Fan] = Field(description="The people who commented, most talkative first")
    stats: Stats
    warnings: list[str]
