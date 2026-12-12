"""Settings of the scrapers, from the service .env and the repo-root .env (see .env.example)."""

from typing import Literal

from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from analyzer.ingestion.errors import IngestionError


class ScraperSettings(BaseSettings):
    """One field per environment variable (same name, upper case). Empty means unset."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../../.env"), env_ignore_empty=True, extra="ignore", frozen=True
    )

    youtube_api_key: SecretStr = Field(min_length=1)
    # Turns commenter ids into hashes. The same salt gives the same person the same hash.
    anon_salt: SecretStr = Field(min_length=1)
    youtube_max_videos: int = Field(default=15, ge=1)
    youtube_max_comments: int = Field(default=1500, ge=1)
    youtube_uploads_scan: int = Field(default=200, ge=1)
    youtube_song_scan: int = Field(default=500, ge=1)
    youtube_min_video_comments: int = Field(default=20, ge=0)
    youtube_concert_searches: int = Field(default=2, ge=0, le=5)
    youtube_max_concert_videos: int = Field(default=15, ge=1)
    youtube_max_concert_comments: int = Field(default=1000, ge=1)
    youtube_timeout_s: float = Field(default=20, gt=0)

    # "apify" reads the artist's public comments on TikTok or Instagram with a scraping service. For
    # the demo only: in the product, the artist connects their own accounts (ADR-0010).
    tiktok_source: Literal["off", "apify"] = "off"
    tiktok_posts_scan: int = Field(default=20, ge=1)
    tiktok_max_posts: int = Field(default=10, ge=1)
    tiktok_max_comments: int = Field(default=300, ge=1)
    tiktok_min_post_comments: int = Field(default=20, ge=0)
    instagram_source: Literal["off", "apify"] = "off"
    instagram_posts_scan: int = Field(default=30, ge=1)
    # Apify's free plan gives 15 comments per post, so this reads few from many posts.
    instagram_max_posts: int = Field(default=15, ge=1)
    instagram_max_comments: int = Field(default=225, ge=1)
    instagram_min_post_comments: int = Field(default=10, ge=0)
    apify_token: SecretStr | None = None
    # Two or three runs per platform and press: the account, its posts, their comments.
    apify_max_usd_per_run: float = Field(default=0.75, gt=0)
    apify_time_limit_s: float = Field(default=300, gt=0)

    review_backend: Literal["codex", "anthropic", "openai"] = "codex"
    review_model: str | None = None
    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    # How many people the AI reads from each platform, picked at random. 0 reads everyone.
    review_people: int = Field(default=300, ge=0)
    review_people_per_call: int = Field(default=25, ge=1)
    review_calls_at_once: int = Field(default=4, ge=1)
    review_call_timeout_s: float = Field(default=180, gt=0)
    # RabbitMQ takes a job back after 30 minutes, so stop asking well before that.
    review_time_limit_s: float = Field(default=900, gt=0)


def load_settings() -> ScraperSettings:
    try:
        return ScraperSettings()  # type: ignore[call-arg]
    except ValidationError as error:
        # Names only: the message would hold the values, and these are secrets.
        names = sorted({str(e["loc"][0]).upper() for e in error.errors(include_input=False)})
        raise IngestionError(
            "not_configured", f"Missing or invalid settings: {', '.join(names)}."
        ) from None
