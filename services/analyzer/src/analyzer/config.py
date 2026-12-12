from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment for the analyzer. Reads the service .env, then the repo-root .env."""

    model_config = SettingsConfigDict(env_file=(".env", "../../.env"), extra="ignore")

    rabbitmq_url: str
    analyzer_prefetch: int = 1
    max_attempts: int = 5
    log_level: str = "INFO"

    s3_endpoint: str | None = None
    s3_region: str = "us-east-1"
    s3_bucket: str = "omnirecord-media"
    s3_force_path_style: bool = True
    s3_access_key_id: str | None = None
    s3_secret_access_key: str | None = None

    @field_validator("s3_endpoint", "s3_access_key_id", "s3_secret_access_key", mode="before")
    @classmethod
    def blank_is_none(cls, value: object) -> object:
        return None if value == "" else value
