from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from analyzer.topology import ANALYZER_JOB_TYPES


class Settings(BaseSettings):
    """Environment for the analyzer. Reads the service .env, then the repo-root .env."""

    model_config = SettingsConfigDict(env_file=(".env", "../../.env"), extra="ignore")

    rabbitmq_url: str
    # Jobs in flight per process; each runs on its own worker thread.
    analyzer_prefetch: int = 1
    # Comma-separated job types this process consumes. One image serves several processes:
    # compose runs `analyzer` (media.probe, candidate.analyze) and `ingestion` (ingestion.request).
    analyzer_job_types: str = ",".join(ANALYZER_JOB_TYPES)
    max_attempts: int = 5
    log_level: str = "INFO"

    s3_endpoint: str | None = None
    s3_region: str = "us-east-1"
    s3_bucket: str = "omnirecord-media"
    s3_force_path_style: bool = True
    s3_access_key_id: str | None = None
    s3_secret_access_key: str | None = None
    # Shared environment: the no-delete worker key. Locally empty, so S3_* is used.
    worker_s3_access_key_id: str | None = None
    worker_s3_secret_access_key: str | None = None

    ffprobe_timeout_s: float = 60
    ffmpeg_timeout_s: float = 600

    # Who builds personas for ingestion.request: the deterministic stand-in, or the scrapers in
    # analyzer/ingestion/scrapers, which have their own settings (scrapers/settings.py).
    ingestion_impl: Literal["stub", "scrapers"] = "stub"

    @field_validator(
        "s3_endpoint",
        "s3_access_key_id",
        "s3_secret_access_key",
        "worker_s3_access_key_id",
        "worker_s3_secret_access_key",
        mode="before",
    )
    @classmethod
    def blank_is_none(cls, value: object) -> object:
        return None if value == "" else value

    @field_validator("analyzer_job_types")
    @classmethod
    def known_job_types(cls, value: str) -> str:
        types = [t.strip() for t in value.split(",") if t.strip()]
        unknown = sorted(set(types) - set(ANALYZER_JOB_TYPES))
        if not types or unknown:
            raise ValueError(
                f"ANALYZER_JOB_TYPES must list some of {', '.join(ANALYZER_JOB_TYPES)}"
                + (f"; unknown: {', '.join(unknown)}" if unknown else "")
            )
        return ",".join(dict.fromkeys(types))

    @property
    def job_types(self) -> tuple[str, ...]:
        return tuple(self.analyzer_job_types.split(","))

    @property
    def s3_credentials(self) -> tuple[str | None, str | None]:
        """The worker key when it is set (shared environment), else the default key."""
        if self.worker_s3_access_key_id and self.worker_s3_secret_access_key:
            return self.worker_s3_access_key_id, self.worker_s3_secret_access_key
        return self.s3_access_key_id, self.s3_secret_access_key
