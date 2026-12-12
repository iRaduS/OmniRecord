"""The job message. Mirrors JobEnvelopeSchema in packages/contracts/src/jobs.ts
(JSON Schema: packages/contracts/dist/json-schema/job-envelope.json)."""

from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


class JobEnvelope(BaseModel):
    jobId: UUID  # noqa: N815 (wire format is camelCase)
    type: str
    attempt: int = Field(ge=1)
    correlationId: str = Field(min_length=1)  # noqa: N815
    payload: dict[str, Any] = Field(default_factory=dict)
