"""The job message and the result message. Mirrors JobEnvelopeSchema and
AnalyzerResultMessageSchema in packages/contracts/src/jobs.ts."""

from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from pydantic import AwareDatetime, Field

from analyzer.wire import InboundModel, WireModel


class JobEnvelope(InboundModel):
    job_id: UUID
    type: str
    attempt: int = Field(ge=1)
    correlation_id: str = Field(min_length=1)
    payload: dict[str, Any] = Field(default_factory=dict)


class ResultMessage(WireModel):
    """Published once per terminal outcome as `results.analyzer.<type>` on omnirecord.events."""

    job_id: UUID
    type: str
    attempt: int = Field(ge=1)
    correlation_id: str = Field(min_length=1)
    occurred_at: AwareDatetime
    result: dict[str, Any]

    @classmethod
    def for_job(cls, envelope: JobEnvelope, result: WireModel) -> "ResultMessage":
        return cls(
            job_id=envelope.job_id,
            type=envelope.type,
            attempt=envelope.attempt,
            correlation_id=envelope.correlation_id,
            occurred_at=datetime.now(UTC),
            result=result.to_wire(),
        )
