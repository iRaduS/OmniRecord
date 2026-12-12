"""Mirrors of MediaProbePayloadSchema, MediaProbeFactsSchema and MediaProbeResultSchema
(packages/contracts/src/jobs.ts)."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, StringConstraints

from analyzer.wire import InboundModel, WireModel

Kind = Literal["clip", "track"]
RejectReason = Literal[
    "too_long",
    "too_large",
    "unreadable",
    "unsupported",
    "no_video_stream",
    "no_audio_stream",
    "upload_missing",
]
ErrorCode = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$")]


class MediaProbePayload(InboundModel):
    kind: Kind
    ref_id: UUID
    storage_key: str = Field(min_length=1)
    thumb_key: str | None = None
    proxy_key: str | None = None
    audio_key: str | None = None


class MediaProbeFacts(WireModel):
    """What ffprobe found. width/height are the displayed size, after rotation."""

    size_bytes: int = Field(ge=0)
    duration_s: float | None = Field(default=None, ge=0)
    container: str | None = None
    has_video: bool
    has_audio: bool
    video_codec: str | None = None
    audio_codec: str | None = None
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)
    rotation: Literal[0, 90, 180, 270] = 0
    fps: float | None = Field(default=None, gt=0)
    audio_sample_rate: int | None = Field(default=None, gt=0)
    audio_channels: int | None = Field(default=None, gt=0)


class MediaOutputs(WireModel):
    thumb_key: str = Field(min_length=1)
    proxy_key: str | None = None
    audio_key: str | None = None


class MediaProbeAccepted(WireModel):
    status: Literal["accepted"] = "accepted"
    kind: Kind
    ref_id: UUID
    probe: MediaProbeFacts
    outputs: MediaOutputs


class MediaProbeRejected(WireModel):
    status: Literal["rejected"] = "rejected"
    kind: Kind
    ref_id: UUID
    reason: RejectReason
    message: str
    probe: MediaProbeFacts | None = None


class MediaProbeFailed(WireModel):
    status: Literal["failed"] = "failed"
    kind: Kind | None = None
    ref_id: UUID | None = None
    code: ErrorCode
    message: str
    retryable: bool


MediaProbeResult = Annotated[
    MediaProbeAccepted | MediaProbeRejected | MediaProbeFailed, Field(discriminator="status")
]
