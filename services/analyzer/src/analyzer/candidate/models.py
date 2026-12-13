"""Mirrors of CandidateAnalyzePayloadSchema, CandidateAnalyzeResultSchema and CandidateDossierSchema
in packages/contracts/src (jobs.ts, swarm.ts). Change both sides together."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field

from analyzer.wire import InboundModel, WireModel

QualityLabel = Literal["sharp", "soft", "steady", "shaky", "dark", "well-lit", "blown-out"]
Unit = Annotated[float, Field(ge=0, le=1)]


class CandidateAnalyzePayload(InboundModel):
    candidate_id: UUID
    video_key: str = Field(min_length=1)
    edl_key: str | None = None
    output_prefix: str = Field(min_length=1)


class ShotQuality(WireModel):
    sharpness: Unit
    exposure: Unit
    blown_highlights: Unit
    shake: Unit
    vertical: bool
    labels: list[QualityLabel]


class DossierShot(WireModel):
    n: int = Field(ge=1)
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    # Explicit null on the wire: the zod schema has `.nullable()`, not `.optional()`.
    clip_id: UUID | None
    kind: Literal["fan", "generated"]
    quality: ShotQuality
    frames: list[str] = Field(max_length=4)


class Rise(WireModel):
    t: float = Field(ge=0)
    strength: Unit


class DossierAudio(WireModel):
    lufs: float
    clipping_ratio: Unit
    energy_half_sec: list[Unit]
    tempo_bpm: float | None = Field(default=None, gt=0)
    beats_s: list[Annotated[float, Field(ge=0)]]
    rises: list[Rise]
    cuts_on_beat: Unit


class Contributors(WireModel):
    distinct_clips: int = Field(ge=0)
    distinct_submissions: int = Field(ge=0)


class CandidateDossier(WireModel):
    duration_s: float = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fps: float = Field(gt=0)
    shots: list[DossierShot] = Field(min_length=1)
    audio: DossierAudio
    contributors: Contributors

    def to_json(self) -> dict:
        # Keep the nullable fields (clipId, tempoBpm) as explicit nulls.
        return self.model_dump(mode="json", by_alias=True)


class CandidateAnalyzed(WireModel):
    status: Literal["analyzed"] = "analyzed"
    candidate_id: UUID
    dossier_key: str
    shots: int = Field(ge=1)
    duration_s: float = Field(gt=0)


class CandidateAnalyzeFailed(WireModel):
    status: Literal["failed"] = "failed"
    candidate_id: UUID | None = None
    code: str
    message: str
    retryable: bool
