"""OmniRecord OmniMix-1 contract (OmniRecord ``docs/contracts/omnimix.md``): request model and errors.

v0.1 sends one ``track``; v0.2 sends ``tracks`` (1-5 songs, each with the platform's ``trackId``) and gets an EDL whose
``audio`` lists which song leads when and every transition between songs.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

CONTRACT_VERSIONS = ("0.1", "0.2")
MAX_TRACKS = 5
SUPPORTED_ASPECTS = ("16:9",)
EXT_BY_MIME = {
    "video/mp4": "mp4", "video/quicktime": "mov", "video/webm": "webm", "video/x-matroska": "mkv",
    "audio/wav": "wav", "audio/x-wav": "wav", "audio/flac": "flac", "audio/mpeg": "mp3", "audio/mp4": "m4a",
    "audio/x-m4a": "m4a", "audio/aac": "aac", "audio/ogg": "ogg",
}


class EventIn(BaseModel):
    id: UUID
    artist: str
    title: str
    venue: Optional[str] = None
    city: Optional[str] = None
    date: Optional[str] = None


class TrackIn(BaseModel):
    trackId: Optional[UUID] = None
    url: str
    filename: str
    mime: str
    durationS: float = Field(gt=0)
    sha256: Optional[str] = None


class ClipIn(BaseModel):
    clipId: UUID
    url: str
    mime: str
    durationS: float = Field(gt=0, le=15.25)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fps: float = Field(gt=0)
    rotation: int = 0
    sha256: Optional[str] = None
    submissionId: UUID


class UploadIn(BaseModel):
    index: int = Field(ge=0)
    videoPutUrl: str
    edlPutUrl: str


class OutputIn(BaseModel):
    candidates: int = Field(ge=1, le=20)
    targetDurationS: float = Field(gt=0)
    aspect: Literal["9:16", "16:9", "1:1"]
    uploads: List[UploadIn] = Field(min_length=1)

    @model_validator(mode="after")
    def _one_upload_per_candidate(self) -> "OutputIn":
        if sorted(u.index for u in self.uploads) != list(range(self.candidates)):
            raise ValueError("output.uploads must hold exactly one entry per candidate index 0..candidates-1")
        return self


class JobRequest(BaseModel):
    contractVersion: Literal["0.1", "0.2"]
    jobId: UUID
    event: EventIn
    track: Optional[TrackIn] = None
    tracks: Optional[List[TrackIn]] = Field(default=None, min_length=1, max_length=MAX_TRACKS)
    clips: List[ClipIn] = Field(min_length=1)
    output: OutputIn
    callbackUrl: Optional[str] = None
    urlsExpireAt: datetime

    @model_validator(mode="after")
    def _tracks_by_version(self) -> "JobRequest":
        if self.contractVersion == "0.1" and self.track is None:
            raise ValueError("contract 0.1 needs track")
        if self.contractVersion == "0.2":
            ids = [t.trackId for t in self.tracks or []]
            if not ids or None in ids:
                raise ValueError("contract 0.2 needs tracks, each with a trackId")
            if len(set(ids)) != len(ids):
                raise ValueError("trackIds must be unique")
        return self

    @model_validator(mode="after")
    def _known_media(self) -> "JobRequest":
        unknown = {c.mime for c in self.clips if c.mime.lower() not in EXT_BY_MIME}
        unknown |= {t.mime for t in self.songs if t.mime.lower() not in EXT_BY_MIME}
        if unknown:
            raise ValueError(f"unsupported media types: {sorted(unknown)}")
        return self

    @property
    def songs(self) -> List[TrackIn]:
        """The event's songs, whichever contract version sent them."""
        return list(self.tracks) if self.tracks else [self.track]

    def upload(self, index: int) -> UploadIn:
        return next(u for u in self.output.uploads if u.index == index)


def fingerprint(req: JobRequest) -> str:
    """What makes two submissions the same job: inputs and output spec, not the (re-presigned) URLs."""
    key = {
        "jobId": str(req.jobId),
        "tracks": sorted([str(t.trackId), t.filename, t.sha256 or "", round(t.durationS, 2)] for t in req.songs),
        "clips": sorted(str(c.clipId) for c in req.clips),
        "output": [req.output.candidates, round(req.output.targetDurationS, 2), req.output.aspect],
    }
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()


def error(code: str, message: str, retryable: bool = False) -> Dict[str, Any]:
    return {"error": {"code": code, "message": message, "retryable": retryable}}


def describe(exc: Exception) -> str:
    """Validation errors as ``path: message`` lines, never echoing values."""
    errors = getattr(exc, "errors", None)
    if not callable(errors):
        return str(exc)[:300]
    return "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in errors()[:5])
