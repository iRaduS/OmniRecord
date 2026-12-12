"""Upload rules. Pure.

Clips mirror checkProbedClip and UPLOAD_LIMITS in packages/contracts/src/upload.ts.
Tracks mirror TRACK_LIMITS in packages/contracts/src/jobs.ts. Change both sides together.
"""

from dataclasses import dataclass
from typing import Literal

MAX_CLIP_SECONDS = 15.0
DURATION_TOLERANCE_SECONDS = 0.25
MAX_CLIP_BYTES = 200 * 1024 * 1024

MAX_TRACK_SECONDS = 15 * 60.0
MAX_TRACK_BYTES = 500 * 1024 * 1024

RejectReason = Literal["too_long", "too_large", "unreadable", "no_video_stream"]
TrackRejectReason = Literal["too_long", "too_large", "unreadable", "no_audio_stream"]


@dataclass(frozen=True)
class ProbeFacts:
    duration_s: float | None
    size_bytes: int
    has_video: bool


@dataclass(frozen=True)
class TrackFacts:
    duration_s: float | None
    size_bytes: int
    has_audio: bool


def _unreadable(duration_s: float | None) -> bool:
    return duration_s is None or duration_s != duration_s  # None or NaN


def check_probed_clip(probe: ProbeFacts) -> RejectReason | None:
    """Return why a probed clip is rejected, or None if it is accepted."""
    if not probe.has_video:
        return "no_video_stream"
    if _unreadable(probe.duration_s):
        return "unreadable"
    assert probe.duration_s is not None
    if probe.duration_s > MAX_CLIP_SECONDS + DURATION_TOLERANCE_SECONDS:
        return "too_long"
    if probe.size_bytes > MAX_CLIP_BYTES:
        return "too_large"
    return None


def check_probed_track(probe: TrackFacts) -> TrackRejectReason | None:
    """Return why a probed organizer track is rejected, or None if it is accepted."""
    if not probe.has_audio:
        return "no_audio_stream"
    if _unreadable(probe.duration_s):
        return "unreadable"
    assert probe.duration_s is not None
    if probe.duration_s > MAX_TRACK_SECONDS:
        return "too_long"
    if probe.size_bytes > MAX_TRACK_BYTES:
        return "too_large"
    return None


def max_bytes(kind: Literal["clip", "track"]) -> int:
    return MAX_CLIP_BYTES if kind == "clip" else MAX_TRACK_BYTES
