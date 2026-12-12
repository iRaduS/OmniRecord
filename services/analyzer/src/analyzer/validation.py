"""Upload rules. Mirror of checkProbedClip in packages/contracts/src/upload.ts."""

from dataclasses import dataclass
from typing import Literal

MAX_CLIP_SECONDS = 15.0
DURATION_TOLERANCE_SECONDS = 0.25
MAX_CLIP_BYTES = 200 * 1024 * 1024

RejectReason = Literal["too_long", "too_large", "unreadable", "no_video_stream"]


@dataclass(frozen=True)
class ProbeFacts:
    duration_s: float | None
    size_bytes: int
    has_video: bool


def check_probed_clip(probe: ProbeFacts) -> RejectReason | None:
    """Return why a probed clip is rejected, or None if it is accepted."""
    if not probe.has_video:
        return "no_video_stream"
    if probe.duration_s is None or probe.duration_s != probe.duration_s:  # None or NaN
        return "unreadable"
    if probe.duration_s > MAX_CLIP_SECONDS + DURATION_TOLERANCE_SECONDS:
        return "too_long"
    if probe.size_bytes > MAX_CLIP_BYTES:
        return "too_large"
    return None
