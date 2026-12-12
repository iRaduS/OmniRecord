"""ffprobe and ffmpeg, as subprocesses.

Parsing and error classification are pure functions; the run_* functions do the I/O. A failure
whose stderr shows the input itself is bad raises MediaRejected (the job must not retry); any other
failure, including a timeout, raises MediaToolError and goes through the retry policy.
"""

import json
import math
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from analyzer.media.models import MediaProbeFacts

# Long side of the browser proxy and of thumbnails, in pixels.
PROXY_LONG_SIDE = 720
THUMB_LONG_SIDE = 640
PROXY_MAX_FPS = 30
TARGET_LUFS = -14


class MediaToolError(Exception):
    """ffprobe/ffmpeg failed for a reason that may go away (timeout, resources): retry."""


class MediaRejected(Exception):
    """The input itself is bad. `reason` is `unreadable` or `unsupported`."""

    def __init__(self, reason: Literal["unreadable", "unsupported"], message: str):
        super().__init__(message)
        self.reason = reason


# stderr patterns that mean the input is bad, not that the machine had a bad day. Kept narrow on
# purpose: anything unrecognized is retried, so a bug in our own arguments never rejects good clips.
_UNREADABLE = re.compile(
    r"Invalid data found when processing input|moov atom not found|EBML header parsing failed"
    r"|could not find codec parameters|does not contain any stream|End of file",
    re.IGNORECASE,
)
_UNSUPPORTED = re.compile(
    r"Decoder \(codec [^)]*\) not found|Unknown decoder|Decoding requested, but no decoder",
    re.IGNORECASE,
)


def classify_probe_failure(stderr: str) -> Literal["unreadable", "unsupported"] | None:
    """Why ffprobe could not read an input, or None if it looks transient. Pure."""
    if _UNSUPPORTED.search(stderr):
        return "unsupported"
    if _UNREADABLE.search(stderr):
        return "unreadable"
    return None


def classify_transcode_failure(stderr: str) -> Literal["unreadable", "unsupported"] | None:
    """Why ffmpeg could not decode an input ffprobe already read, or None if transient. Pure."""
    if _UNSUPPORTED.search(stderr):
        return "unsupported"
    if re.search(r"Invalid data found when processing input", stderr, re.IGNORECASE):
        return "unreadable"
    return None


def _last_lines(stderr: str, n: int = 3) -> str:
    lines = [line.strip() for line in stderr.strip().splitlines() if line.strip()]
    return " | ".join(lines[-n:])[:400] or "no output"


def _run(
    argv: list[str],
    timeout_s: float,
    classify: Callable[[str], Literal["unreadable", "unsupported"] | None],
) -> subprocess.CompletedProcess[str]:
    try:
        completed = subprocess.run(
            argv, capture_output=True, text=True, timeout=timeout_s, check=False
        )
    except subprocess.TimeoutExpired as error:
        raise MediaToolError(f"{argv[0]} timed out after {timeout_s:.0f} s") from error
    except FileNotFoundError as error:
        raise MediaToolError(f"{argv[0]} is not installed") from error
    if completed.returncode != 0:
        reason = classify(completed.stderr)
        detail = f"{argv[0]} exited {completed.returncode}: {_last_lines(completed.stderr)}"
        if reason is not None:
            raise MediaRejected(reason, detail)
        raise MediaToolError(detail)
    return completed


# -- ffprobe -----------------------------------------------------------------------------------


def run_ffprobe(path: Path, timeout_s: float) -> dict[str, Any]:
    completed = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        timeout_s,
        classify_probe_failure,
    )
    try:
        return json.loads(completed.stdout or "{}")
    except json.JSONDecodeError as error:
        raise MediaRejected("unreadable", "ffprobe printed no usable JSON") from error


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _rate(value: Any) -> float | None:
    try:
        rate = Fraction(str(value))
    except (ValueError, ZeroDivisionError):
        return None
    return round(float(rate), 3) if rate > 0 else None


def _clockwise_rotation(stream: dict[str, Any]) -> Literal[0, 90, 180, 270]:
    """Degrees a player rotates the picture clockwise. ffprobe's display matrix `rotation` is
    counter-clockwise; the legacy `rotate` tag is clockwise."""
    degrees: float | None = None
    for side_data in stream.get("side_data_list") or []:
        if side_data.get("side_data_type") == "Display Matrix" and "rotation" in side_data:
            degrees = -float(side_data["rotation"])
            break
    if degrees is None:
        tag = (stream.get("tags") or {}).get("rotate")
        degrees = float(tag) if tag not in (None, "") else 0.0
    quarter = int(round(degrees / 90.0)) % 4
    return (0, 90, 180, 270)[quarter]  # type: ignore[return-value]


def _is_picture(stream: dict[str, Any]) -> bool:
    """A real video stream, not cover art attached to an audio file."""
    if stream.get("codec_type") != "video":
        return False
    return not (stream.get("disposition") or {}).get("attached_pic")


def parse_probe(data: dict[str, Any], size_bytes: int) -> MediaProbeFacts:
    """Turn ffprobe's JSON into contract facts. Pure."""
    streams: list[dict[str, Any]] = data.get("streams") or []
    fmt: dict[str, Any] = data.get("format") or {}
    video = next((s for s in streams if _is_picture(s)), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration = _number(fmt.get("duration"))
    if duration is None:
        durations = [_number(s.get("duration")) for s in (video, audio) if s]
        duration = max((d for d in durations if d is not None), default=None)

    width = height = None
    rotation: Literal[0, 90, 180, 270] = 0
    fps = None
    if video:
        rotation = _clockwise_rotation(video)
        width, height = video.get("width") or None, video.get("height") or None
        if rotation in (90, 270):
            width, height = height, width
        fps = _rate(video.get("avg_frame_rate")) or _rate(video.get("r_frame_rate"))

    return MediaProbeFacts(
        size_bytes=size_bytes,
        duration_s=round(duration, 3) if duration is not None else None,
        container=fmt.get("format_name") or None,
        has_video=video is not None,
        has_audio=audio is not None,
        video_codec=video.get("codec_name") if video else None,
        audio_codec=audio.get("codec_name") if audio else None,
        width=width,
        height=height,
        rotation=rotation,
        fps=fps,
        audio_sample_rate=int(audio["sample_rate"]) if audio and audio.get("sample_rate") else None,
        audio_channels=audio.get("channels") or None if audio else None,
    )


# -- ffmpeg outputs ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Commands:
    """ffmpeg argument lists. Pure, so tests can read them."""

    @staticmethod
    def thumbnail(source: Path, target: Path, at_s: float) -> list[str]:
        # Input seeking is fast; autorotate (on by default) makes phone clips upright.
        scale = (
            f"scale=w='min({THUMB_LONG_SIDE},iw)':h='min({THUMB_LONG_SIDE},ih)'"
            ":force_original_aspect_ratio=decrease:force_divisible_by=2"
        )
        return [
            *_FFMPEG,
            "-ss",
            f"{at_s:.3f}",
            "-i",
            str(source),
            "-frames:v",
            "1",
            "-vf",
            scale,
            "-q:v",
            "4",
            "-f",
            "image2",
            "-c:v",
            "mjpeg",
            str(target),
        ]

    @staticmethod
    def waveform(source: Path, target: Path) -> list[str]:
        return [
            *_FFMPEG,
            "-i",
            str(source),
            "-filter_complex",
            f"[0:a:0]aformat=channel_layouts=mono,showwavespic=s={THUMB_LONG_SIDE}x160"
            ":colors=0xe8e8e8,format=yuvj420p[w]",
            "-map",
            "[w]",
            "-frames:v",
            "1",
            "-f",
            "image2",
            "-c:v",
            "mjpeg",
            str(target),
        ]

    @staticmethod
    def proxy(source: Path, target: Path, has_audio: bool) -> list[str]:
        scale = (
            f"scale=w='min({PROXY_LONG_SIDE},iw)':h='min({PROXY_LONG_SIDE},ih)'"
            ":force_original_aspect_ratio=decrease:force_divisible_by=2,format=yuv420p"
        )
        audio = ["-map", "0:a:0", "-c:a", "aac", "-b:a", "96k", "-ac", "2"] if has_audio else []
        return [
            *_FFMPEG,
            "-i",
            str(source),
            "-map",
            "0:v:0",
            *audio,
            "-vf",
            scale,
            "-fpsmax",
            str(PROXY_MAX_FPS),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "28",
            "-profile:v",
            "main",
            "-movflags",
            "+faststart",
            "-map_metadata",
            "-1",
            "-f",
            "mp4",
            str(target),
        ]

    @staticmethod
    def normalized_audio(source: Path, target: Path) -> list[str]:
        return [
            *_FFMPEG,
            "-i",
            str(source),
            "-map",
            "0:a:0",
            "-af",
            f"loudnorm=I={TARGET_LUFS}:TP=-1.5:LRA=11",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            "-map_metadata",
            "-1",
            "-f",
            "mp4",
            str(target),
        ]


_FFMPEG = ["ffmpeg", "-hide_banner", "-nostdin", "-v", "error", "-y"]


def run_ffmpeg(argv: list[str], timeout_s: float) -> None:
    _run(argv, timeout_s, classify_transcode_failure)
