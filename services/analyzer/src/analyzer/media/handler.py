"""The media.probe job: download, ffprobe, apply the upload rules, write the outputs next to the
source, report.

Idempotent: outputs are pure functions of the source object. Each output carries the source's
ETag in its `source-etag` metadata, and a redelivered job reuses outputs whose ETag still matches.
"""

import logging
import posixpath
import tempfile
from pathlib import Path

from pydantic import ValidationError

from analyzer.envelope import JobEnvelope
from analyzer.jobs import JobContext, NonRetryableJobError
from analyzer.media.ffmpeg import Commands, MediaRejected, parse_probe, run_ffmpeg, run_ffprobe
from analyzer.media.models import (
    Kind,
    MediaOutputs,
    MediaProbeAccepted,
    MediaProbeFacts,
    MediaProbeFailed,
    MediaProbePayload,
    MediaProbeRejected,
    RejectReason,
)
from analyzer.storage import ObjectInfo, check_key
from analyzer.validation import (
    DURATION_TOLERANCE_SECONDS,
    MAX_CLIP_SECONDS,
    MAX_TRACK_SECONDS,
    ProbeFacts,
    TrackFacts,
    check_probed_clip,
    check_probed_track,
    max_bytes,
)
from analyzer.wire import WireModel

log = logging.getLogger("analyzer.media")
SOURCE_ETAG = "source-etag"


def output_keys(payload: MediaProbePayload) -> MediaOutputs:
    """Where the outputs go: the payload's keys, else next to the source. Pure.

    clips/{clipId}/original.mov  →  clips/{clipId}/thumb.jpg, clips/{clipId}/proxy.mp4
    track/{trackId}.wav          →  track/{trackId}.thumb.jpg, track/{trackId}.normalized.m4a
    """
    source = payload.storage_key
    if payload.kind == "clip":
        folder = posixpath.dirname(source)
        thumb = payload.thumb_key or posixpath.join(folder, "thumb.jpg")
        proxy = payload.proxy_key or posixpath.join(folder, "proxy.mp4")
        keys = MediaOutputs(thumb_key=thumb, proxy_key=proxy)
    else:
        stem = posixpath.splitext(source)[0]
        thumb = payload.thumb_key or f"{stem}.thumb.jpg"
        audio = payload.audio_key or f"{stem}.normalized.m4a"
        keys = MediaOutputs(thumb_key=thumb, audio_key=audio)
    for key in (keys.thumb_key, keys.proxy_key, keys.audio_key):
        if key is not None:
            check_key(key)
            if key == source:
                raise ValueError(f"output key {key!r} would overwrite the source")
    return keys


def check(kind: Kind, facts: MediaProbeFacts) -> RejectReason | None:
    if kind == "clip":
        return check_probed_clip(ProbeFacts(facts.duration_s, facts.size_bytes, facts.has_video))
    return check_probed_track(TrackFacts(facts.duration_s, facts.size_bytes, facts.has_audio))


def describe(reason: RejectReason, kind: Kind, size_bytes: int, duration_s: float | None) -> str:
    """A sentence an organizer can read. Pure."""
    duration = f"{duration_s:.1f} s" if duration_s is not None else "of unknown length"
    limit_s = MAX_CLIP_SECONDS + DURATION_TOLERANCE_SECONDS if kind == "clip" else MAX_TRACK_SECONDS
    size_mb = f"{size_bytes / 1_048_576:.0f} MB"
    return {
        "too_long": f"The {kind} is {duration} long; the limit is {limit_s:g} s.",
        "too_large": f"The {kind} is {size_mb}; the limit is {max_bytes(kind) // 1_048_576} MB.",
        "unreadable": f"The {kind} file is damaged or not a media file.",
        "unsupported": f"The {kind} uses a format we can't decode.",
        "no_video_stream": "The clip has no video, only sound.",
        "no_audio_stream": "The track has no audio.",
        "upload_missing": f"The {kind} file is not in storage.",
    }[reason]


def _payload(envelope: JobEnvelope) -> MediaProbePayload:
    try:
        payload = MediaProbePayload.from_wire(envelope.payload)
        output_keys(payload)
    except (ValidationError, ValueError) as error:
        raise NonRetryableJobError(
            f"invalid media.probe payload: {error}", code="invalid_payload"
        ) from error
    return payload


def media_probe_failed(
    envelope: JobEnvelope, code: str, message: str, retryable: bool
) -> MediaProbeFailed:
    try:
        payload = MediaProbePayload.from_wire(envelope.payload)
        kind, ref_id = payload.kind, payload.ref_id
    except ValidationError:
        kind, ref_id = None, None
    return MediaProbeFailed(
        kind=kind, ref_id=ref_id, code=code, message=message, retryable=retryable
    )


def media_probe(envelope: JobEnvelope, ctx: JobContext) -> WireModel:
    payload = _payload(envelope)
    keys = output_keys(payload)
    kind = payload.kind

    def rejected(
        reason: RejectReason, facts: MediaProbeFacts | None, size_bytes: int = 0
    ) -> MediaProbeRejected:
        log.info("%s rejected: %s", kind, reason)
        size = facts.size_bytes if facts else size_bytes
        duration = facts.duration_s if facts else None
        return MediaProbeRejected(
            kind=kind,
            ref_id=payload.ref_id,
            reason=reason,
            message=describe(reason, kind, size, duration),
            probe=facts,
        )

    source = ctx.storage.head(payload.storage_key)
    if source is None:
        return rejected("upload_missing", None)
    if source.size > max_bytes(kind):
        # Not worth downloading; the API's HEAD check should have caught it already.
        return rejected("too_large", None, source.size)

    with tempfile.TemporaryDirectory(prefix="probe-") as tmp:
        workdir = Path(tmp)
        ext = posixpath.splitext(payload.storage_key)[1][:8] or ".bin"
        local = workdir / f"source{ext}"
        ctx.storage.download(payload.storage_key, local)

        facts: MediaProbeFacts | None = None
        try:
            facts = parse_probe(run_ffprobe(local, ctx.settings.ffprobe_timeout_s), source.size)
            reason = check(kind, facts)
            if reason is not None:
                return rejected(reason, facts)
            outputs = _write_outputs(ctx, payload, keys, source, local, facts, workdir)
        except MediaRejected as error:
            # Corrupt or undecodable: no retry, a rejected result, and a DLQ copy to inspect.
            raise NonRetryableJobError(
                str(error), code=error.reason, result=rejected(error.reason, facts, source.size)
            ) from error

    log.info(
        "%s accepted: %.1f s, %sx%s, rotation %d",
        kind,
        facts.duration_s or 0,
        facts.width,
        facts.height,
        facts.rotation,
    )
    return MediaProbeAccepted(kind=kind, ref_id=payload.ref_id, probe=facts, outputs=outputs)


def _write_outputs(
    ctx: JobContext,
    payload: MediaProbePayload,
    keys: MediaOutputs,
    source: ObjectInfo,
    local: Path,
    facts: MediaProbeFacts,
    workdir: Path,
) -> MediaOutputs:
    timeout = ctx.settings.ffmpeg_timeout_s

    def produce(key: str, filename: str, content_type: str, argv_for) -> None:
        existing = ctx.storage.head(key)
        if existing and source.etag and existing.metadata.get(SOURCE_ETAG) == source.etag:
            log.info("reusing %s from an earlier attempt", filename)
            return
        target = workdir / filename
        run_ffmpeg(argv_for(target), timeout)
        if not target.is_file() or target.stat().st_size == 0:
            raise MediaRejected("unsupported", f"ffmpeg produced no {filename}")
        ctx.storage.upload_file(target, key, content_type, {SOURCE_ETAG: source.etag})

    if payload.kind == "clip":
        at_s = min(1.0, (facts.duration_s or 0) / 3)
        produce(
            keys.thumb_key, "thumb.jpg", "image/jpeg", lambda t: Commands.thumbnail(local, t, at_s)
        )
        assert keys.proxy_key is not None
        produce(
            keys.proxy_key,
            "proxy.mp4",
            "video/mp4",
            lambda t: Commands.proxy(local, t, facts.has_audio),
        )
    else:
        produce(keys.thumb_key, "thumb.jpg", "image/jpeg", lambda t: Commands.waveform(local, t))
        assert keys.audio_key is not None
        produce(
            keys.audio_key,
            "normalized.m4a",
            "audio/mp4",
            lambda t: Commands.normalized_audio(local, t),
        )
    return keys
