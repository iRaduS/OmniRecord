"""candidate.analyze: download one OmniMix candidate, measure it, write the dossier and stills.

Output under the payload's `outputPrefix`: `dossier.json` (CandidateDossierSchema), `poster.jpg`
and `frames/<shot>-<k>.jpg`. Shots come from the EDL when OmniMix wrote one, else from
detected cuts.
"""

import json
import logging
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from analyzer.candidate import measure, tools
from analyzer.candidate.models import (
    CandidateAnalyzed,
    CandidateAnalyzeFailed,
    CandidateAnalyzePayload,
    CandidateDossier,
    Contributors,
    DossierAudio,
    DossierShot,
    Rise,
    ShotQuality,
)
from analyzer.envelope import JobEnvelope
from analyzer.jobs import JobContext, NonRetryableJobError
from analyzer.media.ffmpeg import MediaRejected, parse_probe, run_ffprobe
from analyzer.storage import check_key

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class EdlShot:
    start: float
    end: float
    kind: str
    clip_id: uuid.UUID | None


def _payload(envelope: JobEnvelope) -> CandidateAnalyzePayload:
    try:
        payload = CandidateAnalyzePayload.from_wire(envelope.payload)
        check_key(payload.output_prefix.rstrip("/"))
    except (ValidationError, ValueError) as error:
        raise NonRetryableJobError(
            f"invalid candidate.analyze payload: {error}", code="invalid_payload"
        ) from error
    return payload


def candidate_analyze_failed(
    envelope: JobEnvelope, code: str, message: str, retryable: bool
) -> CandidateAnalyzeFailed:
    try:
        candidate_id = CandidateAnalyzePayload.from_wire(envelope.payload).candidate_id
    except ValidationError:
        candidate_id = None
    return CandidateAnalyzeFailed(
        candidate_id=candidate_id, code=code, message=message, retryable=retryable
    )


def read_edl(data: Any, duration_s: float) -> list[EdlShot]:
    """The EDL's shots in playback order, clamped to the video; [] when unusable."""
    if not isinstance(data, dict) or not isinstance(data.get("shots"), list):
        return []
    shots: list[EdlShot] = []
    for raw in data["shots"]:
        try:
            start, end = float(raw["start"]), min(float(raw["end"]), duration_s)
        except (KeyError, TypeError, ValueError):
            return []
        if end <= start:
            continue
        try:
            clip = uuid.UUID(str(raw.get("clipId"))) if raw.get("clipId") else None
        except ValueError:
            clip = None
        kind = "generated" if raw.get("kind") == "generated" else "fan"
        shots.append(EdlShot(start, end, kind, None if kind == "generated" else clip))
    shots.sort(key=lambda s: s.start)
    if any(b.start < a.end - 0.05 for a, b in zip(shots, shots[1:], strict=False)):
        return []
    return shots


def candidate_analyze(envelope: JobEnvelope, ctx: JobContext) -> CandidateAnalyzed:
    payload = _payload(envelope)
    prefix = payload.output_prefix.rstrip("/")
    timeout = ctx.settings.ffmpeg_timeout_s
    source = ctx.storage.head(payload.video_key)
    if source is None:
        raise NonRetryableJobError("the candidate video is not in the bucket", code="video_missing")

    with tempfile.TemporaryDirectory(prefix="candidate-") as tmp:
        work = Path(tmp)
        local = work / "candidate.mp4"
        ctx.storage.download(payload.video_key, local)
        try:
            facts = parse_probe(run_ffprobe(local, ctx.settings.ffprobe_timeout_s), source.size)
            if not facts.has_video or not facts.duration_s or not facts.width or not facts.height:
                raise NonRetryableJobError("the candidate has no video stream", code="no_video")
            edl: list[EdlShot] = []
            if payload.edl_key:
                raw = ctx.storage.get_bytes(payload.edl_key)
                try:
                    edl = read_edl(json.loads(raw), facts.duration_s) if raw else []
                except json.JSONDecodeError:
                    edl = []
                if not edl:
                    log.warning("EDL unusable, detecting cuts instead")
            dossier, stills = analyze_file(local, facts, edl, work, timeout)
            poster = work / "poster.jpg"
            tools.poster(local, facts.duration_s * 0.3, poster, timeout)
        except MediaRejected as error:
            raise NonRetryableJobError(str(error), code=error.reason) from error

        for rel, path in stills:
            ctx.storage.upload_file(path, f"{prefix}/{rel}", "image/jpeg")
        if poster.exists():
            ctx.storage.upload_file(poster, f"{prefix}/poster.jpg", "image/jpeg")
        dossier_key = f"{prefix}/dossier.json"
        ctx.storage.put_bytes(
            dossier_key, json.dumps(dossier.to_json()).encode(), "application/json"
        )

    log.info(
        "candidate analysed: %.1f s, %d shots, %s BPM, %.0f%% cuts on the beat",
        dossier.duration_s,
        len(dossier.shots),
        dossier.audio.tempo_bpm,
        dossier.audio.cuts_on_beat * 100,
    )
    return CandidateAnalyzed(
        candidate_id=payload.candidate_id,
        dossier_key=dossier_key,
        shots=len(dossier.shots),
        duration_s=dossier.duration_s,
    )


def analyze_file(
    local: Path, facts: Any, edl: list[EdlShot], work: Path, timeout: float
) -> tuple[CandidateDossier, list[tuple[str, Path]]]:
    duration = float(facts.duration_s)
    fps = float(facts.fps or 30)

    stats = measure.frame_stats(tools.gray_frames(local, timeout))
    if edl:
        spans = [(s.start, s.end) for s in edl]
    else:
        cuts = measure.detect_cuts([s.diff for s in stats], tools.ANALYSIS_FPS)
        spans = measure.shots_from_cuts([i / tools.ANALYSIS_FPS for i, _ in cuts], duration)
    blur = tools.blur_track(local, work, timeout)

    inputs: list[measure.ShotQualityInput] = []
    for start, end in spans:
        a = int(start * tools.ANALYSIS_FPS)
        b = max(a + 1, int(end * tools.ANALYSIS_FPS))
        rows = stats[a:b]
        steady_part = rows[2:] if len(rows) > 3 else []
        blurs = [v for t, v in blur if start <= t < end]
        inputs.append(
            measure.ShotQualityInput(
                exposure=sum(r.exposure for r in rows) / len(rows) if rows else 0.5,
                blown=sum(r.blown for r in rows) / len(rows) if rows else 0.0,
                motion=sum(r.diff for r in steady_part) / len(steady_part) if steady_part else None,
                blur=sum(blurs) / len(blurs) if blurs else None,
            )
        )
    quality = measure.shot_quality(inputs)

    # Keyframes: frames/<shot>-<k>.jpg, relative to the analysis prefix.
    times: list[float] = []
    bounds: list[tuple[float, float]] = []
    names: list[str] = []
    for n, (start, end) in enumerate(spans, start=1):
        for k, t in enumerate(measure.keyframe_times(start, end), start=1):
            times.append(t)
            bounds.append((start, end))
            names.append(f"frames/{n}-{k}.jpg")
    paths = tools.extract_stills(local, bounds, times, work / "stills", timeout)
    stills = list(zip(names, paths, strict=False)) if len(paths) == len(names) else []
    if not stills:
        log.warning("keyframes could not be matched to shots (%d of %d)", len(paths), len(names))
    have = {name for name, _ in stills}

    shots = [
        DossierShot(
            n=n,
            start=round(start, 3),
            end=round(end, 3),
            clip_id=edl[n - 1].clip_id if edl else None,
            kind=edl[n - 1].kind if edl else "fan",  # type: ignore[arg-type]
            quality=ShotQuality(
                sharpness=q.sharpness,
                exposure=q.exposure,
                blown_highlights=q.blown_highlights,
                shake=q.shake,
                vertical=facts.height > facts.width,
                labels=q.labels,  # type: ignore[arg-type]
            ),
            frames=[f for f in (f"frames/{n}-{k}.jpg" for k in (1, 2)) if f in have],
        )
        for n, ((start, end), q) in enumerate(zip(spans, quality, strict=True), start=1)
    ]

    audio = measure_audio(local, duration, [s for s, _ in spans[1:]], timeout)
    clips = {s.clip_id for s in edl if s.clip_id}
    dossier = CandidateDossier(
        duration_s=round(duration, 3),
        width=int(facts.width),
        height=int(facts.height),
        fps=round(fps, 3),
        shots=shots,
        audio=audio,
        contributors=Contributors(distinct_clips=len(clips), distinct_submissions=len(clips)),
    )
    return dossier, stills


def measure_audio(
    local: Path, duration: float, cut_times: list[float], timeout: float
) -> DossierAudio:
    samples = tools.mono_samples(local, timeout)
    rate = tools.AUDIO_RATE
    if len(samples) < rate:
        return DossierAudio(
            lufs=-70.0,
            clipping_ratio=0.0,
            energy_half_sec=[],
            tempo_bpm=None,
            beats_s=[],
            rises=[],
            cuts_on_beat=0.0,
        )
    hop = int(rate * measure.HOP_S)
    hop_db = [measure.rms_db(samples, i, i + hop) for i in range(0, len(samples) - hop + 1, hop)]
    half = rate // 2
    half_db = [
        measure.rms_db(samples, i, min(len(samples), i + half))
        for i in range(0, len(samples), half)
    ]
    tempo, beats = measure.beats_and_tempo(measure.onset_envelope(hop_db), duration)
    lufs = tools.integrated_lufs(local, timeout)
    return DossierAudio(
        lufs=round(lufs if lufs is not None else max(half_db), 1),
        clipping_ratio=round(measure.clipping_ratio(samples), 5),
        energy_half_sec=measure.energy_half_sec(half_db),
        tempo_bpm=tempo,
        beats_s=beats,
        rises=[Rise(t=t, strength=s) for t, s in measure.rises(half_db)],
        cuts_on_beat=measure.cuts_on_beat(cut_times, beats),
    )
