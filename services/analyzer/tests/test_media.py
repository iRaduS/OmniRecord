import json
import subprocess
import uuid
from pathlib import Path

import pytest

from analyzer.jobs import JobContext, NonRetryableJobError
from analyzer.media.ffmpeg import (
    MediaToolError,
    classify_probe_failure,
    classify_transcode_failure,
    parse_probe,
)
from analyzer.media.handler import SOURCE_ETAG, media_probe, media_probe_failed, output_keys
from analyzer.media.models import MediaProbeAccepted, MediaProbePayload, MediaProbeRejected
from analyzer.storage import LocalStorage
from tests.conftest import envelope, needs_ffmpeg

ORG, EVENT = uuid.uuid4(), uuid.uuid4()


def clip_key(clip_id: uuid.UUID, ext: str = "mp4") -> str:
    return f"orgs/{ORG}/events/{EVENT}/clips/{clip_id}/original.{ext}"


def probe_job(kind: str, ref_id: uuid.UUID, key: str, **extra: str):
    return envelope("media.probe", {"kind": kind, "refId": str(ref_id), "storageKey": key, **extra})


def upload(storage: LocalStorage, source: Path, key: str) -> None:
    storage.upload_file(source, key, "application/octet-stream")


def ffprobe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


def fetch(storage: LocalStorage, key: str, tmp_path: Path) -> Path:
    path = tmp_path / key.rsplit("/", 1)[-1]
    storage.download(key, path)
    return path


# -- pure parts --------------------------------------------------------------------------------


def test_parse_probe_reads_rotation_and_swaps_display_size():
    data = {
        "format": {"duration": "4.97", "format_name": "mov,mp4,m4a,3gp,3g2,mj2"},
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "hevc",
                "width": 1920,
                "height": 1080,
                "avg_frame_rate": "30000/1001",
                "side_data_list": [{"side_data_type": "Display Matrix", "rotation": -90}],
            },
            {"codec_type": "audio", "codec_name": "aac", "sample_rate": "44100", "channels": 2},
        ],
    }
    facts = parse_probe(data, size_bytes=1234)
    assert (facts.width, facts.height, facts.rotation) == (1080, 1920, 90)
    assert facts.fps == 29.97
    assert facts.video_codec == "hevc" and facts.audio_codec == "aac"
    assert facts.duration_s == 4.97 and facts.size_bytes == 1234


def test_parse_probe_ignores_cover_art_and_reads_legacy_rotate_tag():
    cover = {"codec_type": "video", "codec_name": "mjpeg", "disposition": {"attached_pic": 1}}
    facts = parse_probe(
        {"format": {"duration": "180"}, "streams": [cover, {"codec_type": "audio"}]}, 10
    )
    assert not facts.has_video and facts.has_audio
    tagged = {"codec_type": "video", "width": 640, "height": 360, "tags": {"rotate": "270"}}
    assert parse_probe({"streams": [tagged]}, 10).rotation == 270


def test_parse_probe_without_duration_leaves_it_out_on_the_wire():
    facts = parse_probe({"format": {"duration": "N/A"}, "streams": []}, 10)
    assert facts.duration_s is None
    assert "durationS" not in facts.to_wire()


def test_failure_classification_only_blames_the_input_when_stderr_says_so():
    assert classify_probe_failure("x.mp4: Invalid data found when processing input") == (
        "unreadable"
    )
    assert classify_probe_failure("moov atom not found") == "unreadable"
    assert classify_transcode_failure("Decoder (codec prores_raw) not found") == "unsupported"
    # Our own bad arguments, or a full disk, must retry rather than reject a good clip.
    assert classify_transcode_failure("Invalid argument") is None
    assert classify_transcode_failure("No space left on device") is None


def test_output_keys_sit_next_to_the_source_and_stay_lowercase():
    clip_id = uuid.uuid4()
    clip = MediaProbePayload(kind="clip", ref_id=clip_id, storage_key=clip_key(clip_id, "mov"))
    keys = output_keys(clip)
    assert keys.thumb_key == f"orgs/{ORG}/events/{EVENT}/clips/{clip_id}/thumb.jpg"
    assert keys.proxy_key == f"orgs/{ORG}/events/{EVENT}/clips/{clip_id}/proxy.mp4"
    track_id = uuid.uuid4()
    track_key = f"orgs/{ORG}/events/{EVENT}/track/{track_id}.wav"
    track = MediaProbePayload(kind="track", ref_id=track_id, storage_key=track_key)
    assert output_keys(track).audio_key == track_key.replace(".wav", ".normalized.m4a")
    with pytest.raises(ValueError):
        output_keys(clip.model_copy(update={"thumb_key": "orgs/X/Thumb.jpg"}))


def test_invalid_payload_fails_without_retry(ctx: JobContext):
    job = envelope("media.probe", {"kind": "clip", "storageKey": "a/original.mp4"})
    with pytest.raises(NonRetryableJobError) as raised:
        media_probe(job, ctx)
    assert raised.value.code == "invalid_payload"
    failed = media_probe_failed(job, "invalid_payload", "x", False)
    assert failed.to_wire()["status"] == "failed" and "refId" not in failed.to_wire()


def test_missing_upload_is_rejected(ctx: JobContext):
    clip_id = uuid.uuid4()
    result = media_probe(probe_job("clip", clip_id, clip_key(clip_id)), ctx)
    assert isinstance(result, MediaProbeRejected)
    assert result.reason == "upload_missing"


# -- with ffmpeg -------------------------------------------------------------------------------


@needs_ffmpeg
def test_five_second_clip_is_accepted_with_thumb_and_proxy(ctx, storage, media, tmp_path):
    clip_id = uuid.uuid4()
    upload(storage, media["clip_5s"], clip_key(clip_id))
    result = media_probe(probe_job("clip", clip_id, clip_key(clip_id)), ctx)

    assert isinstance(result, MediaProbeAccepted)
    probe = result.probe
    assert 4.9 <= (probe.duration_s or 0) <= 5.1
    assert (probe.width, probe.height, probe.rotation) == (640, 360, 0)
    assert probe.video_codec == "h264" and probe.audio_codec == "aac" and probe.fps == 30

    assert storage.head(result.outputs.thumb_key).content_type == "image/jpeg"
    assert fetch(storage, result.outputs.thumb_key, tmp_path).read_bytes()[:2] == b"\xff\xd8"
    proxy = ffprobe(fetch(storage, result.outputs.proxy_key, tmp_path))["streams"]
    codecs = {s["codec_type"]: s["codec_name"] for s in proxy}
    assert codecs == {"video": "h264", "audio": "aac"}
    video = next(s for s in proxy if s["codec_type"] == "video")
    assert max(video["width"], video["height"]) <= 720


@needs_ffmpeg
def test_twenty_second_clip_is_rejected_as_too_long(ctx, storage, media):
    clip_id = uuid.uuid4()
    upload(storage, media["clip_20s"], clip_key(clip_id))
    result = media_probe(probe_job("clip", clip_id, clip_key(clip_id)), ctx)
    assert isinstance(result, MediaProbeRejected)
    assert result.reason == "too_long"
    assert result.probe is not None and result.probe.duration_s == pytest.approx(20, abs=0.2)
    assert "15.25 s" in result.message
    assert storage.keys() == [clip_key(clip_id)]  # no outputs for a rejected clip


@needs_ffmpeg
def test_portrait_phone_clip_reports_rotation_and_gets_an_upright_proxy(
    ctx, storage, media, tmp_path
):
    clip_id = uuid.uuid4()
    upload(storage, media["phone"], clip_key(clip_id, "mov"))
    result = media_probe(probe_job("clip", clip_id, clip_key(clip_id, "mov")), ctx)

    assert isinstance(result, MediaProbeAccepted)
    assert (result.probe.width, result.probe.height, result.probe.rotation) == (360, 640, 90)
    proxy = fetch(storage, result.outputs.proxy_key, tmp_path)
    video = next(s for s in ffprobe(proxy)["streams"] if s["codec_type"] == "video")
    assert (video["width"], video["height"]) == (360, 640)
    assert not video.get("side_data_list")  # rotation applied, not merely tagged


@needs_ffmpeg
def test_audio_only_file_is_rejected_as_a_clip(ctx, storage, media):
    clip_id = uuid.uuid4()
    upload(storage, media["audio"], clip_key(clip_id, "m4a"))
    result = media_probe(probe_job("clip", clip_id, clip_key(clip_id, "m4a")), ctx)
    assert isinstance(result, MediaProbeRejected)
    assert result.reason == "no_video_stream"


@needs_ffmpeg
def test_audio_track_gets_a_waveform_and_normalized_audio(ctx, storage, media, tmp_path):
    track_id = uuid.uuid4()
    key = f"orgs/{ORG}/events/{EVENT}/track/{track_id}.m4a"
    upload(storage, media["audio"], key)
    result = media_probe(probe_job("track", track_id, key), ctx)

    assert isinstance(result, MediaProbeAccepted)
    assert result.outputs.proxy_key is None
    assert result.outputs.thumb_key == key.replace(".m4a", ".thumb.jpg")
    audio = ffprobe(fetch(storage, result.outputs.audio_key, tmp_path))["streams"]
    assert [(s["codec_name"], s["sample_rate"], s["channels"]) for s in audio] == [
        ("aac", "48000", 2)
    ]


@needs_ffmpeg
def test_corrupt_file_is_rejected_without_retry(ctx, storage, media):
    clip_id = uuid.uuid4()
    upload(storage, media["corrupt"], clip_key(clip_id))
    with pytest.raises(NonRetryableJobError) as raised:
        media_probe(probe_job("clip", clip_id, clip_key(clip_id)), ctx)
    result = raised.value.result
    assert isinstance(result, MediaProbeRejected)
    assert result.reason == "unreadable" and result.probe is None
    assert raised.value.code == "unreadable"


@needs_ffmpeg
def test_redelivery_reuses_outputs_of_the_same_source(ctx, storage, media, monkeypatch):
    clip_id = uuid.uuid4()
    upload(storage, media["clip_5s"], clip_key(clip_id))
    job = probe_job("clip", clip_id, clip_key(clip_id))
    first = media_probe(job, ctx)
    assert storage.head(first.outputs.proxy_key).metadata[SOURCE_ETAG]

    def no_ffmpeg(*_args, **_kwargs):
        raise AssertionError("ffmpeg ran again")

    monkeypatch.setattr("analyzer.media.handler.run_ffmpeg", no_ffmpeg)
    assert media_probe(job, ctx) == first


@needs_ffmpeg
def test_ffmpeg_timeouts_are_retried(ctx, storage, media, monkeypatch):
    clip_id = uuid.uuid4()
    upload(storage, media["clip_5s"], clip_key(clip_id))

    def slow(*_args, **_kwargs):
        raise MediaToolError("ffmpeg timed out after 600 s")

    monkeypatch.setattr("analyzer.media.handler.run_ffmpeg", slow)
    with pytest.raises(MediaToolError):
        media_probe(probe_job("clip", clip_id, clip_key(clip_id)), ctx)
