import json
import subprocess
import uuid
from pathlib import Path

import pytest

from analyzer.candidate import measure
from analyzer.candidate.handler import candidate_analyze, candidate_analyze_failed, read_edl
from analyzer.candidate.models import CandidateAnalyzed, CandidateDossier
from analyzer.jobs import NonRetryableJobError
from tests.conftest import envelope, needs_ffmpeg

# -- pure parts --------------------------------------------------------------------------------


def frame(level: int, pattern: int = 0, size: int = 64) -> bytes:
    """A flat frame with a ramp; `pattern` shifts the ramp so the picture itself changes."""
    return bytes(min(255, max(0, level + ((i + pattern) % 16) * 4)) for i in range(size))


def test_a_strobe_is_not_a_cut_but_a_new_picture_is():
    frames = [frame(80)] * 5 + [frame(200)] * 5 + [frame(80, pattern=7)] * 5
    diffs = [s.diff for s in measure.frame_stats(frames)]
    assert diffs[5] < 0.05  # only the light changed
    assert diffs[10] > 0.5  # a different picture


def test_detect_cuts_finds_peaks_and_keeps_shots_long_enough():
    diffs = [0.1] * 60
    diffs[12], diffs[13], diffs[30] = 1.2, 0.9, 1.0
    cuts = measure.detect_cuts(diffs, fps=12)
    assert [i for i, _ in cuts] == [12, 30]


def test_shots_cover_the_video_and_merge_slivers():
    spans = measure.shots_from_cuts([1.0, 1.2, 4.0], duration_s=6.0)
    assert spans == [(0.0, 1.2), (1.2, 4.0), (4.0, 6.0)]
    assert measure.shots_from_cuts([], 3.0) == [(0.0, 3.0)]


def test_quality_is_relative_for_sharpness_and_shake():
    shots = [
        measure.ShotQualityInput(exposure=0.5, blown=0.0, motion=m, blur=b)
        for m, b in [(0.1, 9.0), (0.2, 5.0), (0.3, 4.0), (0.4, 3.0), (0.9, 1.0)]
    ]
    out = measure.shot_quality(shots)
    assert out[4].sharpness == 1.0 and "sharp" in out[4].labels and "shaky" in out[4].labels
    assert out[0].sharpness == 0.0 and "soft" in out[0].labels and "steady" in out[0].labels
    assert "dark" in measure.shot_quality([measure.ShotQualityInput(0.05, 0, None, None)])[0].labels


def test_tempo_and_beats_follow_the_pulses():
    hop = measure.HOP_S
    env = [0.0] * int(30 / hop)
    for k in range(60):  # 120 BPM
        env[int(round(k * 0.5 / hop))] = 6.0
    tempo, beats = measure.beats_and_tempo(env, duration_s=30.0)
    assert tempo is not None and abs(tempo - 120) < 4
    assert measure.cuts_on_beat([0.5, 1.0, 1.26], beats) == pytest.approx(2 / 3, abs=0.01)


def test_rises_find_the_drop():
    levels = [-30.0] * 40 + [-12.0] * 40  # 0.5 s windows: the music jumps at 20 s
    found = measure.rises(levels)
    assert found and abs(found[0][0] - 20.0) <= 1.0 and found[0][1] == 1.0


def test_energy_is_scaled_to_the_loudest_window():
    assert measure.energy_half_sec([-40.0, -10.0, -25.0]) == [0.0, 1.0, 0.5]


def test_read_edl_uses_fan_and_generated_shots():
    clip = uuid.uuid4()
    shots = read_edl(
        {
            "shots": [
                {"n": 1, "start": 0, "end": 2.1, "kind": "fan", "clipId": str(clip)},
                {"n": 2, "start": 2.1, "end": 2.9, "kind": "generated", "clipId": None},
            ]
        },
        duration_s=10,
    )
    assert [(s.kind, s.clip_id) for s in shots] == [("fan", clip), ("generated", None)]
    assert read_edl({"shots": [{"start": 0, "end": 3}, {"start": 1, "end": 2}]}, 10) == []


# -- the job ------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def candidate_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("candidate")
    out = root / "candidate.mp4"
    parts = []
    for i, src in enumerate(["testsrc2", "smptebars", "mandelbrot"]):
        part = root / f"part{i}.mp4"
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-v", "error", "-y",
                "-f", "lavfi", "-i", f"{src}=size=320x180:rate=24",
                "-f", "lavfi", "-i", "sine=frequency=220:sample_rate=48000:beep_factor=4",
                "-t", "3", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-shortest", str(part),
            ],
            check=True,
        )  # fmt: skip
        parts.append(part)
    listing = root / "list.txt"
    listing.write_text("".join(f"file '{p}'\n" for p in parts))
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-v", "error", "-y", "-f", "concat", "-safe", "0",
         "-i", str(listing), "-c", "copy", str(out)],
        check=True,
    )  # fmt: skip
    return out


@needs_ffmpeg
def test_candidate_analyze_writes_a_dossier_and_stills(ctx, storage, candidate_video):
    cid = uuid.uuid4()
    prefix = f"orgs/{uuid.uuid4()}/events/e/renders/r/candidates/{cid}/analysis"
    storage.upload_file(candidate_video, "candidates/c.mp4", "video/mp4")
    job = envelope(
        "candidate.analyze",
        {"candidateId": str(cid), "videoKey": "candidates/c.mp4", "outputPrefix": prefix},
    )
    result = candidate_analyze(job, ctx)
    assert isinstance(result, CandidateAnalyzed) and result.candidate_id == cid
    dossier = CandidateDossier.model_validate(json.loads(storage.get_bytes(result.dossier_key)))
    assert 2 <= len(dossier.shots) <= 4  # three sources, cut at 3 s and 6 s
    assert [s.n for s in dossier.shots] == list(range(1, len(dossier.shots) + 1))
    assert dossier.shots[-1].end == pytest.approx(dossier.duration_s, abs=0.01)
    for shot in dossier.shots:
        assert shot.frames and all(storage.head(f"{prefix}/{f}") for f in shot.frames)
    assert storage.head(f"{prefix}/poster.jpg")
    assert json.loads(storage.get_bytes(result.dossier_key))["shots"][0]["clipId"] is None


@needs_ffmpeg
def test_a_missing_video_fails_without_retry(ctx):
    cid = uuid.uuid4()
    job = envelope(
        "candidate.analyze",
        {"candidateId": str(cid), "videoKey": "nope.mp4", "outputPrefix": "x/analysis"},
    )
    with pytest.raises(NonRetryableJobError) as error:
        candidate_analyze(job, ctx)
    assert error.value.code == "video_missing"
    failed = candidate_analyze_failed(job, "video_missing", "gone", False)
    assert failed.to_wire()["candidateId"] == str(cid)
