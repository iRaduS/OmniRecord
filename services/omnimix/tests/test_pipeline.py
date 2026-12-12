"""T09 pipeline tests: sync accuracy on simulated phone captures, and a ~20 s CPU mini-render
(``omnimix render --planner rules --video-bridges none --audio-bridges dsp --gpus none``) on synthetic inputs whose
EDL, duration and A/V alignment are checked. Synthetic media only (no project data), fixed seeds.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

FPS = 24
SR = 44100


def synth_track(bpm: float, seconds: float, root_hz: float, seed: int, sr: int = SR) -> np.ndarray:
    """Deterministic EDM-like mono track: kick on beats, clap on 2/4, hats on 8ths, bass + chord stabs per bar
    with seeded per-bar variation (not perfectly periodic). Returns float32 (n,) in [-1, 1]."""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    y = np.zeros(n, np.float32)
    beat = 60.0 / bpm
    t = np.arange(int(0.25 * sr)) / sr
    kick = (np.sin(2 * np.pi * (50 + 90 * np.exp(-t * 30)) * t) * np.exp(-t * 14)).astype(np.float32)
    clap = (rng.standard_normal(len(t)) * np.exp(-t * 35)).astype(np.float32) * 0.35
    hat = (rng.standard_normal(int(0.05 * sr)) * np.exp(-np.arange(int(0.05 * sr)) / sr * 90)).astype(np.float32)
    chords = [1.0, 4 / 3, 3 / 2, 6 / 5]
    k = 0
    while k * beat < seconds:
        i = int(k * beat * sr)
        seg = kick[: n - i]
        y[i:i + len(seg)] += 0.9 * seg
        if k % 2 == 1:
            y[i:i + len(clap[: n - i])] += clap[: n - i]
        for h in (0.0, 0.5):
            j = int((k + h) * beat * sr)
            if j < n:
                y[j:j + len(hat[: n - j])] += hat[: n - j] * (0.15 + 0.1 * rng.random())
        if k % 4 == 0:                                       # bar: bass + stab with random voicing / timing
            f0 = root_hz * chords[(k // 4) % 4] * (2 ** (rng.integers(0, 3) / 12.0))
            L = int(4 * beat * sr)
            tt = np.arange(min(L, n - i)) / sr
            y[i:i + len(tt)] += 0.25 * np.sin(2 * np.pi * f0 / 2 * tt) * np.exp(-tt * 1.5)
            j = i + int(beat * sr * rng.choice([0.5, 1.5, 2.5]))
            tt = np.arange(min(int(0.3 * sr), max(0, n - j))) / sr
            st = sum(np.sin(2 * np.pi * f0 * r * 2 * tt) for r in (1.0, 1.26, 1.5))
            y[j:j + len(tt)] += (0.12 * st * np.exp(-tt * 8)).astype(np.float32)
        k += 1
    return (y / max(1e-6, np.abs(y).max()) * 0.8).astype(np.float32)


# ------------------------------------------------------------------------------------------------- sync
@pytest.mark.parametrize("offset_s,seed", [(7.31, 0), (21.05, 1), (33.6, 2)])
def test_sync_recovers_offset_within_20ms(offset_s: float, seed: int) -> None:
    from omnimix.pipeline import sync
    sr = sync.DEFAULT_SR
    masters = {"a": synth_track(128.0, 60.0, 110.0, 10, sr), "b": synth_track(124.0, 60.0, 98.0, 11, sr),
               "c": synth_track(132.0, 60.0, 123.5, 12, sr)}
    clip = sync.simulate_phone_capture(masters["a"], sr, offset_s, 15.0, seed=seed, snr_db=3.0, rt60_s=1.0,
                                       agc=True)
    res = sync.sync_clips({"clip": clip}, masters, sr=sr)[0]
    assert res.track == "a"                       # right master among 3 (highest correlation peak)
    assert abs(res.offset_s - offset_s) <= 0.020, (res.offset_s, offset_s)
    # anchoring (peak margin >= threshold) is tested in tests/test_pipeline_sync.py; this bar-periodic master
    # gives small margins, so only check that the unrelated-audio case below stays free


def test_sync_unrelated_audio_is_free() -> None:
    from omnimix.pipeline import sync
    sr = sync.DEFAULT_SR
    masters = {"a": synth_track(128.0, 60.0, 110.0, 10, sr), "b": synth_track(124.0, 60.0, 98.0, 11, sr)}
    other = synth_track(130.0, 30.0, 130.8, 13, sr)
    clip = sync.simulate_phone_capture(other, sr, 5.0, 15.0, seed=4)
    assert not sync.sync_clips({"clip": clip}, masters, sr=sr)[0].anchored


# ------------------------------------------------------------------------------------------------- mini-render
@pytest.fixture(scope="module")
def mini_render(tmp_path_factory):
    """Synthetic inputs + one CPU render; returns the output folder."""
    import soundfile as sf
    from omnimix.pipeline import sync
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg missing")
    root = tmp_path_factory.mktemp("mini")
    masters, clips = root / "masters", root / "clips"
    masters.mkdir()
    clips.mkdir()
    m0 = synth_track(126.0, 45.0, 110.0, 1)
    m1 = synth_track(128.0, 45.0, 146.8, 2)
    sf.write(masters / "m0.wav", np.stack([m0, m0], 1), SR)
    sf.write(masters / "m1.wav", np.stack([m1, m1], 1), SR)
    # clip 0: phone capture of m0 from 12 s; clip 1: unrelated tone; clips 2-3: no audio; sizes/fps vary
    cap = sync.simulate_phone_capture(m0, SR, 12.0, 10.0, seed=3)
    sf.write(root / "cap.wav", cap, SR)
    sf.write(root / "tone.wav", (0.2 * np.sin(2 * np.pi * 440 * np.arange(10 * SR) / SR)).astype(np.float32), SR)
    srcs = [("testsrc2=size=640x360:rate=30", root / "cap.wav"), ("mandelbrot=size=640x360:rate=25", root / "tone.wav"),
            ("life=size=360x640:rate=24:mold=10", None), ("smptehdbars=size=1280x720:rate=30", None)]
    for i, (src, wav) in enumerate(srcs):
        cmd = ["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i", src]
        if wav:
            cmd += ["-i", str(wav)]
        cmd += ["-t", "10", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]
        cmd += (["-c:a", "aac", "-shortest"] if wav else ["-an"]) + [str(clips / f"clip{i}.mp4")]
        subprocess.run(cmd, check=True, timeout=120)
    out = root / "out"
    env = dict(os.environ, OMNIMIX_CACHE=str(root / "cache"), CUDA_VISIBLE_DEVICES="")
    exe = shutil.which("omnimix") or str(Path(sys.executable).parent / "omnimix")
    p = subprocess.run([exe, "render", "--clips", str(clips), "--masters", str(masters), "--minutes", "0.33",
                        "--out", str(out), "--planner", "rules", "--video-bridges", "none", "--adapters", "off",
                        "--audio-bridges", "dsp", "--gpus", "none", "--seed", "0", "--cpu-threads", "8"],
                       env=env, capture_output=True, text=True, timeout=1500)
    assert p.returncode == 0, p.stderr[-3000:]
    return out


def _probe(path: Path) -> dict:
    p = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)], capture_output=True,
                       text=True, check=True)
    return {s["codec_type"]: s for s in json.loads(p.stdout)["streams"]}


def test_mini_render_outputs(mini_render: Path) -> None:
    for f in ("aftermovie.mp4", "edl.json", "mix.wav", "plan_debug.json", "timing.json", "log.txt"):
        assert (mini_render / f).exists(), f
    edl = json.loads((mini_render / "edl.json").read_text())
    assert 15.0 <= edl["duration_s"] <= 25.0                   # ~20 s mini-render
    timing = json.loads((mini_render / "timing.json").read_text())
    assert {"ingest", "sync", "music_analysis", "shot_analysis", "dj_mix", "final_render"} <= set(timing)
    dbg = json.loads((mini_render / "plan_debug.json").read_text())
    assert dbg["fallback_matrix"]["planner"]["used"] == "rules"
    assert len(dbg["sync"]) == 2                                # the two clips with audio
    s = {r["clip"]: r for r in dbg["sync"]}
    assert not s["clip1"]["anchored"]                           # unrelated tone stays free
    if s["clip0"]["anchored"]:                                  # phone capture of m0 from 12 s
        assert s["clip0"]["track"].startswith("m0") and abs(s["clip0"]["offset_s"] - 12.0) <= 0.02


def test_mini_render_edl_schema(mini_render: Path) -> None:
    from omnimix.plan import validate_edl
    edl = json.loads((mini_render / "edl.json").read_text())
    assert validate_edl(edl) == []
    assert len(edl["audio_transitions"]) == 1                  # two masters -> one DJ transition


def test_rendered_duration_equals_plan(mini_render: Path) -> None:
    edl = json.loads((mini_render / "edl.json").read_text())
    st = _probe(mini_render / "aftermovie.mp4")
    assert "video" in st and "audio" in st
    assert int(st["video"]["width"]) == 1280 and int(st["video"]["height"]) == 704
    assert st["video"]["avg_frame_rate"] == "24/1"
    vd = float(st["video"]["duration"])
    ad = float(st["audio"]["duration"])
    assert abs(vd - edl["duration_s"]) <= 1.0 / FPS, (vd, edl["duration_s"])
    assert abs(ad - edl["duration_s"]) <= 1.0 / FPS, (ad, edl["duration_s"])


def test_av_offset_within_one_frame(mini_render: Path) -> None:
    st = _probe(mini_render / "aftermovie.mp4")
    off = float(st["audio"].get("start_time", 0)) - float(st["video"].get("start_time", 0))
    assert abs(off) <= 1.0 / FPS, off
    import soundfile as sf
    info = sf.info(str(mini_render / "mix.wav"))
    edl = json.loads((mini_render / "edl.json").read_text())
    assert abs(info.frames / info.samplerate - edl["duration_s"]) <= 1.0 / FPS


def test_missing_checkpoints_fall_back(tmp_path, monkeypatch) -> None:
    """Every learned part resolves to its fallback with a logged warning when its checkpoint is missing."""
    import omnimix.plan as plan_mod
    from omnimix.pipeline import bridges, mix
    from omnimix.pipeline.common import RunLog
    from omnimix.pipeline.edit import resolve_planner
    monkeypatch.setattr(plan_mod, "DEFAULT_PLANNER_CKPT", tmp_path / "missing_planner.pt")
    monkeypatch.setattr(bridges, "PROJ", tmp_path)
    monkeypatch.setattr(mix, "PROJ", tmp_path)
    log = RunLog(tmp_path / "log.txt", echo=False)
    assert resolve_planner("learned", log)[0] == "rules"
    used = bridges.resolve_video("lora", "on", log)
    assert used["video_bridges"] == "base" and used["lora"] is None and used["adapters"] == "off"
    assert mix.ace_lora_dir(log) is None
    assert len(log.warnings) == 3
    log.close()
    text = (tmp_path / "log.txt").read_text()
    assert "rules planner" in text and "base Wan2.2" in text and "adapters off" in text
