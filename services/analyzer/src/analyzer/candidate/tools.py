"""ffmpeg runs for candidate.analyze: gray frames, blur, mono PCM, loudness and stills."""

import re
import subprocess
from array import array
from pathlib import Path

from analyzer.media.ffmpeg import MediaRejected, MediaToolError, classify_transcode_failure

GRAY_W, GRAY_H = 48, 27
ANALYSIS_FPS = 12
BLUR_FPS = 4
AUDIO_RATE = 16_000
FRAME_WIDTH = 512

_FFMPEG = ["ffmpeg", "-hide_banner", "-nostdin", "-y"]


def _run(argv: list[str], timeout_s: float) -> subprocess.CompletedProcess[bytes]:
    try:
        done = subprocess.run(argv, capture_output=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired as error:
        raise MediaToolError(f"ffmpeg timed out after {timeout_s:.0f} s") from error
    except FileNotFoundError as error:
        raise MediaToolError("ffmpeg is not installed") from error
    if done.returncode != 0:
        stderr = done.stderr.decode("utf-8", "replace")
        tail = " | ".join(line.strip() for line in stderr.strip().splitlines()[-3:])[:400]
        reason = classify_transcode_failure(stderr)
        if reason is not None:
            raise MediaRejected(reason, f"ffmpeg exited {done.returncode}: {tail}")
        raise MediaToolError(f"ffmpeg exited {done.returncode}: {tail}")
    return done


def gray_frames(source: Path, timeout_s: float) -> list[bytes]:
    """Every 1/12 s, a 48×27 grayscale frame (enough for cuts, light and motion)."""
    done = _run(
        [
            *_FFMPEG, "-v", "error", "-i", str(source), "-an",
            "-vf", f"fps={ANALYSIS_FPS},scale={GRAY_W}:{GRAY_H}:flags=area,format=gray",
            "-f", "rawvideo", "-",
        ],
        timeout_s,
    )  # fmt: skip
    size = GRAY_W * GRAY_H
    data = done.stdout
    return [data[i : i + size] for i in range(0, len(data) - size + 1, size)]


_BLUR = re.compile(rb"lavfi\.blur=([0-9.]+)")
_PTS = re.compile(rb"pts_time:([0-9.]+)")


def blur_track(source: Path, workdir: Path, timeout_s: float) -> list[tuple[float, float]]:
    """(time, blur) four times a second; higher blur is softer. Optional: [] when it fails."""
    log = workdir / "blur.txt"
    try:
        # The metadata filter writes to a path relative to the working directory.
        subprocess.run(
            [
                *_FFMPEG, "-v", "error", "-i", str(source), "-an",
                "-vf", f"fps={BLUR_FPS},scale=640:-2,format=gray,blurdetect,"
                f"metadata=mode=print:file={log.name}",
                "-f", "null", "-",
            ],
            capture_output=True, timeout=timeout_s, check=False, cwd=workdir,
        )  # fmt: skip
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return []
    if not log.exists():
        return []
    out: list[tuple[float, float]] = []
    t: float | None = None
    for line in log.read_bytes().splitlines():
        m = _PTS.search(line)
        if m:
            t = float(m.group(1))
            continue
        b = _BLUR.search(line)
        if b and t is not None:
            out.append((t, float(b.group(1))))
    return out


def mono_samples(source: Path, timeout_s: float) -> array:
    """The soundtrack as 16 kHz mono signed 16-bit samples (empty when there is no audio)."""
    done = _run(
        [
            *_FFMPEG, "-v", "error", "-i", str(source), "-vn",
            "-ac", "1", "-ar", str(AUDIO_RATE), "-f", "s16le", "-",
        ],
        timeout_s,
    )  # fmt: skip
    samples = array("h")
    samples.frombytes(done.stdout[: len(done.stdout) // 2 * 2])
    return samples


_LUFS = re.compile(rb"I:\s+(-?[0-9.]+|-inf)\s+LUFS")


def integrated_lufs(source: Path, timeout_s: float) -> float | None:
    done = _run(
        [*_FFMPEG, "-v", "info", "-i", str(source), "-vn", "-af", "ebur128", "-f", "null", "-"],
        timeout_s,
    )
    found = _LUFS.findall(done.stderr)
    if not found or found[-1] == b"-inf":
        return None
    return float(found[-1])


STILL_FPS = 4


def extract_stills(
    source: Path,
    spans: list[tuple[float, float]],
    times: list[float],
    target_dir: Path,
    timeout_s: float,
) -> list[Path]:
    """JPEG stills (512 px wide) for the given times: one decode at 4 frames a second, then for
    each time the closest still inside its shot (`spans[i]` bounds `times[i]`)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    if not times:
        return []
    _run(
        [
            *_FFMPEG, "-v", "error", "-i", str(source), "-an",
            "-vf", f"fps={STILL_FPS},scale={FRAME_WIDTH}:-2", "-q:v", "4",
            str(target_dir / "still-%05d.jpg"),
        ],
        timeout_s,
    )  # fmt: skip
    stills = sorted(target_dir.glob("still-*.jpg"))
    if not stills:
        return []

    # The fps filter's frame k covers [k/4, (k+1)/4); its picture is from around k/4 + 1/8.
    def at(k: int) -> float:
        return k / STILL_FPS + 0.5 / STILL_FPS

    out: list[Path] = []
    for t, (start, end) in zip(times, spans, strict=True):
        k = min(len(stills) - 1, max(0, round(t * STILL_FPS - 0.5)))
        inside = [
            j
            for j in (k, k - 1, k + 1, k - 2, k + 2)
            if 0 <= j < len(stills) and start <= at(j) < end
        ]
        out.append(stills[inside[0] if inside else k])
    return out


def poster(source: Path, at_s: float, target: Path, timeout_s: float) -> None:
    _run(
        [
            *_FFMPEG, "-v", "error", "-ss", f"{at_s:.3f}", "-i", str(source), "-frames:v", "1",
            "-vf", "scale=640:-2", "-q:v", "3", str(target),
        ],
        timeout_s,
    )  # fmt: skip
