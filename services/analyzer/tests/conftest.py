import shutil
import subprocess
import uuid
from pathlib import Path

import pytest

from analyzer.config import Settings
from analyzer.envelope import JobEnvelope
from analyzer.jobs import JobContext
from analyzer.storage import LocalStorage

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")


@pytest.fixture
def settings() -> Settings:
    return Settings(rabbitmq_url="amqp://guest:guest@localhost:1/", _env_file=None)  # type: ignore[call-arg]


@pytest.fixture
def storage(tmp_path: Path) -> LocalStorage:
    return LocalStorage(tmp_path / "bucket")


@pytest.fixture
def ctx(settings: Settings, storage: LocalStorage) -> JobContext:
    return JobContext(settings=settings, storage=storage)


def envelope(job_type: str, payload: dict, attempt: int = 1) -> JobEnvelope:
    return JobEnvelope(
        job_id=uuid.uuid4(),
        type=job_type,
        attempt=attempt,
        correlation_id=f"event:{uuid.uuid4()}",
        payload=payload,
    )


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-y", *args], check=True)


def _rotated(source: Path, target: Path) -> None:
    """Tag `source` as a phone clip shot in portrait (play it rotated 90° clockwise)."""
    try:
        # ffmpeg 6+: display rotation is counter-clockwise, so -90 means 90° clockwise.
        _ffmpeg("-display_rotation:v:0", "-90", "-i", str(source), "-c", "copy", str(target))
    except subprocess.CalledProcessError:
        _ffmpeg("-i", str(source), "-c", "copy", "-metadata:s:v:0", "rotate=90", str(target))


@pytest.fixture(scope="session")
def media(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Small fixture files, generated with ffmpeg once per test run."""
    if not HAS_FFMPEG:
        pytest.skip("ffmpeg/ffprobe not installed")
    root = tmp_path_factory.mktemp("media")
    video = ["-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30"]
    tone = ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000"]
    h264 = ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac"]
    files = {
        "clip_5s": root / "clip-5s.mp4",
        "clip_20s": root / "clip-20s.mp4",
        "phone": root / "phone.mov",
        "audio": root / "audio.m4a",
        "corrupt": root / "corrupt.mp4",
    }
    _ffmpeg(*video, *tone, "-t", "5", *h264, "-shortest", str(files["clip_5s"]))
    small = ["-f", "lavfi", "-i", "testsrc2=size=320x180:rate=15"]
    _ffmpeg(*small, *tone, "-t", "20", *h264, "-shortest", str(files["clip_20s"]))
    _rotated(files["clip_5s"], files["phone"])
    _ffmpeg(*tone, "-t", "5", "-c:a", "aac", str(files["audio"]))
    files["corrupt"].write_bytes(files["clip_5s"].read_bytes()[:4096])
    return files
