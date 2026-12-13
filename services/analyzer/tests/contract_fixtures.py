"""Result messages built by the Python models, checked by the zod schemas in TS.

packages/contracts/test/analyzer.test.ts parses every file this writes with
AnalyzerResultMessageSchema, and test_contract_fixtures.py fails when they are stale. Refresh with:

    uv run python -m tests.contract_fixtures
"""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from analyzer.candidate.models import CandidateAnalyzed, CandidateAnalyzeFailed
from analyzer.envelope import ResultMessage
from analyzer.ingestion.models import IngestionFailed, IngestionReady, IngestionRequest
from analyzer.ingestion.raw import RawStore
from analyzer.ingestion.scrapers.audience.fan_types import load_fan_types
from analyzer.ingestion.scrapers.audience.schema import Profile
from analyzer.ingestion.scrapers.collecting.schema import Collected
from analyzer.ingestion.scrapers.convert import to_persona_set
from analyzer.ingestion.stub import build_personas
from analyzer.media.models import (
    MediaOutputs,
    MediaProbeAccepted,
    MediaProbeFacts,
    MediaProbeFailed,
    MediaProbeRejected,
)
from analyzer.storage import LocalStorage
from analyzer.wire import WireModel

FIXTURES = Path(__file__).resolve().parents[3] / "packages/contracts/test/fixtures/analyzer"
AT = datetime(2026, 12, 12, 15, 4, 5, tzinfo=UTC)
JOB = UUID("0f8a7c1e-2b3d-4e5f-8a9b-0c1d2e3f4a5b")
REF = UUID("3f0c5a8e-1c2d-4b7a-9a51-0d2f7a6b9e10")
REQUEST = UUID("a6c2b1de-1f0e-4c3b-9a2d-5e6f7a8b9c0d")
CLIP = f"orgs/{REF}/events/{REF}/clips/{REF}"
TRACK = f"orgs/{REF}/events/{REF}/track/{REF}"
CANDIDATE = f"orgs/{REF}/events/{REF}/renders/{REF}/candidates/{REF}"


def message(job_type: str, result: WireModel, attempt: int = 1) -> dict:
    return ResultMessage(
        job_id=JOB,
        type=job_type,
        attempt=attempt,
        correlation_id=f"event:{REF}",
        occurred_at=AT,
        result=result.to_wire(),
    ).to_wire()


def phone_clip() -> MediaProbeFacts:
    return MediaProbeFacts(
        size_bytes=18_874_368,
        duration_s=12.48,
        container="mov,mp4,m4a,3gp,3g2,mj2",
        has_video=True,
        has_audio=True,
        video_codec="hevc",
        audio_codec="aac",
        width=1080,
        height=1920,
        rotation=90,
        fps=29.97,
        audio_sample_rate=44100,
        audio_channels=2,
    )


def stub_ready(tmp: Path) -> WireModel:
    from analyzer.ingestion.host import ingest

    request = IngestionRequest(
        request_id=REQUEST,
        event={"id": REF, "title": "Live at Arena", "city": "Bucharest"},
        artist={"name": "Paper Lanterns", "handles": {"youtube": "@paperlanterns"}},
        persona_count=3,
        language="en",
    )

    def at_fixed_time(req, raw):
        return build_personas(req, raw, now=AT)

    return ingest(request, RawStore(LocalStorage(tmp), REQUEST), "stub", builder=at_fixed_time)


def scrapers_ready() -> WireModel:
    """What the scrapers send for an invented artist: two groups, every optional fact filled in."""
    collected = Collected.model_validate(
        {
            "request_id": str(REQUEST),
            "artist_name": "Paper Lanterns",
            "platform": "youtube",
            "status": "done",
            "generated_at": AT,
            "channels": [
                {
                    "channel_id": "UCinvented",
                    "handle": "@paperlanterns",
                    "title": "Paper Lanterns",
                    "subscribers": 120_000,
                    "video_count": 80,
                }
            ],
            "posts": [
                {
                    "id": "yt_invented1",
                    "platform": "youtube",
                    "source": "artist_channel",
                    "matched_by": None,
                    "url": "https://www.youtube.com/watch?v=invented1",
                    "title": "Paper Lanterns - Night Bus (Live)",
                    "published_at": "2026-06-01T18:00:00Z",
                    "views": 2_100_000,
                    "likes": 64_000,
                    "comment_count": 3_200,
                    "comments_collected": 120,
                }
            ],
            "fans": [{"author_hash": f"{n:012x}", "comments": []} for n in range(8)],
            "stats": {
                "fans": 8,
                "comments": 0,
                "dropped": {},
                "videos_scanned": 1,
                "concert_videos_found": 0,
                "videos_used": 1,
                "quota_units_used": 0,
                "searches_used": 0,
                "duration_s": 0,
            },
            "warnings": [],
        }
    )

    def group(key: str, share: float, people: int, mostly: list[str]) -> dict:
        return {
            "group": key,
            "share": share,
            "platforms": {"youtube": round(share - 0.1, 3), "tiktok": round(share + 0.1, 3)},
            "known": {
                "who": "They come for the live shows.",
                "people": people,
                "mostly": mostly,
                "sounds_like": ["that last chorus, wow"],
                "proof": [],
            },
            "assumed": {
                "wants": ["the crowd singing"],
                "leaves_when": ["muffled sound"],
                "shares_when": ["a chorus everybody knows"],
            },
        }

    profile = Profile.model_validate(
        {
            "request_id": str(REQUEST),
            "artist": "Paper Lanterns",
            "generated_at": AT,
            "status": "done",
            "summary": "Mostly loyal fans who love the live shows.",
            "people": {
                "read": 8,
                "audience": 5,
                "just_like_the_song": 1,
                "critics": 1,
                "unclear": 1,
                "not_reviewed": 0,
            },
            "audience": [
                group("bond", 0.6, 3, ["devotee", "admirer"]),
                group("craft", 0.4, 2, ["voice_lover"]),
            ],
            "avoid": {"critics": 1, "about": []},
            "made_by": {"backend": "fake", "model": "fake", "fan_types_version": 1, "usage": {}},
        }
    )
    tiktok = collected.model_copy(update={"platform": "tiktok", "via": "scraper", "posts": []})
    persona_set = to_persona_set(profile, [collected, tiktok], load_fan_types())
    return IngestionReady(
        request_id=REQUEST,
        source="scrapers",
        raw_keys=[f"ingestion/{REQUEST}/raw/youtube/collected.json"],
        fanbase=persona_set.fanbase,
        personas=persona_set.personas,
    )


def fixtures(tmp: Path) -> dict[str, dict]:
    track = MediaProbeFacts(
        size_bytes=41_943_040,
        duration_s=214.6,
        container="wav",
        has_video=False,
        has_audio=True,
        audio_codec="pcm_s16le",
        audio_sample_rate=48000,
        audio_channels=2,
    )
    return {
        "media-probe-accepted-clip": message(
            "media.probe",
            MediaProbeAccepted(
                kind="clip",
                ref_id=REF,
                probe=phone_clip(),
                outputs=MediaOutputs(thumb_key=f"{CLIP}/thumb.jpg", proxy_key=f"{CLIP}/proxy.mp4"),
            ),
        ),
        "media-probe-accepted-track": message(
            "media.probe",
            MediaProbeAccepted(
                kind="track",
                ref_id=REF,
                probe=track,
                outputs=MediaOutputs(
                    thumb_key=f"{TRACK}.thumb.jpg", audio_key=f"{TRACK}.normalized.m4a"
                ),
            ),
        ),
        "media-probe-rejected-too-long": message(
            "media.probe",
            MediaProbeRejected(
                kind="clip",
                ref_id=REF,
                reason="too_long",
                message="The clip is 20.0 s long; the limit is 15.25 s.",
                probe=phone_clip().model_copy(update={"duration_s": 20.0}),
            ),
        ),
        "candidate-analyze-analyzed": message(
            "candidate.analyze",
            CandidateAnalyzed(
                candidate_id=REF,
                dossier_key=f"{CANDIDATE}/analysis/dossier.json",
                shots=74,
                duration_s=181.2,
            ),
        ),
        "candidate-analyze-failed": message(
            "candidate.analyze",
            CandidateAnalyzeFailed(
                candidate_id=REF,
                code="video_missing",
                message="the candidate video is not in the bucket",
                retryable=False,
            ),
        ),
        "media-probe-rejected-corrupt": message(
            "media.probe",
            MediaProbeRejected(
                kind="clip",
                ref_id=REF,
                reason="unreadable",
                message="The clip file is damaged or not a media file.",
            ),
        ),
        "media-probe-failed": message(
            "media.probe",
            MediaProbeFailed(
                kind="clip",
                ref_id=REF,
                code="retries_exhausted",
                message="Could not connect to the endpoint URL",
                retryable=True,
            ),
            attempt=5,
        ),
        "ingestion-ready-stub": message("ingestion.request", stub_ready(tmp)),
        "ingestion-ready-scrapers": message("ingestion.request", scrapers_ready()),
        "ingestion-failed": message(
            "ingestion.request",
            IngestionFailed(
                request_id=REQUEST,
                code="account_not_found",
                message="No TikTok account for this handle.",
                retryable=False,
            ),
        ),
    }


def render(data: dict) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def main() -> int:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        items = fixtures(Path(tmp))
    FIXTURES.mkdir(parents=True, exist_ok=True)
    for name, data in items.items():
        (FIXTURES / f"{name}.json").write_text(render(data))
    print(f"wrote {len(items)} fixtures to {FIXTURES}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
