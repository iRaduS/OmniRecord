"""OmniRecord-facing service: contract, idempotent store, webhooks, recipes, EDL conversion, HTTP API."""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import uuid
from pathlib import Path

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer

from omnimix.service import app as api
from omnimix.service.config import Settings
from omnimix.service.contract import JobRequest, fingerprint
from omnimix.service.edl import audio_v2, clips_used, to_contract
from omnimix.service.recipes import (RECIPES, fit_end, overlap, plan_recipes, section_end, shot_features,
                                     style_bias, too_similar)
from omnimix.service.store import Store, next_delivery
from omnimix.service.webhooks import envelope, event_id, sign

KEY = "k" * 32


def request(job_id: str | None = None, n: int = 3, clips: int = 2, aspect: str = "16:9", url: str = "a") -> dict:
    jid = job_id or str(uuid.uuid4())
    return {
        "contractVersion": "0.1", "jobId": jid,
        "event": {"id": str(uuid.uuid4()), "artist": "A", "title": "T"},
        "track": {"url": f"http://s3/{url}/t.mp3", "filename": "t.mp3", "mime": "audio/mpeg", "durationS": 200.0},
        "clips": [{"clipId": f"00000000-0000-4000-8000-{i:012d}", "url": f"http://s3/{url}/{i}.mov",
                   "mime": "video/quicktime", "durationS": 10.0, "width": 1080, "height": 1920, "fps": 30.0,
                   "submissionId": str(uuid.uuid4())} for i in range(clips)],
        "output": {"candidates": n, "targetDurationS": 180, "aspect": aspect,
                   "uploads": [{"index": i, "videoPutUrl": f"http://s3/{url}/{i}.mp4",
                                "edlPutUrl": f"http://s3/{url}/{i}.edl.json"} for i in range(n)]},
        "callbackUrl": "http://api/v1/webhooks/omnimix", "urlsExpireAt": "2026-12-13T12:00:00Z",
    }


def settings(tmp: Path) -> Settings:
    return Settings(api_key=KEY, webhook_secret="s" * 32, host="127.0.0.1", port=0, root=tmp, gpus=[0],
                    model_version="omnimix-1@test", max_queue=2, bridge_res=704, bridge_steps=30)


def test_request_needs_one_upload_per_candidate():
    body = request(n=3)
    body["output"]["uploads"] = body["output"]["uploads"][:2]
    with pytest.raises(ValueError):
        JobRequest.model_validate(body)


def test_fingerprint_ignores_presigned_urls():
    a = JobRequest.model_validate(request("3f0c5a8e-1c2d-4b7a-9a51-0d2f7a6b9e10", url="a"))
    b = JobRequest.model_validate(request("3f0c5a8e-1c2d-4b7a-9a51-0d2f7a6b9e10", url="b"))
    c = JobRequest.model_validate(request("3f0c5a8e-1c2d-4b7a-9a51-0d2f7a6b9e10", clips=3))
    assert fingerprint(a) == fingerprint(b) != fingerprint(c)


def test_store_replay_conflict_and_resubmit(tmp_path):
    s = Store(tmp_path / "j.sqlite3")
    jid = str(uuid.uuid4())
    first = JobRequest.model_validate(request(jid, url="a"))
    assert s.submit(first, fingerprint(first), 4)[0] == 202
    replay = JobRequest.model_validate(request(jid, url="b"))
    code, view = s.submit(replay, fingerprint(replay), 4)
    assert (code, view["status"]) == (200, "queued")
    assert s.request(jid).track.url.endswith("/b/t.mp3")
    other = JobRequest.model_validate(request(jid, clips=5))
    assert s.submit(other, fingerprint(other), 4)[0] == 409
    assert s.claim() == (jid, 1)
    s.finish(jid, "failed", {"code": "x", "message": "y"})
    assert s.submit(first, fingerprint(first), 4)[0] == 202
    assert s.claim() == (jid, 2)


def test_store_busy_and_requeue(tmp_path):
    s = Store(tmp_path / "j.sqlite3")
    for _ in range(2):
        r = JobRequest.model_validate(request())
        assert s.submit(r, fingerprint(r), 2)[0] == 202
    r = JobRequest.model_validate(request())
    assert s.submit(r, fingerprint(r), 2)[0] == 503
    jid, _ = s.claim()
    assert s.requeue_running() == [jid]
    assert s.view(jid)["status"] == "queued"


def test_store_lists_only_uploaded_candidates_of_the_current_attempt(tmp_path):
    s = Store(tmp_path / "j.sqlite3", "omnimix-1@test")
    r = JobRequest.model_validate(request())
    jid = str(r.jobId)
    s.submit(r, fingerprint(r), 4)
    s.candidate(jid, 1, 0, "uploaded", 180.2, 1280, 704)
    s.candidate(jid, 1, 1, "failed")
    view = s.view(jid)
    assert [c["index"] for c in view["candidates"]] == [0]
    assert view["modelVersion"] == "omnimix-1@test"
    assert s.uploaded(jid, 1) == [{"index": 0, "durationS": 180.2}]


def test_webhook_retry_schedule_gives_up_after_a_day():
    assert [next_delivery(k, 0.0, 0.0) for k in (1, 2, 3, 4)] == [60, 300, 900, 3600]
    assert next_delivery(30, 0.0, 23.5 * 3600) is None


def test_signature_matches_the_contract_reference():
    body = b'{"a":1}'
    expected = hmac.new(b"secret", b"1700000000." + body, hashlib.sha256).hexdigest()
    assert sign(b"secret", body, 1700000000) == f"t=1700000000,v1={expected}"


def test_event_ids_are_stable_per_attempt():
    a = event_id("j", 1, "candidate.ready", "0")
    assert a == event_id("j", 1, "candidate.ready", "0")
    assert a != event_id("j", 2, "candidate.ready", "0") != event_id("j", 1, "candidate.ready", "1")
    body = json.loads(envelope(a, "candidate.ready", "j", {"index": 0}))
    assert body["eventId"] == a and body["occurredAt"].endswith("Z")


def test_recipes_cycle_with_new_seeds():
    plans = plan_recipes(len(RECIPES) + 2)
    assert [r.key for r, _ in plans[:3]] == ["signature", "artist", "crowd"]
    assert len({s for _, s in plans}) == len(plans)
    assert plans[len(RECIPES)][0] is RECIPES[0]


def test_section_end_fits_the_target_length():
    beats = np.arange(0, 100, 0.5)
    assert section_end(beats, 10, 3.0) == 16
    assert section_end(beats, 10, 3.2) == 16
    assert section_end(beats, 190, 60.0) == len(beats) - 1


def test_fit_end_trims_or_extends_the_last_song_on_its_beats():
    beats = np.arange(0, 100, 0.5)
    assert fit_end(beats, 100, 4.2, 40) == 92
    assert fit_end(beats, 100, -3.0, 40) == 106
    assert fit_end(beats, 100, 40.0, 60) == 60


def test_style_bias_prefers_tagged_shots():
    rows = [{"vlm_tags": json.dumps({"performer": True, "energy": "high"})},
            {"vlm_tags": json.dumps({"performer": False, "energy": "low"})},
            {"artist_visible": 0.2, "scene": "crowd"}]
    assert shot_features(rows[2])["crowd"] == 1.0
    bias = style_bias(rows, {"performer": 1.0})
    assert bias.argmax() == 0 and abs(bias.mean()) < 1e-9
    assert style_bias(rows, {}) is None


def _edl(clips):
    shots = [{"path": f"/x/{c}.mov", "start_beat": 4 * i, "end_beat": 4 * i + 4} for i, c in enumerate(clips)]
    return {"n_beats": 4 * len(clips), "shots": shots}


def test_overlap_detects_near_duplicates():
    a, b = _edl(["a", "b", "c", "d"]), _edl(["a", "b", "c", "e"])
    assert overlap(a, a) == 1.0 and overlap(a, b) == 0.75
    assert too_similar(b, [a]) and not too_similar(_edl(["d", "c", "b", "a"]), [a])


def test_contract_edl_marks_generated_bridges():
    c1, c2, c3 = (f"00000000-0000-4000-8000-00000000000{i}" for i in (1, 2, 3))
    tl = {"shots": [{"F0": 0, "F1": 48, "path": f"/c/{c1}.mov", "src_in_s": 1.0, "speed": 1.0},
                    {"F0": 48, "F1": 96, "path": f"/c/{c2}.mov", "src_in_s": 0.0, "speed": 1.0},
                    {"F0": 96, "F1": 144, "path": f"/c/{c3}.mov", "src_in_s": 2.0, "speed": 0.5}],
          "cuts": [{"index": 0, "C": 48, "a": 10, "b": 11, "render": "generated"},
                   {"index": 1, "C": 96, "a": 0, "b": 0, "render": "hard_cut"}]}
    audio = {"source": "track", "trackOffsetS": 32.0}
    out = to_contract({"duration_s": 6.0}, tl, {0: {"mp4": "b.mp4"}}, audio, {"key": "signature", "label": "x"})
    kinds = [s["kind"] for s in out["shots"]]
    assert kinds == ["fan", "generated", "fan", "fan"]
    assert [s["n"] for s in out["shots"]] == [1, 2, 3, 4]
    assert all(a["end"] == b["start"] for a, b in zip(out["shots"], out["shots"][1:]))
    assert out["shots"][0] == {"n": 1, "start": 0.0, "end": 1.583, "kind": "fan", "clipId": c1,
                               "transitionIn": "cut", "srcIn": 1.0, "srcOut": 2.583}
    assert out["shots"][1]["clipId"] is None and out["shots"][1]["transitionIn"] == "bridge"
    assert out["shots"][3]["srcOut"] == pytest.approx(3.0)
    assert out["audio"] == {"source": "track", "trackOffsetS": 32.0}
    assert clips_used(out) == [c1, c2, c3]
    fallback = to_contract({"duration_s": 6.0}, tl, {0: {"fallback": "luma_fade"}}, audio)
    assert [s["kind"] for s in fallback["shots"]] == ["fan", "fan", "fan"] and "recipe" not in fallback


def request_v2(n_tracks: int = 2) -> dict:
    body = request()
    track = body.pop("track")
    body["contractVersion"] = "0.2"
    body["tracks"] = [{**track, "trackId": f"00000000-0000-4000-9000-{k:012d}", "filename": f"s{k}.mp3"}
                      for k in range(n_tracks)]
    return body


def test_v2_requests_carry_several_songs_with_ids():
    req = JobRequest.model_validate(request_v2(3))
    assert [t.filename for t in req.songs] == ["s0.mp3", "s1.mp3", "s2.mp3"]
    assert [t.filename for t in JobRequest.model_validate(request()).songs] == ["t.mp3"]
    missing = request_v2(2)
    del missing["tracks"][1]["trackId"]
    for bad in (missing, {**request_v2(2), "tracks": []}, {**request(), "contractVersion": "0.2"}):
        with pytest.raises(ValueError):
            JobRequest.model_validate(bad)
    one, other = request_v2(2), request_v2(3)
    other["jobId"] = one["jobId"]
    assert fingerprint(JobRequest.model_validate(one)) != fingerprint(JobRequest.model_validate(other))


def test_audio_v2_lists_lead_songs_and_transitions():
    edl = {"duration_s": 8.0, "beats": {"time_s": [0, 1, 2, 3, 4, 5, 6, 7], "track": [0, 0, 0, 0, 1, 1, 1, 1],
                                         "src_beat": [10, 11, 12, 13, 4, 5, 6, 7]},
           "audio_transitions": [{"index": 0, "from_track": 0, "to_track": 1, "start_s": 2.0, "end_s": 4.0,
                                  "technique": "generated_bridge"}]}
    beat_times = [[0.5 * b for b in range(40)], [2.0 + 0.5 * b for b in range(20)]]
    out = audio_v2(edl, beat_times, ["a", "b"], [{"index": 0, "rendered_as": "ace_base"}])
    assert out["tracks"] == [{"trackId": "a", "start": 0.0, "end": 4.0, "srcIn": 5.0, "srcOut": 7.0},
                             {"trackId": "b", "start": 4.0, "end": 8.0, "srcIn": 4.0, "srcOut": 6.0}]
    assert out["transitions"] == [{"fromTrackId": "a", "toTrackId": "b", "start": 2.0, "end": 4.0,
                                   "technique": "generated_bridge", "generated": True}]
    fell_back = audio_v2(edl, beat_times, ["a", "b"], [{"index": 0, "rendered_as": "dsp"}])
    assert fell_back["transitions"][0]["generated"] is False


def _call(tmp_path, fn):
    async def go():
        store = Store(tmp_path / "j.sqlite3", "omnimix-1@test")
        async with TestClient(TestServer(api.build(store, settings(tmp_path)))) as client:
            return await fn(client)
    return asyncio.run(go())


def test_http_auth_validation_and_idempotency(tmp_path):
    auth = {"Authorization": f"Bearer {KEY}"}
    body = request()

    async def flow(c):
        out = [(await c.post("/v1/jobs", json=body)).status]
        out.append((await c.post("/v1/jobs", json={"jobId": "x"}, headers=auth)).status)
        r = await c.post("/v1/jobs", json=request(aspect="9:16"), headers=auth)
        out.append((r.status, (await r.json())["error"]["code"]))
        out.append((await c.post("/v1/jobs", json=body, headers=auth)).status)
        r = await c.post("/v1/jobs", json=body, headers=auth)
        out.append((r.status, (await r.json())["status"]))
        out.append((await c.get(f"/v1/jobs/{uuid.uuid4()}", headers=auth)).status)
        r = await c.post(f"/v1/jobs/{body['jobId']}/cancel", headers=auth)
        out.append((r.status, (await r.json())["status"]))
        out.append((await c.get("/health")).status)
        return out

    assert _call(tmp_path, flow) == [401, 400, (400, "unsupported_aspect"), 202, (200, "queued"), 404,
                                     (202, "cancelled"), 200]


def test_inputs_are_cached_by_object_not_by_signature(tmp_path, monkeypatch):
    from omnimix.service import transfer
    calls = []

    def fake_download(url, dest, sha256=None, timeout_s=120):
        calls.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"clip")
        return dest

    monkeypatch.setattr(transfer, "download", fake_download)
    a = "http://s3/omnirecord-media/orgs/o/events/e/clips/c1/original.mov?X-Amz-Signature=aaa"
    b = "http://s3/omnirecord-media/orgs/o/events/e/clips/c1/original.mov?X-Amz-Signature=bbb"
    assert transfer.object_id(a) == transfer.object_id(b) != transfer.object_id(a.replace("c1", "c2"))
    out = transfer.fetch(a, tmp_path / "job1" / "c1.mov", tmp_path / "cache")
    transfer.fetch(b, tmp_path / "job2" / "c1.mov", tmp_path / "cache")
    assert out.read_bytes() == b"clip" and (tmp_path / "job2" / "c1.mov").exists()
