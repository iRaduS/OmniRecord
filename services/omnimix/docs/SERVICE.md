# OmniMix-1 service for OmniRecord

`python -m omnimix.service` serves OmniRecord's OmniMix contract v0.2, and still v0.1 (OmniRecord `docs/contracts/omnimix.md`):
`POST /v1/jobs`, `GET /v1/jobs/{jobId}`, `POST /v1/jobs/{jobId}/cancel`, `GET /health`, on `127.0.0.1:8090`.

## Run

```bash
scripts/omnimix_service.sh start | stop | restart | status | logs [lines]
```

- tmux session `omnimix-service`, log `service/service.log`.
- `service/service.env` (mode 600) holds `OMNIMIX_API_KEY` and `OMNIMIX_WEBHOOK_SECRET`, the same values as OmniRecord's `.env`. Optional: `OMNIMIX_PORT` (8090), `OMNIMIX_GPUS` (0-7), `OMNIMIX_BRIDGE_RES` (704), `OMNIMIX_BRIDGE_STEPS` (30), `OMNIMIX_MAX_QUEUE` (4), `OMNIMIX_MODEL_VERSION`.
- OmniRecord reaches the service, and the service reaches RustFS and the OmniRecord webhook, through `yarn omnimix:tunnel` on the machine that runs the OmniRecord API.

## How a job runs

| piece | file | role |
|---|---|---|
| HTTP API | `src/omnimix/service/app.py` | bearer auth, request validation (`contract.py`), 16:9 only |
| job store | `store.py` (`service/jobs.sqlite3`) | one row per `jobId`; replay = 200, other inputs = 409, failed/cancelled + POST = new attempt; per-attempt candidates; webhook outbox |
| runner | `runner.py` | one job at a time, each attempt in an engine subprocess; uploads candidates to the presigned PUTs (retried ~6 min, and again before completion), queues webhooks; restart re-queues running jobs and skips uploaded candidates |
| transfers | `transfer.py` | streamed GET/PUT with capped backoff; inputs cached in `service/cache/inputs/` by object (URL path), hard-linked into each job |
| engine | `engine.py` | download, ingest, sync, music analysis, SigLIP shot table, Qwen3-VL tags once; then one shared mix of every song (`choose_mix(n_tracks=)`: order, sections, transitions, fitted to the target length) and, per candidate, an EDL that reuses its transitions (`plan(audio_plan=)`), Wan bridges and an encode that overlaps the next candidate's bridges |
| recipes | `recipes.py` | candidate styles: planner arm, tag-driven shot bias (`plan(..., shot_bias=)`), pacing, diversity, bridge density, seed; re-plans near-duplicates |
| EDL | `edl.py` | OmniMix EDL + drawn timeline -> OmniRecord EDL (v0.2 `audio`: lead song per stretch and transitions, `generated` when ACE-Step rendered them) |
| webhooks | `webhooks.py` | HMAC-SHA256 signature, stable event ids per attempt, retries 1 min, 5 min, 15 min, then hourly for 24 h |

Job files: `service/jobs/<jobId>/a<attempt>/` (`request.json`, `log.txt`, `engine.stderr.log`, `candidates/<i>/`). Pipeline caches: `service/cache/`.

Output per candidate: H.264 High yuv420p 1280x704 24 fps, AAC 48 kHz stereo, faststart; length = the target, fitted to the song's beat grid.

Tests: `pytest -q tests/test_service.py`.
