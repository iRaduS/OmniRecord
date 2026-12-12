# OmniMix-1 contract (v0.2)

OmniMix-1 runs on the GPU cluster (dgx11, 8× V100) and lives in its own repo there (`omni_records`, service in `src/omnimix/service/`). The integration is **HTTP + webhooks** ([ADR-0004](../decisions/0004-omnimix-http-webhooks.md)). Files never travel through either API: OmniMix downloads its inputs from and uploads its outputs to our S3 (RustFS) through presigned URLs that we put in the job.

Signing, idempotency, retries and error shape follow [the common rules](README.md).

## What OmniMix gets and returns

- **In:** the event's songs (1 to 4) and a snapshot of 1–200+ fan clips of at most 15 s each.
- **Out:** N candidate mashups of about 3 minutes, plus one EDL (shot list) per candidate. OmniMix may leave clips out.

## 1. Submit a job: `POST {OMNIMIX_URL}/v1/jobs`

`Authorization: Bearer {OMNIMIX_API_KEY}`

```json
{
  "contractVersion": "0.2",
  "jobId": "3f0c5a8e-1c2d-4b7a-9a51-0d2f7a6b9e10",
  "event": {
    "id": "7d1e…", "artist": "Artist Name", "title": "Live at Arena",
    "venue": "Arena", "city": "Bucharest", "date": "2026-12-12"
  },
  "tracks": [
    {
      "trackId": "d673892a-…", "url": "https://<public-s3>/omnirecord-media/orgs/…/track/….wav?X-Amz-…",
      "filename": "song.wav", "mime": "audio/wav", "durationS": 214.3, "sha256": "9b1f…"
    }
  ],
  "clips": [
    {
      "clipId": "c_19…", "url": "https://<public-s3>/…/original.mov?X-Amz-…",
      "mime": "video/quicktime", "durationS": 14.2,
      "width": 1080, "height": 1920, "fps": 29.97, "rotation": 0,
      "sha256": "77ad…", "submissionId": "s_03…"
    }
  ],
  "output": {
    "candidates": 10,
    "targetDurationS": 180,
    "aspect": "9:16",
    "uploads": [
      { "index": 0,
        "videoPutUrl": "https://<public-s3>/…/candidates/<id0>.mp4?X-Amz-…",
        "edlPutUrl": "https://<public-s3>/…/candidates/<id0>.edl.json?X-Amz-…" }
    ]
  },
  "callbackUrl": "https://<public-api>/v1/webhooks/omnimix",
  "urlsExpireAt": "2026-12-13T12:00:00Z"
}
```

Field notes:
- `jobId` is our render job id and the idempotency key (see "Idempotency" below).
- `tracks`: every song of the event, 1 to 4 (OmniMix takes up to 5). OmniMix orders them by tempo, key and a rising energy curve, plays a phrase-aligned section of each and mixes the transitions (8 bars, beatmatched, stem EQ, filter or echo; an ACE-Step bridge where two songs clash). Every song plays in every candidate, and all candidates of a job share one mix: they differ in the video edit.
- Contract 0.1 sent one `track` instead of `tracks`; OmniMix still accepts it and answers with a 0.1 EDL.
- `submissionId` lets OmniMix prefer variety across contributors if it wants to. It carries no personal data.
- `output.uploads` has exactly `candidates` entries. If OmniMix produces fewer, it uploads only those and reports the count in `job.completed`.
- OmniMix PUTs with `Content-Type: video/mp4` for the video and `application/json` for the EDL: the URLs are signed with that header.
- `output.aspect`: OmniMix-1 renders `16:9` (1280×704) only, as trained. Anything else is `400 unsupported_aspect`.

Idempotency:
- The same `jobId` with the same inputs (track, clip ids, output spec; URLs may differ) is a replay: `200` with the current job. OmniMix keeps the newest URLs of an active job, so a replay refreshes them.
- The same `jobId` with different inputs while the job is active is `409 job_conflict`.
- The same `jobId` after the job `failed` or was `cancelled` starts a new attempt (`202`): that is how Retry works. Webhook event ids include the attempt, so the new attempt's events are not deduplicated against the old ones.
- Uploads go to fixed keys, so a repeated PUT overwrites the same object. A failed PUT is retried for about 6 minutes, and once more before `job.completed`; only then is the candidate left out. A restarted OmniMix re-queues its running job and skips candidates that attempt already uploaded.
- Inputs are cached on the cluster by object (the presigned URL's path, which holds the clip or track id), so a new render of the same event downloads only new clips.

Responses:

| Status | Body | Meaning |
|---|---|---|
| `202` | `{ "jobId": "…", "status": "queued" }` | accepted |
| `200` | the current job, as in `GET` | `jobId` already known (idempotent replay) |
| `400` | error `invalid_request` | schema violation; not retried |
| `401` | error `unauthorized` | |
| `503` | error `busy`, `retryable: true` | we retry with backoff |

## 2. Job status: `GET {OMNIMIX_URL}/v1/jobs/{jobId}`

Used for reconciliation when webhooks go quiet.

```json
{
  "jobId": "…", "status": "queued|running|completed|failed|cancelled",
  "progress": 0.42,
  "stage": "bridging",
  "candidates": [{ "index": 0, "status": "uploaded", "durationS": 181.2, "width": 1280, "height": 704 }],
  "modelVersion": "omnimix-1@2026-12-12",
  "error": null
}
```

`candidates` lists the uploaded ones. `stage`, `width` and `height` are optional.

## 3. Cancel (optional): `POST {OMNIMIX_URL}/v1/jobs/{jobId}/cancel` → `202`

## 4. Webhooks: `POST {callbackUrl}`

Body envelope:

```json
{ "eventId": "…", "type": "candidate.ready", "jobId": "…", "occurredAt": "2026-12-12T15:04:05Z", "data": { } }
```

| `type` | `data` | Our reaction |
|---|---|---|
| `job.started` | `{ "modelVersion": "…" }` | render → `running` |
| `job.progress` | `{ "progress": 0.0–1.0, "stage": "downloading|analyzing|tagging|planning|bridging|rendering" }` | progress bar |
| `candidate.ready` | `{ "index": 0, "durationS": 181.2, "width": 1080, "height": 1920, "edlUploaded": true }` | HEAD the object, then enqueue `candidate.analyze` |
| `job.completed` | `{ "candidates": [{ "index": 0, "durationS": 181.2 }], "modelVersion": "…", "stats": { "clipsUsed": 41, "gpuSeconds": 2210 } }` | render → `completed`; scoring starts once every candidate is analyzed |
| `job.failed` | `{ "code": "…", "message": "…", "retryable": false }` | render → `failed`, shown with a retry button |

Send `candidate.ready` only after the PUT to S3 has succeeded.

## 5. Output files

**Video:** MP4, H.264 (High profile, yuv420p), AAC 48 kHz stereo, constant frame rate, `+faststart`, at most 1080 px on the short side, duration within ±2 s of `targetDurationS`. The admin plays it in the browser and the analyzer reads it, so these constraints matter.

**EDL (`*.edl.json`):**

```json
{
  "version": "0.2",
  "durationS": 181.2,
  "fps": 24,
  "audio": {
    "tracks": [
      { "trackId": "d673892a-…", "start": 0.0, "end": 49.1, "srcIn": 37.0, "srcOut": 86.1 },
      { "trackId": "1c0be44e-…", "start": 49.1, "end": 96.3, "srcIn": 24.9, "srcOut": 72.0 }
    ],
    "transitions": [
      { "fromTrackId": "d673892a-…", "toTrackId": "1c0be44e-…", "start": 35.0, "end": 49.1,
        "technique": "generated_bridge", "generated": true }
    ]
  },
  "shots": [
    { "n": 1, "start": 0.0, "end": 2.1, "kind": "fan", "clipId": "c_19…", "srcIn": 3.4, "srcOut": 5.5, "transitionIn": "cut" },
    { "n": 2, "start": 2.1, "end": 2.9, "kind": "generated", "clipId": null, "transitionIn": "bridge" }
  ]
}
```

- `kind: "generated"` marks frames OmniMix synthesized (for example Wan2.2 bridge transitions). We use it for disclosure and in the editor pass.
- `clipId` and `srcIn`/`srcOut` let us credit exactly the contributors whose footage appears in the winner.
- `audio.tracks` lists the song leading each stretch of the output, its transition to the next song included, with the seconds of the song it plays (`srcIn`–`srcOut`). The incoming song already plays under each transition.
- `audio.transitions[].generated` is true when OmniMix synthesized that transition's audio (ACE-Step). Like `kind: "generated"` shots, it must be disclosed. A planned `generated_bridge` that fell back to a DSP blend has `generated: false`.
- A 0.1 EDL has `audio: { "source": "track", "trackOffsetS": 32.0 }` instead: one song, from that second.
- `recipe` (optional) names how the candidate was edited, for example `{ "key": "artist", "label": "Artist focus" }`.
- A generated bridge that fails OmniMix's quality check is drawn as a luma fade and listed as a `cut`.

### How OmniMix makes N different candidates

One job analyses the clip pool once (ingest, clip-to-song sync, music analysis, SigLIP 2 shot features, Qwen3-VL-8B + LoRA tags per clip). Each candidate then plans its own edit from a recipe, in this order:

| # | `recipe.key` | planner | what changes |
|---|---|---|---|
| 0 | `signature` | learned EditMixPlanner + coupler | the model's own cut |
| 1 | `artist` | learned | shot choice biased toward clips Qwen3-VL tagged `performer`, high energy, sharp and steady |
| 2 | `crowd` | rules (R4 cut grammar, seeded) | crowd, pyro, lasers, confetti; shorter shots (2–8 beats), more bridges |
| 3 | `steady` | rules | clean footage (no blur, shake or overexposure), longer shots |
| 4 | `everyone` | learned | the strongest shot diversity, so every contributor appears |

From the sixth on, the list repeats with new seeds. A plan that shows the same clip on 60 % or more of the beats of an earlier candidate is re-planned with a new seed. In the first 3-candidate run the candidates shared 4–6 % of their beats.

## 6. Networking

- OmniMix must reach S3 (GET inputs, PUT outputs) and our webhook; we must reach `OMNIMIX_URL`.
- For now this is an SSH tunnel from the machine that runs the API (`yarn omnimix:tunnel`, [INFRA.md §4](../INFRA.md#4-networking)). URLs for OmniMix are presigned for `OMNIMIX_S3_ENDPOINT` and the callback is `OMNIMIX_CALLBACK_URL`: both are the cluster's ends of the tunnel.
- Without a callback URL the API works in polling mode. It reconciles every in-flight render with `GET /v1/jobs/{id}` every `OMNIMIX_POLL_S` anyway.

## 7. Mock

`services/mocks/omnimix-mock` implements this contract exactly:
- It cuts random clips on the track's beat grid with ffmpeg up to `targetDurationS` (shortened in dev with `MOCK_DURATION_S`).
- It writes a real EDL, uploads through the presigned URLs, and sends every webhook with realistic delays.
- `MOCK_FAIL_RATE` injects failures.

The real OmniMix can be swapped in by changing `OMNIMIX_URL`.

## 8. Answers from the OmniMix side (2026-12-12)

1. **Candidates and time:** 3 by default (`OMNIMIX_CANDIDATES`), at most 20. One job runs at a time on all 8 GPUs. Three 3-minute candidates from 24 clips took 11 min 18 s: about 2 min of analysis, then about 3 min per candidate (Wan bridges, ~130 s), with each final encode overlapping the next candidate's bridges. `OMNIMIX_TIMEOUT_MIN` defaults to 180.
2. **Aspect:** 16:9 (1280×704, 24 fps), the format the bridge LoRA was trained and evaluated on. Vertical clips are centre-cropped.
3. **Songs:** up to 4 per event since contract 0.2 (OmniMix fits about one song per 40 s, so 4 in 3 minutes), any of WAV, FLAC, MP3, M4A, OGG or AAC. OmniMix beat-tracks every song and syncs each clip to the song it hears (clips whose audio matches are anchored; the rest are free B-roll). The output covers about `targetDurationS`, built from each song's most energetic sections; the API caps `targetDurationS` at the songs' total length.
4. **EDL:** yes. `generated` shots for Wan2.2 bridges, `srcIn`/`srcOut` per fan shot, plus `recipe`.
5. **Clips:** the platform's `MIN_READY_CLIPS` (20) is the floor. OmniMix works from one clip, but variety between candidates needs a pool. No upper limit was hit with 27 clips.
6. **Networking:** the cluster has no inbound route from us and no tailnet. The SSH tunnel above covers both directions.
