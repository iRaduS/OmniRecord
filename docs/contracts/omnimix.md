# OmniMix-1 contract (v0.1 draft)

OmniMix-1 runs on the GPU cluster and is built by a colleague in a separate repo. The integration is **HTTP + webhooks** ([ADR-0004](../decisions/0004-omnimix-http-webhooks.md)). Files never travel through either API: OmniMix downloads its inputs from and uploads its outputs to our S3 (RustFS) through presigned URLs that we put in the job.

Signing, idempotency, retries and error shape follow [the common rules](README.md).

## What OmniMix gets and returns

- **In:** the event's song track (required) and a snapshot of 1–200+ fan clips of at most 15 s each.
- **Out:** N candidate mashups of about 3 minutes, plus one EDL (shot list) per candidate. OmniMix may leave clips out.

## 1. Submit a job: `POST {OMNIMIX_URL}/v1/jobs`

`Authorization: Bearer {OMNIMIX_API_KEY}`

```json
{
  "contractVersion": "0.1",
  "jobId": "3f0c5a8e-1c2d-4b7a-9a51-0d2f7a6b9e10",
  "event": {
    "id": "7d1e…", "artist": "Artist Name", "title": "Live at Arena",
    "venue": "Arena", "city": "Bucharest", "date": "2026-12-12"
  },
  "track": {
    "url": "https://<public-s3>/omnirecord-media/orgs/…/track/….wav?X-Amz-…",
    "filename": "song.wav", "mime": "audio/wav",
    "durationS": 214.3, "sha256": "9b1f…"
  },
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
- `jobId` is our render job id and the idempotency key.
- `submissionId` lets OmniMix prefer variety across contributors if it wants to. It carries no personal data.
- `output.uploads` has exactly `candidates` entries. If OmniMix produces fewer, it uploads only those and reports the count in `job.completed`.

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
  "candidates": [{ "index": 0, "status": "uploaded", "durationS": 181.2 }],
  "modelVersion": "omnimix-1@2026-12-12",
  "error": null
}
```

## 3. Cancel (optional): `POST {OMNIMIX_URL}/v1/jobs/{jobId}/cancel` → `202`

## 4. Webhooks: `POST {callbackUrl}`

Body envelope:

```json
{ "eventId": "…", "type": "candidate.ready", "jobId": "…", "occurredAt": "2026-12-12T15:04:05Z", "data": { } }
```

| `type` | `data` | Our reaction |
|---|---|---|
| `job.started` | `{ "modelVersion": "…" }` | render → `running` |
| `job.progress` | `{ "progress": 0.0–1.0, "stage": "planning|bridging|rendering" }` | progress bar |
| `candidate.ready` | `{ "index": 0, "durationS": 181.2, "width": 1080, "height": 1920, "edlUploaded": true }` | HEAD the object, then enqueue `candidate.analyze` |
| `job.completed` | `{ "candidates": [{ "index": 0, "durationS": 181.2 }], "modelVersion": "…", "stats": { "clipsUsed": 41, "gpuSeconds": 2210 } }` | render → `completed`; scoring starts once every candidate is analyzed |
| `job.failed` | `{ "code": "…", "message": "…", "retryable": false }` | render → `failed`, shown with a retry button |

Send `candidate.ready` only after the PUT to S3 has succeeded.

## 5. Output files

**Video:** MP4, H.264 (High profile, yuv420p), AAC 48 kHz stereo, constant frame rate, `+faststart`, at most 1080 px on the short side, duration within ±2 s of `targetDurationS`. The admin plays it in the browser and the analyzer reads it, so these constraints matter.

**EDL (`*.edl.json`):**

```json
{
  "version": "0.1",
  "durationS": 181.2,
  "fps": 30,
  "audio": { "source": "track", "trackOffsetS": 32.0 },
  "shots": [
    { "n": 1, "start": 0.0, "end": 2.1, "kind": "fan", "clipId": "c_19…", "srcIn": 3.4, "srcOut": 5.5, "transitionIn": "cut" },
    { "n": 2, "start": 2.1, "end": 2.9, "kind": "generated", "clipId": null, "transitionIn": "bridge" }
  ]
}
```

- `kind: "generated"` marks frames OmniMix synthesized (for example Wan2.2 bridge transitions). We use it for disclosure and in the editor pass.
- `clipId` and `srcIn`/`srcOut` let us credit exactly the contributors whose footage appears in the winner.
- `audio.trackOffsetS` says which part of the song the 3 minutes cover.

## 6. Networking

- OmniMix must reach `<public-s3>` (GET inputs, PUT outputs) and `<public-api>` (webhooks).
- We must reach `OMNIMIX_URL`.
- How the cluster reaches the Mac mini, and the reverse, is an open item in [INFRA.md](../INFRA.md#4-networking).

## 7. Mock

`services/mocks/omnimix-mock` implements this contract exactly:
- It cuts random clips on the track's beat grid with ffmpeg up to `targetDurationS` (shortened in dev with `MOCK_DURATION_S`).
- It writes a real EDL, uploads through the presigned URLs, and sends every webhook with realistic delays.
- `MOCK_FAIL_RATE` injects failures.

The real OmniMix can be swapped in by changing `OMNIMIX_URL`.

## 8. Open questions for the OmniMix owner

1. Default and maximum number of candidates per job? Is there a wall-clock estimate per candidate (to set `OMNIMIX_TIMEOUT`)?
2. Aspect: vertical 9:16 for Reels, or 16:9? Should it be a per-event setting?
3. Track format preference (WAV 48 kHz?) and maximum length. Does OmniMix sync clips to the track itself, or should we pre-compute sync offsets (as `../crowdcut-sample/sync.py` does)?
4. Can the EDL include `kind: "generated"` shots and source in/out points as above?
5. Maximum clips per job, and minimum for a usable result?
6. Can the cluster make outbound HTTPS calls to public hostnames, and can it expose an inbound endpoint (or does it need a tunnel or a pull model)?
