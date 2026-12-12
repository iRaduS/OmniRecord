# Architecture

NestJS is the backend: one API in front of Postgres, RabbitMQ for jobs, and workers (Python analyzer, NestJS swarm worker) that consume RabbitMQ. Our stack runs in docker compose: on each developer's machine for development, and on the Mac mini for the shared environment and the demo. Files live in **external S3 storage**: RustFS, running standalone on the Mac mini outside our stack. We treat it like any third-party S3 provider.

## 1. System overview

```mermaid
flowchart LR
  subgraph Browsers
    WEB["apps/web<br/>presentation"]
    ADMIN["apps/admin<br/>dashboard"]
    UP["apps/upload<br/>fan upload (QR)"]
  end

  subgraph Stack["docker compose (laptop, or Mac mini for the shared env)"]
    API["services/api<br/>NestJS + auth"]
    PG[("Postgres")]
    MQ[["RabbitMQ"]]
    SW["services/swarm-worker<br/>NestJS"]
    AN["services/analyzer<br/>Python: media + ingestion"]
  end

  S3[("External S3<br/>RustFS on the Mac mini")]
  OMX["OmniMix-1<br/>GPU cluster"]
  SOC["YouTube, Instagram, TikTok"]
  LLM["LLM backends<br/>llm-bridge, Ollama, APIs"]

  WEB -- "Open dashboard" --> ADMIN
  ADMIN -- "REST + JWT" --> API
  UP -- "REST + link token" --> API
  UP -- "presigned PUT" --> S3
  ADMIN -- "presigned GET" --> S3

  API --> PG
  SW --> PG
  API <--> MQ
  SW <--> MQ
  AN <--> MQ
  AN <--> S3
  SW --> S3
  SW --> LLM

  API -- "POST /v1/jobs" --> OMX
  OMX -- "webhooks" --> API
  OMX <-- "presigned GET/PUT" --> S3
  AN -- "ingestion scrapers" --> SOC
```

## 2. Components

| Component | Tech | Responsibility |
|---|---|---|
| `apps/web` | Vite + React | Presentation site, static, with a link to the dashboard. |
| `apps/admin` | Vite + React + shadcn | Dashboard: sign-in, orgs, events, track upload, links and QR, submissions, personas, renders, results, picking a winner. Talks only to the API. |
| `apps/upload` | Vite + React | Mobile-first public page behind the QR. Small bundle, direct-to-S3 uploads, per-file retry. |
| `services/api` | NestJS (Fastify) + Prisma | The only door to the data. Auth (email + password, JWT + rotating refresh cookie), org endpoints, public upload endpoints, webhooks (HMAC), presigning, the **orchestrator**, and the consumers for analyzer results and outbound HTTP jobs. |
| `services/swarm-worker` | NestJS standalone + Prisma | Consumes `swarm.*` jobs: perception, editor pass, persona agents, aggregation. Owns the LLM provider layer. |
| `services/analyzer` | Python 3.12 (ffmpeg, OpenCV, librosa) | Consumes `media.probe`, `candidate.analyze` and `ingestion.request`. Persona ingestion is the colleague's scrapers ([contracts/ingestion.md](contracts/ingestion.md)). One image runs as two compose services, split by `ANALYZER_JOB_TYPES`: `analyzer` for media and `ingestion` for scrapes, so a long scrape never holds up probing. Stateless: reads S3, writes S3, publishes results. Never touches the database. |
| `services/llm-bridge` | Node, small | On the Mac mini. OpenAI-compatible `/v1/chat/completions` over CLI agents (`codex exec`, `claude -p`). |
| `services/mocks/*` | Node | `omnimix-mock` implements the real OmniMix contract, so the whole flow runs without the GPU. `ingestion-mock` belonged to the old HTTP ingestion path; the analyzer's ingestion stub replaces it ([ADR-0008](decisions/0008-ingestion-in-repo.md)). |
| `packages/contracts` | zod | DTOs, queue messages, webhook payloads, persona card, verdict. Exported as JSON Schema for Python and colleagues. |
| `packages/db` | Prisma | Schema, migrations and client shared by `api` and `swarm-worker`. |
| Postgres 16 | docker | All domain data, auth, job rows. |
| RabbitMQ | docker | Job dispatch, retries, dead letters. |
| External S3 (RustFS) | standalone on the Mac mini, **not part of our compose** | S3-compatible storage for clips, tracks, candidates and analysis artifacts. Reached only through the `S3_*` env settings, so any S3 provider can replace it. |

## 3. Environments

| Environment | Where | Postgres + RabbitMQ | Used for |
|---|---|---|---|
| **local** | each developer's machine | their own containers | development; your workers only see your jobs |
| **shared** | the Mac mini | containers on the Mac mini, bound to its Tailscale IP | colleagues' integration (OmniMix, ingestion), seeded demo data, the demo itself |

- **The external S3 bucket is shared by both.** Object keys contain org and event UUIDs, so local and shared data never collide.
- **The shared environment runs `main`.** Workers pointed at it from a laptop add capacity, but only run them from `main`, so every consumer runs the same code.

## 4. Event lifecycle

```mermaid
stateDiagram-v2
  [*] --> draft
  draft --> collecting: link published (artist + track ready)
  collecting --> rendering: Generate (enough ready clips)
  rendering --> scoring: OmniMix job.completed (at least 1 candidate)
  scoring --> review: all candidates scored, top-K chosen
  review --> completed: organizer picks a winner
  rendering --> failed
  scoring --> failed
  failed --> rendering: retry
  review --> rendering: re-render with new clips
```

- **Personas are a parallel track.** `events.persona_status` moves `pending → ready | fallback | failed`.
  - **Start.** The organizer starts ingestion with the **Build personas** button in the admin, once the artist's handles are in. That calls `POST /v1/events/:id/ingestion`, which enqueues `ingestion.request`. Pressing it again builds a new set.
  - **Order.** A render may start before personas arrive, but scoring waits for them.
  - **Fallback.** If ingestion fails and the event allows it, the bundled default persona set is used and the event is marked `fallback`.
- **A render takes a snapshot.** The ready, non-excluded clips at Generate time are recorded in `render_job_clips`. The link may stay open; later clips go into the next render.

## 5. Main sequence

```mermaid
sequenceDiagram
  autonumber
  participant O as Organizer (admin)
  participant F as Fan (upload)
  participant API as api
  participant S3 as RustFS
  participant MQ as RabbitMQ
  participant AN as analyzer
  participant OMX as OmniMix-1
  participant SW as swarm-worker

  O->>API: sign in, create event, upload track (presigned), publish link
  O->>API: Build personas (artist name + handles)
  API->>MQ: ingestion.request
  MQ->>AN: ingestion.request (ingestion service)
  AN->>S3: raw scraped data under ingestion/{requestId}/
  F->>API: POST submission (contributors, consent, file list)
  API-->>F: presigned PUT URLs
  F->>S3: PUT clips
  F->>API: complete submission
  API->>MQ: media.probe per clip
  MQ->>AN: media.probe
  AN->>S3: thumb + proxy
  AN->>MQ: result (duration, streams, ok or rejected)
  MQ->>API: persist clip status
  AN->>MQ: result (personas ready)
  MQ->>API: persist persona set
  O->>API: Generate
  API->>OMX: POST /v1/jobs (presigned GET clips + track, PUT URLs for outputs)
  OMX->>S3: GET inputs, PUT candidates + EDLs
  OMX-->>API: webhooks candidate.ready ... job.completed
  API->>MQ: candidate.analyze per candidate
  AN->>S3: dossier.json + keyframes
  API->>MQ: swarm.perceive, swarm.editor
  API->>MQ: swarm.evaluate x (personas x candidates x repeats)
  SW->>SW: persona agents (LLM)
  API->>MQ: swarm.aggregate
  SW->>API: candidate_scores, ranking (via DB + event)
  O->>API: view top-K, pick winner
```

The admin polls progress endpoints (TanStack Query `refetchInterval`) while a render or swarm is running. Server-sent events are an easy upgrade later.

## 6. Orchestration

The orchestrator lives in `services/api/src/orchestrator`. It consumes **signals** and applies the actions returned by one pure function:

```ts
decide(state: EventSnapshot, signal: Signal): Action[]
```

- **Signals:** `event.link_published`, `media.probed`, `personas.received`, `personas.failed`, `render.requested`, `omnimix.candidate_ready`, `omnimix.completed`, `omnimix.failed`, `candidate.analyzed`, `candidate.perceived`, `evaluation.done`, `evaluation.failed`, `aggregation.done`.
- **Actions:** `enqueue(jobType, ref)`, `setStatus(entity, status)`, `callOmniMix(renderJobId)`, `requestIngestion(eventId)`.

All ordering rules, quorums and idempotency rules live in `decide()` and are unit-tested without I/O. The surrounding code only loads the snapshot, calls `decide()` and executes the actions inside a transaction.

## 7. Jobs and queues

**Postgres is the source of truth** ([ADR-0007](decisions/0007-rabbitmq-with-job-table.md)). Every unit of work is a row in `jobs` (`queued → running → done | failed`, with attempts and the last error). RabbitMQ only moves `{ jobId, type, attempt, correlationId }`. TS workers load everything else from the database by `jobId`. Python workers can't read the database, so their message carries the S3 keys and parameters they need.

| Job type | Consumer | Input | Output |
|---|---|---|---|
| `media.probe` | analyzer | clip or track S3 key | ffprobe facts, a thumbnail (a waveform for tracks), `proxy.mp4` (clips) or `.normalized.m4a` (tracks), accept or reject reason; published as a result message |
| `ingestion.request` | analyzer (`ingestion` service) | artist name, handles, persona count | `ingestion/{requestId}/raw/*` + persona set; published as a result message ([contracts/ingestion.md](contracts/ingestion.md)) |
| `omnimix.submit` | api | render job id | outbound `POST /v1/jobs` to OmniMix, retried |
| `candidate.analyze` | analyzer | candidate key + EDL key | `analysis/dossier.json` + `analysis/frames/*.jpg`; published as a result message |
| `swarm.perceive` | swarm-worker | candidate id | shot-by-shot perception (vision LLM), stored on the candidate |
| `swarm.editor` | swarm-worker | candidate id | editor review (craft scores), stored on the candidate |
| `swarm.evaluate` | swarm-worker | candidate × persona × repeat | one verdict row in `evaluations` |
| `swarm.aggregate` | swarm-worker | render job id | `candidate_scores`, ranks, top-K |

### RabbitMQ topology

- Exchange `omnirecord.jobs` (direct). The routing key is the job type, with one durable queue per type (`jobs.media.probe`, ...).
- Exchange `omnirecord.retry`. Per-queue retry queues with a message TTL (10 s, 60 s, 5 min) dead-letter back into `omnirecord.jobs`. After 5 attempts the message goes to `omnirecord.dlx` → `<queue>.dlq` and the job row becomes `failed`.
- Exchange `omnirecord.events` (topic). `job.done.*` and `job.failed.*` signals, plus `results.analyzer.<type>` from Python (`AnalyzerResultMessageSchema`: the job's ids and a typed `result`; `status: failed` means the job failed). Consumed by the orchestrator in `api` through `events.orchestrator`.
- Prefetch per consumer sets concurrency. For `swarm.evaluate` it equals the LLM backend's allowed concurrency.
- Python handlers run on worker threads, one per prefetched job. The pika I/O thread keeps heartbeats flowing and does all publishing and acking (`add_callback_threadsafe`). A job still has to finish within RabbitMQ's `consumer_timeout` (30 min).

### Message envelope

```json
{
  "jobId": "0f8a7c1e-...",
  "type": "candidate.analyze",
  "attempt": 1,
  "correlationId": "event:7d1e...",
  "payload": { "candidateKey": "orgs/.../candidates/....mp4", "edlKey": "orgs/.../edl.json" }
}
```

Consumers are idempotent. A job that is already `done` is acked and skipped. Writes are upserts keyed by natural keys, for example `evaluations(candidate_id, persona_id, repeat_index)`. A sweeper republishes `queued` jobs older than 2 minutes that were never started, which covers a crash between the commit and the publish.

## 8. Storage

One private bucket, `omnirecord-media`, on the external S3 service ([ADR-0003](decisions/0003-rustfs-object-storage.md)):

```
orgs/{orgId}/events/{eventId}/track/{trackId}.{ext}
orgs/{orgId}/events/{eventId}/track/{trackId}.thumb.jpg
orgs/{orgId}/events/{eventId}/track/{trackId}.normalized.m4a
orgs/{orgId}/events/{eventId}/clips/{clipId}/original.{ext}
orgs/{orgId}/events/{eventId}/clips/{clipId}/thumb.jpg
orgs/{orgId}/events/{eventId}/clips/{clipId}/proxy.mp4
orgs/{orgId}/events/{eventId}/renders/{renderJobId}/candidates/{candidateId}.mp4
orgs/{orgId}/events/{eventId}/renders/{renderJobId}/candidates/{candidateId}.edl.json
orgs/{orgId}/events/{eventId}/renders/{renderJobId}/candidates/{candidateId}/analysis/dossier.json
orgs/{orgId}/events/{eventId}/renders/{renderJobId}/candidates/{candidateId}/analysis/frames/{n}.jpg
ingestion/{requestId}/request.json
ingestion/{requestId}/raw/...            scraped data; may hold fan PII, stays in the bucket
ingestion/{requestId}/result.json
```

| Presigned URL | Used by | TTL |
|---|---|---|
| PUT clip / track | fan or admin browser | 30 min |
| GET thumb / proxy / candidate | admin browser | 15 min |
| GET clips + track | OmniMix | 24 h (the job's `urlsExpireAt`) |
| PUT candidate video + EDL | OmniMix | 24 h |

Rules:
- **The API never streams file bytes.**
- Object keys are lowercase: UUIDs, fixed names and lowercased extensions (`original.mov`, never `original.MOV`). The RustFS volume is case-insensitive (INFRA §5).
- Presign against `S3_PUBLIC_ENDPOINT`, the hostname the client will call, because SigV4 signs the host. Server-side calls (HEAD, delete, copy) use `S3_ENDPOINT`. Use path-style addressing.
- Bucket CORS allows `PUT, GET, HEAD` only from the app origins.
- After a fan's PUT, the API checks the object with HEAD (size, content type) before accepting the clip. Rejected clips' objects are deleted.
- Submissions that are never completed expire after 1 hour, and a cleanup job deletes their objects.

## 9. Security

| Surface | Control |
|---|---|
| Staff auth | Our own module ([ADR-0002](decisions/0002-postgres-and-own-auth.md)): argon2id passwords, a 15-min JWT access token, a rotating refresh token in an `httpOnly` `SameSite=Strict` cookie with reuse detection, rate-limited login. |
| Admin API | `JwtGuard` on every staff route. `OrgGuard` resolves the org from the route and checks membership and role. A cross-tenant test for every org-scoped endpoint. |
| Public upload API | Link token: 22 base62 characters (~131 bits) from a CSPRNG. Stored as a SHA-256 hash for lookup, plus AES-GCM ciphertext so members can show the QR again. Rate-limited per IP and per link. Only creates submissions; reads nothing beyond the event's public card. A short-lived submission token is used after the presign step. |
| Webhooks | HMAC-SHA256 over `timestamp.rawBody`, 5-minute tolerance, deduplicated by event id (`webhook_events`). |
| Outbound calls | Bearer API key per external service, from env. |
| Database and broker | Never published publicly. Local: localhost only. Shared: bound to the Mac mini's Tailscale IP. Only the API and workers hold credentials. |
| Storage | Private bucket, short TTLs, CORS restricted, server-side size and duration checks. |
| PII | Contributor emails are returned only to members of the owning org. Never logged or sent to LLMs. IPs are salted hashes. Raw scraped data stays in S3 under `ingestion/`. Persona cards describe segments, and the analyzer refuses cards with @mentions, emails or links. |
| LLM | Prompts carry persona cards, perception text and frames only. Candidates are anonymized ("Video A"). |

## 10. Failure handling

- **Retries** with backoff through the retry exchange; a DLQ after 5 attempts; job rows show the last error. The admin can retry a failed render or failed swarm jobs.
- **OmniMix reconciliation.** Every `OMNIMIX_POLL_S` (30 s) the API polls `GET /v1/jobs/{id}` for each submitted or running render and applies what it finds through the same `decideRender` as the webhooks (`services/api/src/renders/rules.ts`), so a missed webhook, or no webhook URL at all, only delays progress. A render unfinished `OMNIMIX_TIMEOUT_MIN` (180) after submission fails with a retry button.
- **Swarm quorum:** a candidate is scored once at least 80% of its evaluations succeed (configurable). Failed evaluations are shown, not hidden.
- **Webhook replay** is safe because deliveries are deduplicated by event id.

## 11. Observability

- JSON logs (pino) with `correlationId` (event or job) on every line. No PII.
- The `jobs` table doubles as the operations view (the admin gets a Jobs panel per event).
- The RabbitMQ management UI for queue depth and DLQs (Tailscale only on the shared environment).
- Every evaluation records its backend, model, latency, token usage (when the backend reports it) and errors, which lets us track the swarm's cost and speed per event.
