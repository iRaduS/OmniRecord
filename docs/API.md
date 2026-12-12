# REST API (`services/api`)

Base path `/v1`. Swagger UI at `/docs` (generated from the NestJS DTOs, which wrap the zod schemas in `packages/contracts`). JSON is camelCase. Errors use `{ "error": { "code", "message", "retryable" } }`. The API is the only way into the data: the admin and upload apps never touch the database.

## Auth types

| Type | How | Used by |
|---|---|---|
| **Staff** | `Authorization: Bearer <access token>` (JWT, 15 min). Refresh via the `omni_rt` cookie. Org-scoped routes also pass `OrgGuard` (membership + role). | `apps/admin` |
| **Link** | the upload token in the path | `apps/upload` |
| **Submission** | `X-Submission-Token`, returned when a submission is created, valid 1 h | `apps/upload` |
| **Webhook** | HMAC signature ([contracts](contracts/README.md)) | OmniMix, ingestion |

## Auth endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/auth/signup` | `{ email, password, displayName }` → access token + refresh cookie (only while `ALLOW_SIGNUP=true`) |
| POST | `/auth/login` | `{ email, password }` → access token + refresh cookie; rate-limited |
| POST | `/auth/refresh` | rotates the refresh cookie → new access token (checks `Origin`) |
| POST | `/auth/logout` | revokes the refresh token family, clears the cookie |
| GET | `/me` | profile + memberships |

The admin app keeps the access token in memory only. On load and on any `401` it calls `/auth/refresh` once.

## Staff endpoints

| Method | Path | Role | Purpose |
|---|---|---|---|
| POST | `/orgs` | any | create an org; the caller becomes owner |
| GET | `/orgs` | any | my orgs |
| GET | `/orgs/:orgId/members` | member | list members |
| POST | `/orgs/:orgId/members` | admin | add a member by email (the user must have signed up) |
| PATCH / DELETE | `/orgs/:orgId/members/:userId` | owner | change role / remove |
| GET / POST | `/orgs/:orgId/artists` | member / admin | list / create artists |
| PATCH | `/orgs/:orgId/artists/:artistId` | admin | edit handles |
| GET / POST | `/orgs/:orgId/events` | member / admin | list (with counts) / create events (creating triggers ingestion) |
| GET / PATCH | `/orgs/:orgId/events/:eventId` | member / admin | detail (counts, statuses) / edit details and `swarmConfig` |
| POST | `/orgs/:orgId/events/:eventId/track` | admin | start the track upload → `{ trackId, putUrl, headers }` |
| POST | `/orgs/:orgId/events/:eventId/track/complete` | admin | verify the object, enqueue `media.probe` |
| GET / POST | `/orgs/:orgId/events/:eventId/links` | member / admin | list / create a link → `{ id, url }` |
| GET | `/orgs/:orgId/events/:eventId/links/:linkId` | member | includes the full `url` (decrypted) for the QR |
| PATCH | `/orgs/:orgId/events/:eventId/links/:linkId` | admin | pause, resume, revoke, change the window |
| GET | `/orgs/:orgId/events/:eventId/submissions` | member | paginated, with contributors and clip summaries |
| GET | `/orgs/:orgId/events/:eventId/clips` | member | paginated grid (filter by status, excluded) |
| GET | `/orgs/:orgId/clips/:clipId/media` | member | presigned GET for the proxy (falls back to the original) + thumb |
| PATCH | `/orgs/:orgId/clips/:clipId` | member | `{ excluded: boolean }` |
| GET | `/orgs/:orgId/events/:eventId/personas` | member | active set, fan-base facts, status |
| PATCH | `/orgs/:orgId/personas/:personaId` | admin | `{ enabled, weight }` |
| POST | `/orgs/:orgId/events/:eventId/ingestion` | admin | resend the ingestion request |
| POST | `/orgs/:orgId/events/:eventId/renders` | admin | Generate: validates rules, snapshots clips, enqueues `omnimix.submit` |
| GET | `/orgs/:orgId/events/:eventId/renders` | member | history |
| GET | `/orgs/:orgId/renders/:renderId` | member | progress: OmniMix stage, candidates, swarm progress (evaluations done/total) |
| POST | `/orgs/:orgId/renders/:renderId/retry` | admin | retry a failed render or failed swarm jobs |
| GET | `/orgs/:orgId/renders/:renderId/candidates` | member | candidates with `candidate_scores`, ordered by rank |
| GET | `/orgs/:orgId/candidates/:candidateId` | member | detail: scores, retention, verdicts per persona, editor review, EDL summary |
| GET | `/orgs/:orgId/candidates/:candidateId/media` | member | presigned GET for the video |
| GET | `/orgs/:orgId/candidates/:candidateId/credits` | member | contributors whose clips appear in this candidate (from the EDL) |
| POST | `/orgs/:orgId/events/:eventId/selection` | admin | `{ candidateId }` → event `completed` |
| GET | `/orgs/:orgId/events/:eventId/jobs` | member | operations view of the event's jobs |

## Public endpoints (fan upload)

Rate-limited per IP and per link.

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET | `/public/links/:token` | link | event card (artist, title, venue, date, cover), current consent text and version, limits (max clip seconds, size, count) |
| POST | `/public/links/:token/submissions` | link | create a submission (body below) → `{ submissionId, submissionToken, uploads: [{ clipId, putUrl, headers }] }` |
| POST | `/public/submissions/:id/complete` | submission | `{ uploadedClipIds }` → verify objects, enqueue `media.probe` |
| POST | `/public/submissions/:id/clips/:clipId/retry` | submission | a new presigned PUT for a failed upload |
| GET | `/public/submissions/:id` | submission | per-clip status for the ✓/✗ screen |

Create-submission body:

```json
{
  "contributors": [
    { "name": "Ana Pop", "email": "ana@example.com", "isPrimary": true },
    { "name": "Mihai I.", "email": "mihai@example.com", "isPrimary": false }
  ],
  "consent": { "version": "2026-12-12.1", "accepted": true },
  "files": [
    { "filename": "IMG_4411.MOV", "mime": "video/quicktime", "sizeBytes": 38211412, "clientDurationS": 13.9 }
  ]
}
```

Server rules:
- 1–10 contributors, exactly one primary
- 1–10 files, each with `sizeBytes` ≤ 200 MB, `clientDurationS` ≤ 15.0 (a pre-check only; `media.probe` decides) and an allowed mime type
- an active link inside its time window and under `max_submissions`

## Webhooks

| Method | Path | From |
|---|---|---|
| POST | `/webhooks/omnimix` | OmniMix-1 ([contract](contracts/omnimix.md)) |
| POST | `/webhooks/ingestion` | Ingestion ([contract](contracts/ingestion.md)) |

## Health

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness |
| GET | `/health/ready` | Postgres, RabbitMQ and S3 reachable |
