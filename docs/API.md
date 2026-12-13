# REST API (`services/api`)

Base path `/v1`. Swagger UI at `/docs`, generated from the same zod schemas the clients use: request bodies and responses live in `packages/contracts` (`staff.ts` for the dashboard, `public.ts` and `upload.ts` for the fan page). The API validates every body with them and the apps validate every response with them. JSON is camelCase. Errors use `{ "error": { "code", "message", "retryable" } }`; messages are written for the person reading them and never echo request values. The API is the only way into the data: the admin and upload apps never touch the database.

M1 and M2 are served. Rows marked **M3+** are specified here and in the admin fixtures (`apps/admin/src/fixtures/server.ts`) but not served yet.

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
| GET | `/auth/options` | public: `{ signupOpen }`, so the dashboard knows whether to offer open sign-up |
| POST | `/auth/signup` | `{ email, password, displayName, inviteToken? }` → access token + refresh cookie. Open sign-up only while `ALLOW_SIGNUP=true`; with an `inviteToken` it works either way and joins that org (see [Invitations](#invitations)) |
| POST | `/auth/login` | `{ email, password }` → access token + refresh cookie; rate-limited |
| POST | `/auth/refresh` | rotates the refresh cookie → new access token. `Origin` must be one of `APP_ORIGINS` (403 otherwise). A reused token revokes its whole family (401). |
| POST | `/auth/logout` | revokes the refresh token family, clears the cookie |
| GET | `/me` | profile + memberships |

The admin app keeps the access token in memory only. On load and on any `401` it calls `/auth/refresh` once.

- Passwords are argon2id. Access tokens are HS256 JWTs (`JWT_SECRET`) that live 15 minutes.
- The refresh cookie `omni_rt` is `HttpOnly`, `SameSite=Strict`, `Path=/v1/auth`, 14 days, and `Secure` in production. Its token is stored as a SHA-256 hash in `refresh_tokens`.
- A disabled user can neither log in nor refresh (the family is revoked).
- Login is rate-limited per IP (30 / 10 min) and per account (10 / 10 min); signup per IP (10 / h); invite preview and accept per IP (60 / 10 min).

## Staff endpoints

| Method | Path | Role | Purpose |
|---|---|---|---|
| POST | `/orgs` | any | create an org; the caller becomes owner |
| GET | `/orgs` | any | my orgs |
| GET | `/orgs/:orgId/members` | member | list members |
| GET | `/orgs/:orgId/live` | member | server-sent events for the whole org, one stream per dashboard tab: `event: change` with `{ eventId?, topics, notice? }`. Topics: `clips`, `event`, `jobs`, `personas`, `links` (inside an event), `events` (the list) and `members`. Notices become toasts: `clips_received` (a count), `personas_ready`, `member_joined` (a staff name). The dashboard reads it with fetch (Bearer header), refetches those queries, and polls only while it is disconnected. |
| POST | `/orgs/:orgId/members` | admin | add a member by email (the user must have signed up); the dashboard uses invitations instead |
| GET | `/orgs/:orgId/invitations` | admin | pending invites, each with its link (`url`) to copy again |
| POST | `/orgs/:orgId/invitations` | admin | `{ email, role }` → `{ status: 'added', member }` when an account with that email exists, else `{ status: 'invited', invitation }`. Only an owner can invite an owner. A new invite to the same email replaces the old link. |
| DELETE | `/orgs/:orgId/invitations/:invitationId` | admin | cancel a pending invite |
| PATCH / DELETE | `/orgs/:orgId/members/:userId` | owner | change role / remove |
| GET / POST | `/orgs/:orgId/artists` | member / admin | list / create artists |
| PATCH | `/orgs/:orgId/artists/:artistId` | admin | `{ name?, links? }`. `links` is `{ youtube, instagram, tiktok }`, each a full profile URL on that platform (`checkArtistLink` in contracts; blank clears it). It replaces all three; other stored handles are kept. Stored in `artists.handles`. |
| GET / POST | `/orgs/:orgId/events` | member / admin | list (with counts) / create `{ title, venue, city, startsAt, artist: { name, links } }` or `{ …, artistId }`. Creating does **not** start ingestion: the Personas button does. |
| GET / PATCH | `/orgs/:orgId/events/:eventId` | member / admin | detail (counts, statuses) / edit details and `swarmConfig` |
| POST | `/orgs/:orgId/events/:eventId/tracks` | admin | add a song: `{ filename, mime, sizeBytes }` (WAV, FLAC, MP3, M4A; ≤ 200 MB) → `{ trackId, putUrl, headers }`, a PUT presigned against `S3_PUBLIC_ENDPOINT` (30 min). Send the returned `Content-Type` header. 409 `too_many_tracks` past 4 songs, 409 `event_busy` while rendering or scoring. |
| POST | `/orgs/:orgId/events/:eventId/tracks/:trackId/complete` | admin | HEAD on `S3_ENDPOINT` (the size must match), then `media.probe` → the song (`probing`, or `rejected` with a reason). 409 `upload_missing` if the object isn't there. |
| DELETE | `/orgs/:orgId/events/:eventId/tracks/:trackId` | admin | remove a song and its files → 204. 409 `event_busy` while rendering or scoring. |
| GET / POST | `/orgs/:orgId/events/:eventId/links` | member / admin | list (newest first) / create `{ opensAt?, closesAt?, maxSubmissions? }` → the link with its `url`. Needs a song in storage (HEAD-verified; probing may still run), else 422 `track_required`. A new link revokes the previous one; a draft event becomes `collecting`. |
| GET | `/orgs/:orgId/events/:eventId/links/:linkId` | member | includes the full `url` (decrypted) for the QR |
| PATCH | `/orgs/:orgId/events/:eventId/links/:linkId` | admin | `{ action }`: `pause`, `resume` or `revoke`. A revoked link stays revoked (409 `link_revoked`). |
| GET | `/orgs/:orgId/events/:eventId/submissions` | member | **M3+** paginated, with contributors and clip summaries |
| GET | `/orgs/:orgId/events/:eventId/clips` | member | `?status=&excluded=&cursor=&limit=` → `{ items, total, nextCursor }`. Clips still `pending_upload` are left out unless asked for. `index` is the clip's number in the event. `source` is `fan` or `organizer`; `addedBy` names the member who added an organizer clip. |
| GET | `/orgs/:orgId/clips/:clipId/media` | member | presigned GET for the proxy (falls back to the original) + thumb |
| PATCH | `/orgs/:orgId/clips/:clipId` | member | `{ excluded: boolean }` |
| POST | `/orgs/:orgId/events/:eventId/submissions` | member | **Add clips** from the dashboard: `{ files: [{ filename, mime, sizeBytes, clientDurationS }] }`, 1–50 files with the fan file rules (`AddClipsBodySchema`) → `{ submissionId, uploads: [{ clipId, putUrl, headers }] }`, one PUT per file in the order sent, presigned against `S3_PUBLIC_ENDPOINT` (30 min). Creates an `organizer` submission (no link, consent or contributors; `uploaded_by` is the caller). Any event status. |
| POST | `/orgs/:orgId/events/:eventId/submissions/:submissionId/complete` | member | `{ uploadedClipIds }` → per-clip status (`SubmissionStatusSchema`): the fan `complete` (HEAD, reject and delete a mismatch, `media.probe` for the rest; safe to repeat, per file or all at once). Only that event's organizer submissions (404 otherwise); 410 `submission_expired` after 1 h. No `clips_received` notice for these. |
| GET | `/orgs/:orgId/events/:eventId/personas` | member | `{ status, personas, facts, source, request }`. `status` is `none` (never requested), `pending`, `ready`, `fallback` or `failed`; `request` is the latest ingestion request, with its `error` (`{ code, message }`) when it failed. |
| PATCH | `/orgs/:orgId/personas/:personaId` | admin | `{ enabled, weight }` |
| POST | `/orgs/:orgId/events/:eventId/ingestion` | admin | build (or rebuild) the personas: an `ingestion_requests` row, `persona_status = pending`, and an `ingestion.request` job whose payload is `IngestionRequestSchema` without `callbackUrl` (artist name and links, event, `personaCount` and `language` from `swarmConfig`) → the personas response. 422 `artist_links_required` without links; 409 `ingestion_in_progress` while one runs (unless it is older than 15 min). |
| POST | `/orgs/:orgId/events/:eventId/renders` | admin | Generate → `{ renderId }`: snapshots the ready, non-excluded clips, creates `OMNIMIX_CANDIDATES` expected candidates and enqueues `omnimix.submit`; the event becomes `rendering`. 409 `render_in_progress` or `event_not_ready`; 422 `track_not_ready` or `not_enough_clips` |
| GET | `/orgs/:orgId/events/:eventId/renders` | member | history, newest first |
| GET | `/orgs/:orgId/renders/:renderId` | member | progress: steps (snapshot, OmniMix with stage and %, then the Swarm's analyse, watch, verdicts and score steps), candidates with letter and status, personas (those the render's verdicts scored, even after the event's set changes; before the Swarm runs, those it will score), swarm progress (verdict grid, latest verdicts, model calls) |
| POST | `/orgs/:orgId/renders/:renderId/retry` | admin | a failed or cancelled render: retry it under the same id (OmniMix starts a new attempt). A completed render with failed persona runs: requeue them, all or with `{ cell: "personaKey:candidateId" }` one cell's, and score again → progress; 409 `render_not_failed`, `verdict_not_failed` or `winner_picked` |
| POST | `/orgs/:orgId/renders/:renderId/swarm` | admin | run the Swarm on a completed render now (it also starts by itself when OmniMix-1 completes one). Again on a scored render: replaces its verdicts and scores, reusing stored dossiers and captions → progress; 409 `render_not_completed`, `swarm_running`, `render_in_progress` or `winner_picked`; 422 `no_candidates`, `no_personas` or `over_budget` |
| GET | `/orgs/:orgId/renders/:renderId/candidates` | member | the Results screen: candidates with their `candidate_scores`, ordered by rank, with poster, editor note and credit counts, and the personas as in progress |
| GET | `/orgs/:orgId/candidates/:candidateId` | member | **M3+** detail: scores, retention, verdicts per persona, editor review, EDL summary |
| GET | `/orgs/:orgId/candidates/:candidateId/media` | member | `{ url, thumbUrl, expiresAt }`: presigned GET for a received candidate's video (15 min) |
| GET | `/orgs/:orgId/candidates/:candidateId/credits` | member | contributors whose clips appear in this candidate (from the EDL; none without one) |
| POST | `/orgs/:orgId/events/:eventId/selection` | admin | `{ candidateId }` of a scored candidate → event `completed`; 409 `event_not_in_review`. The admin sends it only after its 6 s undo; there is no unselect endpoint. |
| GET | `/orgs/:orgId/events/:eventId/jobs` | member | operations view of the event's jobs (rows with `correlation_id = event:<eventId>`, newest first) |

Tenancy: `OrgGuard` resolves the org from the caller's membership. A member of another org gets `404` on every org-scoped route (never `403`), a signed-out caller `401`, and a member below the route's role `403`. `services/api/test/tenancy.int.test.ts` checks every route above.

## Invitations

How people join an organisation. There is no email sending yet: the admin copies the invite link and sends it.

1. An admin invites `{ email, role }` from the Members page (`POST /orgs/:orgId/invitations`). If that email already has an account, the person is added at once.
2. Otherwise the API creates an invite with a random token (32 bytes, base64url) and returns `<PUBLIC_ADMIN_URL>/invite/<token>`. The token is stored as its SHA-256 for lookup and AES-GCM encrypted (`LINK_TOKEN_KEY`) so admins can copy the link again. It works once, for 14 days, until revoked.
3. The link opens the admin app at `/invite/:token`, which calls the public preview and then either:
   - signs up with `inviteToken` (account and membership created in one transaction, even while `ALLOW_SIGNUP=false`), or
   - signs in, when an account with that email already exists, and accepts.
4. The account's email must equal the invited email (`403 invite_email_mismatch`), so a forwarded link can't be used by someone else.

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET | `/invitations/:token` | public | `{ orgId, orgName, email, role, invitedBy, status, expiresAt, accountExists }`; `status` is `pending`, `accepted`, `revoked` or `expired`; unknown or malformed tokens are `404 invite_not_found` |
| POST | `/invitations/:token/accept` | staff | joins the org for the signed-in user → `{ orgId, orgName, role }`; `410 invite_used`, `invite_revoked` or `invite_expired` when the link no longer works |

## Public endpoints (fan upload)

Rate-limited per IP (link card 60 / min, new submissions 12 / 10 min, submission calls 300 / 10 min) and per link (600 submissions / 10 min). IPs are only used and stored as salted hashes (`IP_HASH_SALT`).

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET | `/public/links/:token` | link | event card (artist, title, venue, date, cover), current consent text and version, limits (max clip seconds, size, count) |
| POST | `/public/links/:token/submissions` | link | create a submission (body below) → `{ submissionId, submissionToken, uploads: [{ clipId, putUrl, headers }] }` |
| POST | `/public/submissions/:id/complete` | submission | `{ uploadedClipIds }` → verify objects, enqueue `media.probe` |
| POST | `/public/submissions/:id/clips/:clipId/retry` | submission | a new presigned PUT for a clip that didn't arrive. When the fan picked a different file, send `{ filename, mime, sizeBytes }` so the size check matches. 409 `clip_received` once the clip is in. |
| GET | `/public/submissions/:id` | submission | per-clip status for the ✓/✗ screen |
| GET | `/public/submissions/:id/live` | submission | server-sent events: `event: change` whenever one of the submission's clips arrives, is checked or needs re-sending; the fan page then reads the status above. Falls back to polling if it can't open. |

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
- an active link inside its time window and under `max_submissions`, else `link_not_found` 404, `link_revoked`, `link_closed` or `link_full` 410, `link_paused` or `link_not_open` 423 (retryable)
- the consent version must be the current one (409 `consent_outdated`)
- `complete` HEADs each object: a missing one stays `pending_upload` (the fan can retry), an oversized one or a size mismatch is rejected and deleted, the rest goes to `probing` with a `media.probe` job. Calling it again is safe.
- The submission token is stored hashed and works for 1 h. Submissions still uploading after `expires_at` lose the clips that never arrived (`upload_missing`, objects deleted); a submission with nothing received becomes `expired`.

## Jobs and results (RabbitMQ, not REST)

- Every job has a `jobs` row before its message is published; `published_at` is set once RabbitMQ confirmed it. A sweeper republishes `queued` rows without `published_at` after 2 minutes.
- The API consumes `events.orchestrator`: `job.<running|done|failed>.<type>` signals (`{ jobId, attempt?, error?, final? }`) and the analyzer's `results.analyzer.media.probe` and `results.analyzer.ingestion.request` (`AnalyzerResultMessageSchema`: `{ jobId, type, attempt, correlationId, occurredAt, result }`; `result.status: failed` fails the job). Handlers are idempotent; a message that keeps failing goes to `events.orchestrator.dlq`.
- A ready ingestion result becomes the event's active `persona_sets` row. A failed one marks the request failed with its reason; the event keeps an earlier set, gets the bundled default set (`fallback`) when `swarmConfig.allowFallbackPersonas` is on, or else becomes `failed`.

## Live updates

Streams carry the names of what changed, never data: clients refetch through the normal, guarded endpoints, so permissions and fan privacy work as everywhere else. The hub is in-process (`LiveService`), which fits the POC's single API instance; with several instances it would fan out over the RabbitMQ events exchange.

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
