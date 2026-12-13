# Data model

Postgres 16. Prisma (`packages/db`) owns the schema and its migrations ([ADR-0002](decisions/0002-postgres-and-own-auth.md)).

## Conventions

- Primary keys `uuid` (`gen_random_uuid()`), timestamps `timestamptz` (`created_at`, `updated_at`), snake_case in the database, camelCase in Prisma (`@map`).
- Status columns are Postgres enums. Flexible payloads (persona cards, verdicts, configs) are `jsonb`, validated by zod before every write.
- The API and workers are the only clients, connecting as one application role. Tenancy is enforced in the API (`OrgGuard`), so there is no row-level security.
- Org-scoped child tables carry `org_id` too, so every org-scoped query filters by one indexed column.

## Entity overview

```mermaid
erDiagram
  users ||--o{ memberships : has
  users ||--o{ refresh_tokens : has
  organizations ||--o{ memberships : has
  organizations ||--o{ invitations : has
  organizations ||--o{ artists : owns
  organizations ||--o{ events : owns
  artists ||--o{ events : headlines
  events ||--o{ tracks : "songs"
  events ||--o{ upload_links : has
  upload_links ||--o{ submissions : receives
  submissions ||--o{ contributors : credits
  submissions ||--o{ clips : contains
  consent_versions ||--o{ submissions : accepted
  events ||--o{ persona_sets : has
  persona_sets ||--o{ personas : contains
  events ||--o{ render_jobs : has
  render_jobs ||--o{ render_job_clips : snapshot
  clips ||--o{ render_job_clips : in
  render_jobs ||--o{ candidates : produces
  candidates ||--o{ evaluations : scored_by
  personas ||--o{ evaluations : gives
  candidates ||--o| candidate_scores : summary
```

## Tables

### Auth and organizations

| Table | Columns | Notes |
|---|---|---|
| `users` | id, email (lowercased, unique), password_hash (argon2id), display_name, created_at, last_login_at, disabled_at | |
| `refresh_tokens` | id, user_id → users, family_id, token_hash (unique), expires_at, revoked_at, replaced_by_id, created_at, user_agent, ip_hash | rotation with reuse detection (ADR-0002) |
| `organizations` | id, name, slug (unique), kind `label \| organizer \| artist_team`, created_at | |
| `memberships` | id, org_id → organizations, user_id → users, role `org_role`, created_at | unique (org_id, user_id) |
| `invitations` | id, org_id → organizations, email (lowercased), role `org_role`, token_hash (unique), token_enc, invited_by_id → users (nullable), created_at, expires_at, accepted_at, revoked_at | index (org_id, email); one pending invite per email and org (a new one revokes the old); lookup by `sha256(token)`, `token_enc` (AES-GCM) lets admins copy the link again; works once, 14 days |

### Events and collection

| Table | Columns | Notes |
|---|---|---|
| `artists` | id, org_id, name, handles jsonb `{youtube, instagram, tiktok, spotify}`, created_at | one artist per event in the POC; the dashboard sets `youtube`, `instagram` and `tiktok` as full profile URLs, validated per platform (`checkArtistLink` in contracts) |
| `events` | id, org_id, artist_id, title, venue, city, starts_at, status `event_status`, persona_status `persona_status`, swarm_config jsonb, selected_candidate_id (nullable), selected_by, selected_at, created_by, created_at, updated_at | index (org_id, status) |
| `tracks` | id, org_id, event_id, storage_key, filename, mime, size_bytes, duration_s, sha256, status `media_status`, reject_reason, created_at | up to 4 per event, index (event_id); at least one is needed before the link is published |
| `upload_links` | id, org_id, event_id, token_hash (unique), token_enc, token_prefix, status `link_status`, opens_at, closes_at, max_submissions, created_by, created_at | lookup by `sha256(token)`; `token_enc` (AES-GCM) lets members show the QR again |
| `consent_versions` | id, version (unique), text, created_at | immutable once used |
| `submissions` | id, org_id, event_id, source `submission_source`, upload_link_id, status `submission_status`, consent_version_id, consent_accepted_at, uploaded_by → users (nullable), ip_hash, user_agent, upload_token_hash, expires_at, created_at | `expires_at` = created + 1 h until completed. `fan`: through a link, with consent and contributors (a CHECK keeps link and consent required). `organizer`: clips a member added from the dashboard; no link, consent or contributors, `uploaded_by` is the member |
| `contributors` | id, org_id, submission_id, name, email (lowercased), is_primary, created_at | exactly one primary per submission |
| `clips` | id, org_id, event_id, submission_id, storage_key, filename, mime, size_bytes, duration_s, width, height, fps, rotation, video_codec, has_audio, sha256, thumb_key, proxy_key, status `media_status`, reject_reason, excluded, excluded_by, created_at | index (event_id, status, excluded) |

### Personas

| Table | Columns | Notes |
|---|---|---|
| `persona_sets` | id, org_id, event_id, source `ingestion \| fallback \| manual`, ingestion_request_id, fanbase jsonb, active, received_at | exactly one active set per event |
| `personas` | id, org_id, persona_set_id, key, name, card jsonb (PersonaCard), weight numeric, enabled, created_at | unique (persona_set_id, key) |
| `ingestion_requests` | id, org_id, event_id, status, requested_at, completed_at, error jsonb | `id` is the ingestion `requestId` |

### Rendering and scoring

| Table | Columns | Notes |
|---|---|---|
| `render_jobs` | id, org_id, event_id, status `render_status`, requested_candidates, target_duration_s, aspect, model_version, progress, stage, error jsonb, submitted_at, completed_at, created_by, created_at | `id` is the OmniMix `jobId` |
| `render_job_clips` | render_job_id, clip_id | PK (render_job_id, clip_id); the snapshot sent to OmniMix |
| `candidates` | id, org_id, render_job_id, index, storage_key, edl_key, duration_s, width, height, status `candidate_status`, dossier_key, perception jsonb, timeline_text, editor_review jsonb, created_at | unique (render_job_id, index) |
| `evaluations` | id, org_id, candidate_id, persona_id, repeat_index, status `evaluation_status`, verdict jsonb, anomaly, backend_id, model, latency_ms, usage jsonb, error, created_at, updated_at | unique (candidate_id, persona_id, repeat_index) |
| `candidate_scores` | candidate_id (PK), org_id, feo, absolute, relative, craft, rank, criteria jsonb, retention jsonb, hook_retention, half_life_s, disagreement, share_intent, top_comments jsonb, by_persona jsonb, computed_at | written by `swarm.aggregate`; the scores are null for a candidate no persona could judge (craft: when the editor pass failed) |

### Plumbing

| Table | Columns | Notes |
|---|---|---|
| `jobs` | id, org_id, type, status `job_status`, correlation_id, ref_type, ref_id, attempts, last_error, payload jsonb, result jsonb, published_at, created_at, started_at, finished_at | source of truth behind every RabbitMQ message; `published_at` is set once RabbitMQ confirmed the message, and the sweeper republishes `queued` rows without it |
| `webhook_events` | id, source `omnimix \| ingestion`, external_event_id, type, payload jsonb, received_at, processed_at | unique (source, external_event_id) |
| `audit_log` | id, org_id, actor_id, action, entity, entity_id, data jsonb, at | exclusions, selections, config and link changes |

## Enums

| Enum | Values |
|---|---|
| `org_role` | `owner, admin, member` |
| `event_status` | `draft, collecting, rendering, scoring, review, completed, failed` |
| `persona_status` | `pending, ready, fallback, failed` (the API reports `pending` with no ingestion request and no set as `none`: ingestion starts from the Personas tab) |
| `link_status` | `active, paused, revoked` |
| `submission_status` | `pending_upload, processing, done, expired` |
| `submission_source` | `fan, organizer` |
| `media_status` | `pending_upload, uploaded, probing, ready, rejected` |
| `render_status` | `queued, submitted, running, completed, failed, cancelled` |
| `candidate_status` | `expected, received, analyzing, perceiving, scoring, scored, failed` |
| `evaluation_status` | `queued, running, done, failed` |
| `job_status` | `queued, running, done, failed` |

Clip reject reasons: `too_long`, `too_large`, `unreadable`, `no_video_stream`, `upload_missing`, `size_mismatch`.

## Rules worth testing

- **Tenancy:** for every org-scoped endpoint, a member of another org gets `404` and an unauthenticated call gets `401`.
- **Auth:** a refresh token works once; reusing it revokes its family; a disabled user can't log in or refresh.
- An event moves to `collecting` only with an artist and at least one song in storage.
- An event holds at most `TRACK_UPLOAD_LIMITS.maxTracks` (4) songs; rejected ones and uploads abandoned for an hour don't count. Songs can't change while the event is `rendering` or `scoring`.
- Generate requires `collecting`, `review` or `failed`, every non-rejected song `ready` (at least one), no render in flight and at least `MIN_READY_CLIPS` ready, non-excluded clips. The render asks for `min(OMNIMIX_TARGET_DURATION_S, total length of the ready songs)`. Scoring waits for personas `ready` or `fallback`.
- A render's status only moves forward (`queued → submitted → running → completed | failed | cancelled`); nothing changes after a final status except Retry. A candidate is `received` only after a HEAD finds its video in the bucket.
- A clip is `ready` only if probe duration ≤ 15.0 s (+0.25 s container tolerance), size ≤ 200 MB and a video stream exists.
- Selecting a winner requires `review`, and the candidate must belong to that event's latest scored render.

## Retention (POC defaults, to confirm)

- Rejected clip objects are deleted immediately; the rows stay for counts.
- Objects of expired submissions are deleted by the cleanup job.
- Expired and revoked refresh tokens are purged daily.
- Fan data deletion on request: delete contributors and their clips by email (an admin action, after the POC).
