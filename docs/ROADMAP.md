# Roadmap

Hackathon POC. Each milestone ends in something demoable, with mocks standing in for anything not ready yet. That way the full flow works end to end from M3 onward, whatever the state of OmniMix-1 and ingestion.

## Where we are (2026-12-12)

- **Done:** foundations (M0, apart from the job-row lifecycle and the shared environment), plus the whole design track: the Encore identity, the `packages/ui` design system and all three frontends.
- **Frontends:** they run on an in-browser demo backend (the fictional Selene Arcade event). `VITE_USE_FIXTURES=true` turns it on, and the admin also has a switch in its top bar. The presentation site is live at <https://omnirecord.pages.dev>.
- **The gap is the backend.** The API serves only `/v1/health`. The frontends already call the endpoints in [API.md](API.md), and their fixture servers (`apps/admin/src/fixtures/server.ts`, `apps/upload/src/fixtures.ts`) are a working spec of every response.
- **Next:** build M1 and M2 in the API so the admin and upload apps run on real data. Build the swarm core (M4) alongside, since it doesn't depend on the API. See [Next up](#next-up).

## Workstreams

| Stream | Owner | Depends on | State |
|---|---|---|---|
| Infra: RustFS on the Mac mini, shared environment (Postgres, RabbitMQ), Tailscale, public tunnel | Alexandru | — | RustFS done; shared environment and tunnel open |
| Design: identity, `packages/ui`, presentation site | Alexandru (design sessions) | — | done; see [DESIGN.md](DESIGN.md) |
| Platform: api (auth, orgs, events, uploads), admin, upload, contracts, db | Alexandru (+ helpers) | Infra | frontends built on demo data; API not started |
| Swarm: analyzer, swarm-worker, llm-bridge | Alexandru (+ helpers) | Platform M0, contracts | skeleton only |
| OmniMix-1 HTTP service | OmniMix colleague | [contracts/omnimix.md](contracts/omnimix.md) | external |
| Ingestion: scraping scripts (YouTube, Instagram, TikTok) → persona cards | ingestion colleague | the host in `services/analyzer` ([contracts/ingestion.md](contracts/ingestion.md)) | scripts land in the repo; host being built |

## Milestones

### M0: Foundations
- [x] Monorepo skeleton: workspaces, tsconfig/eslint/prettier, `packages/config`
- [x] `packages/contracts` with the first schemas (persona card, verdict, OmniMix job and webhooks, ingestion webhooks), plus JSON Schema export
- [x] `packages/db`: Prisma schema from [DATA_MODEL.md](DATA_MODEL.md), first migration, seed (consent version; demo org still to add)
- [x] Queue package shared by api and swarm-worker: topology (jobs, retry, dlx, events exchanges), publish, consume with retry and dead-letter
- [ ] Job-row lifecycle around consumers (running/done/failed, idempotent skip) and the republish sweeper
- [x] `infra/docker-compose.yml`: postgres + rabbitmq always on, `app` and `mocks` profiles (no storage: S3 is external)
- [ ] Shared environment on the Mac mini: Postgres + RabbitMQ bound to the Tailscale IP, nightly `pg_dump`
- [x] RustFS on the Mac mini, set up by a separate session with [setup/rustfs-mac-mini.md](setup/rustfs-mac-mini.md); endpoints in `.env.example` and INFRA §5
- [ ] Teammates accept the Tailscale share and run the health check; public HTTPS for S3 (Funnel on :10000) before the demo
- [x] CI: typecheck, lint, format, test, build, plus ruff and pytest for the analyzer; green on GitHub
- [x] Deploy: `apps/web` to Cloudflare Pages on every push to `main` that touches it (`.github/workflows/deploy-web.yml`)

### D: Identity and frontends (done)
- [x] Research and directions; "Encore" chosen ([design/RESEARCH.md](design/RESEARCH.md), [design/DIRECTIONS.md](design/DIRECTIONS.md))
- [x] Identity: the sliced-disc mark, favicons, colour ramps, validated persona palette, type, motion ([DESIGN.md](DESIGN.md))
- [x] `packages/ui`: tokens, Tailwind theme, components, charts (score, radar, retention, Swarm grid), OmniRecord pieces (candidate, persona, clip, QR), motion; a `/kit` page in the admin app (dev only)
- [x] `apps/web`: presentation site with scroll choreography, generated concert stills, share images; live on Cloudflare Pages
- [x] `apps/admin`: sign-in, org home, events list, and per event: overview checklist, upload link with QR (SVG and PNG), clips grid (play, exclude), personas (enable, weight, facts), renders with Swarm progress and retry, results (top-K, FEO breakdown, retention, verdicts, pick with undo, credits), jobs
- [x] `apps/upload`: Preact, always dark, phone first: event card, contributors (group), consent, picker with the client-side 15 s check, per-file progress and retry, ✓/✗ screen; 45.8 KB initial JS gzip
- [x] axe: no violations on the tested screens, light and dark
- [ ] Still missing: create-event form, track upload, Swarm settings (`swarmConfig`), submission-token renewal on the fan page, a VoiceOver pass

### M1: Organizer basics
- [ ] contracts: move the response schemas from `apps/admin/src/api/schemas.ts` and `apps/upload/src/api.ts` into `packages/contracts`, so the API and the apps validate with the same schema
- [ ] api: auth module (signup, login, refresh rotation with reuse detection, logout, `/me`), orgs, members, `OrgGuard` + cross-tenant tests; demo org in the seed
- [ ] api: artists, events, track upload (presign → complete → `media.probe`)
- [ ] api: upload links (token, hash, encryption, pause/resume/revoke as the admin sends them)
- [ ] analyzer: `media.probe` (ffprobe, thumb, proxy) for clips and tracks
- [ ] admin: create-event form and track upload (the rest of M1's screens are built; switch them off demo data and check each against the API)

### M2: Fan upload
- [ ] api: public link card, create submission (contributors, consent, presigned PUTs), complete, status, retry
- [ ] upload app: run against the real API end to end from a phone (the UI is built)
- [ ] api: rate limits, submission expiry + cleanup job
- [ ] api: clips grid, play proxy (`/clips/:clipId/media`), exclude; the admin Clips screen is built

### M3: Rendering through the contract
- [ ] Ingestion in the repo: the colleague's scraping scripts run in the analyzer as `ingestion.request` (artist name + YouTube, Instagram, TikTok links), started by a button on the admin Personas tab; the result becomes the active persona set. A stub keeps the flow working until the scripts land.
- [ ] omnimix-mock (ffmpeg beat-cut + EDL + webhooks)
- [ ] api: Generate (rules, snapshot), `omnimix.submit`, webhook handling, reconciliation poll
- [ ] orchestrator `decide()` with unit tests for the lifecycle
- [ ] api: render progress and retry for the built Renders screen (polling)

### M4: The swarm
- [ ] analyzer: `candidate.analyze` (cuts with light normalization, quality per shot, audio energy, beats, rises, cuts on beat, keyframes)
- [ ] swarm-worker: LLM layer (openai-compatible + fake), perception, timeline renderer, editor pass
- [ ] swarm-worker: persona agents (`swarm.evaluate`) with validation and repair
- [ ] swarm-worker: aggregation (pure functions + fixtures) → `candidate_scores`, top-K
- [ ] llm-bridge on the Mac mini (codex / claude CLIs); sanity set run per backend
- [ ] api: candidates, credits and selection for the built Results screen; Swarm settings in the admin

### M5: Demo
- [x] Presentation site (`apps/web`): problem, how it works, FEO, for labels/organizers, "Open dashboard"
- [ ] Swap the mocks for the real OmniMix-1 and ingestion where ready
- [ ] Public hostnames for admin, upload and the API (the site is on Cloudflare Pages); QR printed; a dry run with phones on mobile data
- [ ] Seed a demo event with real clips (with consent) so the results screen is never empty
- [ ] Demo script (below) rehearsed, with a fallback recording

## Next up

The frontends are ahead of the backend, so the API is the critical path. Three streams run side by side (started 2026-12-12, each on its own branch) because they touch different files. The job-row lifecycle and sweeper are part of stream 1:

| # | Stream | Scope | Done when |
|---|---|---|---|
| 1 | **API: organizer and fan flow** (M1 + M2) | `services/api`, `packages/contracts`, `packages/db` seed, the admin create-event form (with the artist's links) and track upload, the Personas button that starts ingestion | the admin and upload apps work with the demo switch off: sign in, create an event, upload the track, open the link, a phone uploads a clip, it shows in the clips grid |
| 2 | **Analyzer: media and ingestion host** (M1 + M3) | `services/analyzer`: `media.probe`, and the host for the colleague's scraping scripts with a stub; `jobs.ts`, `ingestion.ts` | a probe writes a thumb and proxy to S3 and publishes its result; an `ingestion.request` yields a valid persona set from the stub |
| 3 | **Swarm core** (M4, pure parts first) | `services/swarm-worker`: aggregation functions with fixtures, LLM layer (openai-compatible + fake), persona-agent prompt and verdict validation | `yarn test` covers the FEO maths from [SWARM.md](SWARM.md); a fake-backend run scores a fixture candidate end to end |

After these: merge the three branches and apply the probe and ingestion results in the API, then M3 with the OmniMix mock and `decide()`, then the llm-bridge on the Mac mini and the shared environment, then the demo seed and public hostnames.

## Demo script (target 4 minutes)

1. The problem: an artist's "send us your clips" post. (20 s)
2. Organizer creates the event, uploads the song, shows the QR. (40 s)
3. A judge scans the QR and uploads a clip from their phone; it appears in the dashboard as ✓. (40 s)
4. Personas tab: who this artist's fans are, with weights and evidence. (30 s)
5. Generate. Pre-baked renders from the seeded event: candidates come in, then the swarm progress fills up. (40 s)
6. Results: top 3, FEO scores, the retention curve dropping where the intro drags, persona comments. Pick the winner and show the credits. (60 s)
7. The vision: closing the loop with real feed metrics. (10 s)

## Open questions (collected)

| # | Question | Who | Blocks |
|---|---|---|---|
| 1 | Candidates per job, aspect ratio, runtime per candidate | OmniMix owner | M3 timeouts, UI |
| 2 | Does OmniMix sync clips to the track itself? Preferred track format? | OmniMix owner | M3 |
| 3 | EDL with `generated` shots and source in/out points | OmniMix owner | credits, editor pass |
| 4 | Cluster networking: inbound API reachable? outbound to our public hostnames? | OmniMix owner | M3 real integration |
| 5 | Scraping scripts: run time per artist, secrets or cookies needed, whether persona synthesis needs an LLM (it must go through the swarm worker's provider layer) | ingestion owner | M3 real integration |
| 6 | Public hostnames for admin, upload and the API: Cloudflare Pages + a tunnel, or Tailscale Funnel? (The site is already on `omnirecord.pages.dev`.) | Alexandru | M2 demo, M5 |
| 7 | Consent text (legal wording, AI processing, credit and usage rights) | team | M2 |
| 8 | Which LLM backend per role for the demo (quality vs speed, from the sanity set) | team | M4 |
| 9 | One song per event is the POC rule. Is that enough for the demo story? | team | — |

## Risks

| Risk | Mitigation |
|---|---|
| OmniMix-1 not ready or not reachable at demo time | omnimix-mock + pre-baked renders of the seeded event |
| Venue/demo network flaky | small upload bundle, per-file retry, a pre-recorded fallback video of the flow; the admin's demo-data switch as a last resort |
| LLM backend slow or rate-limited | per-backend concurrency, `fake` fallback role for the UI, pre-computed scores for the seeded event |
| The Mac mini is a single point of failure | nightly bucket copy (RustFS setup), any S3 endpoint can replace it via env, keep the demo data small |
| Shared database damaged during the hackathon | nightly `pg_dump`, developers work on their local stack, only `main` runs on the Mac mini |
| Swarm scores look arbitrary | sanity set, evidence on every number (verdicts, comments, retention), explainable formulas in [SWARM.md](SWARM.md) |
| The API drifts from what the frontends expect | shared schemas in `packages/contracts` (M1), fixture servers kept as the reference until each endpoint is real |
