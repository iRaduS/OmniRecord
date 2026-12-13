# Roadmap

Hackathon POC. Each milestone ends in something demoable, with mocks standing in for anything not ready yet. That way the full flow works end to end from M3 onward, whatever the state of OmniMix-1 and ingestion.

## Where we are (2026-12-12, evening)

- **Merged into `main`:** the API's organizer and fan flows (M1 + M2), the analyzer's `media.probe` plus the in-repo ingestion host with a stub, and the swarm core (FEO maths, LLM layer, persona agents, editor pass).
- **Running on real data:** sign in → create an event with the artist's links → upload the song → Build personas → upload link and QR → a fan uploads from the phone page → the clip is probed and shows in the dashboard. The [end-to-end run](#end-to-end-run-2026-12-12) walked through all of it in Chrome.
- **Teams:** organisations, roles and invites by email work (an admin copies the invite link; no email is sent yet). Teammates set up from the README's "For teammates" section.
- **Challenge:** the team entered hackstage's **Content & Production** challenge; the presentation site says so.
- **M3 on the real model:** Generate sends the clip pool to OmniMix-1 on dgx11 through an SSH tunnel; three distinct candidates come back into RustFS and show on the Renders screen ([run](#omnimix-1-run-2026-12-12)).
- **M4 on the database (2026-12-13):** a completed render starts the Swarm by itself (or "Run the Swarm" on the Renders screen): candidate analysis, vision captions, editor pass, persona agents and FEO scores, shown on Results. Tried on three real 3-minute candidates with five ingested personas on the OpenAI backend.
- **Next:** the swarm on the database. See [Next up](#next-up).

## Workstreams

| Stream | Owner | Depends on | State |
|---|---|---|---|
| Infra: RustFS on the Mac mini, shared environment (Postgres, RabbitMQ), Tailscale, public tunnel | Alexandru | — | RustFS done; shared environment and tunnel open |
| Design: identity, `packages/ui`, presentation site | Alexandru (design sessions) | — | done; see [DESIGN.md](DESIGN.md) |
| Platform: api (auth, orgs, events, uploads), admin, upload, contracts, db | Alexandru (+ helpers) | Infra | M1 + M2 done; M3 (renders) next |
| Swarm: analyzer, swarm-worker, llm-bridge | Alexandru (+ helpers) | Platform M0, contracts | probe and swarm core done; `candidate.analyze`, consumers on the database and the llm-bridge open |
| OmniMix-1 HTTP service | OmniMix colleague | [contracts/omnimix.md](contracts/omnimix.md) | external |
| Ingestion: scraping scripts (YouTube, Instagram, TikTok) → persona cards | ingestion colleague | the host in `services/analyzer` ([contracts/ingestion.md](contracts/ingestion.md)) | host and stub merged; `build_personas` builds real personas from YouTube comments ([README](../services/analyzer/src/analyzer/ingestion/scrapers/README.md)) when `INGESTION_IMPL=scrapers`. The stub stays the default until [ADR-0009](decisions/0009-audience-review-in-ingestion.md) is agreed. Instagram and TikTok are not read yet |

## Milestones

### M0: Foundations
- [x] Monorepo skeleton: workspaces, tsconfig/eslint/prettier, `packages/config`
- [x] `packages/contracts` with the first schemas (persona card, verdict, OmniMix job and webhooks, ingestion webhooks), plus JSON Schema export
- [x] `packages/db`: Prisma schema from [DATA_MODEL.md](DATA_MODEL.md), migrations, seed (consent version, demo org and organizer)
- [x] Queue package shared by api and swarm-worker: topology (jobs, retry, dlx, events exchanges), publish, consume with retry and dead-letter
- [x] Job-row lifecycle (row before publish, running/done/failed, idempotent on repeats) and the republish sweeper, in the API's jobs module
- [x] `infra/docker-compose.yml`: postgres + rabbitmq always on, `app` and `mocks` profiles (no storage: S3 is external); the analyzer runs as two services (`media.probe` and `ingestion.request`)
- [ ] Shared environment on the Mac mini: Postgres + RabbitMQ bound to the Tailscale IP, nightly `pg_dump`
- [x] RustFS on the Mac mini, set up by a separate session with [setup/rustfs-mac-mini.md](setup/rustfs-mac-mini.md); endpoints in `.env.example` and INFRA §5
- [ ] Teammates accept the Tailscale share and run the health check; public HTTPS for S3 (Funnel on :10000) before the demo
- [x] CI: typecheck, lint, format, test, build, plus ruff and pytest for the analyzer; green on GitHub
- [ ] CI: a Postgres service, so the cross-tenant API tests run there too (they skip in CI today)
- [x] Deploy: `apps/web` to Cloudflare Pages on every push to `main` that touches it (`.github/workflows/deploy-web.yml`)

### D: Identity and frontends (done)
- [x] Research and directions; "Encore" chosen ([design/RESEARCH.md](design/RESEARCH.md), [design/DIRECTIONS.md](design/DIRECTIONS.md))
- [x] Identity: the sliced-disc mark, favicons, colour ramps, validated persona palette, type, motion ([DESIGN.md](DESIGN.md))
- [x] `packages/ui`: tokens, Tailwind theme, components, charts (score, radar, retention, Swarm grid), OmniRecord pieces (candidate, persona, clip, QR), motion; a `/kit` page in the admin app (dev only)
- [x] `apps/web`: presentation site with scroll choreography, generated concert stills, share images; live on Cloudflare Pages
- [x] `apps/admin`: sign-in, org home, events list, and per event: overview checklist, upload link with QR (SVG and PNG), clips grid (play, exclude), personas (enable, weight, facts), renders with Swarm progress and retry, results (top-K, FEO breakdown, retention, verdicts, pick with undo, credits), jobs
- [x] `apps/upload`: Preact, always dark, phone first: event card, contributors (group), consent, picker with the client-side 15 s check, per-file progress and retry, ✓/✗ screen; 45.8 KB initial JS gzip
- [x] axe: no violations on the tested screens, light and dark
- [x] Create-event form (with the artist's YouTube, Instagram and TikTok links) and song upload
- [ ] Still missing: Swarm settings (`swarmConfig`), submission-token renewal on the fan page, a VoiceOver pass

### M1: Organizer basics (done)
- [x] contracts: the staff and public response schemas live in `packages/contracts` (`staff.ts`, `public.ts`); the API and both apps validate with them
- [x] api: auth (signup, login, refresh rotation with reuse detection, logout, `/me`), orgs, members, `OrgGuard` + cross-tenant tests; demo org in the seed
- [x] Organisations and members: invite by email (an account joins at once, anyone else gets a link that works once for 14 days), sign-up from the link even while open sign-up is off; the org pill opens a menu with Members, Create organisation and Sign out; a Members page (roles, remove, pending invites); a sign-up page and a create-your-organisation first run. No email sending yet: admins copy the link.
- [x] api: artists (links validated per platform), events, song upload (presign → complete → `media.probe`)
- [x] api: upload links (token hashed and encrypted, pause/resume/revoke)
- [x] analyzer: `media.probe` (ffprobe, thumb, proxy for clips, normalized audio for songs)
- [x] admin: create-event form and song upload; every M1 screen checked against the real API

### M2: Fan upload (done, apart from a real phone on mobile data)
- [x] api: public link card, create submission (contributors, consent, presigned PUTs, IPs as salted hashes), complete, status, retry
- [x] upload app on the real API, tested in Chrome at phone width
- [ ] the same from a real phone on mobile data (needs a public hostname, open question 6)
- [x] api: rate limits, submission expiry + cleanup job
- [x] api: clips grid, play proxy (`/clips/:clipId/media`), exclude
- [ ] api: the submissions list endpoint (`GET …/submissions`)

### M3: Rendering through the contract
- [x] Ingestion in the repo: `ingestion.request` runs in the analyzer (artist name + YouTube, Instagram, TikTok links), started by the Personas tab button; the result becomes the active persona set, with the bundled fallback set on failure. `INGESTION_IMPL` picks the stub or the scrapers.
- [ ] omnimix-mock (ffmpeg beat-cut + EDL + webhooks)
- [x] api: Generate (rules, snapshot), `omnimix.submit`, webhook handling (HMAC, deduplicated), reconciliation poll
- [x] render lifecycle as a pure `decideRender` with unit tests (`services/api/src/renders/rules.ts`); the wider orchestrator `decide()` comes with M4
- [x] api: render progress, retry and candidate playback for the built Renders screen (polling + live topic `renders`)
- [x] OmniMix-1 HTTP service on dgx11 (`omni_records/src/omnimix/service`): contract v0.1, durable job store, webhook outbox, N candidates from edit recipes; tunnel via `yarn omnimix:tunnel`

### M4: The swarm
- [x] analyzer: `candidate.analyze` (cuts with light normalization, quality per shot, audio energy, beats, rises, cuts on beat, keyframes); it produces `CandidateDossierSchema`. About 6 s for a 3-minute candidate
- [x] swarm-worker: LLM layer (openai-compatible + deterministic fake, per-role backends from config), timeline renderer with a PII scrubber, editor pass
- [x] swarm-worker: perception (keyframe captions, 4 shots per vision call)
- [x] swarm-worker: persona agents with validation and one repair attempt
- [x] swarm-worker: aggregation as pure functions with hand-checked tests → `candidate_scores` shape, top-K; decisions in [SWARM.md](SWARM.md) §5–6
- [x] `swarm:dry-run`: 5 personas × 3 fixture edits on the fake backend (strong 84, naive 58, bad 33, stable across runs)
- [x] swarm-worker: consumers read and write the database (`swarm.perceive`, `swarm.editor`, `swarm.evaluate`, `swarm.aggregate`)
- [ ] llm-bridge on the Mac mini (codex / claude CLIs); sanity set run per backend (`swarm:dry-run --use-env`); no real model tried yet
- [x] api: the Swarm starts when a render completes, or from the Renders screen; candidates, credits and selection for the Results screen
- [ ] Swarm settings in the admin

### M5: Demo
- [x] Presentation site (`apps/web`): problem, how it works, FEO, for labels/organizers, "Open dashboard"
- [ ] Swap the mocks for the real OmniMix-1 and ingestion where ready
- [ ] Public hostnames for admin, upload and the API (the site is on Cloudflare Pages); QR printed; a dry run with phones on mobile data
- [ ] Seed a demo event with real clips (with consent) so the results screen is never empty
- [ ] Demo script (below) rehearsed, with a fallback recording

## End-to-end run (2026-12-12)

Run on `main` after merging the three branches, in Claude in Chrome, against the local stack: Postgres and RabbitMQ in docker, RustFS on the Mac mini, the API, both analyzer workers, the swarm worker, and the three Vite apps.

| Step | Result |
|---|---|
| Presentation site → Open dashboard → sign in as the seeded organizer (demo data off) | ✓ |
| Create an event with YouTube, Instagram and TikTok links | ✓; a TikTok link pasted into the YouTube field is caught on submit |
| Upload the song from the browser to RustFS | ✓; `media.probe` marked it ready (1:15) in a few seconds |
| Build personas | ✓; `ingestion.request` → analyzer stub → five personas with weights on the Personas tab |
| Create the upload link and QR | ✓ |
| Fan page at phone width: fan + friend, consent, a 20 s clip and an 8 s clip | ✓; the 20 s clip is caught on the phone, the 8 s clip uploads, is probed and shows "1 clip is in" |
| Clips grid: play the proxy, exclude, include again | ✓ after the CORS fix below |
| Jobs tab | ✓; three jobs (song probe, ingestion, clip probe), all done on the first attempt |
| Renders and Results | empty on real data (M3 not built); shown on demo data |

**Found and fixed:** the API's CORS allowed only `GET`, `HEAD` and `POST`, so every `PATCH` from the admin failed in the browser (exclude a clip, persona enable and weight, pause or revoke a link, edit artist links). `services/api/src/main.ts` now allows `PATCH`, `PUT` and `DELETE`.

**Found, still open:**
- The ingestion stub sends no fan-base facts, so "The fan base" section shows only a date. The scrapers fill it with a summary, who was read, YouTube subscribers and top videos. Countries and ages stay empty: comments don't show them.
- In the create-event form, a link error stays visible after the link is corrected, until the next submit.
- A probe job that fails for good leaves the clip at "Checking".
- `ClipRejectReason` in `upload.ts` lacks the analyzer's `unsupported` and `no_audio_stream` reasons.
- RabbitMQ's default 30-minute consumer timeout caps one scrape; longer scrapes need a higher `consumer_timeout` or several jobs.
- The old HTTP ingestion path (`ingestion-mock`, `INGESTION_URL`, `INGESTION_API_KEY`, `INGESTION_WEBHOOK_SECRET`, the orchestrator's `requestIngestion`) can be removed.

## OmniMix-1 run (2026-12-12)

Run on the local stack against the real model: Postgres and RabbitMQ in docker, the API, two analyzer workers, RustFS on the Mac mini, and OmniMix-1 on dgx11 (8× V100) through `yarn omnimix:tunnel`. Inputs: 24 Pexels clips (T0) trimmed to 14 s and uploaded through the fan page's API by three test fans, plus a CC BY 4.0 song (266 s).

| Step | Result |
|---|---|
| Organizer: event, song, upload link | ✓ |
| Three fans upload 8 clips each; `media.probe` | ✓ 24 ready |
| Generate → `omnimix.submit` → `POST /v1/jobs` over the tunnel | ✓ |
| Progress on the Renders screen through webhooks | ✓ downloading → analysing → tagging → planning → generating transitions → rendering |
| Candidates in RustFS, `candidate.ready` → HEAD → `received` | ✓ 3 of 3 in 13 min 32 s; 180.0 s each, H.264 High 1280×704 24 fps, AAC 48 kHz, 109–116 MB |
| Candidates differ | A "OmniMix cut" (106 shots, 6 bridges), B "Artist focus" (104, 4), C "Crowd and lights" (142, 8); same clip at the same moment 3–6 % |
| EDLs | valid `EdlSchema`; every `clipId` is in the render's snapshot (credits can be computed) |
| Admin responses | `RenderProgressSchema`, `RenderListSchema` and `EventDetailSchema` parse; the event ends in `scoring` |

**Found and fixed:**
- The tunnel dropped mid-render (the jump host to dgx11 timed out twice). B and C were rendered but their uploads gave up after 6 s, so OmniMix correctly reported one candidate and the API's reconciliation poll completed the render with A only. Now uploads retry for about 6 minutes and once more before `job.completed`, the tunnel reconnects by itself, and inputs are cached on the cluster by object, so the second Generate started rendering after 20 s instead of a 10-minute download.
- The first output ran 185.8 s for a 180 s target: the song section is now fitted to the target on the beat grid.

**Found, still open:**
- Throughput through the tunnel is about 0.5 MB/s (INFRA §4). Before the demo, give OmniMix the public S3 endpoint.
- ~~With M4 not wired, a completed render leaves the event in `scoring`, where Generate is refused.~~ Fixed: the Swarm now starts on its own and moves the event to `review`.
- Some Wan bridges fail OmniMix's black-frame check on dark concert footage and are drawn as luma fades (2 of 7 in one candidate).

## Next up

1. **Before the demo:** a direct S3 route for OmniMix (public Funnel endpoint as `OMNIMIX_S3_ENDPOINT`), and the omnimix-mock for offline development.
2. **Swarm on the database:** `candidate.analyze` in the analyzer, swarm consumers reading and writing the database, then candidates, credits and selection in the API, so Results runs on real data.
3. **Real models:** the llm-bridge on the Mac mini and a sanity run per backend.
4. **Shared environment and public hostnames:** then a dry run from real phones on mobile data.
5. **Real personas:** agree on [ADR-0009](decisions/0009-audience-review-in-ingestion.md), then set `INGESTION_IMPL=scrapers` on the shared environment (its containers need `REVIEW_BACKEND=anthropic` and a key).
6. **Small fixes** from the end-to-end run (list above).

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
| 5 | May the ingestion scrapers send comments, without their authors, to an AI ([ADR-0009](decisions/0009-audience-review-in-ingestion.md))? Run time is about 2 minutes; secrets are `YOUTUBE_API_KEY` and, in containers, `ANTHROPIC_API_KEY` | Alexandru | M3 real integration |
| 6 | Public hostnames for admin, upload and the API: Cloudflare Pages + a tunnel, or Tailscale Funnel? (The site is already on `omnirecord.pages.dev`.) | Alexandru | M2 demo, M5 |
| 7 | Consent text (legal wording, AI processing, credit and usage rights) | team | M2 |
| 8 | Which LLM backend per role for the demo (quality vs speed, from the sanity set) | team | M4 |
| 9 | ~~One song per event is the POC rule. Is that enough for the demo story?~~ Answered: up to 4 songs; OmniMix orders them and mixes the transitions (one mix per render, AI audio marked) | team | — |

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
