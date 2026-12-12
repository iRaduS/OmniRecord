# Roadmap

Hackathon POC. Each milestone ends in something demoable, with mocks standing in for anything not ready yet. That way the full flow works end to end from M3 onward, whatever the state of OmniMix-1 and ingestion.

## Workstreams

| Stream | Owner | Depends on |
|---|---|---|
| Infra: RustFS on the Mac mini (separate session), shared environment (Postgres, RabbitMQ), Tailscale, public tunnel | Alexandru | — |
| Platform: api (auth, orgs, events, uploads), admin, upload, contracts, db | Alexandru (+ helpers) | Infra |
| Swarm: analyzer, swarm-worker, llm-bridge | Alexandru (+ helpers) | Platform M0, contracts |
| Presentation site | anyone with design time | — |
| OmniMix-1 HTTP service | OmniMix colleague | [contracts/omnimix.md](contracts/omnimix.md) |
| Ingestion: persona cards | ingestion colleague | [contracts/ingestion.md](contracts/ingestion.md) |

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
- [x] CI: typecheck, lint, format, test, build, plus ruff and pytest for the analyzer (not yet run on GitHub)

### M1: Organizer basics
- [ ] api: auth module (signup, login, refresh rotation with reuse detection, logout, `/me`), orgs, members, `OrgGuard` + cross-tenant tests
- [ ] api: artists, events, track upload (presign → complete → `media.probe`)
- [ ] api: upload links (token, hash, encryption, pause/revoke)
- [ ] analyzer: `media.probe` (ffprobe, thumb, proxy) for clips and tracks
- [ ] admin: sign-in (token in memory, silent refresh), org switcher, events list, create event, track upload, link + QR download (PNG/SVG)

### M2: Fan upload
- [ ] api: public link card, create submission (contributors, consent, presigned PUTs), complete, status, retry
- [ ] upload app: event card, contributors (group), consent, file picker with the client-side 15 s check, per-file progress and retry, ✓/✗ screen
- [ ] api: rate limits, submission expiry + cleanup job
- [ ] admin: submissions and clips grid, play proxy, exclude

### M3: Rendering through the contract
- [ ] ingestion-mock + `ingestion.request` job + `personas.ready` webhook → persona sets; admin Personas tab (enable, weight)
- [ ] omnimix-mock (ffmpeg beat-cut + EDL + webhooks)
- [ ] api: Generate (rules, snapshot), `omnimix.submit`, webhook handling, reconciliation poll
- [ ] orchestrator `decide()` with unit tests for the lifecycle
- [ ] admin: render progress (polling)

### M4: The swarm
- [ ] analyzer: `candidate.analyze` (cuts with light normalization, quality per shot, audio energy, beats, rises, cuts on beat, keyframes)
- [ ] swarm-worker: LLM layer (openai-compatible + fake), perception, timeline renderer, editor pass
- [ ] swarm-worker: persona agents (`swarm.evaluate`) with validation and repair
- [ ] swarm-worker: aggregation (pure functions + fixtures) → `candidate_scores`, top-K
- [ ] llm-bridge on the Mac mini (codex / claude CLIs); sanity set run per backend
- [ ] admin: results screen (top-K compare, FEO breakdown radar, retention curve over the video, persona verdict cards, comments, editor notes), pick winner, credits list

### M5: Demo
- [ ] Presentation site (`apps/web`): problem, how it works, FEO, for labels/organizers, "Open dashboard"
- [ ] Swap the mocks for the real OmniMix-1 and ingestion where ready
- [ ] Public tunnel live; QR printed; a dry run with phones on mobile data
- [ ] Seed a demo event with real clips (with consent) so the results screen is never empty
- [ ] Demo script (below) rehearsed, with a fallback recording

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
| 5 | Persona card fields, weights method, latency of a request | ingestion owner | M3 real integration |
| 6 | Public hostnames: Tailscale Funnel or Cloudflare Tunnel (domain?) | Alexandru | M2 demo, M5 |
| 7 | Consent text (legal wording, AI processing, credit and usage rights) | team | M2 |
| 8 | Which LLM backend per role for the demo (quality vs speed, from the sanity set) | team | M4 |
| 9 | One song per event is the POC rule. Is that enough for the demo story? | team | — |

## Risks

| Risk | Mitigation |
|---|---|
| OmniMix-1 not ready or not reachable at demo time | omnimix-mock + pre-baked renders of the seeded event |
| Venue/demo network flaky | small upload bundle, per-file retry, a pre-recorded fallback video of the flow |
| LLM backend slow or rate-limited | per-backend concurrency, `fake` fallback role for the UI, pre-computed scores for the seeded event |
| The Mac mini is a single point of failure | nightly bucket copy (RustFS setup), any S3 endpoint can replace it via env, keep the demo data small |
| Shared database damaged during the hackathon | nightly `pg_dump`, developers work on their local stack, only `main` runs on the Mac mini |
| Swarm scores look arbitrary | sanity set, evidence on every number (verdicts, comments, retention), explainable formulas in [SWARM.md](SWARM.md) |
