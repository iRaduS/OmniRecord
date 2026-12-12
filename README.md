# OmniRecord

Fans film the show. OmniRecord turns their clips into the artist's next post, and predicts which edit the fan base will like best before anyone publishes it.

Built for the [hackstage.ai](https://hackstage.ai) hackathon (December 2026). This is a proof of concept.

## The problem

After every concert, artists post "send us your videos!" on Instagram. The clips arrive by DM and WeTransfer, at random quality, with no record of consent. Then someone has to watch hundreds of them to cut one reel, and nobody knows whether that reel will work in the feed until it is already out.

## What OmniRecord does

1. **An organizer or record label creates an event** for one artist, attaches up to 4 songs, and gets a secure upload link and QR code.
2. **Fans scan the QR at the venue** and upload clips of at most 15 seconds, alone or as a group, with name, email and consent.
3. **Ingestion** crawls the artist's social media and delivers **fan persona cards** plus facts about the fan base.
4. **OmniMix-1**, our own video model, edits the clip pool into N candidate **3-minute mashups**.
5. **The Swarm** runs one AI agent per persona. Each agent "watches" every candidate and scores it. The scores combine into an **FEO score** out of 100 (Feed Engine Optimization: how well the fan base will receive the video).
6. **The organizer sees the top 3**, with scores, retention curves and the comments each persona would leave, and picks one to publish.

## Who owns what

| Part | Owner | Where |
|---|---|---|
| Presentation site, admin dashboard, fan upload site | this repo | `apps/` |
| API, auth, orchestration, storage, queues | this repo | `services/api` |
| Swarm: media analysis, persona agents, FEO scoring | this repo | `services/analyzer`, `services/swarm-worker` |
| OmniMix-1 (video model, GPU cluster) | `services/omnimix` (snapshot of `omni_records`, which runs on dgx11) | HTTP + webhooks over an SSH tunnel: [docs/contracts/omnimix.md](docs/contracts/omnimix.md) |
| Data ingestion: scrapers and persona cards | colleague, in this repo | `services/analyzer/src/analyzer/ingestion/scrapers/` (the `ingestion.request` job): [docs/contracts/ingestion.md](docs/contracts/ingestion.md) |

## Stack

- **Frontends:** React + Vite + TypeScript, Tailwind + shadcn/ui, TanStack Query, React Router
- **Backend:** NestJS (Fastify) + Prisma + zod, with our own staff auth, see [ADR-0002](docs/decisions/0002-postgres-and-own-auth.md)
- **Database:** Postgres 16 (docker)
- **Queues:** RabbitMQ
- **Files:** external S3 storage: RustFS running standalone on the team Mac mini, outside our stack, see [ADR-0003](docs/decisions/0003-rustfs-object-storage.md)
- **Media analysis:** Python worker (ffmpeg, OpenCV, librosa)
- **LLMs:** behind one provider-agnostic interface. Codex or Claude CLIs through `llm-bridge`, Ollama, or any API. See [docs/contracts/llm-providers.md](docs/contracts/llm-providers.md)
- **Runtime:** docker compose. Each developer has a local stack, and the Mac mini runs the shared environment for colleagues and the demo. Composable enough to move to a server later

## Repo layout

```
apps/
  web/            presentation site, links to the dashboard
  admin/          dashboard for labels and organizers
  upload/         public fan upload site, opened from the QR code
services/
  api/            NestJS REST API: auth, org endpoints, public upload endpoints, webhooks, orchestrator
  swarm-worker/   NestJS worker: perception, editor and persona agents, FEO scoring
  analyzer/       Python worker: media probing and proxies, the ingestion scrapers, candidate analysis (next)
  omnimix/        OmniMix-1: the GPU pipeline and its OmniRecord service (runs on dgx11; weights stay there)
  llm-bridge/     (not built yet) OpenAI-compatible HTTP shim over CLI agents (codex exec, claude -p) on the Mac mini
  mocks/          omnimix-mock (stub until M3) and ingestion-mock (old HTTP path, unused)
packages/
  contracts/      zod schemas + types shared by every TS service, exported as JSON Schema for Python
  db/             Prisma schema, migrations and client
  config/         shared tsconfig, eslint and Tailwind preset
infra/
  docker-compose.yml   postgres, rabbitmq, api, workers, mocks (compose profiles; S3 storage is external)
docs/             everything below
```

## Documentation

Read in this order:

1. [docs/PRODUCT.md](docs/PRODUCT.md): what we build, for whom, the user flows, POC scope, glossary
2. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): components, data flow, event lifecycle, queues, storage, security
3. [docs/SWARM.md](docs/SWARM.md): the swarm spawner and FEO scoring
4. [docs/DATA_MODEL.md](docs/DATA_MODEL.md): tables, statuses and rules
5. [docs/API.md](docs/API.md): REST endpoints
6. [docs/contracts/](docs/contracts/): OmniMix, ingestion and LLM provider contracts
7. [docs/INFRA.md](docs/INFRA.md): local and shared stacks, external S3 storage, networking, environment variables
   - [docs/setup/rustfs-mac-mini.md](docs/setup/rustfs-mac-mini.md): prompt for the Claude session that sets up RustFS on the Mac mini
8. [docs/ROADMAP.md](docs/ROADMAP.md): build plan, workstreams, open questions
9. [docs/decisions/](docs/decisions/): architecture decision records

## Status

M0, M1 and M2 are done and run end to end on real data (see the [end-to-end run](docs/ROADMAP.md#end-to-end-run-2026-12-12)):
- An organizer signs in, creates an event with the artist's links, uploads the song, builds the personas and shares the upload link and QR code.
- A fan uploads clips from the phone page. The analyzer checks them and makes thumbnails and previews, and they show in the dashboard.
- Teams invite each other by email from the Members page (no email is sent yet: the admin copies the invite link).
- The swarm core (FEO maths, LLM layer, persona agents) is built and tested on a fake model, but not yet wired to the database.

M3 runs on the real model: Generate sends the clip pool to OmniMix-1 on the GPU cluster, which renders three different candidates into the bucket, shown on the Renders screen. Next is M4, the swarm on the database, so Results runs on real data ([docs/ROADMAP.md](docs/ROADMAP.md#next-up)). Until then, Results runs on demo data (the switch in the dashboard's top bar). The presentation site is live at <https://omnirecord.pages.dev>.

`docs/` is the source of truth for what we are building. When a decision changes, update the doc and the ADR in the same PR.

## Getting started

You need Node 22 (`nvm use`), yarn 1, Docker, [uv](https://docs.astral.sh/uv/) and ffmpeg (`brew install ffmpeg`) for the Python analyzer.

```bash
nvm use && yarn install
yarn env:init                    # .env with generated secrets (gitignored)
yarn stack:up                    # postgres + rabbitmq on localhost
yarn bootstrap                   # prisma generate + build shared packages
yarn db:migrate && yarn db:seed  # apply migrations; seed the consent text, a demo org and its owner
yarn dev                         # api :3000 (Swagger /docs), swarm-worker, web :5173, admin :5174, upload :5175
```

In another terminal, run the analyzer. It checks uploads and builds the personas (`INGESTION_IMPL=stub` for stand-ins, `scrapers` for real ones from YouTube comments, see [their README](services/analyzer/src/analyzer/ingestion/scrapers/README.md)):

```bash
cd services/analyzer && uv sync && uv run python -m analyzer
```

Then open <http://localhost:5174>:
- Sign in as the seeded owner: `SEED_DEMO_EMAIL` with `SEED_DEMO_PASSWORD` from your `.env`.
- Or create an account (open sign-up is on while `ALLOW_SIGNUP=true`).
- Or turn on demo data in the top bar to see every screen with fictional data and no backend.

File uploads need S3 keys. `.env.example` already points at the team's RustFS on the Mac mini; put your personal key in `S3_ACCESS_KEY_ID` and `S3_SECRET_ACCESS_KEY`. Without keys, everything else runs and readiness reports storage as `not_configured`.

Optional:
- `yarn omnimix:tunnel` connects to OmniMix-1 on dgx11 (SSH access needed; [docs/INFRA.md §4](docs/INFRA.md#4-networking)). Without it, `yarn dev:mocks` runs the OmniMix mock, still a stub.
- `COMPOSE_PROFILES=app,mocks yarn stack:up` runs everything in containers.

Checks: `yarn typecheck && yarn lint && yarn format:check && yarn test`, and `uv run ruff check . && uv run pytest` in `services/analyzer`. CI runs the same checks. The API's cross-tenant tests need the local Postgres and skip without it.

### For teammates

1. **Network:** accept the Tailscale share of the Mac mini (an email invite from Alexandru), turn on MagicDNS, then check that RustFS answers: `curl http://alexandrus-mac-mini.tailcbc73a.ts.net:9000/health/ready` should return 200 ([docs/INFRA.md, teammate access](docs/INFRA.md#teammate-access)).
2. **Storage key:** ask Alexandru for your personal RustFS key, sent outside the repo and chat, and put it in your `.env`. Never commit it.
3. **Set up** with the steps above. Each of us runs our own Postgres and RabbitMQ; only the files are shared.
4. **Where to start:**
   - Scrapers and personas: `services/analyzer/src/analyzer/ingestion/scrapers/` and its README. `build_personas` reads YouTube comments and returns the persona cards.
   - OmniMix-1: [docs/contracts/omnimix.md](docs/contracts/omnimix.md), and `services/api/src/renders/` for the platform side.
   - Everything else: [docs/ROADMAP.md](docs/ROADMAP.md#next-up) lists what is open. Read `CLAUDE.md` for the ground rules.
5. **Work on a branch** and open a pull request into `main`. CI runs on every push.
