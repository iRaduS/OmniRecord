# OmniRecord

Fans film the show. OmniRecord turns their clips into the artist's next post, and predicts which edit the fan base will like best before anyone publishes it.

Built for the [hackstage.ai](https://hackstage.ai) hackathon (December 2026). This is a proof of concept.

## The problem

After every concert, artists post "send us your videos!" on Instagram. The clips arrive by DM and WeTransfer, at random quality, with no record of consent. Then someone has to watch hundreds of them to cut one reel, and nobody knows whether that reel will work in the feed until it is already out.

## What OmniRecord does

1. **An organizer or record label creates an event** for one artist, attaches the song, and gets a secure upload link and QR code.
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
| OmniMix-1 (video model, GPU cluster) | colleague, separate repo | HTTP + webhooks: [docs/contracts/omnimix.md](docs/contracts/omnimix.md) |
| Data ingestion and persona cards | colleague, separate repo | HTTP + webhooks: [docs/contracts/ingestion.md](docs/contracts/ingestion.md) |

## Stack

- **Frontends:** React + Vite + TypeScript, Tailwind + shadcn/ui, TanStack Query, React Router
- **Backend:** NestJS (Fastify) + Prisma + zod, with our own staff auth, see [ADR-0002](docs/decisions/0002-postgres-and-own-auth.md)
- **Database:** Postgres 16 (docker)
- **Queues:** RabbitMQ
- **Files:** external S3 storage: RustFS running standalone on the team Mac mini, outside our stack, see [ADR-0003](docs/decisions/0003-rustfs-object-storage.md)
- **Media analysis:** Python worker (ffmpeg, OpenCV, librosa)
- **LLMs:** behind one provider-agnostic interface. Codex or Claude CLIs through `llm-bridge`, Ollama, or any API. See [docs/contracts/llm-providers.md](docs/contracts/llm-providers.md)
- **Runtime:** docker compose. Each developer has a local stack, and the Mac mini runs the shared environment for colleagues and the demo. Composable enough to move to a server later

## Repo layout (planned)

```
apps/
  web/            presentation site, links to the dashboard
  admin/          dashboard for labels and organizers
  upload/         public fan upload site, opened from the QR code
services/
  api/            NestJS REST API: auth, org endpoints, public upload endpoints, webhooks, orchestrator
  swarm-worker/   NestJS worker: perception, editor and persona agents, FEO scoring
  analyzer/       Python worker: media probing, proxies, candidate signal analysis
  llm-bridge/     OpenAI-compatible HTTP shim over CLI agents (codex exec, claude -p); runs on the Mac mini
  mocks/          omnimix-mock and ingestion-mock: same HTTP contracts as the real services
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

Planning. There is no code yet. `docs/` is the source of truth for what we are building. When a decision changes, update the doc and the ADR in the same PR.
