# CLAUDE.md: working in OmniRecord

Read `README.md`, then `docs/ARCHITECTURE.md`, before changing code. The contracts in `docs/contracts/` are shared with colleagues who work outside this repo (OmniMix-1, ingestion). Change a contract only together with `packages/contracts`, bump its version, and tell the owner.

## Ground rules

- **Postgres is the source of truth.** RabbitMQ only carries `{ jobId, type, attempt, correlationId }`. Every job has a row in `jobs`, created before it is published. Consumers are idempotent. Exhausted retries go to a dead-letter queue and are never dropped silently.
- **The API is the only way into the data.** Frontends never reach Postgres, RabbitMQ or RustFS directly, except through presigned URLs.
- **Only TypeScript services touch the database.** Python workers are stateless: S3 in, S3 out, messages in and out.
- **Prisma owns migrations** (`packages/db`). Never change the schema by hand on the shared database.
- **Tenancy is enforced in the API.** Every org-scoped query filters by the `orgId` resolved from the caller's membership (`OrgGuard`). Add a cross-tenant test for every new org-scoped endpoint.
- **Auth:**
  - Passwords are argon2id hashes.
  - Access tokens live 15 minutes, in memory only in the admin app.
  - Refresh tokens are rotating, `httpOnly`, `SameSite=Strict`, stored hashed, and reuse revokes the family.
  - Never log tokens or passwords.
- **Validate at every boundary** with the zod schemas from `packages/contracts`, using the same schema on both sides.
- **Files never pass through the API.** Use presigned URLs only. Anything a browser or OmniMix will use is presigned against `S3_PUBLIC_ENDPOINT`; server-side operations use `S3_ENDPOINT`.
- **Fan PII stays inside.** Names, emails and IPs never go to an LLM, a log line or a third party. IPs are stored only as salted hashes. One exception ([ADR-0009](docs/decisions/0009-audience-review-in-ingestion.md)): the ingestion scrapers send public comments to an AI without their authors, and a name typed inside a comment can remain.
- **LLM calls go through the provider interface** in `services/swarm-worker/src/llm`. No vendor SDK calls anywhere else, except the comment review in `services/analyzer/src/analyzer/ingestion/scrapers/audience/backends` (ADR-0009). Model and backend choice is configuration, not code.
- **Decision logic lives in pure functions** (orchestrator `decide()`, scoring and aggregation, upload validation rules), and each one has unit tests.
- **S3 storage is external.** RustFS runs standalone on the Mac mini and is reached only through `S3_*` env. Never add it, or any storage service, to our compose.
- **Postgres and RabbitMQ are never published publicly:** localhost on laptops, the Tailscale IP on the Mac mini. Only `main` runs on the shared environment.
- **Secrets live in `.env`**, which is gitignored. Keep `.env.example` current, with placeholders only.

## Commands

```bash
nvm use && yarn install
yarn env:init                      # once: .env with generated secrets
yarn stack:up                      # postgres + rabbitmq (COMPOSE_PROFILES=app,mocks for the rest)
yarn bootstrap                     # prisma generate + build packages/{contracts,queue,db}
yarn db:migrate && yarn db:seed    # new migration: yarn db:migrate --name <change>
yarn dev                           # api :3000, swarm-worker, web :5173, admin :5174, upload :5175
yarn dev:mocks                     # omnimix-mock :8090, ingestion-mock :8091
yarn typecheck && yarn lint && yarn format:check && yarn test
cd services/analyzer && uv sync && uv run ruff check . && uv run pytest && uv run python -m analyzer
```

Rebuild `packages/*` (`yarn build:packages`) after changing them: services and apps consume their `dist/`.

## Conventions

- yarn (classic) workspaces, Node 22, TypeScript `strict`
- NestJS on Fastify, Swagger at `/docs`, config through `@nestjs/config` with a zod-validated env, logs as JSON (pino) with `correlationId`
- React: Vite, Tailwind v4, shadcn/ui, TanStack Query, React Router, sonner for toasts
- Python: 3.12, uv, ruff, pytest. Exception: `services/omnimix` is the GPU pipeline (Python 3.13, its own venv on dgx11; see its README)
- REST paths are versioned (`/v1/...`). JSON is camelCase on the wire and snake_case in the database (Prisma `@map`).
- Commits: imperative mood, no Co-Authored-By trailers
