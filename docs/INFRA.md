# Infrastructure

Our stack runs with docker compose, configured only through environment variables. File storage is an external S3 service (§5). There are two environments: **local** on each developer's machine, and **shared** on the Mac mini for colleagues and the demo. The same images can move to a server later without code changes.

## 1. Where things run

| Piece | Local (each developer) | Shared (Mac mini) |
|---|---|---|
| Postgres 16 | container on localhost | container bound to the Mac mini's Tailscale IP |
| RabbitMQ | container on localhost | container; AMQP and the management UI on the Tailscale IP |
| api, swarm-worker, analyzer | compose or `yarn dev` / `uv run` | compose, running `main` |
| mocks (omnimix, ingestion) | compose | compose, until the real services are ready |
| apps (web, admin, upload) | `yarn dev` (Vite) | static builds served by Caddy (for the demo) |
| S3 storage (RustFS) | external: the Mac mini's standalone RustFS, shared by both | runs outside our stack, not in our compose |
| llm-bridge, Ollama | the Mac mini's, over Tailscale | host processes (the CLIs need the machine's sign-in) |
| OmniMix-1 | through its HTTP API | through its HTTP API |

Your local stack only processes your jobs, because it has its own database and broker. Teammates who want to help the shared environment can point workers at the Mac mini's RabbitMQ and Postgres, but only from `main`.

## 2. Compose (`infra/docker-compose.yml`)

`postgres` and `rabbitmq` have no profile, so they always start. Profiles add the rest:

| Profile | Services |
|---|---|
| `app` | `api`, `swarm-worker`, `analyzer` |
| `mocks` | `omnimix-mock`, `ingestion-mock` |

```bash
nvm use                          # Node 22 from .nvmrc
yarn install
yarn env:init                    # .env with generated secrets (gitignored)
yarn stack:up                    # postgres + rabbitmq
yarn bootstrap                   # prisma generate + build shared packages
yarn db:migrate && yarn db:seed  # apply migrations, seed the consent text
yarn dev                         # api + swarm-worker + apps, hot reload
yarn dev:mocks                   # omnimix-mock + ingestion-mock (or COMPOSE_PROFILES=mocks yarn stack:up)
```

Every service has a Dockerfile, a health check and env-only configuration. Postgres and RabbitMQ are never published on `0.0.0.0`: localhost only on laptops, the Tailscale IP only on the Mac mini (the pontario pattern with `WG_IP`).

### Ports

| Service | Port |
|---|---|
| apps/web | 5173 |
| apps/admin | 5174 |
| apps/upload | 5175 |
| api | 3000 (Swagger at `/docs`) |
| Postgres | 5432 |
| RabbitMQ | 5672, UI 15672 |
| omnimix-mock | 8090 |
| ingestion-mock | 8091 |
| llm-bridge (Mac mini) | 8787 |
| Ollama (Mac mini) | 11434 |
| S3 (external RustFS) | from the RustFS handoff (§5) |

## 3. The shared environment on the Mac mini

1. Clone the repo and run `main`. Use `infra/.env.shared` (never committed) with strong passwords and `TAILSCALE_IP` for the port bindings.
2. Run `yarn db:deploy` (applies committed migrations), then `COMPOSE_PROFILES=app,mocks yarn stack:up`.
3. Serve the built apps with Caddy, and publish `upload`, `api` and `s3` over HTTPS for the demo (§4).
4. Colleagues connect over Tailscale:
   - the database (DataGrip, psql) with a read-write user for developers
   - the RabbitMQ UI
   - the admin app, with their own staff account
5. Back up:
   - a nightly `pg_dump` to an external disk
   - keep 7 days of each

## 4. Networking

There are two needs:

- **Private team network.** Laptops and the Mac mini (Postgres, RabbitMQ, RustFS, llm-bridge, Ollama) reach each other over **Tailscale** (MagicDNS name `mac-mini`): stable private addresses, no port forwarding, nothing public.
- **Public HTTPS for the demo.** Fans' phones need `upload` (site), `api` (public endpoints) and `s3` (presigned PUTs). OmniMix needs `s3` and the `api` webhook. Two options:
  - **Tailscale Funnel** (no domain, `*.ts.net` hostnames), if its limits fit
  - **Cloudflare Tunnel** with a domain we control (`upload.`, `api.`, `s3.` subdomains)

  Pick one during the setup session. Postgres, RabbitMQ, llm-bridge and the RustFS console are **never** public.

Rules:
- Presign with the **public** S3 hostname whenever a URL leaves the team network (fans, OmniMix). Presign with the Tailscale hostname for teammates' tools.
- An api without a public URL (local development) can't receive OmniMix webhooks. It polls `GET /v1/jobs/{id}` instead, or uses the mock.
- How the GPU cluster reaches us, and the reverse, is an open question ([contracts/omnimix.md](contracts/omnimix.md#8-open-questions-for-the-omnimix-owner)). The fallback is a reverse SSH tunnel from the cluster to the Mac mini.

## 5. External S3 storage (RustFS on the Mac mini)

**RustFS is not part of our stack.** It runs standalone on the Mac mini, managed outside this repo, and the team shares it. Our services treat it like any third-party S3 provider: they only know the `S3_*` env settings. AWS S3, Cloudflare R2 or MinIO would work by changing env alone. Never add RustFS to our compose.

It is set up by a separate Claude session on the Mac mini, using the prompt in [setup/rustfs-mac-mini.md](setup/rustfs-mac-mini.md). That session leaves a `HANDOFF.md` on the Mac mini (`~/services/rustfs/HANDOFF.md`) with the real endpoints and the key files.

What OmniRecord needs from it:

| Need | Value |
|---|---|
| Bucket | `omnirecord-media`, private, no anonymous access |
| Keys | `omnirecord-api` (read, write, delete, list), `omnirecord-worker` (read, write, list), one per teammate. OmniMix needs no key; it only uses presigned URLs. |
| CORS | `GET, PUT, HEAD` from `http://localhost:5173`, `:5174`, `:5175`, plus the demo hostnames later; exposes `ETag` |
| Addressing | path-style, region `us-east-1` (any fixed value, the same everywhere) |
| Reachability | Tailscale only for now. The S3 API goes public over HTTPS for the demo (§4). |

Client settings: `S3_ENDPOINT` (the URL our services use), `S3_PUBLIC_ENDPOINT` (what browsers and OmniMix see; the same as `S3_ENDPOINT` until the demo tunnel exists), `S3_REGION=us-east-1`, `S3_FORCE_PATH_STYLE=true`, `S3_BUCKET=omnirecord-media`, plus the key pair.

## 6. Environment variables

Every service validates its env with zod and refuses to start on a missing value. `.env.example` lists all of them, with placeholders only.

| Variable | Used by | Example |
|---|---|---|
| `DATABASE_URL` | api, swarm-worker, db | `postgresql://omni:***@localhost:5432/omnirecord` |
| `RABBITMQ_URL` | api, swarm-worker, analyzer | `amqp://omni:***@localhost:5672` |
| `JWT_SECRET` | api | 32+ random bytes, base64 |
| `ALLOW_SIGNUP` | api | `true` during the hackathon |
| `S3_ENDPOINT`, `S3_PUBLIC_ENDPOINT`, `S3_REGION`, `S3_BUCKET`, `S3_ACCESS_KEY_ID`, `S3_SECRET_ACCESS_KEY`, `S3_FORCE_PATH_STYLE` | api, analyzer, swarm-worker | see §5 |
| `PUBLIC_API_URL` | api (callback URLs; unset = polling mode) | `https://api.<demo-host>` |
| `PUBLIC_UPLOAD_URL` | api (link URLs) | `https://upload.<demo-host>` |
| `APP_ORIGINS` | api (CORS, cookie `Origin` check) | `http://localhost:5174,http://localhost:5175` |
| `LINK_TOKEN_KEY` | api | 32-byte base64 key for AES-GCM of link tokens |
| `IP_HASH_SALT` | api | random string |
| `OMNIMIX_URL`, `OMNIMIX_API_KEY`, `OMNIMIX_WEBHOOK_SECRET` | api | `http://localhost:8090` (mock) |
| `INGESTION_URL`, `INGESTION_API_KEY`, `INGESTION_WEBHOOK_SECRET` | api | `http://localhost:8091` (mock) |
| `MIN_READY_CLIPS` | api | `20` |
| `LLM_BACKENDS`, `LLM_ROLE_VISION`, `LLM_ROLE_EDITOR`, `LLM_ROLE_PERSONA`, `LLM_BRIDGE_KEY`, `ANTHROPIC_API_KEY` | swarm-worker | see [contracts/llm-providers.md](contracts/llm-providers.md) |
| `VITE_API_URL`, `VITE_ADMIN_URL` | apps | build-time |

## 7. Later: a server

When the POC needs to outlive the Mac mini, follow the pontario pattern:
- images built in GitHub Actions and pushed to GHCR
- `docker-compose.prod.yml` on one Ubuntu host, with Caddy for TLS
- Postgres and RabbitMQ on the internal network only
- env written by the deploy workflow from GitHub environment secrets

The external S3 storage stays where it is, or moves to any S3 provider by changing env.
