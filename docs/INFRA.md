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
| S3 (external RustFS, Mac mini) | 9000 S3 API, 9001 console (tailnet only) |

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

- **Private team network.** Laptops and the Mac mini (Postgres, RabbitMQ, RustFS, llm-bridge, Ollama) reach each other over **Tailscale**: stable private addresses, no port forwarding, nothing public. The Mac mini is `alexandrus-mac-mini.tailcbc73a.ts.net`. Teammates the machine is shared with must use that full name, because the short name doesn't resolve for shared machines.
- **Public HTTPS for the demo.** Fans' phones need `upload` (site), `api` (public endpoints) and `s3` (presigned PUTs). OmniMix needs `s3` and the `api` webhook. Two options:
  - **Tailscale Funnel** (no domain, `*.ts.net` hostnames). Funnel only serves ports 443, 8443 and 10000, and 443 and 8443 already serve other apps on the Mac mini. So S3 would go on 10000 (see §5).
  - **Cloudflare Tunnel** with a domain we control (`upload.`, `api.`, `s3.` subdomains). The free plan caps request bodies at 100 MB, so clips over 100 MB would need multipart uploads.

  Not chosen yet. Postgres, RabbitMQ, llm-bridge and the RustFS console are **never** public.

Rules:
- Presign with the **public** S3 hostname whenever a URL leaves the team network (fans, OmniMix). Presign with the Tailscale hostname for teammates' tools.
- An api without a public URL can't receive OmniMix webhooks directly. It polls `GET /v1/jobs/{id}` every `OMNIMIX_POLL_S` in any case.
- **Throughput:** every byte between OmniMix and RustFS crosses the API machine's link and the tailnet, about 0.5 MB/s in the first runs: ~10 min to fetch 24 clips (330 MB) and ~14 min to return one 116 MB candidate. Before the demo, give OmniMix a direct route to S3 (the public Funnel endpoint in §5, set as `OMNIMIX_S3_ENDPOINT`) and keep the tunnel for the API and the webhook only.
- **The GPU cluster (dgx11) is reached through an SSH tunnel** opened by the machine that runs the API: `yarn omnimix:tunnel` (`scripts/omnimix-tunnel.sh`, host `dgx11` from `~/.ssh/config`). Ports come from `.env`:
  - here `127.0.0.1:8090` → the OmniMix service on the cluster (`OMNIMIX_URL`)
  - on the cluster `127.0.0.1:19000` → `S3_ENDPOINT` (RustFS over the tailnet); URLs for OmniMix are presigned for `OMNIMIX_S3_ENDPOINT=http://127.0.0.1:19000`, the host OmniMix calls
  - on the cluster `127.0.0.1:13000` → this API (`OMNIMIX_CALLBACK_URL=http://127.0.0.1:13000/v1/webhooks/omnimix`)

  The script reconnects after a drop (the jump host to dgx11 does drop). Both ends bind 127.0.0.1 only. The cluster is a shared host, so the tunnel forwards S3 (which needs signed URLs) and the webhook (which needs a signature), never Postgres or RabbitMQ. With the API in compose, set `OMNIMIX_CONTAINER_URL=http://host.docker.internal:8090`.
- **The OmniMix service** runs on dgx11 in tmux: `scripts/omnimix_service.sh start|stop|status|logs` in `/cluster/vol1/radutv/omni_records`, with its key and webhook secret in `service/service.env` (the same values as `OMNIMIX_API_KEY` and `OMNIMIX_WEBHOOK_SECRET` here).

## 5. External S3 storage (RustFS on the Mac mini)

**RustFS is not part of our stack.** It runs standalone on the Mac mini, managed outside this repo, and the team shares it. Our services treat it like any third-party S3 provider: they only know the `S3_*` env settings. AWS S3, Cloudflare R2 or MinIO would work by changing env alone. Never add RustFS to our compose.

**Status: running since 2026-12-12** (RustFS 1.0.7, launchd agent, 42/42 verification checks passed). It was set up with the prompt in [setup/rustfs-mac-mini.md](setup/rustfs-mac-mini.md). Operations live on the Mac mini, not in this repo:
- `~/services/rustfs/HANDOFF.md`: the full handoff
- `~/services/rustfs/bin/`: `rustfsctl` (status, logs, restart, upgrade, rollback), `keys` (add, rotate, revoke), `cors` (add an origin)

### Endpoints

| What | Value |
|---|---|
| S3 API | `http://alexandrus-mac-mini.tailcbc73a.ts.net:9000` (tailnet only) |
| Web console | `http://alexandrus-mac-mini.tailcbc73a.ts.net:9001/rustfs/console/` (`/` returns 403) |
| Health (no auth) | `GET /health`, `GET /health/ready` on port 9000 |
| Region, addressing | `us-east-1`, path-style only |

RustFS listens on 127.0.0.1 on the Mac mini. `tailscale serve --tcp` forwards 9000 and 9001 to the tailnet, keeping the `Host` header intact, so signatures for the MagicDNS name work. A URL presigned for that name is rejected when sent to `127.0.0.1` (verified). Always presign for the hostname the client will call.

### Bucket and keys

- **Bucket `omnirecord-media`:**
  - private: anonymous GET, PUT and LIST return 403
  - incomplete multipart uploads are aborted after 1 day
  - CORS allows `GET, PUT, HEAD` from `http://localhost:5173`, `:5174` and `:5175`, exposing `ETag`
  - add the demo origin on the Mac mini with `~/services/rustfs/bin/cors add-origin https://<demo-host>`
- **Keys:** each key is its own RustFS user, scoped to this one bucket. The secrets live only on the Mac mini in `~/services/rustfs/credentials/<name>.env`. Hand them over privately; never commit them.

| Access key ID | Can | Used by |
|---|---|---|
| `omnirecord-api` | list, read, write, delete | the API on the shared environment (`S3_ACCESS_KEY_ID`) |
| `omnirecord-worker` | list, read, write, **no delete** | analyzer and swarm-worker on the shared environment (`WORKER_S3_ACCESS_KEY_ID`) |
| `omnirecord-alexandru`, `omnirecord-radu`, `omnirecord-jany` | list, read, write, delete | each person's local development (`S3_ACCESS_KEY_ID`) |

Locally, put your personal key in `S3_ACCESS_KEY_ID` / `S3_SECRET_ACCESS_KEY` and leave `WORKER_S3_*` empty, so the workers fall back to the same key. On the shared environment, compose gives the workers the worker key.

### Teammate access

The Mac mini is **shared** with Radu and Iani through Tailscale machine sharing (email invites). They see only this machine, and the tailnet policy limits shared users to TCP 9000 and 9001. To get access, a teammate:
1. accepts the invite with their own Tailscale account
2. turns on MagicDNS in their tailnet
3. checks `curl http://alexandrus-mac-mini.tailcbc73a.ts.net:9000/health/ready` (expect 200)

To add someone, use the same Share dialog plus `bin/keys add omnirecord-<name> rwd` on the Mac mini. To remove someone, remove the share and run `bin/keys revoke omnirecord-<name>`.

### Open items

1. **Public HTTPS for the demo.** An HTTPS page can't PUT to an `http://` URL, and the public can't reach the tailnet. The plan is Funnel on port 10000, S3 API only:
   ```bash
   /Applications/Tailscale.app/Contents/MacOS/Tailscale funnel --bg --tls-terminated-tcp=10000 tcp://127.0.0.1:9000
   ```
   Then set `S3_PUBLIC_ENDPOINT=https://alexandrus-mac-mini.tailcbc73a.ts.net:10000` and add the demo origin to CORS. The tailnet policy must allow Funnel for this node.
2. **Backups:** not set up (no external disk yet). The plan is a nightly bucket mirror kept for 7 days.
3. **Unattended reboots:** the Mac mini has no auto-login, so RustFS starts only after someone logs in.
4. **Object keys must stay lowercase.** The data volume is case-insensitive APFS, so `A.mp4` and `a.mp4` would collide. Our keys are UUIDs plus lowercase fixed names, and extensions must be lowercased too ([ARCHITECTURE.md §8](ARCHITECTURE.md#8-storage)).
5. **Single disk, no redundancy:** backups (item 2) are the only protection.
6. **Teammate check pending:** neither invite had been accepted at setup time, so nobody has yet run the curl check from their own machine.

## 6. Environment variables

Every service validates its env with zod and refuses to start on a missing value. `.env.example` lists all of them, with placeholders only.

| Variable | Used by | Example |
|---|---|---|
| `DATABASE_URL` | api, swarm-worker, db | `postgresql://omni:***@localhost:5432/omnirecord` |
| `RABBITMQ_URL` | api, swarm-worker, analyzer | `amqp://omni:***@localhost:5672` |
| `JWT_SECRET` | api | 32+ random bytes, base64 |
| `ALLOW_SIGNUP` | api | `true` during the hackathon |
| `S3_ENDPOINT`, `S3_PUBLIC_ENDPOINT`, `S3_REGION`, `S3_BUCKET`, `S3_ACCESS_KEY_ID`, `S3_SECRET_ACCESS_KEY`, `S3_FORCE_PATH_STYLE` | api, analyzer, swarm-worker | see §5 |
| `WORKER_S3_ACCESS_KEY_ID`, `WORKER_S3_SECRET_ACCESS_KEY` | compose → analyzer, swarm-worker | the `omnirecord-worker` key on the shared environment; empty locally (falls back to `S3_*`) |
| `PUBLIC_API_URL` | api (callback URLs; unset = polling mode) | `https://api.<demo-host>` |
| `PUBLIC_UPLOAD_URL` | api (link URLs) | `https://upload.<demo-host>` |
| `PUBLIC_ADMIN_URL` | api (invite links) | `https://admin.<demo-host>` |
| `APP_ORIGINS` | api (CORS, cookie `Origin` check) | `http://localhost:5174,http://localhost:5175` |
| `LINK_TOKEN_KEY` | api | 32-byte base64 key for AES-GCM of link tokens |
| `IP_HASH_SALT` | api | random string |
| `OMNIMIX_URL`, `OMNIMIX_API_KEY`, `OMNIMIX_WEBHOOK_SECRET` | api; the key and secret also in `service/service.env` on dgx11 | `http://localhost:8090` (the tunnel, or the mock) |
| `OMNIMIX_S3_ENDPOINT`, `OMNIMIX_CALLBACK_URL` | api: S3 and our webhook as OmniMix reaches them | `http://127.0.0.1:19000`, `http://127.0.0.1:13000/v1/webhooks/omnimix` |
| `OMNIMIX_CANDIDATES`, `OMNIMIX_TARGET_DURATION_S`, `OMNIMIX_ASPECT` | api: what Generate asks for | `3`, `180` (capped at the song's length), `16:9` |
| `OMNIMIX_POLL_S`, `OMNIMIX_TIMEOUT_MIN` | api: reconciliation poll and render timeout | `30`, `180` |
| `OMNIMIX_CONTAINER_URL` | compose: OmniMix as the api container reaches it | `http://omnimix-mock:8090`; `http://host.docker.internal:8090` for the tunnel |
| `INGESTION_URL`, `INGESTION_API_KEY`, `INGESTION_WEBHOOK_SECRET` | api | `http://localhost:8091` (mock) |
| `INGESTION_IMPL` | analyzer (`ingestion`) | `stub` or `scrapers` |
| `YOUTUBE_API_KEY`, `ANON_SALT` | analyzer, for `scrapers` | the YouTube Data API key; a random string |
| `REVIEW_BACKEND`, `REVIEW_MODEL`, `REVIEW_PEOPLE` | analyzer, for `scrapers` | `codex` (host only), `anthropic` or `openai`; empty for the default model; `300` |
| `TIKTOK_SOURCE`, `INSTAGRAM_SOURCE`, `APIFY_TOKEN` | analyzer, for `scrapers` | `off` or `apify`, for the demo only ([ADR-0010](decisions/0010-tiktok-through-a-scraper-for-the-demo.md)) |
| `MIN_READY_CLIPS` | api | `20` |
| `LLM_BACKENDS`, `LLM_ROLE_VISION`, `LLM_ROLE_EDITOR`, `LLM_ROLE_PERSONA`, `LLM_BRIDGE_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` | swarm-worker; the Anthropic and OpenAI keys also for `REVIEW_BACKEND=anthropic` / `openai` | see [contracts/llm-providers.md](contracts/llm-providers.md) |
| `VITE_API_URL`, `VITE_ADMIN_URL` | apps | build-time |

## 7. Later: a server

When the POC needs to outlive the Mac mini, follow the pontario pattern:
- images built in GitHub Actions and pushed to GHCR
- `docker-compose.prod.yml` on one Ubuntu host, with Caddy for TLS
- Postgres and RabbitMQ on the internal network only
- env written by the deploy workflow from GitHub environment secrets

The external S3 storage stays where it is, or moves to any S3 provider by changing env.
