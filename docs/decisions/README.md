# Architecture decision records

One file per decision: context, decision, consequences. Once the docs are committed, a changed decision gets a new ADR that supersedes the old one, instead of rewriting history.

| ADR | Decision | Status |
|---|---|---|
| [0001](0001-monorepo-and-stack.md) | yarn-workspaces monorepo: React (Vite) apps, NestJS services, shared zod contracts | accepted |
| [0002](0002-postgres-and-own-auth.md) | Self-hosted Postgres + Prisma, our own auth in NestJS; why not Supabase | accepted |
| [0003](0003-rustfs-object-storage.md) | External S3 storage: standalone RustFS on the Mac mini, outside our stack; presigned URLs only | accepted |
| [0004](0004-omnimix-http-webhooks.md) | OmniMix-1 integrated over HTTP + webhooks | accepted |
| [0005](0005-swarm-split.md) | Swarm split: Python analyzer (signals) + NestJS swarm worker (LLM agents, scoring) | accepted |
| [0006](0006-provider-agnostic-llm.md) | Provider-agnostic LLM layer with a CLI bridge on the Mac mini | accepted |
| [0007](0007-rabbitmq-with-job-table.md) | RabbitMQ for dispatch; the Postgres job table is the source of truth | accepted |
| [0008](0008-ingestion-in-repo.md) | Persona ingestion runs in the analyzer as `ingestion.request`, started from the admin; replaces the HTTP + webhook transport | accepted |
| [0009](0009-audience-review-in-ingestion.md) | An AI reads the comments (without their authors) inside the ingestion worker | proposed |
| [0010](0010-tiktok-through-a-scraper-for-the-demo.md) | TikTok and Instagram comments through a scraping service, for the demo only; off by default | proposed |
