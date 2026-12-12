# ADR-0008: Persona ingestion runs in the analyzer, started from the admin

- Status: accepted (2026-12-12)
- Changes: the ingestion transport in [contracts/ingestion.md](../contracts/ingestion.md). Before this ADR it was an external HTTP service with webhooks, requested when an event is created.

## Context

A colleague is writing the persona scrapers: Python scripts that read an artist's YouTube, Instagram and TikTok and turn the audience into persona cards. The earlier plan treated ingestion like OmniMix, as a service of its own with `POST /v1/requests` and signed webhooks. For a hackathon that means:
- another service to deploy
- a public callback URL, which laptops don't have
- HMAC signing and webhook deduplication

All that, for scripts that would run on the same Mac mini anyway.

Organizers also need control over when ingestion runs. The handles must be right first, and a scrape costs minutes and API quota. Starting it automatically when the event is created does neither.

## Decision

- **The scripts live in this repo,** under `services/analyzer/src/analyzer/ingestion/scrapers/`. The colleague fills in one function, `build_personas(request, raw) -> PersonaSet`. The host around it does the rest:
  - validates the payload and the output against the zod contract (pydantic mirrors)
  - keeps raw data in S3 under `ingestion/{requestId}/`
  - normalizes weights
  - refuses identifying persona cards
  - publishes the result
- **Ingestion is a job like the others.** The organizer presses **Build personas** in the admin. The API inserts a `jobs` row and publishes `ingestion.request`, with the request (minus `callbackUrl`) as payload. The analyzer publishes `results.analyzer.ingestion.request` (`IngestionResultSchema`: `ready` with the persona set, or `failed`) on `omnirecord.events`. Retries, backoff and the DLQ are the existing ones ([ADR-0007](0007-rabbitmq-with-job-table.md)).
- **One image, two processes.** The analyzer image consumes only the job types in `ANALYZER_JOB_TYPES`. Compose runs `analyzer` (`media.probe`, `candidate.analyze`) and `ingestion` (`ingestion.request`, one at a time), so a long scrape never delays clip probing.
- **Handlers run on worker threads.** Publishing and acking go back to pika's I/O thread through `add_callback_threadsafe`, so heartbeats keep flowing through a scrape that takes minutes.
- **A deterministic stub** (`INGESTION_IMPL=stub`, the default) returns archetype personas built from the request. The flow works end to end before the scrapers land.
- **No LLM in the scrapers.** If persona synthesis needs a model, it goes through the swarm worker's provider interface ([ADR-0006](0006-provider-agnostic-llm.md)), not a vendor SDK in Python.

## Consequences

- No public URL, webhook secret or extra deployment for ingestion. It works on a laptop and on the Mac mini alike.
- Scraper dependencies go into the analyzer's `pyproject.toml` and image. Heavy system packages, such as a headless browser, grow the image for every analyzer process. If that hurts, split the image later; the job-type split already isolates the processes.
- One scrape attempt must finish within RabbitMQ's `consumer_timeout` (30 minutes).
- The HTTP request and webhook schemas stay in `packages/contracts`, unused, in case ingestion moves out again. `ingestion-mock` and the `INGESTION_*` HTTP settings can go once the API stops referring to them.
- Raw scraped data, which may name fans, lives only in the bucket under `ingestion/`. The bucket has no lifecycle rule for it yet.
