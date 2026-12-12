# ADR-0007: RabbitMQ for dispatch, Postgres job table as source of truth

- Status: accepted (2026-12-12)

## Context

Work is asynchronous and fans out:
- probing every upload
- analyzing every candidate
- P × N × R persona runs
- outbound calls to OmniMix and ingestion that may fail temporarily

We need retries, dead letters, per-backend concurrency and an audit trail of what happened.

## Decision

- **RabbitMQ** carries small messages `{ jobId, type, attempt, correlationId, payload? }`. Topology:
  - `omnirecord.jobs` (direct, one queue per job type)
  - `omnirecord.retry` (TTL backoff queues)
  - `omnirecord.dlx` (dead letters)
  - `omnirecord.events` (topic, completion signals for the orchestrator)
- **`app.jobs` in Postgres is the source of truth.** A job is created as a row first and published second. Consumers mark it `running`, then `done` or `failed`. Consumers are idempotent: a `done` job is acked and skipped. Exhausted retries land in a DLQ and the row shows the error.
- **Publish safety:** the row insert and the publish happen in that order, after the transaction commits. A sweeper republishes `queued` jobs older than 2 minutes that were never started. That covers a crash between commit and publish without a full outbox.
- **Python workers** receive everything they need in `payload` and report back through `omnirecord.events`, because they don't access the database.
- This is the same pattern the team uses in pontario-backend.

## Consequences

- The dashboard can show exact progress and errors from the database, without querying RabbitMQ.
- Prefetch per consumer is the concurrency knob (important for LLM backends).
- One more container to run, already part of the team's usual stack.
