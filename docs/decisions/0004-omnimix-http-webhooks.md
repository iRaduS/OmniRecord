# ADR-0004: OmniMix-1 over HTTP + webhooks

- Status: accepted (2026-12-12)

## Context

OmniMix-1 is a Python/GPU pipeline on a cluster (V100s), built by a colleague in a separate repo. Its internals: an `EditMixPlanner` and `TransitionCoupler`, Wan2.2-Fun-5B bridge LoRA for video transitions, and ACE-Step 1.5 repaint LoRA for audio bridges. They are not our concern. We need to send it a clip pool and a track and get back N candidate mashups. Options: a shared RabbitMQ queue, HTTP + webhooks, or a manual export/import.

## Decision

**HTTP + webhooks**, as specified in [contracts/omnimix.md](../contracts/omnimix.md):

- We `POST /v1/jobs` with presigned GET URLs for the inputs and presigned PUT URLs for the outputs.
- OmniMix reports `job.started`, `job.progress`, `candidate.ready`, `job.completed` and `job.failed` to our webhook (HMAC-signed, deduplicated).
- `GET /v1/jobs/{id}` lets us reconcile when webhooks are missed.
- A mock implementing the same contract lets us build and demo without the GPU.

## Consequences

- The simplest thing for the OmniMix owner to implement: a small HTTP server in front of their pipeline, with no broker client and no access to our database or bucket credentials.
- The cluster must be reachable over HTTP, and must reach our public `api` and `s3` hostnames. Networking is the main open risk (INFRA §4).
- Outbound calls to OmniMix run as `omnimix.submit` jobs with retries, so a temporarily unreachable cluster doesn't lose a render.

## Alternatives considered

- **RabbitMQ shared with OmniMix:** a natural fit for long jobs, but it needs the cluster to hold a broker connection to our local RabbitMQ through a tunnel, plus credentials. Can be revisited after the POC.
- **Manual bundle:** kept as an emergency demo fallback only (export the clip list and presigned URLs, run by hand, then a webhook replay script).
