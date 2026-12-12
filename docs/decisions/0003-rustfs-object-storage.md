# ADR-0003: External S3 storage (RustFS on the Mac mini); presigned URLs only

- Status: accepted (2026-12-12)

## Context

An event produces 50–200 fan clips (up to ~200 MB each, usually far less), one track, N candidate videos of ~3 minutes, and analysis artifacts. Teammates and the GPU cluster need the same files. We run locally, and the team has a Mac mini that is always on.

## Decision

- Run **RustFS** (S3-compatible) on the Mac mini as a **standalone service outside our stack**, shared with the team. OmniRecord treats it as a third-party S3 provider: it is not in our compose, and our services only know the `S3_*` env settings. Its setup lives on the Mac mini (prompt: [setup/rustfs-mac-mini.md](../setup/rustfs-mac-mini.md)).
- Use one private bucket, `omnirecord-media`, with the key layout in [ARCHITECTURE.md §8](../ARCHITECTURE.md#8-storage).
- Every client speaks plain **S3 with path-style addressing** (AWS SDK v3 in TS, boto3 in Python), so moving to AWS S3, Cloudflare R2 or MinIO later is only a config change.
- **Bytes never pass through our API.** Browsers and OmniMix use presigned URLs with short TTLs. The API verifies uploads with HEAD and the analyzer checks content.
- Team access goes over Tailscale. Public HTTPS (for fans' phones and OmniMix) uses a tunnel during the demo (INFRA §4).

## Consequences

- We must presign against the **public** hostname for anything leaving our network, because SigV4 signs the host. Two endpoints are configured: `S3_ENDPOINT` and `S3_PUBLIC_ENDPOINT`.
- The Mac mini is a single point of failure for the POC. Mitigation: the RustFS setup's own nightly bucket copy. Any S3-compatible endpoint can stand in by changing env.
- Development needs Tailscale access to the Mac mini (or another S3 endpoint in `.env`).
- CORS on the bucket must list every app origin.

## Alternatives considered

- **Supabase Storage:** keeps everything in one vendor, but puts large video files in the cloud free tier, and it would be a second storage path next to the S3 contract OmniMix uses.
- **MinIO:** equivalent role. RustFS was the team's choice.
- **Files through the API (multipart to NestJS):** simpler to reason about, but it doubles bandwidth and memory pressure, and it breaks on venue networks.
