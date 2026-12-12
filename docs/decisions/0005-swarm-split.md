# ADR-0005: Swarm split: Python analyzer + NestJS swarm worker

- Status: accepted (2026-12-12)

## Context

Scoring a candidate needs two very different kinds of work:

1. **Signal analysis:** cut detection that survives strobes, sharpness, exposure, shake, loudness, energy curves, beat tracking, cuts on the beat. Python (ffmpeg, OpenCV, librosa) is far ahead of Node here, and the `../swarm` prototype already proved the approach.
2. **Agent orchestration:** spawning P × N persona runs, rate limiting per backend, retries, validation, aggregation, persistence. This is business logic that belongs with the rest of our TypeScript, the database layer and the contracts.

## Decision

- `services/analyzer` (Python) does signal analysis only. **No LLM calls, no database.** It reads from S3, writes `dossier.json` and keyframes to S3, and publishes a result message. It also handles `media.probe` for uploads (ffprobe, thumbnails, browser-playable proxies).
- `services/swarm-worker` (NestJS) does every LLM call (perception, editor, persona agents) and the deterministic aggregation, writing to the database through Prisma.
- The prototype is prior art, not a dependency. We port the useful logic (cut detection, quality measures, verdict design, swarm index) into the new services.

## Consequences

- All LLM provider code lives in one language and one place (ADR-0006).
- The Python worker stays small, stateless and easy to scale or move (it could even run on the Mac mini next to RustFS).
- Python can't share the TS types directly, so it validates against the JSON Schema exported from `packages/contracts`.

## Alternatives considered

- **All TypeScript:** one language, but cut and beat analysis from ffmpeg alone is much weaker, and we'd rewrite proven DSP.
- **All Python:** reuses the prototype as-is, but splits business logic and database access across two languages and two ORMs.
