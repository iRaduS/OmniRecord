# ADR-0001: Monorepo and stack

- Status: accepted (2026-12-12)

## Context

We need three web surfaces (presentation, admin, fan upload), an API, workers and shared message schemas, built by a small team in a hackathon. The team already ships NestJS + React projects with a known toolchain.

## Decision

- **One repo, yarn (classic) workspaces:** `apps/*`, `services/*`, `packages/*`. Node 22, TypeScript strict.
- **Frontends:** three Vite + React apps rather than one app with routes.
  - The fan upload page must be tiny and fast on venue networks.
  - The presentation site is static.
  - The admin can be heavy.
  
  All three use Tailwind v4 + shadcn/ui, TanStack Query and React Router.
- **Backend:** NestJS on Fastify, Prisma, zod. The worker is a NestJS standalone application, so it reuses modules (database, queue, config).
- **Shared contracts:** `packages/contracts` holds zod schemas for every API DTO, queue message, webhook payload, persona card and verdict. It is exported to JSON Schema so the Python analyzer and colleagues' services validate against the same definitions.
- **Python** only where it is clearly better (media and signal analysis): `services/analyzer`, managed with uv.

## Consequences

- One `yarn install`, one place to run typecheck, lint and test.
- Three Vite configs. A shared Tailwind preset in `packages/config` keeps them consistent.
- Contract changes are visible in one diff on both sides (TS producer and consumer).

## Alternatives considered

- **Next.js for everything:** SSR is not needed. The team's convention is Vite SPAs + a NestJS API.
- **One React app with routes:** simpler build, but the fan page would ship admin code, and the landing page would be coupled to the dashboard's deploys.
- **pnpm + Turborepo:** fine, but yarn workspaces is what the team already uses. Turborepo can be added if builds get slow.
