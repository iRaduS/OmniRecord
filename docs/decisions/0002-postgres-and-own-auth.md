# ADR-0002: Self-hosted Postgres and our own auth in NestJS (no Supabase)

- Status: accepted (2026-12-12)

## Context

We need a database for orgs, events, submissions, renders and scores, plus sign-in for label and organizer staff. We already run NestJS and RabbitMQ, and the swarm workers are designed around RabbitMQ jobs. During planning we also looked at Supabase, first for database + auth, then as the main backend with its own queues and realtime.

## Decision

- **Postgres 16 in docker.** Each developer runs a local instance. The **shared environment** (colleagues, demo) runs on the Mac mini next to RustFS and is reachable over Tailscale only.
- **Prisma** owns the schema and migrations (`packages/db`), used by `api` and `swarm-worker`.
- **Auth is a small NestJS module:**
  - email + password hashed with argon2id
  - a short-lived JWT access token (15 min), sent as `Authorization: Bearer`
  - a refresh token (30 days) in an `httpOnly`, `Secure`, `SameSite=Strict` cookie, rotated on every refresh. Reuse of an old token revokes the whole family.
  - organizations with `owner / admin / member` roles
- **NestJS is the only way into the data.** No client talks to the database. No row-level security is needed, because one application role owns the schema.

## Why not Supabase

- **We already have the backend.** NestJS + RabbitMQ + Postgres covers everything the POC needs. Supabase would add a second backend model next to it: RLS policies alongside NestJS guards, its queues alongside RabbitMQ.
- **The swarm stays simple on RabbitMQ.** Workers are plain consumers with retry and dead-letter queues, no polling RPCs.
- **A shared hosted project brings its own overhead:**
  - per-person secret keys that bypass every rule
  - "lanes", so teammates' workers don't take each other's jobs
  - migration discipline on a live shared database
- **The workers need the private network anyway** (RustFS, the LLM bridge on the Mac mini). Hosted functions couldn't reach it.
- **Everything runs on our own machines** (a laptop or the Mac mini), with no cloud account.

## Consequences

- We write and own the auth module: sign-up, login, refresh, logout, me. It is a small, well-known surface. Password reset by email is out of POC scope; an admin CLI script resets passwords.
- We host Postgres. The Mac mini gets a nightly `pg_dump` next to the bucket backup.
- Colleagues reach the shared database and the RabbitMQ UI over Tailscale (bound to the Tailscale IP, never public), as in the pontario setup.
- Tests run against a throwaway Postgres container.

## Auth details

| Item | Choice |
|---|---|
| Password hashing | argon2id (OWASP-recommended parameters), constant-time compare, generic "invalid email or password" errors |
| Access token | JWT signed with `JWT_SECRET` (HS256, `jose`), 15 min, claims `sub`, `email`; org roles are looked up per request (`OrgGuard`), not baked into the token |
| Refresh token | random 256-bit value, stored as a SHA-256 hash in `refresh_tokens` with `family_id`; rotated on use; reuse → revoke family |
| Cookie | `omni_rt`, `httpOnly`, `Secure` (except localhost), `SameSite=Strict`, `Path=/v1/auth` |
| CSRF | the refresh and logout endpoints check `Origin` against `APP_ORIGINS`; all other calls use the bearer header |
| Rate limits | login and sign-up per IP and per email |
| Sign-up | open while `ALLOW_SIGNUP=true` (hackathon); members are added to an org by email after they sign up |
