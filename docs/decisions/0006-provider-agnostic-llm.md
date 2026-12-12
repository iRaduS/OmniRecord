# ADR-0006: Provider-agnostic LLM layer with a CLI bridge

- Status: accepted (2026-12-12)

## Context

The team wants to run persona agents through CLI agents (for example `codex exec`) on the Mac mini or a remote server, and keep the option of Ollama, self-hosted models or hosted APIs. Model quality, cost and speed differ widely: the prototype measured ~20 s on a hosted model against ~9 min on local qwen3:8b for the same work, and local models scored more generously. The backend must be swappable per role without code changes.

## Decision

- One `LlmProvider` interface in `services/swarm-worker/src/llm` with three adapters: `openai-compatible`, `anthropic`, `fake`. Spec: [contracts/llm-providers.md](../contracts/llm-providers.md).
- The **OpenAI-compatible chat API is the lingua franca.** Ollama, vLLM, LM Studio and OpenRouter speak it natively. CLI agents are made to speak it by **`llm-bridge`**, a small HTTP service on the Mac mini that runs the CLI per request in an empty, read-only, tool-less temp directory.
- Backends are declared in env (`LLM_BACKENDS`). Roles (`vision`, `editor`, `persona`) point at a backend and optional model, and each event can override them.
- Every output is validated with the zod schema, with one repair attempt.

## Consequences

- Switching where personas run is a one-line env change, which makes comparisons cheap (run the sanity set per backend).
- The bridge is a single point of failure for CLI-backed roles. A circuit breaker plus a configured fallback role (for example `fake` in demos) keeps the UI alive.
- Personal CLI sign-ins may not allow automated use. Check the plan's terms before relying on them; an API backend is the compliant alternative.

## Alternatives considered

- **A vendor SDK directly in the worker:** simplest code, but it locks the swarm to one provider and can't use the CLIs.
- **A generic LLM framework** (LangChain and similar): a lot of surface for what is one structured call per agent.
