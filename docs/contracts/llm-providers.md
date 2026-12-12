# LLM provider layer (v0.1, internal)

The swarm must not care which model answers. Persona agents may run on a CLI agent (Codex or Claude) on the team Mac mini, on Ollama, on a remote GPU server, or on a hosted API, and the choice is configuration per role ([ADR-0006](../decisions/0006-provider-agnostic-llm.md)).

## 1. Interface (`services/swarm-worker/src/llm`)

```ts
export type LlmRole = 'vision' | 'editor' | 'persona';

export type LlmContent =
  | { type: 'text'; text: string }
  | { type: 'image'; mime: 'image/jpeg' | 'image/png'; data: string /* base64 */ };

export interface LlmRequest {
  role: LlmRole;
  system: string;
  content: LlmContent[];
  schema?: { name: string; jsonSchema: Record<string, unknown> }; // structured output
  model?: string;          // from the role target "backendId:model"; else the backend's default
  maxTokens: number;
  effort?: 'low' | 'medium' | 'high';
  timeoutMs: number;       // per attempt
  seed?: number;           // the repeat index; varies deterministic backends, never sent to a model
}

export interface LlmResult {
  text: string;            // raw text (JSON when a schema was given)
  model: string;           // what actually answered
  backendId: string;
  usage?: { inputTokens?: number; outputTokens?: number };
  latencyMs: number;
}

export interface LlmProvider {
  readonly id: string;
  readonly capabilities: { images: boolean; structuredOutput: 'native' | 'prompt' };
  complete(req: LlmRequest): Promise<LlmResult>;
}
```

Callers always validate `text` with the zod schema from `packages/contracts` (`completeStructured` in `src/llm/structured.ts`). On a parse failure they make one repair call ("Return only valid JSON matching the schema; here is your previous answer and the error"), and after that the job fails. Images are dropped automatically for providers with `images: false`.

Failures are an `LlmError` with `retryable`: timeouts, network errors, 408/409/425/429 and 5xx are retryable (the adapter retries them first, with jittered exponential backoff and `Retry-After`); other 4xx and refusals are not. An agent run that ends in invalid output or a non-retryable error dead-letters its job with the reason; a retryable one goes back through the retry queues.

## 2. Adapters

| `kind` | Covers | Notes |
|---|---|---|
| `openai-compatible` | `llm-bridge`, Ollama (`/v1`), vLLM, LM Studio, OpenAI, OpenRouter, any compatible server | `POST {baseUrl}/chat/completions`. Uses `response_format: { type: "json_schema" }` when `structuredOutput: native`; otherwise puts the schema in the prompt. |
| `anthropic` | Claude API | Not implemented yet: a role pointing at it is refused at startup. Planned: official `@anthropic-ai/sdk`, structured outputs, default model `claude-opus-5-5` |
| `fake` | tests, offline demo | Deterministic, seeded verdicts that differ by persona, so aggregation and UI work with no model. It reads the timeline text, so its scores follow the footage, and answers the `persona_verdict` and `editor_review` schemas |

## 3. Configuration

Backends are defined once in env and referenced by id:

```bash
LLM_BACKENDS='[
  {"id":"bridge","kind":"openai-compatible","baseUrl":"http://mac-mini:8787/v1","apiKeyEnv":"LLM_BRIDGE_KEY","images":true,"structuredOutput":"native","concurrency":6},
  {"id":"ollama-mini","kind":"openai-compatible","baseUrl":"http://mac-mini:11434/v1","apiKey":"ollama","images":false,"structuredOutput":"native","concurrency":2},
  {"id":"openai","kind":"openai-compatible","baseUrl":"https://api.openai.com/v1","apiKeyEnv":"OPENAI_API_KEY","model":"gpt-6-luna","images":true,"structuredOutput":"native","tokenLimitParam":"max_completion_tokens","effort":"low","concurrency":8},
  {"id":"anthropic","kind":"anthropic","apiKeyEnv":"ANTHROPIC_API_KEY","images":true,"structuredOutput":"native","concurrency":8},
  {"id":"fake","kind":"fake","images":true,"structuredOutput":"native","concurrency":50}
]'
LLM_ROLE_VISION=bridge
LLM_ROLE_EDITOR=bridge
LLM_ROLE_PERSONA=bridge          # or ollama-mini:qwen3:8b, anthropic:claude-opus-5-5, fake
```

- An event's `swarm_config.roles` can override the env defaults per role.
- `backendId:model` picks a model; a bare `backendId` uses the backend's default (`"model"` in its entry). An openai-compatible role with neither is refused at startup.
- `concurrency` caps calls in flight per backend inside the worker, and becomes the RabbitMQ prefetch for jobs routed to that backend.
- `retries` (openai-compatible, default 2) is how many times the adapter retries a retryable failure before the job itself fails.
- `tokenLimitParam` (openai-compatible, default `max_tokens`): OpenAI's newer models refuse `max_tokens`, so its entry sets `max_completion_tokens`.
- `effort` (openai-compatible, optional) is the `reasoning_effort` sent when a call sets none. `low` keeps reasoning models from spending the output limit on thinking.

## 4. `llm-bridge` (runs on the Mac mini)

CLI agents use the machine's own sign-in, so they can't run inside our containers. The bridge is a small HTTP service on the Mac mini that makes them look like any other OpenAI-compatible backend.

- **Endpoints:**
  - `POST /v1/chat/completions` (text and image parts, `response_format` json_schema)
  - `GET /v1/models` (the CLIs it found)
  - `GET /health`
- **Auth:** `Authorization: Bearer {LLM_BRIDGE_KEY}`. It listens only on the private network (Tailscale); never expose it publicly.
- **Execution:** each request runs the CLI once, non-interactively, in a fresh empty temp directory, read-only, with no tools and an ephemeral session. The working reference is `_codex()` in `../swarm/common.py` (`codex exec --skip-git-repo-check --ephemeral …`). Images become temp files passed to the CLI. The JSON schema goes to the CLI's structured-output option when it has one, otherwise into the prompt.
- **Supported CLIs (model ids):** `codex` (`codex exec`) and `claude` (`claude -p`). The model field selects the CLI and, optionally, its model.
- **Limits:** concurrency per CLI (default 6), timeout per request (default 120 s), and a queue with `503 busy` when full.
- **Check the terms.** Before pointing production traffic at a CLI signed in with a personal plan, confirm that plan allows automated use. If it doesn't, point the role at an API backend instead. It's one env change.

## 5. What every call records

The `evaluations` row (and a log line, without prompt text) gets `backendId`, `model`, `latencyMs`, `usage` and the error, if any. That gives cost, speed and failure rate per backend per event, which we need to decide where personas should run.
