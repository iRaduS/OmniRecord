/**
 * The one interface every LLM call in the swarm goes through
 * (docs/contracts/llm-providers.md §1). Adapters: openai-compatible, fake (anthropic: later).
 */
export type LlmRole = 'vision' | 'editor' | 'persona';

export type LlmContent =
  | { type: 'text'; text: string }
  | { type: 'image'; mime: 'image/jpeg' | 'image/png'; data: string };

export interface LlmRequest {
  role: LlmRole;
  system: string;
  content: LlmContent[];
  schema?: { name: string; jsonSchema: Record<string, unknown> };
  /** From the role target ("backendId:model"); the backend's default model when absent. */
  model?: string;
  maxTokens: number;
  effort?: 'low' | 'medium' | 'high';
  timeoutMs: number;
  /** Varies deterministic backends between repeats. Not sent to real models. */
  seed?: number;
}

export interface LlmResult {
  text: string;
  model: string;
  backendId: string;
  usage?: { inputTokens?: number; outputTokens?: number };
  latencyMs: number;
}

export interface LlmProvider {
  readonly id: string;
  readonly capabilities: { images: boolean; structuredOutput: 'native' | 'prompt' };
  complete(request: LlmRequest): Promise<LlmResult>;
}

/**
 * A failed call. `retryable` says whether trying again later can help (timeouts, 429, 5xx,
 * network errors), as opposed to a bad request, bad credentials or a refusal.
 */
export class LlmError extends Error {
  override readonly name = 'LlmError';
  readonly backendId: string;
  readonly retryable: boolean;
  readonly status?: number;
  /** From a Retry-After header, when the backend sent one. */
  readonly retryAfterMs?: number;

  constructor(
    message: string,
    options: {
      backendId: string;
      retryable: boolean;
      status?: number;
      retryAfterMs?: number;
      cause?: unknown;
    },
  ) {
    super(message, { cause: options.cause });
    this.backendId = options.backendId;
    this.retryable = options.retryable;
    this.status = options.status;
    this.retryAfterMs = options.retryAfterMs;
  }
}
