/**
 * Adapter for any server that speaks the OpenAI chat completions API: llm-bridge, Ollama,
 * vLLM, LM Studio, OpenRouter, OpenAI (docs/contracts/llm-providers.md §2). Plain fetch, no SDK.
 */
import { ConcurrencyLimiter } from './limiter';
import { withRetry, type RetryOptions } from './retry';
import {
  LlmError,
  type LlmContent,
  type LlmProvider,
  type LlmRequest,
  type LlmResult,
} from './types';

export interface OpenAiCompatibleConfig {
  id: string;
  baseUrl: string;
  apiKey?: string;
  /** Used when the request names no model. */
  model?: string;
  images: boolean;
  structuredOutput: 'native' | 'prompt';
  concurrency: number;
  retries: number;
  /** Which field carries the output limit: OpenAI's newer models refuse `max_tokens`. */
  tokenLimitParam?: 'max_tokens' | 'max_completion_tokens';
  /** Reasoning effort for calls that set none. */
  effort?: 'low' | 'medium' | 'high';
}

export interface OpenAiCompatibleDeps {
  fetch?: typeof fetch;
  now?: () => number;
  retry?: Omit<RetryOptions, 'retries'>;
}

const RETRYABLE_STATUS = new Set([408, 409, 425, 429]);

type ChatPart = { type: 'text'; text: string } | { type: 'image_url'; image_url: { url: string } };

interface ChatResponse {
  model?: string;
  choices?: {
    message?: {
      content?: string | { type?: string; text?: string }[] | null;
      refusal?: string | null;
    };
    finish_reason?: string;
  }[];
  usage?: { prompt_tokens?: number; completion_tokens?: number };
}

/** The schema instruction used when the backend can't enforce a schema itself. */
export function schemaInstruction(jsonSchema: Record<string, unknown>): string {
  return (
    'Reply with only a JSON object, no other text and no code fences. ' +
    `It must match this JSON Schema:\n${JSON.stringify(jsonSchema)}`
  );
}

function retryAfterMs(header: string | null): number | undefined {
  if (!header) return undefined;
  const seconds = Number(header);
  if (Number.isFinite(seconds)) return Math.max(0, seconds * 1000);
  const at = Date.parse(header);
  return Number.isNaN(at) ? undefined : Math.max(0, at - Date.now());
}

export class OpenAiCompatibleProvider implements LlmProvider {
  readonly id: string;
  readonly capabilities: LlmProvider['capabilities'];
  readonly limiter: ConcurrencyLimiter;
  private readonly fetchImpl: typeof fetch;
  private readonly now: () => number;

  constructor(
    private readonly config: OpenAiCompatibleConfig,
    private readonly deps: OpenAiCompatibleDeps = {},
  ) {
    this.id = config.id;
    this.capabilities = { images: config.images, structuredOutput: config.structuredOutput };
    this.limiter = new ConcurrencyLimiter(config.concurrency);
    this.fetchImpl = deps.fetch ?? fetch;
    this.now = deps.now ?? Date.now;
  }

  complete(request: LlmRequest): Promise<LlmResult> {
    const model = request.model ?? this.config.model;
    if (!model) {
      return Promise.reject(
        new LlmError(`backend "${this.id}" has no default model; use "${this.id}:<model>"`, {
          backendId: this.id,
          retryable: false,
        }),
      );
    }
    const body = JSON.stringify(this.body(request, model));
    return withRetry(() => this.limiter.run(() => this.send(body, model, request.timeoutMs)), {
      retries: this.config.retries,
      ...this.deps.retry,
    });
  }

  /** The chat completions body. Exposed for tests. */
  body(request: LlmRequest, model: string): Record<string, unknown> {
    const parts: ChatPart[] = request.content
      .filter((c) => c.type === 'text' || this.capabilities.images)
      .map((c: LlmContent): ChatPart =>
        c.type === 'text'
          ? { type: 'text', text: c.text }
          : { type: 'image_url', image_url: { url: `data:${c.mime};base64,${c.data}` } },
      );
    // A plain string is the most widely supported form when there are no images.
    const content = parts.every((p) => p.type === 'text')
      ? parts.map((p) => (p as { text: string }).text).join('\n\n')
      : parts;
    const native = request.schema && this.capabilities.structuredOutput === 'native';
    const system =
      request.schema && !native
        ? `${request.system}\n\n${schemaInstruction(request.schema.jsonSchema)}`
        : request.system;
    return {
      model,
      messages: [
        { role: 'system', content: system },
        { role: 'user', content },
      ],
      [this.config.tokenLimitParam ?? 'max_tokens']: request.maxTokens,
      ...(native && request.schema
        ? {
            response_format: {
              type: 'json_schema',
              json_schema: {
                name: request.schema.name,
                schema: request.schema.jsonSchema,
                strict: true,
              },
            },
          }
        : {}),
      ...((request.effort ?? this.config.effort)
        ? { reasoning_effort: request.effort ?? this.config.effort }
        : {}),
    };
  }

  private async send(body: string, model: string, timeoutMs: number): Promise<LlmResult> {
    const started = this.now();
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    const url = `${this.config.baseUrl.replace(/\/+$/, '')}/chat/completions`;
    let response: Response;
    try {
      response = await this.fetchImpl(url, {
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          ...(this.config.apiKey ? { authorization: `Bearer ${this.config.apiKey}` } : {}),
        },
        body,
        signal: controller.signal,
      });
    } catch (error) {
      clearTimeout(timer);
      const timedOut = controller.signal.aborted;
      throw new LlmError(
        timedOut ? `timed out after ${timeoutMs} ms` : `network error: ${(error as Error).message}`,
        { backendId: this.id, retryable: true, cause: error },
      );
    }
    try {
      if (!response.ok) {
        const detail = (await response.text().catch(() => '')).slice(0, 300);
        throw new LlmError(`HTTP ${response.status}${detail ? `: ${detail}` : ''}`, {
          backendId: this.id,
          status: response.status,
          retryable: RETRYABLE_STATUS.has(response.status) || response.status >= 500,
          retryAfterMs: retryAfterMs(response.headers.get('retry-after')),
        });
      }
      const json = (await response.json()) as ChatResponse;
      const message = json.choices?.[0]?.message;
      const raw = message?.content;
      const text = Array.isArray(raw) ? raw.map((p) => p.text ?? '').join('') : (raw ?? '');
      if (!text && message?.refusal) {
        throw new LlmError(`refused: ${message.refusal.slice(0, 200)}`, {
          backendId: this.id,
          retryable: false,
        });
      }
      return {
        text,
        model: json.model ?? model,
        backendId: this.id,
        usage: json.usage
          ? { inputTokens: json.usage.prompt_tokens, outputTokens: json.usage.completion_tokens }
          : undefined,
        latencyMs: this.now() - started,
      };
    } catch (error) {
      if (error instanceof LlmError) throw error;
      throw new LlmError(
        controller.signal.aborted
          ? `timed out after ${timeoutMs} ms`
          : `unreadable response: ${(error as Error).message}`,
        { backendId: this.id, retryable: true, cause: error },
      );
    } finally {
      clearTimeout(timer);
    }
  }
}
