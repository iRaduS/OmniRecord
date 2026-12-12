import { z } from 'zod';

/** LLM backends declared in env (docs/contracts/llm-providers.md §3). */
const id = z.string().regex(/^[a-z0-9][a-z0-9-]*$/, 'lowercase id');

export const LlmBackendSchema = z.discriminatedUnion('kind', [
  z.object({
    id,
    kind: z.literal('openai-compatible'),
    baseUrl: z.url(),
    apiKey: z.string().optional(),
    apiKeyEnv: z.string().optional(),
    /** Used when a role names only the backend. */
    model: z.string().min(1).optional(),
    images: z.boolean().default(false),
    structuredOutput: z.enum(['native', 'prompt']).default('prompt'),
    concurrency: z.int().min(1).default(2),
    /** Extra attempts after a retryable failure (timeout, 429, 5xx, network). */
    retries: z.int().min(0).max(5).default(2),
    /** OpenAI's newer models take `max_completion_tokens` and refuse `max_tokens`. */
    tokenLimitParam: z.enum(['max_tokens', 'max_completion_tokens']).default('max_tokens'),
    /** Reasoning effort for calls that set none. Unset: the model's own default. */
    effort: z.enum(['low', 'medium', 'high']).optional(),
  }),
  z.object({
    id,
    kind: z.literal('anthropic'),
    apiKeyEnv: z.string().default('ANTHROPIC_API_KEY'),
    model: z.string().min(1).optional(),
    images: z.boolean().default(true),
    structuredOutput: z.enum(['native', 'prompt']).default('native'),
    concurrency: z.int().min(1).default(4),
  }),
  z.object({
    id,
    kind: z.literal('fake'),
    images: z.boolean().default(true),
    structuredOutput: z.enum(['native', 'prompt']).default('native'),
    concurrency: z.int().min(1).default(20),
  }),
]);
export type LlmBackend = z.infer<typeof LlmBackendSchema>;

export const LlmBackendsSchema = z
  .string()
  .transform((raw, ctx) => {
    try {
      return JSON.parse(raw) as unknown;
    } catch {
      ctx.addIssue({ code: 'custom', message: 'LLM_BACKENDS must be a JSON array' });
      return z.NEVER;
    }
  })
  .pipe(
    z
      .array(LlmBackendSchema)
      .min(1)
      .refine(
        (list) => new Set(list.map((b) => b.id)).size === list.length,
        'duplicate backend id',
      ),
  );

/** A role points at a backend, optionally with a model: "bridge" or "ollama-mini:qwen3:8b". */
export interface RoleTarget {
  backendId: string;
  model?: string;
}

export function parseRoleTarget(value: string): RoleTarget {
  const [backendId, ...rest] = value.split(':');
  const model = rest.join(':');
  return model ? { backendId: backendId!, model } : { backendId: backendId! };
}
