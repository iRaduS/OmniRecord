import { config } from 'dotenv';
import { resolve } from 'node:path';
import { z } from 'zod';
import { LlmBackendsSchema, parseRoleTarget } from '../llm/backends';

export function loadDotenv(): void {
  config({ path: resolve(process.cwd(), '.env') });
  config({ path: resolve(process.cwd(), '../../.env') });
}

const blankToUndefined = (value: unknown) => (value === '' ? undefined : value);
const optionalUrl = z.preprocess(blankToUndefined, z.url().optional());
const optionalString = z.preprocess(blankToUndefined, z.string().min(1).optional());
const role = z.string().regex(/^[a-z0-9][a-z0-9-]*(:.+)?$/, 'backendId or backendId:model');

/** The LLM part of the environment: backends and the default backend per role. */
const llmFields = {
  LLM_BACKENDS: LlmBackendsSchema,
  LLM_ROLE_VISION: role,
  LLM_ROLE_EDITOR: role,
  LLM_ROLE_PERSONA: role,
};

function checkRoles(
  env: { [K in keyof typeof llmFields]: z.infer<(typeof llmFields)[K]> },
  ctx: z.RefinementCtx,
): void {
  const byId = new Map(env.LLM_BACKENDS.map((b) => [b.id, b]));
  for (const key of ['LLM_ROLE_VISION', 'LLM_ROLE_EDITOR', 'LLM_ROLE_PERSONA'] as const) {
    const { backendId, model } = parseRoleTarget(env[key]);
    const backend = byId.get(backendId);
    const issue = !backend
      ? `unknown backend "${backendId}"`
      : backend.kind === 'anthropic'
        ? `backend "${backendId}": the anthropic adapter is not implemented yet`
        : backend.kind === 'openai-compatible' && !model && !backend.model
          ? `backend "${backendId}" has no default model; use "${backendId}:<model>"`
          : null;
    if (issue) ctx.addIssue({ code: 'custom', path: [key], message: issue });
  }
}

export const LlmEnvSchema = z.object(llmFields).superRefine(checkRoles);
export type LlmEnv = z.infer<typeof LlmEnvSchema>;

export const WorkerEnvSchema = z
  .object({
    NODE_ENV: z.enum(['development', 'test', 'production']).default('development'),
    LOG_LEVEL: z.enum(['fatal', 'error', 'warn', 'info', 'debug', 'trace']).default('info'),
    DATABASE_URL: z.string().regex(/^postgres(ql)?:\/\//, 'must be a postgres:// URL'),
    RABBITMQ_URL: z.string().regex(/^amqps?:\/\//, 'must be an amqp:// URL'),

    S3_ENDPOINT: optionalUrl,
    S3_REGION: z.string().default('us-east-1'),
    S3_BUCKET: z.string().default('omnirecord-media'),
    S3_FORCE_PATH_STYLE: z.stringbool().default(true),
    S3_ACCESS_KEY_ID: optionalString,
    S3_SECRET_ACCESS_KEY: optionalString,

    ...llmFields,
    WORKER_PREFETCH: z.coerce.number().int().min(1).max(64).default(4),
  })
  .superRefine(checkRoles);

export type WorkerEnv = z.infer<typeof WorkerEnvSchema>;

/** Only the LLM settings, for tools that run without a database (the dry run). */
export function parseLlmEnv(source: NodeJS.ProcessEnv = process.env): LlmEnv {
  const result = LlmEnvSchema.safeParse(source);
  if (!result.success) {
    throw new Error(`Invalid LLM environment:\n${z.prettifyError(result.error)}`);
  }
  return result.data;
}

export function parseWorkerEnv(source: NodeJS.ProcessEnv = process.env): WorkerEnv {
  const result = WorkerEnvSchema.safeParse(source);
  if (!result.success) {
    throw new Error(`Invalid swarm-worker environment:\n${z.prettifyError(result.error)}`);
  }
  return result.data;
}

export const WORKER_ENV = Symbol('WORKER_ENV');
