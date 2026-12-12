import { config } from 'dotenv';
import { resolve } from 'node:path';
import { z } from 'zod';

/** Loads .env from the service folder, then the repo root (no-op in containers). */
export function loadDotenv(): void {
  config({ path: resolve(process.cwd(), '.env') });
  config({ path: resolve(process.cwd(), '../../.env') });
}

const blankToUndefined = (value: unknown) => (value === '' ? undefined : value);
const optionalUrl = z.preprocess(blankToUndefined, z.url().optional());
const optionalString = z.preprocess(blankToUndefined, z.string().min(1).optional());
const secret = z.string().min(16, 'too short to be a secret');
const csv = z.string().transform((value) =>
  value
    .split(',')
    .map((item) => item.trim())
    .filter(Boolean),
);

export const ApiEnvSchema = z.object({
  NODE_ENV: z.enum(['development', 'test', 'production']).default('development'),
  LOG_LEVEL: z.enum(['fatal', 'error', 'warn', 'info', 'debug', 'trace']).default('info'),
  API_PORT: z.coerce.number().int().positive().default(3000),

  DATABASE_URL: z.string().regex(/^postgres(ql)?:\/\//, 'must be a postgres:// URL'),
  RABBITMQ_URL: z.string().regex(/^amqps?:\/\//, 'must be an amqp:// URL'),

  JWT_SECRET: z.string().min(32),
  ALLOW_SIGNUP: z.stringbool().default(false),
  APP_ORIGINS: csv,
  PUBLIC_API_URL: optionalUrl,
  PUBLIC_UPLOAD_URL: z.url(),
  /** Where the admin app lives; invite links point at `<PUBLIC_ADMIN_URL>/invite/<token>`. */
  PUBLIC_ADMIN_URL: z.url().default('http://localhost:5174'),
  LINK_TOKEN_KEY: z
    .string()
    .refine(
      (value) => Buffer.from(value, 'base64url').length === 32,
      'must be 32 bytes (base64url)',
    ),
  IP_HASH_SALT: secret,
  MIN_READY_CLIPS: z.coerce.number().int().min(1).default(20),

  S3_ENDPOINT: optionalUrl,
  S3_PUBLIC_ENDPOINT: optionalUrl,
  S3_REGION: z.string().default('us-east-1'),
  S3_BUCKET: z.string().default('omnirecord-media'),
  S3_FORCE_PATH_STYLE: z.stringbool().default(true),
  S3_ACCESS_KEY_ID: optionalString,
  S3_SECRET_ACCESS_KEY: optionalString,

  OMNIMIX_URL: z.url(),
  OMNIMIX_API_KEY: secret,
  OMNIMIX_WEBHOOK_SECRET: secret,
  /** S3 as OmniMix reaches it (e.g. its end of the SSH tunnel). URLs presigned for OmniMix sign this host. */
  OMNIMIX_S3_ENDPOINT: optionalUrl,
  /** Webhook URL as OmniMix reaches it. Unset: `<PUBLIC_API_URL>/v1/webhooks/omnimix`, or polling only. */
  OMNIMIX_CALLBACK_URL: optionalUrl,
  OMNIMIX_CANDIDATES: z.coerce.number().int().min(1).max(20).default(3),
  OMNIMIX_TARGET_DURATION_S: z.coerce.number().positive().default(180),
  OMNIMIX_ASPECT: z.enum(['9:16', '16:9', '1:1']).default('16:9'),
  /** How often in-flight renders are reconciled with `GET /v1/jobs/{id}`. */
  OMNIMIX_POLL_S: z.coerce.number().int().min(5).default(30),
  /** A render still unfinished this long after submission fails (retryable). */
  OMNIMIX_TIMEOUT_MIN: z.coerce.number().int().min(1).default(180),
  INGESTION_URL: z.url(),
  INGESTION_API_KEY: secret,
  INGESTION_WEBHOOK_SECRET: secret,
});

export type ApiEnv = z.infer<typeof ApiEnvSchema>;

export function parseApiEnv(source: NodeJS.ProcessEnv = process.env): ApiEnv {
  const result = ApiEnvSchema.safeParse(source);
  if (!result.success) {
    throw new Error(`Invalid API environment:\n${z.prettifyError(result.error)}`);
  }
  return result.data;
}

export const API_ENV = Symbol('API_ENV');
