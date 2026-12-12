import { z } from 'zod';
import { CONTRACT_VERSION, Uuid, webhookEnvelope } from './common';
import { FanbaseFactsSchema, PersonaCardSchema } from './persona';

/**
 * Ingestion contract v0.1 (docs/contracts/ingestion.md). For the POC the request travels as the
 * analyzer's `ingestion.request` job and the answer comes back as an IngestionResult on RabbitMQ
 * (ADR-0008). The HTTP request + webhook shapes below stay for a future external service.
 */

export const IngestionRequestSchema = z.object({
  contractVersion: z.literal(CONTRACT_VERSION),
  requestId: Uuid,
  event: z.object({
    id: Uuid,
    title: z.string(),
    date: z.string().optional(),
    city: z.string().optional(),
  }),
  artist: z.object({
    name: z.string(),
    /** Each value is a handle (`artist`, `@artist`, a Spotify artist id) or a full profile URL. */
    handles: z
      .object({
        instagram: z.string(),
        tiktok: z.string(),
        youtube: z.string(),
        spotify: z.string(),
      })
      .partial(),
  }),
  personaCount: z.int().min(1).max(12),
  language: z.string().min(2),
  callbackUrl: z.url().optional(),
});
export type IngestionRequest = z.infer<typeof IngestionRequestSchema>;

/** What ingestion delivers: the fan-base facts plus one card per segment. */
export const PersonaSetSchema = z.object({
  fanbase: FanbaseFactsSchema,
  personas: z.array(PersonaCardSchema).min(1),
});
export type PersonaSet = z.infer<typeof PersonaSetSchema>;

const ingestionEvent = <T extends string, D extends z.ZodTypeAny>(type: T, data: D) =>
  webhookEnvelope({ type: z.literal(type), requestId: Uuid, data });

export const IngestionWebhookSchema = z.discriminatedUnion('type', [
  ingestionEvent('request.started', z.object({})),
  ingestionEvent('personas.ready', PersonaSetSchema),
  ingestionEvent(
    'request.failed',
    z.object({ code: z.string(), message: z.string(), retryable: z.boolean() }),
  ),
]);
export type IngestionWebhook = z.infer<typeof IngestionWebhookSchema>;

/**
 * Outcome of an `ingestion.request` job, published as `results.analyzer.ingestion.request`:
 * - `ready`: the same `{ fanbase, personas }` as `personas.ready`, plus where it came from
 *   (`source`: `stub` or `scrapers`) and the S3 keys of the raw scraped data under
 *   `ingestion/{requestId}/`. Persona keys are unique; at most 12 personas.
 * - `failed`: `{ code, message, retryable }` as in `request.failed`. `retryable` tells the
 *   organizer whether pressing the button again may help.
 */
export const IngestionResultSchema = z.discriminatedUnion('status', [
  PersonaSetSchema.extend({
    status: z.literal('ready'),
    requestId: Uuid,
    source: z.string().min(1),
    rawKeys: z.array(z.string().min(1)),
    personas: PersonaSetSchema.shape.personas.max(12),
  }).refine((r) => new Set(r.personas.map((p) => p.key)).size === r.personas.length, {
    message: 'persona keys must be unique',
    path: ['personas'],
  }),
  z.object({
    status: z.literal('failed'),
    requestId: Uuid.optional(),
    code: z.string().regex(/^[a-z][a-z0-9_]*$/, 'snake_case code'),
    message: z.string(),
    retryable: z.boolean(),
  }),
]);
export type IngestionResult = z.infer<typeof IngestionResultSchema>;
