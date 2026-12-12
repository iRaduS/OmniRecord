import { z } from 'zod';
import { CONTRACT_VERSION, Uuid, webhookEnvelope } from './common';
import { FanbaseFactsSchema, PersonaCardSchema } from './persona';

/** Ingestion contract v0.1 (docs/contracts/ingestion.md). */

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

const ingestionEvent = <T extends string, D extends z.ZodTypeAny>(type: T, data: D) =>
  webhookEnvelope({ type: z.literal(type), requestId: Uuid, data });

export const IngestionWebhookSchema = z.discriminatedUnion('type', [
  ingestionEvent('request.started', z.object({})),
  ingestionEvent(
    'personas.ready',
    z.object({ fanbase: FanbaseFactsSchema, personas: z.array(PersonaCardSchema).min(1) }),
  ),
  ingestionEvent(
    'request.failed',
    z.object({ code: z.string(), message: z.string(), retryable: z.boolean() }),
  ),
]);
export type IngestionWebhook = z.infer<typeof IngestionWebhookSchema>;
