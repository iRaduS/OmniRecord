import { z } from 'zod';

/** Version carried by every cross-team HTTP request (see docs/contracts/README.md). */
export const CONTRACT_VERSION = '0.1';

export const Uuid = z.uuid();

/** The one error shape used by every API and contract. */
export const ApiErrorSchema = z.object({
  error: z.object({
    code: z.string().regex(/^[a-z][a-z0-9_]*$/, 'snake_case code'),
    message: z.string(),
    retryable: z.boolean().default(false),
  }),
});
export type ApiError = z.infer<typeof ApiErrorSchema>;

/** Envelope shared by OmniMix and ingestion webhooks. `data` is narrowed per contract. */
export const webhookEnvelope = <T extends z.ZodRawShape>(shape: T) =>
  z.object({
    eventId: Uuid,
    occurredAt: z.iso.datetime({ offset: true }),
    ...shape,
  });
