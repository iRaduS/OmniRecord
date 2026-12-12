import { FanbaseFactsSchema, PersonaCardSchema, Uuid } from '@omnirecord/contracts';
import { z } from 'zod';

/**
 * `results.analyzer.ingestion.request`: the scraping job's outcome, in the `{ fanbase, personas }`
 * shape of the `personas.ready` webhook (docs/contracts/ingestion.md).
 *
 * PROVISIONAL: the analyzer branch defines `IngestionResultSchema` in contracts/ingestion.ts. Swap it
 * in `readIngestionResult` once merged; `IngestionOutcome` stays the handler's boundary.
 */
export const ProvisionalIngestionResultSchema = z.looseObject({
  jobId: Uuid.optional(),
  requestId: Uuid,
  status: z.enum(['ready', 'completed', 'failed']),
  fanbase: FanbaseFactsSchema.optional(),
  personas: z.array(PersonaCardSchema).optional(),
  error: z
    .object({
      code: z.string(),
      message: z.string(),
      retryable: z.boolean().optional(),
    })
    .nullish(),
});

export type IngestionOutcome =
  | {
      kind: 'ready';
      jobId: string | null;
      requestId: string;
      fanbase: z.infer<typeof FanbaseFactsSchema>;
      personas: z.infer<typeof PersonaCardSchema>[];
    }
  | {
      kind: 'failed';
      jobId: string | null;
      requestId: string;
      error: { code: string; message: string };
    };

export function readIngestionResult(body: unknown): IngestionOutcome {
  const r = ProvisionalIngestionResultSchema.parse(body);
  if (r.status !== 'failed' && r.fanbase && r.personas?.length) {
    return {
      kind: 'ready',
      jobId: r.jobId ?? null,
      requestId: r.requestId,
      fanbase: r.fanbase,
      personas: r.personas,
    };
  }
  return {
    kind: 'failed',
    jobId: r.jobId ?? null,
    requestId: r.requestId,
    error: r.error
      ? { code: r.error.code, message: r.error.message }
      : { code: 'empty_result', message: 'Ingestion finished without personas.' },
  };
}

/**
 * What a failed ingestion does to the event (docs/ARCHITECTURE.md §4). Pure.
 * - a set is already active (a re-run failed): keep it; the status goes back to that set's source
 * - no set, fallback allowed: use the bundled default set, status `fallback`
 * - otherwise: status `failed`, with the reason on the request
 */
export function decideIngestionFailure(input: {
  activeSource: 'ingestion' | 'fallback' | 'manual' | null;
  allowFallback: boolean;
}): { action: 'keep'; status: 'ready' | 'fallback' } | { action: 'fallback' } | { action: 'fail' } {
  if (input.activeSource)
    return { action: 'keep', status: input.activeSource === 'fallback' ? 'fallback' : 'ready' };
  if (input.allowFallback) return { action: 'fallback' };
  return { action: 'fail' };
}

/** Requests in these states are still in flight: the button stays disabled. */
export const INGESTION_IN_FLIGHT = ['queued', 'requested', 'running'] as const;
/** A request in flight longer than this may be started again. */
export const INGESTION_STUCK_AFTER_MS = 15 * 60_000;
