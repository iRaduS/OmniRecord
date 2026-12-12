import { FanbaseFactsSchema, PersonaCardSchema, Uuid } from '@omnirecord/contracts';
import { z } from 'zod';
import { analyzerEnvelope } from './probe';

/**
 * `results.analyzer.ingestion.request`: the scraping job's outcome, in the `{ fanbase, personas }`
 * shape of the `personas.ready` webhook (docs/contracts/ingestion.md).
 *
 * MIRROR: copies `IngestionResultSchema` from the analyzer branch (contracts/ingestion.ts). After
 * the merge, import it instead; `readIngestionResult` stays the handler's boundary.
 */
const IngestionResultMirror = z.discriminatedUnion('status', [
  z.object({
    status: z.literal('ready'),
    requestId: Uuid,
    source: z.string().min(1),
    rawKeys: z.array(z.string().min(1)),
    fanbase: FanbaseFactsSchema,
    personas: z.array(PersonaCardSchema).min(1).max(12),
  }),
  z.object({
    status: z.literal('failed'),
    requestId: Uuid.optional(),
    code: z.string().min(1),
    message: z.string(),
    retryable: z.boolean(),
  }),
]);

export const IngestionResultMessageSchema = analyzerEnvelope(
  'ingestion.request',
  IngestionResultMirror,
);

export type IngestionOutcome =
  | {
      kind: 'ready';
      jobId: string;
      attempt: number;
      requestId: string;
      fanbase: z.infer<typeof FanbaseFactsSchema>;
      personas: z.infer<typeof PersonaCardSchema>[];
    }
  | {
      kind: 'failed';
      jobId: string;
      attempt: number;
      /** Absent when the job failed before it read its payload: use the job row's ref. */
      requestId: string | null;
      error: { code: string; message: string; retryable: boolean };
    };

export function readIngestionResult(body: unknown): IngestionOutcome {
  const m = IngestionResultMessageSchema.parse(body);
  const r = m.result;
  if (r.status === 'ready')
    return {
      kind: 'ready',
      jobId: m.jobId,
      attempt: m.attempt,
      requestId: r.requestId,
      fanbase: r.fanbase,
      personas: r.personas,
    };
  return {
    kind: 'failed',
    jobId: m.jobId,
    attempt: m.attempt,
    requestId: r.requestId ?? null,
    error: { code: r.code, message: r.message, retryable: r.retryable },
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
