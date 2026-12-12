/**
 * Job-row lifecycle (docs/ARCHITECTURE.md §7). Pure: given the row and a signal from a worker, what
 * changes. Every signal can arrive twice or late; the rules make applying it idempotent.
 *
 *   queued → running → done
 *                    ↘ failed (final: retries exhausted or non-retryable)
 *   running + non-final failure stays running with last_error set, waiting for the retry.
 */
export type JobStatus = 'queued' | 'running' | 'done' | 'failed';

export interface JobRowState {
  status: JobStatus;
  attempts: number;
  startedAt: Date | null;
}

export interface JobSignal {
  kind: 'running' | 'done' | 'failed';
  /** 1-based attempt that sent the signal. */
  attempt: number;
  error?: string;
  /** For failures: no retry will follow (dead-lettered or non-retryable). */
  final?: boolean;
}

export interface JobUpdate {
  status: JobStatus;
  attempts: number;
  startedAt?: Date;
  finishedAt?: Date;
  lastError?: string;
}

export type JobTransition =
  { apply: true; update: JobUpdate } | { apply: false; reason: 'already_done' | 'stale' };

export function applyJobSignal(row: JobRowState, signal: JobSignal, now: Date): JobTransition {
  if (row.status === 'done') return { apply: false, reason: 'already_done' };
  const attempts = Math.max(row.attempts, signal.attempt);
  const startedAt = row.startedAt ?? now;

  // Work that finished counts whichever attempt reports it.
  if (signal.kind === 'done')
    return { apply: true, update: { status: 'done', attempts, startedAt, finishedAt: now } };

  // Older attempts can't move a row that a newer attempt already touched.
  if (signal.attempt < row.attempts) return { apply: false, reason: 'stale' };

  if (signal.kind === 'running') {
    if (row.status === 'failed' && signal.attempt <= row.attempts)
      return { apply: false, reason: 'stale' };
    if (row.status === 'running' && signal.attempt === row.attempts)
      return { apply: false, reason: 'stale' };
    return { apply: true, update: { status: 'running', attempts, startedAt } };
  }

  const lastError = (signal.error ?? 'failed without a message').slice(0, 2000);
  if (signal.final)
    return {
      apply: true,
      update: { status: 'failed', attempts, startedAt, finishedAt: now, lastError },
    };
  return { apply: true, update: { status: 'running', attempts, startedAt, lastError } };
}

/** A queued row whose message never reached RabbitMQ after this long is republished. */
export const SWEEP_AFTER_MS = 2 * 60_000;

export function needsRepublish(
  row: { status: JobStatus; publishedAt: Date | null; createdAt: Date },
  now: Date,
): boolean {
  return (
    row.status === 'queued' &&
    row.publishedAt === null &&
    row.createdAt.getTime() <= now.getTime() - SWEEP_AFTER_MS
  );
}

/** Correlation id shared by every job of one event (the Jobs tab filters on it). */
export const eventCorrelation = (eventId: string) => `event:${eventId}`;

/** The event id inside an `event:<id>` correlation id, or null for anything else. */
export const parseEventCorrelation = (correlationId: string): string | null =>
  correlationId.startsWith('event:') && correlationId.length > 6 ? correlationId.slice(6) : null;
