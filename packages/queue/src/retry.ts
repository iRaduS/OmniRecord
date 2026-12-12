import type { JobType } from '@omnirecord/contracts';
import { DEFAULT_MAX_ATTEMPTS, EXCHANGES, RETRY_DELAYS_MS, retryRoutingKey } from './topology';

export type RetryDecision =
  | { kind: 'retry'; exchange: string; routingKey: string; delayMs: number; nextAttempt: number }
  | { kind: 'dead'; exchange: string; routingKey: string };

/**
 * What to do after attempt `attempt` (1-based) of a job failed. Pure.
 * Retryable failures back off through the retry queues; after `maxAttempts`, or for
 * non-retryable failures, the message goes to the job type's dead-letter queue.
 */
export function decideRetry(
  type: JobType,
  attempt: number,
  options: { maxAttempts?: number; retryable?: boolean } = {},
): RetryDecision {
  const maxAttempts = options.maxAttempts ?? DEFAULT_MAX_ATTEMPTS;
  const retryable = options.retryable ?? true;
  if (!retryable || attempt >= maxAttempts) {
    return { kind: 'dead', exchange: EXCHANGES.dlx, routingKey: type };
  }
  const delayMs = RETRY_DELAYS_MS[Math.min(attempt - 1, RETRY_DELAYS_MS.length - 1)]!;
  return {
    kind: 'retry',
    exchange: EXCHANGES.retry,
    routingKey: retryRoutingKey(type, delayMs),
    delayMs,
    nextAttempt: attempt + 1,
  };
}

/** Throw this from a handler to skip retries (bad input, permanent failure). */
export class NonRetryableJobError extends Error {
  override readonly name = 'NonRetryableJobError';
}
