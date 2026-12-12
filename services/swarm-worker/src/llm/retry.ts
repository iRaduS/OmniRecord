import { LlmError } from './types';

export interface RetryOptions {
  /** Extra attempts after the first one. */
  retries: number;
  baseDelayMs?: number;
  maxDelayMs?: number;
  sleep?: (ms: number) => Promise<void>;
  random?: () => number;
}

export const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

/**
 * Exponential backoff with full jitter: before retry n (1-based) wait a random time up to
 * min(maxDelay, base · 2^(n−1)), or the backend's Retry-After when it sent one (capped).
 */
export function backoffDelayMs(
  retry: number,
  options: Pick<RetryOptions, 'baseDelayMs' | 'maxDelayMs' | 'random'>,
  retryAfterMs?: number,
): number {
  const base = options.baseDelayMs ?? 500;
  const max = options.maxDelayMs ?? 8000;
  if (retryAfterMs != null) return Math.min(retryAfterMs, max);
  return Math.round((options.random ?? Math.random)() * Math.min(max, base * 2 ** (retry - 1)));
}

/** Retries only LlmErrors marked retryable; anything else is thrown at once. */
export async function withRetry<T>(
  task: (attempt: number) => Promise<T>,
  options: RetryOptions,
): Promise<T> {
  const wait = options.sleep ?? sleep;
  for (let attempt = 1; ; attempt++) {
    try {
      return await task(attempt);
    } catch (error) {
      const retryable = error instanceof LlmError && error.retryable;
      if (!retryable || attempt > options.retries) throw error;
      await wait(backoffDelayMs(attempt, options, error.retryAfterMs));
    }
  }
}
