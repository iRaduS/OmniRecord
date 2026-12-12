import { NonRetryableJobError } from '@omnirecord/queue';
import { AgentFailedError } from '../agents/errors';

/**
 * What a swarm handler throws to the queue: a failed agent run dead-letters at once with
 * its reason; anything else (timeouts, 429, 5xx, a crash) goes through the retry queues.
 */
export function toJobError(error: unknown): Error {
  if (error instanceof AgentFailedError) return new NonRetryableJobError(error.message);
  return error instanceof Error ? error : new Error(String(error));
}
