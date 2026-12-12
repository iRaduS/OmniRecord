import { InvalidOutputError } from '../llm/structured';
import { LlmError, type LlmResult } from '../llm/types';

/**
 * An agent run that must not be retried: the model answered twice without valid output, or
 * the backend refused the request for good. The job dead-letters with `reason`.
 */
export class AgentFailedError extends Error {
  override readonly name = 'AgentFailedError';
  readonly retryable = false;

  constructor(
    readonly agent: string,
    readonly reason: string,
    readonly calls: LlmResult[] = [],
  ) {
    super(`${agent}: ${reason}`);
  }
}

/**
 * Sort a failure into "try the job again later" (rethrown as is: timeouts, 429, 5xx) or
 * "this run is over" (AgentFailedError).
 */
export function classifyAgentError(agent: string, error: unknown): never {
  if (error instanceof InvalidOutputError) {
    throw new AgentFailedError(agent, error.message, error.calls);
  }
  if (error instanceof LlmError && !error.retryable) {
    throw new AgentFailedError(agent, `backend ${error.backendId} refused: ${error.message}`);
  }
  throw error;
}
