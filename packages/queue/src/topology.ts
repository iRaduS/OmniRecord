import { JOB_TYPES, type JobType } from '@omnirecord/contracts';

/**
 * RabbitMQ topology (docs/ARCHITECTURE.md §7). The Python analyzer mirrors these names in
 * services/analyzer/src/analyzer/topology.py: change both together.
 */
export const EXCHANGES = {
  jobs: 'omnirecord.jobs',
  retry: 'omnirecord.retry',
  dlx: 'omnirecord.dlx',
  events: 'omnirecord.events',
} as const;

/** Backoff for failed attempts 1, 2, 3+ (the last delay repeats until maxAttempts). */
export const RETRY_DELAYS_MS = [10_000, 60_000, 300_000] as const;
export const DEFAULT_MAX_ATTEMPTS = 5;

export const ORCHESTRATOR_QUEUE = 'events.orchestrator';

export const jobQueue = (type: JobType) => `jobs.${type}`;
export const deadQueue = (type: JobType) => `jobs.${type}.dlq`;
export const retryQueue = (type: JobType, delayMs: number) => `retry.${type}.${delayMs / 1000}s`;
export const retryRoutingKey = (type: JobType, delayMs: number) => `${type}.${delayMs}`;

export interface QueueDeclaration {
  queue: string;
  exchange: string;
  routingKey: string;
  arguments?: Record<string, unknown>;
}

/** Every queue and binding, as data, so it can be asserted, tested and exported. */
export function topologyDeclarations(types: readonly JobType[] = JOB_TYPES): QueueDeclaration[] {
  const declarations: QueueDeclaration[] = [];
  for (const type of types) {
    declarations.push({ queue: jobQueue(type), exchange: EXCHANGES.jobs, routingKey: type });
    for (const delayMs of RETRY_DELAYS_MS) {
      declarations.push({
        queue: retryQueue(type, delayMs),
        exchange: EXCHANGES.retry,
        routingKey: retryRoutingKey(type, delayMs),
        arguments: {
          'x-message-ttl': delayMs,
          'x-dead-letter-exchange': EXCHANGES.jobs,
          'x-dead-letter-routing-key': type,
        },
      });
    }
    declarations.push({ queue: deadQueue(type), exchange: EXCHANGES.dlx, routingKey: type });
  }
  declarations.push({ queue: ORCHESTRATOR_QUEUE, exchange: EXCHANGES.events, routingKey: 'job.#' });
  declarations.push({
    queue: ORCHESTRATOR_QUEUE,
    exchange: EXCHANGES.events,
    routingKey: 'results.#',
  });
  // Signals the orchestrator gave up on (QueueClient.consumeQueue) wait here for a person.
  declarations.push({
    queue: `${ORCHESTRATOR_QUEUE}.dlq`,
    exchange: EXCHANGES.dlx,
    routingKey: ORCHESTRATOR_QUEUE,
  });
  return declarations;
}

/** Minimal channel surface needed to assert the topology (amqplib's Channel satisfies it). */
export interface TopologyChannel {
  assertExchange(name: string, type: string, options: { durable: boolean }): Promise<unknown>;
  assertQueue(
    name: string,
    options: { durable: boolean; arguments?: Record<string, unknown> },
  ): Promise<unknown>;
  bindQueue(queue: string, exchange: string, pattern: string): Promise<unknown>;
}

export async function assertTopology(channel: TopologyChannel): Promise<void> {
  await channel.assertExchange(EXCHANGES.jobs, 'direct', { durable: true });
  await channel.assertExchange(EXCHANGES.retry, 'direct', { durable: true });
  await channel.assertExchange(EXCHANGES.dlx, 'direct', { durable: true });
  await channel.assertExchange(EXCHANGES.events, 'topic', { durable: true });
  for (const d of topologyDeclarations()) {
    await channel.assertQueue(d.queue, { durable: true, arguments: d.arguments });
    await channel.bindQueue(d.queue, d.exchange, d.routingKey);
  }
}
