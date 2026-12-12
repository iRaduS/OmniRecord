import { JobEnvelopeSchema, type JobEnvelope, type JobType } from '@omnirecord/contracts';
import amqp, { type AmqpConnectionManager, type ChannelWrapper } from 'amqp-connection-manager';
import type { ConfirmChannel, ConsumeMessage } from 'amqplib';
import { NonRetryableJobError, decideRetry } from './retry';
import { DEFAULT_MAX_ATTEMPTS, EXCHANGES, assertTopology, deadQueue, jobQueue } from './topology';

export interface QueueLogger {
  info(obj: object, msg?: string): void;
  warn(obj: object, msg?: string): void;
  error(obj: object, msg?: string): void;
}

const silentLogger: QueueLogger = { info() {}, warn() {}, error() {} };

export type JobHandler = (envelope: JobEnvelope) => Promise<void>;

/** Handler for a plain queue: the parsed JSON body and its original routing key. */
export type SignalHandler = (
  body: unknown,
  meta: { routingKey: string; attempt: number },
) => Promise<void>;

const ROUTING_KEY_HEADER = 'x-omni-routing-key';
const ATTEMPT_HEADER = 'x-omni-attempt';

export interface ConsumeOptions {
  /** Max messages in flight for this consumer (= concurrency). */
  prefetch: number;
  maxAttempts?: number;
}

/**
 * One connection per process, reconnecting automatically. A publishing channel asserts the
 * topology on every (re)connect; each consumer gets its own channel with its own prefetch.
 */
export class QueueClient {
  private readonly connection: AmqpConnectionManager;
  private readonly publisher: ChannelWrapper;
  private readonly consumers: ChannelWrapper[] = [];

  constructor(
    url: string,
    private readonly logger: QueueLogger = silentLogger,
  ) {
    this.connection = amqp.connect([url], { heartbeatIntervalInSeconds: 15 });
    this.connection.on('connect', () => this.logger.info({}, 'rabbitmq connected'));
    this.connection.on('disconnect', ({ err }) =>
      this.logger.warn({ err: err?.message }, 'rabbitmq disconnected'),
    );
    this.publisher = this.connection.createChannel({
      json: true,
      setup: (channel: ConfirmChannel) => assertTopology(channel),
    });
  }

  isConnected(): boolean {
    return this.connection.isConnected();
  }

  /** Resolves once the topology has been asserted at least once. */
  async ready(timeoutMs = 10_000): Promise<void> {
    let timer: NodeJS.Timeout | undefined;
    const timeout = new Promise<never>((_, reject) => {
      timer = setTimeout(
        () => reject(new Error(`rabbitmq not ready after ${timeoutMs} ms`)),
        timeoutMs,
      );
    });
    try {
      await Promise.race([this.publisher.waitForConnect(), timeout]);
    } finally {
      clearTimeout(timer);
    }
  }

  /** Publish a job. Call only after the job row is committed (docs/decisions/0007). */
  async publishJob(envelope: JobEnvelope): Promise<void> {
    const parsed = JobEnvelopeSchema.parse(envelope);
    await this.publisher.publish(EXCHANGES.jobs, parsed.type, parsed, {
      persistent: true,
      contentType: 'application/json',
      messageId: parsed.jobId,
    });
  }

  /** Publish an orchestrator signal on the events exchange (routing key job.done.<type> etc.). */
  async publishEvent(routingKey: string, body: object): Promise<void> {
    await this.publisher.publish(EXCHANGES.events, routingKey, body, {
      persistent: true,
      contentType: 'application/json',
    });
  }

  /** Consume one job type. Handler errors retry with backoff, then dead-letter. */
  consumeJobs(type: JobType, handler: JobHandler, options: ConsumeOptions): ChannelWrapper {
    const queue = jobQueue(type);
    const wrapper = this.connection.createChannel({
      json: false,
      setup: async (channel: ConfirmChannel) => {
        await assertTopology(channel);
        await channel.prefetch(options.prefetch);
        await channel.consume(queue, (msg) => {
          if (msg) void this.handle(channel, type, msg, handler, options);
        });
      },
    });
    this.consumers.push(wrapper);
    return wrapper;
  }

  private async handle(
    channel: ConfirmChannel,
    type: JobType,
    msg: ConsumeMessage,
    handler: JobHandler,
    options: ConsumeOptions,
  ): Promise<void> {
    let envelope: JobEnvelope;
    try {
      envelope = JobEnvelopeSchema.parse(JSON.parse(msg.content.toString('utf8')));
    } catch (err) {
      this.logger.error({ queue: jobQueue(type), err: String(err) }, 'invalid job envelope');
      channel.publish(EXCHANGES.dlx, type, msg.content, { persistent: true });
      channel.ack(msg);
      return;
    }

    try {
      await handler(envelope);
      channel.ack(msg);
    } catch (err) {
      const decision = decideRetry(type, envelope.attempt, {
        maxAttempts: options.maxAttempts,
        retryable: !(err instanceof NonRetryableJobError),
      });
      const log = { jobId: envelope.jobId, type, attempt: envelope.attempt, err: String(err) };
      if (decision.kind === 'retry') {
        this.logger.warn({ ...log, delayMs: decision.delayMs }, 'job failed, retrying');
        const next = { ...envelope, attempt: decision.nextAttempt };
        channel.publish(decision.exchange, decision.routingKey, Buffer.from(JSON.stringify(next)), {
          persistent: true,
          contentType: 'application/json',
          messageId: envelope.jobId,
        });
      } else {
        this.logger.error({ ...log, dlq: deadQueue(type) }, 'job dead-lettered');
        channel.publish(decision.exchange, decision.routingKey, msg.content, { persistent: true });
      }
      channel.ack(msg);
    }
  }

  /**
   * Consume a plain queue (the orchestrator's `events.orchestrator`): JSON bodies with any routing
   * key. A failing handler is retried in place with a short backoff; after `maxAttempts` the message
   * goes to `<queue>.dlq` through the dead-letter exchange, so nothing is dropped silently.
   */
  consumeQueue(
    queue: string,
    handler: SignalHandler,
    options: { prefetch: number; maxAttempts?: number; backoffMs?: number },
  ): ChannelWrapper {
    const maxAttempts = options.maxAttempts ?? DEFAULT_MAX_ATTEMPTS;
    const backoffMs = options.backoffMs ?? 2000;
    const wrapper = this.connection.createChannel({
      json: false,
      setup: async (channel: ConfirmChannel) => {
        await assertTopology(channel);
        await channel.prefetch(options.prefetch);
        await channel.consume(queue, (msg) => {
          if (msg) void this.handleSignal(channel, queue, msg, handler, maxAttempts, backoffMs);
        });
      },
    });
    this.consumers.push(wrapper);
    return wrapper;
  }

  private async handleSignal(
    channel: ConfirmChannel,
    queue: string,
    msg: ConsumeMessage,
    handler: SignalHandler,
    maxAttempts: number,
    backoffMs: number,
  ): Promise<void> {
    const headers = msg.properties.headers ?? {};
    const routingKey = String(headers[ROUTING_KEY_HEADER] ?? msg.fields.routingKey);
    const attempt = Number(headers[ATTEMPT_HEADER] ?? 1);
    let body: unknown;
    try {
      body = JSON.parse(msg.content.toString('utf8'));
    } catch (err) {
      this.logger.error({ queue, routingKey, err: String(err) }, 'invalid signal body');
      channel.publish(EXCHANGES.dlx, queue, msg.content, { persistent: true, headers });
      channel.ack(msg);
      return;
    }
    try {
      await handler(body, { routingKey, attempt });
      channel.ack(msg);
    } catch (err) {
      const log = { queue, routingKey, attempt, err: String(err) };
      if (attempt < maxAttempts && !(err instanceof NonRetryableJobError)) {
        this.logger.warn(log, 'signal failed, retrying');
        await new Promise((r) => setTimeout(r, backoffMs * attempt));
        channel.sendToQueue(queue, msg.content, {
          persistent: true,
          contentType: 'application/json',
          headers: { ...headers, [ROUTING_KEY_HEADER]: routingKey, [ATTEMPT_HEADER]: attempt + 1 },
        });
      } else {
        this.logger.error({ ...log, dlq: `${queue}.dlq` }, 'signal dead-lettered');
        channel.publish(EXCHANGES.dlx, queue, msg.content, {
          persistent: true,
          headers: { ...headers, [ROUTING_KEY_HEADER]: routingKey },
        });
      }
      channel.ack(msg);
    }
  }

  async close(): Promise<void> {
    await Promise.all(this.consumers.map((c) => c.close()));
    await this.publisher.close();
    await this.connection.close();
  }
}
