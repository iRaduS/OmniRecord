import { Injectable, type OnApplicationBootstrap } from '@nestjs/common';
import { CandidateAnalyzeResultSchema, Uuid } from '@omnirecord/contracts';
import { NonRetryableJobError, ORCHESTRATOR_QUEUE } from '@omnirecord/queue';
import { InjectPinoLogger, PinoLogger } from 'nestjs-pino';
import { z } from 'zod';
import { PersonasService } from '../personas/personas.service';
import { QueueService } from '../queue/queue.service';
import { readIngestionResult } from '../results/ingestion';
import { analyzerEnvelope, readProbeResult } from '../results/probe';
import { ProbeResultsService } from '../results/probe.service';
import { SwarmService } from '../swarm/swarm.service';
import { JobsService } from './jobs.service';

/**
 * Lifecycle signals from workers: routing key `job.<running|done|failed>.<type>`.
 * `final` defaults to true for failures (a worker that retries says `final: false`).
 */
export const JobSignalBodySchema = z.looseObject({
  jobId: Uuid,
  attempt: z.int().min(1).optional(),
  error: z.string().max(4000).optional(),
  final: z.boolean().optional(),
});

export const RESULT_KEYS = {
  probe: 'results.analyzer.media.probe',
  ingestion: 'results.analyzer.ingestion.request',
  candidate: 'results.analyzer.candidate.analyze',
} as const;

const CandidateAnalyzeMessageSchema = analyzerEnvelope(
  'candidate.analyze',
  CandidateAnalyzeResultSchema,
);
const readCandidateAnalysis = (body: unknown) => CandidateAnalyzeMessageSchema.parse(body);

const SIGNAL = /^job\.(running|done|failed)\.[a-z.]+$/;

/** Consumes `events.orchestrator`: moves job rows and applies analyzer results. Idempotent. */
@Injectable()
export class OrchestratorConsumer implements OnApplicationBootstrap {
  constructor(
    private readonly queue: QueueService,
    private readonly jobs: JobsService,
    private readonly probes: ProbeResultsService,
    private readonly personas: PersonasService,
    private readonly swarm: SwarmService,
    @InjectPinoLogger(OrchestratorConsumer.name) private readonly logger: PinoLogger,
  ) {}

  onApplicationBootstrap(): void {
    if (process.env.OMNI_DISABLE_CONSUMERS === 'true') return;
    this.queue.client.consumeQueue(
      ORCHESTRATOR_QUEUE,
      (body, meta) => this.dispatch(body, meta.routingKey),
      { prefetch: 8 },
    );
  }

  async dispatch(body: unknown, routingKey: string): Promise<void> {
    const signal = SIGNAL.exec(routingKey);
    if (signal) {
      const parsed = JobSignalBodySchema.safeParse(body);
      if (!parsed.success) throw new NonRetryableJobError(`invalid ${routingKey} body`);
      const kind = signal[1] as 'running' | 'done' | 'failed';
      await this.jobs.applySignal(parsed.data.jobId, {
        kind,
        attempt: parsed.data.attempt ?? 1,
        error: parsed.data.error,
        final: kind === 'failed' ? (parsed.data.final ?? true) : undefined,
      });
      return;
    }
    if (routingKey === RESULT_KEYS.probe) {
      await this.probes.apply(readOrReject(readProbeResult, body, routingKey));
      return;
    }
    if (routingKey === RESULT_KEYS.ingestion) {
      await this.personas.applyResult(readOrReject(readIngestionResult, body, routingKey));
      return;
    }
    if (routingKey === RESULT_KEYS.candidate) {
      await this.swarm.applyAnalysis(readOrReject(readCandidateAnalysis, body, routingKey));
      return;
    }
    this.logger.debug({ routingKey }, 'signal not handled here, acked');
  }
}

/** A result that doesn't parse will never parse: dead-letter it instead of retrying. */
function readOrReject<T>(read: (b: unknown) => T, body: unknown, routingKey: string): T {
  try {
    return read(body);
  } catch (err) {
    throw new NonRetryableJobError(`invalid ${routingKey} body: ${String(err).slice(0, 300)}`);
  }
}
