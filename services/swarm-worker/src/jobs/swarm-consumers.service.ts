import {
  Inject,
  Injectable,
  type OnApplicationBootstrap,
  type OnModuleDestroy,
} from '@nestjs/common';
import {
  SwarmAggregatePayloadSchema,
  SwarmCandidatePayloadSchema,
  SwarmEvaluatePayloadSchema,
  type JobEnvelope,
  type JobType,
} from '@omnirecord/contracts';
import { DEFAULT_MAX_ATTEMPTS, NonRetryableJobError, QueueClient } from '@omnirecord/queue';
import { InjectPinoLogger, PinoLogger } from 'nestjs-pino';
import { WORKER_ENV, type WorkerEnv } from '../config/env';
import { LLM_ROLES, LlmRegistry } from '../llm/registry';
import { toJobError } from './job-errors';
import { SwarmJobs } from './swarm-jobs.service';

export const SWARM_JOB_TYPES = [
  'swarm.perceive',
  'swarm.editor',
  'swarm.evaluate',
  'swarm.aggregate',
] as const satisfies readonly JobType[];

/**
 * Registers one consumer per swarm job type and reports each job's lifecycle to the API's
 * orchestrator (`job.running|done|failed.<type>` on omnirecord.events), which moves the job rows
 * and decides the next stage. Failures go through the queue's retry policy; a failed agent run
 * (invalid output twice, a refusal) dead-letters at once (jobs/job-errors.ts).
 */
@Injectable()
export class SwarmConsumersService implements OnApplicationBootstrap, OnModuleDestroy {
  private readonly queue: QueueClient;

  constructor(
    @Inject(WORKER_ENV) private readonly env: WorkerEnv,
    private readonly llm: LlmRegistry,
    private readonly jobs: SwarmJobs,
    @InjectPinoLogger(SwarmConsumersService.name) private readonly logger: PinoLogger,
  ) {
    this.queue = new QueueClient(env.RABBITMQ_URL, logger);
  }

  onApplicationBootstrap(): void {
    // Resolving every role now makes a broken LLM config fail at startup, not on the first job.
    for (const role of LLM_ROLES) {
      const { target } = this.llm.role(role);
      this.logger.info({ role, backendId: target.backendId, model: target.model }, 'llm role');
    }
    for (const type of SWARM_JOB_TYPES) {
      this.queue.consumeJobs(type, (envelope) => this.run(envelope), {
        prefetch: this.env.WORKER_PREFETCH,
      });
    }
    this.logger.info({ types: SWARM_JOB_TYPES }, 'swarm consumers registered');
  }

  /** One delivery: signal running, do the work, signal done or failed (final when no retry follows). */
  async run(envelope: JobEnvelope): Promise<void> {
    const { jobId, attempt, type } = envelope;
    const final = attempt >= DEFAULT_MAX_ATTEMPTS;
    await this.signal('running', type, { jobId, attempt });
    try {
      await this.dispatch(envelope, final);
    } catch (err) {
      const error = toJobError(err);
      await this.signal('failed', type, {
        jobId,
        attempt,
        error: error.message.slice(0, 2000),
        final: final || error instanceof NonRetryableJobError,
      });
      throw error;
    }
    await this.signal('done', type, { jobId, attempt });
  }

  private async dispatch(envelope: JobEnvelope, final: boolean): Promise<void> {
    const payload = (schema: {
      safeParse: (v: unknown) => { success: boolean; data?: unknown };
    }) => {
      const parsed = schema.safeParse(envelope.payload);
      if (!parsed.success) throw new NonRetryableJobError(`invalid ${envelope.type} payload`);
      return parsed.data;
    };
    switch (envelope.type) {
      case 'swarm.perceive': {
        const { candidateId } = payload(SwarmCandidatePayloadSchema) as { candidateId: string };
        return this.jobs.perceive(candidateId, final);
      }
      case 'swarm.editor': {
        const { candidateId } = payload(SwarmCandidatePayloadSchema) as { candidateId: string };
        return this.jobs.editor(candidateId);
      }
      case 'swarm.evaluate': {
        const { evaluationId } = payload(SwarmEvaluatePayloadSchema) as { evaluationId: string };
        return this.jobs.evaluate(evaluationId, envelope.attempt, final);
      }
      case 'swarm.aggregate': {
        const { renderJobId } = payload(SwarmAggregatePayloadSchema) as { renderJobId: string };
        return this.jobs.aggregate(renderJobId);
      }
      default:
        throw new NonRetryableJobError(`the swarm worker does not handle ${envelope.type}`);
    }
  }

  private async signal(kind: 'running' | 'done' | 'failed', type: JobType, body: object) {
    try {
      await this.queue.publishEvent(`job.${kind}.${type}`, body);
    } catch (err) {
      // The job row lags behind; the work itself is stored, and the next signal catches up.
      this.logger.warn({ kind, type, err: String(err) }, 'job signal not published');
    }
  }

  async onModuleDestroy(): Promise<void> {
    await this.queue.close();
  }
}
