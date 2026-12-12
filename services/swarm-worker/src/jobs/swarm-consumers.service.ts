import {
  Inject,
  Injectable,
  type OnApplicationBootstrap,
  type OnModuleDestroy,
} from '@nestjs/common';
import type { JobEnvelope, JobType } from '@omnirecord/contracts';
import { NonRetryableJobError, QueueClient } from '@omnirecord/queue';
import { InjectPinoLogger, PinoLogger } from 'nestjs-pino';
import { WORKER_ENV, type WorkerEnv } from '../config/env';
import { LLM_ROLES, LlmRegistry } from '../llm/registry';

export const SWARM_JOB_TYPES = [
  'swarm.perceive',
  'swarm.editor',
  'swarm.evaluate',
  'swarm.aggregate',
] as const satisfies readonly JobType[];

/**
 * Registers one consumer per swarm job type. The swarm's logic is in place (personas/evaluate,
 * editor/editor, aggregate/aggregate, swarm/pipeline for the in-memory version); the handlers
 * still need the database wiring that loads a job's rows and writes evaluations and
 * candidate_scores. Until then a job dead-letters immediately instead of retrying, so it is
 * visible in the DLQ. Handlers will map failures with toJobError (jobs/job-errors.ts).
 */
@Injectable()
export class SwarmConsumersService implements OnApplicationBootstrap, OnModuleDestroy {
  private readonly queue: QueueClient;

  constructor(
    @Inject(WORKER_ENV) private readonly env: WorkerEnv,
    private readonly llm: LlmRegistry,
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
      this.queue.consumeJobs(type, (envelope) => this.notImplemented(envelope), {
        prefetch: this.env.WORKER_PREFETCH,
      });
    }
    this.logger.info({ types: SWARM_JOB_TYPES }, 'swarm consumers registered');
  }

  private async notImplemented(envelope: JobEnvelope): Promise<void> {
    throw new NonRetryableJobError(
      `handler for ${envelope.type} is not wired to the database yet (M4)`,
    );
  }

  async onModuleDestroy(): Promise<void> {
    await this.queue.close();
  }
}
