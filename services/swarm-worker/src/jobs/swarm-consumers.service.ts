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

export const SWARM_JOB_TYPES = [
  'swarm.perceive',
  'swarm.editor',
  'swarm.evaluate',
  'swarm.aggregate',
] as const satisfies readonly JobType[];

/**
 * Registers one consumer per swarm job type. Handlers land with M4 (docs/ROADMAP.md);
 * until then a job dead-letters immediately instead of retrying, so it is visible in the DLQ.
 */
@Injectable()
export class SwarmConsumersService implements OnApplicationBootstrap, OnModuleDestroy {
  private readonly queue: QueueClient;

  constructor(
    @Inject(WORKER_ENV) private readonly env: WorkerEnv,
    @InjectPinoLogger(SwarmConsumersService.name) private readonly logger: PinoLogger,
  ) {
    this.queue = new QueueClient(env.RABBITMQ_URL, logger);
  }

  onApplicationBootstrap(): void {
    for (const type of SWARM_JOB_TYPES) {
      this.queue.consumeJobs(type, (envelope) => this.notImplemented(envelope), {
        prefetch: this.env.WORKER_PREFETCH,
      });
    }
    this.logger.info({ types: SWARM_JOB_TYPES }, 'swarm consumers registered');
  }

  private async notImplemented(envelope: JobEnvelope): Promise<void> {
    throw new NonRetryableJobError(`handler for ${envelope.type} is not implemented yet (M4)`);
  }

  async onModuleDestroy(): Promise<void> {
    await this.queue.close();
  }
}
