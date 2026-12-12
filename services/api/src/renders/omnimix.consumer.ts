import { Injectable, type OnApplicationBootstrap } from '@nestjs/common';
import type { JobEnvelope } from '@omnirecord/contracts';
import { DEFAULT_MAX_ATTEMPTS, NonRetryableJobError } from '@omnirecord/queue';
import { JobsService } from '../jobs/jobs.service';
import { QueueService } from '../queue/queue.service';
import { RendersService } from './renders.service';

/**
 * Consumes `omnimix.submit` (JOB_CONSUMERS: api). Failures retry through the queue's backoff; the
 * last one marks the job failed, and its hook fails the render with a Retry button.
 */
@Injectable()
export class OmniMixSubmitConsumer implements OnApplicationBootstrap {
  constructor(
    private readonly queue: QueueService,
    private readonly jobs: JobsService,
    private readonly renders: RendersService,
  ) {}

  onApplicationBootstrap(): void {
    if (process.env.OMNI_DISABLE_CONSUMERS === 'true') return;
    this.queue.client.consumeJobs('omnimix.submit', (envelope) => this.handle(envelope), {
      prefetch: 2,
    });
  }

  async handle({ jobId, attempt }: JobEnvelope): Promise<void> {
    const row = await this.jobs.find(jobId);
    if (!row || row.status === 'done' || !row.refId) return;
    await this.jobs.applySignal(jobId, { kind: 'running', attempt });
    try {
      await this.renders.submit(row.refId);
    } catch (err) {
      const final = err instanceof NonRetryableJobError || attempt >= DEFAULT_MAX_ATTEMPTS;
      const error = err instanceof Error ? err.message : String(err);
      await this.jobs.applySignal(jobId, { kind: 'failed', attempt, error, final });
      throw err;
    }
    await this.jobs.applySignal(jobId, { kind: 'done', attempt });
  }
}
