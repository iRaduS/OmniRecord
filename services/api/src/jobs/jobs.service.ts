import { Injectable, type OnApplicationBootstrap, type OnModuleDestroy } from '@nestjs/common';
import { type Job as JobDto, type JobType, JobTypeSchema } from '@omnirecord/contracts';
import type { Job, Prisma } from '@omnirecord/db';
import { InjectPinoLogger, PinoLogger } from 'nestjs-pino';
import { PrismaService } from '../prisma/prisma.service';
import { LiveService } from '../live/live.service';
import { QueueService } from '../queue/queue.service';
import { SWEEP_AFTER_MS, applyJobSignal, type JobSignal } from './lifecycle';

export interface JobSpec {
  type: JobType;
  orgId: string;
  refType: string;
  refId: string;
  correlationId: string;
  payload: Record<string, unknown>;
}

type Tx = Prisma.TransactionClient;

/** Hooks other modules register to react when a job row reaches a final state. */
export type JobFinalHook = (job: Job) => Promise<void>;

/**
 * Postgres is the source of truth (ADR-0007): a `jobs` row is written before its message is
 * published, and the message carries only `{ jobId, type, attempt, correlationId, payload }`.
 */
@Injectable()
export class JobsService implements OnApplicationBootstrap, OnModuleDestroy {
  private sweeper?: NodeJS.Timeout;
  private readonly failedHooks = new Map<string, JobFinalHook>();
  private readonly runningHooks = new Map<string, JobFinalHook>();
  private readonly doneHooks = new Map<string, JobFinalHook>();

  constructor(
    private readonly prisma: PrismaService,
    private readonly queue: QueueService,
    private readonly live: LiveService,
    @InjectPinoLogger(JobsService.name) private readonly logger: PinoLogger,
  ) {}

  /** Create the row inside the caller's transaction; publish with `publish()` after it commits. */
  create(tx: Tx, spec: JobSpec): Promise<Job> {
    return tx.job.create({
      data: {
        type: spec.type,
        orgId: spec.orgId,
        refType: spec.refType,
        refId: spec.refId,
        correlationId: spec.correlationId,
        payload: spec.payload as Prisma.InputJsonValue,
      },
    });
  }

  /**
   * Publish a committed row. A failure is logged, not thrown: the row stays queued without
   * `published_at` and the sweeper publishes it again.
   */
  async publish(job: Job): Promise<boolean> {
    try {
      await withTimeout(
        this.queue.client.publishJob({
          jobId: job.id,
          type: JobTypeSchema.parse(job.type),
          attempt: 1,
          correlationId: job.correlationId,
          payload: (job.payload ?? {}) as Record<string, unknown>,
        }),
        5000,
      );
      await this.prisma.job.update({ where: { id: job.id }, data: { publishedAt: new Date() } });
      this.live.emitForJob(job);
      return true;
    } catch (err) {
      this.logger.warn(
        { jobId: job.id, type: job.type, correlationId: job.correlationId, err: String(err) },
        'job publish failed; the sweeper will retry',
      );
      return false;
    }
  }

  async enqueue(spec: JobSpec): Promise<Job> {
    const job = await this.create(this.prisma, spec);
    await this.publish(job);
    return job;
  }

  onFailed(refType: string, hook: JobFinalHook): void {
    this.failedHooks.set(refType, hook);
  }

  onRunning(refType: string, hook: JobFinalHook): void {
    this.runningHooks.set(refType, hook);
  }

  onDone(refType: string, hook: JobFinalHook): void {
    this.doneHooks.set(refType, hook);
  }

  /** Apply a worker's lifecycle signal to the row. Idempotent: duplicates and stale ones are skipped. */
  async applySignal(jobId: string, signal: JobSignal, tries = 0): Promise<Job | null> {
    const row = await this.prisma.job.findUnique({ where: { id: jobId } });
    if (!row) {
      this.logger.warn({ jobId, kind: signal.kind }, 'signal for an unknown job, skipped');
      return null;
    }
    const t = applyJobSignal(row, signal, new Date());
    if (!t.apply) {
      this.logger.debug({ jobId, kind: signal.kind, reason: t.reason }, 'signal skipped');
      return row;
    }
    // Guard on the status we read, so two concurrent signals can't both apply.
    const won = await this.prisma.job.updateMany({
      where: { id: jobId, status: row.status, attempts: row.attempts },
      data: t.update,
    });
    if (won.count !== 1) {
      if (tries >= 3) throw new Error(`job ${jobId} kept changing under the signal`);
      return this.applySignal(jobId, signal, tries + 1);
    }
    const updated = await this.prisma.job.findUniqueOrThrow({ where: { id: jobId } });
    this.live.emitForJob(updated);
    this.logger.info(
      { jobId, type: row.type, correlationId: row.correlationId, status: updated.status },
      'job updated',
    );
    const hooks =
      updated.status === 'failed'
        ? this.failedHooks
        : updated.status === 'done'
          ? this.doneHooks
          : updated.status === 'running' && row.status === 'queued'
            ? this.runningHooks
            : undefined;
    const hook = row.refType ? hooks?.get(row.refType) : undefined;
    if (hook) await hook(updated);
    return updated;
  }

  /** Mark a job finished from a result message (the result is the proof of work). */
  async finish(
    jobId: string,
    outcome: { ok: true } | { ok: false; error: string },
    attempt?: number,
  ): Promise<void> {
    const row = await this.prisma.job.findUnique({ where: { id: jobId } });
    if (!row) return;
    const at = attempt ?? Math.max(row.attempts, 1);
    await this.applySignal(
      jobId,
      outcome.ok
        ? { kind: 'done', attempt: at }
        : { kind: 'failed', attempt: at, error: outcome.error, final: true },
    );
  }

  /** The row behind a job id (to recover a ref a result left out). */
  find(jobId: string): Promise<Job | null> {
    return this.prisma.job.findUnique({ where: { id: jobId } });
  }

  /** Republish queued rows whose message never reached RabbitMQ (a crash between commit and publish). */
  async sweep(now = new Date()): Promise<number> {
    const stale = await this.prisma.job.findMany({
      where: {
        status: 'queued',
        publishedAt: null,
        createdAt: { lte: new Date(now.getTime() - SWEEP_AFTER_MS) },
      },
      orderBy: { createdAt: 'asc' },
      take: 100,
    });
    let published = 0;
    for (const job of stale) if (await this.publish(job)) published++;
    if (published) this.logger.info({ published }, 'sweeper republished jobs');
    return published;
  }

  async listForCorrelation(orgId: string, correlationId: string): Promise<JobDto[]> {
    const rows = await this.prisma.job.findMany({
      where: { orgId, correlationId },
      orderBy: { createdAt: 'desc' },
      take: 200,
    });
    return rows.flatMap((j) => {
      const type = JobTypeSchema.safeParse(j.type);
      if (!type.success) return [];
      return [
        {
          id: j.id,
          type: type.data,
          status: j.status,
          attempts: j.attempts,
          lastError: j.lastError,
          refType: j.refType ?? '',
          refId: j.refId ?? '',
          createdAt: j.createdAt.toISOString(),
          finishedAt: j.finishedAt?.toISOString() ?? null,
        },
      ];
    });
  }

  onApplicationBootstrap(): void {
    if (process.env.OMNI_DISABLE_TIMERS === 'true') return;
    this.sweeper = setInterval(() => {
      this.sweep().catch((err: unknown) =>
        this.logger.error({ err: String(err) }, 'job sweeper failed'),
      );
    }, 60_000).unref();
  }

  onModuleDestroy(): void {
    if (this.sweeper) clearInterval(this.sweeper);
  }
}

function withTimeout<T>(p: Promise<T>, ms: number): Promise<T> {
  let timer: NodeJS.Timeout | undefined;
  return Promise.race([
    p,
    new Promise<never>((_, reject) => {
      timer = setTimeout(() => reject(new Error(`timed out after ${ms} ms`)), ms);
    }),
  ]).finally(() => clearTimeout(timer));
}
