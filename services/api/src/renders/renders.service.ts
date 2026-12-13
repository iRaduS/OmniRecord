import {
  Inject,
  Injectable,
  type OnApplicationBootstrap,
  type OnModuleDestroy,
  type OnModuleInit,
} from '@nestjs/common';
import {
  OMNIMIX_CONTRACT_VERSION,
  OmniMixJobRequestSchema,
  type OmniMixWebhook,
  type RenderProgress,
} from '@omnirecord/contracts';
import { Prisma } from '@omnirecord/db';
import { NonRetryableJobError } from '@omnirecord/queue';
import { randomUUID } from 'node:crypto';
import { InjectPinoLogger, PinoLogger } from 'nestjs-pino';
import { ApiError, conflict, notFound } from '../common/errors';
import { describeIssues } from '../common/zod';
import { API_ENV, type ApiEnv } from '../config/env';
import { EventsService, readSwarmConfig } from '../events/events.service';
import { JobsService } from '../jobs/jobs.service';
import { eventCorrelation } from '../jobs/lifecycle';
import { LiveService } from '../live/live.service';
import { PrismaService } from '../prisma/prisma.service';
import { storageKeys } from '../storage/keys';
import { StorageService } from '../storage/storage.service';
import { SwarmService } from '../swarm/swarm.service';
import { OmniMixClient } from './omnimix.client';
import {
  GENERATE_FROM,
  IN_FLIGHT,
  candidateLetter,
  checkGenerate,
  decideRender,
  isFinal,
  renderSteps,
  signalFromWebhook,
  signalsFromStatus,
  timedOut,
  type OmniMixSignal,
  type RenderPatch,
} from './rules';

export const RENDER_REF = 'render_job';
const DAY_MS = 24 * 60 * 60 * 1000;

/**
 * Renders through OmniMix-1 (docs/contracts/omnimix.md): Generate snapshots the ready clips and
 * enqueues `omnimix.submit`; webhooks and a reconciliation poll move the render with `decideRender`.
 * The render id is the OmniMix `jobId`, so every submission of it is idempotent.
 */
@Injectable()
export class RendersService implements OnModuleInit, OnApplicationBootstrap, OnModuleDestroy {
  private poller?: NodeJS.Timeout;

  constructor(
    private readonly prisma: PrismaService,
    private readonly events: EventsService,
    private readonly storage: StorageService,
    private readonly jobs: JobsService,
    private readonly live: LiveService,
    private readonly omnimix: OmniMixClient,
    private readonly swarm: SwarmService,
    @Inject(API_ENV) private readonly env: ApiEnv,
    @InjectPinoLogger(RendersService.name) private readonly logger: PinoLogger,
  ) {}

  onModuleInit(): void {
    this.jobs.onFailed(RENDER_REF, (job) =>
      this.apply(job.refId!, {
        kind: 'failed',
        code: 'submit_failed',
        message: job.lastError ?? 'The render could not be sent to OmniMix-1.',
        retryable: true,
      }),
    );
  }

  onApplicationBootstrap(): void {
    if (process.env.OMNI_DISABLE_TIMERS === 'true') return;
    this.poller = setInterval(() => {
      this.reconcile().catch((err: unknown) =>
        this.logger.error({ err: String(err) }, 'render reconciliation failed'),
      );
    }, this.env.OMNIMIX_POLL_S * 1000).unref();
  }

  onModuleDestroy(): void {
    if (this.poller) clearInterval(this.poller);
  }

  async generate(orgId: string, eventId: string, userId: string): Promise<{ renderId: string }> {
    const event = await this.events.find(orgId, eventId);
    const [tracks, clips, latest] = await Promise.all([
      this.prisma.track.findMany({ where: { eventId, orgId } }),
      this.prisma.clip.findMany({
        where: { orgId, eventId, status: 'ready', excluded: false },
        select: { id: true },
      }),
      this.prisma.renderJob.findFirst({
        where: { orgId, eventId },
        orderBy: { createdAt: 'desc' },
      }),
    ]);
    const check = checkGenerate({
      eventStatus: event.status,
      trackStatuses: tracks.map((t) => t.status),
      readyClips: clips.length,
      minReadyClips: this.env.MIN_READY_CLIPS,
      latestRender: latest?.status ?? null,
    });
    if (!check.ok) throw new ApiError(check.status, check.code, check.message);

    const n = this.env.OMNIMIX_CANDIDATES;
    const renderId = randomUUID();
    const job = await this.prisma.$transaction(async (tx) => {
      const claimed = await tx.event.updateMany({
        where: { id: eventId, orgId, status: { in: GENERATE_FROM } },
        data: { status: 'rendering' },
      });
      if (claimed.count !== 1)
        throw conflict('render_in_progress', 'A render is already running for this event.');
      await tx.renderJob.create({
        data: {
          id: renderId,
          orgId,
          eventId,
          requestedCandidates: n,
          targetDurationS: Math.min(
            this.env.OMNIMIX_TARGET_DURATION_S,
            tracks.reduce((s, t) => s + (t.status === 'ready' ? (t.durationS ?? 0) : 0), 0),
          ),
          aspect: this.env.OMNIMIX_ASPECT,
          createdById: userId,
          clips: { create: clips.map((c) => ({ clipId: c.id })) },
          candidates: {
            create: Array.from({ length: n }, (_, index) => {
              const id = randomUUID();
              return {
                id,
                orgId,
                index,
                storageKey: storageKeys.candidateVideo(orgId, eventId, renderId, id),
                edlKey: storageKeys.candidateEdl(orgId, eventId, renderId, id),
              };
            }),
          },
        },
      });
      await tx.auditLog.create({
        data: {
          orgId,
          actorId: userId,
          action: 'render.requested',
          entity: 'render_job',
          entityId: renderId,
          data: { clips: clips.length, candidates: n },
        },
      });
      return this.jobs.create(tx, this.submitJob(orgId, eventId, renderId));
    });
    await this.jobs.publish(job);
    this.live.emit(orgId, eventId, ['event', 'renders', 'jobs']);
    return { renderId };
  }

  async retry(orgId: string, renderId: string, userId: string): Promise<RenderProgress> {
    const render = await this.prisma.renderJob.findFirst({ where: { id: renderId, orgId } });
    if (!render) throw notFound('This render');
    if (render.status !== 'failed' && render.status !== 'cancelled')
      throw conflict('render_not_failed', 'Only a failed render can be retried.');
    const job = await this.prisma.$transaction(async (tx) => {
      const reset = await tx.renderJob.updateMany({
        where: { id: renderId, status: render.status },
        data: {
          status: 'queued',
          progress: null,
          stage: null,
          error: Prisma.DbNull,
          submittedAt: null,
          completedAt: null,
        },
      });
      if (reset.count !== 1) throw conflict('render_changed', 'This render just changed. Reload.');
      await tx.candidate.updateMany({
        where: { renderJobId: renderId },
        data: { status: 'expected', durationS: null, width: null, height: null },
      });
      await tx.event.updateMany({
        where: { id: render.eventId, status: 'failed' },
        data: { status: 'rendering' },
      });
      await tx.auditLog.create({
        data: {
          orgId,
          actorId: userId,
          action: 'render.retried',
          entity: 'render_job',
          entityId: renderId,
        },
      });
      return this.jobs.create(tx, this.submitJob(orgId, render.eventId, renderId));
    });
    await this.jobs.publish(job);
    this.live.emit(orgId, render.eventId, ['event', 'renders', 'jobs']);
    return this.progress(orgId, renderId);
  }

  private submitJob(orgId: string, eventId: string, renderId: string) {
    return {
      type: 'omnimix.submit' as const,
      orgId,
      refType: RENDER_REF,
      refId: renderId,
      correlationId: eventCorrelation(eventId),
      payload: { renderJobId: renderId },
    };
  }

  async list(orgId: string, eventId: string) {
    await this.events.find(orgId, eventId);
    const rows = await this.prisma.renderJob.findMany({
      where: { orgId, eventId },
      orderBy: { createdAt: 'desc' },
      take: 50,
    });
    return {
      items: rows.map((r) => ({
        id: r.id,
        status: r.status,
        createdAt: r.createdAt.toISOString(),
        completedAt: r.completedAt?.toISOString() ?? null,
      })),
    };
  }

  async progress(orgId: string, renderId: string): Promise<RenderProgress> {
    const r = await this.prisma.renderJob.findFirst({
      where: { id: renderId, orgId },
      include: {
        candidates: { orderBy: { index: 'asc' } },
        event: { select: { swarmConfig: true } },
        _count: { select: { clips: true } },
      },
    });
    if (!r) throw notFound('This render');
    const personas = await this.prisma.persona.findMany({
      where: { orgId, enabled: true, personaSet: { eventId: r.eventId, active: true } },
      orderBy: [{ weight: 'desc' }, { key: 'asc' }],
    });
    const error = r.error as { code?: string; message?: string } | null;
    const swarm = await this.swarm.view({
      id: r.id,
      status: r.status,
      candidates: r.candidates,
      config: readSwarmConfig(r.event.swarmConfig),
    });
    return {
      id: r.id,
      eventId: r.eventId,
      status: r.status,
      createdAt: r.createdAt.toISOString(),
      completedAt: r.completedAt?.toISOString() ?? null,
      error: error ? { code: error.code ?? 'failed', message: error.message ?? 'Failed' } : null,
      steps: renderSteps({ ...r, error, clipCount: r._count.clips, swarmSteps: swarm.steps }),
      candidates: r.candidates.map((c) => ({
        id: c.id,
        letter: candidateLetter(c.index),
        status: c.status,
        durationS: c.durationS,
      })),
      personas: personas.map((p) => ({ key: p.key, name: p.name, weight: p.weight })),
      swarm: swarm.swarm,
    };
  }

  async candidateMedia(orgId: string, candidateId: string) {
    const c = await this.prisma.candidate.findFirst({ where: { id: candidateId, orgId } });
    if (!c || c.status === 'expected' || c.status === 'failed') throw notFound('This candidate');
    const video = await this.storage.presignGet(c.storageKey);
    return { url: video.url, thumbUrl: null, expiresAt: video.expiresAt.toISOString() };
  }

  /** The `omnimix.submit` job: presign inputs and outputs, then `POST /v1/jobs`. */
  async submit(renderId: string): Promise<void> {
    const r = await this.prisma.renderJob.findUnique({
      where: { id: renderId },
      include: {
        event: { include: { artist: true, tracks: { orderBy: { createdAt: 'asc' } } } },
        clips: { include: { clip: true } },
        candidates: { orderBy: { index: 'asc' } },
      },
    });
    if (!r) throw new NonRetryableJobError(`render ${renderId} does not exist`);
    if (r.status !== 'queued') return;
    const songs = r.event.tracks.filter((t) => t.status === 'ready' && t.durationS);
    if (!songs.length) throw new NonRetryableJobError('the event has no ready song');
    const omnimix = 'omnimix' as const;
    const clips = r.clips
      .map((x) => x.clip)
      .filter((c) => c.status === 'ready' && c.durationS && c.width && c.height);
    const parsed = OmniMixJobRequestSchema.safeParse({
      contractVersion: OMNIMIX_CONTRACT_VERSION,
      jobId: r.id,
      event: {
        id: r.event.id,
        artist: r.event.artist.name,
        title: r.event.title,
        ...(r.event.venue ? { venue: r.event.venue } : {}),
        ...(r.event.city ? { city: r.event.city } : {}),
        ...(r.event.startsAt ? { date: r.event.startsAt.toISOString().slice(0, 10) } : {}),
      },
      tracks: await Promise.all(
        songs.map(async (t) => ({
          trackId: t.id,
          url: (await this.storage.presignGet(t.storageKey, omnimix)).url,
          filename: t.filename,
          mime: t.mime,
          durationS: t.durationS,
          ...(t.sha256 ? { sha256: t.sha256 } : {}),
        })),
      ),
      clips: await Promise.all(
        clips.map(async (c) => ({
          clipId: c.id,
          url: (await this.storage.presignGet(c.storageKey, omnimix)).url,
          mime: c.mime,
          durationS: c.durationS,
          width: c.width,
          height: c.height,
          fps: c.fps ?? 30,
          rotation: c.rotation ?? 0,
          ...(c.sha256 ? { sha256: c.sha256 } : {}),
          submissionId: c.submissionId,
        })),
      ),
      output: {
        candidates: r.candidates.length,
        targetDurationS: r.targetDurationS,
        aspect: r.aspect,
        uploads: await Promise.all(
          r.candidates.map(async (c) => ({
            index: c.index,
            videoPutUrl: (await this.storage.presignPut(c.storageKey, 'video/mp4', omnimix)).url,
            edlPutUrl: (await this.storage.presignPut(c.edlKey, 'application/json', omnimix)).url,
          })),
        ),
      },
      ...(this.callbackUrl() ? { callbackUrl: this.callbackUrl() } : {}),
      urlsExpireAt: new Date(Date.now() + DAY_MS).toISOString(),
    });
    if (!parsed.success)
      throw new NonRetryableJobError(`invalid OmniMix request: ${describeIssues(parsed.error)}`);
    await this.omnimix.submit(parsed.data);
    await this.apply(renderId, { kind: 'submitted' });
    this.logger.info(
      {
        renderId,
        eventId: r.eventId,
        songs: songs.length,
        clips: clips.length,
        candidates: r.candidates.length,
      },
      'render submitted to OmniMix-1',
    );
  }

  private callbackUrl(): string | undefined {
    if (this.env.OMNIMIX_CALLBACK_URL) return this.env.OMNIMIX_CALLBACK_URL;
    return this.env.PUBLIC_API_URL
      ? `${this.env.PUBLIC_API_URL.replace(/\/+$/, '')}/v1/webhooks/omnimix`
      : undefined;
  }

  /** A verified webhook: stored once per event id, applied once. Unknown jobs are acknowledged. */
  async applyWebhook(w: OmniMixWebhook): Promise<void> {
    const key = { source: 'omnimix' as const, externalEventId: w.eventId };
    const seen = await this.prisma.webhookEvent.findUnique({
      where: { source_externalEventId: key },
    });
    if (seen?.processedAt) return;
    if (!seen)
      await this.prisma.webhookEvent
        .create({ data: { ...key, type: w.type, payload: w as Prisma.InputJsonValue } })
        .catch((err: unknown) => {
          if (!(err instanceof Prisma.PrismaClientKnownRequestError && err.code === 'P2002'))
            throw err;
        });
    await this.apply(w.jobId, signalFromWebhook(w));
    await this.prisma.webhookEvent.update({
      where: { source_externalEventId: key },
      data: { processedAt: new Date() },
    });
  }

  /** Move a render by one OmniMix signal (see `decideRender`). Safe to call twice. */
  async apply(renderId: string, signal: OmniMixSignal, tries = 0): Promise<void> {
    const r = await this.prisma.renderJob.findUnique({ where: { id: renderId } });
    if (!r) {
      this.logger.warn({ renderId, kind: signal.kind }, 'OmniMix signal for an unknown render');
      return;
    }
    const d = decideRender(r, signal);
    for (const c of d.received ?? []) await this.receive(r, c);
    const data = d.render ? toRenderData(d.render) : {};
    if (Object.keys(data).length) {
      const won = await this.prisma.renderJob.updateMany({
        where: { id: r.id, status: r.status },
        data,
      });
      if (won.count !== 1) {
        if (tries >= 3) throw new Error(`render ${renderId} kept changing under ${signal.kind}`);
        return this.apply(renderId, signal, tries + 1);
      }
    }
    if (d.closeExpected)
      await this.prisma.candidate.updateMany({
        where: { renderJobId: r.id, status: 'expected' },
        data: { status: 'failed' },
      });
    if (d.event)
      await this.prisma.event.updateMany({
        where: { id: r.eventId, status: 'rendering' },
        data: { status: d.event },
      });
    if (d.render?.status && d.render.status !== r.status)
      this.logger.info(
        { renderId, eventId: r.eventId, from: r.status, to: d.render.status },
        'render status changed',
      );
    this.live.emit(r.orgId, r.eventId, ['renders', ...(d.event ? (['event'] as const) : [])]);
    // The candidates are in: the Swarm scores them (docs/SWARM.md §1).
    if (d.event === 'scoring')
      await this.swarm
        .start(r.id, { mode: 'auto' })
        .catch((err: unknown) =>
          this.logger.error({ renderId, err: String(err) }, 'the Swarm could not start'),
        );
  }

  /** Mark a candidate received once its video is in the bucket (HEAD), never twice. */
  private async receive(
    r: { id: string; eventId: string },
    c: { index: number; durationS?: number; width?: number; height?: number },
  ): Promise<void> {
    const row = await this.prisma.candidate.findUnique({
      where: { renderJobId_index: { renderJobId: r.id, index: c.index } },
    });
    if (!row || row.status !== 'expected') return;
    const head = await this.storage.head(row.storageKey);
    if (!head?.sizeBytes) {
      this.logger.warn(
        { renderId: r.id, index: c.index },
        'OmniMix reported a candidate that is not in the bucket yet',
      );
      return;
    }
    await this.prisma.candidate.updateMany({
      where: { id: row.id, status: 'expected' },
      data: {
        status: 'received',
        durationS: c.durationS ?? row.durationS,
        width: c.width ?? row.width,
        height: c.height ?? row.height,
      },
    });
    this.logger.info({ renderId: r.id, candidateId: row.id, index: c.index }, 'candidate received');
  }

  /** Poll OmniMix for every in-flight render: missed webhooks, polling-only setups, timeouts. */
  async reconcile(now = new Date()): Promise<void> {
    const renders = await this.prisma.renderJob.findMany({
      where: { status: { in: IN_FLIGHT.filter((s) => s !== 'queued') } },
      orderBy: { createdAt: 'asc' },
      take: 50,
    });
    for (const r of renders) {
      if (timedOut(r.submittedAt ?? r.createdAt, now, this.env.OMNIMIX_TIMEOUT_MIN)) {
        await this.omnimix.cancel(r.id).catch(() => undefined);
        await this.apply(r.id, {
          kind: 'failed',
          code: 'timeout',
          message: `OmniMix-1 did not finish within ${this.env.OMNIMIX_TIMEOUT_MIN} minutes.`,
          retryable: true,
        });
        continue;
      }
      try {
        const status = await this.omnimix.status(r.id);
        const signals: OmniMixSignal[] = status
          ? signalsFromStatus(status)
          : [
              {
                kind: 'failed',
                code: 'omnimix_lost_job',
                message: 'OmniMix-1 no longer knows this render.',
                retryable: true,
              },
            ];
        for (const s of signals) {
          const current = await this.prisma.renderJob.findUnique({ where: { id: r.id } });
          if (!current || isFinal(current.status)) break;
          await this.apply(r.id, s);
        }
      } catch (err) {
        this.logger.warn({ renderId: r.id, err: String(err) }, 'OmniMix status poll failed');
      }
    }
  }
}

function toRenderData(p: RenderPatch): Prisma.RenderJobUpdateManyMutationInput {
  return {
    ...(p.status ? { status: p.status } : {}),
    ...(p.progress !== undefined ? { progress: p.progress } : {}),
    ...(p.stage ? { stage: p.stage } : {}),
    ...(p.modelVersion ? { modelVersion: p.modelVersion } : {}),
    ...(p.error ? { error: p.error } : {}),
    ...(p.submitted ? { submittedAt: new Date() } : {}),
    ...(p.completed ? { completedAt: new Date() } : {}),
  };
}
