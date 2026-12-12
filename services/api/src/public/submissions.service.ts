import { Injectable, type OnApplicationBootstrap, type OnModuleDestroy } from '@nestjs/common';
import {
  UPLOAD_LIMITS,
  type CreateSubmissionBody,
  type CreatedSubmission,
  type LinkInfo,
  type PresignedPut,
  type RetryClipBodySchema,
  type SubmissionStatus,
} from '@omnirecord/contracts';
import type { Clip, Job } from '@omnirecord/db';
import { randomUUID } from 'node:crypto';
import { InjectPinoLogger, PinoLogger } from 'nestjs-pino';
import type { z } from 'zod';
import { isBase62Token, randomSecret, safeEqual, sha256Hex } from '../common/crypto';
import { ApiError, conflict } from '../common/errors';
import { isUuid } from '../common/zod';
import { eventCorrelation } from '../jobs/lifecycle';
import { JobsService } from '../jobs/jobs.service';
import { PrismaService } from '../prisma/prisma.service';
import { storageKeys } from '../storage/keys';
import { LiveService } from '../live/live.service';
import { StorageService } from '../storage/storage.service';
import { SUBMISSION_TTL_MS, checkLinkOpen, checkUploadedObject, planExpiry } from './rules';

export interface FanMeta {
  ipHash: string;
  userAgent: string | null;
}

const linkGone = () =>
  new ApiError(404, 'link_not_found', 'This upload link doesn’t exist. Check the QR code again.');
const sessionGone = () =>
  new ApiError(404, 'not_found', 'This upload session expired. Add your clips again.');

/**
 * Public fan endpoints. The link token opens the event card and creates submissions; afterwards a
 * short-lived submission token (stored hashed) covers complete, retry and status. Names, emails and
 * IPs never reach a log line; IPs are stored only as salted hashes.
 */
@Injectable()
export class SubmissionsService implements OnApplicationBootstrap, OnModuleDestroy {
  private timer?: NodeJS.Timeout;

  constructor(
    private readonly prisma: PrismaService,
    private readonly storage: StorageService,
    private readonly jobs: JobsService,
    private readonly live: LiveService,
    @InjectPinoLogger(SubmissionsService.name) private readonly logger: PinoLogger,
  ) {}

  /** The link row behind a token, with the gate applied. */
  async openLink(token: string) {
    if (!isBase62Token(token)) throw linkGone();
    const link = await this.prisma.uploadLink.findUnique({
      where: { tokenHash: sha256Hex(token) },
      include: {
        event: { include: { artist: true } },
        _count: { select: { submissions: { where: { status: { not: 'expired' } } } } },
      },
    });
    if (!link) throw linkGone();
    const gate = checkLinkOpen(link, link._count.submissions, new Date());
    if (!gate.ok) throw new ApiError(gate.status, gate.code, gate.message, gate.retryable);
    return link;
  }

  async linkCard(token: string): Promise<LinkInfo> {
    const link = await this.openLink(token);
    const consent = await this.currentConsent();
    const e = link.event;
    return {
      event: {
        artist: e.artist.name,
        title: e.title,
        venue: e.venue ?? '',
        city: e.city ?? '',
        startsAt: (e.startsAt ?? e.createdAt).toISOString(),
        coverUrl: null,
      },
      consent: { version: consent.version, text: consent.text },
      limits: {
        maxClipSeconds: UPLOAD_LIMITS.maxClipSeconds,
        maxClipBytes: UPLOAD_LIMITS.maxClipBytes,
        maxClips: UPLOAD_LIMITS.maxClipsPerSubmission,
      },
    };
  }

  async create(
    token: string,
    body: CreateSubmissionBody,
    meta: FanMeta,
  ): Promise<CreatedSubmission> {
    const link = await this.openLink(token);
    const consent = await this.currentConsent();
    if (body.consent.version !== consent.version)
      throw conflict(
        'consent_outdated',
        'The consent text changed while you were here. Reload the page and read it again.',
      );
    if (!this.storage.configured)
      throw new ApiError(
        503,
        'storage_not_configured',
        'Uploads are not available right now.',
        true,
      );

    const submissionToken = randomSecret();
    const submissionId = randomUUID();
    const { orgId, eventId } = link;
    const clips = body.files.map((f) => {
      const id = randomUUID();
      return {
        id,
        orgId,
        eventId,
        submissionId,
        storageKey: storageKeys.clipOriginal(orgId, eventId, id, f.mime),
        filename: f.filename,
        mime: f.mime,
        sizeBytes: BigInt(f.sizeBytes),
      };
    });
    const uploads = await Promise.all(
      clips.map(async (c): Promise<PresignedPut> => {
        const put = await this.storage.presignPut(c.storageKey, c.mime);
        return { clipId: c.id, putUrl: put.url, headers: put.headers };
      }),
    );
    const now = new Date();
    await this.prisma.$transaction([
      this.prisma.submission.create({
        data: {
          id: submissionId,
          orgId,
          eventId,
          uploadLinkId: link.id,
          consentVersionId: consent.id,
          consentAcceptedAt: now,
          ipHash: meta.ipHash,
          userAgent: meta.userAgent?.slice(0, 300) ?? null,
          uploadTokenHash: sha256Hex(submissionToken),
          expiresAt: new Date(now.getTime() + SUBMISSION_TTL_MS),
          contributors: {
            create: body.contributors.map((c) => ({
              orgId,
              name: c.name,
              email: c.email,
              isPrimary: c.isPrimary,
            })),
          },
        },
      }),
      this.prisma.clip.createMany({ data: clips }),
    ]);
    this.logger.info(
      { eventId, submissionId, clips: clips.length, correlationId: eventCorrelation(eventId) },
      'submission created',
    );
    this.live.emit(orgId, eventId, ['clips', 'event']);
    return { submissionId, submissionToken, uploads };
  }

  /** Verifies each uploaded object (HEAD), then enqueues `media.probe`. Safe to call again. */
  async complete(
    id: string,
    token: string | undefined,
    clipIds: string[],
  ): Promise<SubmissionStatus> {
    const sub = await this.authorize(id, token);
    const wanted = new Set(clipIds);
    const pending = sub.clips.filter((c) => wanted.has(c.id) && c.status === 'pending_upload');
    const jobs: Job[] = [];
    for (const clip of pending) {
      const check = checkUploadedObject(
        await this.storage.head(clip.storageKey),
        Number(clip.sizeBytes),
        UPLOAD_LIMITS.maxClipBytes,
      );
      if (!check.ok && check.reason === 'upload_missing') continue; // the fan can still retry it
      if (!check.ok) {
        await this.storage.remove([clip.storageKey]);
        await this.prisma.clip.updateMany({
          where: { id: clip.id, status: 'pending_upload' },
          data: { status: 'rejected', rejectReason: check.reason },
        });
        continue;
      }
      const job = await this.prisma.$transaction(async (tx) => {
        const moved = await tx.clip.updateMany({
          where: { id: clip.id, status: 'pending_upload' },
          data: { status: 'probing' },
        });
        if (moved.count !== 1) return null;
        await tx.submission.updateMany({
          where: { id: sub.id, status: 'pending_upload' },
          data: { status: 'processing' },
        });
        return this.jobs.create(tx, {
          type: 'media.probe',
          orgId: sub.orgId,
          refType: 'clip',
          refId: clip.id,
          correlationId: eventCorrelation(sub.eventId),
          payload: {
            kind: 'clip',
            refId: clip.id,
            storageKey: clip.storageKey,
            thumbKey: storageKeys.clipThumb(sub.orgId, sub.eventId, clip.id),
            proxyKey: storageKeys.clipProxy(sub.orgId, sub.eventId, clip.id),
          },
        });
      });
      if (job) jobs.push(job);
    }
    for (const job of jobs) await this.jobs.publish(job);
    if (pending.length) {
      this.live.emit(
        sub.orgId,
        sub.eventId,
        ['clips', 'event'],
        jobs.length ? { kind: 'clips_received', count: jobs.length } : undefined,
      );
      this.live.emitSubmission(sub.id);
    }
    if (jobs.length)
      this.logger.info({ submissionId: sub.id, probes: jobs.length }, 'submission clips received');
    return this.status(id, token);
  }

  /** A new presigned PUT for one clip that didn't arrive; a different file may replace it. */
  async retry(
    id: string,
    token: string | undefined,
    clipId: string,
    body: z.output<typeof RetryClipBodySchema>,
  ): Promise<PresignedPut> {
    const sub = await this.authorize(id, token);
    const clip = sub.clips.find((c) => c.id === clipId);
    if (!clip) throw sessionGone();
    const reupload =
      clip.status === 'pending_upload' ||
      (clip.status === 'rejected' &&
        ['upload_missing', 'size_mismatch'].includes(clip.rejectReason ?? ''));
    if (!reupload)
      throw conflict('clip_received', 'We already have this clip. Nothing to send again.');
    const mime = body.mime ?? clip.mime;
    const key = storageKeys.clipOriginal(sub.orgId, sub.eventId, clip.id, mime);
    await this.prisma.clip.update({
      where: { id: clip.id },
      data: {
        status: 'pending_upload',
        rejectReason: null,
        storageKey: key,
        mime,
        filename: body.filename ?? clip.filename,
        sizeBytes: body.sizeBytes !== undefined ? BigInt(body.sizeBytes) : clip.sizeBytes,
      },
    });
    if (key !== clip.storageKey)
      await this.storage.remove([clip.storageKey]).catch(() => undefined);
    const put = await this.storage.presignPut(key, mime);
    this.live.emit(sub.orgId, sub.eventId, ['clips']);
    this.live.emitSubmission(sub.id);
    return { clipId: clip.id, putUrl: put.url, headers: put.headers };
  }

  async status(id: string, token: string | undefined): Promise<SubmissionStatus> {
    const sub = await this.authorize(id, token);
    return {
      clips: sub.clips.map((c) => ({
        clipId: c.id,
        status: c.status,
        rejectReason: (c.rejectReason as SubmissionStatus['clips'][number]['rejectReason']) ?? null,
        durationS: c.durationS,
      })),
    };
  }

  /** Cleanup job: submissions past `expires_at` lose the clips that never arrived. */
  async expire(now = new Date()): Promise<number> {
    const due = await this.prisma.submission.findMany({
      where: { status: { in: ['pending_upload', 'processing'] }, expiresAt: { lte: now } },
      include: { clips: { select: { id: true, status: true, storageKey: true } } },
      take: 100,
    });
    for (const sub of due) {
      const plan = planExpiry(sub.clips);
      const missing = sub.clips.filter((c) => plan.missingClipIds.includes(c.id));
      if (this.storage.configured && missing.length)
        await this.storage
          .remove(missing.map((c) => c.storageKey))
          .catch((err: unknown) =>
            this.logger.warn({ submissionId: sub.id, err: String(err) }, 'cleanup delete failed'),
          );
      await this.prisma.$transaction([
        this.prisma.clip.updateMany({
          where: { id: { in: plan.missingClipIds }, status: 'pending_upload' },
          data: { status: 'rejected', rejectReason: 'upload_missing' },
        }),
        this.prisma.submission.update({
          where: { id: sub.id },
          data: { status: plan.submissionStatus, expiresAt: null },
        }),
      ]);
    }
    if (due.length) this.logger.info({ submissions: due.length }, 'expired submissions cleaned up');
    return due.length;
  }

  onApplicationBootstrap(): void {
    if (process.env.OMNI_DISABLE_TIMERS === 'true') return;
    this.timer = setInterval(() => {
      this.expire().catch((err: unknown) =>
        this.logger.error({ err: String(err) }, 'submission cleanup failed'),
      );
    }, 5 * 60_000).unref();
  }

  onModuleDestroy(): void {
    if (this.timer) clearInterval(this.timer);
  }

  private async authorize(id: string, token: string | undefined) {
    if (!isUuid(id) || !token) throw sessionGone();
    const sub = await this.prisma.submission.findUnique({
      where: { id },
      include: { clips: { orderBy: { createdAt: 'asc' } } },
    });
    if (!sub?.uploadTokenHash || !safeEqual(sub.uploadTokenHash, sha256Hex(token)))
      throw sessionGone();
    if (sub.createdAt.getTime() + SUBMISSION_TTL_MS < Date.now() || sub.status === 'expired')
      throw new ApiError(
        410,
        'submission_expired',
        'This upload session expired. Add your clips again.',
      );
    return sub as typeof sub & { clips: Clip[] };
  }

  private async currentConsent() {
    const consent = await this.prisma.consentVersion.findFirst({ orderBy: { createdAt: 'desc' } });
    if (!consent)
      throw new ApiError(503, 'consent_missing', 'Uploads are not available right now.', true);
    return consent;
  }
}
