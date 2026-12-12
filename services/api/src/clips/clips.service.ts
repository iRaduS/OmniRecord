import { Injectable } from '@nestjs/common';
import type { Clip, ClipListQuerySchema } from '@omnirecord/contracts';
import type { Prisma } from '@omnirecord/db';
import type { z } from 'zod';
import { notFound } from '../common/errors';
import { EventsService } from '../events/events.service';
import { LiveService } from '../live/live.service';
import { PrismaService } from '../prisma/prisma.service';
import { StorageService } from '../storage/storage.service';

const clipInclude = {
  submission: {
    select: {
      source: true,
      contributors: { select: { name: true, isPrimary: true } },
      uploadedBy: { select: { displayName: true } },
    },
  },
} satisfies Prisma.ClipInclude;
type ClipRow = Prisma.ClipGetPayload<{ include: typeof clipInclude }>;

export function initials(name: string): string {
  const parts = name.trim().split(/\s+/).filter(Boolean);
  const letters = parts.length > 1 ? [parts[0]![0], parts[parts.length - 1]![0]] : [parts[0]?.[0]];
  return letters.filter(Boolean).join('').toUpperCase() || '?';
}

/**
 * Staff view of the event's clips: from fans, or added by an org member. Contributor details only
 * reach members of the owning org.
 */
@Injectable()
export class ClipsService {
  constructor(
    private readonly prisma: PrismaService,
    private readonly events: EventsService,
    private readonly storage: StorageService,
    private readonly live: LiveService,
  ) {}

  async list(orgId: string, eventId: string, q: z.output<typeof ClipListQuerySchema>) {
    await this.events.find(orgId, eventId);
    const where: Prisma.ClipWhereInput = {
      orgId,
      eventId,
      // Clips a fan never finished sending aren't "sent"; ask for them explicitly.
      status: q.status ?? { not: 'pending_upload' },
      ...(q.excluded ? { excluded: q.excluded === 'true' } : {}),
    };
    const [rows, total, order] = await Promise.all([
      this.prisma.clip.findMany({
        where,
        include: clipInclude,
        orderBy: [{ createdAt: 'asc' }, { id: 'asc' }],
        take: q.limit + 1,
        ...(q.cursor ? { cursor: { id: q.cursor }, skip: 1 } : {}),
      }),
      this.prisma.clip.count({ where }),
      // A clip's number is its position in the whole event, whatever the filter.
      this.prisma.clip.findMany({
        where: { orgId, eventId },
        select: { id: true },
        orderBy: [{ createdAt: 'asc' }, { id: 'asc' }],
      }),
    ]);
    const index = new Map(order.map((c, i) => [c.id, i + 1]));
    const page = rows.slice(0, q.limit);
    return {
      items: await Promise.all(page.map((c) => this.toDto(c, index.get(c.id) ?? 0))),
      total,
      nextCursor: rows.length > q.limit ? page[page.length - 1]!.id : null,
    };
  }

  async media(orgId: string, clipId: string) {
    const clip = await this.prisma.clip.findFirst({ where: { id: clipId, orgId } });
    if (!clip) throw notFound('This clip');
    if (clip.status === 'pending_upload' || clip.status === 'rejected') throw notFound('This clip');
    const video = await this.storage.presignGet(clip.proxyKey ?? clip.storageKey);
    const thumb = clip.thumbKey ? await this.storage.presignGet(clip.thumbKey) : null;
    return {
      url: video.url,
      thumbUrl: thumb?.url ?? null,
      expiresAt: video.expiresAt.toISOString(),
    };
  }

  async setExcluded(orgId: string, clipId: string, userId: string, excluded: boolean) {
    const clip = await this.prisma.clip.findFirst({ where: { id: clipId, orgId } });
    if (!clip) throw notFound('This clip');
    const [updated] = await this.prisma.$transaction([
      this.prisma.clip.update({
        where: { id: clip.id },
        data: { excluded, excludedById: excluded ? userId : null },
        include: clipInclude,
      }),
      this.prisma.auditLog.create({
        data: {
          orgId,
          actorId: userId,
          action: excluded ? 'clip.excluded' : 'clip.included',
          entity: 'clip',
          entityId: clip.id,
        },
      }),
    ]);
    const position = await this.prisma.clip.count({
      where: {
        orgId,
        eventId: clip.eventId,
        OR: [
          { createdAt: { lt: clip.createdAt } },
          { createdAt: clip.createdAt, id: { lte: clip.id } },
        ],
      },
    });
    this.live.emit(orgId, clip.eventId, ['clips', 'event']);
    return this.toDto(updated, position);
  }

  private async toDto(c: ClipRow, index: number): Promise<Clip> {
    const people = [...c.submission.contributors].sort(
      (a, b) => Number(b.isPrimary) - Number(a.isPrimary),
    );
    return {
      id: c.id,
      index,
      filename: c.filename,
      durationS: c.durationS,
      status: c.status,
      rejectReason: c.rejectReason,
      excluded: c.excluded,
      contributorInitials: people.map((p) => initials(p.name)),
      thumbUrl:
        c.thumbKey && c.status === 'ready' ? (await this.storage.presignGet(c.thumbKey)).url : null,
      createdAt: c.createdAt.toISOString(),
      source: c.submission.source,
      addedBy: c.submission.uploadedBy?.displayName ?? null,
    };
  }
}
