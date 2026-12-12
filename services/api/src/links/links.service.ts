import { Inject, Injectable } from '@nestjs/common';
import type { CreateLinkBodySchema, UploadLink } from '@omnirecord/contracts';
import type { UploadLink as UploadLinkRow } from '@omnirecord/db';
import type { z } from 'zod';
import { API_ENV, type ApiEnv } from '../config/env';
import { base62Token, decryptSecret, encryptSecret, sha256Hex } from '../common/crypto';
import { conflict, notFound, unprocessable } from '../common/errors';
import { EventsService } from '../events/events.service';
import { LiveService } from '../live/live.service';
import { PrismaService } from '../prisma/prisma.service';

export type LinkAction = 'pause' | 'resume' | 'revoke';

/** Pure: the status a link moves to, or why it can't. */
export function nextLinkStatus(
  current: 'active' | 'paused' | 'revoked',
  action: LinkAction,
): { ok: true; status: 'active' | 'paused' | 'revoked' } | { ok: false; message: string } {
  if (current === 'revoked')
    return { ok: false, message: 'This link was revoked. Create a new one instead.' };
  if (action === 'revoke') return { ok: true, status: 'revoked' };
  if (action === 'pause') return { ok: true, status: 'paused' };
  return { ok: true, status: 'active' };
}

/**
 * Upload links: a 22-character random token, stored as its SHA-256 for lookup and AES-GCM encrypted
 * so members can show the QR again. One live link per event: a new link revokes the previous one.
 */
@Injectable()
export class LinksService {
  private readonly key: Buffer;

  constructor(
    private readonly prisma: PrismaService,
    private readonly events: EventsService,
    private readonly live: LiveService,
    @Inject(API_ENV) private readonly env: ApiEnv,
  ) {
    this.key = Buffer.from(env.LINK_TOKEN_KEY, 'base64url');
  }

  async list(orgId: string, eventId: string): Promise<UploadLink[]> {
    await this.events.find(orgId, eventId);
    const rows = await this.prisma.uploadLink.findMany({
      where: { orgId, eventId },
      orderBy: { createdAt: 'desc' },
      include: { _count: { select: { submissions: { where: { status: { not: 'expired' } } } } } },
    });
    return rows.map((r) => this.toDto(r, r._count.submissions));
  }

  async get(orgId: string, eventId: string, linkId: string): Promise<UploadLink> {
    const row = await this.prisma.uploadLink.findFirst({
      where: { id: linkId, orgId, eventId },
      include: { _count: { select: { submissions: { where: { status: { not: 'expired' } } } } } },
    });
    if (!row) throw notFound('This link');
    return this.toDto(row, row._count.submissions);
  }

  async create(
    orgId: string,
    eventId: string,
    userId: string,
    body: z.output<typeof CreateLinkBodySchema>,
  ): Promise<UploadLink> {
    const event = await this.events.find(orgId, eventId);
    const track = await this.prisma.track.findUnique({ where: { eventId } });
    // The song must be in storage (HEAD-verified); probing may still be running.
    if (!track || track.status === 'pending_upload' || track.status === 'rejected')
      throw unprocessable(
        'track_required',
        'Upload the song first. The link opens once the song is in.',
      );
    const token = base62Token(22);
    const row = await this.prisma.$transaction(async (tx) => {
      await tx.uploadLink.updateMany({
        where: { eventId, status: { not: 'revoked' } },
        data: { status: 'revoked' },
      });
      const link = await tx.uploadLink.create({
        data: {
          orgId,
          eventId,
          tokenHash: sha256Hex(token),
          tokenEnc: encryptSecret(this.key, token),
          tokenPrefix: token.slice(0, 4),
          opensAt: body.opensAt ? new Date(body.opensAt) : null,
          closesAt: body.closesAt ? new Date(body.closesAt) : null,
          maxSubmissions: body.maxSubmissions ?? null,
          createdById: userId,
        },
      });
      if (event.status === 'draft')
        await tx.event.update({ where: { id: eventId }, data: { status: 'collecting' } });
      await tx.auditLog.create({
        data: {
          orgId,
          actorId: userId,
          action: 'link.created',
          entity: 'upload_link',
          entityId: link.id,
        },
      });
      return link;
    });
    this.live.emit(orgId, eventId, ['links', 'event']);
    return this.toDto(row, 0);
  }

  async act(
    orgId: string,
    eventId: string,
    linkId: string,
    userId: string,
    action: LinkAction,
  ): Promise<UploadLink> {
    const row = await this.prisma.uploadLink.findFirst({ where: { id: linkId, orgId, eventId } });
    if (!row) throw notFound('This link');
    const next = nextLinkStatus(row.status, action);
    if (!next.ok) throw conflict('link_revoked', next.message);
    if (next.status !== row.status) {
      await this.prisma.$transaction([
        this.prisma.uploadLink.update({ where: { id: row.id }, data: { status: next.status } }),
        this.prisma.auditLog.create({
          data: {
            orgId,
            actorId: userId,
            action: `link.${action}`,
            entity: 'upload_link',
            entityId: row.id,
          },
        }),
      ]);
    }
    this.live.emit(orgId, eventId, ['links', 'event']);
    return this.get(orgId, eventId, linkId);
  }

  urlFor(row: Pick<UploadLinkRow, 'tokenEnc'>): string {
    const token = decryptSecret(this.key, row.tokenEnc);
    return `${this.env.PUBLIC_UPLOAD_URL.replace(/\/+$/, '')}/u/${token}`;
  }

  private toDto(row: UploadLinkRow, submissions: number): UploadLink {
    return {
      id: row.id,
      url: this.urlFor(row),
      status: row.status,
      opensAt: row.opensAt?.toISOString() ?? null,
      closesAt: row.closesAt?.toISOString() ?? null,
      maxSubmissions: row.maxSubmissions,
      submissions,
      createdAt: row.createdAt.toISOString(),
    };
  }
}
