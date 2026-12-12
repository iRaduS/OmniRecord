import { Injectable } from '@nestjs/common';
import { TRACK_UPLOAD_LIMITS, type StartTrackUploadBody } from '@omnirecord/contracts';
import { randomUUID } from 'node:crypto';
import { conflict, notFound } from '../common/errors';
import { EventsService } from '../events/events.service';
import { eventCorrelation } from '../jobs/lifecycle';
import { JobsService } from '../jobs/jobs.service';
import { LiveService } from '../live/live.service';
import { PrismaService } from '../prisma/prisma.service';
import { checkUploadedObject } from '../public/rules';
import { takesPlace, toTrack } from './tracks';
import { storageKeys } from '../storage/keys';
import { StorageService } from '../storage/storage.service';

const BUSY = ['rendering', 'scoring'];
/** The event's songs: presigned PUT, then HEAD-verified, then `media.probe`. Bytes never pass here. */
@Injectable()
export class TrackService {
  constructor(
    private readonly prisma: PrismaService,
    private readonly events: EventsService,
    private readonly storage: StorageService,
    private readonly jobs: JobsService,
    private readonly live: LiveService,
  ) {}

  async start(orgId: string, eventId: string, body: StartTrackUploadBody) {
    const event = await this.events.find(orgId, eventId);
    if (BUSY.includes(event.status))
      throw conflict('event_busy', 'Songs can’t change while a render is running.');
    const trackId = randomUUID();
    const key = storageKeys.track(orgId, eventId, trackId, body.mime);
    const put = await this.storage.presignPut(key, body.mime);
    await this.prisma.$transaction(async (tx) => {
      await tx.$executeRaw`SELECT 1 FROM events WHERE id = ${eventId}::uuid FOR UPDATE`;
      const now = new Date();
      const tracks = await tx.track.findMany({
        where: { eventId, orgId },
        select: { status: true, createdAt: true },
      });
      if (tracks.filter((t) => takesPlace(t, now)).length >= TRACK_UPLOAD_LIMITS.maxTracks)
        throw conflict(
          'too_many_tracks',
          `An event takes up to ${TRACK_UPLOAD_LIMITS.maxTracks} songs. Remove one to add another.`,
        );
      await tx.track.create({
        data: {
          id: trackId,
          orgId,
          eventId,
          storageKey: key,
          filename: body.filename,
          mime: body.mime,
          sizeBytes: BigInt(body.sizeBytes),
        },
      });
    });
    return { trackId, putUrl: put.url, headers: put.headers };
  }

  async complete(orgId: string, eventId: string, trackId: string) {
    await this.events.find(orgId, eventId);
    const track = await this.prisma.track.findFirst({ where: { id: trackId, eventId, orgId } });
    if (!track) throw notFound('This song');
    if (track.status !== 'pending_upload' && track.status !== 'uploaded') return toTrack(track);

    const check = checkUploadedObject(
      await this.storage.head(track.storageKey),
      Number(track.sizeBytes),
      TRACK_UPLOAD_LIMITS.maxBytes,
    );
    if (!check.ok && check.reason === 'upload_missing')
      throw conflict('upload_missing', 'The song hasn’t arrived in storage yet. Upload it again.');
    if (!check.ok) {
      await this.storage.remove([track.storageKey]);
      const rejected = await this.prisma.track.update({
        where: { id: track.id },
        data: { status: 'rejected', rejectReason: check.reason },
      });
      this.live.emit(orgId, eventId, ['event']);
      return toTrack(rejected);
    }

    const job = await this.prisma.$transaction(async (tx) => {
      await tx.track.update({ where: { id: track.id }, data: { status: 'probing' } });
      return this.jobs.create(tx, {
        type: 'media.probe',
        orgId,
        refType: 'track',
        refId: track.id,
        correlationId: eventCorrelation(eventId),
        payload: { kind: 'track', refId: track.id, storageKey: track.storageKey },
      });
    });
    await this.jobs.publish(job);
    this.live.emit(orgId, eventId, ['event']);
    return toTrack({ ...track, status: 'probing' });
  }

  async remove(orgId: string, eventId: string, trackId: string): Promise<void> {
    const event = await this.events.find(orgId, eventId);
    if (BUSY.includes(event.status))
      throw conflict('event_busy', 'Songs can’t change while a render is running.');
    const track = await this.prisma.track.findFirst({ where: { id: trackId, eventId, orgId } });
    if (!track) throw notFound('This song');
    await this.prisma.track.delete({ where: { id: track.id } });
    const base = track.storageKey.replace(/\.[^./]+$/, '');
    await this.storage
      .remove([track.storageKey, `${base}.thumb.jpg`, `${base}.normalized.m4a`])
      .catch(() => undefined);
    this.live.emit(orgId, eventId, ['event']);
  }
}
