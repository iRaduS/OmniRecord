import { Injectable } from '@nestjs/common';
import { TRACK_UPLOAD_LIMITS, type StartTrackUploadBody } from '@omnirecord/contracts';
import { randomUUID } from 'node:crypto';
import { conflict, notFound } from '../common/errors';
import { EventsService } from '../events/events.service';
import { eventCorrelation } from '../jobs/lifecycle';
import { JobsService } from '../jobs/jobs.service';
import { PrismaService } from '../prisma/prisma.service';
import { checkUploadedObject } from '../public/rules';
import { storageKeys } from '../storage/keys';
import { StorageService } from '../storage/storage.service';

const BUSY = ['rendering', 'scoring'];

/** The event's song: presigned PUT, then HEAD-verified, then `media.probe`. Bytes never pass here. */
@Injectable()
export class TrackService {
  constructor(
    private readonly prisma: PrismaService,
    private readonly events: EventsService,
    private readonly storage: StorageService,
    private readonly jobs: JobsService,
  ) {}

  async start(orgId: string, eventId: string, body: StartTrackUploadBody) {
    const event = await this.events.find(orgId, eventId);
    if (BUSY.includes(event.status))
      throw conflict('event_busy', 'The song can’t change while a render is running.');
    const old = await this.prisma.track.findUnique({ where: { eventId } });
    const trackId = randomUUID();
    const key = storageKeys.track(orgId, eventId, trackId, body.mime);
    const put = await this.storage.presignPut(key, body.mime);
    await this.prisma.$transaction(async (tx) => {
      if (old) await tx.track.delete({ where: { id: old.id } });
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
    if (old) await this.storage.remove([old.storageKey]).catch(() => undefined);
    return { trackId, putUrl: put.url, headers: put.headers };
  }

  async complete(orgId: string, eventId: string) {
    await this.events.find(orgId, eventId);
    const track = await this.prisma.track.findFirst({ where: { eventId, orgId } });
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
    return toTrack({ ...track, status: 'probing' });
  }
}

function toTrack(t: {
  id: string;
  filename: string;
  status: 'pending_upload' | 'uploaded' | 'probing' | 'ready' | 'rejected';
  durationS: number | null;
  rejectReason: string | null;
}) {
  return {
    id: t.id,
    filename: t.filename,
    status: t.status,
    durationS: t.durationS,
    rejectReason: t.rejectReason,
  };
}
