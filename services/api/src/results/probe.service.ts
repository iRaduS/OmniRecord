import { Injectable } from '@nestjs/common';
import { InjectPinoLogger, PinoLogger } from 'nestjs-pino';
import { JobsService } from '../jobs/jobs.service';
import { LiveService } from '../live/live.service';
import { PrismaService } from '../prisma/prisma.service';
import { submissionSettled } from '../public/rules';
import { StorageService } from '../storage/storage.service';
import { decideClip, decideTrack, type ProbeFacts, type ProbeMessage } from './probe';

const SETTLED = ['ready', 'rejected'];
const int = (n: number | null) => (n === null ? null : Math.round(n));

/** Applies `media.probe` results to clip and track rows. Idempotent: a settled row is left alone. */
@Injectable()
export class ProbeResultsService {
  constructor(
    private readonly prisma: PrismaService,
    private readonly storage: StorageService,
    private readonly jobs: JobsService,
    private readonly live: LiveService,
    @InjectPinoLogger(ProbeResultsService.name) private readonly logger: PinoLogger,
  ) {}

  async apply(message: ProbeMessage): Promise<void> {
    // The job could not finish (retries exhausted): the upload stays as it was, the job shows why.
    if (message.status === 'failed') {
      await this.jobs.finish(message.jobId, { ok: false, error: message.error }, message.attempt);
      return;
    }
    const { facts } = message;
    if (facts.kind === 'clip') await this.applyClip(facts);
    else await this.applyTrack(facts);
    await this.jobs.finish(facts.jobId, { ok: true }, facts.attempt);
  }

  private async applyClip(facts: ProbeFacts): Promise<void> {
    const clip = await this.prisma.clip.findUnique({ where: { id: facts.refId } });
    if (!clip || SETTLED.includes(clip.status)) return;
    const decision = decideClip(facts, Number(clip.sizeBytes));
    await this.prisma.clip.update({
      where: { id: clip.id },
      data: {
        status: decision.status,
        rejectReason: decision.status === 'rejected' ? decision.reason : null,
        durationS: facts.durationS,
        width: int(facts.width),
        height: int(facts.height),
        fps: facts.fps,
        rotation: int(facts.rotation),
        videoCodec: facts.videoCodec,
        hasAudio: facts.hasAudio,
        thumbKey: decision.status === 'ready' ? facts.thumbKey : null,
        proxyKey: decision.status === 'ready' ? facts.proxyKey : null,
      },
    });
    // Rejected clips' objects are deleted at once; the row stays for the counts.
    if (decision.status === 'rejected' && this.storage.configured)
      await this.storage
        .remove([clip.storageKey, facts.thumbKey, facts.proxyKey])
        .catch((err: unknown) =>
          this.logger.warn({ clipId: clip.id, err: String(err) }, 'could not delete rejected clip'),
        );

    const siblings = await this.prisma.clip.findMany({
      where: { submissionId: clip.submissionId },
      select: { status: true },
    });
    if (submissionSettled(siblings))
      await this.prisma.submission.updateMany({
        where: { id: clip.submissionId, status: 'processing' },
        data: { status: 'done' },
      });
    this.logger.info(
      { clipId: clip.id, eventId: clip.eventId, status: decision.status },
      'clip probed',
    );
    this.live.emit(clip.orgId, clip.eventId, ['clips', 'event']);
    this.live.emitSubmission(clip.submissionId);
  }

  private async applyTrack(facts: ProbeFacts): Promise<void> {
    const track = await this.prisma.track.findUnique({ where: { id: facts.refId } });
    if (!track || SETTLED.includes(track.status)) return;
    const decision = decideTrack(facts);
    await this.prisma.track.update({
      where: { id: track.id },
      data:
        decision.status === 'ready'
          ? {
              status: 'ready',
              durationS: decision.durationS,
              rejectReason: null,
            }
          : { status: 'rejected', rejectReason: decision.reason },
    });
    this.logger.info(
      { trackId: track.id, eventId: track.eventId, status: decision.status },
      'track probed',
    );
    this.live.emit(track.orgId, track.eventId, ['event']);
  }
}
