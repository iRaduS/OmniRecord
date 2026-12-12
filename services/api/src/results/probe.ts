import { UPLOAD_LIMITS, Uuid, checkProbedClip, type ClipRejectReason } from '@omnirecord/contracts';
import { z } from 'zod';

/**
 * `results.analyzer.media.probe` (published by the analyzer, docs/ARCHITECTURE.md §7).
 *
 * PROVISIONAL: the analyzer branch defines `MediaProbeResultSchema` in contracts/jobs.ts. Until it is
 * merged this reads the fields we expect, leniently; swap the schema in `readProbeResult` for the
 * contract one and keep `ProbeFacts` as the boundary, so the handler doesn't change.
 */
const num = z.number().finite().nullish();
export const ProvisionalProbeResultSchema = z.looseObject({
  jobId: Uuid,
  kind: z.enum(['clip', 'track']),
  refId: Uuid,
  /** The analyzer's own verdict; the API re-checks the limits either way. */
  status: z.enum(['ready', 'rejected', 'ok', 'failed']).optional(),
  ok: z.boolean().optional(),
  rejectReason: z.string().nullish(),
  durationS: num,
  sizeBytes: num,
  width: num,
  height: num,
  fps: num,
  rotation: num,
  videoCodec: z.string().nullish(),
  audioCodec: z.string().nullish(),
  hasVideo: z.boolean().nullish(),
  hasAudio: z.boolean().nullish(),
  sha256: z.string().nullish(),
  thumbKey: z.string().nullish(),
  proxyKey: z.string().nullish(),
});

export interface ProbeFacts {
  jobId: string;
  kind: 'clip' | 'track';
  refId: string;
  analyzerRejected: string | null;
  durationS: number | null;
  sizeBytes: number | null;
  width: number | null;
  height: number | null;
  fps: number | null;
  rotation: number | null;
  videoCodec: string | null;
  hasVideo: boolean | null;
  hasAudio: boolean | null;
  sha256: string | null;
  thumbKey: string | null;
  proxyKey: string | null;
}

export function readProbeResult(body: unknown): ProbeFacts {
  const r = ProvisionalProbeResultSchema.parse(body);
  const rejected = r.status === 'rejected' || r.status === 'failed' || r.ok === false;
  return {
    jobId: r.jobId,
    kind: r.kind,
    refId: r.refId,
    analyzerRejected: rejected ? (r.rejectReason ?? 'unreadable') : null,
    durationS: r.durationS ?? null,
    sizeBytes: r.sizeBytes ?? null,
    width: r.width ?? null,
    height: r.height ?? null,
    fps: r.fps ?? null,
    rotation: r.rotation ?? null,
    videoCodec: r.videoCodec ?? null,
    hasVideo: r.hasVideo ?? (r.width ? true : null),
    hasAudio: r.hasAudio ?? null,
    sha256: r.sha256 ?? null,
    thumbKey: r.thumbKey ?? null,
    proxyKey: r.proxyKey ?? null,
  };
}

const CLIP_REASONS: readonly ClipRejectReason[] = [
  'too_long',
  'too_large',
  'unreadable',
  'no_video_stream',
  'upload_missing',
  'size_mismatch',
];

/**
 * A clip is ready only if probe duration ≤ 15 s (+0.25 s), size ≤ 200 MB and a video stream exists
 * (docs/DATA_MODEL.md). Pure; the analyzer's rejection wins when it has one.
 */
export function decideClip(
  facts: ProbeFacts,
  storedSizeBytes: number,
): { status: 'ready' } | { status: 'rejected'; reason: ClipRejectReason } {
  if (facts.analyzerRejected) {
    const reason = (CLIP_REASONS as readonly string[]).includes(facts.analyzerRejected)
      ? (facts.analyzerRejected as ClipRejectReason)
      : 'unreadable';
    return { status: 'rejected', reason };
  }
  const reason = checkProbedClip({
    durationS: facts.durationS,
    sizeBytes: facts.sizeBytes ?? storedSizeBytes,
    hasVideo: facts.hasVideo ?? false,
  });
  return reason ? { status: 'rejected', reason } : { status: 'ready' };
}

/** A track is ready when it decoded to a duration; anything else is rejected as unreadable. */
export function decideTrack(
  facts: ProbeFacts,
): { status: 'ready'; durationS: number } | { status: 'rejected'; reason: string } {
  if (facts.analyzerRejected) return { status: 'rejected', reason: facts.analyzerRejected };
  if (facts.durationS === null || facts.durationS <= 0)
    return { status: 'rejected', reason: 'unreadable' };
  if (facts.hasAudio === false) return { status: 'rejected', reason: 'no_audio_stream' };
  return { status: 'ready', durationS: facts.durationS };
}

export const CLIP_LIMIT_SECONDS =
  UPLOAD_LIMITS.maxClipSeconds + UPLOAD_LIMITS.durationToleranceSeconds;
