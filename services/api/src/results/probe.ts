import { UPLOAD_LIMITS, Uuid, checkProbedClip, type ClipRejectReason } from '@omnirecord/contracts';
import { z } from 'zod';

/**
 * Analyzer result messages, published on `omnirecord.events` as `results.analyzer.<type>`:
 * `{ jobId, type, attempt, correlationId, occurredAt, result }`. A `result.status` of `failed` means
 * the job failed; any other status means it is done.
 *
 * MIRROR: these schemas copy `AnalyzerResultMessageSchema` / `MediaProbeResultSchema` from the
 * analyzer branch (contracts/jobs.ts), which this branch doesn't have yet. After the merge, import
 * those instead and delete the copies; `readProbeResult` stays the handler's boundary.
 */
export const analyzerEnvelope = <T extends string, R extends z.ZodType>(type: T, result: R) =>
  z.object({
    jobId: Uuid,
    type: z.literal(type),
    attempt: z.int().min(1),
    correlationId: z.string().min(1),
    occurredAt: z.string().min(1),
    result,
  });

const MediaProbeFactsSchema = z.looseObject({
  sizeBytes: z.int().nonnegative(),
  durationS: z.number().nonnegative().optional(),
  hasVideo: z.boolean(),
  hasAudio: z.boolean(),
  videoCodec: z.string().optional(),
  audioCodec: z.string().optional(),
  width: z.int().positive().optional(),
  height: z.int().positive().optional(),
  rotation: z.int(),
  fps: z.number().positive().optional(),
});

const probeRef = { kind: z.enum(['clip', 'track']), refId: Uuid };

const MediaProbeResultMirror = z.discriminatedUnion('status', [
  z.object({
    status: z.literal('accepted'),
    ...probeRef,
    probe: MediaProbeFactsSchema,
    outputs: z.object({
      thumbKey: z.string().min(1),
      proxyKey: z.string().min(1).optional(),
      audioKey: z.string().min(1).optional(),
    }),
  }),
  z.object({
    status: z.literal('rejected'),
    ...probeRef,
    reason: z.string().min(1),
    message: z.string(),
    probe: MediaProbeFactsSchema.optional(),
  }),
  z.object({
    status: z.literal('failed'),
    kind: probeRef.kind.optional(),
    refId: Uuid.optional(),
    code: z.string().min(1),
    message: z.string(),
    retryable: z.boolean(),
  }),
]);

export const ProbeResultMessageSchema = analyzerEnvelope('media.probe', MediaProbeResultMirror);

export interface ProbeFacts {
  jobId: string;
  attempt: number;
  kind: 'clip' | 'track';
  refId: string;
  /** The analyzer's reason when it rejected the upload. */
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
  thumbKey: string | null;
  proxyKey: string | null;
}

export type ProbeMessage =
  | { status: 'probed'; facts: ProbeFacts }
  | { status: 'failed'; jobId: string; attempt: number; error: string };

export function readProbeResult(body: unknown): ProbeMessage {
  const m = ProbeResultMessageSchema.parse(body);
  const r = m.result;
  if (r.status === 'failed')
    return {
      status: 'failed',
      jobId: m.jobId,
      attempt: m.attempt,
      error: `${r.code}: ${r.message}`,
    };
  const p = r.probe;
  return {
    status: 'probed',
    facts: {
      jobId: m.jobId,
      attempt: m.attempt,
      kind: r.kind,
      refId: r.refId,
      analyzerRejected: r.status === 'rejected' ? r.reason : null,
      durationS: p?.durationS ?? null,
      sizeBytes: p?.sizeBytes ?? null,
      width: p?.width ?? null,
      height: p?.height ?? null,
      fps: p?.fps ?? null,
      rotation: p?.rotation ?? null,
      videoCodec: p?.videoCodec ?? null,
      hasVideo: p?.hasVideo ?? null,
      hasAudio: p?.hasAudio ?? null,
      thumbKey: r.status === 'accepted' ? r.outputs.thumbKey : null,
      proxyKey: r.status === 'accepted' ? (r.outputs.proxyKey ?? null) : null,
    },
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
 * (docs/DATA_MODEL.md). Pure; the analyzer's rejection wins, mapped onto the reasons fans see
 * (`unsupported` reads as `unreadable`).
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

/** A track is ready when it decoded to a duration with audio; else it is rejected. */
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
