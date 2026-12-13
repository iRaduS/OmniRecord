import { z } from 'zod';
import { Uuid } from './common';
import { IngestionRequestSchema, IngestionResultSchema } from './ingestion';

/** Every unit of async work. Routing key = job type (docs/ARCHITECTURE.md §7). */
export const JOB_TYPES = [
  'media.probe',
  'ingestion.request',
  'omnimix.submit',
  'candidate.analyze',
  'swarm.perceive',
  'swarm.editor',
  'swarm.evaluate',
  'swarm.aggregate',
] as const;

export const JobTypeSchema = z.enum(JOB_TYPES);
export type JobType = z.infer<typeof JobTypeSchema>;

/** Who consumes which job type. */
export const JOB_CONSUMERS = {
  'media.probe': 'analyzer',
  'ingestion.request': 'analyzer',
  'omnimix.submit': 'api',
  'candidate.analyze': 'analyzer',
  'swarm.perceive': 'swarm-worker',
  'swarm.editor': 'swarm-worker',
  'swarm.evaluate': 'swarm-worker',
  'swarm.aggregate': 'swarm-worker',
} as const satisfies Record<JobType, 'api' | 'analyzer' | 'swarm-worker'>;

/**
 * What travels over RabbitMQ. The `jobs` row in Postgres is the source of truth;
 * TS consumers load the rest by jobId, Python consumers get what they need in `payload`.
 */
export const JobEnvelopeSchema = z.object({
  jobId: Uuid,
  type: JobTypeSchema,
  attempt: z.int().min(1),
  correlationId: z.string().min(1),
  payload: z.record(z.string(), z.unknown()).default({}),
});
export type JobEnvelope = z.infer<typeof JobEnvelopeSchema>;

/**
 * Payload for the analyzer's media.probe job. Output keys are optional: when absent the analyzer
 * writes next to the source (`clips/{clipId}/thumb.jpg`, `proxy.mp4`; `track/{trackId}.thumb.jpg`,
 * `{trackId}.normalized.m4a`). Keys must be lowercase (docs/INFRA.md §5).
 */
export const MediaProbePayloadSchema = z.object({
  kind: z.enum(['clip', 'track']),
  refId: Uuid,
  storageKey: z.string().min(1),
  thumbKey: z.string().optional(),
  proxyKey: z.string().optional(),
  /** Tracks only: where to write the loudness-normalized AAC copy. */
  audioKey: z.string().optional(),
});
export type MediaProbePayload = z.infer<typeof MediaProbePayloadSchema>;

/** Payload for the analyzer's candidate.analyze job. */
export const CandidateAnalyzePayloadSchema = z.object({
  candidateId: Uuid,
  videoKey: z.string().min(1),
  edlKey: z.string().optional(),
  outputPrefix: z.string().min(1),
});
export type CandidateAnalyzePayload = z.infer<typeof CandidateAnalyzePayloadSchema>;

/**
 * Payload for the analyzer's ingestion.request job (ADR-0008): the ingestion request without the
 * HTTP callback, since the result comes back over RabbitMQ.
 */
export const IngestionRequestPayloadSchema = IngestionRequestSchema.omit({ callbackUrl: true });
export type IngestionRequestPayload = z.infer<typeof IngestionRequestPayloadSchema>;

// ---------------------------------------------------------------------------------------------
// Analyzer results: published on `omnirecord.events` as `results.analyzer.<type>`.
// Absent fields mean "unknown" (the Python side omits them rather than sending null).
// ---------------------------------------------------------------------------------------------

/** What ffprobe found. `width`/`height` are the displayed size, rotation already applied. */
export const MediaProbeFactsSchema = z.object({
  sizeBytes: z.int().nonnegative(),
  durationS: z.number().nonnegative().optional(),
  container: z.string().optional(),
  hasVideo: z.boolean(),
  hasAudio: z.boolean(),
  videoCodec: z.string().optional(),
  audioCodec: z.string().optional(),
  width: z.int().positive().optional(),
  height: z.int().positive().optional(),
  /** Clockwise degrees the file asks players to rotate by: 0, 90, 180 or 270. */
  rotation: z.union([z.literal(0), z.literal(90), z.literal(180), z.literal(270)]),
  fps: z.number().positive().optional(),
  audioSampleRate: z.int().positive().optional(),
  audioChannels: z.int().positive().optional(),
});
export type MediaProbeFacts = z.infer<typeof MediaProbeFactsSchema>;

/**
 * Why the analyzer rejects an upload. Clip reasons match `ClipRejectReason` in upload.ts;
 * `no_audio_stream` (tracks) and `unsupported` (readable container, undecodable stream) are new.
 */
export const MEDIA_REJECT_REASONS = [
  'too_long',
  'too_large',
  'unreadable',
  'unsupported',
  'no_video_stream',
  'no_audio_stream',
  'upload_missing',
] as const;
export const MediaRejectReasonSchema = z.enum(MEDIA_REJECT_REASONS);
export type MediaRejectReason = z.infer<typeof MediaRejectReasonSchema>;

/** Analyzer limits for organizer tracks (clips use UPLOAD_LIMITS). */
export const TRACK_LIMITS = { maxTrackSeconds: 15 * 60, maxTrackBytes: 500 * 1024 * 1024 } as const;

const probeRef = { kind: z.enum(['clip', 'track']), refId: Uuid };
const errorCode = z.string().regex(/^[a-z][a-z0-9_]*$/, 'snake_case code');

/**
 * Outcome of a media.probe job:
 * - `accepted`: the upload passed; outputs were written to S3.
 * - `rejected`: the upload breaks a rule or is corrupt (`reason`). The job itself succeeded.
 *   Corrupt or undecodable files (`unreadable`, `unsupported`) are also copied to the DLQ.
 * - `failed`: the job could not finish (bad payload, retries exhausted). The upload's fate is unknown.
 */
export const MediaProbeResultSchema = z.discriminatedUnion('status', [
  z.object({
    status: z.literal('accepted'),
    ...probeRef,
    probe: MediaProbeFactsSchema,
    outputs: z.object({
      thumbKey: z.string().min(1),
      /** Clips: H.264/AAC MP4, long side at most 720 px, for browser playback. */
      proxyKey: z.string().min(1).optional(),
      /** Tracks: AAC in MP4, 48 kHz stereo, loudness-normalized to -14 LUFS. */
      audioKey: z.string().min(1).optional(),
    }),
  }),
  z.object({
    status: z.literal('rejected'),
    ...probeRef,
    reason: MediaRejectReasonSchema,
    message: z.string(),
    probe: MediaProbeFactsSchema.optional(),
  }),
  z.object({
    status: z.literal('failed'),
    kind: probeRef.kind.optional(),
    refId: Uuid.optional(),
    code: errorCode,
    message: z.string(),
    retryable: z.boolean(),
  }),
]);
export type MediaProbeResult = z.infer<typeof MediaProbeResultSchema>;

/**
 * Outcome of a candidate.analyze job:
 * - `analyzed`: `dossierKey` holds a `CandidateDossierSchema` JSON, keyframes sit next to it.
 * - `failed`: the candidate could not be measured (unreadable video, retries exhausted).
 */
export const CandidateAnalyzeResultSchema = z.discriminatedUnion('status', [
  z.object({
    status: z.literal('analyzed'),
    candidateId: Uuid,
    dossierKey: z.string().min(1),
    shots: z.int().min(1),
    durationS: z.number().positive(),
  }),
  z.object({
    status: z.literal('failed'),
    candidateId: Uuid.optional(),
    code: errorCode,
    message: z.string(),
    retryable: z.boolean(),
  }),
]);
export type CandidateAnalyzeResult = z.infer<typeof CandidateAnalyzeResultSchema>;

/** Payloads of the swarm jobs. The job row's `refId` names the same row. */
export const SwarmCandidatePayloadSchema = z.object({ candidateId: Uuid });
export const SwarmEvaluatePayloadSchema = z.object({ evaluationId: Uuid });
export const SwarmAggregatePayloadSchema = z.object({ renderJobId: Uuid });

const analyzerResult = <T extends JobType, R extends z.ZodTypeAny>(type: T, result: R) =>
  z.object({
    jobId: Uuid,
    type: z.literal(type),
    attempt: z.int().min(1),
    correlationId: z.string().min(1),
    occurredAt: z.iso.datetime({ offset: true }),
    result,
  });

/**
 * A Python worker's report on one job, published once per terminal outcome on `omnirecord.events`
 * with routing key `results.analyzer.<type>` (see analyzerResultRoutingKey). `jobId` and
 * `correlationId` are copied from the job envelope. A result whose `status` is `failed` means the
 * job row is `failed`; any other status means `done`.
 */
export const AnalyzerResultMessageSchema = z.discriminatedUnion('type', [
  analyzerResult('media.probe', MediaProbeResultSchema),
  analyzerResult('ingestion.request', IngestionResultSchema),
  analyzerResult('candidate.analyze', CandidateAnalyzeResultSchema),
]);
export type AnalyzerResultMessage = z.infer<typeof AnalyzerResultMessageSchema>;

export const analyzerResultRoutingKey = (type: AnalyzerResultMessage['type']) =>
  `results.analyzer.${type}` as const;
