import { z } from 'zod';
import { Uuid, webhookEnvelope } from './common';

/** OmniMix-1 contract (docs/contracts/omnimix.md). 0.2 sends the event's songs as `tracks`. */
export const OMNIMIX_CONTRACT_VERSION = '0.2';

export const OmniMixJobRequestSchema = z.object({
  contractVersion: z.literal(OMNIMIX_CONTRACT_VERSION),
  jobId: Uuid,
  event: z.object({
    id: Uuid,
    artist: z.string(),
    title: z.string(),
    venue: z.string().optional(),
    city: z.string().optional(),
    date: z.string().optional(),
  }),
  tracks: z
    .array(
      z.object({
        trackId: Uuid,
        url: z.url(),
        filename: z.string(),
        mime: z.string(),
        durationS: z.number().positive(),
        sha256: z.string().optional(),
      }),
    )
    .min(1)
    .max(5),
  clips: z
    .array(
      z.object({
        clipId: Uuid,
        url: z.url(),
        mime: z.string(),
        durationS: z.number().positive().max(15.25),
        width: z.int().positive(),
        height: z.int().positive(),
        fps: z.number().positive(),
        rotation: z.int().default(0),
        sha256: z.string().optional(),
        submissionId: Uuid,
      }),
    )
    .min(1),
  output: z.object({
    candidates: z.int().min(1).max(20),
    targetDurationS: z.number().positive(),
    aspect: z.enum(['9:16', '16:9', '1:1']),
    uploads: z
      .array(z.object({ index: z.int().min(0), videoPutUrl: z.url(), edlPutUrl: z.url() }))
      .min(1),
  }),
  callbackUrl: z.url().optional(),
  urlsExpireAt: z.iso.datetime({ offset: true }),
});
export type OmniMixJobRequest = z.infer<typeof OmniMixJobRequestSchema>;

export const OmniMixJobStatusSchema = z.object({
  jobId: Uuid,
  status: z.enum(['queued', 'running', 'completed', 'failed', 'cancelled']),
  progress: z.number().min(0).max(1).optional(),
  stage: z.string().nullish(),
  candidates: z
    .array(
      z.object({
        index: z.int().min(0),
        status: z.string(),
        durationS: z.number().positive().nullish(),
        width: z.int().positive().nullish(),
        height: z.int().positive().nullish(),
      }),
    )
    .default([]),
  modelVersion: z.string().optional(),
  error: z.object({ code: z.string(), message: z.string() }).nullable().optional(),
});
export type OmniMixJobStatus = z.infer<typeof OmniMixJobStatusSchema>;

const omnimixEvent = <T extends string, D extends z.ZodTypeAny>(type: T, data: D) =>
  webhookEnvelope({ type: z.literal(type), jobId: Uuid, data });

export const OmniMixWebhookSchema = z.discriminatedUnion('type', [
  omnimixEvent('job.started', z.object({ modelVersion: z.string().optional() })),
  omnimixEvent(
    'job.progress',
    z.object({
      progress: z.number().min(0).max(1),
      stage: z.string().optional(),
    }),
  ),
  omnimixEvent(
    'candidate.ready',
    z.object({
      index: z.int().min(0),
      durationS: z.number().positive(),
      width: z.int().positive(),
      height: z.int().positive(),
      edlUploaded: z.boolean(),
    }),
  ),
  omnimixEvent(
    'job.completed',
    z.object({
      candidates: z.array(z.object({ index: z.int().min(0), durationS: z.number().positive() })),
      modelVersion: z.string().optional(),
      stats: z
        .object({ clipsUsed: z.int().optional(), gpuSeconds: z.number().optional() })
        .optional(),
    }),
  ),
  omnimixEvent(
    'job.failed',
    z.object({ code: z.string(), message: z.string(), retryable: z.boolean() }),
  ),
]);
export type OmniMixWebhook = z.infer<typeof OmniMixWebhookSchema>;

/** Edit decision list uploaded next to every candidate. */
export const EdlSchema = z.object({
  version: z.string(),
  durationS: z.number().positive(),
  fps: z.number().positive(),
  audio: z.union([
    /** 0.1: one song, from `trackOffsetS`. */
    z.object({ source: z.literal('track'), trackOffsetS: z.number().nonnegative() }),
    /** 0.2: the song leading each stretch (its transition to the next included), and every transition. */
    z.object({
      tracks: z
        .array(
          z.object({
            trackId: Uuid,
            start: z.number().nonnegative(),
            end: z.number().positive(),
            srcIn: z.number().nonnegative(),
            srcOut: z.number().positive(),
          }),
        )
        .min(1),
      transitions: z.array(
        z.object({
          fromTrackId: Uuid,
          toTrackId: Uuid,
          start: z.number().nonnegative(),
          end: z.number().positive(),
          technique: z.string(),
          /** The transition audio was synthesized (ACE-Step); disclose it like `generated` shots. */
          generated: z.boolean(),
        }),
      ),
    }),
  ]),
  shots: z
    .array(
      z.object({
        n: z.int().min(1),
        start: z.number().nonnegative(),
        end: z.number().positive(),
        kind: z.enum(['fan', 'generated']),
        clipId: Uuid.nullable(),
        srcIn: z.number().nonnegative().optional(),
        srcOut: z.number().positive().optional(),
        transitionIn: z.enum(['cut', 'bridge']).optional(),
      }),
    )
    .min(1),
  /** How OmniMix built this candidate (its edit recipe), e.g. `{ key: 'artist', label: 'Artist focus' }`. */
  recipe: z.object({ key: z.string(), label: z.string() }).optional(),
});
export type Edl = z.infer<typeof EdlSchema>;
