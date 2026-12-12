/**
 * Public upload endpoints (docs/API.md). The request body uses the shared contract schema; the public
 * response shapes aren't in packages/contracts yet, so they live here until the API implements them.
 */
import { CreateSubmissionBodySchema, UPLOAD_LIMITS, ApiErrorSchema } from '@omnirecord/contracts';
import { z } from 'zod';

export { CreateSubmissionBodySchema, UPLOAD_LIMITS, ApiErrorSchema };

export const LinkInfoSchema = z.object({
  event: z.object({
    artist: z.string(),
    title: z.string(),
    venue: z.string(),
    city: z.string(),
    startsAt: z.string(),
    coverUrl: z.string().nullable(),
  }),
  consent: z.object({ version: z.string(), text: z.string() }),
  limits: z.object({
    maxClipSeconds: z.number(),
    maxClipBytes: z.number(),
    maxClips: z.number().int(),
  }),
});
export type LinkInfo = z.infer<typeof LinkInfoSchema>;

const PresignedPut = z.object({
  clipId: z.string(),
  putUrl: z.string(),
  headers: z.record(z.string(), z.string()),
});
export type PresignedPut = z.infer<typeof PresignedPut>;

export const CreatedSubmissionSchema = z.object({
  submissionId: z.string(),
  submissionToken: z.string(),
  uploads: z.array(PresignedPut),
});
export const RetrySchema = PresignedPut;

export const SubmissionStatusSchema = z.object({
  clips: z.array(
    z.object({
      clipId: z.string(),
      status: z.enum(['pending_upload', 'uploaded', 'probing', 'ready', 'rejected']),
      rejectReason: z
        .enum([
          'too_long',
          'too_large',
          'unreadable',
          'no_video_stream',
          'upload_missing',
          'size_mismatch',
        ])
        .nullable(),
      durationS: z.number().nullable(),
    }),
  ),
});
export type SubmissionStatus = z.infer<typeof SubmissionStatusSchema>;
