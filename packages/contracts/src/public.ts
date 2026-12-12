import { z } from 'zod';
import { Uuid } from './common';
import { UPLOAD_LIMITS } from './upload';

/**
 * Public fan-upload endpoints (docs/API.md): response shapes and the small request bodies.
 * The create-submission body is `CreateSubmissionBodySchema` in ./upload.
 */

export const ClipRejectReasonSchema = z.enum([
  'too_long',
  'too_large',
  'unreadable',
  'no_video_stream',
  'upload_missing',
  'size_mismatch',
]);

/** The event card behind a link token, the current consent text, and the limits. */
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

export const PresignedPutSchema = z.object({
  clipId: z.string(),
  putUrl: z.string(),
  headers: z.record(z.string(), z.string()),
});
export type PresignedPut = z.infer<typeof PresignedPutSchema>;

export const CreatedSubmissionSchema = z.object({
  submissionId: z.string(),
  submissionToken: z.string(),
  uploads: z.array(PresignedPutSchema),
});
export type CreatedSubmission = z.infer<typeof CreatedSubmissionSchema>;

export const CompleteSubmissionBodySchema = z.object({
  uploadedClipIds: z.array(Uuid).max(UPLOAD_LIMITS.maxClipsPerSubmission),
});

/** A new presigned PUT for one clip. When the fan picks a different file, its details come along. */
export const RetryClipBodySchema = z
  .object({
    filename: z.string().min(1).max(255),
    mime: z.enum(UPLOAD_LIMITS.allowedVideoMimeTypes),
    sizeBytes: z.int().positive().max(UPLOAD_LIMITS.maxClipBytes),
  })
  .partial();
export const RetryClipSchema = PresignedPutSchema;

export const SubmissionStatusSchema = z.object({
  clips: z.array(
    z.object({
      clipId: z.string(),
      status: z.enum(['pending_upload', 'uploaded', 'probing', 'ready', 'rejected']),
      rejectReason: ClipRejectReasonSchema.nullable(),
      durationS: z.number().nullable(),
    }),
  ),
});
export type SubmissionStatus = z.infer<typeof SubmissionStatusSchema>;
