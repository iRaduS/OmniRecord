import { z } from 'zod';

/** Fan upload limits (docs/PRODUCT.md FR-4, FR-5). */
export const UPLOAD_LIMITS = {
  maxClipSeconds: 15,
  /** Container durations round up slightly; the server allows this much on top. */
  durationToleranceSeconds: 0.25,
  maxClipBytes: 200 * 1024 * 1024,
  maxClipsPerSubmission: 10,
  maxContributorsPerSubmission: 10,
  allowedVideoMimeTypes: ['video/mp4', 'video/quicktime', 'video/webm'],
  allowedTrackMimeTypes: [
    'audio/wav',
    'audio/x-wav',
    'audio/flac',
    'audio/mpeg',
    'audio/mp4',
    'audio/x-m4a',
  ],
} as const;

export const ContributorInputSchema = z.object({
  name: z.string().trim().min(1).max(120),
  email: z
    .email()
    .max(254)
    .transform((e) => e.toLowerCase()),
  isPrimary: z.boolean(),
});

export const CreateSubmissionBodySchema = z
  .object({
    contributors: z
      .array(ContributorInputSchema)
      .min(1)
      .max(UPLOAD_LIMITS.maxContributorsPerSubmission),
    consent: z.object({ version: z.string().min(1), accepted: z.literal(true) }),
    files: z
      .array(
        z.object({
          filename: z.string().min(1).max(255),
          mime: z.enum(UPLOAD_LIMITS.allowedVideoMimeTypes),
          sizeBytes: z.int().positive().max(UPLOAD_LIMITS.maxClipBytes),
          clientDurationS: z.number().positive().max(UPLOAD_LIMITS.maxClipSeconds),
        }),
      )
      .min(1)
      .max(UPLOAD_LIMITS.maxClipsPerSubmission),
  })
  .refine((b) => b.contributors.filter((c) => c.isPrimary).length === 1, {
    message: 'exactly one primary contributor',
    path: ['contributors'],
  });
export type CreateSubmissionBody = z.infer<typeof CreateSubmissionBodySchema>;

export type ClipRejectReason =
  'too_long' | 'too_large' | 'unreadable' | 'no_video_stream' | 'upload_missing' | 'size_mismatch';

/** Server-side decision on a probed clip. Pure; mirrored by the Python analyzer. */
export function checkProbedClip(probe: {
  durationS: number | null;
  sizeBytes: number;
  hasVideo: boolean;
}): ClipRejectReason | null {
  if (!probe.hasVideo) return 'no_video_stream';
  if (probe.durationS === null || Number.isNaN(probe.durationS)) return 'unreadable';
  if (probe.durationS > UPLOAD_LIMITS.maxClipSeconds + UPLOAD_LIMITS.durationToleranceSeconds)
    return 'too_long';
  if (probe.sizeBytes > UPLOAD_LIMITS.maxClipBytes) return 'too_large';
  return null;
}
