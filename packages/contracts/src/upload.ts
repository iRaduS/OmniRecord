import { z } from 'zod';

/** Fan upload limits (docs/PRODUCT.md FR-4, FR-5). */
export const UPLOAD_LIMITS = {
  maxClipSeconds: 15,
  /** Container durations round up slightly; the server allows this much on top. */
  durationToleranceSeconds: 0.25,
  maxClipBytes: 200 * 1024 * 1024,
  maxClipsPerSubmission: 10,
  /** Clips an org member can add from the dashboard in one go (one organizer submission). */
  maxClipsPerOrganizerUpload: 50,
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

/**
 * One clip as the browser saw it before uploading, for fans and organizers alike.
 * `clientDurationS` is a pre-check only; `media.probe` decides.
 */
export const ClipFileInputSchema = z.object({
  filename: z.string().min(1).max(255),
  mime: z.enum(UPLOAD_LIMITS.allowedVideoMimeTypes),
  sizeBytes: z.int().positive().max(UPLOAD_LIMITS.maxClipBytes),
  clientDurationS: z.number().positive().max(UPLOAD_LIMITS.maxClipSeconds),
});
export type ClipFileInput = z.infer<typeof ClipFileInputSchema>;

export const CreateSubmissionBodySchema = z
  .object({
    contributors: z
      .array(ContributorInputSchema)
      .min(1)
      .max(UPLOAD_LIMITS.maxContributorsPerSubmission),
    consent: z.object({ version: z.string().min(1), accepted: z.literal(true) }),
    files: z.array(ClipFileInputSchema).min(1).max(UPLOAD_LIMITS.maxClipsPerSubmission),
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

export type VideoMime = (typeof UPLOAD_LIMITS.allowedVideoMimeTypes)[number];
const VIDEO_MIME_BY_EXTENSION: Record<string, VideoMime> = {
  mp4: 'video/mp4',
  mov: 'video/quicktime',
  qt: 'video/quicktime',
  webm: 'video/webm',
};

/** The browser's type when we accept it, else one from the extension (some systems send none). */
export function videoMimeFor(type: string, filename: string): VideoMime | null {
  if ((UPLOAD_LIMITS.allowedVideoMimeTypes as readonly string[]).includes(type))
    return type as VideoMime;
  const ext = filename.split('.').pop()?.toLowerCase() ?? '';
  return VIDEO_MIME_BY_EXTENSION[ext] ?? null;
}

/** Why a picked file can't be sent. Checked in the browser, before anything is uploaded. */
export type ClipFileProblem = 'unsupported_type' | 'too_large' | 'unreadable' | 'too_long';

/**
 * The browser's pre-check of one picked clip, shared by the fan page and the dashboard: an allowed
 * video type, at most 200 MB, and a readable duration of at most 15 s. It matches
 * `ClipFileInputSchema`; `media.probe` still decides on the server (with its 0.25 s tolerance).
 * `durationS` is null when the browser couldn't read the file. Pure.
 */
export function checkClipFile(file: {
  mime: string;
  sizeBytes: number;
  durationS: number | null;
}): ClipFileProblem | null {
  if (!(UPLOAD_LIMITS.allowedVideoMimeTypes as readonly string[]).includes(file.mime))
    return 'unsupported_type';
  if (file.sizeBytes > UPLOAD_LIMITS.maxClipBytes) return 'too_large';
  if (
    file.sizeBytes <= 0 ||
    file.durationS === null ||
    !Number.isFinite(file.durationS) ||
    file.durationS <= 0
  )
    return 'unreadable';
  if (file.durationS > UPLOAD_LIMITS.maxClipSeconds) return 'too_long';
  return null;
}

/**
 * A batch of picked clips, checked before upload, in the order picked: each file's problem, or
 * null when it goes. Only files that pass take one of the `room` places; the ones after are
 * `too_many`. Pure.
 */
export function planClipBatch<
  T extends { mime: string; sizeBytes: number; durationS: number | null },
>(files: readonly T[], room: number): { file: T; problem: ClipFileProblem | 'too_many' | null }[] {
  let left = Math.max(0, Math.floor(room));
  return files.map((file) => {
    const problem = checkClipFile(file);
    if (problem) return { file, problem };
    if (left === 0) return { file, problem: 'too_many' };
    left -= 1;
    return { file, problem: null };
  });
}
