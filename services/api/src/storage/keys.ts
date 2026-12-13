/**
 * Object keys (docs/ARCHITECTURE.md §8). Always lowercase: UUIDs, fixed names and an extension taken
 * from the validated MIME type, never from the fan's filename (the RustFS volume is case-insensitive).
 */
const EXT_BY_MIME: Record<string, string> = {
  'video/mp4': 'mp4',
  'video/quicktime': 'mov',
  'video/webm': 'webm',
  'audio/wav': 'wav',
  'audio/x-wav': 'wav',
  'audio/flac': 'flac',
  'audio/mpeg': 'mp3',
  'audio/mp4': 'm4a',
  'audio/x-m4a': 'm4a',
};

export function extensionFor(mime: string): string {
  const ext = EXT_BY_MIME[mime.toLowerCase()];
  if (!ext) throw new Error(`no storage extension for ${mime}`);
  return ext;
}

const eventPrefix = (orgId: string, eventId: string) =>
  `orgs/${orgId}/events/${eventId}`.toLowerCase();

export const storageKeys = {
  track: (orgId: string, eventId: string, trackId: string, mime: string) =>
    `${eventPrefix(orgId, eventId)}/track/${trackId.toLowerCase()}.${extensionFor(mime)}`,
  clipOriginal: (orgId: string, eventId: string, clipId: string, mime: string) =>
    `${eventPrefix(orgId, eventId)}/clips/${clipId.toLowerCase()}/original.${extensionFor(mime)}`,
  clipThumb: (orgId: string, eventId: string, clipId: string) =>
    `${eventPrefix(orgId, eventId)}/clips/${clipId.toLowerCase()}/thumb.jpg`,
  clipProxy: (orgId: string, eventId: string, clipId: string) =>
    `${eventPrefix(orgId, eventId)}/clips/${clipId.toLowerCase()}/proxy.mp4`,
  candidateVideo: (orgId: string, eventId: string, renderId: string, candidateId: string) =>
    `${eventPrefix(orgId, eventId)}/renders/${renderId.toLowerCase()}/candidates/${candidateId.toLowerCase()}.mp4`,
  candidateEdl: (orgId: string, eventId: string, renderId: string, candidateId: string) =>
    `${eventPrefix(orgId, eventId)}/renders/${renderId.toLowerCase()}/candidates/${candidateId.toLowerCase()}.edl.json`,
  /** Where candidate.analyze writes `dossier.json`, `poster.jpg` and `frames/`. */
  candidateAnalysis: (orgId: string, eventId: string, renderId: string, candidateId: string) =>
    `${eventPrefix(orgId, eventId)}/renders/${renderId.toLowerCase()}/candidates/${candidateId.toLowerCase()}/analysis`,
};

/** Presigned URL lifetimes (docs/ARCHITECTURE.md §8). */
export const PRESIGN_TTL_S = {
  put: 30 * 60,
  get: 15 * 60,
  omnimix: 24 * 60 * 60,
} as const;
