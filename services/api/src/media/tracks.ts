/** An upload that never completed stops counting against the limit after this long. */
const STALE_UPLOAD_MS = 60 * 60 * 1000;

/** Songs that take one of the event's `TRACK_UPLOAD_LIMITS.maxTracks` places. */
export function takesPlace(t: { status: string; createdAt: Date }, now: Date): boolean {
  if (t.status === 'rejected') return false;
  return t.status !== 'pending_upload' || now.getTime() - t.createdAt.getTime() < STALE_UPLOAD_MS;
}

export function toTrack(t: {
  id: string;
  filename: string;
  status: 'pending_upload' | 'uploaded' | 'probing' | 'ready' | 'rejected';
  durationS: number | null;
  rejectReason: string | null;
}) {
  return {
    id: t.id,
    filename: t.filename,
    status: t.status,
    durationS: t.durationS,
    rejectReason: t.rejectReason,
  };
}
