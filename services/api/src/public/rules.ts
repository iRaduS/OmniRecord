/**
 * Upload rules (docs/API.md, public endpoints). Pure, so they are unit-tested without a database.
 */

export interface LinkState {
  status: 'active' | 'paused' | 'revoked';
  opensAt: Date | null;
  closesAt: Date | null;
  maxSubmissions: number | null;
}

export type Gate =
  { ok: true } | { ok: false; status: number; code: string; message: string; retryable: boolean };

const closed = (code: string, message: string, status = 410, retryable = false): Gate => ({
  ok: false,
  status,
  code,
  message,
  retryable,
});

const when = (d: Date) =>
  d.toLocaleString('en-GB', {
    day: 'numeric',
    month: 'short',
    hour: '2-digit',
    minute: '2-digit',
    timeZone: 'UTC',
    timeZoneName: 'short',
  });

/** Can a fan open this link and send clips right now? Messages are written for the fan. */
export function checkLinkOpen(link: LinkState, submissions: number, now: Date): Gate {
  if (link.status === 'revoked')
    return closed('link_revoked', 'This upload link is closed. Thanks for wanting to share!');
  if (link.status === 'paused')
    return closed(
      'link_paused',
      'Uploads are paused for a moment. Try again in a few minutes.',
      423,
      true,
    );
  if (link.opensAt && now < link.opensAt)
    return closed(
      'link_not_open',
      `Uploads open ${when(link.opensAt)}. Come back then!`,
      423,
      true,
    );
  if (link.closesAt && now >= link.closesAt)
    return closed(
      'link_closed',
      'Uploads for this event have closed. Thanks for wanting to share!',
    );
  if (link.maxSubmissions !== null && submissions >= link.maxSubmissions)
    return closed('link_full', 'This event has all the clips it can take. Thank you!');
  return { ok: true };
}

export type ObjectCheck =
  | { ok: true; sizeBytes: number }
  | { ok: false; reason: 'upload_missing' | 'too_large' | 'size_mismatch' };

/** After a browser PUT: the object must exist, fit the limit and match the declared size. */
export function checkUploadedObject(
  head: { sizeBytes: number } | null,
  declaredBytes: number,
  maxBytes: number,
): ObjectCheck {
  if (!head) return { ok: false, reason: 'upload_missing' };
  if (head.sizeBytes > maxBytes) return { ok: false, reason: 'too_large' };
  if (head.sizeBytes !== declaredBytes) return { ok: false, reason: 'size_mismatch' };
  return { ok: true, sizeBytes: head.sizeBytes };
}

/** A submission token is valid this long after the submission is created. */
export const SUBMISSION_TTL_MS = 60 * 60_000;

export type ClipStatus = 'pending_upload' | 'uploaded' | 'probing' | 'ready' | 'rejected';

/** A submission is done once no clip is still on its way (all ready or rejected). */
export function submissionSettled(clips: { status: ClipStatus }[]): boolean {
  return clips.length > 0 && clips.every((c) => c.status === 'ready' || c.status === 'rejected');
}

/**
 * Cleanup of an expired submission (docs/ARCHITECTURE.md §8): clips that never arrived are rejected
 * as `upload_missing` and their objects deleted; a submission with nothing received becomes
 * `expired`, one with some clips received keeps going.
 */
export function planExpiry(clips: { id: string; status: ClipStatus }[]): {
  missingClipIds: string[];
  submissionStatus: 'expired' | 'processing' | 'done';
} {
  const missing = clips.filter((c) => c.status === 'pending_upload').map((c) => c.id);
  const received = clips.filter((c) => c.status !== 'pending_upload');
  if (!received.length) return { missingClipIds: missing, submissionStatus: 'expired' };
  return {
    missingClipIds: missing,
    submissionStatus: submissionSettled(received) ? 'done' : 'processing',
  };
}
