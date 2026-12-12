import { UPLOAD_LIMITS } from '@omnirecord/contracts';
import { useParams } from 'react-router-dom';

/** Placeholder until the upload flow and the identity from docs/DESIGN.md land. */
export function EventUpload() {
  const { token = '' } = useParams();
  return (
    <main className="flex min-h-dvh flex-col justify-center gap-4 p-6">
      <h1 className="text-2xl font-semibold">Share your clips</h1>
      <p className="text-neutral-600">
        Up to {UPLOAD_LIMITS.maxClipsPerSubmission} clips, {UPLOAD_LIMITS.maxClipSeconds} seconds
        each.
      </p>
      <p className="font-mono text-xs text-neutral-500">link {token.slice(0, 6)}…</p>
    </main>
  );
}

export function NoLink() {
  return (
    <main className="flex min-h-dvh items-center justify-center p-6 text-center">
      <p>Scan the QR code at the event to share your clips.</p>
    </main>
  );
}
