/**
 * VITE_USE_FIXTURES=true only: a stand-in for the public endpoints, so the fan flow runs without the API.
 * Uploads are simulated (no bytes leave the browser); the first try of the second clip drops once so the
 * retry path is visible. A file whose name contains "unreadable" is rejected by the "server" check.
 */
import { ApiFailure } from './api';
import type { PresignedPut } from '@omnirecord/contracts';

const wait = (ms: number) => new Promise((r) => setTimeout(r, ms));
const subs = new Map<
  string,
  { completedAt: number | null; clips: { clipId: string; name: string; durationS: number }[] }
>();
const failedOnce = new Set<string>();

export async function fixture(method: string, path: string, body?: unknown): Promise<unknown> {
  await wait(300);
  const parts = path.split('/').filter(Boolean);
  if (method === 'GET' && parts[0] === 'public' && parts[1] === 'links') {
    if (parts[2] === 'revoked')
      throw new ApiFailure(
        'This upload link is closed. Thanks for wanting to share!',
        'link_revoked',
        false,
      );
    return {
      event: {
        artist: 'Selene Arcade',
        title: 'Live at Arena',
        venue: 'Arena',
        city: 'Bucharest',
        startsAt: new Date().toISOString(),
        // A generated stand-in still (design/brand/PROMPTS.md).
        coverUrl: '/demo/cover.webp',
      },
      consent: {
        version: '2026-12-12.1',
        text: 'You give Northside Live and Selene Arcade the right to use, edit and publish the clips you upload, with credit to the names you enter. Your clips are processed by automated systems, including AI models, to build and score edits. Your name and email are used only to credit you and to contact you about your clips; they are never sent to an AI model. You can ask us to remove your clips at any time by writing to privacy@northside.example.',
      },
      limits: { maxClipSeconds: 15, maxClipBytes: 200 * 1024 * 1024, maxClips: 10 },
    };
  }
  if (method === 'POST' && parts[3] === 'submissions') {
    const b = body as { files: { filename: string; clientDurationS: number }[] };
    const id = `sub-${Date.now()}`;
    const clips = b.files.map((f, i) => ({
      clipId: `${id}-c${i + 1}`,
      name: f.filename,
      durationS: f.clientDurationS,
    }));
    subs.set(id, { completedAt: null, clips });
    return {
      submissionId: id,
      submissionToken: 'demo-token',
      uploads: clips.map((c) => ({
        clipId: c.clipId,
        putUrl: `fixture://${c.clipId}`,
        headers: {},
      })),
    };
  }
  const sub = subs.get(parts[2] ?? '');
  if (!sub)
    throw new ApiFailure('This submission expired. Add your clips again.', 'not_found', false);
  if (method === 'POST' && parts[3] === 'complete') sub.completedAt = Date.now();
  if (method === 'POST' && parts[5] === 'retry')
    return { clipId: parts[4], putUrl: `fixture://${parts[4]}`, headers: {} };
  const t = sub.completedAt ? (Date.now() - sub.completedAt) / 1000 : 0;
  return {
    clips: sub.clips.map((c, i) => {
      const settled = sub.completedAt && t > 1.5 + i * 0.6;
      const bad = /unreadable/i.test(c.name);
      return {
        clipId: c.clipId,
        status: !sub.completedAt
          ? 'pending_upload'
          : settled
            ? bad
              ? 'rejected'
              : 'ready'
            : 'probing',
        rejectReason: settled && bad ? 'unreadable' : null,
        durationS: settled && !bad ? c.durationS : null,
      };
    }),
  };
}

export async function fakePut(
  target: PresignedPut,
  file: File,
  onProgress: (p: number) => void,
  signal: AbortSignal,
) {
  const total = 1800 + Math.min(4000, file.size / 20000);
  const start = Date.now();
  const shouldDrop = target.clipId.endsWith('-c2') && !failedOnce.has(target.clipId);
  while (Date.now() - start < total) {
    if (signal.aborted) throw new ApiFailure('Cancelled.', 'aborted', false);
    if (!navigator.onLine) throw new ApiFailure('The connection dropped.', 'network', true);
    const p = (Date.now() - start) / total;
    onProgress(p);
    if (shouldDrop && p > 0.45) {
      failedOnce.add(target.clipId);
      throw new ApiFailure('The connection dropped.', 'network', true);
    }
    await wait(120);
  }
  onProgress(1);
}
