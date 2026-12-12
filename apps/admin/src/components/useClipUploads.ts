import {
  UPLOAD_LIMITS,
  planClipBatch,
  videoMimeFor,
  type AddedClips,
  type ClipFileProblem,
  type PresignedPut,
  type VideoMime,
} from '@omnirecord/contracts';
import { readDuration, toast } from '@omnirecord/ui';
import { useQueryClient } from '@tanstack/react-query';
import { useCallback, useEffect, useRef, useState } from 'react';
import { ApiFailure, errorMessage, putToStorage } from '../api/client';
import { addClips, completeAddedClips, qk } from '../api/queries';
import { CLIP_REJECT_TEXT } from '../lib';

export type ClipUploadPhase =
  /** Reading the duration in the browser. */
  | 'reading'
  /** Refused before upload (type, size, length, too many). */
  | 'invalid'
  | 'queued'
  | 'uploading'
  /** In storage and handed to the server, which checks it like a fan's clip. */
  | 'sent'
  /** The server refused what arrived (incomplete, too large). */
  | 'rejected'
  /** Didn't upload; Retry sends it again. */
  | 'failed';

export interface ClipUpload {
  key: string;
  file: File;
  durationS: number | null;
  phase: ClipUploadPhase;
  /** 0–1 while uploading. */
  progress: number;
  message?: string;
  /** Set once the server accepted the batch: the presigned PUT stays valid for 30 minutes. */
  submissionId?: string;
  target?: PresignedPut;
}

const IN_FLIGHT: ClipUploadPhase[] = ['reading', 'queued', 'uploading'];
const PARALLEL = 3;
const s1 = (n: number) => Math.round(n * 10) / 10;

/** Why a file can't go, for the organizer. */
export function problemText(problem: ClipFileProblem | 'too_many', durationS: number | null) {
  switch (problem) {
    case 'unsupported_type':
      return 'Not an MP4, MOV or WebM video.';
    case 'too_large':
      return 'Over 200 MB. Export a smaller file.';
    case 'unreadable':
      return "This browser couldn't read it as video.";
    case 'too_long':
      return `${s1(durationS ?? 0)} seconds. Clips are at most ${UPLOAD_LIMITS.maxClipSeconds}; trim it first.`;
    case 'too_many':
      return `Only ${UPLOAD_LIMITS.maxClipsPerOrganizerUpload} clips at a time. Add this one in the next batch.`;
  }
}

let seq = 0;
const nextKey = () => `up-${++seq}`;

/**
 * The organizer's clip uploads: the fan page's checks in the browser, one organizer submission per
 * pick, presigned PUTs straight to storage (3 at a time, two automatic retries), and `complete` per
 * file so each clip shows up in the grid as soon as it lands. The grid refreshes through the live
 * stream; the queries are also invalidated here, for demo data and a dropped stream.
 */
export function useClipUploads(orgId: string, eventId: string) {
  const qc = useQueryClient();
  const [items, setItems] = useState<ClipUpload[]>([]);
  const latest = useRef(items);
  latest.current = items;

  const patch = useCallback(
    (key: string, p: Partial<ClipUpload>) =>
      setItems((xs) => xs.map((x) => (x.key === key ? { ...x, ...p } : x))),
    [],
  );

  const refresh = useCallback(() => {
    void qc.invalidateQueries({ queryKey: ['orgs', orgId, 'events', eventId, 'clips'] });
    void qc.invalidateQueries({ queryKey: qk.event(orgId, eventId) });
  }, [qc, orgId, eventId]);

  /** PUT one file, then hand it to the server (HEAD, then `media.probe`). True once it has it. */
  const send = useCallback(
    async (key: string, file: File, submissionId: string, target: PresignedPut) => {
      for (let attempt = 0; ; attempt++) {
        try {
          patch(key, { phase: 'uploading', progress: 0, message: undefined });
          await putToStorage(target, file, (p) => patch(key, { progress: p }));
          break;
        } catch (e) {
          const retryable = !(e instanceof ApiFailure) || e.retryable;
          if (!retryable || attempt >= 2) {
            patch(key, { phase: 'failed', message: `Didn't upload. ${errorMessage(e)}` });
            return false;
          }
          patch(key, { phase: 'queued', message: 'Trying again…' });
          await new Promise((r) => setTimeout(r, 1000 * 2 ** attempt));
        }
      }
      try {
        const status = await completeAddedClips(orgId, eventId, submissionId, [target.clipId]);
        const clip = status.clips.find((c) => c.clipId === target.clipId);
        if (clip?.status === 'rejected') {
          patch(key, {
            phase: 'rejected',
            message: CLIP_REJECT_TEXT[clip.rejectReason ?? ''] ?? 'The server refused this file.',
          });
          return false;
        }
        if (!clip || clip.status === 'pending_upload') {
          patch(key, { phase: 'failed', message: "Storage doesn't have the file yet. Retry." });
          return false;
        }
        patch(key, { phase: 'sent', progress: 1 });
        refresh();
        return true;
      } catch (e) {
        patch(key, { phase: 'failed', message: errorMessage(e) });
        return false;
      }
    },
    [orgId, eventId, patch, refresh],
  );

  const add = useCallback(
    async (files: File[]) => {
      if (!files.length) return;
      const fresh: ClipUpload[] = files.map((file) => ({
        key: nextKey(),
        file,
        durationS: null,
        phase: 'reading',
        progress: 0,
      }));
      setItems((xs) => [...xs, ...fresh]);

      const read = await Promise.all(
        fresh.map(async (it) => {
          const mime = videoMimeFor(it.file.type, it.file.name);
          return {
            key: it.key,
            file: it.file,
            mime: mime ?? it.file.type,
            sizeBytes: it.file.size,
            durationS: mime ? await readDuration(it.file) : null,
          };
        }),
      );
      const going: typeof read = [];
      for (const { file: f, problem } of planClipBatch(
        read,
        UPLOAD_LIMITS.maxClipsPerOrganizerUpload,
      )) {
        if (problem)
          patch(f.key, {
            phase: 'invalid',
            durationS: f.durationS,
            message: problemText(problem, f.durationS),
          });
        else {
          going.push(f);
          patch(f.key, { phase: 'queued', durationS: f.durationS });
        }
      }
      if (!going.length) {
        toast.error(
          files.length === 1
            ? `${files[0]!.name} can't be added. See why below.`
            : 'None of these files can be added. See why below.',
        );
        return;
      }

      let created: AddedClips;
      try {
        created = await addClips(orgId, eventId, {
          files: going.map((g) => ({
            filename: g.file.name,
            mime: g.mime as VideoMime,
            sizeBytes: g.sizeBytes,
            clientDurationS: g.durationS!,
          })),
        });
      } catch (e) {
        for (const g of going) patch(g.key, { phase: 'failed', message: errorMessage(e) });
        toast.error(`The upload didn't start. ${errorMessage(e)}`);
        return;
      }
      // The server answers one PUT per file, in the order sent.
      const jobs = going.map((g, i) => ({ ...g, target: created.uploads[i]! }));
      for (const j of jobs) patch(j.key, { submissionId: created.submissionId, target: j.target });

      let sent = 0;
      const queue = [...jobs];
      await Promise.all(
        Array.from({ length: Math.min(PARALLEL, queue.length) }, async () => {
          while (queue.length) {
            const j = queue.shift()!;
            if (await send(j.key, j.file, created.submissionId, j.target)) sent += 1;
          }
        }),
      );
      const clips = (n: number) => `${n} ${n === 1 ? 'clip' : 'clips'}`;
      if (sent === files.length) toast.success(`${clips(sent)} added. Checking them now.`);
      else if (sent > 0)
        toast.warning(`${sent} of ${clips(files.length)} added. See the others below.`);
      else toast.error('No clips were added. See why below.');
    },
    [orgId, eventId, patch, send],
  );

  /** Send a failed file again: the same PUT while it is valid, else as a new upload. */
  const retry = useCallback(
    async (key: string) => {
      const it = latest.current.find((x) => x.key === key);
      if (!it || it.phase !== 'failed') return;
      if (it.submissionId && it.target) {
        if (await send(it.key, it.file, it.submissionId, it.target))
          toast.success(`${it.file.name} added`);
        return;
      }
      setItems((xs) => xs.filter((x) => x.key !== key));
      await add([it.file]);
    },
    [add, send],
  );

  /** Forget the finished rows; uploads still running stay. */
  const clear = useCallback(
    () => setItems((xs) => xs.filter((x) => IN_FLIGHT.includes(x.phase))),
    [],
  );

  const busy = items.some((x) => IN_FLIGHT.includes(x.phase));
  useEffect(() => {
    if (!busy) return;
    // Leaving now would drop the uploads still running.
    const warn = (e: BeforeUnloadEvent) => e.preventDefault();
    addEventListener('beforeunload', warn);
    return () => removeEventListener('beforeunload', warn);
  }, [busy]);

  return { items, add, retry, clear, busy };
}
