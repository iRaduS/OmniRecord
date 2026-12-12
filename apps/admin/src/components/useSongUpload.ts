import { TRACK_UPLOAD_LIMITS } from '@omnirecord/contracts';
import { toast } from '@omnirecord/ui';
import { useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';
import { errorMessage, putToStorage } from '../api/client';
import { completeTrackUpload, qk, removeTrack, startTrackUpload } from '../api/queries';

const BY_EXTENSION: Record<string, string> = {
  wav: 'audio/wav',
  flac: 'audio/flac',
  mp3: 'audio/mpeg',
  m4a: 'audio/mp4',
};

/** The browser's type when we accept it, else one from the extension (some systems send none). */
export function songMime(file: File): string | null {
  if ((TRACK_UPLOAD_LIMITS.allowedMimeTypes as readonly string[]).includes(file.type))
    return file.type;
  const ext = file.name.split('.').pop()?.toLowerCase() ?? '';
  return BY_EXTENSION[ext] ?? null;
}

export interface SongUploading {
  key: string;
  filename: string;
  progress: number;
}

/**
 * The event's songs: each file goes by presigned PUT straight to storage, then the API verifies
 * and probes it. Several upload at once; `free` is how many more the event takes.
 */
export function useSongUploads(orgId: string, eventId: string) {
  const qc = useQueryClient();
  const [uploads, setUploads] = useState<SongUploading[]>([]);
  const [removing, setRemoving] = useState<string | null>(null);
  const refresh = async () => {
    await qc.invalidateQueries({ queryKey: qk.event(orgId, eventId) });
    void qc.invalidateQueries({ queryKey: qk.jobs(orgId, eventId) });
  };
  const patch = (key: string, progress: number) =>
    setUploads((rows) => rows.map((r) => (r.key === key ? { ...r, progress } : r)));
  const drop = (key: string) => setUploads((rows) => rows.filter((r) => r.key !== key));

  const upload = async (file: File, mime: string) => {
    const key = `${file.name}:${file.size}:${Math.random().toString(36).slice(2)}`;
    setUploads((rows) => [...rows, { key, filename: file.name, progress: 0 }]);
    try {
      const target = await startTrackUpload(orgId, eventId, {
        filename: file.name,
        mime,
        sizeBytes: file.size,
      });
      await putToStorage({ putUrl: target.putUrl, headers: target.headers }, file, (p) =>
        patch(key, p),
      );
      const track = await completeTrackUpload(orgId, eventId, target.trackId);
      if (track.status === 'rejected')
        toast.error(`${file.name} was rejected. Upload another file.`);
    } catch (e) {
      toast.error(`${file.name} didn't upload. ${errorMessage(e)}`);
    } finally {
      drop(key);
      await refresh();
    }
  };

  const add = async (files: File[], free: number) => {
    const accepted: Array<{ file: File; mime: string }> = [];
    for (const file of files) {
      const mime = songMime(file);
      if (!mime) toast.error(`${file.name} isn't a WAV, FLAC, MP3 or M4A file.`);
      else if (file.size > TRACK_UPLOAD_LIMITS.maxBytes)
        toast.error(`${file.name} is over 200 MB. Export a smaller file and try again.`);
      else accepted.push({ file, mime });
    }
    const room = Math.max(0, free - uploads.length);
    if (accepted.length > room)
      toast.error(
        `An event takes up to ${TRACK_UPLOAD_LIMITS.maxTracks} songs. ${
          room ? `Only the first ${room} were added.` : 'Remove one to add another.'
        }`,
      );
    await Promise.all(accepted.slice(0, room).map(({ file, mime }) => upload(file, mime)));
  };

  const remove = async (trackId: string, filename: string) => {
    setRemoving(trackId);
    try {
      await removeTrack(orgId, eventId, trackId);
      toast.success(`${filename} removed`);
    } catch (e) {
      toast.error(`${filename} wasn't removed. ${errorMessage(e)}`);
    } finally {
      setRemoving(null);
      await refresh();
    }
  };

  return { uploads, add, remove, removing, busy: uploads.length > 0 };
}
