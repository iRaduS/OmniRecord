import { TRACK_UPLOAD_LIMITS } from '@omnirecord/contracts';
import { toast } from '@omnirecord/ui';
import { useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';
import { errorMessage, putToStorage } from '../api/client';
import { completeTrackUpload, qk, startTrackUpload } from '../api/queries';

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

export type SongUpload =
  | { phase: 'idle' }
  | { phase: 'uploading'; filename: string; progress: number }
  | { phase: 'error'; filename: string; message: string };

/** The event's song: presigned PUT straight to storage, then the API verifies it and probes it. */
export function useSongUpload(orgId: string, eventId: string) {
  const qc = useQueryClient();
  const [state, setState] = useState<SongUpload>({ phase: 'idle' });

  const start = async (file: File) => {
    const mime = songMime(file);
    const fail = (message: string) => {
      setState({ phase: 'error', filename: file.name, message });
      toast.error(message);
    };
    if (!mime) return fail(`${file.name} isn't a WAV, FLAC, MP3 or M4A file. Pick the song again.`);
    if (file.size > TRACK_UPLOAD_LIMITS.maxBytes)
      return fail(`${file.name} is over 200 MB. Export a smaller file and try again.`);
    setState({ phase: 'uploading', filename: file.name, progress: 0 });
    try {
      const target = await startTrackUpload(orgId, eventId, {
        filename: file.name,
        mime,
        sizeBytes: file.size,
      });
      await putToStorage({ putUrl: target.putUrl, headers: target.headers }, file, (p) =>
        setState({ phase: 'uploading', filename: file.name, progress: p }),
      );
      const track = await completeTrackUpload(orgId, eventId);
      setState({ phase: 'idle' });
      await qc.invalidateQueries({ queryKey: qk.event(orgId, eventId) });
      void qc.invalidateQueries({ queryKey: qk.jobs(orgId, eventId) });
      if (track.status === 'rejected')
        toast.error(`${file.name} was rejected. Upload another file.`);
      else toast.success('Song uploaded');
    } catch (e) {
      fail(`The song didn't upload. ${errorMessage(e)}`);
    }
  };

  return { state, start, busy: state.phase === 'uploading' };
}
