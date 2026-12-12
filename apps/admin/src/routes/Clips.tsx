import {
  Button,
  ClipTile,
  Dialog,
  DialogContent,
  EmptyState,
  Segmented,
  Skeleton,
} from '@omnirecord/ui';
import { useState } from 'react';
import { Link } from 'react-router-dom';
import { useClips, useToggleExclude } from '../api/queries';
import type { Clip } from '../api/schemas';
import { QueryError, SectionTitle } from '../components/states';
import { useEventCtx } from './EventLayout';

const REASON: Record<string, string> = {
  too_long: 'Over the 15-second limit.',
  too_large: 'Over 200 MB.',
  unreadable: 'The file could not be read as video.',
  no_video_stream: 'No video stream in the file.',
  upload_missing: 'The upload never arrived.',
  size_mismatch: 'The file arrived incomplete.',
};

export default function ClipsPage() {
  const { orgId, eventId } = useEventCtx();
  const [status, setStatus] = useState('all');
  const [excluded, setExcluded] = useState('all');
  const clips = useClips(orgId, eventId, { status, excluded });
  const toggle = useToggleExclude(orgId, eventId);
  const [playing, setPlaying] = useState<Clip | null>(null);

  return (
    <div className="flex flex-col gap-6">
      <SectionTitle aside={clips.data ? `${clips.data.total} shown` : undefined}>
        Clips
      </SectionTitle>
      <div className="flex flex-wrap gap-3">
        <Segmented
          label="Status"
          value={status}
          onValueChange={setStatus}
          options={[
            { value: 'all', label: 'All' },
            { value: 'ready', label: 'Ready' },
            { value: 'probing', label: 'Checking' },
            { value: 'rejected', label: 'Rejected' },
          ]}
        />
        <Segmented
          label="Excluded"
          value={excluded}
          onValueChange={setExcluded}
          options={[
            { value: 'all', label: 'Any' },
            { value: 'false', label: 'Included' },
            { value: 'true', label: 'Excluded' },
          ]}
        />
      </div>
      {clips.isPending ? (
        <div
          className="grid gap-3 [grid-template-columns:repeat(auto-fill,minmax(min(150px,100%),1fr))]"
          aria-busy="true"
        >
          {Array.from({ length: 12 }, (_, i) => (
            <Skeleton key={i} className="aspect-[9/17] rounded-lg" />
          ))}
        </div>
      ) : clips.isError ? (
        <QueryError what="the clips" error={clips.error} onRetry={() => void clips.refetch()} />
      ) : clips.data.items.length === 0 ? (
        status === 'all' && excluded === 'all' ? (
          <EmptyState
            title="No clips yet"
            action={
              <Button asChild>
                <Link to="../link" relative="path">
                  Show the QR code
                </Link>
              </Button>
            }
          >
            Put the QR code on the screens and the first ones arrive in minutes.
          </EmptyState>
        ) : (
          <EmptyState
            title="No clips match these filters"
            action={
              <Button
                variant="secondary"
                onClick={() => {
                  setStatus('all');
                  setExcluded('all');
                }}
              >
                Show all clips
              </Button>
            }
          />
        )
      ) : (
        <ul className="m-0 grid list-none gap-3 p-0 [grid-template-columns:repeat(auto-fill,minmax(min(150px,100%),1fr))]">
          {clips.data.items.map((c) => (
            <li key={c.id} className="min-w-0">
              <ClipTile
                clip={{
                  id: c.id,
                  index: c.index,
                  durationS: c.durationS,
                  status:
                    c.status === 'ready'
                      ? 'ready'
                      : c.status === 'rejected'
                        ? 'rejected'
                        : c.status === 'pending_upload'
                          ? 'uploading'
                          : 'probing',
                  rejectReason: c.rejectReason ? (REASON[c.rejectReason] ?? c.rejectReason) : null,
                  excluded: c.excluded,
                  contributors: c.contributorInitials,
                  thumbUrl: c.thumbUrl,
                }}
                onToggleExclude={() => toggle.mutate({ clipId: c.id, excluded: !c.excluded })}
                onPlay={() => setPlaying(c)}
              />
            </li>
          ))}
        </ul>
      )}
      <Dialog open={!!playing} onOpenChange={(o) => !o && setPlaying(null)}>
        {playing ? (
          <DialogContent
            title={`Clip ${playing.index}`}
            description={`${playing.filename}${playing.durationS ? `, ${Math.round(playing.durationS)} seconds` : ''}`}
          >
            {playing.thumbUrl ? (
              <video
                className="aspect-[9/16] max-h-[70dvh] w-full rounded-md bg-wine-950 object-contain"
                controls
                playsInline
                poster={playing.thumbUrl}
              />
            ) : (
              <p className="rounded-md bg-muted p-4 text-sm text-muted-foreground">
                The video plays here from a presigned link once the API serves clip media. The demo
                data has no video files.
              </p>
            )}
          </DialogContent>
        ) : null}
      </Dialog>
    </div>
  );
}
