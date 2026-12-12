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
import { useClipMedia, useClips, useToggleExclude } from '../api/queries';
import type { Clip } from '@omnirecord/contracts';
import { AddClipsButton, ClipUploadPanel } from '../components/AddClips';
import { LiveBadge, QueryError, SectionTitle } from '../components/states';
import { useClipUploads } from '../components/useClipUploads';
import { CLIP_REJECT_TEXT } from '../lib';
import { useEventCtx } from './EventLayout';

export default function ClipsPage() {
  const { orgId, eventId, live } = useEventCtx();
  const [status, setStatus] = useState('all');
  const [excluded, setExcluded] = useState('all');
  const clips = useClips(orgId, eventId, { status, excluded });
  const toggle = useToggleExclude(orgId, eventId);
  const uploads = useClipUploads(orgId, eventId);
  const [playing, setPlaying] = useState<Clip | null>(null);

  return (
    <div className="flex flex-col gap-6">
      <SectionTitle
        aside={
          <span className="inline-flex items-center gap-4">
            <LiveBadge status={live} />
            {clips.data ? <span>{clips.data.total} shown</span> : null}
          </span>
        }
      >
        Clips
      </SectionTitle>
      <div className="flex flex-wrap items-center gap-3">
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
        <div className="ml-auto">
          <AddClipsButton onFiles={(files) => void uploads.add(files)} />
        </div>
      </div>
      <ClipUploadPanel
        items={uploads.items}
        busy={uploads.busy}
        onRetry={(key) => void uploads.retry(key)}
        onClear={uploads.clear}
      />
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
              <div className="flex flex-wrap justify-center gap-3">
                <Button asChild>
                  <Link to="../link" relative="path">
                    Show the QR code
                  </Link>
                </Button>
                <AddClipsButton
                  label="Add clips yourself"
                  onFiles={(files) => void uploads.add(files)}
                />
              </div>
            }
          >
            Put the QR code on the screens and the first ones arrive in minutes. Have clips already?
            Add them here.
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
                  rejectReason: c.rejectReason
                    ? (CLIP_REJECT_TEXT[c.rejectReason] ?? c.rejectReason)
                    : null,
                  excluded: c.excluded,
                  contributors: c.contributorInitials,
                  addedBy: c.source === 'organizer' ? (c.addedBy ?? 'Team') : null,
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
            <ClipPlayer orgId={orgId} clip={playing} />
          </DialogContent>
        ) : null}
      </Dialog>
    </div>
  );
}

/** Plays the proxy (or the original) from a presigned link; demo data has stills only. */
function ClipPlayer({ orgId, clip }: { orgId: string; clip: Clip }) {
  const media = useClipMedia(orgId, clip.status === 'ready' ? clip.id : null);
  const poster = media.data?.thumbUrl ?? clip.thumbUrl ?? undefined;
  if (media.data?.url)
    return (
      <video
        src={media.data.url}
        poster={poster}
        controls
        autoPlay
        playsInline
        className="aspect-[9/16] max-h-[60dvh] w-full rounded-md bg-wine-950 object-contain"
      >
        <track kind="captions" />
      </video>
    );
  return (
    <>
      {clip.thumbUrl ? (
        <img
          src={clip.thumbUrl}
          alt={`Still from clip ${clip.index}`}
          className="aspect-[9/16] max-h-[60dvh] w-full rounded-md bg-wine-950 object-cover"
        />
      ) : null}
      <p className="rounded-md bg-muted p-4 text-sm text-muted-foreground">
        {media.isPending && clip.status === 'ready'
          ? 'Loading the clip…'
          : clip.status !== 'ready'
            ? 'The clip plays here once it has been checked.'
            : 'The demo data has stills, not video files.'}
      </p>
    </>
  );
}
