import { EyeOff, LoaderCircle, Play, Undo2, Upload } from 'lucide-react';
import { ConcertFrame } from '../brand/ConcertFrame';
import { Chip } from '../components/chip';
import { cn } from '../lib/cn';
import { fmtSeconds } from '../lib/format';

export type ClipStatus = 'uploading' | 'probing' | 'ready' | 'rejected';

export interface ClipTileData {
  id: string;
  index: number;
  durationS: number | null;
  status: ClipStatus;
  rejectReason?: string | null;
  excluded: boolean;
  contributors: string[];
  /** Added by someone on the team from the dashboard (their name): shown instead of fan initials. */
  addedBy?: string | null;
  thumbUrl?: string | null;
}

/**
 * ClipTile (admin grid): thumbnail, duration, contributor initials (or the team member who added it),
 * status chip, exclude toggle. Excluded tiles dim with an "Excluded" chip and an Undo. Exclude is
 * optimistic.
 */
export function ClipTile({
  clip,
  onToggleExclude,
  onPlay,
  canEdit = true,
}: {
  clip: ClipTileData;
  onToggleExclude?: () => void;
  onPlay?: () => void;
  canEdit?: boolean;
}) {
  const label = `Clip ${clip.index}${clip.durationS ? `, ${Math.round(clip.durationS)} seconds` : ''}`;
  const playable = clip.status === 'ready' && !!onPlay;
  return (
    <article
      aria-label={label}
      className="flex min-w-0 flex-col gap-2.5 rounded-lg bg-card p-2.5 shadow-e1"
    >
      <div
        className={cn(
          'relative aspect-[9/14] overflow-hidden rounded-md bg-wine-950 transition-opacity duration-(--duration-fast)',
          clip.excluded && 'opacity-40 saturate-50',
        )}
      >
        {clip.thumbUrl ? (
          <img
            src={clip.thumbUrl}
            alt=""
            className="absolute inset-0 size-full object-cover"
            loading="lazy"
          />
        ) : (
          <ConcertFrame
            seed={clip.index * 7 + 3}
            w={180}
            h={280}
            phones={1}
            artist={clip.index % 3 !== 0}
            className="absolute inset-0"
          />
        )}
        {playable ? (
          <button
            type="button"
            onClick={onPlay}
            aria-label={`Play ${label}`}
            className="absolute inset-0 grid place-items-center bg-transparent text-white opacity-0 transition-opacity duration-(--duration-fast) hover:opacity-100 focus-visible:opacity-100"
          >
            <span className="grid size-11 place-items-center rounded-full bg-white text-lilac-900">
              <Play className="size-5 translate-x-px fill-current" aria-hidden />
            </span>
          </button>
        ) : null}
        {clip.durationS != null && (
          <span className="pointer-events-none absolute bottom-2 right-2 rounded-full bg-wine-950/75 px-2 py-0.5 text-xs text-white tabular">
            {fmtSeconds(clip.durationS)}
          </span>
        )}
        {(clip.status === 'uploading' || clip.status === 'probing') && (
          <span className="absolute inset-0 grid place-items-center bg-wine-950/50">
            <LoaderCircle className="size-6 animate-spin text-white" aria-hidden />
          </span>
        )}
      </div>
      <div className="flex min-h-11 flex-wrap items-center gap-1.5 px-0.5">
        <StatusChip clip={clip} />
        {clip.addedBy ? (
          <span
            className="ml-auto inline-flex min-w-0 items-center gap-1 text-xs text-muted-foreground"
            title={`Added by ${clip.addedBy}`}
          >
            <Upload className="size-3.5 shrink-0" aria-hidden />
            <span className="truncate">
              <span className="sr-only">Added by </span>
              {clip.addedBy.split(/\s+/)[0]}
            </span>
          </span>
        ) : (
          <span
            className="ml-auto flex -space-x-1.5"
            aria-label={`Filmed by ${clip.contributors.join(', ')}`}
            role="img"
          >
            {clip.contributors.slice(0, 3).map((n) => (
              <span
                key={n}
                className="grid size-7 place-items-center rounded-full bg-muted text-xs font-semibold text-foreground ring-2 ring-card"
                aria-hidden
              >
                {n}
              </span>
            ))}
          </span>
        )}
      </div>
      {clip.status === 'rejected' && clip.rejectReason ? (
        <p className="px-0.5 text-xs text-muted-foreground">{clip.rejectReason}</p>
      ) : null}
      {canEdit && clip.status === 'ready' && onToggleExclude ? (
        <button
          type="button"
          onClick={onToggleExclude}
          aria-pressed={clip.excluded}
          className="inline-flex h-11 items-center justify-center gap-1.5 rounded-full text-sm font-medium text-foreground hover:bg-muted [&_svg]:size-4"
        >
          {clip.excluded ? <Undo2 aria-hidden /> : <EyeOff aria-hidden />}
          {clip.excluded ? 'Include again' : 'Exclude'}
        </button>
      ) : null}
    </article>
  );
}

function StatusChip({ clip }: { clip: ClipTileData }) {
  if (clip.excluded) return <Chip tone="neutral">Excluded</Chip>;
  switch (clip.status) {
    case 'uploading':
      return <Chip tone="live">Uploading</Chip>;
    case 'probing':
      return <Chip tone="live">Checking</Chip>;
    case 'ready':
      return <Chip tone="success">Ready</Chip>;
    case 'rejected':
      return <Chip tone="danger">Rejected</Chip>;
  }
}
