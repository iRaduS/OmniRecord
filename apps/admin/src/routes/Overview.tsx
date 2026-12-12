import { Button, Chip, Progress, Why, cn, fmtTime } from '@omnirecord/ui';
import { Check, Circle, LoaderCircle } from 'lucide-react';
import { useRef, type ReactNode } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { TRACK_UPLOAD_LIMITS, type Track } from '@omnirecord/contracts';
import { useGenerate, useMe } from '../api/queries';
import { useSongUploads } from '../components/useSongUpload';
import { useEventCtx } from './EventLayout';

type ItemState = 'done' | 'waiting' | 'todo';

function Item({
  state,
  title,
  detail,
  action,
}: {
  state: ItemState;
  title: string;
  detail: ReactNode;
  action?: ReactNode;
}) {
  return (
    <li className="flex flex-wrap items-center gap-4 border-t border-border py-4 first:border-t-0">
      <span
        className={cn(
          'grid size-9 shrink-0 place-items-center rounded-full',
          state === 'done' && 'bg-success text-card',
          state === 'waiting' && 'bg-link-soft text-link',
          state === 'todo' &&
            'text-muted-foreground shadow-[inset_0_0_0_1.5px_var(--border-strong)]',
        )}
      >
        {state === 'done' ? (
          <Check className="size-5" strokeWidth={2.5} aria-hidden />
        ) : state === 'waiting' ? (
          <LoaderCircle className="size-5 animate-spin" aria-hidden />
        ) : (
          <Circle className="size-3" aria-hidden />
        )}
      </span>
      <div className="flex min-w-0 flex-1 flex-col gap-0.5">
        <span className="text-sm font-semibold">
          {title}
          <span className="sr-only">
            : {state === 'done' ? 'done' : state === 'waiting' ? 'in progress' : 'to do'}
          </span>
        </span>
        <span className="text-sm text-muted-foreground">{detail}</span>
      </div>
      {action}
    </li>
  );
}

function Stat({ label, value, why }: { label: string; value: number; why: ReactNode }) {
  return (
    <div className="flex flex-col gap-1 rounded-lg bg-card p-[22px] shadow-e1">
      <span className="text-sm text-muted-foreground">{label}</span>
      <Why
        label={`${label}: ${value}. Why?`}
        title={label}
        trigger={
          <span className="font-display text-score-sm font-black leading-none font-tall tabular">
            {value}
          </span>
        }
      >
        {why}
      </Why>
    </div>
  );
}

const SONG_NOTE: Record<Track['status'], string> = {
  pending_upload: ' · didn’t arrive',
  uploaded: ' · checking…',
  probing: ' · checking…',
  ready: '',
  rejected: ' · couldn’t be read as audio',
};

export default function Overview() {
  const { orgId, eventId, event } = useEventCtx();
  const nav = useNavigate();
  const generate = useGenerate(orgId, eventId);
  const songs = useSongUploads(orgId, eventId);
  const songInput = useRef<HTMLInputElement>(null);
  const me = useMe();
  const role = me.data?.memberships.find((m) => m.orgId === orgId)?.role;
  const canEdit = role === 'owner' || role === 'admin';
  const kept = event.tracks.filter((t) => t.status !== 'rejected');
  const free = TRACK_UPLOAD_LIMITS.maxTracks - kept.length;
  const eventBusy = event.status === 'rendering' || event.status === 'scoring';
  const songsReady = kept.length > 0 && kept.every((t) => t.status === 'ready') && !songs.busy;
  const songsWaiting =
    songs.busy || kept.some((t) => t.status === 'uploaded' || t.status === 'probing');
  const min = event.rules.minReadyClips;
  const ready = event.counts.readyClips;
  const items: {
    state: ItemState;
    ok: boolean;
    title: string;
    detail: ReactNode;
    action?: ReactNode;
    reason: string;
  }[] = [
    {
      title: 'Artist and songs',
      ok: songsReady,
      state: songsWaiting ? 'waiting' : songsReady ? 'done' : 'todo',
      detail:
        !event.tracks.length && !songs.busy ? (
          `Upload the songs the mashup is built on: up to ${TRACK_UPLOAD_LIMITS.maxTracks}, WAV, FLAC, MP3 or M4A, up to 200 MB each.`
        ) : (
          <span className="flex flex-col gap-2">
            {event.tracks.map((t) => (
              <span key={t.id} className="flex flex-wrap items-center gap-x-3 gap-y-1">
                <span className={cn('tabular', t.status === 'ready' && 'text-foreground')}>
                  {t.filename}
                  {t.durationS ? `, ${fmtTime(t.durationS)}` : ''}
                  {SONG_NOTE[t.status]}
                </span>
                {canEdit && !eventBusy ? (
                  <Button
                    variant="link"
                    size="sm"
                    loading={songs.removing === t.id}
                    loadingLabel={`Removing ${t.filename}`}
                    onClick={() => void songs.remove(t.id, t.filename)}
                  >
                    Remove
                  </Button>
                ) : null}
              </span>
            ))}
            {songs.uploads.map((u) => (
              <span key={u.key} className="flex flex-col gap-1">
                <span className="tabular">
                  Uploading {u.filename}, {Math.round(u.progress * 100)}%
                </span>
                <Progress
                  value={Math.round(u.progress * 100)}
                  label={`Upload of ${u.filename}`}
                  className="max-w-[320px]"
                />
              </span>
            ))}
            {kept.length > 1 ? (
              <span>OmniMix-1 orders the songs and mixes the transitions.</span>
            ) : null}
          </span>
        ),
      action:
        canEdit && !eventBusy ? (
          <>
            <input
              ref={songInput}
              type="file"
              multiple
              accept="audio/wav,audio/x-wav,audio/flac,audio/mpeg,audio/mp4,audio/x-m4a,.wav,.flac,.mp3,.m4a"
              className="sr-only"
              tabIndex={-1}
              aria-hidden
              onChange={(e) => {
                const files = Array.from(e.target.files ?? []);
                if (files.length) void songs.add(files, free);
                e.target.value = '';
              }}
            />
            <Button
              variant="secondary"
              size="sm"
              className="h-11"
              disabled={free - songs.uploads.length <= 0}
              onClick={() => songInput.current?.click()}
            >
              {kept.length ? 'Add songs' : 'Upload songs'}
            </Button>
          </>
        ) : undefined,
      reason: songsWaiting ? 'wait for the song checks' : 'upload a song',
    },
    {
      title: 'Upload link live',
      ok: event.link?.status === 'active',
      state: event.link?.status === 'active' ? 'done' : 'todo',
      detail: event.link
        ? event.link.status === 'active'
          ? 'Fans can add clips now.'
          : `The link is ${event.link.status}.`
        : 'Create the link and put the QR code on the screens.',
      action: (
        <Button asChild variant="secondary" size="sm" className="h-11">
          <Link to="link">{event.link ? 'Show QR code' : 'Create link'}</Link>
        </Button>
      ),
      reason: 'publish the upload link',
    },
    {
      title: 'Personas ready',
      ok: event.personaStatus === 'ready' || event.personaStatus === 'fallback',
      state:
        event.personaStatus === 'pending'
          ? 'waiting'
          : event.personaStatus === 'failed' || event.personaStatus === 'none'
            ? 'todo'
            : 'done',
      action:
        event.personaStatus === 'none' || event.personaStatus === 'failed' ? (
          <Button asChild variant="secondary" size="sm" className="h-11">
            <Link to="personas">
              {event.personaStatus === 'none' ? 'Build personas' : 'Try again'}
            </Link>
          </Button>
        ) : undefined,
      detail:
        event.personaStatus === 'none' ? (
          `Built from ${event.artist.name}'s public profiles, on the Personas tab.`
        ) : event.personaStatus === 'pending' ? (
          'Reading the fan base…'
        ) : event.personaStatus === 'fallback' ? (
          <span className="inline-flex flex-wrap items-center gap-2">
            <Chip tone="warning">Default personas</Chip> Built without fan-base data.
          </span>
        ) : event.personaStatus === 'failed' ? (
          'Ingestion failed. Start it again from the Personas tab.'
        ) : (
          'Built from the fan base.'
        ),
      reason:
        event.personaStatus === 'none' || event.personaStatus === 'failed'
          ? 'build the personas'
          : 'wait for the personas',
    },
    {
      title: `${min} ready clips`,
      ok: ready >= min,
      state: ready >= min ? 'done' : ready > 0 ? 'waiting' : 'todo',
      detail: (
        <span className="flex flex-col gap-2">
          <span className="tabular">
            {ready} of {min} ready{ready < min ? `, ${min - ready} to go` : ''}
            {event.counts.excludedClips ? `, ${event.counts.excludedClips} excluded` : ''}
          </span>
          <Progress
            value={Math.min(ready, min)}
            max={min}
            label="Ready clips"
            className="max-w-[320px]"
          />
        </span>
      ),
      reason: `collect ${Math.max(0, min - ready)} more ready clips`,
    },
  ];
  const blockers = items.filter((i) => !i.ok);
  const running =
    event.latestRender && !['completed', 'failed', 'cancelled'].includes(event.latestRender.status);

  return (
    <div className="flex flex-col gap-[30px]">
      <div className="grid gap-4 [grid-template-columns:repeat(auto-fit,minmax(min(200px,100%),1fr))]">
        <Stat
          label="Clips"
          value={event.counts.clips}
          why={
            <p>
              Every clip fans sent through the link or your team added on the Clips tab: ready,
              checking or rejected.
            </p>
          }
        />
        <Stat
          label="Ready clips"
          value={ready}
          why={
            <p>
              Checked on the server: a readable video of at most 15 seconds, and not excluded by
              your team.
            </p>
          }
        />
        <Stat
          label="Fans"
          value={event.counts.contributors}
          why={
            <p>
              Everyone named in a submission. Groups count each person once; all of them are
              credited.
            </p>
          }
        />
        <Stat
          label="Submissions"
          value={event.counts.submissions}
          why={<p>One submission is one visit to the upload page, with up to 10 clips.</p>}
        />
      </div>

      <section
        aria-labelledby="gen-h"
        className="grid gap-6 rounded-xl bg-card p-[26px] shadow-e1 lg:grid-cols-[1fr_320px]"
      >
        <div className="flex flex-col gap-2">
          <h2
            id="gen-h"
            className="font-display text-display-sm font-extrabold font-wider tracking-[-0.02em]"
          >
            Before you generate
          </h2>
          <ul className="m-0 list-none p-0">
            {items.map((i) => (
              <Item
                key={i.title}
                state={i.state}
                title={i.title}
                detail={i.detail}
                action={i.action}
              />
            ))}
          </ul>
        </div>
        <div className="flex flex-col justify-center gap-4 rounded-md bg-muted p-6">
          <p className="text-sm">
            Generate sends the ready clips and the songs to OmniMix-1. The Swarm then scores every
            candidate; it takes a few minutes.
          </p>
          {running ? (
            <Button asChild size="lg">
              <Link to="renders">Watch the Swarm</Link>
            </Button>
          ) : (
            <Button
              size="lg"
              disabled={blockers.length > 0}
              aria-describedby={blockers.length ? 'gen-reason' : undefined}
              loading={generate.isPending}
              loadingLabel="Starting the render"
              onClick={() => generate.mutate(undefined, { onSuccess: () => nav('renders') })}
            >
              {event.latestRender ? 'Generate again' : 'Generate'}
            </Button>
          )}
          {blockers.length > 0 && !running ? (
            <p id="gen-reason" className="text-sm text-muted-foreground">
              To generate, {blockers.map((b) => b.reason).join(', then ')}.
            </p>
          ) : null}
          {event.status === 'review' || event.status === 'completed' ? (
            <Link
              to="results"
              className="text-sm font-semibold text-link underline-offset-4 hover:underline"
            >
              See the results
            </Link>
          ) : null}
        </div>
      </section>
    </div>
  );
}
