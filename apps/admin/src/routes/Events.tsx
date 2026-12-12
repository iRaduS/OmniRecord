import { Card, Chip, EmptyState, Button, Mark, Skeleton } from '@omnirecord/ui';
import { useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { Plus } from 'lucide-react';
import { useEvents, useMe } from '../api/queries';
import { AppShell } from '../components/AppShell';
import { CreateEventDialog } from '../components/CreateEventDialog';
import { QueryError, SectionTitle } from '../components/states';
import { STATUS_LABEL, STATUS_TONE, eventDate } from '../lib';

const PERSONA_TEXT = {
  none: 'Not built yet',
  pending: 'Reading the fan base…',
  ready: 'Personas ready',
  fallback: 'Default personas',
  failed: 'Personas failed',
} as const;

export function EventsPage() {
  const { orgId = '' } = useParams();
  const events = useEvents(orgId);
  const me = useMe();
  const role = me.data?.memberships.find((m) => m.orgId === orgId)?.role;
  const canCreate = role === 'owner' || role === 'admin';
  const [creating, setCreating] = useState(false);
  const createButton = (variant: 'primary' | 'secondary') => (
    <Button
      variant={variant}
      disabled={!canCreate}
      title={canCreate ? undefined : 'Only admins and owners create events'}
      onClick={() => setCreating(true)}
    >
      {variant === 'secondary' ? <Plus aria-hidden /> : null}
      Create event
    </Button>
  );
  return (
    <AppShell orgId={orgId}>
      <div className="flex flex-col gap-1 pt-4">
        <h1 className="font-display text-display-lg font-black font-wide tracking-[-0.035em]">
          Events
        </h1>
      </div>
      <SectionTitle aside={createButton('secondary')}>Your events</SectionTitle>
      {events.isPending ? (
        <div
          className="grid gap-4 [grid-template-columns:repeat(auto-fill,minmax(min(320px,100%),1fr))]"
          aria-busy="true"
        >
          {[0, 1, 2].map((i) => (
            <Skeleton key={i} className="h-[188px] rounded-lg" />
          ))}
        </div>
      ) : events.isError ? (
        <QueryError
          what="your events"
          error={events.error}
          onRetry={() => void events.refetch()}
          retrying={events.isFetching}
        />
      ) : events.data.items.length === 0 ? (
        <EmptyState title="Create your first event" action={createButton('primary')}>
          An event gets its own upload link and QR code. Fans add clips; the Swarm picks the edit.
        </EmptyState>
      ) : (
        <ul className="m-0 grid list-none gap-4 p-0 [grid-template-columns:repeat(auto-fill,minmax(min(320px,100%),1fr))]">
          {events.data.items.map((e) => (
            <li key={e.id} className="min-w-0">
              <Card interactive className="group relative flex h-full flex-col gap-4 p-[14px]">
                <div className="aspect-[16/9] overflow-hidden rounded-md bg-muted">
                  {e.coverUrl ? (
                    <img
                      src={e.coverUrl}
                      alt=""
                      loading="lazy"
                      className="size-full object-cover transition-transform duration-(--duration-slow) ease-out group-hover:scale-[1.03]"
                    />
                  ) : (
                    <div className="grid size-full place-items-center text-center">
                      <span className="flex flex-col items-center gap-2 text-sm text-muted-foreground">
                        <Mark size={32} variant="violet" />
                        The first fan clip becomes the cover.
                      </span>
                    </div>
                  )}
                </div>
                <div className="flex items-start justify-between gap-3 px-2">
                  <div className="flex min-w-0 flex-col gap-1">
                    <span className="text-sm text-muted-foreground">
                      {e.venue}, {e.city}, {eventDate(e.startsAt)}
                    </span>
                    <h2 className="font-display text-display-sm font-extrabold font-wider tracking-[-0.02em]">
                      <Link
                        to={`/o/${orgId}/events/${e.id}`}
                        className="rounded-xs after:absolute after:inset-0 after:rounded-lg"
                      >
                        {e.artist.name}
                      </Link>
                    </h2>
                    <span className="text-sm text-foreground">{e.title}</span>
                  </div>
                  <Chip tone={STATUS_TONE[e.status]}>{STATUS_LABEL[e.status]}</Chip>
                </div>
                <dl className="mt-auto grid grid-cols-2 gap-3 px-2 pb-2 text-sm">
                  <div className="flex flex-col">
                    <dt className="text-muted-foreground">Clips</dt>
                    <dd className="font-display text-[28px] font-black leading-none font-tall tabular">
                      {e.counts.clips}
                    </dd>
                  </div>
                  <div className="flex flex-col">
                    <dt className="text-muted-foreground">Personas</dt>
                    <dd className="pt-1 font-medium">{PERSONA_TEXT[e.personaStatus]}</dd>
                  </div>
                </dl>
              </Card>
            </li>
          ))}
        </ul>
      )}
      <CreateEventDialog orgId={orgId} open={creating} onOpenChange={setCreating} />
    </AppShell>
  );
}
