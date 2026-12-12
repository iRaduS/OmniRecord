import { ErrorState, Skeleton, pillTabClass } from '@omnirecord/ui';
import { NavLink, Outlet, useOutletContext, useParams } from 'react-router-dom';
import type { EventDetail } from '@omnirecord/contracts';
import { useLiveEvent, type LiveStatus } from '../api/live';
import { useEvent } from '../api/queries';
import { errorMessage } from '../api/client';
import { AppShell } from '../components/AppShell';
import { eventDate } from '../lib';

export interface EventCtx {
  orgId: string;
  eventId: string;
  event: EventDetail;
  /** The push channel that keeps these screens current (`off` on demo data). */
  live: LiveStatus;
}
export const useEventCtx = () => useOutletContext<EventCtx>();

const TABS = [
  ['', 'Overview'],
  ['link', 'Upload link'],
  ['clips', 'Clips'],
  ['personas', 'Personas'],
  ['renders', 'Renders'],
  ['results', 'Results'],
  ['jobs', 'Jobs'],
] as const;

/** Event header (venue, city, date; artist name display-lg wide) and pill tabs. Tabs switch instantly. */
export function EventLayout() {
  const { orgId = '', eventId = '' } = useParams();
  const event = useEvent(orgId, eventId);
  const live = useLiveEvent(orgId, eventId);
  return (
    <AppShell orgId={orgId}>
      {event.isPending ? (
        <div className="flex flex-col gap-4" aria-busy="true">
          <Skeleton className="h-5 w-56" />
          <Skeleton className="h-12 w-80" />
          <Skeleton className="h-10 w-full max-w-[640px] rounded-full" />
        </div>
      ) : event.isError ? (
        <ErrorState
          title="Couldn't load this event."
          reason={errorMessage(event.error)}
          onRetry={() => void event.refetch()}
        />
      ) : (
        <>
          <div className="flex flex-col gap-[18px]">
            {event.data.coverUrl ? (
              <div className="relative isolate flex min-h-[176px] flex-col justify-end overflow-hidden rounded-xl bg-wine-950 px-6 pb-6 pt-16 md:min-h-[208px] md:px-8">
                <img
                  src={event.data.coverUrl}
                  alt=""
                  className="absolute inset-0 -z-10 size-full object-cover"
                />
                {/* Fixed wine scrim (not themed): white text needs the same ground in light and dark. */}
                <div
                  aria-hidden
                  className="absolute inset-0 -z-10 bg-gradient-to-t from-wine-950/90 via-wine-950/55 to-wine-950/10"
                />
                <span className="text-sm text-wine-100">
                  {event.data.venue}, {event.data.city}, {eventDate(event.data.startsAt)}
                </span>
                <h1 className="font-display text-[40px] font-black leading-[1.04] font-wide tracking-[-0.035em] text-white sm:text-display-lg">
                  {event.data.artist.name}
                </h1>
              </div>
            ) : (
              <div className="flex flex-col gap-1">
                <span className="text-sm text-muted-foreground">
                  {event.data.venue}, {event.data.city}, {eventDate(event.data.startsAt)}
                </span>
                <h1 className="font-display text-[40px] font-black leading-[1.04] font-wide tracking-[-0.035em] sm:text-display-lg">
                  {event.data.artist.name}
                </h1>
              </div>
            )}
            <nav aria-label="Event" className="relative -mx-5 overflow-x-auto px-5 md:mx-0 md:px-0">
              <ul className="m-0 flex w-max list-none gap-1.5 p-1">
                {TABS.map(([path, label]) => (
                  <li key={label}>
                    <NavLink to={path} end className={pillTabClass}>
                      {label}
                    </NavLink>
                  </li>
                ))}
              </ul>
            </nav>
          </div>
          <Outlet context={{ orgId, eventId, event: event.data, live } satisfies EventCtx} />
        </>
      )}
    </AppShell>
  );
}
