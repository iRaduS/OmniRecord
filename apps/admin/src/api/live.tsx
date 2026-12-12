import { toast } from '@omnirecord/ui';
import { useQueryClient, type QueryClient } from '@tanstack/react-query';
import { useEffect, useRef, useState, type ReactNode } from 'react';
import { Outlet, useLocation, useNavigate, useParams } from 'react-router-dom';
import { isDemo, streamEvents } from './client';
import { LiveContext, markLive, type LiveStatus } from './liveState';
import { qk } from './queries';

type Topic = 'clips' | 'event' | 'jobs' | 'personas' | 'links' | 'renders' | 'events' | 'members';
type Notice =
  | { kind: 'clips_received'; count: number }
  | { kind: 'personas_ready' }
  | { kind: 'member_joined'; name: string };
interface Change {
  eventId?: string;
  topics: Topic[];
  notice?: Notice;
}

function refetchEvent(qc: QueryClient, orgId: string, eventId: string, topics: Topic[]) {
  const base = ['orgs', orgId, 'events', eventId] as const;
  for (const t of topics) {
    if (t === 'event')
      void qc.invalidateQueries({ queryKey: qk.event(orgId, eventId), exact: true });
    else if (t === 'clips') void qc.invalidateQueries({ queryKey: [...base, 'clips'] });
    else if (t === 'jobs') void qc.invalidateQueries({ queryKey: qk.jobs(orgId, eventId) });
    else if (t === 'personas') void qc.invalidateQueries({ queryKey: qk.personas(orgId, eventId) });
    else if (t === 'links') void qc.invalidateQueries({ queryKey: qk.links(orgId, eventId) });
    else if (t === 'renders') {
      void qc.invalidateQueries({ queryKey: qk.renders(orgId, eventId) });
      void qc.invalidateQueries({ queryKey: ['orgs', orgId, 'renders'] });
    }
  }
}

function artistName(qc: QueryClient, orgId: string, eventId: string): string | null {
  const list = qc.getQueryData<{ items: { id: string; artist: { name: string } }[] }>(
    qk.events(orgId),
  );
  const detail = qc.getQueryData<{ artist?: { name: string } }>(qk.event(orgId, eventId));
  return list?.items.find((e) => e.id === eventId)?.artist.name ?? detail?.artist?.name ?? null;
}

/**
 * One server-sent events stream per tab for the whole org (`GET /orgs/:orgId/live`). It refetches
 * whatever changed on any screen of the org, refetches everything after a reconnect in case it
 * missed something, and turns notices into toasts unless you're already looking at that screen.
 * Reconnects with backoff; while it is down, the screens fall back to polling.
 */
export function LiveOrgProvider({ orgId, children }: { orgId: string; children: ReactNode }) {
  const qc = useQueryClient();
  const nav = useNavigate();
  const loc = useLocation();
  const path = useRef(loc.pathname);
  path.current = loc.pathname;
  const demo = isDemo();
  const [status, setStatus] = useState<LiveStatus>(demo ? 'off' : 'connecting');

  useEffect(() => {
    if (demo || !orgId) return;
    const abort = new AbortController();
    const all = () => void qc.invalidateQueries({ queryKey: ['orgs', orgId] });

    const notify = (eventId: string | undefined, n: Notice) => {
      const at = (tab: string) => `/o/${orgId}/events/${eventId}/${tab}`;
      if (n.kind === 'clips_received' && eventId) {
        if (path.current === at('clips')) return;
        const who = artistName(qc, orgId, eventId);
        toast.success(
          `${n.count} new ${n.count === 1 ? 'clip' : 'clips'}${who ? ` for ${who}` : ''}`,
          { action: { label: 'View', onClick: () => nav(at('clips')) } },
        );
      } else if (n.kind === 'personas_ready' && eventId) {
        if (path.current === at('personas')) return;
        const who = artistName(qc, orgId, eventId);
        toast.success(`Personas are ready${who ? ` for ${who}` : ''}`, {
          action: { label: 'View', onClick: () => nav(at('personas')) },
        });
      } else if (n.kind === 'member_joined') {
        if (path.current === `/o/${orgId}/members`) return;
        toast.success(`${n.name} joined`, {
          action: { label: 'Members', onClick: () => nav(`/o/${orgId}/members`) },
        });
      }
    };

    const handle = (c: Change) => {
      if (c.topics.includes('events')) void qc.invalidateQueries({ queryKey: qk.events(orgId) });
      if (c.topics.includes('members')) {
        void qc.invalidateQueries({ queryKey: qk.members(orgId) });
        void qc.invalidateQueries({ queryKey: qk.invitations(orgId) });
        void qc.invalidateQueries({ queryKey: qk.me });
      }
      if (c.eventId) refetchEvent(qc, orgId, c.eventId, c.topics);
      if (c.notice) notify(c.eventId, c.notice);
    };

    let attempt = 0;
    void (async () => {
      while (!abort.signal.aborted) {
        try {
          await streamEvents(
            `/orgs/${orgId}/live`,
            (event, data) => {
              if (event === 'ready') {
                if (attempt > 0) all();
                attempt = 0;
                markLive(orgId, true);
                setStatus('live');
              } else if (event === 'change') handle(data as Change);
            },
            abort.signal,
          );
        } catch {
          /* dropped: fall back to polling, wait and reconnect */
        }
        markLive(orgId, false);
        if (abort.signal.aborted) return;
        all(); // restarts the polling fallbacks while the stream is down
        attempt += 1;
        setStatus('reconnecting');
        await new Promise((r) => setTimeout(r, Math.min(15_000, 1000 * 2 ** Math.min(attempt, 4))));
      }
    })();
    return () => {
      abort.abort();
      markLive(orgId, false);
    };
  }, [demo, orgId, qc, nav]);

  return <LiveContext.Provider value={status}>{children}</LiveContext.Provider>;
}

/** Every `/o/:orgId/*` screen shares the org's one live stream. */
export function OrgLayout() {
  const { orgId = '' } = useParams();
  return (
    <LiveOrgProvider orgId={orgId}>
      <Outlet />
    </LiveOrgProvider>
  );
}
