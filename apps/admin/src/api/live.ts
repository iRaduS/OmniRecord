import { useQueryClient } from '@tanstack/react-query';
import { useEffect, useState } from 'react';
import { isDemo, streamEvents } from './client';
import { qk } from './queries';

export type LiveStatus = 'off' | 'connecting' | 'live' | 'reconnecting';
type Topic = 'clips' | 'event' | 'jobs' | 'personas' | 'links' | 'renders';

/**
 * Keeps the event's screens current while it is open: the API pushes which topics changed
 * (`GET …/events/:eventId/live`) and the matching queries refetch. Reconnects with backoff, and
 * refetches everything after a reconnect in case it missed a change. Off on demo data.
 */
export function useLiveEvent(orgId: string, eventId: string): LiveStatus {
  const qc = useQueryClient();
  const demo = isDemo();
  const [status, setStatus] = useState<LiveStatus>(demo ? 'off' : 'connecting');

  useEffect(() => {
    if (demo || !orgId || !eventId) return;
    const abort = new AbortController();
    const refetch = (topics: Topic[]) => {
      const base = ['orgs', orgId, 'events', eventId] as const;
      for (const t of topics) {
        if (t === 'event')
          void qc.invalidateQueries({ queryKey: qk.event(orgId, eventId), exact: true });
        else if (t === 'clips') void qc.invalidateQueries({ queryKey: [...base, 'clips'] });
        else if (t === 'jobs') void qc.invalidateQueries({ queryKey: qk.jobs(orgId, eventId) });
        else if (t === 'personas')
          void qc.invalidateQueries({ queryKey: qk.personas(orgId, eventId) });
        else if (t === 'links') void qc.invalidateQueries({ queryKey: qk.links(orgId, eventId) });
        else if (t === 'renders') {
          void qc.invalidateQueries({ queryKey: qk.renders(orgId, eventId) });
          void qc.invalidateQueries({ queryKey: ['orgs', orgId, 'renders'] });
        }
      }
    };
    let attempt = 0;
    void (async () => {
      while (!abort.signal.aborted) {
        try {
          await streamEvents(
            `/orgs/${orgId}/events/${eventId}/live`,
            (event, data) => {
              if (event === 'ready') {
                if (attempt > 0)
                  refetch(['event', 'clips', 'jobs', 'personas', 'links', 'renders']);
                attempt = 0;
                setStatus('live');
              } else if (event === 'change') {
                refetch(((data as { topics?: Topic[] })?.topics ?? []) as Topic[]);
              }
            },
            abort.signal,
          );
        } catch {
          /* dropped: wait and reconnect */
        }
        if (abort.signal.aborted) return;
        attempt += 1;
        setStatus('reconnecting');
        await new Promise((r) => setTimeout(r, Math.min(15_000, 1000 * 2 ** Math.min(attempt, 4))));
      }
    })();
    return () => abort.abort();
  }, [demo, orgId, eventId, qc]);

  return status;
}
