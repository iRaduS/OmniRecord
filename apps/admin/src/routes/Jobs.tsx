import { Button, Chip, EmptyState, Skeleton, timeAgo } from '@omnirecord/ui';
import { LoaderCircle, Clock } from 'lucide-react';
import { useJobs, useRetryRender } from '../api/queries';
import { QueryError, SectionTitle } from '../components/states';
import { useEventCtx } from './EventLayout';

export default function JobsPage() {
  const { orgId, eventId, event } = useEventCtx();
  const jobs = useJobs(orgId, eventId);
  const retry = useRetryRender(orgId, event.latestRender?.id ?? '');
  return (
    <div className="flex flex-col gap-6">
      <SectionTitle aside="Every async step, from Postgres. Failed jobs end in the dead-letter queue, never dropped.">
        Jobs
      </SectionTitle>
      {jobs.isPending ? (
        <Skeleton className="h-80 rounded-lg" />
      ) : jobs.isError ? (
        <QueryError what="the jobs" error={jobs.error} onRetry={() => void jobs.refetch()} />
      ) : jobs.data.items.length === 0 ? (
        <EmptyState title="No jobs yet">
          Jobs appear once fans upload clips or you generate.
        </EmptyState>
      ) : (
        <div
          className="relative overflow-x-auto rounded-lg bg-card shadow-e1"
          tabIndex={0}
          role="region"
          aria-label="Jobs table"
        >
          <table className="w-full min-w-[760px] text-sm">
            <caption className="sr-only">Jobs for this event, newest first</caption>
            <thead>
              <tr className="text-left text-xs text-muted-foreground">
                {['Job', 'Type', 'Status', 'Attempts', 'Last error', 'Started', ''].map((h, i) => (
                  <th
                    key={i}
                    scope="col"
                    className="border-b border-border px-4 py-3 font-semibold"
                  >
                    {h || <span className="sr-only">Action</span>}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {jobs.data.items.map((j) => (
                <tr key={j.id} className="border-b border-border last:border-0">
                  <td className="px-4 py-2.5 text-xs text-muted-foreground tabular">
                    {j.refType} {j.refId.length > 24 ? `${j.refId.slice(0, 22)}…` : j.refId}
                  </td>
                  <td className="px-4 py-2.5 font-medium">{j.type}</td>
                  <td className="px-4 py-2.5">
                    {j.status === 'done' ? (
                      <Chip tone="success">Done</Chip>
                    ) : j.status === 'failed' ? (
                      <Chip tone="danger">Failed</Chip>
                    ) : j.status === 'running' ? (
                      <Chip
                        tone="live"
                        icon={<LoaderCircle className="animate-spin" aria-hidden />}
                      >
                        Running
                      </Chip>
                    ) : (
                      <Chip tone="neutral" icon={<Clock aria-hidden />}>
                        Queued
                      </Chip>
                    )}
                  </td>
                  <td className="px-4 py-2.5 tabular">{j.attempts}</td>
                  <td className="max-w-[260px] px-4 py-2.5 text-muted-foreground">
                    {j.lastError ?? ''}
                  </td>
                  <td className="whitespace-nowrap px-4 py-2.5 text-muted-foreground">
                    {timeAgo(j.createdAt)}
                  </td>
                  <td className="px-4 py-1.5 text-right">
                    {j.status === 'failed' && j.type === 'swarm.evaluate' && event.latestRender ? (
                      <Button
                        size="sm"
                        variant="secondary"
                        className="h-11"
                        onClick={() => retry.mutate({ evaluation: j.refId })}
                      >
                        Retry
                      </Button>
                    ) : null}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
