import {
  AnimatePresence,
  Button,
  Chip,
  EmptyState,
  ErrorState,
  Skeleton,
  SwarmGrid,
  VerdictCard,
  cn,
  fmtTime,
  m,
  timeAgo,
  useSpring,
} from '@omnirecord/ui';
import { Check, TriangleAlert, X } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { errorMessage } from '../api/client';
import { swarmBusy, useMe, useRender, useRetryRender, useStartSwarm } from '../api/queries';
import type { RenderProgress } from '@omnirecord/contracts';
import { isScored, swarmCells, toPersonaInfo, watchLine } from '../adapters';
import { SectionTitle } from '../components/states';
import { useEventCtx } from './EventLayout';

const STEP_TITLE: Record<RenderProgress['steps'][number]['key'], string> = {
  snapshot: 'Clips snapshot',
  omnimix: 'OmniMix-1 cutting candidates',
  analyze: 'Analysing',
  perceive: 'Watching',
  swarm: 'The Swarm',
  score: 'Scoring',
};

/** The render timeline (DESIGN §10): done ✓ pops, active has the violet live dot, failed shows the error and Retry. */
function Timeline({
  p,
  onRetry,
  retrying,
}: {
  p: RenderProgress;
  onRetry: () => void;
  retrying: boolean;
}) {
  return (
    <ol className="m-0 flex list-none flex-col p-0" aria-label="Render steps">
      {p.steps.map((s, i) => (
        <li key={s.key} className="relative flex gap-4 pb-6 last:pb-0">
          {i < p.steps.length - 1 ? (
            <span
              aria-hidden
              className={cn(
                'absolute left-[17px] top-10 h-[calc(100%-40px)] w-0.5 rounded-full',
                s.status === 'done' ? 'bg-success' : 'bg-border',
              )}
            />
          ) : null}
          <span
            className={cn(
              'relative grid size-9 shrink-0 place-items-center rounded-full',
              s.status === 'done' && 'animate-pop-in bg-success text-card',
              s.status === 'active' && 'bg-link-soft',
              s.status === 'pending' && 'shadow-[inset_0_0_0_1.5px_var(--border-strong)]',
              s.status === 'failed' &&
                'bg-card text-destructive shadow-[inset_0_0_0_1.5px_var(--destructive)]',
            )}
          >
            {s.status === 'done' ? (
              <Check className="size-5" strokeWidth={2.5} aria-hidden />
            ) : null}
            {s.status === 'active' ? (
              <span aria-hidden className="size-2.5 rounded-full bg-link" />
            ) : null}
            {s.status === 'failed' ? <X className="size-5" strokeWidth={2.5} aria-hidden /> : null}
          </span>
          <div className="flex min-w-0 flex-col gap-0.5 pt-1.5">
            <span
              className={cn(
                'text-sm font-semibold',
                s.status === 'pending' && 'text-muted-foreground',
              )}
            >
              {STEP_TITLE[s.key]}
              <span className="sr-only">: {s.status === 'active' ? 'in progress' : s.status}</span>
            </span>
            {s.detail && s.status !== 'pending' ? (
              <span className="text-sm text-muted-foreground tabular">{s.detail}</span>
            ) : null}
            {s.startedAt && s.status !== 'pending' ? (
              <span className="text-xs text-muted-foreground">
                {s.status === 'done' && s.finishedAt
                  ? `finished ${timeAgo(s.finishedAt)}`
                  : `started ${timeAgo(s.startedAt)}`}
              </span>
            ) : null}
            {s.status === 'failed' ? (
              <div className="flex flex-wrap items-center gap-3 pt-2">
                <span className="text-sm text-destructive">{s.error}</span>
                <Button
                  size="sm"
                  variant="secondary"
                  className="h-11"
                  onClick={onRetry}
                  loading={retrying}
                >
                  Retry
                </Button>
              </div>
            ) : null}
          </div>
        </li>
      ))}
    </ol>
  );
}

/** One rolling sentence from the latest verdict; announced politely, at most once per 5 s. */
function Narration({ p }: { p: RenderProgress }) {
  const latest = p.swarm.latest[0];
  const name = (k: string) => p.personas.find((x) => x.key === k)?.name ?? k;
  const letter = (id: string) => p.candidates.find((c) => c.id === id)?.letter ?? id;
  const text = latest
    ? `${name(latest.personaKey)} finished Video ${letter(latest.candidateId)}: “${latest.comment}”`
    : p.swarm.running
      ? 'The Swarm is watching the first candidates.'
      : p.steps.find((s) => s.status === 'active')
        ? `${STEP_TITLE[p.steps.find((s) => s.status === 'active')!.key]}…`
        : '';
  const [announced, setAnnounced] = useState(text);
  const last = useRef(0);
  useEffect(() => {
    const wait = Math.max(0, 5000 - (Date.now() - last.current));
    const t = setTimeout(() => {
      setAnnounced(text);
      last.current = Date.now();
    }, wait);
    return () => clearTimeout(t);
  }, [text]);
  return (
    <div className="min-h-11">
      <p
        key={text}
        aria-hidden
        className="animate-fade-in font-display text-display-xs font-bold [font-stretch:105%] [font-variation-settings:'wdth'_105]"
      >
        {text}
      </p>
      <p className="sr-only" aria-live="polite">
        {announced}
      </p>
    </div>
  );
}

export default function RendersPage() {
  const { orgId, eventId, event } = useEventCtx();
  const renderId = event.latestRender?.id;
  const q = useRender(orgId, renderId, 'progress');
  const retry = useRetryRender(orgId, renderId ?? '');
  const startSwarm = useStartSwarm(orgId, eventId, renderId ?? '');
  const me = useMe();
  const role = me.data?.memberships.find((x) => x.orgId === orgId)?.role;
  const canEdit = role === 'owner' || role === 'admin';
  const spring = useSpring('pop');

  if (!renderId)
    return (
      <EmptyState
        title="No render yet"
        action={
          <Button asChild>
            <Link to=".." relative="path">
              Go to Generate
            </Link>
          </Button>
        }
      >
        When the checklist on the overview is complete, Generate sends the clips to OmniMix-1 and
        the Swarm starts scoring.
      </EmptyState>
    );
  if (q.isPending) return <Skeleton className="h-[520px] rounded-xl" />;
  if (q.isError)
    return (
      <ErrorState
        title="Couldn't load the render."
        reason={errorMessage(q.error)}
        onRetry={() => void q.refetch()}
        jobId={renderId}
      />
    );

  const p = q.data;
  const personas = toPersonaInfo(p.personas);
  const candidates = p.candidates.map((c) => ({ id: c.id, label: `Video ${c.letter}` }));
  const quorumMet = p.swarm.total > 0 && p.swarm.done / p.swarm.total >= p.swarm.quorum;
  const swarmDone = p.steps.find((s) => s.key === 'swarm')?.status === 'done';
  const scored = isScored(p);
  const busy = swarmBusy(p);
  const canRunSwarm = canEdit && p.status === 'completed' && !busy && event.status !== 'completed';
  const runSwarm = canRunSwarm ? (
    <Button
      variant={scored ? 'secondary' : 'primary'}
      onClick={() => startSwarm.mutate()}
      loading={startSwarm.isPending}
      loadingLabel="Starting the Swarm"
    >
      {scored ? 'Score again' : 'Run the Swarm'}
    </Button>
  ) : null;
  const nameOf = (k: string) => personas.find((x) => x.key === k)!;
  const letter = (id: string) => p.candidates.find((c) => c.id === id)?.letter ?? id;

  return (
    <div className="flex flex-col gap-[30px]">
      <SectionTitle
        aside={
          scored ? (
            <div className="flex flex-wrap items-center gap-3">
              {runSwarm}
              <Button asChild>
                <Link to="../results" relative="path">
                  See the results
                </Link>
              </Button>
            </div>
          ) : p.status === 'failed' || p.status === 'cancelled' ? (
            <Chip tone="danger">Render failed</Chip>
          ) : (
            <div className="flex flex-wrap items-center gap-3">
              <Chip tone="live">
                {p.steps.find((s) => s.key === 'swarm')?.status === 'active'
                  ? `Scoring, ${p.swarm.done} of ${p.swarm.total}`
                  : busy
                    ? (STEP_TITLE[p.steps.find((s) => s.status === 'active')?.key ?? 'swarm'] ??
                      'The Swarm')
                    : p.status === 'completed'
                      ? 'Candidates ready'
                      : 'Rendering'}
              </Chip>
              {runSwarm}
            </div>
          )
        }
      >
        {scored ? 'The Swarm has scored every candidate' : 'The Swarm at work'}
      </SectionTitle>

      <div className="grid gap-6 lg:grid-cols-[260px_minmax(0,1fr)] 2xl:grid-cols-[260px_minmax(0,1fr)_320px]">
        <section aria-label="Render timeline" className="rounded-lg bg-card p-[22px] shadow-e1">
          <Timeline p={p} onRetry={() => retry.mutate({})} retrying={retry.isPending} />
          <p className="mt-6 text-xs text-muted-foreground">
            Started {timeAgo(p.createdAt)}. Render {p.id}.
          </p>
        </section>

        <section
          aria-label="The Swarm"
          className="flex min-w-0 flex-col gap-5 rounded-lg bg-card p-[22px] shadow-e1"
        >
          <div className="flex flex-col gap-2">
            <h3 className="text-sm font-semibold text-link">Latest verdict</h3>
            <Narration p={p} />
          </div>
          {p.candidates.some((c) => c.status === 'expected') ? (
            <div className="flex flex-wrap gap-2" aria-label="Candidates from OmniMix-1">
              {p.candidates.map((c) => (
                <span
                  key={c.id}
                  className={cn(
                    'grid h-11 min-w-11 place-items-center rounded-sm px-3 text-sm font-semibold',
                    c.status === 'expected'
                      ? 'bg-muted text-muted-foreground'
                      : 'animate-pop-in bg-foreground text-background',
                  )}
                >
                  {c.letter}
                  <span className="sr-only">
                    {c.status === 'expected' ? ' not received yet' : ' received'}
                  </span>
                </span>
              ))}
            </div>
          ) : null}
          <SwarmGrid
            personas={personas}
            candidates={candidates}
            cells={swarmCells(p)}
            quorum={p.swarm.quorum}
            onRetry={(personaKey, candidateId) =>
              retry.mutate({ evaluation: `${personaKey}:${candidateId}` })
            }
          />
          {p.swarm.failed > 0 && swarmDone ? (
            <div
              role="status"
              className="flex flex-wrap items-center gap-3 rounded-md bg-muted px-4 py-3 text-sm"
            >
              <TriangleAlert className="size-5 text-warning" aria-hidden />
              <span className="flex-1">
                {p.swarm.done} of {p.swarm.total} verdicts.{' '}
                {quorumMet
                  ? `Scored at quorum (${Math.round(p.swarm.quorum * 100)}%).`
                  : `Below quorum (${Math.round(p.swarm.quorum * 100)}%); scores wait for retries.`}{' '}
                {p.swarm.failed} failed.
              </span>
              <Button
                size="sm"
                variant="secondary"
                className="h-11"
                onClick={() => retry.mutate({})}
                loading={retry.isPending}
                loadingLabel="Retrying failed verdicts"
              >
                Retry
              </Button>
            </div>
          ) : null}
          {p.swarm.budgetReached ? (
            <div
              role="status"
              className="flex items-start gap-3 rounded-md bg-muted px-4 py-3 text-sm"
            >
              <TriangleAlert className="size-5 shrink-0 text-warning" aria-hidden />
              <span>
                The Swarm stopped at the {p.swarm.llmCalls.max}-call budget. Raise it in Swarm
                settings to score the rest.
              </span>
            </div>
          ) : (
            <p className="text-xs text-muted-foreground tabular">
              {p.swarm.llmCalls.used} of {p.swarm.llmCalls.max} model calls used.
            </p>
          )}
        </section>

        <section
          aria-labelledby="stream-h"
          className="flex min-w-0 flex-col gap-3 lg:col-span-2 2xl:col-span-1"
        >
          <h3 id="stream-h" className="text-sm font-semibold">
            Verdicts as they land
          </h3>
          {p.swarm.latest.length === 0 ? (
            <p className="rounded-lg bg-card p-[22px] text-sm text-muted-foreground shadow-e1">
              The first verdicts arrive once the Swarm starts watching.
            </p>
          ) : (
            <ul className="m-0 flex list-none flex-col gap-3 p-0">
              <AnimatePresence initial={false}>
                {p.swarm.latest.slice(0, 12).map((v) => (
                  <m.li
                    key={v.id}
                    layout
                    initial={{ opacity: 0, scale: 0.85 }}
                    animate={{ opacity: 1, scale: 1 }}
                    transition={spring}
                  >
                    <VerdictCard
                      className="p-[18px]"
                      verdict={{
                        persona: nameOf(v.personaKey),
                        state: v.anomaly ? 'anomaly' : 'done',
                        watchLine: `Video ${letter(v.candidateId)}, ${watchLine([v.watchedUntilS], p.candidates[0]?.durationS ?? 181) ?? fmtTime(v.watchedUntilS)}`,
                        comment: v.comment,
                      }}
                    />
                  </m.li>
                ))}
              </AnimatePresence>
            </ul>
          )}
          {p.swarm.done > 12 && scored ? (
            <Link
              to="../results"
              relative="path"
              className="text-sm font-semibold text-link underline-offset-4 hover:underline"
            >
              See all {p.swarm.done} verdicts
            </Link>
          ) : null}
        </section>
      </div>
    </div>
  );
}
