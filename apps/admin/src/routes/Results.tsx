import {
  Button,
  Dialog,
  DialogContent,
  EmptyState,
  ErrorState,
  FEOScore,
  LayoutGroup,
  PersonaSigil,
  PickedBanner,
  RunnerUpCard,
  Skeleton,
  VerdictCard,
  Why,
  WinnerCard,
  CreditsBand,
  Formula,
  cn,
  m,
  stageClass,
  toast,
  toastUndo,
  useSpring,
  type CandidateData,
} from '@omnirecord/ui';
import { ChevronDown, TriangleAlert } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { api, errorMessage } from '../api/client';
import { fetchCredits, useCandidates, useRender, useRetryRender, useSelect } from '../api/queries';
import { ClipMediaSchema, type CandidateResult } from '@omnirecord/contracts';
import { isScored, toCandidate, toPersonaInfo, toVerdictCard } from '../adapters';
import { SectionTitle } from '../components/states';
import { useEventCtx } from './EventLayout';

const UNDO_MS = 6000;

function downloadCsv(name: string, rows: string[][]) {
  const csv = rows.map((r) => r.map((c) => `"${c.replace(/"/g, '""')}"`).join(',')).join('\n');
  const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }));
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function ResultsSkeleton() {
  return (
    <div className="flex flex-wrap items-start gap-5" aria-busy="true">
      <div className="flex min-w-0 flex-[999_1_640px] flex-col gap-6 rounded-2xl bg-card p-6 shadow-e1">
        <div className="flex items-center gap-4">
          <FEOScore value={null} candidateLabel="the top candidate" />
        </div>
        <Skeleton className="h-3 w-full" />
        <Skeleton className="h-[150px] w-full rounded-md" />
      </div>
      <div className="flex min-w-0 flex-[1_1_380px] flex-col gap-5">
        <Skeleton className="h-[270px] rounded-[32px]" />
        <Skeleton className="h-[270px] rounded-[32px]" />
      </div>
    </div>
  );
}

export default function ResultsPage() {
  const { orgId, eventId, event } = useEventCtx();
  const renderId = event.latestRender?.id;
  const progress = useRender(orgId, renderId, 'results');
  const scored = progress.data ? isScored(progress.data) : false;
  const q = useCandidates(orgId, renderId, scored);
  const retry = useRetryRender(orgId, renderId ?? '');
  const select = useSelect(orgId, eventId);
  const spring = useSpring('layout');

  const [staged, setStaged] = useState<string | null>(event.selectedCandidateId);
  const [committed, setCommitted] = useState<boolean>(!!event.selectedCandidateId);
  const [focusId, setFocusId] = useState<string | null>(null);
  const [highlight, setHighlight] = useState<string | null>(null);
  const [showMore, setShowMore] = useState(false);
  const [playing, setPlaying] = useState<CandidateData | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const firstResolve = useRef(sessionStorage.getItem(`omni-seen-${renderId}`) !== '1');

  useEffect(() => {
    if (q.data && renderId) sessionStorage.setItem(`omni-seen-${renderId}`, '1');
  }, [q.data, renderId]);
  useEffect(
    () => () => {
      if (timer.current) clearTimeout(timer.current);
    },
    [],
  );

  if (!renderId)
    return (
      <EmptyState
        title="No results yet"
        action={
          <Button asChild>
            <Link to=".." relative="path">
              Go to Generate
            </Link>
          </Button>
        }
      >
        The top 3 appear here once the Swarm has scored a render.
      </EmptyState>
    );
  if (progress.isError)
    return (
      <ErrorState
        title="Couldn't load the render."
        reason={errorMessage(progress.error)}
        onRetry={() => void progress.refetch()}
      />
    );
  if (progress.isPending || (scored && q.isPending))
    return (
      <div className="flex flex-col gap-6">
        <Skeleton className="h-9 w-80" />
        <ResultsSkeleton />
      </div>
    );
  if (!scored)
    return (
      <div className="flex flex-col gap-6">
        <SectionTitle
          aside={
            <Link
              to="../renders"
              relative="path"
              className="font-semibold text-link underline-offset-4 hover:underline"
            >
              Watch the Swarm
            </Link>
          }
        >
          Scoring… {progress.data.swarm.done} of {progress.data.swarm.total} verdicts
        </SectionTitle>
        <ResultsSkeleton />
      </div>
    );
  if (q.isError)
    return (
      <ErrorState
        title="Couldn't load the scores."
        reason={errorMessage(q.error)}
        onRetry={() => void q.refetch()}
      />
    );

  const data = q.data!;
  const personas = toPersonaInfo(data.personas);
  const byId = new Map<string, CandidateResult>(data.candidates.map((c) => [c.id, c]));
  const ranked = [...data.candidates].sort((a, b) => a.rank - b.rank);
  const top = ranked.slice(0, data.topK).map((c) => toCandidate(c, personas));
  const rest = ranked.slice(data.topK).map((c) => toCandidate(c, personas));
  const winner = top[0]!;
  const focus =
    top.find((c) => c.id === focusId) ??
    (staged ? (top.find((c) => c.id === staged) ?? winner) : winner);
  const focusScore = byId.get(focus.id)!;
  const pickedScore = staged ? byId.get(staged) : undefined;
  const pickedLetter = pickedScore?.letter ?? '';

  const commit = (id: string) => {
    select.mutate(id, {
      onSuccess: () => setCommitted(true),
      onError: (e) => {
        setStaged(null);
        toast.error(`Couldn't pick Video ${byId.get(id)?.letter}. ${errorMessage(e)}`);
      },
    });
  };
  const pick = (c: CandidateData) => {
    if (timer.current) clearTimeout(timer.current);
    setStaged(c.id);
    setFocusId(c.id);
    // The pick is sent when the undo window closes, so Undo never needs an API call.
    timer.current = setTimeout(() => commit(c.id), UNDO_MS);
    toastUndo(`Video ${c.letter} picked`, () => {
      if (timer.current) clearTimeout(timer.current);
      timer.current = null;
      setStaged(null);
      setFocusId(null);
    });
  };
  const undoVisible = !!staged && !committed;

  const downloadCredits = async () => {
    if (!staged) return;
    try {
      const credits = await fetchCredits(orgId, staged);
      downloadCsv(`credits-video-${pickedLetter.toLowerCase()}.csv`, [
        ['Name', 'Clips in the video'],
        ...credits.fans.map((f) => [f.name, String(f.clipCount)]),
      ]);
      toast.success('Credit list downloaded');
    } catch (e) {
      toast.error(`Couldn't download the credit list. ${errorMessage(e)}`);
    }
  };
  const downloadVideo = async () => {
    if (!staged) return;
    try {
      const media = await api(ClipMediaSchema, 'GET', `/orgs/${orgId}/candidates/${staged}/media`);
      if (!media.url) throw new Error('The demo data has no video file for this candidate.');
      window.location.assign(media.url);
    } catch (e) {
      toast.error(errorMessage(e));
    }
  };
  const onDrop = (personaKey: string) => {
    setHighlight(personaKey);
    document
      .getElementById(`verdict-${personaKey}`)
      ?.scrollIntoView({ behavior: 'smooth', block: 'center' });
    setTimeout(() => setHighlight(null), 2400);
  };

  return (
    <div className="flex flex-col gap-[30px]">
      {staged && pickedScore ? (
        <PickedBanner
          letter={pickedLetter}
          fans={pickedScore.credits.fans}
          actions={
            <>
              <Button
                className="bg-burgundy-300 text-wine-950 hover:bg-burgundy-200"
                onClick={downloadVideo}
              >
                Download video
              </Button>
              <Button
                className="bg-wine-800 text-wine-50 hover:bg-wine-700"
                onClick={downloadCredits}
              >
                Credit list
              </Button>
              {undoVisible ? (
                <Button
                  variant="ghost"
                  className="text-wine-300 hover:bg-white/10 hover:text-white"
                  onClick={() => {
                    if (timer.current) clearTimeout(timer.current);
                    setStaged(null);
                    setFocusId(null);
                  }}
                >
                  Undo
                </Button>
              ) : null}
            </>
          }
        />
      ) : null}

      <SectionTitle
        aside={
          <Why
            label={`Scored by ${personas.length} personas in ${data.verdicts.done} verdicts. Why?`}
            title="How the Swarm scored"
            trigger={
              <>
                Scored by {personas.length} personas in {data.verdicts.done} verdicts
              </>
            }
          >
            <p>
              Every persona watched every candidate once. {data.verdicts.done} of{' '}
              {data.verdicts.total} verdicts landed; scores need {Math.round(data.quorum * 100)}%.
            </p>
            <p className="tabular">
              {data.llmCalls.used} of {data.llmCalls.max} model calls used.
            </p>
          </Why>
        }
      >
        Your fans' top {data.topK} of {data.candidates.length}
      </SectionTitle>

      {data.verdicts.failed > 0 ? (
        <div
          role="status"
          className="flex flex-wrap items-center gap-3 rounded-md bg-card px-4 py-3 text-sm shadow-e1"
        >
          <TriangleAlert className="size-5 text-warning" aria-hidden />
          <span className="flex-1 tabular">
            {data.verdicts.done} of {data.verdicts.total} verdicts. Scored at quorum (
            {Math.round(data.quorum * 100)}%). {data.verdicts.failed} failed.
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
      {data.budgetReached ? (
        <div
          role="status"
          className="flex items-start gap-3 rounded-md bg-card px-4 py-3 text-sm shadow-e1"
        >
          <TriangleAlert className="size-5 shrink-0 text-warning" aria-hidden />
          The Swarm stopped at the {data.llmCalls.max}-call budget. Raise it in Swarm settings to
          score the rest.
        </div>
      ) : null}

      <LayoutGroup>
        <div className="flex flex-wrap items-start gap-5">
          <m.div
            layout
            layoutId={winner.id}
            transition={spring}
            className={cn('min-w-0 flex-[999_1_640px]', stageClass(winner.id, staged))}
          >
            <WinnerCard
              c={winner}
              personas={personas}
              animateScore={firstResolve.current}
              onPick={() => pick(winner)}
              picked={staged === winner.id}
              onPlay={() => setPlaying(winner)}
              onDropSelect={(k) => {
                setFocusId(winner.id);
                onDrop(k);
              }}
            />
          </m.div>
          <div className="flex min-w-0 flex-[1_1_380px] flex-col gap-5">
            {top.slice(1).map((c) => (
              <m.div
                key={c.id}
                layout
                layoutId={c.id}
                transition={spring}
                className={stageClass(c.id, staged)}
              >
                <RunnerUpCard
                  c={c}
                  personas={personas}
                  onPick={() => pick(c)}
                  picked={staged === c.id}
                  onPlay={() => setPlaying(c)}
                  footer={
                    <button
                      type="button"
                      onClick={() => {
                        setFocusId(c.id);
                        document
                          .getElementById('verdicts-h')
                          ?.scrollIntoView({ behavior: 'smooth' });
                      }}
                      className="inline-flex min-h-11 items-center self-start rounded-full text-xs font-semibold text-link hover:underline"
                    >
                      What they said about Video {c.letter}
                    </button>
                  }
                />
              </m.div>
            ))}
          </div>
        </div>
      </LayoutGroup>

      {rest.length ? (
        <section aria-label="Other candidates" className="flex flex-col gap-3">
          <button
            type="button"
            aria-expanded={showMore}
            onClick={() => setShowMore((v) => !v)}
            className="inline-flex min-h-11 items-center gap-2 self-start rounded-full px-1 text-sm font-semibold text-foreground hover:underline"
          >
            <ChevronDown
              className={cn(
                'size-4 transition-transform duration-(--duration-fast)',
                showMore && 'rotate-180',
              )}
              aria-hidden
            />
            {rest.length} more candidates
          </button>
          {showMore ? (
            <ul className="m-0 grid list-none gap-3 p-0 [grid-template-columns:repeat(auto-fit,minmax(min(260px,100%),1fr))]">
              {rest.map((c) => (
                <li key={c.id} className="flex items-center gap-4 rounded-lg bg-card p-4 shadow-e1">
                  <FEOScore
                    value={c.feo}
                    rank={c.rank}
                    size="sm"
                    candidateLabel={`Video ${c.letter}`}
                    parts={c.parts}
                  />
                  <div className="flex min-w-0 flex-col gap-0.5">
                    <span className="text-sm font-semibold">
                      #{c.rank}, Video {c.letter}
                    </span>
                    <span className="text-xs text-muted-foreground">{c.editorNote}</span>
                  </div>
                </li>
              ))}
            </ul>
          ) : null}
        </section>
      ) : null}

      <section aria-labelledby="verdicts-h" className="flex scroll-mt-24 flex-col gap-[18px]">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <h2
            id="verdicts-h"
            className="font-display text-[30px] font-extrabold leading-[1.08] tracking-[-0.02em] [font-stretch:115%] [font-variation-settings:'wdth'_115]"
          >
            What they said about Video {focus.letter}
          </h2>
          <div className="flex gap-1.5" role="group" aria-label="Show verdicts for">
            {top.map((c) => (
              <button
                key={c.id}
                type="button"
                aria-pressed={focus.id === c.id}
                onClick={() => setFocusId(c.id)}
                className="inline-flex h-11 min-w-11 items-center justify-center rounded-full px-3 text-sm font-medium hover:bg-muted aria-pressed:bg-foreground aria-pressed:text-background dark:aria-pressed:bg-primary dark:aria-pressed:text-primary-foreground"
              >
                {c.letter}
              </button>
            ))}
          </div>
        </div>
        <ul className="m-0 grid list-none gap-4 p-0 [grid-template-columns:repeat(auto-fit,minmax(min(230px,100%),1fr))]">
          {focusScore.byPersona.map((v) => {
            const persona = personas.find((p) => p.key === v.personaKey)!;
            return (
              <li
                key={v.personaKey}
                id={`verdict-${v.personaKey}`}
                className="flex min-w-0 scroll-mt-24"
              >
                <VerdictCard
                  className="w-full"
                  candidateLabel={`Video ${focus.letter}`}
                  highlight={highlight === v.personaKey}
                  verdict={toVerdictCard(v, persona, focusScore.durationS)}
                  onRetry={
                    v.status === 'failed'
                      ? () => retry.mutate({ evaluation: `${v.personaKey}:${focusScore.id}` })
                      : undefined
                  }
                />
              </li>
            );
          })}
        </ul>
      </section>

      <section aria-labelledby="scores-h" className="flex flex-col gap-4">
        <h2
          id="scores-h"
          className="font-display text-display-sm font-extrabold font-wider tracking-[-0.02em]"
        >
          Persona scores
        </h2>
        <div
          className="relative overflow-x-auto rounded-lg bg-card shadow-e1"
          role="region"
          aria-label="Persona scores table"
          tabIndex={0}
        >
          <table className="w-full min-w-[560px] text-sm tabular">
            <caption className="sr-only">
              Persona score per candidate, 0 to 100. Under 60 is marked low.
            </caption>
            <thead>
              <tr>
                <th
                  scope="col"
                  className="border-b border-border px-4 py-3 text-left text-xs font-semibold text-muted-foreground"
                >
                  Persona
                </th>
                {top.map((c) => (
                  <th
                    key={c.id}
                    scope="col"
                    className="border-b border-border px-4 py-3 text-right text-xs font-semibold text-muted-foreground"
                  >
                    Video {c.letter}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {personas.map((p) => (
                <tr key={p.key} className="border-b border-border last:border-0">
                  <th scope="row" className="px-4 py-2.5 text-left font-medium">
                    <span className="flex items-center gap-2">
                      <PersonaSigil personaKey={p.key} slot={p.slot} size={22} />
                      {p.name}
                      <span className="text-xs font-normal text-muted-foreground">
                        {Math.round(p.weight * 100)}%
                      </span>
                    </span>
                  </th>
                  {top.map((c) => {
                    const v = byId.get(c.id)!.byPersona.find((x) => x.personaKey === p.key);
                    const s = v?.personaScore;
                    return (
                      <td key={c.id} className="px-4 py-2.5 text-right">
                        {s == null ? (
                          <span className="text-muted-foreground">
                            {v?.status === 'failed' ? 'Failed' : '–'}
                          </span>
                        ) : s < 60 ? (
                          <span className="inline-flex items-center gap-1.5">
                            <span aria-hidden className="size-2 rounded-full bg-destructive" />
                            <span className="text-xs text-muted-foreground">low</span>{' '}
                            {Math.round(s)}
                          </span>
                        ) : (
                          Math.round(s)
                        )}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <Why label="How a persona score is made" title="Persona score">
          <Formula>persona score = 0.5 × taste + 0.3 × watch + 0.2 × share</Formula>
          <p>Open any verdict's score above to see its own values.</p>
        </Why>
      </section>

      {staged && pickedScore ? (
        <CreditsBand
          fans={pickedScore.credits.fans}
          clips={pickedScore.credits.clips}
          letter={pickedLetter}
          action={
            <Button
              className="bg-burgundy-300 text-wine-950 hover:bg-burgundy-200"
              onClick={downloadCredits}
            >
              Download credit list
            </Button>
          }
        />
      ) : null}

      <Dialog open={!!playing} onOpenChange={(o) => !o && setPlaying(null)}>
        {playing ? (
          <DialogContent
            title={`Video ${playing.letter}`}
            description={`#${playing.rank}, FEO ${playing.feo ?? 'scoring'}`}
          >
            <p className="rounded-md bg-muted p-4 text-sm text-muted-foreground">
              The candidate plays here from a presigned link once the API serves candidate media.
              The demo data has no video files.
            </p>
          </DialogContent>
        ) : null}
      </Dialog>
    </div>
  );
}
