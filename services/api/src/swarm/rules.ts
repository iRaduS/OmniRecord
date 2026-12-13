/**
 * The Swarm's orchestration as pure functions (docs/SWARM.md §1): which stage a candidate restarts
 * from, whether a run may start, and what to do next once a stage's job settles. Idempotent: the
 * same state always gives the same decision, so a repeated or late signal changes nothing.
 */
import type { RenderProgress } from '@omnirecord/contracts';

type CandidateStatus =
  'expected' | 'received' | 'analyzing' | 'perceiving' | 'scoring' | 'scored' | 'failed';
type EventStatus =
  'draft' | 'collecting' | 'rendering' | 'scoring' | 'review' | 'completed' | 'failed';
type RunStatus = 'queued' | 'running' | 'done' | 'failed';

export type SwarmStage = 'analyze' | 'perceive' | 'score';

/** Where a candidate restarts: work already stored (dossier, timeline) is reused. */
export function restartStage(c: {
  dossierKey: string | null;
  timelineText: string | null;
}): SwarmStage {
  if (!c.dossierKey) return 'analyze';
  if (!c.timelineText) return 'perceive';
  return 'score';
}

export const STAGE_STATUS: Record<SwarmStage, CandidateStatus> = {
  analyze: 'analyzing',
  perceive: 'perceiving',
  score: 'scoring',
};

type PersonaRef = { key: string; name: string; weight: number };

/**
 * The personas a render's verdicts are about, heaviest first, whatever the event's active set is
 * now; empty before the Swarm has run on it.
 */
export function scoredPersonas(evaluations: Array<{ persona: PersonaRef }>): PersonaRef[] {
  const byKey = new Map<string, PersonaRef>();
  for (const { persona: p } of evaluations)
    byKey.set(p.key, { key: p.key, name: p.name, weight: p.weight });
  return [...byKey.values()].sort(
    (a, b) => b.weight - a.weight || (a.key < b.key ? -1 : a.key > b.key ? 1 : 0),
  );
}

/** Persona runs one Swarm run plans: P × N × R, plus one editor pass per candidate. */
export const plannedCalls = (candidates: number, personas: number, repeats: number) =>
  candidates + candidates * personas * repeats;

export type StartCheck =
  { ok: true } | { ok: false; status: 409 | 422; code: string; message: string };

export function checkSwarmStart(i: {
  renderStatus: string;
  eventStatus: EventStatus;
  candidates: number;
  personas: number;
  busy: boolean;
  plannedCalls: number;
  maxLlmCalls: number;
}): StartCheck {
  if (i.renderStatus !== 'completed')
    return {
      ok: false,
      status: 409,
      code: 'render_not_completed',
      message: 'The Swarm starts once OmniMix-1 has delivered the candidates.',
    };
  if (i.eventStatus === 'completed')
    return {
      ok: false,
      status: 409,
      code: 'winner_picked',
      message: 'A winner was already picked for this event.',
    };
  if (i.eventStatus === 'rendering')
    return {
      ok: false,
      status: 409,
      code: 'render_in_progress',
      message: 'A newer render is still running for this event.',
    };
  if (i.busy)
    return {
      ok: false,
      status: 409,
      code: 'swarm_running',
      message: 'The Swarm is already scoring this render.',
    };
  if (!i.candidates)
    return {
      ok: false,
      status: 422,
      code: 'no_candidates',
      message: 'This render has no candidate video to score.',
    };
  if (!i.personas)
    return {
      ok: false,
      status: 422,
      code: 'no_personas',
      message: 'Build the personas first: the Swarm needs at least one enabled persona.',
    };
  if (i.plannedCalls > i.maxLlmCalls)
    return {
      ok: false,
      status: 422,
      code: 'over_budget',
      message: `This run needs ${i.plannedCalls} model calls, over the event's budget of ${i.maxLlmCalls}.`,
    };
  return { ok: true };
}

export interface SwarmState {
  candidates: Array<{ status: CandidateStatus }>;
  /** This run's evaluations (rows are recreated by every run). */
  evaluations: Array<{ status: RunStatus }>;
  /** This run's editor jobs. */
  editorJobs: Array<{ status: RunStatus }>;
  /** The newest swarm.aggregate job of the render, if any. */
  lastAggregate: { status: RunStatus; createdAt: Date } | null;
  /** When the newest verdict settled: an aggregate older than this is stale. */
  lastVerdictAt: Date | null;
  quorum: number;
}

export type SwarmNext =
  | { kind: 'wait' }
  | { kind: 'spawn' }
  | { kind: 'aggregate' }
  | { kind: 'done' }
  | { kind: 'below_quorum'; done: number; total: number }
  | { kind: 'aggregate_failed' }
  | { kind: 'no_candidates' };

const settled = (s: RunStatus) => s === 'done' || s === 'failed';

/** What the orchestrator does after any swarm job settles. */
export function decideSwarm(s: SwarmState): SwarmNext {
  const active = s.candidates.filter((c) => c.status !== 'expected' && c.status !== 'failed');
  if (!active.length) return { kind: 'no_candidates' };
  if (active.some((c) => c.status === 'received')) return { kind: 'wait' };
  if (active.some((c) => c.status === 'analyzing' || c.status === 'perceiving'))
    return { kind: 'wait' };
  if (!s.evaluations.length) return { kind: 'spawn' };
  if (
    !s.evaluations.every((e) => settled(e.status)) ||
    !s.editorJobs.every((j) => settled(j.status))
  )
    return { kind: 'wait' };
  if (active.every((c) => c.status === 'scored')) return { kind: 'done' };
  const agg = s.lastAggregate;
  if (agg && !settled(agg.status)) return { kind: 'wait' };
  const fresh = agg && (!s.lastVerdictAt || agg.createdAt >= s.lastVerdictAt);
  if (agg?.status === 'failed' && fresh) return { kind: 'aggregate_failed' };
  const done = s.evaluations.filter((e) => e.status === 'done').length;
  if (done / s.evaluations.length < s.quorum)
    return { kind: 'below_quorum', done, total: s.evaluations.length };
  return { kind: 'aggregate' };
}

type Step = RenderProgress['steps'][number];
const iso = (d: Date | null | undefined) => d?.toISOString() ?? null;

/** The Renders screen's four Swarm steps, from the candidates, verdicts and jobs of this run. */
export function swarmSteps(i: {
  renderCompleted: boolean;
  candidates: Array<{
    status: CandidateStatus;
    dossierKey: string | null;
    timelineText: string | null;
  }>;
  evaluations: Array<{ status: RunStatus; createdAt: Date; updatedAt: Date }>;
  analyzeJobs: Array<{ status: RunStatus; createdAt: Date; finishedAt: Date | null }>;
  perceiveJobs: Array<{ status: RunStatus; createdAt: Date; finishedAt: Date | null }>;
  lastAggregate: {
    status: RunStatus;
    createdAt: Date;
    finishedAt: Date | null;
    lastError: string | null;
  } | null;
  next: SwarmNext | null;
}): Step[] {
  const pending = (key: Step['key']): Step => ({
    key,
    status: 'pending',
    startedAt: null,
    finishedAt: null,
    detail: null,
    error: null,
  });
  if (!i.renderCompleted)
    return [pending('analyze'), pending('perceive'), pending('swarm'), pending('score')];

  const live = i.candidates.filter((c) => c.status !== 'expected' && c.status !== 'failed');
  const n = live.length;
  const first = (rows: Array<{ createdAt: Date }>) =>
    rows.length ? new Date(Math.min(...rows.map((r) => r.createdAt.getTime()))) : null;
  const last = (rows: Array<{ finishedAt: Date | null }>) => {
    const t = rows.map((r) => r.finishedAt?.getTime() ?? 0).filter(Boolean);
    return t.length ? new Date(Math.max(...t)) : null;
  };

  const analyzed = live.filter((c) => c.dossierKey).length;
  const analyzing = live.some((c) => c.status === 'analyzing');
  const analyze: Step = {
    key: 'analyze',
    status: analyzing ? 'active' : n && analyzed === n ? 'done' : n ? 'pending' : 'failed',
    startedAt: iso(first(i.analyzeJobs)),
    finishedAt: analyzing ? null : iso(last(i.analyzeJobs)),
    detail: n ? `${analyzed} of ${n} candidates measured` : null,
    error: n ? null : 'No candidate could be measured.',
  };

  const perceived = live.filter((c) => c.timelineText).length;
  const perceiving = live.some((c) => c.status === 'perceiving');
  const perceive: Step = {
    key: 'perceive',
    status: perceiving ? 'active' : n && perceived === n ? 'done' : 'pending',
    startedAt: iso(first(i.perceiveJobs)),
    finishedAt: perceiving ? null : iso(last(i.perceiveJobs)),
    detail: perceived || perceiving ? `${perceived} of ${n} candidates described` : null,
    error: null,
  };

  const total = i.evaluations.length;
  const done = i.evaluations.filter((e) => e.status === 'done').length;
  const failed = i.evaluations.filter((e) => e.status === 'failed').length;
  const open = total - done - failed;
  const swarm: Step = {
    key: 'swarm',
    status: !total ? 'pending' : open ? 'active' : done ? 'done' : 'failed',
    startedAt: iso(first(i.evaluations)),
    finishedAt:
      total && !open
        ? iso(new Date(Math.max(...i.evaluations.map((e) => e.updatedAt.getTime()))))
        : null,
    detail: total ? `${done} of ${total} verdicts${failed ? `, ${failed} failed` : ''}` : null,
    error: total && !open && !done ? 'Every persona run failed.' : null,
  };

  const agg = i.lastAggregate;
  const scored = n > 0 && live.every((c) => c.status === 'scored');
  const score: Step = scored
    ? {
        key: 'score',
        status: 'done',
        startedAt: iso(agg?.createdAt),
        finishedAt: iso(agg?.finishedAt),
        detail: 'FEO scores and ranking ready',
        error: null,
      }
    : i.next?.kind === 'aggregate_failed'
      ? {
          key: 'score',
          status: 'failed',
          startedAt: iso(agg?.createdAt),
          finishedAt: iso(agg?.finishedAt),
          detail: null,
          error: agg?.lastError ?? 'Scoring failed.',
        }
      : i.next?.kind === 'below_quorum'
        ? {
            key: 'score',
            status: 'failed',
            startedAt: null,
            finishedAt: null,
            detail: `${i.next.done} of ${i.next.total} verdicts`,
            error: 'Too few verdicts to score; retry the failed ones.',
          }
        : agg && !settled(agg.status)
          ? {
              key: 'score',
              status: 'active',
              startedAt: iso(agg.createdAt),
              finishedAt: null,
              detail: 'Computing FEO scores',
              error: null,
            }
          : pending('score');

  return [analyze, perceive, swarm, score];
}
