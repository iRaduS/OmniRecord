import type {
  OmniMixJobStatus,
  OmniMixWebhook,
  RenderProgress,
  SwarmConfig,
} from '@omnirecord/contracts';

type RenderStatus = RenderProgress['status'];
type EventStatus =
  'draft' | 'collecting' | 'rendering' | 'scoring' | 'review' | 'completed' | 'failed';
type MediaStatus = 'pending_upload' | 'uploaded' | 'probing' | 'ready' | 'rejected';

/** Render lifecycle rank: a status never moves to a lower rank, and rank 3 is final. */
const RANK: Record<RenderStatus, number> = {
  queued: 0,
  submitted: 1,
  running: 2,
  completed: 3,
  failed: 3,
  cancelled: 3,
};
export const isFinal = (s: RenderStatus) => RANK[s] === 3;
export const IN_FLIGHT: RenderStatus[] = ['queued', 'submitted', 'running'];

/** Events Generate may start from (DATA_MODEL.md: collecting or review; failed renders too). */
export const GENERATE_FROM: EventStatus[] = ['collecting', 'review', 'failed'];

export type GenerateCheck =
  { ok: true } | { ok: false; status: 409 | 422; code: string; message: string };

export function checkGenerate(i: {
  eventStatus: EventStatus;
  /** Every song of the event; rejected ones are ignored. */
  trackStatuses: MediaStatus[];
  readyClips: number;
  minReadyClips: number;
  latestRender: RenderStatus | null;
}): GenerateCheck {
  if (i.latestRender && IN_FLIGHT.includes(i.latestRender))
    return {
      ok: false,
      status: 409,
      code: 'render_in_progress',
      message: 'A render is already running for this event.',
    };
  if (!GENERATE_FROM.includes(i.eventStatus))
    return {
      ok: false,
      status: 409,
      code: 'event_not_ready',
      message:
        i.eventStatus === 'draft'
          ? 'Publish the upload link before generating.'
          : 'This event can’t generate while it is scoring or after a winner was picked.',
    };
  const songs = i.trackStatuses.filter((s) => s !== 'rejected');
  if (!songs.length || songs.some((s) => s !== 'ready'))
    return {
      ok: false,
      status: 422,
      code: 'track_not_ready',
      message: songs.length
        ? 'Wait until every song is checked, or remove the ones that didn’t upload.'
        : 'Upload at least one song first.',
    };
  if (i.readyClips < i.minReadyClips)
    return {
      ok: false,
      status: 422,
      code: 'not_enough_clips',
      message: `Generate needs at least ${i.minReadyClips} ready clips; this event has ${i.readyClips}.`,
    };
  return { ok: true };
}

/** What OmniMix reported, from a webhook or a status poll. */
export type OmniMixSignal =
  | { kind: 'submitted' }
  | { kind: 'started'; modelVersion?: string }
  | { kind: 'progress'; progress: number; stage?: string }
  | { kind: 'candidate'; index: number; durationS?: number; width?: number; height?: number }
  | {
      kind: 'completed';
      candidates: Array<{ index: number; durationS?: number }>;
      modelVersion?: string;
    }
  | { kind: 'failed'; code: string; message: string; retryable: boolean }
  | { kind: 'cancelled' };

export interface RenderPatch {
  status?: RenderStatus;
  progress?: number;
  stage?: string;
  modelVersion?: string;
  error?: { code: string; message: string; retryable: boolean };
  submitted?: true;
  completed?: true;
}

export interface RenderDecision {
  render?: RenderPatch;
  /** Candidates OmniMix says are uploaded: verify the objects, then mark them `received`. */
  received?: Array<{ index: number; durationS?: number; width?: number; height?: number }>;
  /** Candidates still `expected` become `failed`. */
  closeExpected?: true;
  event?: EventStatus;
}

const advance = (from: RenderStatus, to: RenderStatus) => (RANK[to] > RANK[from] ? to : undefined);

/**
 * Applying an OmniMix signal to a render. Idempotent and order-tolerant: signals may repeat or arrive
 * late, statuses never move backwards, and nothing changes after completed, failed or cancelled.
 */
export function decideRender(
  state: { status: RenderStatus; progress: number | null },
  signal: OmniMixSignal,
): RenderDecision {
  if (isFinal(state.status)) return {};
  switch (signal.kind) {
    case 'submitted': {
      const status = advance(state.status, 'submitted');
      return status ? { render: { status, submitted: true } } : {};
    }
    case 'started':
      return {
        render: { status: advance(state.status, 'running'), modelVersion: signal.modelVersion },
      };
    case 'progress':
      return {
        render: {
          status: advance(state.status, 'running'),
          progress: Math.max(state.progress ?? 0, signal.progress),
          stage: signal.stage,
        },
      };
    case 'candidate':
      return {
        render: { status: advance(state.status, 'running') },
        received: [
          {
            index: signal.index,
            durationS: signal.durationS,
            width: signal.width,
            height: signal.height,
          },
        ],
      };
    case 'completed':
      if (!signal.candidates.length)
        return decideRender(state, {
          kind: 'failed',
          code: 'no_candidates',
          message: 'OmniMix-1 finished without a candidate.',
          retryable: true,
        });
      return {
        render: {
          status: 'completed',
          progress: 1,
          completed: true,
          modelVersion: signal.modelVersion,
        },
        received: signal.candidates,
        closeExpected: true,
        event: 'scoring',
      };
    case 'failed':
      return {
        render: {
          status: 'failed',
          error: { code: signal.code, message: signal.message, retryable: signal.retryable },
          completed: true,
        },
        closeExpected: true,
        event: 'failed',
      };
    case 'cancelled':
      return {
        render: {
          status: 'cancelled',
          error: { code: 'cancelled', message: 'The render was cancelled.', retryable: true },
          completed: true,
        },
        closeExpected: true,
        event: 'failed',
      };
  }
}

export function signalFromWebhook(w: OmniMixWebhook): OmniMixSignal {
  switch (w.type) {
    case 'job.started':
      return { kind: 'started', modelVersion: w.data.modelVersion };
    case 'job.progress':
      return { kind: 'progress', progress: w.data.progress, stage: w.data.stage };
    case 'candidate.ready':
      return {
        kind: 'candidate',
        index: w.data.index,
        durationS: w.data.durationS,
        width: w.data.width,
        height: w.data.height,
      };
    case 'job.completed':
      return {
        kind: 'completed',
        candidates: w.data.candidates,
        modelVersion: w.data.modelVersion,
      };
    case 'job.failed':
      return { kind: 'failed', ...w.data };
  }
}

const orUndefined = <T>(v: T | null | undefined) => v ?? undefined;

/** A status poll as the signals it implies, in order. */
export function signalsFromStatus(s: OmniMixJobStatus): OmniMixSignal[] {
  const ready = s.candidates
    .filter((c) => c.status === 'uploaded')
    .map((c) => ({
      index: c.index,
      durationS: orUndefined(c.durationS),
      width: orUndefined(c.width),
      height: orUndefined(c.height),
    }));
  switch (s.status) {
    case 'queued':
      return [{ kind: 'submitted' }];
    case 'running':
      return [
        { kind: 'started', modelVersion: s.modelVersion },
        { kind: 'progress', progress: s.progress ?? 0, stage: orUndefined(s.stage) },
        ...ready.map((c) => ({ kind: 'candidate' as const, ...c })),
      ];
    case 'completed':
      return [
        ...ready.map((c) => ({ kind: 'candidate' as const, ...c })),
        { kind: 'completed', candidates: ready, modelVersion: s.modelVersion },
      ];
    case 'failed':
      return [
        {
          kind: 'failed',
          code: s.error?.code ?? 'failed',
          message: s.error?.message ?? 'OmniMix-1 failed without a reason.',
          retryable: true,
        },
      ];
    case 'cancelled':
      return [{ kind: 'cancelled' }];
  }
}

export const timedOut = (submittedAt: Date, now: Date, timeoutMin: number) =>
  now.getTime() - submittedAt.getTime() > timeoutMin * 60_000;

/** Video A, B, C… (OmniMix renders at most 20 candidates per job). */
export const candidateLetter = (index: number) => String.fromCharCode(65 + index);

const STAGE: Record<string, string> = {
  downloading: 'downloading clips',
  analyzing: 'analysing the clips',
  tagging: 'tagging shots',
  planning: 'planning the edit',
  bridging: 'generating transitions',
  rendering: 'rendering',
};

/** The Renders screen's step list: snapshot, OmniMix, then the Swarm's steps (pending when absent). */
export function renderSteps(r: {
  status: RenderStatus;
  createdAt: Date;
  submittedAt: Date | null;
  completedAt: Date | null;
  progress: number | null;
  stage: string | null;
  error: { message?: string } | null;
  clipCount: number;
  candidates: Array<{ status: string }>;
  swarmSteps?: RenderProgress['steps'];
}): RenderProgress['steps'] {
  const iso = (d: Date | null) => d?.toISOString() ?? null;
  const got = r.candidates.filter((c) => c.status !== 'expected' && c.status !== 'failed').length;
  const omnimix: RenderProgress['steps'][number] = {
    key: 'omnimix',
    status:
      r.status === 'completed'
        ? 'done'
        : r.status === 'failed' || r.status === 'cancelled'
          ? 'failed'
          : 'active',
    startedAt: iso(r.submittedAt ?? r.createdAt),
    finishedAt: isFinal(r.status) ? iso(r.completedAt) : null,
    detail:
      r.status === 'queued'
        ? 'Sending the clips to the GPU cluster'
        : r.status === 'submitted'
          ? 'Waiting for a free GPU slot'
          : r.status === 'running'
            ? [
                `${got} of ${r.candidates.length} candidates ready`,
                r.stage ? (STAGE[r.stage] ?? r.stage) : null,
                `${Math.round((r.progress ?? 0) * 100)}%`,
              ]
                .filter(Boolean)
                .join(' · ')
            : `${got} of ${r.candidates.length} candidates`,
    error:
      r.status === 'failed' || r.status === 'cancelled' ? (r.error?.message ?? 'Failed') : null,
  };
  const later =
    r.swarmSteps ??
    (['analyze', 'perceive', 'swarm', 'score'] as const).map((key) => ({
      key,
      status: 'pending' as const,
      startedAt: null,
      finishedAt: null,
      detail: null,
      error: null,
    }));
  return [
    {
      key: 'snapshot',
      status: 'done',
      startedAt: iso(r.createdAt),
      finishedAt: iso(r.createdAt),
      detail: `${r.clipCount} clips`,
      error: null,
    },
    omnimix,
    ...later,
  ];
}

export function idleSwarm(config: SwarmConfig): RenderProgress['swarm'] {
  return {
    total: 0,
    done: 0,
    failed: 0,
    running: 0,
    quorum: config.quorum,
    llmCalls: { used: 0, max: config.maxLlmCalls },
    budgetReached: false,
    cells: [],
    latest: [],
  };
}
