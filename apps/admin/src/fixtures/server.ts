/**
 * An in-browser stand-in for the staff endpoints of docs/API.md, used only with VITE_USE_FIXTURES=true.
 * It keeps state (exclusions, persona edits, link status, selections, renders) in sessionStorage, and a
 * render started with Generate advances on the clock, so the Swarm screens animate on real state changes
 * of this fake backend, exactly as they will on the API's.
 */
import { ApiFailure } from '../api/client';
import {
  AddClipsBodySchema,
  CompleteAddedClipsBodySchema,
  CreateEventBodySchema,
  PatchArtistBodySchema,
  TRACK_UPLOAD_LIMITS,
  hasArtistLinks,
  type CandidatesResponse,
  type Clip,
  type EventDetail,
  type IngestionRequestSummary,
  type Invitation,
  type Job,
  type Member,
  type OrgRole,
  type Persona,
  type RenderProgress,
  type UploadLink,
} from '@omnirecord/contracts';
import {
  CANDIDATES,
  DUR,
  FACTS,
  ORG,
  ORG2,
  PERSONAS,
  USER,
  buildCandidateScores,
  fanName,
} from './data';

const KEY = 'omni-fixtures-v3';
/** Generated stand-in stills (design/brand/PROMPTS.md); the draft event has no photo yet. */
const COVERS: Record<string, string> = {
  'ev-selene': '/demo/clip-10.webp',
  'ev-lanterns': '/demo/clip-6.webp',
  'ev-ferry': '/demo/clip-9.webp',
};
const UPLOAD_URL = import.meta.env.VITE_UPLOAD_URL ?? 'http://localhost:5175';

interface RenderSim {
  id: string;
  eventId: string;
  startedAt: number;
  /** 'instant' renders are already complete (the seeded demo). */
  mode: 'instant' | 'live';
  failedCells: string[];
  retriedAt: Record<string, number>;
  anomalies: string[];
}

interface EventRow {
  id: string;
  orgId: string;
  artist: string;
  links?: EventDetail['artist']['links'];
  personaRequest?: IngestionRequestSummary;
  /** Clock times (ms) at which a simulated probe or ingestion finishes. */
  personaReadyAt?: number;
  /** Clock time (ms) at which each probing song is checked. */
  trackReadyAt?: Record<string, number>;
  title: string;
  venue: string;
  city: string;
  startsAt: string;
  status: EventDetail['status'];
  personaStatus: EventDetail['personaStatus'];
  tracks: EventDetail['tracks'];
  readyClips: number;
  rejected: number;
  probing: number;
  link: UploadLink | null;
  renderIds: string[];
  selectedCandidateId: string | null;
}

/** A clip someone on the team added from the dashboard; checked on the clock like the analyzer. */
interface AddedClip {
  id: string;
  submissionId: string;
  filename: string;
  durationS: number;
  status: 'pending_upload' | 'probing';
  createdAt: number;
  /** Clock time (ms) at which the simulated check finishes; set once the upload completes. */
  readyAt?: number;
}

interface State {
  events: EventRow[];
  excluded: Record<string, boolean>;
  personas: Record<string, Persona[]>;
  renders: Record<string, RenderSim>;
  /** Added later; filled on first use so older saved states keep working. */
  orgs?: { id: string; name: string; role: OrgRole }[];
  members?: Record<string, Member[]>;
  invites?: Record<string, Invitation[]>;
  /** Clips added from the dashboard, per event. */
  added?: Record<string, AddedClip[]>;
}

const now = () => Date.now();
const isoAgo = (ms: number) => new Date(now() - ms).toISOString();

function link(
  id: string,
  token: string,
  status: UploadLink['status'],
  submissions: number,
): UploadLink {
  return {
    id,
    url: `${UPLOAD_URL}/u/${token}`,
    status,
    opensAt: '2026-12-12T17:00:00Z',
    closesAt: '2026-12-14T23:59:00Z',
    maxSubmissions: 2000,
    submissions,
    createdAt: '2026-12-08T10:00:00Z',
  };
}

/** A finished ingestion request, as the API reports it. */
function done(id: string, at: string): IngestionRequestSummary {
  return { id, status: 'completed', requestedAt: at, completedAt: at, error: null };
}

function seed(): State {
  return {
    events: [
      {
        id: 'ev-selene',
        orgId: ORG.id,
        artist: 'Selene Arcade',
        links: {
          youtube: 'https://www.youtube.com/@selenearcade',
          instagram: 'https://www.instagram.com/selenearcade',
          tiktok: 'https://www.tiktok.com/@selenearcade',
        },
        personaRequest: done('rq-selene', '2026-12-10T09:12:00Z'),
        title: 'Live at Arena',
        venue: 'Arena',
        city: 'Bucharest',
        startsAt: '2026-12-12T20:00:00Z',
        status: 'review',
        personaStatus: 'ready',
        tracks: [
          {
            id: 'tr-demo-1',
            filename: 'selene-arcade-encore-mix.wav',
            status: 'ready',
            durationS: 181,
            rejectReason: null,
          },
        ],
        readyClips: 48,
        rejected: 3,
        probing: 1,
        link: link('ln-selene', 'k7Q2sV9xSeLeNe', 'active', 61),
        renderIds: ['rn-selene'],
        selectedCandidateId: null,
      },
      {
        id: 'ev-lanterns',
        orgId: ORG.id,
        artist: 'Paper Lanterns',
        links: {
          youtube: null,
          instagram: 'https://www.instagram.com/paperlanterns',
          tiktok: null,
        },
        personaRequest: done('rq-lanterns', '2026-12-04T10:00:00Z'),
        title: 'Winter Tour',
        venue: 'Sala Palatului',
        city: 'Bucharest',
        startsAt: '2026-12-05T19:30:00Z',
        status: 'collecting',
        personaStatus: 'ready',
        tracks: [
          {
            id: 'tr-demo-2',
            filename: 'paper-lanterns-snowfall.wav',
            status: 'ready',
            durationS: 181,
            rejectReason: null,
          },
        ],
        readyClips: 26,
        rejected: 2,
        probing: 0,
        link: link('ln-lanterns', 'p4LaNtErNs8w', 'active', 31),
        renderIds: [],
        selectedCandidateId: null,
      },
      {
        id: 'ev-ferry',
        orgId: ORG.id,
        artist: 'Midnight Ferry',
        links: { youtube: null, instagram: null, tiktok: 'https://www.tiktok.com/@midnightferry' },
        personaRequest: {
          ...done('rq-ferry', '2026-12-11T08:00:00Z'),
          status: 'failed',
          error: {
            code: 'profile_private',
            message: 'The TikTok profile is private, so there was nothing to read.',
          },
        },
        title: 'Club Night',
        venue: 'Form Space',
        city: 'Cluj-Napoca',
        startsAt: '2026-12-19T22:00:00Z',
        status: 'collecting',
        personaStatus: 'fallback',
        tracks: [
          {
            id: 'tr-demo-3',
            filename: 'midnight-ferry-tide.mp3',
            status: 'ready',
            durationS: 176,
            rejectReason: null,
          },
        ],
        readyClips: 9,
        rejected: 1,
        probing: 2,
        link: link('ln-ferry', 'f3RrYn1ghT', 'paused', 12),
        renderIds: [],
        selectedCandidateId: null,
      },
      {
        id: 'ev-lumen',
        orgId: ORG.id,
        artist: 'Lumen Field',
        title: 'Summer Festival',
        venue: 'Romexpo',
        city: 'Bucharest',
        startsAt: '2027-06-20T18:00:00Z',
        status: 'draft',
        personaStatus: 'none',
        links: { youtube: null, instagram: null, tiktok: null },
        tracks: [],
        readyClips: 0,
        rejected: 0,
        probing: 0,
        link: null,
        renderIds: [],
        selectedCandidateId: null,
      },
    ],
    excluded: { 'ev-selene:clip-7': true, 'ev-selene:clip-19': true },
    personas: {},
    renders: {
      'rn-selene': {
        id: 'rn-selene',
        eventId: 'ev-selene',
        startedAt: Date.parse('2026-12-12T23:10:00Z'),
        mode: 'instant',
        failedCells: [],
        retriedAt: {},
        anomalies: ['aesthetic-curator:cand-e'],
      },
    },
  };
}

let state: State = load();
function load(): State {
  try {
    const raw = sessionStorage.getItem(KEY);
    if (raw) return JSON.parse(raw) as State;
  } catch {
    /* fresh state */
  }
  return seed();
}
function save() {
  sessionStorage.setItem(KEY, JSON.stringify(state));
}
export function resetFixtures() {
  state = seed();
  save();
}

/* ---------- Orgs, members, invites (demo) ---------- */
const member = (
  userId: string,
  displayName: string,
  email: string,
  role: OrgRole,
  daysAgo: number,
) => ({
  userId,
  displayName,
  email,
  role,
  joinedAt: isoAgo(daysAgo * 86_400_000),
});
function orgData() {
  state.orgs ??= [
    { id: ORG.id, name: ORG.name, role: 'owner' },
    { id: ORG2.id, name: ORG2.name, role: 'member' },
  ];
  state.members ??= {
    [ORG.id]: [
      member(USER.id, USER.displayName, USER.email, 'owner', 40),
      member('user-2', 'Mihai Petrescu', 'mihai@northside.example', 'admin', 21),
      member('user-3', 'Ioana Radu', 'ioana@northside.example', 'member', 6),
    ],
    [ORG2.id]: [
      member('user-4', 'Tudor Ene', 'tudor@harbour.example', 'owner', 90),
      member(USER.id, USER.displayName, USER.email, 'member', 12),
    ],
  };
  state.invites ??= {
    [ORG.id]: [
      {
        id: 'inv-1',
        email: 'andrei@northside.example',
        role: 'member',
        invitedBy: USER.displayName,
        createdAt: isoAgo(2 * 86_400_000),
        expiresAt: new Date(now() + 12 * 86_400_000).toISOString(),
        url: `${location.origin}/invite/demo-invite-andrei`,
      },
    ],
  };
  return { orgs: state.orgs, members: state.members, invites: state.invites };
}

function fail(status: number, code: string, message: string, retryable = false): never {
  throw new ApiFailure(message, code, status, retryable);
}

function ev(id: string) {
  const e =
    state.events.find((x) => x.id === id) ??
    fail(
      404,
      'not_found',
      'This event does not exist or you are not a member of its organisation.',
    );
  return advance(e);
}

/**
 * Moves the simulated song check and ingestion along the clock, like the analyzer would.
 * A profile link containing "notfound" makes ingestion fail, so the retry state can be seen.
 */
function advance(e: EventRow): EventRow {
  for (const t of e.tracks) {
    const at = e.trackReadyAt?.[t.id];
    if (t.status === 'probing' && at && now() >= at) {
      Object.assign(t, { status: 'ready', durationS: 180 });
      delete e.trackReadyAt![t.id];
      save();
    }
  }
  if (e.personaStatus === 'pending' && e.personaReadyAt && now() >= e.personaReadyAt) {
    const links = Object.values(e.links ?? {})
      .filter(Boolean)
      .join(' ');
    const failed = /notfound/i.test(links);
    const at = new Date().toISOString();
    if (failed) {
      e.personaStatus = state.personas[e.id] ? 'ready' : 'failed';
      e.personaRequest = {
        ...e.personaRequest!,
        status: 'failed',
        completedAt: at,
        error: {
          code: 'profile_not_found',
          message: "One of the profiles couldn't be found. Check the links and try again.",
        },
      };
    } else {
      e.personaStatus = 'ready';
      e.personaRequest = {
        ...e.personaRequest!,
        status: 'completed',
        completedAt: at,
        error: null,
      };
      state.personas[e.id] = PERSONAS.map((p) => ({ ...p, id: `-` }));
    }
    e.personaReadyAt = undefined;
    save();
  }
  return e;
}

function personasFor(eventId: string): Persona[] {
  const e = ev(eventId);
  // A rebuild keeps the current set until the new one arrives.
  if (state.personas[eventId]) return state.personas[eventId]!;
  if (e.personaStatus !== 'ready' && e.personaStatus !== 'fallback') return [];
  state.personas[eventId] = PERSONAS.map((p) => ({ ...p, fanShare: p.fanShare ?? p.weight }));
  return state.personas[eventId]!;
}

/* ---------- Clips ---------- */
function clipsFor(eventId: string): Clip[] {
  const e = ev(eventId);
  const total = e.readyClips + e.rejected + e.probing;
  const reasons = [
    '17 seconds. Over the 15-second limit.',
    'The file could not be read as video.',
    'No video stream in the file.',
  ];
  return Array.from({ length: total }, (_, i): Clip => {
    const n = i + 1;
    const id = `clip-${n}`;
    const isRejected = i >= e.readyClips && i < e.readyClips + e.rejected;
    const isProbing = i >= e.readyClips + e.rejected;
    const fans = [fanName(i), ...(i % 4 === 0 ? [fanName(i + 7)] : [])];
    return {
      id,
      index: n,
      filename: `IMG_${4400 + n}.MOV`,
      durationS: isProbing
        ? null
        : isRejected && i === e.readyClips
          ? 17.2
          : 9 + ((i * 37) % 60) / 10,
      status: isRejected ? 'rejected' : isProbing ? 'probing' : 'ready',
      rejectReason: isRejected ? (reasons[(i - e.readyClips) % reasons.length] ?? null) : null,
      excluded: !!state.excluded[`${eventId}:${id}`],
      contributorInitials: fans.map((f) =>
        f
          .split(' ')
          .map((x) => x[0])
          .join(''),
      ),
      // Generated stand-in stills (design/brand/PROMPTS.md); a clip still being checked has no thumbnail yet.
      thumbUrl: isProbing ? null : `/demo/clip-${(i % 10) + 1}.webp`,
      createdAt: isoAgo((total - i) * 60_000),
      source: 'fan',
      addedBy: null,
    };
  }).concat(addedClipsFor(eventId, total));
}

/** The team's own clips after the fans' ones. Like the API, clips still uploading aren't listed. */
function addedClipsFor(eventId: string, before: number): Clip[] {
  return (state.added?.[eventId] ?? [])
    .filter((a) => a.status !== 'pending_upload')
    .map((a, i): Clip => {
      const ready = a.readyAt !== undefined && now() >= a.readyAt;
      const n = before + i + 1;
      return {
        id: a.id,
        index: n,
        filename: a.filename,
        durationS: ready ? a.durationS : null,
        status: ready ? 'ready' : 'probing',
        rejectReason: null,
        excluded: !!state.excluded[`${eventId}:${a.id}`],
        contributorInitials: [],
        thumbUrl: ready ? `/demo/clip-${(n % 10) + 1}.webp` : null,
        createdAt: new Date(a.createdAt).toISOString(),
        source: 'organizer',
        addedBy: USER.displayName,
      };
    });
}

/* ---------- Renders: a clock-driven simulation for live renders ---------- */
const T = { snapshot: 2, omnimix: 18, analyze: 24, perceive: 30, swarm: 66, score: 70 } as const;
const LETTERS = CANDIDATES.map((c) => c.letter);

function evalSchedule(sim: RenderSim) {
  // 40 verdicts: persona × candidate, spread over the swarm window, 4 running at a time.
  const cells: { key: string; start: number; end: number }[] = [];
  let k = 0;
  for (const c of LETTERS) {
    for (const p of PERSONAS) {
      const start =
        T.perceive + (k * (T.swarm - T.perceive - 4)) / (LETTERS.length * PERSONAS.length);
      cells.push({ key: `${p.key}:cand-${c.toLowerCase()}`, start, end: start + 3.6 });
      k++;
    }
  }
  void sim;
  return cells;
}

function elapsed(sim: RenderSim) {
  return sim.mode === 'instant' ? 1e9 : (now() - sim.startedAt) / 1000;
}

function renderProgress(sim: RenderSim): RenderProgress {
  const t = elapsed(sim);
  const at = (s: number) => new Date(sim.startedAt + s * 1000).toISOString();
  const sched = evalSchedule(sim);
  const cellState = (key: string, start: number, end: number) => {
    const retried = sim.retriedAt[key];
    if (sim.failedCells.includes(key) && retried === undefined)
      return t >= end ? 'failed' : t >= start ? 'running' : 'queued';
    if (retried !== undefined) {
      const rt = (retried - sim.startedAt) / 1000;
      return t >= rt + 3 ? 'done' : t >= rt ? 'running' : 'queued';
    }
    return t >= end ? 'done' : t >= start ? 'running' : 'queued';
  };
  const states = sched.map((s) => ({ ...s, status: cellState(s.key, s.start, s.end) }));
  const done = states.filter((s) => s.status === 'done').length;
  const failed = states.filter((s) => s.status === 'failed').length;
  const running = states.filter((s) => s.status === 'running').length;
  const swarmOver =
    t >= T.swarm &&
    running === 0 &&
    states.every((s) => s.status === 'done' || s.status === 'failed');
  const complete = swarmOver && t >= T.score;
  const step = (
    key: RenderProgress['steps'][number]['key'],
    from: number,
    to: number,
    detail: string | null,
  ) => ({
    key,
    status: (key === 'score'
      ? complete
        ? 'done'
        : swarmOver
          ? 'active'
          : 'pending'
      : key === 'swarm'
        ? swarmOver
          ? 'done'
          : t >= from
            ? 'active'
            : 'pending'
        : t >= to
          ? 'done'
          : t >= from
            ? 'active'
            : 'pending') as 'pending' | 'active' | 'done' | 'failed',
    startedAt: t >= from ? at(from) : null,
    finishedAt: (key === 'swarm' ? swarmOver : key === 'score' ? complete : t >= to)
      ? at(to)
      : null,
    detail,
    error: null,
  });
  const received = LETTERS.filter((_, i) => t >= 4 + i * 2);
  const scores = new Map<
    string,
    ReturnType<typeof buildCandidateScores>[number]['byPersona'][number]
  >(
    buildCandidateScores().flatMap((c) =>
      c.byPersona.map((v) => [`${v.personaKey}:${c.id}`, v] as const),
    ),
  );
  const latest = states
    .filter((s) => s.status === 'done')
    .sort((a, b) => b.end - a.end)
    .slice(0, 12)
    .map((s) => {
      const v = scores.get(s.key)!;
      const [personaKey, candidateId] = s.key.split(':') as [string, string];
      return {
        id: s.key,
        personaKey,
        candidateId,
        comment: v.comment ?? '',
        why: v.why ?? '',
        watchedUntilS: v.watchedUntilS[0] ?? DUR,
        personaScore: v.personaScore ?? 0,
        anomaly: sim.anomalies.includes(s.key),
        at: at(s.end),
      };
    });
  return {
    id: sim.id,
    eventId: sim.eventId,
    status: complete ? 'completed' : t < T.snapshot ? 'queued' : 'running',
    createdAt: at(0),
    completedAt: complete ? at(T.score) : null,
    error: null,
    steps: [
      step(
        'snapshot',
        0,
        T.snapshot,
        `${state.events.find((e) => e.id === sim.eventId)?.readyClips ?? 0} ready clips and the songs`,
      ),
      step('omnimix', T.snapshot, T.omnimix, `${received.length} of 8 candidates received`),
      step('analyze', T.omnimix, T.analyze, 'Cuts, sound, energy and beat sync'),
      step('perceive', T.analyze, T.perceive, 'Describing each candidate shot by shot'),
      step('swarm', T.perceive, T.swarm, `${done} of ${states.length} verdicts`),
      step('score', T.swarm, T.score, 'FEO scores and ranking'),
    ],
    candidates: LETTERS.map((l, i) => ({
      id: `cand-${l.toLowerCase()}`,
      letter: l,
      status: complete
        ? 'scored'
        : t >= T.perceive
          ? 'scoring'
          : t >= T.analyze
            ? 'perceiving'
            : t >= T.omnimix
              ? 'analyzing'
              : t >= 4 + i * 2
                ? 'received'
                : 'expected',
      durationS: t >= 4 + i * 2 ? DUR : null,
    })),
    personas: PERSONAS.map((p) => ({ key: p.key, name: p.name, weight: p.weight })),
    swarm: {
      total: states.length,
      done,
      failed,
      running,
      quorum: 0.8,
      llmCalls: {
        used: Math.min(400, (t >= T.perceive ? 16 : 0) + done + failed * 2 + running),
        max: 400,
      },
      budgetReached: false,
      cells: states.map((s) => {
        const [personaKey, candidateId] = s.key.split(':') as [string, string];
        const v = scores.get(s.key);
        return {
          personaKey,
          candidateId,
          repeats: [
            {
              status: s.status as 'queued' | 'running' | 'done' | 'failed',
              personaScore: s.status === 'done' ? (v?.personaScore ?? null) : null,
              anomaly: s.status === 'done' && sim.anomalies.includes(s.key),
              error: s.status === 'failed' ? 'The model answered twice without valid JSON.' : null,
            },
          ],
        };
      }),
      latest,
    },
  };
}

function candidatesFor(sim: RenderSim): CandidatesResponse {
  const p = renderProgress(sim);
  if (p.status !== 'completed')
    fail(409, 'not_scored', 'The Swarm is still scoring this render.', true);
  const failed = new Set(
    p.swarm.cells
      .filter((c) => c.repeats.some((r) => r.status === 'failed'))
      .map((c) => `${c.personaKey}:${c.candidateId}`),
  );
  return {
    renderId: sim.id,
    topK: 3,
    quorum: 0.8,
    verdicts: { total: p.swarm.total, done: p.swarm.done, failed: p.swarm.failed },
    llmCalls: p.swarm.llmCalls,
    budgetReached: p.swarm.budgetReached,
    personas: p.personas,
    candidates: buildCandidateScores({ failed, anomalies: new Set(sim.anomalies) }),
  };
}

/* ---------- Jobs ---------- */
function jobsFor(eventId: string): Job[] {
  const e = ev(eventId);
  const jobs: Job[] = [];
  const mk = (
    id: string,
    type: Job['type'],
    status: Job['status'],
    refType: string,
    refId: string,
    ago: number,
    lastError: string | null = null,
    attempts = 1,
  ): Job => ({
    id,
    type,
    status,
    attempts,
    lastError,
    refType,
    refId,
    createdAt: isoAgo(ago),
    finishedAt: status === 'done' || status === 'failed' ? isoAgo(ago - 4000) : null,
  });
  jobs.push(
    mk(
      `job-ing-${eventId}`,
      'ingestion.request',
      e.personaStatus === 'pending' ? 'running' : 'done',
      'event',
      eventId,
      86_400_000,
    ),
  );
  for (const sid of e.renderIds) {
    const sim = state.renders[sid]!;
    const p = renderProgress(sim);
    jobs.push(mk(`job-omx-${sid}`, 'omnimix.submit', 'done', 'render', sid, 3_600_000));
    p.swarm.cells.forEach((c, i) => {
      const r = c.repeats[0]!;
      if (r.status === 'queued') return;
      jobs.push(
        mk(
          `job-ev-${sid}-${i}`,
          'swarm.evaluate',
          r.status === 'failed' ? 'failed' : r.status === 'running' ? 'running' : 'done',
          'evaluation',
          `${c.personaKey}:${c.candidateId}`,
          3_000_000 - i * 1000,
          r.error,
          r.status === 'failed' ? 3 : 1,
        ),
      );
    });
    if (p.status === 'completed')
      jobs.push(mk(`job-agg-${sid}`, 'swarm.aggregate', 'done', 'render', sid, 2_000_000));
  }
  clipsFor(eventId)
    .slice(-6)
    .forEach((c) =>
      jobs.push(
        mk(
          `job-probe-${eventId}-${c.id}`,
          'media.probe',
          c.status === 'probing' ? 'running' : c.status === 'rejected' ? 'failed' : 'done',
          'clip',
          c.id,
          600_000,
          c.status === 'rejected' ? c.rejectReason : null,
        ),
      ),
    );
  return jobs.sort((a, b) => b.createdAt.localeCompare(a.createdAt));
}

/* ---------- Summaries ---------- */
function summary(e: EventRow): EventDetail {
  advance(e);
  const clips = clipsFor(e.id);
  const excluded = clips.filter((c) => c.excluded).length;
  const latest = e.renderIds.length ? state.renders[e.renderIds[e.renderIds.length - 1]!]! : null;
  let status = e.status;
  let latestRender: EventDetail['latestRender'] = null;
  if (latest) {
    const p = renderProgress(latest);
    latestRender = { id: latest.id, status: p.status };
    if (e.selectedCandidateId) status = 'completed';
    else if (p.status === 'completed') status = 'review';
    else
      status =
        p.steps.find((s) => s.key === 'swarm')!.status === 'pending' ? 'rendering' : 'scoring';
  }
  return {
    id: e.id,
    artist: {
      id: `ar-${e.id}`,
      name: e.artist,
      links: e.links ?? { youtube: null, instagram: null, tiktok: null },
    },
    title: e.title,
    venue: e.venue,
    city: e.city,
    startsAt: e.startsAt,
    status,
    personaStatus: e.personaStatus,
    counts: {
      clips: clips.length,
      readyClips: clips.filter((c) => c.status === 'ready' && !c.excluded).length,
      excludedClips: excluded,
      // Fans' visits only; clips the team added aren't submissions on this count.
      submissions: Math.round(clips.filter((c) => c.source === 'fan').length * 0.7),
      contributors: Math.round(clips.filter((c) => c.source === 'fan').length * 0.68),
    },
    tracks: e.tracks,
    link: e.link ? { id: e.link.id, status: e.link.status } : null,
    latestRender,
    selectedCandidateId: e.selectedCandidateId,
    coverUrl: COVERS[e.id] ?? null,
    rules: { minReadyClips: 20 },
    swarmConfig: {
      topK: 3,
      quorum: 0.8,
      maxLlmCalls: 400,
      repeats: 1,
      feoWeights: { absolute: 0.5, relative: 0.3, craft: 0.2 },
    },
  };
}

/* ---------- Router ---------- */
const delay = (ms: number) => new Promise((r) => setTimeout(r, ms));

export async function fixtureFetch(method: string, path: string, body?: unknown): Promise<unknown> {
  await delay(method === 'GET' ? 140 + Math.random() * 160 : 260);
  const url = new URL(path, 'http://x');
  const parts = url.pathname.split('/').filter(Boolean);
  type Params = Record<
    | 'orgId'
    | 'eventId'
    | 'linkId'
    | 'clipId'
    | 'personaId'
    | 'renderId'
    | 'candidateId'
    | 'jobId'
    | 'artistId'
    | 'userId'
    | 'invitationId'
    | 'trackId'
    | 'submissionId',
    string
  >;
  const m = (pattern: string): Params | null => {
    const pp = pattern.split('/').filter(Boolean);
    if (pp.length !== parts.length) return null;
    const out: Record<string, string> = {};
    for (let i = 0; i < pp.length; i++) {
      if (pp[i]!.startsWith(':')) out[pp[i]!.slice(1)] = parts[i]!;
      else if (pp[i] !== parts[i]) return null;
    }
    return out as Params;
  };
  const b = (body ?? {}) as Record<string, unknown>;
  let r: Params | null;

  if (method === 'POST' && m('/auth/login')) return { accessToken: 'fixture' };
  if (method === 'GET' && m('/auth/options')) return { signupOpen: false };
  if (method === 'GET' && m('/me'))
    return {
      user: USER,
      memberships: orgData().orgs.map((o) => ({ orgId: o.id, orgName: o.name, role: o.role })),
    };
  if (method === 'POST' && m('/orgs')) {
    const name = String(b.name ?? '').trim();
    if (!name) fail(400, 'invalid_request', 'name: Name the organisation.');
    const d = orgData();
    const id = `org-${Date.now().toString(36)}`;
    d.orgs.push({ id, name, role: 'owner' });
    d.members[id] = [member(USER.id, USER.displayName, USER.email, 'owner', 0)];
    d.invites[id] = [];
    save();
    return { id, name, slug: id, kind: (b.kind as string) ?? 'organizer', role: 'owner' };
  }
  if (method === 'GET' && (r = m('/orgs/:orgId/members')))
    return { items: orgData().members[r.orgId] ?? [] };
  if (method === 'PATCH' && (r = m('/orgs/:orgId/members/:userId'))) {
    const list = orgData().members[r.orgId] ?? [];
    const target =
      list.find((x) => x.userId === r!.userId) ??
      fail(404, 'not_found', 'This member does not exist.');
    const role = b.role as OrgRole;
    if (
      target.role === 'owner' &&
      role !== 'owner' &&
      list.filter((x) => x.role === 'owner').length < 2
    )
      fail(409, 'last_owner', 'An organisation needs at least one owner. Add another first.');
    target.role = role;
    if (target.userId === USER.id) orgData().orgs.find((o) => o.id === r!.orgId)!.role = role;
    save();
    return target;
  }
  if (method === 'DELETE' && (r = m('/orgs/:orgId/members/:userId'))) {
    const d = orgData();
    d.members[r.orgId] = (d.members[r.orgId] ?? []).filter((x) => x.userId !== r!.userId);
    save();
    return null;
  }
  if (method === 'GET' && (r = m('/orgs/:orgId/invitations')))
    return { items: orgData().invites[r.orgId] ?? [] };
  if (method === 'POST' && (r = m('/orgs/:orgId/invitations'))) {
    const d = orgData();
    const email = String(b.email ?? '')
      .trim()
      .toLowerCase();
    const role = ((b.role as OrgRole) ?? 'member') as OrgRole;
    const list = (d.members[r.orgId] ??= []);
    if (list.some((x) => x.email === email))
      fail(409, 'already_member', 'This person is already in the organisation.');
    const known = Object.values(d.members)
      .flat()
      .find((x) => x.email === email);
    if (known) {
      const added = member(known.userId, known.displayName, email, role, 0);
      list.push(added);
      save();
      return { status: 'added', member: added };
    }
    const id = `inv-${Date.now().toString(36)}`;
    const invitation: Invitation = {
      id,
      email,
      role,
      invitedBy: USER.displayName,
      createdAt: new Date().toISOString(),
      expiresAt: new Date(now() + 14 * 86_400_000).toISOString(),
      url: `${location.origin}/invite/demo-${id}`,
    };
    d.invites[r.orgId] = [
      invitation,
      ...(d.invites[r.orgId] ?? []).filter((i) => i.email !== email),
    ];
    save();
    return { status: 'invited', invitation };
  }
  if (method === 'DELETE' && (r = m('/orgs/:orgId/invitations/:invitationId'))) {
    const d = orgData();
    d.invites[r.orgId] = (d.invites[r.orgId] ?? []).filter((i) => i.id !== r!.invitationId);
    save();
    return null;
  }

  if (method === 'POST' && (r = m('/orgs/:orgId/events'))) {
    const parsed = CreateEventBodySchema.safeParse(body);
    if (!parsed.success)
      fail(400, 'invalid_request', parsed.error.issues.map((i) => i.message).join('; '));
    const d = parsed.data;
    const e: EventRow = {
      id: `ev-${Date.now().toString(36)}`,
      orgId: r.orgId,
      artist: d.artist?.name ?? 'Artist',
      links: {
        youtube: d.artist?.links.youtube ?? null,
        instagram: d.artist?.links.instagram ?? null,
        tiktok: d.artist?.links.tiktok ?? null,
      },
      title: d.title,
      venue: d.venue,
      city: d.city,
      startsAt: d.startsAt,
      status: 'draft',
      personaStatus: 'none',
      tracks: [],
      readyClips: 0,
      rejected: 0,
      probing: 0,
      link: null,
      renderIds: [],
      selectedCandidateId: null,
    };
    state.events.unshift(e);
    save();
    return summary(e);
  }
  if (method === 'PATCH' && (r = m('/orgs/:orgId/artists/:artistId'))) {
    const e =
      state.events.find((x) => `ar-${x.id}` === r!.artistId) ??
      fail(
        404,
        'not_found',
        'This artist does not exist or you are not a member of its organisation.',
      );
    const parsed = PatchArtistBodySchema.safeParse(body);
    if (!parsed.success)
      fail(400, 'invalid_request', parsed.error.issues.map((i) => i.message).join('; '));
    if (parsed.data.name) e.artist = parsed.data.name;
    if (parsed.data.links)
      e.links = {
        youtube: parsed.data.links.youtube ?? null,
        instagram: parsed.data.links.instagram ?? null,
        tiktok: parsed.data.links.tiktok ?? null,
      };
    save();
    return { id: r.artistId, name: e.artist, links: e.links };
  }
  if (method === 'POST' && (r = m('/orgs/:orgId/events/:eventId/tracks'))) {
    const e = ev(r.eventId);
    if (e.tracks.filter((t) => t.status !== 'rejected').length >= TRACK_UPLOAD_LIMITS.maxTracks)
      fail(
        409,
        'too_many_tracks',
        `An event takes up to ${TRACK_UPLOAD_LIMITS.maxTracks} songs. Remove one to add another.`,
      );
    const id = `tr-${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`;
    e.tracks.push({
      id,
      filename: String(b.filename ?? 'song.wav'),
      status: 'pending_upload',
      durationS: null,
      rejectReason: null,
    });
    save();
    return { trackId: id, putUrl: 'fixture://track', headers: {} };
  }
  if (method === 'POST' && (r = m('/orgs/:orgId/events/:eventId/tracks/:trackId/complete'))) {
    const e = ev(r.eventId);
    const t = e.tracks.find((x) => x.id === r!.trackId);
    if (!t) fail(404, 'not_found', 'This song does not exist.');
    t.status = 'probing';
    e.trackReadyAt = { ...e.trackReadyAt, [t.id]: now() + 4000 };
    save();
    return t;
  }
  if (method === 'DELETE' && (r = m('/orgs/:orgId/events/:eventId/tracks/:trackId'))) {
    const e = ev(r.eventId);
    e.tracks = e.tracks.filter((x) => x.id !== r!.trackId);
    save();
    return null;
  }
  if (method === 'POST' && (r = m('/orgs/:orgId/events/:eventId/ingestion'))) {
    const e = ev(r.eventId);
    if (!e.links || !hasArtistLinks(e.links))
      fail(
        422,
        'artist_links_required',
        "Add the artist's YouTube, Instagram or TikTok link first. The personas are built from those profiles.",
      );
    if (e.personaStatus === 'pending')
      fail(
        409,
        'ingestion_in_progress',
        'The personas are already being built. They appear here when ingestion finishes.',
      );
    e.personaStatus = 'pending';
    e.personaRequest = {
      id: `rq-${Date.now().toString(36)}`,
      status: 'requested',
      requestedAt: new Date().toISOString(),
      completedAt: null,
      error: null,
    };
    e.personaReadyAt = now() + 7000;
    save();
    const personas = personasFor(e.id);
    return {
      status: 'pending',
      personas,
      facts: null,
      source: personas.length ? 'ingestion' : null,
      request: e.personaRequest,
    };
  }
  if (method === 'GET' && (r = m('/orgs/:orgId/events')))
    return { items: state.events.filter((e) => e.orgId === r!.orgId).map(summary) };
  if (method === 'GET' && (r = m('/orgs/:orgId/events/:eventId'))) return summary(ev(r.eventId));

  if (method === 'GET' && (r = m('/orgs/:orgId/events/:eventId/links'))) {
    const e = ev(r.eventId);
    return { items: e.link ? [e.link] : [] };
  }
  if (method === 'POST' && (r = m('/orgs/:orgId/events/:eventId/links'))) {
    const e = ev(r.eventId);
    if (!e.tracks.some((t) => ['uploaded', 'probing', 'ready'].includes(t.status)))
      fail(422, 'track_required', 'Upload a song first. The link opens once a song is in.');
    e.link = link(`ln-${Date.now()}`, Math.random().toString(36).slice(2, 14), 'active', 0);
    if (e.status === 'draft') e.status = 'collecting';
    save();
    return e.link;
  }
  if (method === 'PATCH' && (r = m('/orgs/:orgId/events/:eventId/links/:linkId'))) {
    const e = ev(r.eventId);
    if (!e.link || e.link.id !== r.linkId) fail(404, 'not_found', 'This link no longer exists.');
    const action = b.action as string;
    e.link.status =
      action === 'pause'
        ? 'paused'
        : action === 'resume'
          ? 'active'
          : action === 'revoke'
            ? 'revoked'
            : e.link.status;
    save();
    return e.link;
  }

  if (method === 'GET' && (r = m('/orgs/:orgId/events/:eventId/clips'))) {
    const all = clipsFor(r.eventId);
    const status = url.searchParams.get('status');
    const exc = url.searchParams.get('excluded');
    const items = all.filter(
      (c) =>
        (!status || status === 'all' || c.status === status) &&
        (exc === null || String(c.excluded) === exc),
    );
    return { items, total: items.length, nextCursor: null };
  }
  if (method === 'POST' && (r = m('/orgs/:orgId/events/:eventId/submissions'))) {
    ev(r.eventId);
    const parsed = AddClipsBodySchema.safeParse(body);
    if (!parsed.success)
      fail(400, 'invalid_request', parsed.error.issues[0]?.message ?? 'Invalid.');
    const submissionId = crypto.randomUUID();
    const fresh = parsed.data.files.map((f): AddedClip => ({
      id: crypto.randomUUID(),
      submissionId,
      filename: f.filename,
      durationS: f.clientDurationS,
      status: 'pending_upload',
      createdAt: now(),
    }));
    state.added ??= {};
    state.added[r.eventId] = [...(state.added[r.eventId] ?? []), ...fresh];
    save();
    return {
      submissionId,
      uploads: fresh.map((a, i) => ({
        clipId: a.id,
        putUrl: 'fixture://clip',
        headers: { 'Content-Type': parsed.data.files[i]!.mime },
      })),
    };
  }
  if (
    method === 'POST' &&
    (r = m('/orgs/:orgId/events/:eventId/submissions/:submissionId/complete'))
  ) {
    const parsed = CompleteAddedClipsBodySchema.safeParse(body);
    if (!parsed.success)
      fail(400, 'invalid_request', parsed.error.issues[0]?.message ?? 'Invalid.');
    const mine = (state.added?.[r.eventId] ?? []).filter((a) => a.submissionId === r!.submissionId);
    if (!mine.length) fail(404, 'not_found', 'This upload does not exist.');
    for (const a of mine)
      if (a.status === 'pending_upload' && parsed.data.uploadedClipIds.includes(a.id)) {
        a.status = 'probing';
        a.readyAt = now() + 2500 + Math.random() * 2500;
      }
    save();
    return {
      clips: mine.map((a) => ({
        clipId: a.id,
        status: a.status === 'pending_upload' ? 'pending_upload' : 'probing',
        rejectReason: null,
        durationS: null,
      })),
    };
  }
  if (method === 'PATCH' && (r = m('/orgs/:orgId/clips/:clipId'))) {
    const e =
      state.events.find((x) => clipsFor(x.id).some((c) => c.id === r!.clipId)) ??
      fail(404, 'not_found', 'Clip not found.');
    state.excluded[`${e.id}:${r.clipId}`] = !!b.excluded;
    save();
    return clipsFor(e.id).find((c) => c.id === r!.clipId);
  }
  if (method === 'GET' && (r = m('/orgs/:orgId/clips/:clipId/media')))
    return { url: '', thumbUrl: null, expiresAt: new Date(now() + 600_000).toISOString() };

  if (method === 'GET' && (r = m('/orgs/:orgId/events/:eventId/personas'))) {
    const e = ev(r.eventId);
    const personas = personasFor(r.eventId);
    return {
      status: e.personaStatus,
      personas,
      facts:
        personas.length && e.personaStatus !== 'fallback' ? { ...FACTS, artist: e.artist } : null,
      source: personas.length ? (e.personaStatus === 'fallback' ? 'fallback' : 'ingestion') : null,
      request: e.personaRequest ?? null,
    };
  }
  if (method === 'PATCH' && (r = m('/orgs/:orgId/personas/:personaId'))) {
    for (const [eid, list] of Object.entries(state.personas)) {
      const p = list.find((x) => x.id === r!.personaId);
      if (p) {
        if (typeof b.enabled === 'boolean') p.enabled = b.enabled;
        if (typeof b.weight === 'number') p.weight = b.weight;
        save();
        void eid;
        return p;
      }
    }
    fail(404, 'not_found', 'Persona not found.');
  }

  if (method === 'POST' && (r = m('/orgs/:orgId/events/:eventId/renders'))) {
    const e = ev(r.eventId);
    const s = summary(e);
    if (s.counts.readyClips < s.rules.minReadyClips)
      fail(
        422,
        'not_enough_clips',
        `Generate needs ${s.rules.minReadyClips} ready clips; this event has ${s.counts.readyClips}.`,
      );
    if (e.personaStatus === 'pending')
      fail(422, 'personas_pending', 'The personas are still being built from the fan base.');
    const id = `rn-${Date.now().toString(36)}`;
    state.renders[id] = {
      id,
      eventId: e.id,
      startedAt: now(),
      mode: 'live',
      failedCells: ['aesthetic-curator:cand-b', 'rave-kid:cand-g'],
      retriedAt: {},
      anomalies: ['aesthetic-curator:cand-e'],
    };
    e.renderIds.push(id);
    e.selectedCandidateId = null;
    save();
    return { renderId: id };
  }
  if (method === 'GET' && (r = m('/orgs/:orgId/events/:eventId/renders'))) {
    const e = ev(r.eventId);
    return {
      items: e.renderIds
        .map((id) => {
          const p = renderProgress(state.renders[id]!);
          return { id, status: p.status, createdAt: p.createdAt, completedAt: p.completedAt };
        })
        .reverse(),
    };
  }
  if (method === 'GET' && (r = m('/orgs/:orgId/renders/:renderId'))) {
    const sim = state.renders[r.renderId] ?? fail(404, 'not_found', 'Render not found.');
    return renderProgress(sim);
  }
  if (method === 'POST' && (r = m('/orgs/:orgId/renders/:renderId/retry'))) {
    const sim = state.renders[r.renderId] ?? fail(404, 'not_found', 'Render not found.');
    const p = renderProgress(sim);
    const target =
      typeof b.cell === 'string'
        ? [b.cell]
        : p.swarm.cells
            .filter((c) => c.repeats.some((x) => x.status === 'failed'))
            .map((c) => `${c.personaKey}:${c.candidateId}`);
    if (sim.mode === 'instant') {
      sim.mode = 'live';
      sim.startedAt = now() - 1e6;
    }
    target.forEach((k) => (sim.retriedAt[k] = now()));
    save();
    return renderProgress(sim);
  }
  if (method === 'POST' && (r = m('/orgs/:orgId/renders/:renderId/swarm'))) {
    // Demo data: every persona run starts again, as after "Score again".
    const sim = state.renders[r.renderId] ?? fail(404, 'not_found', 'Render not found.');
    const p = renderProgress(sim);
    if (sim.mode === 'instant') {
      sim.mode = 'live';
      sim.startedAt = now() - 1e6;
    }
    p.swarm.cells.forEach((c) => (sim.retriedAt[`${c.personaKey}:${c.candidateId}`] = now()));
    save();
    return renderProgress(sim);
  }
  if (method === 'GET' && (r = m('/orgs/:orgId/renders/:renderId/candidates'))) {
    const sim = state.renders[r.renderId] ?? fail(404, 'not_found', 'Render not found.');
    return candidatesFor(sim);
  }
  if (method === 'GET' && (r = m('/orgs/:orgId/candidates/:candidateId/media')))
    return { url: '', thumbUrl: null, expiresAt: new Date(now() + 600_000).toISOString() };
  if (method === 'GET' && (r = m('/orgs/:orgId/candidates/:candidateId/credits'))) {
    const c =
      CANDIDATES.find((x) => `cand-${x.letter.toLowerCase()}` === r!.candidateId) ??
      fail(404, 'not_found', 'Candidate not found.');
    return {
      candidateId: r.candidateId,
      clips: c.clips,
      fans: Array.from({ length: c.fans }, (_, i) => ({
        name: fanName(i),
        clipCount: 1 + ((i * 3) % 3),
      })),
    };
  }
  if (method === 'POST' && (r = m('/orgs/:orgId/events/:eventId/selection'))) {
    const e = ev(r.eventId);
    e.selectedCandidateId = (b.candidateId as string | null) ?? null;
    save();
    return {
      eventId: e.id,
      candidateId: e.selectedCandidateId ?? '',
      selectedAt: new Date().toISOString(),
    };
  }
  if (method === 'GET' && (r = m('/orgs/:orgId/events/:eventId/jobs')))
    return { items: jobsFor(r.eventId) };

  fail(404, 'not_found', `No fixture for ${method} ${url.pathname}.`);
}
