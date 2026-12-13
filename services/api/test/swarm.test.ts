import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  checkSwarmStart,
  decideSwarm,
  plannedCalls,
  restartStage,
  scoredPersonas,
  swarmSteps,
  type SwarmState,
} from '../src/swarm/rules';

const start = {
  renderStatus: 'completed',
  eventStatus: 'scoring' as const,
  candidates: 3,
  personas: 5,
  busy: false,
  plannedCalls: plannedCalls(3, 5, 1),
  maxLlmCalls: 400,
};

describe('starting the Swarm', () => {
  it('plans one editor pass per candidate plus P × N × R persona runs', () => {
    assert.equal(plannedCalls(3, 5, 1), 18);
    assert.equal(plannedCalls(10, 5, 2), 110);
  });

  it('starts on a completed render with candidates and personas', () => {
    assert.deepEqual(checkSwarmStart(start), { ok: true });
    assert.deepEqual(checkSwarmStart({ ...start, eventStatus: 'review' }), { ok: true });
  });

  it('refuses with a reason the screen can show', () => {
    const code = (i: Partial<Parameters<typeof checkSwarmStart>[0]>) => {
      const r = checkSwarmStart({ ...start, ...i });
      return r.ok ? 'ok' : r.code;
    };
    assert.equal(code({ renderStatus: 'running' }), 'render_not_completed');
    assert.equal(code({ eventStatus: 'completed' }), 'winner_picked');
    assert.equal(code({ eventStatus: 'rendering' }), 'render_in_progress');
    assert.equal(code({ busy: true }), 'swarm_running');
    assert.equal(code({ candidates: 0 }), 'no_candidates');
    assert.equal(code({ personas: 0 }), 'no_personas');
    assert.equal(code({ plannedCalls: 401 }), 'over_budget');
  });

  it('reuses stored work: dossier skips analysis, timeline skips perception', () => {
    assert.equal(restartStage({ dossierKey: null, timelineText: null }), 'analyze');
    assert.equal(restartStage({ dossierKey: 'k', timelineText: null }), 'perceive');
    assert.equal(restartStage({ dossierKey: 'k', timelineText: 'VIDEO A' }), 'score');
  });
});

const at = (s: number) => new Date(Date.UTC(2026, 11, 13, 1, 0, s));
const state = (over: Partial<SwarmState> = {}): SwarmState => ({
  candidates: [{ status: 'scoring' }, { status: 'scoring' }],
  evaluations: [],
  editorJobs: [],
  lastAggregate: null,
  lastVerdictAt: null,
  quorum: 0.8,
  ...over,
});
const runs = (...s: Array<'queued' | 'running' | 'done' | 'failed'>) =>
  s.map((status) => ({ status }));

describe('the next Swarm step', () => {
  it('waits while candidates are measured or described', () => {
    assert.equal(
      decideSwarm(state({ candidates: [{ status: 'analyzing' }, { status: 'scoring' }] })).kind,
      'wait',
    );
    assert.equal(
      decideSwarm(state({ candidates: [{ status: 'perceiving' }, { status: 'scoring' }] })).kind,
      'wait',
    );
  });

  it('spawns the persona runs once every candidate is described; failed ones are left out', () => {
    assert.equal(decideSwarm(state()).kind, 'spawn');
    assert.equal(
      decideSwarm(state({ candidates: [{ status: 'failed' }, { status: 'scoring' }] })).kind,
      'spawn',
    );
    assert.equal(
      decideSwarm(state({ candidates: [{ status: 'failed' }, { status: 'expected' }] })).kind,
      'no_candidates',
    );
  });

  it('waits for every verdict and editor pass, then aggregates', () => {
    assert.equal(decideSwarm(state({ evaluations: runs('done', 'running') })).kind, 'wait');
    assert.equal(
      decideSwarm(state({ evaluations: runs('done', 'done'), editorJobs: runs('queued') })).kind,
      'wait',
    );
    assert.equal(
      decideSwarm(state({ evaluations: runs('done', 'done'), editorJobs: runs('failed', 'done') }))
        .kind,
      'aggregate',
    );
  });

  it('holds the scores below quorum until failed verdicts are retried', () => {
    const next = decideSwarm(
      state({ evaluations: runs('done', 'done', 'done', 'failed', 'failed') }),
    );
    assert.deepEqual(next, { kind: 'below_quorum', done: 3, total: 5 });
    assert.equal(
      decideSwarm(state({ evaluations: runs('done', 'done', 'done', 'done', 'failed') })).kind,
      'aggregate',
    );
  });

  it('does not aggregate twice, and stops after a failed aggregation until a verdict changes', () => {
    const verdicts = { evaluations: runs('done', 'done'), lastVerdictAt: at(10) };
    assert.equal(
      decideSwarm(state({ ...verdicts, lastAggregate: { status: 'running', createdAt: at(11) } }))
        .kind,
      'wait',
    );
    assert.equal(
      decideSwarm(state({ ...verdicts, lastAggregate: { status: 'failed', createdAt: at(11) } }))
        .kind,
      'aggregate_failed',
    );
    assert.equal(
      decideSwarm(state({ ...verdicts, lastAggregate: { status: 'failed', createdAt: at(5) } }))
        .kind,
      'aggregate',
    );
    assert.equal(
      decideSwarm(state({ ...verdicts, candidates: [{ status: 'scored' }, { status: 'scored' }] }))
        .kind,
      'done',
    );
  });
});

describe('the Swarm steps on the Renders screen', () => {
  const candidates = [
    { status: 'scoring' as const, dossierKey: 'a', timelineText: 'VIDEO A' },
    { status: 'perceiving' as const, dossierKey: 'b', timelineText: null },
  ];

  it('stays pending until OmniMix-1 finishes', () => {
    const steps = swarmSteps({
      renderCompleted: false,
      candidates,
      evaluations: [],
      analyzeJobs: [],
      perceiveJobs: [],
      lastAggregate: null,
      next: null,
    });
    assert.deepEqual(
      steps.map((s) => s.status),
      ['pending', 'pending', 'pending', 'pending'],
    );
  });

  it('shows measuring done, describing active, then verdict counts', () => {
    const steps = swarmSteps({
      renderCompleted: true,
      candidates,
      evaluations: [],
      analyzeJobs: [{ status: 'done', createdAt: at(0), finishedAt: at(30) }],
      perceiveJobs: [{ status: 'running', createdAt: at(31), finishedAt: null }],
      lastAggregate: null,
      next: { kind: 'wait' },
    });
    assert.deepEqual(
      steps.map((s) => [s.key, s.status]),
      [
        ['analyze', 'done'],
        ['perceive', 'active'],
        ['swarm', 'pending'],
        ['score', 'pending'],
      ],
    );
    assert.equal(steps[1]!.detail, '1 of 2 candidates described');

    const scoring = swarmSteps({
      renderCompleted: true,
      candidates: candidates.map((c) => ({
        ...c,
        status: 'scoring' as const,
        timelineText: 'VIDEO A',
      })),
      evaluations: [
        { status: 'done', createdAt: at(40), updatedAt: at(50) },
        { status: 'failed', createdAt: at(40), updatedAt: at(52) },
        { status: 'running', createdAt: at(40), updatedAt: at(41) },
      ],
      analyzeJobs: [],
      perceiveJobs: [],
      lastAggregate: null,
      next: { kind: 'wait' },
    });
    assert.equal(scoring[2]!.status, 'active');
    assert.equal(scoring[2]!.detail, '1 of 3 verdicts, 1 failed');
  });

  it('marks the score step done once every candidate is scored', () => {
    const steps = swarmSteps({
      renderCompleted: true,
      candidates: candidates.map((c) => ({ ...c, status: 'scored' as const })),
      evaluations: [{ status: 'done', createdAt: at(40), updatedAt: at(50) }],
      analyzeJobs: [],
      perceiveJobs: [],
      lastAggregate: { status: 'done', createdAt: at(60), finishedAt: at(61), lastError: null },
      next: { kind: 'done' },
    });
    assert.equal(steps[3]!.status, 'done');
  });
});

describe('the personas a render shows', () => {
  const ev = (key: string, weight: number) => ({
    persona: { key, name: key.toUpperCase(), weight },
  });

  it('names each persona its verdicts are about once, heaviest first', () => {
    assert.deepEqual(
      scoredPersonas([
        ev('rave-kid', 0.2),
        ev('superfan', 0.4),
        ev('rave-kid', 0.2),
        ev('audio', 0.2),
      ]),
      [
        { key: 'superfan', name: 'SUPERFAN', weight: 0.4 },
        { key: 'audio', name: 'AUDIO', weight: 0.2 },
        { key: 'rave-kid', name: 'RAVE-KID', weight: 0.2 },
      ],
    );
  });

  it('is empty before the Swarm has run', () => {
    assert.deepEqual(scoredPersonas([]), []);
  });
});
