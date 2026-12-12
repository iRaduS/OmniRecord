import assert from 'node:assert/strict';
import { createHmac } from 'node:crypto';
import { describe, it } from 'node:test';
import {
  candidateLetter,
  checkGenerate,
  decideRender,
  renderSteps,
  signalFromWebhook,
  signalsFromStatus,
  timedOut,
} from '../src/renders/rules';
import { verifySignature } from '../src/webhooks/signature';

const jobId = '3f0c5a8e-1c2d-4b7a-9a51-0d2f7a6b9e10';
const eventId = '6f1c7d0e-7a0e-4b8e-9c55-1b1f3f2a9e41';
const ready = {
  eventStatus: 'collecting' as const,
  trackStatuses: ['ready'] as Array<
    'pending_upload' | 'uploaded' | 'probing' | 'ready' | 'rejected'
  >,
  readyClips: 20,
  minReadyClips: 20,
  latestRender: null,
};

describe('Generate rules', () => {
  it('passes with ready songs and enough clips; rejected songs are left out', () => {
    assert.deepEqual(checkGenerate(ready), { ok: true });
    assert.deepEqual(checkGenerate({ ...ready, trackStatuses: ['ready', 'ready', 'rejected'] }), {
      ok: true,
    });
    assert.deepEqual(checkGenerate({ ...ready, eventStatus: 'failed' }), { ok: true });
    assert.deepEqual(checkGenerate({ ...ready, latestRender: 'completed' }), { ok: true });
  });

  it('refuses a second render, a draft, a missing song and too few clips', () => {
    const code = (i: Partial<typeof ready> & Record<string, unknown>) => {
      const r = checkGenerate({ ...ready, ...i } as typeof ready);
      return r.ok ? 'ok' : `${r.status} ${r.code}`;
    };
    assert.equal(code({ latestRender: 'running' as never }), '409 render_in_progress');
    assert.equal(code({ eventStatus: 'draft' as never }), '409 event_not_ready');
    assert.equal(code({ eventStatus: 'scoring' as never }), '409 event_not_ready');
    assert.equal(code({ trackStatuses: ['ready', 'probing'] }), '422 track_not_ready');
    assert.equal(code({ trackStatuses: ['ready', 'pending_upload'] }), '422 track_not_ready');
    assert.equal(code({ trackStatuses: ['rejected'] }), '422 track_not_ready');
    assert.equal(code({ trackStatuses: [] }), '422 track_not_ready');
    assert.equal(code({ readyClips: 19 }), '422 not_enough_clips');
  });
});

describe('render lifecycle (decideRender)', () => {
  const at = (
    status: 'queued' | 'submitted' | 'running' | 'completed' | 'failed',
    progress = 0,
  ) => ({
    status,
    progress,
  });

  it('moves forward and records what OmniMix reported', () => {
    assert.deepEqual(decideRender(at('queued'), { kind: 'submitted' }), {
      render: { status: 'submitted', submitted: true },
    });
    assert.equal(decideRender(at('submitted'), { kind: 'started' }).render?.status, 'running');
    const p = decideRender(at('running', 0.4), {
      kind: 'progress',
      progress: 0.5,
      stage: 'bridging',
    });
    assert.deepEqual(p.render, { status: undefined, progress: 0.5, stage: 'bridging' });
  });

  it('never moves backwards: late or repeated signals change nothing', () => {
    assert.deepEqual(decideRender(at('running'), { kind: 'submitted' }), {});
    assert.equal(
      decideRender(at('running', 0.8), { kind: 'progress', progress: 0.3 }).render?.progress,
      0.8,
    );
    for (const final of ['completed', 'failed'] as const) {
      assert.deepEqual(decideRender(at(final), { kind: 'started' }), {});
      assert.deepEqual(decideRender(at(final), { kind: 'candidate', index: 0 }), {});
      assert.deepEqual(
        decideRender(at(final), { kind: 'completed', candidates: [{ index: 0 }] }),
        {},
      );
    }
  });

  it('receives candidates and closes the render on completion', () => {
    const c = decideRender(at('running'), {
      kind: 'candidate',
      index: 1,
      durationS: 180,
      width: 1280,
    });
    assert.deepEqual(c.received, [{ index: 1, durationS: 180, width: 1280, height: undefined }]);
    const done = decideRender(at('running'), {
      kind: 'completed',
      candidates: [{ index: 0, durationS: 180 }],
      modelVersion: 'omnimix-1@x',
    });
    assert.equal(done.render?.status, 'completed');
    assert.equal(done.event, 'scoring');
    assert.equal(done.closeExpected, true);
    assert.deepEqual(done.received, [{ index: 0, durationS: 180 }]);
  });

  it('fails a completion without candidates, and failures and cancels fail the event', () => {
    const empty = decideRender(at('running'), { kind: 'completed', candidates: [] });
    assert.equal(empty.render?.status, 'failed');
    assert.equal(empty.render?.error?.code, 'no_candidates');
    const failed = decideRender(at('submitted'), {
      kind: 'failed',
      code: 'track_unavailable',
      message: 'x',
      retryable: true,
    });
    assert.deepEqual(
      [failed.render?.status, failed.event, failed.closeExpected],
      ['failed', 'failed', true],
    );
    assert.equal(decideRender(at('running'), { kind: 'cancelled' }).render?.status, 'cancelled');
  });
});

describe('OmniMix signals', () => {
  const envelope = { eventId, jobId, occurredAt: '2026-12-12T20:00:00Z' };

  it('reads every webhook type', () => {
    assert.deepEqual(
      signalFromWebhook({
        ...envelope,
        type: 'candidate.ready',
        data: { index: 2, durationS: 180, width: 1280, height: 704, edlUploaded: true },
      }),
      { kind: 'candidate', index: 2, durationS: 180, width: 1280, height: 704 },
    );
    assert.deepEqual(
      signalFromWebhook({
        ...envelope,
        type: 'job.failed',
        data: { code: 'c', message: 'm', retryable: false },
      }),
      { kind: 'failed', code: 'c', message: 'm', retryable: false },
    );
  });

  it('turns a status poll into the signals it implies', () => {
    const running = signalsFromStatus({
      jobId,
      status: 'running',
      progress: 0.6,
      stage: 'rendering',
      candidates: [
        { index: 0, status: 'uploaded', durationS: 180, width: 1280, height: 704 },
        { index: 1, status: 'failed' },
      ],
    });
    assert.deepEqual(
      running.map((s) => s.kind),
      ['started', 'progress', 'candidate'],
    );
    const done = signalsFromStatus({
      jobId,
      status: 'completed',
      candidates: [{ index: 0, status: 'uploaded', durationS: 180 }],
    });
    assert.deepEqual(
      done.map((s) => s.kind),
      ['candidate', 'completed'],
    );
    assert.deepEqual(signalsFromStatus({ jobId, status: 'queued', candidates: [] }), [
      { kind: 'submitted' },
    ]);
  });
});

describe('render progress', () => {
  const base = {
    createdAt: new Date('2026-12-12T20:00:00Z'),
    submittedAt: new Date('2026-12-12T20:00:05Z'),
    completedAt: null,
    progress: 0.42,
    stage: 'bridging',
    error: null,
    clipCount: 24,
    candidates: [{ status: 'received' }, { status: 'expected' }, { status: 'expected' }],
  };

  it('shows OmniMix as active with candidates and stage, and the swarm steps as pending', () => {
    const steps = renderSteps({ ...base, status: 'running' });
    assert.deepEqual(
      steps.map((s) => [s.key, s.status]),
      [
        ['snapshot', 'done'],
        ['omnimix', 'active'],
        ['analyze', 'pending'],
        ['perceive', 'pending'],
        ['swarm', 'pending'],
        ['score', 'pending'],
      ],
    );
    assert.equal(steps[0]!.detail, '24 clips');
    assert.equal(steps[1]!.detail, '1 of 3 candidates ready · generating transitions · 42%');
  });

  it('shows the error on a failed render', () => {
    const steps = renderSteps({ ...base, status: 'failed', error: { message: 'boom' } });
    assert.deepEqual([steps[1]!.status, steps[1]!.error], ['failed', 'boom']);
  });

  it('names candidates by letter and times out stuck renders', () => {
    assert.deepEqual([0, 1, 19].map(candidateLetter), ['A', 'B', 'T']);
    const t0 = new Date('2026-12-12T20:00:00Z');
    assert.equal(timedOut(t0, new Date('2026-12-12T22:59:00Z'), 180), false);
    assert.equal(timedOut(t0, new Date('2026-12-12T23:01:00Z'), 180), true);
  });
});

describe('webhook signatures', () => {
  const secret = 's'.repeat(32);
  const body = Buffer.from('{"type":"job.started"}');
  const header = (t: number, b = body) =>
    `t=${t},v1=${createHmac('sha256', secret).update(`${t}.`).update(b).digest('hex')}`;

  it('accepts the exact bytes signed within five minutes', () => {
    assert.equal(verifySignature(secret, body, header(1000), 1000 + 299), true);
  });

  it('rejects old, future, tampered, malformed and missing signatures', () => {
    assert.equal(verifySignature(secret, body, header(1000), 1000 + 301), false);
    assert.equal(verifySignature(secret, body, header(2000), 1000), false);
    assert.equal(verifySignature(secret, Buffer.from('{}'), header(1000), 1000), false);
    assert.equal(verifySignature('x'.repeat(32), body, header(1000), 1000), false);
    assert.equal(verifySignature(secret, body, 't=1000,v1=zz', 1000), false);
    assert.equal(verifySignature(secret, body, undefined, 1000), false);
  });
});
