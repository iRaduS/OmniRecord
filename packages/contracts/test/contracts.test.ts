import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  CreateSubmissionBodySchema,
  DEFAULT_SWARM_CONFIG,
  JobEnvelopeSchema,
  OmniMixWebhookSchema,
  SwarmConfigSchema,
  checkProbedClip,
  normalizeWeights,
} from '../src';

const uuid = '3f0c5a8e-1c2d-4b7a-9a51-0d2f7a6b9e10';

describe('swarm config', () => {
  it('fills the documented defaults', () => {
    assert.equal(DEFAULT_SWARM_CONFIG.personaCount, 5);
    assert.equal(DEFAULT_SWARM_CONFIG.topK, 3);
    assert.deepEqual(DEFAULT_SWARM_CONFIG.feoWeights, { absolute: 0.5, relative: 0.3, craft: 0.2 });
  });

  it('rejects FEO weights that do not sum to 1', () => {
    const result = SwarmConfigSchema.safeParse({
      feoWeights: { absolute: 0.5, relative: 0.5, craft: 0.5 },
    });
    assert.equal(result.success, false);
  });
});

describe('job envelope', () => {
  it('accepts a minimal envelope and defaults the payload', () => {
    const env = JobEnvelopeSchema.parse({
      jobId: uuid,
      type: 'media.probe',
      attempt: 1,
      correlationId: `event:${uuid}`,
    });
    assert.deepEqual(env.payload, {});
  });

  it('rejects unknown job types', () => {
    const result = JobEnvelopeSchema.safeParse({
      jobId: uuid,
      type: 'swarm.unknown',
      attempt: 1,
      correlationId: 'x',
    });
    assert.equal(result.success, false);
  });
});

describe('fan submission', () => {
  const base = {
    contributors: [{ name: 'Ana', email: 'Ana@Example.com', isPrimary: true }],
    consent: { version: '2026-12-12.1', accepted: true },
    files: [{ filename: 'a.mov', mime: 'video/quicktime', sizeBytes: 1000, clientDurationS: 14.9 }],
  };

  it('lowercases emails', () => {
    const body = CreateSubmissionBodySchema.parse(base);
    assert.equal(body.contributors[0]?.email, 'ana@example.com');
  });

  it('requires exactly one primary contributor', () => {
    const result = CreateSubmissionBodySchema.safeParse({
      ...base,
      contributors: [
        { name: 'Ana', email: 'ana@example.com', isPrimary: true },
        { name: 'Mihai', email: 'mihai@example.com', isPrimary: true },
      ],
    });
    assert.equal(result.success, false);
  });

  it('rejects clips over 15 seconds on the client claim', () => {
    const result = CreateSubmissionBodySchema.safeParse({
      ...base,
      files: [{ ...base.files[0], clientDurationS: 15.5 }],
    });
    assert.equal(result.success, false);
  });
});

describe('probed clip check', () => {
  it('accepts 15.2 s within tolerance and rejects 15.3 s', () => {
    assert.equal(checkProbedClip({ durationS: 15.2, sizeBytes: 10, hasVideo: true }), null);
    assert.equal(checkProbedClip({ durationS: 15.3, sizeBytes: 10, hasVideo: true }), 'too_long');
  });

  it('flags missing video and unreadable duration', () => {
    assert.equal(
      checkProbedClip({ durationS: 3, sizeBytes: 10, hasVideo: false }),
      'no_video_stream',
    );
    assert.equal(checkProbedClip({ durationS: null, sizeBytes: 10, hasVideo: true }), 'unreadable');
  });
});

describe('omnimix webhook', () => {
  it('narrows candidate.ready by type', () => {
    const event = OmniMixWebhookSchema.parse({
      eventId: uuid,
      occurredAt: '2026-12-12T15:04:05Z',
      type: 'candidate.ready',
      jobId: uuid,
      data: { index: 0, durationS: 181.2, width: 1080, height: 1920, edlUploaded: true },
    });
    assert.equal(event.type, 'candidate.ready');
  });
});

describe('persona weights', () => {
  it('renormalizes to sum 1, and splits evenly when all are zero', () => {
    const w = normalizeWeights([{ weight: 2 }, { weight: 2 }]).map((p) => p.weight);
    assert.deepEqual(w, [0.5, 0.5]);
    const z = normalizeWeights([{ weight: 0 }, { weight: 0 }, { weight: 0 }]).map((p) => p.weight);
    assert.ok(z.every((x) => Math.abs(x - 1 / 3) < 1e-9));
  });
});
