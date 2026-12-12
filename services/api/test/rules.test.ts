import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { redactUrl } from '../src/app.module';
import { initials } from '../src/clips/clips.service';
import { displayPersonaStatus, readSwarmConfig } from '../src/events/events.service';
import { applyJobSignal, needsRepublish, SWEEP_AFTER_MS } from '../src/jobs/lifecycle';
import { nextLinkStatus } from '../src/links/links.service';
import { slugify } from '../src/orgs/orgs.controller';
import {
  checkLinkOpen,
  checkUploadedObject,
  planExpiry,
  submissionSettled,
} from '../src/public/rules';
import { decideIngestionFailure, readIngestionResult } from '../src/results/ingestion';
import { takesPlace } from '../src/media/tracks';
import { decideClip, decideTrack, readProbeResult } from '../src/results/probe';
import { extensionFor, storageKeys } from '../src/storage/keys';

const uuid = (n: number) => `00000000-0000-4000-8000-${String(n).padStart(12, '0')}`;
const now = new Date('2026-12-12T20:00:00Z');

describe('upload links', () => {
  const open = { status: 'active' as const, opensAt: null, closesAt: null, maxSubmissions: null };

  it('lets fans in while active and inside the window', () => {
    assert.deepEqual(checkLinkOpen(open, 0, now), { ok: true });
  });

  it('closes revoked, paused, early, late and full links with a fan-facing reason', () => {
    const codes = [
      checkLinkOpen({ ...open, status: 'revoked' }, 0, now),
      checkLinkOpen({ ...open, status: 'paused' }, 0, now),
      checkLinkOpen({ ...open, opensAt: new Date('2026-12-13T00:00:00Z') }, 0, now),
      checkLinkOpen({ ...open, closesAt: now }, 0, now),
      checkLinkOpen({ ...open, maxSubmissions: 2 }, 2, now),
    ].map((g) => (g.ok ? 'ok' : g.code));
    assert.deepEqual(codes, [
      'link_revoked',
      'link_paused',
      'link_not_open',
      'link_closed',
      'link_full',
    ]);
  });

  it('pause, resume and revoke; a revoked link stays revoked', () => {
    assert.deepEqual(nextLinkStatus('active', 'pause'), { ok: true, status: 'paused' });
    assert.deepEqual(nextLinkStatus('paused', 'resume'), { ok: true, status: 'active' });
    assert.deepEqual(nextLinkStatus('paused', 'revoke'), { ok: true, status: 'revoked' });
    assert.equal(nextLinkStatus('revoked', 'resume').ok, false);
  });
});

describe('upload validation', () => {
  it('accepts an object that arrived whole', () => {
    assert.deepEqual(checkUploadedObject({ sizeBytes: 100 }, 100, 1000), {
      ok: true,
      sizeBytes: 100,
    });
  });

  it('flags missing, oversized and incomplete uploads', () => {
    assert.deepEqual(checkUploadedObject(null, 100, 1000), { ok: false, reason: 'upload_missing' });
    assert.deepEqual(checkUploadedObject({ sizeBytes: 2000 }, 2000, 1000), {
      ok: false,
      reason: 'too_large',
    });
    assert.deepEqual(checkUploadedObject({ sizeBytes: 60 }, 100, 1000), {
      ok: false,
      reason: 'size_mismatch',
    });
  });

  it('settles a submission when every clip is ready or rejected', () => {
    assert.equal(submissionSettled([{ status: 'ready' }, { status: 'rejected' }]), true);
    assert.equal(submissionSettled([{ status: 'ready' }, { status: 'probing' }]), false);
    assert.equal(submissionSettled([]), false);
  });

  it('expires submissions: missing clips rejected, nothing received means expired', () => {
    assert.deepEqual(
      planExpiry([
        { id: 'a', status: 'pending_upload' },
        { id: 'b', status: 'pending_upload' },
      ]),
      { missingClipIds: ['a', 'b'], submissionStatus: 'expired' },
    );
    assert.deepEqual(
      planExpiry([
        { id: 'a', status: 'pending_upload' },
        { id: 'b', status: 'probing' },
      ]),
      { missingClipIds: ['a'], submissionStatus: 'processing' },
    );
    assert.deepEqual(planExpiry([{ id: 'b', status: 'ready' }]), {
      missingClipIds: [],
      submissionStatus: 'done',
    });
  });
});

describe('storage keys', () => {
  it('are lowercase, with the extension from the MIME type', () => {
    const key = storageKeys.clipOriginal(
      uuid(1).toUpperCase(),
      uuid(2),
      uuid(3).toUpperCase(),
      'video/quicktime',
    );
    assert.equal(key, `orgs/${uuid(1)}/events/${uuid(2)}/clips/${uuid(3)}/original.mov`);
    assert.equal(key, key.toLowerCase());
    assert.equal(extensionFor('audio/x-wav'), 'wav');
    assert.throws(() => extensionFor('application/x-sh'));
  });
});

describe('job lifecycle', () => {
  const queued = { status: 'queued' as const, attempts: 0, startedAt: null };

  it('moves queued → running → done', () => {
    const r = applyJobSignal(queued, { kind: 'running', attempt: 1 }, now);
    assert.ok(r.apply && r.update.status === 'running' && r.update.attempts === 1);
    const d = applyJobSignal(
      { status: 'running', attempts: 1, startedAt: now },
      { kind: 'done', attempt: 1 },
      now,
    );
    assert.ok(d.apply && d.update.status === 'done' && d.update.finishedAt);
  });

  it('is idempotent: done stays done, duplicates and older attempts are skipped', () => {
    const done = { status: 'done' as const, attempts: 1, startedAt: now };
    assert.deepEqual(applyJobSignal(done, { kind: 'failed', attempt: 2, final: true }, now), {
      apply: false,
      reason: 'already_done',
    });
    const running = { status: 'running' as const, attempts: 2, startedAt: now };
    assert.equal(applyJobSignal(running, { kind: 'running', attempt: 2 }, now).apply, false);
    assert.equal(applyJobSignal(running, { kind: 'failed', attempt: 1 }, now).apply, false);
  });

  it('a retryable failure keeps the row running with the error; a final one fails it', () => {
    const running = { status: 'running' as const, attempts: 1, startedAt: now };
    const retry = applyJobSignal(running, { kind: 'failed', attempt: 1, error: 'boom' }, now);
    assert.ok(
      retry.apply && retry.update.status === 'running' && retry.update.lastError === 'boom',
    );
    const final = applyJobSignal(
      running,
      { kind: 'failed', attempt: 5, error: 'boom', final: true },
      now,
    );
    assert.ok(final.apply && final.update.status === 'failed' && final.update.attempts === 5);
  });

  it('republishes only queued rows that were never published, after 2 minutes', () => {
    const old = new Date(now.getTime() - SWEEP_AFTER_MS);
    assert.equal(
      needsRepublish({ status: 'queued', publishedAt: null, createdAt: old }, now),
      true,
    );
    assert.equal(
      needsRepublish({ status: 'queued', publishedAt: old, createdAt: old }, now),
      false,
    );
    assert.equal(
      needsRepublish({ status: 'queued', publishedAt: null, createdAt: now }, now),
      false,
    );
    assert.equal(
      needsRepublish({ status: 'running', publishedAt: null, createdAt: old }, now),
      false,
    );
  });
});

describe('probe results', () => {
  // Shapes from the analyzer's contract fixtures (packages/contracts/test/fixtures/analyzer).
  const envelope = (result: object, attempt = 1) => ({
    jobId: uuid(9),
    type: 'media.probe',
    attempt,
    correlationId: `event:${uuid(7)}`,
    occurredAt: '2026-12-12T15:04:05Z',
    result,
  });
  const probe = (o: object = {}) => ({
    sizeBytes: 1000,
    durationS: 13.9,
    hasVideo: true,
    hasAudio: true,
    rotation: 90,
    width: 720,
    height: 1280,
    fps: 30,
    ...o,
  });
  const accepted = (o: object = {}) =>
    envelope({
      status: 'accepted',
      kind: 'clip',
      refId: uuid(8),
      probe: probe(o),
      outputs: { thumbKey: 'k/thumb.jpg', proxyKey: 'k/proxy.mp4' },
    });
  const facts = (body: unknown) => {
    const m = readProbeResult(body);
    assert.equal(m.status, 'probed');
    return m.status === 'probed' ? m.facts : assert.fail();
  };

  it('reads an accepted clip with its outputs', () => {
    const f = facts(accepted());
    assert.equal(f.kind, 'clip');
    assert.equal(f.thumbKey, 'k/thumb.jpg');
    assert.equal(f.proxyKey, 'k/proxy.mp4');
    assert.deepEqual(decideClip(f, 1000), { status: 'ready' });
  });

  it('re-checks the limits: 15 s plus the container tolerance', () => {
    assert.deepEqual(decideClip(facts(accepted({ durationS: 15.25 })), 1000), { status: 'ready' });
    assert.deepEqual(decideClip(facts(accepted({ durationS: 15.3 })), 1000), {
      status: 'rejected',
      reason: 'too_long',
    });
    assert.deepEqual(decideClip(facts(accepted({ hasVideo: false })), 1000), {
      status: 'rejected',
      reason: 'no_video_stream',
    });
  });

  it("keeps the analyzer's reason, mapping the ones fans don't know to unreadable", () => {
    const rejected = (reason: string) =>
      facts(envelope({ status: 'rejected', kind: 'clip', refId: uuid(8), reason, message: 'x' }));
    assert.deepEqual(decideClip(rejected('too_long'), 1), {
      status: 'rejected',
      reason: 'too_long',
    });
    assert.deepEqual(decideClip(rejected('unsupported'), 1), {
      status: 'rejected',
      reason: 'unreadable',
    });
  });

  it('reads a failed job as a failure of the job, not of the upload', () => {
    const m = readProbeResult(
      envelope(
        {
          status: 'failed',
          kind: 'clip',
          refId: uuid(8),
          code: 'retries_exhausted',
          message: 'Could not connect',
          retryable: true,
        },
        5,
      ),
    );
    assert.deepEqual(m, {
      status: 'failed',
      jobId: uuid(9),
      attempt: 5,
      error: 'retries_exhausted: Could not connect',
    });
  });

  it('takes a track with a duration and audio', () => {
    const track = (o: object) =>
      facts(
        envelope({
          status: 'accepted',
          kind: 'track',
          refId: uuid(8),
          probe: probe({ hasVideo: false, ...o }),
          outputs: { thumbKey: 't.jpg', audioKey: 'a.m4a' },
        }),
      );
    assert.deepEqual(decideTrack(track({ durationS: 214.6 })), {
      status: 'ready',
      durationS: 214.6,
    });
    assert.equal(decideTrack(track({ durationS: undefined })).status, 'rejected');
    assert.equal(decideTrack(track({ hasAudio: false })).status, 'rejected');
  });

  it('refuses messages that are not analyzer results', () => {
    assert.throws(() => readProbeResult({ kind: 'clip', refId: uuid(8) }));
    assert.throws(() => readProbeResult({ ...accepted(), type: 'ingestion.request' }));
  });
});

describe('ingestion results', () => {
  const card = {
    key: 'night-owl',
    name: 'Night Owl',
    tagline: 't',
    weight: 1,
    hooksThatWork: ['a'],
    scrollAwayTriggers: ['b'],
    shareTriggers: ['c'],
    voiceSamples: ['d'],
  };
  const fanbase = { artist: 'A', collectedAt: '2026-12-12T10:00:00Z' };
  const envelope = (result: object) => ({
    jobId: uuid(9),
    type: 'ingestion.request',
    attempt: 1,
    correlationId: `event:${uuid(7)}`,
    occurredAt: '2026-12-12T15:04:05Z',
    result,
  });

  it('reads a ready result in the personas.ready shape', () => {
    const r = readIngestionResult(
      envelope({
        status: 'ready',
        requestId: uuid(1),
        source: 'stub',
        rawKeys: [],
        fanbase,
        personas: [card],
      }),
    );
    assert.equal(r.kind, 'ready');
    assert.equal(r.kind === 'ready' && r.personas[0]?.key, 'night-owl');
  });

  it('reads a failure, with or without the request id', () => {
    const failed = readIngestionResult(
      envelope({
        status: 'failed',
        requestId: uuid(1),
        code: 'account_not_found',
        message: 'No TikTok account for this handle.',
        retryable: false,
      }),
    );
    assert.deepEqual(failed.kind === 'failed' && failed.error, {
      code: 'account_not_found',
      message: 'No TikTok account for this handle.',
      retryable: false,
    });
    const anonymous = readIngestionResult(
      envelope({ status: 'failed', code: 'bad_payload', message: 'x', retryable: false }),
    );
    assert.equal(anonymous.kind === 'failed' && anonymous.requestId, null);
  });

  it('refuses a ready result without personas', () => {
    assert.throws(() =>
      readIngestionResult(
        envelope({
          status: 'ready',
          requestId: uuid(1),
          source: 'stub',
          rawKeys: [],
          fanbase,
          personas: [],
        }),
      ),
    );
  });

  it('on failure keeps an existing set, else falls back if allowed, else fails', () => {
    assert.deepEqual(decideIngestionFailure({ activeSource: 'ingestion', allowFallback: true }), {
      action: 'keep',
      status: 'ready',
    });
    assert.deepEqual(decideIngestionFailure({ activeSource: 'fallback', allowFallback: false }), {
      action: 'keep',
      status: 'fallback',
    });
    assert.deepEqual(decideIngestionFailure({ activeSource: null, allowFallback: true }), {
      action: 'fallback',
    });
    assert.deepEqual(decideIngestionFailure({ activeSource: null, allowFallback: false }), {
      action: 'fail',
    });
  });

  it('reports never-requested personas as none', () => {
    assert.equal(displayPersonaStatus('pending', false, false), 'none');
    assert.equal(displayPersonaStatus('pending', true, false), 'pending');
    assert.equal(displayPersonaStatus('ready', false, true), 'ready');
  });

  it('reads a partial swarm config with the defaults', () => {
    const c = readSwarmConfig({ personaCount: 8 });
    assert.equal(c.personaCount, 8);
    assert.equal(c.language, 'en');
    assert.equal(readSwarmConfig({ personaCount: 99 }).personaCount, 5, 'invalid → defaults');
  });
});

describe('small helpers', () => {
  it('keeps link tokens out of logged URLs', () => {
    assert.equal(
      redactUrl('/v1/public/links/k7Q2sV9xSeLeNeAbCdEfGh?x=1'),
      '/v1/public/links/[redacted]?x=1',
    );
    assert.equal(
      redactUrl('/v1/public/links/abc/submissions'),
      '/v1/public/links/[redacted]/submissions',
    );
  });

  it('makes contributor initials and org slugs', () => {
    assert.equal(initials('Ana Maria Pop'), 'AP');
    assert.equal(initials('mihai'), 'M');
    assert.equal(slugify('Northside Live! Ștefan'), 'northside-live-stefan');
    assert.equal(slugify('!!!'), 'org');
  });
});

describe('song limit', () => {
  it('counts every song but rejected ones and uploads abandoned for an hour', () => {
    const at = (min: number) => new Date(now.getTime() - min * 60_000);
    assert.equal(takesPlace({ status: 'ready', createdAt: at(600) }, now), true);
    assert.equal(takesPlace({ status: 'probing', createdAt: at(1) }, now), true);
    assert.equal(takesPlace({ status: 'pending_upload', createdAt: at(10) }, now), true);
    assert.equal(takesPlace({ status: 'pending_upload', createdAt: at(61) }, now), false);
    assert.equal(takesPlace({ status: 'rejected', createdAt: at(1) }, now), false);
  });
});
