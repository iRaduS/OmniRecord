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
  const base = { jobId: uuid(9), kind: 'clip', refId: uuid(8) };

  it('accepts a readable clip up to 15 s plus the container tolerance', () => {
    const facts = readProbeResult({ ...base, durationS: 15.2, hasVideo: true, sizeBytes: 1000 });
    assert.deepEqual(decideClip(facts, 1000), { status: 'ready' });
  });

  it('rejects too long, no video, unreadable, and keeps the analyzer reason', () => {
    const d = (o: object) => decideClip(readProbeResult({ ...base, ...o }), 1000);
    assert.deepEqual(d({ durationS: 15.3, hasVideo: true }), {
      status: 'rejected',
      reason: 'too_long',
    });
    assert.deepEqual(d({ durationS: 9, hasVideo: false }), {
      status: 'rejected',
      reason: 'no_video_stream',
    });
    assert.deepEqual(d({ hasVideo: true }), { status: 'rejected', reason: 'unreadable' });
    assert.deepEqual(d({ status: 'rejected', rejectReason: 'too_large' }), {
      status: 'rejected',
      reason: 'too_large',
    });
    assert.deepEqual(d({ status: 'rejected', rejectReason: 'weird' }), {
      status: 'rejected',
      reason: 'unreadable',
    });
  });

  it('takes a track with a duration and audio', () => {
    const t = (o: object) => decideTrack(readProbeResult({ ...base, kind: 'track', ...o }));
    assert.deepEqual(t({ durationS: 181, hasAudio: true }), { status: 'ready', durationS: 181 });
    assert.equal(t({ durationS: null }).status, 'rejected');
    assert.equal(t({ durationS: 10, hasAudio: false }).status, 'rejected');
  });

  it('refuses a result without ids', () => {
    assert.throws(() => readProbeResult({ kind: 'clip' }));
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

  it('reads a ready result in the personas.ready shape', () => {
    const r = readIngestionResult({
      requestId: uuid(1),
      status: 'ready',
      fanbase,
      personas: [card],
    });
    assert.equal(r.kind, 'ready');
  });

  it('treats a ready result without personas, or a failure, as failed with a reason', () => {
    const empty = readIngestionResult({
      requestId: uuid(1),
      status: 'ready',
      fanbase,
      personas: [],
    });
    assert.deepEqual(empty.kind === 'failed' && empty.error.code, 'empty_result');
    const failed = readIngestionResult({
      requestId: uuid(1),
      status: 'failed',
      error: { code: 'blocked', message: 'Blocked.' },
    });
    assert.deepEqual(failed.kind === 'failed' && failed.error, {
      code: 'blocked',
      message: 'Blocked.',
    });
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
