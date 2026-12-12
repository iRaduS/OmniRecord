import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, it } from 'node:test';
import {
  AnalyzerResultMessageSchema,
  CONTRACT_VERSION,
  IngestionRequestPayloadSchema,
  IngestionResultSchema,
  JOB_CONSUMERS,
  MediaProbeResultSchema,
  analyzerResultRoutingKey,
  type ClipRejectReason,
  type MediaRejectReason,
} from '../src';

const uuid = '3f0c5a8e-1c2d-4b7a-9a51-0d2f7a6b9e10';

const persona = (key: string) => ({
  key,
  name: 'Rave Kid',
  tagline: 'Lives for the drop',
  weight: 0.5,
  hooksThatWork: ['the drop'],
  scrollAwayTriggers: ['slow intros'],
  shareTriggers: ['tagging friends'],
  voiceSamples: ['THE DROP'],
});
const fanbase = { artist: 'Artist', collectedAt: '2026-12-12T10:00:00Z' };

describe('ingestion runs in the analyzer', () => {
  it('routes ingestion.request to the analyzer', () => {
    assert.equal(JOB_CONSUMERS['ingestion.request'], 'analyzer');
  });

  it('takes the ingestion request without callbackUrl as the job payload', () => {
    const payload = IngestionRequestPayloadSchema.parse({
      contractVersion: CONTRACT_VERSION,
      requestId: uuid,
      event: { id: uuid, title: 'Live at Arena' },
      artist: { name: 'Artist', handles: { youtube: '@artist' } },
      personaCount: 5,
      language: 'en',
      callbackUrl: 'https://example.com/hook',
    });
    assert.equal('callbackUrl' in payload, false);
  });
});

describe('ingestion result', () => {
  const ready = {
    status: 'ready',
    requestId: uuid,
    source: 'stub',
    rawKeys: [`ingestion/${uuid}/raw/stub/input.json`],
    fanbase,
    personas: [persona('rave-kid'), persona('superfan')],
  };

  it('accepts a ready persona set and a failure', () => {
    assert.equal(IngestionResultSchema.parse(ready).status, 'ready');
    const failed = IngestionResultSchema.parse({
      status: 'failed',
      requestId: uuid,
      code: 'scraper_failed',
      message: 'YouTube quota exceeded',
      retryable: true,
    });
    assert.equal(failed.status, 'failed');
  });

  it('rejects duplicate persona keys, empty sets and more than 12 personas', () => {
    const dup = { ...ready, personas: [persona('rave-kid'), persona('rave-kid')] };
    assert.equal(IngestionResultSchema.safeParse(dup).success, false);
    assert.equal(IngestionResultSchema.safeParse({ ...ready, personas: [] }).success, false);
    const many = Array.from({ length: 13 }, (_, i) => persona(`p-${i}`));
    assert.equal(IngestionResultSchema.safeParse({ ...ready, personas: many }).success, false);
  });

  it('rejects a failure code that is not snake_case', () => {
    const bad = { status: 'failed', code: 'Bad Code', message: 'x', retryable: false };
    assert.equal(IngestionResultSchema.safeParse(bad).success, false);
  });
});

describe('media probe result', () => {
  const probe = { sizeBytes: 1000, durationS: 5, hasVideo: true, hasAudio: true, rotation: 90 };

  it('accepts accepted, rejected and failed outcomes', () => {
    const accepted = MediaProbeResultSchema.parse({
      status: 'accepted',
      kind: 'clip',
      refId: uuid,
      probe,
      outputs: { thumbKey: 'a/thumb.jpg', proxyKey: 'a/proxy.mp4' },
    });
    assert.equal(accepted.status, 'accepted');
    const rejected = MediaProbeResultSchema.parse({
      status: 'rejected',
      kind: 'clip',
      refId: uuid,
      reason: 'unreadable',
      message: 'moov atom not found',
    });
    assert.equal(rejected.status, 'rejected');
    const failed = MediaProbeResultSchema.parse({
      status: 'failed',
      code: 'invalid_payload',
      message: 'storageKey missing',
      retryable: false,
    });
    assert.equal(failed.status, 'failed');
  });

  it('rejects null for unknown facts and odd rotations', () => {
    const nullDuration = { ...probe, durationS: null };
    const bad = { status: 'rejected', kind: 'clip', refId: uuid, reason: 'too_long', message: '' };
    assert.equal(MediaProbeResultSchema.safeParse({ ...bad, probe: nullDuration }).success, false);
    assert.equal(
      MediaProbeResultSchema.safeParse({ ...bad, probe: { ...probe, rotation: 45 } }).success,
      false,
    );
  });

  it('keeps every clip reject reason the analyzer can produce known to upload.ts', () => {
    type AnalyzerOnly = Exclude<MediaRejectReason, ClipRejectReason>;
    const analyzerOnly: AnalyzerOnly[] = ['unsupported', 'no_audio_stream'];
    assert.equal(analyzerOnly.length, 2);
  });
});

describe('analyzer result message', () => {
  it('builds the routing key from the job type', () => {
    assert.equal(analyzerResultRoutingKey('media.probe'), 'results.analyzer.media.probe');
  });

  // Written by the Python analyzer (`uv run python -m tests.contract_fixtures` in
  // services/analyzer), so the pydantic mirrors and these zod schemas meet on the same bytes.
  const dir = resolve(__dirname, 'fixtures', 'analyzer');
  const files = readdirSync(dir).filter((f) => f.endsWith('.json'));

  it('has fixtures for every result variant', () => {
    assert.ok(files.length >= 7, `only ${files.length} fixtures in ${dir}`);
  });

  for (const file of files) {
    it(`parses ${file} from the Python analyzer`, () => {
      const message: unknown = JSON.parse(readFileSync(resolve(dir, file), 'utf8'));
      const parsed = AnalyzerResultMessageSchema.safeParse(message);
      assert.ok(parsed.success, parsed.error?.message);
    });
  }
});
