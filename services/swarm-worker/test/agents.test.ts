import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  CRITERIA,
  DEFAULT_SWARM_CONFIG,
  EditorReviewSchema,
  type PersonaCard,
  type Verdict,
} from '@omnirecord/contracts';
import { AgentFailedError } from '../src/agents/errors';
import { craftScore, measurements, runEditorPass } from '../src/editor/editor';
import { FIXTURE_FACTS, FIXTURE_PERSONAS } from '../src/fixtures/personas';
import { LlmBackendSchema } from '../src/llm/backends';
import { LlmRegistry, type RoleClient } from '../src/llm/registry';
import { LlmError, type LlmResult } from '../src/llm/types';
import { renderTimeline, videoBounds } from '../src/perception/timeline';
import { evaluatePersona, verdictJsonSchema } from '../src/personas/evaluate';
import {
  fanbaseContext,
  languageName,
  renderPersonaSystem,
  renderPersonaUser,
} from '../src/personas/prompt';
import { ANOMALY_POINTS, checkVerdict } from '../src/personas/validate';
import { loadAnalysisFixture } from './fixtures/load';

const analysis = loadAnalysisFixture();
const bounds = videoBounds(analysis.dossier);
const fake = LlmBackendSchema.parse({ id: 'fake', kind: 'fake' });
const registry = new LlmRegistry([fake], { vision: 'fake', editor: 'fake', persona: 'fake' });
const config = DEFAULT_SWARM_CONFIG;
const rave = FIXTURE_PERSONAS[0]!;

function scripted(replies: (string | Error)[]): RoleClient {
  return {
    role: 'persona',
    target: { backendId: 'scripted' },
    provider: {
      id: 'scripted',
      capabilities: { images: false, structuredOutput: 'native' },
      complete: () => Promise.reject(new Error('unused')),
    },
    complete: async (): Promise<LlmResult> => {
      const next = replies.shift() ?? '';
      if (next instanceof Error) throw next;
      return { text: next, model: 'm', backendId: 'scripted', latencyMs: 1 };
    },
  };
}

const validVerdict = (overrides: Partial<Verdict> = {}): Verdict => ({
  firstImpression: 'Lights up, the artist walks out.',
  moments: [{ t: 7.8, feeling: 'the drop' }],
  watchedUntilS: 15.4,
  scrollReason: 'none',
  favoriteShot: 5,
  leastFavoriteShot: 2,
  criteria: Object.fromEntries(CRITERIA.map((c) => [c, 70])) as Verdict['criteria'],
  wouldShare: 60,
  wouldComment: 40,
  comment: 'that drop',
  why: 'Big drop. Shaky middle.',
  overall: 72,
  ...overrides,
});

describe('persona prompt', () => {
  const system = renderPersonaSystem(rave, {
    fanbase: fanbaseContext(FIXTURE_FACTS),
    language: 'ro',
  });

  it('renders the card, the audience context and the shared rules', () => {
    assert.match(system, /^You are Rave Kid: Here for the drop/);
    assert.match(system, /part of Selene Arcade's audience/);
    assert.match(system, /attention span is about 9 seconds/);
    assert.match(system, /What stops your scroll: A drop in the first five seconds/);
    assert.match(system, /What this audience watches most: Crowd singalong, vertical/);
    assert.match(system, /## How to react/);
    assert.match(system, /Most videos are average for you \(40–60\)/);
    assert.match(system, /Write every text field in Romanian/);
    for (const c of CRITERIA) assert.match(system, new RegExp(`  - ${c}: `));
  });

  it('leaves out evidence, weights and keys', () => {
    assert.ok(!system.includes('1,200 comments'));
    assert.ok(!system.includes('0.28'));
    assert.ok(!system.includes('rave-kid'));
  });

  it('scrubs PII that slipped into a card', () => {
    const leaky: PersonaCard = {
      ...rave,
      voiceSamples: ['dm me @ana.pop or ana@example.com'],
      hooksThatWork: ['clips from https://tiktok.com/@ana.pop'],
    };
    const text = renderPersonaSystem(leaky, { language: 'en' });
    assert.ok(!/@|example\.com|tiktok/.test(text), text);
    assert.match(text, /\[handle\]/);
  });

  it('gives the anonymized timeline and the bounds', () => {
    const user = renderPersonaUser(renderTimeline(analysis, { label: 'A' }), bounds);
    assert.match(user, /VIDEO A \(0:15/);
    assert.match(user, /The video lasts 15.4 seconds and has 6 shots, numbered 1 to 6\./);
    assert.match(user, /or 15.4 if you would watch it all/);
    for (const shot of analysis.dossier.shots) {
      if (shot.clipId) assert.ok(!user.includes(shot.clipId));
    }
  });

  it('names languages', () => {
    assert.equal(languageName('en'), 'English');
    assert.equal(languageName('not a code'), 'not a code');
  });

  it('tightens the JSON Schema to the video', () => {
    const json = verdictJsonSchema(bounds) as {
      properties: Record<
        string,
        { maximum?: number; items?: { properties: { t: { maximum: number } } } }
      >;
    };
    assert.equal(json.properties.watchedUntilS?.maximum, 15.4);
    assert.equal(json.properties.favoriteShot?.maximum, 6);
    assert.equal(json.properties.moments?.items?.properties.t.maximum, 15.4);
  });
});

describe('verdict checks', () => {
  const weights = config.criteriaWeights;

  it('clamps out-of-range values and says so', () => {
    const out = checkVerdict(
      validVerdict({ watchedUntilS: 30, favoriteShot: 9, moments: [{ t: 99, feeling: 'x' }] }),
      bounds,
      weights,
    );
    assert.equal(out.verdict.watchedUntilS, 15.4);
    assert.equal(out.verdict.favoriteShot, 6);
    assert.equal(out.verdict.moments[0]?.t, 15.4);
    assert.equal(out.adjustments.length, 3);
  });

  it(`flags overall more than ${ANOMALY_POINTS} points from the weighted criteria`, () => {
    // all criteria 70 → weighted mean 70
    assert.equal(checkVerdict(validVerdict({ overall: 95 }), bounds, weights).anomaly, false);
    assert.equal(checkVerdict(validVerdict({ overall: 96 }), bounds, weights).anomaly, true);
    assert.equal(checkVerdict(validVerdict({ overall: 44 }), bounds, weights).anomaly, true);
  });
});

describe('persona agent', () => {
  it('returns a checked verdict from the fake backend', async () => {
    const run = await evaluatePersona({
      client: registry.role('persona'),
      persona: rave,
      analysis,
      config,
    });
    assert.ok(run.verdict.watchedUntilS <= 15.4);
    assert.equal(run.repaired, false);
    assert.equal(run.meta.backendId, 'fake');
    assert.equal(run.meta.calls, 1);
  });

  it('repairs once', async () => {
    const run = await evaluatePersona({
      client: scripted(['{"firstImpression": 3}', JSON.stringify(validVerdict())]),
      persona: rave,
      analysis,
      config,
    });
    assert.equal(run.repaired, true);
    assert.equal(run.calls.length, 2);
  });

  it('fails the persona for good after a failed repair, with the reason', async () => {
    await assert.rejects(
      evaluatePersona({
        client: scripted(['not json', '{"overall": 200}']),
        persona: rave,
        analysis,
        config,
      }),
      (e: unknown) =>
        e instanceof AgentFailedError &&
        e.retryable === false &&
        /^persona rave-kid: invalid persona_verdict after one repair/.test(e.message) &&
        e.calls.length === 2,
    );
  });

  it('lets a transient backend error through so the job retries', async () => {
    const transient = new LlmError('HTTP 503', { backendId: 'scripted', retryable: true });
    await assert.rejects(
      evaluatePersona({ client: scripted([transient]), persona: rave, analysis, config }),
      (e: unknown) => e === transient,
    );
  });

  it('turns a permanent backend error into a failed persona', async () => {
    const permanent = new LlmError('HTTP 401', { backendId: 'scripted', retryable: false });
    await assert.rejects(
      evaluatePersona({ client: scripted([permanent]), persona: rave, analysis, config }),
      (e: unknown) => e instanceof AgentFailedError && /refused: HTTP 401/.test(e.message),
    );
  });
});

describe('editor pass', () => {
  it('scores craft as the mean of the eight criteria', () => {
    const review = EditorReviewSchema.parse({
      notes: 'n',
      craft: {
        hook: 80,
        pacing: 60,
        variety: 40,
        musicSync: 100,
        picture: 50,
        sound: 70,
        arc: 30,
        artistVisibility: 50,
      },
    });
    // 480 / 8 = 60
    assert.equal(craftScore(review), 60);
  });

  it('adds the dossier measurements without ids', () => {
    const text = measurements(analysis.dossier);
    assert.match(text, /6 shots; mean 2.6 s, shortest 1.0 s, longest 3.6 s/);
    assert.match(text, /5 distinct fan clips from 4 submissions; 1 generated transitions/);
    assert.match(text, /picture issues by shot: 1 shaky, 1 dark, 1 soft, 1 blown-out/);
  });

  it('runs on the fake backend', async () => {
    const run = await runEditorPass({ client: registry.role('editor'), analysis, language: 'en' });
    assert.ok(run.craftScore >= 0 && run.craftScore <= 100);
    assert.match(run.review.notes, /shot \d/);
  });

  it('fails for good on invalid output', async () => {
    await assert.rejects(
      runEditorPass({ client: scripted(['{}', '{}']), analysis, language: 'en' }),
      (e: unknown) =>
        e instanceof AgentFailedError && /^editor: invalid editor_review/.test(e.message),
    );
  });
});

describe('job errors', () => {
  it('dead-letters a failed agent and retries everything else', async () => {
    const { toJobError } = await import('../src/jobs/job-errors');
    const { NonRetryableJobError } = await import('@omnirecord/queue');
    const failed = toJobError(new AgentFailedError('persona rave-kid', 'invalid output'));
    assert.ok(failed instanceof NonRetryableJobError);
    assert.equal(failed.message, 'persona rave-kid: invalid output');
    const transient = new LlmError('HTTP 503', { backendId: 'b', retryable: true });
    assert.equal(toJobError(transient), transient);
  });
});
