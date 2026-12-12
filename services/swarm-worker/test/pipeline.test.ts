/**
 * The sanity set (docs/SWARM.md §9) on the fake backend: a strong edit, a naive beat-cut and
 * a bad cut must rank strong > naive > bad, the same way every time.
 */
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { CandidateScoreSchema, SwarmConfigSchema } from '@omnirecord/contracts';
import { fixtureCandidates } from '../src/fixtures/candidates';
import { FIXTURE_FACTS, FIXTURE_PERSONAS } from '../src/fixtures/personas';
import { LlmBackendSchema } from '../src/llm/backends';
import { LlmRegistry } from '../src/llm/registry';
import { LlmError } from '../src/llm/types';
import { fanbaseContext } from '../src/personas/prompt';
import { plannedCalls, scoreRender } from '../src/swarm/pipeline';

const fake = LlmBackendSchema.parse({ id: 'fake', kind: 'fake' });
const registry = () => new LlmRegistry([fake], { vision: 'fake', editor: 'fake', persona: 'fake' });
const candidates = fixtureCandidates();
const edit = (id: string) => candidates.find((c) => c.id === id)!.edit;
const input = (overrides: Record<string, unknown> = {}) => ({
  candidates,
  personas: FIXTURE_PERSONAS,
  config: SwarmConfigSchema.parse(overrides),
  fanbase: fanbaseContext(FIXTURE_FACTS),
});

describe('render pipeline on the fake backend', async () => {
  const first = await scoreRender(input(), registry());

  it('ranks the sanity set strong > naive > bad', () => {
    assert.deepEqual(
      first.result.scores.map((s) => edit(s.candidateId)),
      ['strong', 'naive', 'bad'],
    );
    assert.equal(first.result.topK.length, 3);
  });

  it('is stable from run to run', async () => {
    const second = await scoreRender(input(), registry());
    assert.deepEqual(second.result, first.result);
  });

  it('produces valid candidate_scores and counts every call', () => {
    for (const score of first.result.scores) CandidateScoreSchema.parse(score);
    assert.deepEqual(first.result.verdicts, { total: 15, done: 15, failed: 0 });
    assert.equal(first.llmCalls, plannedCalls(3, 5, 1));
    assert.equal(first.quorumMet, true);
  });

  it('lets personas disagree in the expected direction', () => {
    // The casual scroller leaves weak openings within seconds; the superfan stays longer.
    const naive = first.result.scores.find((s) => edit(s.candidateId) === 'naive')!;
    const watched = (key: string) =>
      naive.byPersona.find((p) => p.personaKey === key)!.watchedUntilS[0]!;
    assert.ok(watched('casual-scroller') < 3);
    assert.ok(watched('superfan') > watched('casual-scroller'));
  });

  it('refuses a render over the LLM call budget', async () => {
    await assert.rejects(scoreRender(input({ maxLlmCalls: 10 }), registry()), /needs 18 LLM calls/);
  });

  it('keeps going when a persona fails, and reports it', async () => {
    const reg = registry();
    const persona = reg.provider('fake');
    const original = persona.complete.bind(persona);
    persona.complete = (request) =>
      request.system.startsWith('You are Audio Purist')
        ? Promise.reject(new LlmError('HTTP 500', { backendId: 'fake', retryable: true }))
        : original(request);
    const out = await scoreRender(input({ quorum: 0.9 }), reg);
    assert.deepEqual(out.result.verdicts, { total: 15, done: 12, failed: 3 });
    assert.equal(out.quorumMet, false);
    const failed = out.result.scores[0]!.byPersona.find((p) => p.personaKey === 'audio-purist')!;
    assert.equal(failed.status, 'failed');
    assert.equal(failed.error, 'HTTP 500');
    assert.notEqual(out.result.scores[0]!.feo, null);
  });
});
