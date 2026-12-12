import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { EditorReviewSchema, VerdictSchema } from '@omnirecord/contracts';
import { FakeProvider } from '../src/llm/fake';
import { readTimeline } from '../src/llm/fake-signals';
import { SCHEMA_NAMES } from '../src/llm/schema-names';
import type { LlmRequest } from '../src/llm/types';
import { boundsLine, renderTimeline } from '../src/perception/timeline';
import { loadAnalysisFixture } from './fixtures/load';

const analysis = loadAnalysisFixture();
const user = `${renderTimeline(analysis)}\n\n${boundsLine(analysis.dossier.durationS, 6)}`;
const fake = new FakeProvider({
  id: 'fake',
  images: true,
  structuredOutput: 'native',
  concurrency: 4,
});
const ask = (system: string, name: string = SCHEMA_NAMES.verdict, seed = 0): LlmRequest => ({
  role: 'persona',
  system,
  content: [{ type: 'text', text: user }],
  schema: { name, jsonSchema: {} },
  maxTokens: 100,
  timeoutMs: 100,
  seed,
});

describe('fake backend', () => {
  it('reads the timeline back', () => {
    const t = readTimeline(user)!;
    assert.equal(t.durationS, 15.4);
    assert.equal(t.shotCount, 6);
    assert.equal(t.distinctClips, 5);
    assert.equal(t.cutsOnBeat, 0.8);
    assert.deepEqual(t.rises, [7]);
    assert.deepEqual(
      t.shots.map((s) => [s.n, s.labels.join('+'), s.generated, s.onBeat, s.performer]),
      [
        [1, 'sharp+steady', false, false, true],
        [2, 'shaky+dark', false, true, false],
        [3, 'sharp+well-lit', false, true, true],
        [4, '', true, true, false],
        [5, 'blown-out', false, true, true],
        [6, 'soft', false, false, null],
      ],
    );
  });

  it('returns valid, in-range verdicts, the same every time', async () => {
    const a = await fake.complete(ask('You are Rave Kid.'));
    const b = await fake.complete(ask('You are Rave Kid.'));
    assert.equal(a.text, b.text);
    const v = VerdictSchema.parse(JSON.parse(a.text));
    assert.ok(v.watchedUntilS <= 15.4);
    assert.ok(v.favoriteShot <= 6 && v.leastFavoriteShot <= 6);
    assert.ok(v.comment.length <= 240);
  });

  it('varies by persona and by repeat seed', async () => {
    const rave = await fake.complete(ask('You are Rave Kid.'));
    const purist = await fake.complete(ask('You are Audio Purist. You care about the mix.'));
    const again = await fake.complete(ask('You are Rave Kid.', SCHEMA_NAMES.verdict, 1));
    assert.notEqual(rave.text, purist.text);
    assert.notEqual(rave.text, again.text);
  });

  it('lets a short attention span leave a slow opening early', async () => {
    const slow = user
      .replace(
        '[0:00-0:02] SHOT 1 (2.4s; sharp, steady; music ▃)',
        '[0:00-0:02] SHOT 1 (2.4s; dark, shaky; music ▁)',
      )
      .replace('visual energy 7/10', 'visual energy 1/10');
    const req = ask('You are Casual Scroller.\nYour attention span is about 5 seconds.');
    const v = VerdictSchema.parse(
      JSON.parse((await fake.complete({ ...req, content: [{ type: 'text', text: slow }] })).text),
    );
    assert.ok(v.watchedUntilS < 5, `watched ${v.watchedUntilS}`);
    assert.notEqual(v.scrollReason, 'none');
  });

  it('answers the editor schema', async () => {
    const r = await fake.complete(ask('You are an editor.', SCHEMA_NAMES.editorReview));
    const review = EditorReviewSchema.parse(JSON.parse(r.text));
    assert.ok(review.notes.length > 20);
  });

  it('refuses unknown schemas and prompts without bounds', async () => {
    await assert.rejects(fake.complete(ask('x', 'shot_perception')), /cannot answer schema/);
    await assert.rejects(
      fake.complete({ ...ask('x'), content: [{ type: 'text', text: 'hello' }] }),
      /no video bounds/,
    );
  });
});
