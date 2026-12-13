import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { LlmBackendSchema } from '../src/llm/backends';
import { LlmRegistry } from '../src/llm/registry';
import {
  perceiveBatch,
  perceptionBatches,
  renderVisionContent,
  renderVisionSystem,
  type Image,
} from '../src/perception/perceive';
import { renderTimeline } from '../src/perception/timeline';
import { loadAnalysisFixture } from './fixtures/load';

const { dossier } = loadAnalysisFixture();
const fake = LlmBackendSchema.parse({ id: 'fake', kind: 'fake' });
const registry = new LlmRegistry([fake], { vision: 'fake', editor: 'fake', persona: 'fake' });
const jpeg = (data: string): Image => ({ type: 'image', mime: 'image/jpeg', data });

describe('perception', () => {
  it('batches shots in playback order', () => {
    assert.deepEqual(
      perceptionBatches([1, 2, 3, 4, 5, 6, 7], 3).map((b) => b.length),
      [3, 3, 1],
    );
  });

  it('puts each shot heading before its frames, and leaves images out for text-only backends', () => {
    const [first, second] = dossier.shots;
    const frames = new Map(first!.frames.map((f) => [f, jpeg(f)] as const));
    const content = renderVisionContent([first!, second!], frames, true);
    assert.equal(content[0]!.type, 'text');
    assert.match((content[0] as { text: string }).text, /^SHOT 1, 0:00–0:0\d/);
    assert.equal(
      content.filter((c) => c.type === 'image').length,
      Math.min(2, first!.frames.length),
    );
    assert.ok(renderVisionContent([first!], frames, false).every((c) => c.type === 'text'));
  });

  it('asks the model not to identify fans or copy handles', () => {
    const system = renderVisionSystem('en');
    assert.match(system, /Never name or identify anyone in the audience/);
    assert.match(system, /handles/);
  });

  it('describes every shot of a batch and drops answers for other shots', async () => {
    const batch = dossier.shots.slice(0, 3);
    const out = await perceiveBatch({
      client: registry.role('vision'),
      batch,
      frames: new Map(),
      language: 'en',
    });
    assert.deepEqual(
      out.perception.map((p) => p.n),
      batch.map((s) => s.n),
    );
    assert.equal(out.calls.length, 1);
    const timeline = renderTimeline({ dossier, perception: out.perception }, { label: 'A' });
    assert.match(timeline, /SHOT 1 /);
  });
});
