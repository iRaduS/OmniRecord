/**
 * Optional: one persona run and one editor pass against a real openai-compatible endpoint.
 * Skipped unless LLM_BACKENDS is set in the environment (tests don't read .env), e.g.
 *
 *   LLM_BACKENDS='[{"id":"ollama-mini","kind":"openai-compatible","baseUrl":"http://mac-mini:11434/v1","apiKey":"ollama","structuredOutput":"native"}]' \
 *   LLM_ROLE_PERSONA=ollama-mini:qwen3:8b yarn workspace @omnirecord/swarm-worker test
 *
 * The role is LLM_ROLE_PERSONA when it points at an openai-compatible backend, otherwise the
 * first openai-compatible backend with its default model.
 */
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { DEFAULT_SWARM_CONFIG } from '@omnirecord/contracts';
import { runEditorPass } from '../src/editor/editor';
import { FIXTURE_PERSONAS } from '../src/fixtures/personas';
import { LlmBackendsSchema, parseRoleTarget } from '../src/llm/backends';
import { LlmRegistry } from '../src/llm/registry';
import { evaluatePersona } from '../src/personas/evaluate';
import { loadAnalysisFixture } from './fixtures/load';

function liveTarget(): { registry: LlmRegistry; role: string } | string {
  const raw = process.env.LLM_BACKENDS;
  if (!raw) return 'set LLM_BACKENDS to run against a real endpoint';
  const backends = LlmBackendsSchema.parse(raw);
  const compatible = backends.filter((b) => b.kind === 'openai-compatible');
  const preferred = process.env.LLM_ROLE_PERSONA;
  const role =
    preferred && compatible.some((b) => b.id === parseRoleTarget(preferred).backendId)
      ? preferred
      : compatible[0]?.id;
  if (!role) return 'LLM_BACKENDS has no openai-compatible backend';
  return {
    role,
    registry: new LlmRegistry(
      backends,
      { vision: role, editor: role, persona: role },
      { env: process.env },
    ),
  };
}

const target = liveTarget();
const skip = typeof target === 'string' ? target : false;

describe('live openai-compatible backend', { skip, timeout: 600_000 }, () => {
  const { registry } = target as Exclude<typeof target, string>;
  const analysis = loadAnalysisFixture();

  it('answers a valid persona verdict', async () => {
    const run = await evaluatePersona({
      client: registry.role('persona'),
      persona: FIXTURE_PERSONAS[0]!,
      analysis,
      config: DEFAULT_SWARM_CONFIG,
    });
    assert.ok(run.verdict.watchedUntilS <= analysis.dossier.durationS);
    assert.ok(run.meta.model.length > 0);
  });

  it('answers a valid editor review', async () => {
    const run = await runEditorPass({ client: registry.role('editor'), analysis, language: 'en' });
    assert.ok(run.craftScore >= 0 && run.craftScore <= 100);
  });
});
