import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { parseWorkerEnv } from '../src/config/env';
import { parseRoleTarget } from '../src/llm/backends';

const base = {
  DATABASE_URL: 'postgresql://omni:pw@localhost:5432/omnirecord',
  RABBITMQ_URL: 'amqp://omni:pw@localhost:5672',
  LLM_BACKENDS: JSON.stringify([
    { id: 'fake', kind: 'fake' },
    { id: 'ollama-mini', kind: 'openai-compatible', baseUrl: 'http://mac-mini:11434/v1' },
  ]),
  LLM_ROLE_VISION: 'fake',
  LLM_ROLE_EDITOR: 'fake',
  LLM_ROLE_PERSONA: 'ollama-mini:qwen3:8b',
};

describe('swarm-worker environment', () => {
  it('parses backends with defaults', () => {
    const env = parseWorkerEnv(base);
    const ollama = env.LLM_BACKENDS.find((b) => b.id === 'ollama-mini');
    assert.equal(ollama?.kind, 'openai-compatible');
    assert.equal(ollama?.concurrency, 2);
    assert.equal(env.WORKER_PREFETCH, 4);
  });

  it('rejects a role that points at an unknown backend', () => {
    assert.throws(() => parseWorkerEnv({ ...base, LLM_ROLE_PERSONA: 'bridge' }), /unknown backend/);
  });

  it('rejects LLM_BACKENDS that is not JSON', () => {
    assert.throws(() => parseWorkerEnv({ ...base, LLM_BACKENDS: 'nope' }), /JSON array/);
  });

  it('rejects duplicate backend ids', () => {
    const dup = JSON.stringify([
      { id: 'fake', kind: 'fake' },
      { id: 'fake', kind: 'fake' },
    ]);
    assert.throws(() => parseWorkerEnv({ ...base, LLM_BACKENDS: dup }), /duplicate backend id/);
  });
});

describe('role targets', () => {
  it('keeps colons inside the model name', () => {
    assert.deepEqual(parseRoleTarget('ollama-mini:qwen3:8b'), {
      backendId: 'ollama-mini',
      model: 'qwen3:8b',
    });
    assert.deepEqual(parseRoleTarget('bridge'), { backendId: 'bridge' });
  });
});
