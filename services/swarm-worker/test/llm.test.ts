import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { z } from 'zod';
import { parseWorkerEnv } from '../src/config/env';
import { LlmBackendSchema } from '../src/llm/backends';
import { ConcurrencyLimiter } from '../src/llm/limiter';
import {
  OpenAiCompatibleProvider,
  type OpenAiCompatibleConfig,
} from '../src/llm/openai-compatible';
import { LlmRegistry, type RoleClient } from '../src/llm/registry';
import { backoffDelayMs, withRetry } from '../src/llm/retry';
import { completeStructured, extractJson, InvalidOutputError } from '../src/llm/structured';
import { LlmError, type LlmRequest, type LlmResult } from '../src/llm/types';

const tick = () => new Promise((resolve) => setImmediate(resolve));

describe('concurrency limiter', () => {
  it('never runs more than the cap and keeps FIFO order', async () => {
    const limiter = new ConcurrencyLimiter(2);
    let running = 0;
    let peak = 0;
    const order: number[] = [];
    const releases: (() => void)[] = [];
    const tasks = [0, 1, 2, 3, 4].map((i) =>
      limiter.run(async () => {
        running++;
        peak = Math.max(peak, running);
        order.push(i);
        await new Promise<void>((resolve) => releases.push(resolve));
        running--;
      }),
    );
    for (let i = 0; i < 5; i++) {
      await tick();
      releases.shift()?.();
    }
    await Promise.all(tasks);
    assert.equal(peak, 2);
    assert.deepEqual(order, [0, 1, 2, 3, 4]);
    assert.equal(limiter.running, 0);
  });

  it('frees the slot when a task throws', async () => {
    const limiter = new ConcurrencyLimiter(1);
    await assert.rejects(limiter.run(() => Promise.reject(new Error('boom'))));
    assert.equal(await limiter.run(() => Promise.resolve(42)), 42);
  });
});

describe('retry with backoff', () => {
  const transient = new LlmError('HTTP 503', { backendId: 'b', retryable: true, status: 503 });

  it('uses full jitter on an exponential cap', () => {
    assert.equal(backoffDelayMs(1, { baseDelayMs: 100, random: () => 1 }), 100);
    assert.equal(backoffDelayMs(3, { baseDelayMs: 100, random: () => 1 }), 400);
    assert.equal(backoffDelayMs(10, { baseDelayMs: 100, maxDelayMs: 1000, random: () => 1 }), 1000);
    assert.equal(backoffDelayMs(1, { baseDelayMs: 100, random: () => 0.5 }), 50);
    assert.equal(backoffDelayMs(1, { maxDelayMs: 5000 }, 9000), 5000);
  });

  it('retries retryable errors up to the limit', async () => {
    const waits: number[] = [];
    let attempts = 0;
    await assert.rejects(
      withRetry(
        async () => {
          attempts++;
          throw transient;
        },
        { retries: 2, baseDelayMs: 10, random: () => 1, sleep: async (ms) => void waits.push(ms) },
      ),
      /503/,
    );
    assert.equal(attempts, 3);
    assert.deepEqual(waits, [10, 20]);
  });

  it('stops at once on a non-retryable error', async () => {
    let attempts = 0;
    await assert.rejects(
      withRetry(
        async () => {
          attempts++;
          throw new LlmError('HTTP 400', { backendId: 'b', retryable: false });
        },
        { retries: 3, sleep: async () => undefined },
      ),
    );
    assert.equal(attempts, 1);
  });
});

interface Call {
  url: string;
  init: RequestInit;
  body: Record<string, unknown>;
}

function stubFetch(responses: (Response | Error | 'hang')[]) {
  const calls: Call[] = [];
  const impl = (async (url: string | URL, init?: RequestInit) => {
    calls.push({ url: String(url), init: init!, body: JSON.parse(String(init!.body)) });
    const next = responses.shift() ?? new Response('{}', { status: 500 });
    if (next === 'hang') {
      return new Promise<Response>((_, reject) =>
        init!.signal!.addEventListener('abort', () => reject(new Error('aborted'))),
      );
    }
    if (next instanceof Error) throw next;
    return next;
  }) as typeof fetch;
  return { impl, calls };
}

const ok = (content: unknown, extra: Record<string, unknown> = {}) =>
  new Response(
    JSON.stringify({
      model: 'qwen3:8b',
      choices: [{ message: { content }, finish_reason: 'stop' }],
      usage: { prompt_tokens: 120, completion_tokens: 30 },
      ...extra,
    }),
    { status: 200, headers: { 'content-type': 'application/json' } },
  );

const config: OpenAiCompatibleConfig = {
  id: 'ollama-mini',
  baseUrl: 'http://mac-mini:11434/v1/',
  apiKey: 'secret',
  images: false,
  structuredOutput: 'native',
  concurrency: 2,
  retries: 2,
};

const request: LlmRequest = {
  role: 'persona',
  system: 'You are a fan.',
  content: [
    { type: 'text', text: 'Timeline here' },
    { type: 'image', mime: 'image/jpeg', data: 'AAAA' },
  ],
  schema: { name: 'persona_verdict', jsonSchema: { type: 'object' } },
  model: 'qwen3:8b',
  maxTokens: 500,
  timeoutMs: 1000,
};

const noWait = { sleep: async () => undefined, random: () => 0 };

describe('openai-compatible backend', () => {
  it('posts a chat completion with native structured output', async () => {
    const { impl, calls } = stubFetch([ok('{"a":1}')]);
    const provider = new OpenAiCompatibleProvider(config, { fetch: impl, retry: noWait });
    const result = await provider.complete(request);
    assert.equal(calls[0]?.url, 'http://mac-mini:11434/v1/chat/completions');
    assert.equal((calls[0]?.init.headers as Record<string, string>).authorization, 'Bearer secret');
    assert.deepEqual(calls[0]?.body, {
      model: 'qwen3:8b',
      messages: [
        { role: 'system', content: 'You are a fan.' },
        // images dropped (images: false), so the content is a plain string
        { role: 'user', content: 'Timeline here' },
      ],
      max_tokens: 500,
      response_format: {
        type: 'json_schema',
        json_schema: { name: 'persona_verdict', schema: { type: 'object' }, strict: true },
      },
    });
    assert.equal(result.text, '{"a":1}');
    assert.equal(result.model, 'qwen3:8b');
    assert.equal(result.backendId, 'ollama-mini');
    assert.deepEqual(result.usage, { inputTokens: 120, outputTokens: 30 });
  });

  it('uses the OpenAI token limit field and a default effort when configured', () => {
    const provider = new OpenAiCompatibleProvider({
      ...config,
      tokenLimitParam: 'max_completion_tokens',
      effort: 'low',
    });
    const body = provider.body(request, 'gpt-6-luna');
    assert.equal(body.max_completion_tokens, 500);
    assert.equal('max_tokens' in body, false);
    assert.equal(body.reasoning_effort, 'low');
    // A call that sets its own effort keeps it.
    assert.equal(provider.body({ ...request, effort: 'high' }, 'm').reasoning_effort, 'high');
  });

  it('puts the schema in the prompt when the backend cannot enforce it, and sends images', () => {
    const provider = new OpenAiCompatibleProvider({
      ...config,
      images: true,
      structuredOutput: 'prompt',
    });
    const body = provider.body(request, 'm') as {
      messages: { content: unknown }[];
      response_format?: unknown;
    };
    assert.equal(body.response_format, undefined);
    assert.match(String(body.messages[0]?.content), /JSON Schema:\n\{"type":"object"\}/);
    assert.deepEqual(body.messages[1]?.content, [
      { type: 'text', text: 'Timeline here' },
      { type: 'image_url', image_url: { url: 'data:image/jpeg;base64,AAAA' } },
    ]);
  });

  it('uses the backend default model and joins array content', async () => {
    const { impl, calls } = stubFetch([
      ok([
        { type: 'text', text: '{"b"' },
        { type: 'text', text: ':2}' },
      ]),
    ]);
    const provider = new OpenAiCompatibleProvider(
      { ...config, model: 'default-m' },
      { fetch: impl },
    );
    const result = await provider.complete({ ...request, model: undefined });
    assert.equal(calls[0]?.body.model, 'default-m');
    assert.equal(result.text, '{"b":2}');
  });

  it('refuses a request without any model', async () => {
    const provider = new OpenAiCompatibleProvider(config);
    await assert.rejects(provider.complete({ ...request, model: undefined }), /no default model/);
  });

  it('retries 429 and 5xx, then succeeds', async () => {
    const { impl, calls } = stubFetch([
      new Response('slow down', { status: 429, headers: { 'retry-after': '0' } }),
      new Response('oops', { status: 502 }),
      ok('{}'),
    ]);
    const provider = new OpenAiCompatibleProvider(config, { fetch: impl, retry: noWait });
    await provider.complete(request);
    assert.equal(calls.length, 3);
  });

  it('gives up after the configured retries with a retryable error', async () => {
    const { impl, calls } = stubFetch([
      new Response('', { status: 503 }),
      new Response('', { status: 503 }),
      new Response('', { status: 503 }),
    ]);
    const provider = new OpenAiCompatibleProvider(config, { fetch: impl, retry: noWait });
    await assert.rejects(
      provider.complete(request),
      (e: unknown) => e instanceof LlmError && e.retryable && e.status === 503,
    );
    assert.equal(calls.length, 3);
  });

  it('does not retry a 400', async () => {
    const { impl, calls } = stubFetch([new Response('bad schema', { status: 400 })]);
    const provider = new OpenAiCompatibleProvider(config, { fetch: impl, retry: noWait });
    await assert.rejects(
      provider.complete(request),
      (e: unknown) => e instanceof LlmError && !e.retryable && /bad schema/.test(e.message),
    );
    assert.equal(calls.length, 1);
  });

  it('times out each attempt and retries network errors', async () => {
    const { impl, calls } = stubFetch(['hang', new TypeError('fetch failed'), ok('{}')]);
    const provider = new OpenAiCompatibleProvider(config, { fetch: impl, retry: noWait });
    await provider.complete({ ...request, timeoutMs: 20 });
    assert.equal(calls.length, 3);
  });

  it('reports a refusal as non-retryable', async () => {
    const { impl } = stubFetch([
      new Response(JSON.stringify({ choices: [{ message: { content: null, refusal: 'no' } }] })),
    ]);
    const provider = new OpenAiCompatibleProvider(config, { fetch: impl, retry: noWait });
    await assert.rejects(provider.complete(request), /refused: no/);
  });

  it('holds calls beyond its concurrency', async () => {
    let inFlight = 0;
    let peak = 0;
    const impl = (async () => {
      inFlight++;
      peak = Math.max(peak, inFlight);
      await tick();
      inFlight--;
      return ok('{}');
    }) as unknown as typeof fetch;
    const provider = new OpenAiCompatibleProvider(config, { fetch: impl });
    await Promise.all(Array.from({ length: 6 }, () => provider.complete(request)));
    assert.equal(peak, 2);
  });
});

describe('registry', () => {
  const backends = z.array(LlmBackendSchema).parse([
    { id: 'fake', kind: 'fake' },
    {
      id: 'bridge',
      kind: 'openai-compatible',
      baseUrl: 'http://mac-mini:8787/v1',
      apiKeyEnv: 'LLM_BRIDGE_KEY',
      model: 'codex',
    },
    { id: 'claude', kind: 'anthropic' },
  ]);
  const defaults = { vision: 'bridge', editor: 'bridge:claude', persona: 'fake' } as const;

  it('resolves roles from env defaults and event overrides', () => {
    const registry = new LlmRegistry(backends, defaults, { env: { LLM_BRIDGE_KEY: 'k' } });
    assert.deepEqual(registry.role('editor').target, { backendId: 'bridge', model: 'claude' });
    assert.equal(registry.role('persona').provider.id, 'fake');
    assert.equal(registry.role('persona', { persona: 'bridge' }).provider.id, 'bridge');
    assert.equal(registry.role('vision').provider, registry.role('editor').provider);
  });

  it('passes the role and model to the provider', async () => {
    const seen: LlmRequest[] = [];
    const registry = new LlmRegistry(backends, defaults, {
      env: { LLM_BRIDGE_KEY: 'k' },
      openAi: {
        fetch: (async (_url: string, init: RequestInit) => {
          seen.push(JSON.parse(String(init.body)));
          return ok('{}');
        }) as unknown as typeof fetch,
      },
    });
    await registry
      .role('editor')
      .complete({ system: 's', content: [], maxTokens: 10, timeoutMs: 100 });
    assert.equal((seen[0] as unknown as { model: string }).model, 'claude');
  });

  it('fails clearly on a missing key or an unimplemented adapter', () => {
    const registry = new LlmRegistry(backends, defaults, { env: {} });
    assert.throws(() => registry.role('vision'), /needs LLM_BRIDGE_KEY/);
    assert.throws(() => registry.role('persona', { persona: 'claude' }), /not implemented/);
    assert.throws(() => registry.role('persona', { persona: 'nope' }), /unknown LLM backend/);
  });
});

describe('environment checks for roles', () => {
  const base = {
    DATABASE_URL: 'postgresql://omni:pw@localhost:5432/omnirecord',
    RABBITMQ_URL: 'amqp://omni:pw@localhost:5672',
    LLM_BACKENDS: JSON.stringify([
      { id: 'fake', kind: 'fake' },
      { id: 'ollama-mini', kind: 'openai-compatible', baseUrl: 'http://mac-mini:11434/v1' },
      { id: 'claude', kind: 'anthropic' },
    ]),
    LLM_ROLE_VISION: 'fake',
    LLM_ROLE_EDITOR: 'fake',
    LLM_ROLE_PERSONA: 'ollama-mini:qwen3:8b',
  };

  it('needs a model for an openai-compatible role', () => {
    assert.throws(
      () => parseWorkerEnv({ ...base, LLM_ROLE_EDITOR: 'ollama-mini' }),
      /no default model/,
    );
  });

  it('rejects roles on the unimplemented anthropic adapter', () => {
    assert.throws(() => parseWorkerEnv({ ...base, LLM_ROLE_EDITOR: 'claude' }), /not implemented/);
  });
});

describe('structured output with one repair', () => {
  const Schema = z.object({ score: z.int().min(0).max(100) });
  const result = (text: string): LlmResult => ({
    text,
    model: 'm',
    backendId: 'b',
    latencyMs: 5,
    usage: { inputTokens: 10, outputTokens: 2 },
  });
  const client = (replies: string[]) => {
    const requests: Omit<LlmRequest, 'role' | 'model'>[] = [];
    const c: RoleClient = {
      role: 'persona',
      target: { backendId: 'b' },
      provider: {
        id: 'b',
        capabilities: { images: false, structuredOutput: 'native' },
        complete: async () => result(''),
      },
      complete: async (r) => {
        requests.push(r);
        return result(replies.shift() ?? '');
      },
    };
    return { c, requests };
  };
  const req = {
    system: 's',
    content: [{ type: 'text' as const, text: 'video' }],
    maxTokens: 50,
    timeoutMs: 100,
  };

  it('extracts JSON from fences and prose', () => {
    assert.deepEqual(extractJson('```json\n{"a":1}\n```'), { a: 1 });
    assert.deepEqual(extractJson('Sure! {"a":2} Hope that helps.'), { a: 2 });
    assert.throws(() => extractJson('no json'), /no JSON object/);
  });

  it('accepts a valid first answer and sends the JSON Schema', async () => {
    const { c, requests } = client(['{"score":70}']);
    const out = await completeStructured(c, req, { name: 'score', schema: Schema });
    assert.deepEqual(out.value, { score: 70 });
    assert.equal(out.repaired, false);
    assert.deepEqual(requests[0]?.schema?.jsonSchema, {
      type: 'object',
      properties: { score: { type: 'integer', minimum: 0, maximum: 100 } },
      required: ['score'],
      additionalProperties: false,
    });
  });

  it('repairs once with the rejected answer and the reason', async () => {
    const { c, requests } = client(['{"score":"high"}', '{"score":80}']);
    const out = await completeStructured(c, req, { name: 'score', schema: Schema });
    assert.deepEqual(out.value, { score: 80 });
    assert.equal(out.calls.length, 2);
    const repair = requests[1]?.content.at(-1);
    assert.ok(repair?.type === 'text' && repair.text.includes('{"score":"high"}'));
    assert.ok(repair?.type === 'text' && /expected number|Invalid input/i.test(repair.text));
  });

  it('fails for good after the repair', async () => {
    const { c } = client(['nope', '{"score":101}']);
    await assert.rejects(
      completeStructured(c, req, { name: 'score', schema: Schema }),
      (e: unknown) =>
        e instanceof InvalidOutputError && e.retryable === false && e.calls.length === 2,
    );
  });
});
