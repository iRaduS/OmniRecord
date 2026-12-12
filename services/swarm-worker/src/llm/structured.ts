/**
 * A schema-checked call: parse the reply with zod, make one repair call on invalid output,
 * and fail for good after that (docs/contracts/llm-providers.md §1).
 */
import { z } from 'zod';
import type { RoleClient } from './registry';
import type { LlmContent, LlmResult } from './types';

export interface StructuredSpec<T> {
  name: string;
  schema: z.ZodType<T>;
  /** Defaults to the zod schema's own JSON Schema. */
  jsonSchema?: Record<string, unknown>;
}

export interface StructuredRequest {
  system: string;
  content: LlmContent[];
  maxTokens: number;
  timeoutMs: number;
  effort?: 'low' | 'medium' | 'high';
  seed?: number;
}

export interface StructuredResult<T> {
  value: T;
  /** One call, or two when the first answer needed a repair. */
  calls: LlmResult[];
  repaired: boolean;
}

/** The model answered twice without valid output. Retrying the job would not help. */
export class InvalidOutputError extends Error {
  override readonly name = 'InvalidOutputError';
  readonly retryable = false;
  constructor(
    readonly schemaName: string,
    readonly problem: string,
    readonly calls: LlmResult[],
  ) {
    super(`invalid ${schemaName} after one repair: ${problem}`);
  }
}

/** JSON Schema for a zod schema, as sent to the model. */
export function toJsonSchema(schema: z.ZodType): Record<string, unknown> {
  const { $schema: _ignored, ...json } = z.toJSONSchema(schema, {
    io: 'output',
    unrepresentable: 'any',
  }) as Record<string, unknown>;
  return json;
}

/** Pull the JSON object out of a reply that may carry code fences or a sentence around it. */
export function extractJson(text: string): unknown {
  const trimmed = text.trim();
  const fenced = /```(?:json)?\s*([\s\S]*?)```/i.exec(trimmed)?.[1];
  const candidate = fenced ?? trimmed;
  try {
    return JSON.parse(candidate);
  } catch {
    const start = candidate.indexOf('{');
    const end = candidate.lastIndexOf('}');
    if (start === -1 || end <= start) throw new Error('no JSON object in the reply');
    return JSON.parse(candidate.slice(start, end + 1));
  }
}

/** Short, model-readable reason why a reply was rejected. */
export function describeProblem<T>(
  text: string,
  schema: z.ZodType<T>,
): { value?: T; problem?: string } {
  let json: unknown;
  try {
    json = extractJson(text);
  } catch (error) {
    return { problem: `not valid JSON (${(error as Error).message})` };
  }
  const parsed = schema.safeParse(json);
  if (parsed.success) return { value: parsed.data };
  return { problem: z.prettifyError(parsed.error).slice(0, 800) };
}

export async function completeStructured<T>(
  client: RoleClient,
  request: StructuredRequest,
  spec: StructuredSpec<T>,
): Promise<StructuredResult<T>> {
  const jsonSchema = spec.jsonSchema ?? toJsonSchema(spec.schema);
  const schema = { name: spec.name, jsonSchema };
  const first = await client.complete({ ...request, schema });
  const firstCheck = describeProblem(first.text, spec.schema);
  if (firstCheck.value !== undefined) {
    return { value: firstCheck.value, calls: [first], repaired: false };
  }

  // One repair: same instructions, the text parts only, plus the rejected answer and why.
  const repairContent: LlmContent[] = [
    ...request.content.filter((c) => c.type === 'text'),
    {
      type: 'text',
      text:
        `Your previous answer was rejected: ${firstCheck.problem}\n\n` +
        `Previous answer:\n${first.text.slice(0, 6000)}\n\n` +
        'Return only the corrected JSON object, matching the schema exactly.',
    },
  ];
  // A failed repair call (timeout, 5xx, …) throws its own LlmError, with its own retryability.
  const second = await client.complete({ ...request, content: repairContent, schema });
  const secondCheck = describeProblem(second.text, spec.schema);
  if (secondCheck.value !== undefined) {
    return { value: secondCheck.value, calls: [first, second], repaired: true };
  }
  throw new InvalidOutputError(spec.name, secondCheck.problem!, [first, second]);
}

/** Sum what a set of calls cost, for the evaluations row. */
export function summarizeCalls(calls: readonly LlmResult[]) {
  const last = calls.at(-1);
  const sum = (f: (c: LlmResult) => number | undefined) => {
    const values = calls.map(f).filter((v): v is number => v != null);
    return values.length ? values.reduce((a, b) => a + b, 0) : undefined;
  };
  return {
    backendId: last?.backendId ?? '',
    model: last?.model ?? '',
    latencyMs: calls.reduce((s, c) => s + c.latencyMs, 0),
    usage: {
      inputTokens: sum((c) => c.usage?.inputTokens),
      outputTokens: sum((c) => c.usage?.outputTokens),
    },
    calls: calls.length,
  };
}
