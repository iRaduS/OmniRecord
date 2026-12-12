/**
 * One persona agent run (swarm.evaluate): one persona, one candidate, one repeat.
 * Stateless and schema-constrained; safe to retry and to run in parallel.
 */
import {
  VerdictSchema,
  type PersonaCard,
  type SwarmConfig,
  type Verdict,
} from '@omnirecord/contracts';
import { classifyAgentError } from '../agents/errors';
import type { RoleClient } from '../llm/registry';
import { SCHEMA_NAMES } from '../llm/schema-names';
import { completeStructured, summarizeCalls, toJsonSchema } from '../llm/structured';
import type { LlmContent, LlmResult } from '../llm/types';
import { renderTimeline, videoBounds, type CandidateAnalysis } from '../perception/timeline';
import { renderPersonaSystem, renderPersonaUser, type FanbaseContext } from './prompt';
import { checkVerdict, type CheckedVerdict } from './validate';

export const PERSONA_DEFAULTS = { maxTokens: 1500, timeoutMs: 120_000 } as const;

export interface PersonaRunInput {
  client: RoleClient;
  persona: PersonaCard;
  analysis: CandidateAnalysis;
  config: Pick<SwarmConfig, 'criteriaWeights' | 'language'>;
  fanbase?: FanbaseContext;
  /** 0-based repeat index; varies deterministic backends. */
  repeat?: number;
  /** Hook frames and a contact sheet. Dropped automatically for text-only backends. */
  images?: Extract<LlmContent, { type: 'image' }>[];
  /** The rendered timeline, when the caller already has it. */
  timeline?: string;
  maxTokens?: number;
  timeoutMs?: number;
}

export interface PersonaRunResult extends CheckedVerdict {
  repaired: boolean;
  calls: LlmResult[];
  meta: ReturnType<typeof summarizeCalls>;
}

/** The verdict schema with this video's bounds, so native structured output enforces them. */
export function verdictJsonSchema(bounds: { durationS: number; shotCount: number }) {
  const json = toJsonSchema(VerdictSchema) as {
    properties: Record<
      string,
      Record<string, unknown> & { items?: { properties: Record<string, Record<string, unknown>> } }
    >;
  };
  const D = Number(bounds.durationS.toFixed(1));
  json.properties.watchedUntilS!.maximum = D;
  json.properties.favoriteShot!.maximum = bounds.shotCount;
  json.properties.leastFavoriteShot!.maximum = bounds.shotCount;
  json.properties.moments!.items!.properties.t!.maximum = D;
  return json as Record<string, unknown>;
}

export async function evaluatePersona(input: PersonaRunInput): Promise<PersonaRunResult> {
  const bounds = videoBounds(input.analysis.dossier);
  const timeline = input.timeline ?? renderTimeline(input.analysis, { label: 'A' });
  const agent = `persona ${input.persona.key}`;
  try {
    const out = await completeStructured<Verdict>(
      input.client,
      {
        system: renderPersonaSystem(input.persona, {
          fanbase: input.fanbase,
          language: input.config.language,
        }),
        content: [
          { type: 'text', text: renderPersonaUser(timeline, bounds) },
          ...(input.images ?? []),
        ],
        maxTokens: input.maxTokens ?? PERSONA_DEFAULTS.maxTokens,
        timeoutMs: input.timeoutMs ?? PERSONA_DEFAULTS.timeoutMs,
        seed: input.repeat ?? 0,
      },
      { name: SCHEMA_NAMES.verdict, schema: VerdictSchema, jsonSchema: verdictJsonSchema(bounds) },
    );
    return {
      ...checkVerdict(out.value, bounds, input.config.criteriaWeights),
      repaired: out.repaired,
      calls: out.calls,
      meta: summarizeCalls(out.calls),
    };
  } catch (error) {
    return classifyAgentError(agent, error);
  }
}
