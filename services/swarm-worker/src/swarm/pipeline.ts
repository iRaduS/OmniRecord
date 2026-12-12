/**
 * Stages C–E for one render, in memory: editor pass per candidate, P × N × R persona runs,
 * then aggregation. Used by the dry run and the sanity set. The RabbitMQ handlers run the
 * same functions one job at a time, with Postgres in between (docs/SWARM.md §1).
 */
import type { PersonaCard, SwarmConfig } from '@omnirecord/contracts';
import {
  aggregateRender,
  type AggregateEvaluation,
  type AggregateResult,
} from '../aggregate/aggregate';
import { AgentFailedError } from '../agents/errors';
import { runEditorPass, type EditorRunResult } from '../editor/editor';
import type { LlmRegistry } from '../llm/registry';
import { renderTimeline, type CandidateAnalysis } from '../perception/timeline';
import { evaluatePersona } from '../personas/evaluate';
import type { FanbaseContext } from '../personas/prompt';

export interface RenderCandidate {
  id: string;
  index: number;
  analysis: CandidateAnalysis;
}

export interface RenderInput {
  candidates: readonly RenderCandidate[];
  /** Enabled personas, with their audience weights. */
  personas: readonly PersonaCard[];
  config: SwarmConfig;
  fanbase?: FanbaseContext;
}

export interface RenderOutput {
  result: AggregateResult;
  editor: Record<
    string,
    { review: EditorRunResult['review']; craftScore: number } | { error: string }
  >;
  evaluations: AggregateEvaluation[];
  llmCalls: number;
  quorumMet: boolean;
}

/** Calls the orchestrator would plan before spawning: N editor + P × N × R persona runs. */
export function plannedCalls(candidates: number, personas: number, repeats: number): number {
  return candidates + personas * candidates * repeats;
}

const message = (error: unknown) => (error instanceof Error ? error.message : String(error));

export async function scoreRender(
  input: RenderInput,
  registry: LlmRegistry,
): Promise<RenderOutput> {
  const { candidates, personas, config } = input;
  const planned = plannedCalls(candidates.length, personas.length, config.repeats);
  if (planned > config.maxLlmCalls) {
    throw new Error(
      `this render needs ${planned} LLM calls, over the budget of ${config.maxLlmCalls}`,
    );
  }
  const editorClient = registry.role('editor', config.roles);
  const personaClient = registry.role('persona', config.roles);
  const timelines = new Map(
    candidates.map((c) => [c.id, renderTimeline(c.analysis, { label: 'A' })]),
  );
  let llmCalls = 0;

  // No queue here to retry a transient failure later, so every failure counts as final.
  const editorRuns = await Promise.all(
    candidates.map(async (c) => {
      try {
        const run = await runEditorPass({
          client: editorClient,
          analysis: c.analysis,
          language: config.language,
          timeline: timelines.get(c.id),
        });
        llmCalls += run.calls.length;
        return [c.id, { review: run.review, craftScore: run.craftScore }] as const;
      } catch (error) {
        llmCalls += error instanceof AgentFailedError ? error.calls.length : 1;
        return [c.id, { error: message(error) }] as const;
      }
    }),
  );
  const editor = Object.fromEntries(editorRuns);

  const jobs = candidates.flatMap((c) =>
    personas.flatMap((persona) =>
      Array.from({ length: config.repeats }, (_, repeat) => ({ c, persona, repeat })),
    ),
  );
  const evaluations = await Promise.all(
    jobs.map(async ({ c, persona, repeat }): Promise<AggregateEvaluation> => {
      const base = { candidateId: c.id, personaKey: persona.key, repeat };
      try {
        const run = await evaluatePersona({
          client: personaClient,
          persona,
          analysis: c.analysis,
          config,
          fanbase: input.fanbase,
          repeat,
          timeline: timelines.get(c.id),
        });
        llmCalls += run.calls.length;
        return { ...base, status: 'done', verdict: run.verdict, anomaly: run.anomaly, error: null };
      } catch (error) {
        llmCalls += error instanceof AgentFailedError ? error.calls.length : 1;
        return { ...base, status: 'failed', verdict: null, anomaly: false, error: message(error) };
      }
    }),
  );

  const result = aggregateRender({
    candidates: candidates.map((c) => {
      const review = editor[c.id];
      return {
        id: c.id,
        index: c.index,
        durationS: c.analysis.dossier.durationS,
        craft: review && 'craftScore' in review ? review.craftScore : null,
      };
    }),
    personas: personas.map((p) => ({ key: p.key, weight: p.weight })),
    evaluations,
    config,
  });
  const done = result.verdicts.done;
  return {
    result,
    editor,
    evaluations,
    llmCalls,
    quorumMet: jobs.length > 0 && done / jobs.length >= config.quorum,
  };
}
