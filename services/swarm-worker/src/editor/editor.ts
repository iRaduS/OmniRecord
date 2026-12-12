/**
 * The editor pass (swarm.editor, docs/SWARM.md §4): one model reads the whole timeline plus
 * the dossier's measurements and scores craft. An objective anchor for the FEO score that
 * personas never see.
 */
import {
  CRAFT_CRITERIA,
  EditorReviewSchema,
  type CandidateDossier,
  type CraftCriterion,
  type EditorReview,
} from '@omnirecord/contracts';
import { classifyAgentError } from '../agents/errors';
import type { RoleClient } from '../llm/registry';
import { SCHEMA_NAMES } from '../llm/schema-names';
import { completeStructured, summarizeCalls } from '../llm/structured';
import type { LlmResult } from '../llm/types';
import { boundsLine, renderTimeline, type CandidateAnalysis } from '../perception/timeline';
import { languageName } from '../personas/prompt';

export const EDITOR_DEFAULTS = { maxTokens: 800, timeoutMs: 120_000 } as const;

export const CRAFT_QUESTIONS: Record<CraftCriterion, string> = {
  hook: 'Does the first 3 s establish the moment and the artist?',
  pacing: 'Shot length against song energy; no dragging, no seizure-cutting',
  variety: 'Angles, distances, contributors; no repeated clip runs',
  musicSync: 'Cuts on the beat, cuts aligned to drops and rises',
  picture: 'Sharpness, exposure, shake, obstructions',
  sound: 'Loudness, clipping, dropouts',
  arc: 'Build, peak and release across the whole video',
  artistVisibility: 'Enough clear shots of the performer at the key moments',
};

/** craftScore = the mean of the eight craft scores. */
export function craftScore(review: EditorReview): number {
  return CRAFT_CRITERIA.reduce((s, k) => s + review.craft[k], 0) / CRAFT_CRITERIA.length;
}

export function renderEditorSystem(language: string): string {
  return [
    "You are an experienced music-video editor reviewing a fan-made concert edit before it goes on the artist's feed.",
    'You judge craft, not taste. Be specific: refer to shots by number and to times.',
    'Score each craft criterion as an integer from 0 to 100 (50 = competent, 80+ = ready to post as is, under 30 = broken):',
    ...CRAFT_CRITERIA.map((k) => `- ${k}: ${CRAFT_QUESTIONS[k]}`),
    `Then write notes: two sentences in ${languageName(language)}, the main strength and the one change that would most improve the edit.`,
    'Write the notes first and the scores last.',
  ].join('\n');
}

/** The dossier numbers the timeline only hints at. Counts and measures only, no ids. */
export function measurements(dossier: CandidateDossier): string {
  const lengths = dossier.shots.map((s) => s.end - s.start);
  const labelCount = (label: string) =>
    dossier.shots.filter((s) => (s.quality.labels as string[]).includes(label)).length;
  const issues = ['shaky', 'dark', 'soft', 'blown-out']
    .map((l) => [l, labelCount(l)] as const)
    .filter(([, n]) => n > 0)
    .map(([l, n]) => `${n} ${l}`);
  const { audio, contributors } = dossier;
  return [
    'Measurements:',
    `- ${dossier.shots.length} shots; mean ${(dossier.durationS / dossier.shots.length).toFixed(1)} s, ` +
      `shortest ${Math.min(...lengths).toFixed(1)} s, longest ${Math.max(...lengths).toFixed(1)} s`,
    `- ${contributors.distinctClips} distinct fan clips from ${contributors.distinctSubmissions} submissions; ` +
      `${dossier.shots.filter((s) => s.kind === 'generated').length} generated transitions`,
    `- cuts on the beat: ${Math.round(audio.cutsOnBeat * 100)}%` +
      (audio.tempoBpm ? `; tempo ${Math.round(audio.tempoBpm)} BPM` : ''),
    `- loudness ${audio.lufs.toFixed(1)} LUFS; clipping on ${(audio.clippingRatio * 100).toFixed(1)}% of samples`,
    `- picture issues by shot: ${issues.length ? issues.join(', ') : 'none flagged'}`,
  ].join('\n');
}

export interface EditorRunInput {
  client: RoleClient;
  analysis: CandidateAnalysis;
  language: string;
  timeline?: string;
  maxTokens?: number;
  timeoutMs?: number;
}

export interface EditorRunResult {
  review: EditorReview;
  craftScore: number;
  repaired: boolean;
  calls: LlmResult[];
  meta: ReturnType<typeof summarizeCalls>;
}

export async function runEditorPass(input: EditorRunInput): Promise<EditorRunResult> {
  const { dossier } = input.analysis;
  const timeline = input.timeline ?? renderTimeline(input.analysis, { label: 'A' });
  try {
    const out = await completeStructured<EditorReview>(
      input.client,
      {
        system: renderEditorSystem(input.language),
        content: [
          {
            type: 'text',
            text: [
              timeline,
              '',
              measurements(dossier),
              '',
              boundsLine(dossier.durationS, dossier.shots.length),
            ].join('\n'),
          },
        ],
        maxTokens: input.maxTokens ?? EDITOR_DEFAULTS.maxTokens,
        timeoutMs: input.timeoutMs ?? EDITOR_DEFAULTS.timeoutMs,
      },
      { name: SCHEMA_NAMES.editorReview, schema: EditorReviewSchema },
    );
    return {
      review: out.value,
      craftScore: craftScore(out.value),
      repaired: out.repaired,
      calls: out.calls,
      meta: summarizeCalls(out.calls),
    };
  } catch (error) {
    return classifyAgentError('editor', error);
  }
}
