/**
 * Stage B (swarm.perceive, docs/SWARM.md §3): a vision model describes each shot from its
 * keyframes, a few shots per call, so every persona later "watches" the same captions.
 */
import { ShotPerceptionSchema, type DossierShot, type ShotPerception } from '@omnirecord/contracts';
import { z } from 'zod';
import { classifyAgentError } from '../agents/errors';
import type { RoleClient } from '../llm/registry';
import { SCHEMA_NAMES } from '../llm/schema-names';
import { completeStructured } from '../llm/structured';
import type { LlmContent, LlmResult } from '../llm/types';
import { languageName } from '../personas/prompt';
import { clock } from './timeline';

export const SHOTS_PER_CALL = 4;
export const FRAMES_PER_SHOT = 2;
export const PERCEPTION_DEFAULTS = { maxTokens: 1600, timeoutMs: 120_000 } as const;

export const PerceptionReplySchema = z.object({ shots: z.array(ShotPerceptionSchema) });
export type PerceptionReply = z.infer<typeof PerceptionReplySchema>;

export type Image = Extract<LlmContent, { type: 'image' }>;

/** Shots in playback order, a few per call. */
export function perceptionBatches<T>(shots: readonly T[], size = SHOTS_PER_CALL): T[][] {
  const out: T[][] = [];
  for (let i = 0; i < shots.length; i += size) out.push(shots.slice(i, i + size));
  return out;
}

export function renderVisionSystem(language: string): string {
  return [
    'You describe shots of a fan-filmed concert video for people who cannot see it.',
    'Each shot comes as a heading ("SHOT 7, 0:12–0:14") followed by 1–2 frames from it, in order.',
    'For every shot, answer with one entry, using the shot number from its heading:',
    '- whatHappens: one plain sentence about what the shot shows (the action, not the camera).',
    '- view: where the camera is ("front row, centre", "back of the floor", "side of the stage").',
    '- performerVisible / crowdVisible: whether the artist on stage, or the audience, can be seen.',
    '- moment: one or two words ("intro", "drop", "singalong", "pyro", "crowd surf", "between songs").',
    '- obstruction: what blocks the view ("phone screens in the lower third"), or "none".',
    '- onScreenText: large text burned into the picture (a caption, a logo), or "none".',
    '- visualEnergy: 0–10, how intense the picture feels (10: pyro, jumping crowd, strobes).',
    'Never name or identify anyone in the audience. Call the performer "the artist".',
    'Do not copy usernames, handles, links or phone numbers from the picture: write "a handle".',
    `Write in ${languageName(language)}. Answer only with the JSON object.`,
  ].join('\n');
}

/** The user turn: each shot's heading, then its frames. */
export function renderVisionContent(
  batch: readonly DossierShot[],
  frames: ReadonlyMap<string, Image>,
  withImages: boolean,
): LlmContent[] {
  const content: LlmContent[] = [];
  for (const shot of batch) {
    const length = (shot.end - shot.start).toFixed(1);
    const kind = shot.kind === 'generated' ? '; a generated transition, not real footage' : '';
    content.push({
      type: 'text',
      text: `SHOT ${shot.n}, ${clock(shot.start)}–${clock(shot.end)} (${length} s${kind})`,
    });
    if (!withImages) continue;
    for (const f of shot.frames.slice(0, FRAMES_PER_SHOT)) {
      const image = frames.get(f);
      if (image) content.push(image);
    }
  }
  return content;
}

export interface PerceiveBatchResult {
  perception: ShotPerception[];
  calls: LlmResult[];
}

/** One call for a batch of shots. Answers for shots outside the batch are dropped. */
export async function perceiveBatch(input: {
  client: RoleClient;
  batch: readonly DossierShot[];
  frames: ReadonlyMap<string, Image>;
  language: string;
}): Promise<PerceiveBatchResult> {
  const wanted = new Set(input.batch.map((s) => s.n));
  try {
    const out = await completeStructured<PerceptionReply>(
      input.client,
      {
        system: renderVisionSystem(input.language),
        content: renderVisionContent(
          input.batch,
          input.frames,
          input.client.provider.capabilities.images,
        ),
        maxTokens: PERCEPTION_DEFAULTS.maxTokens,
        timeoutMs: PERCEPTION_DEFAULTS.timeoutMs,
      },
      { name: SCHEMA_NAMES.perception, schema: PerceptionReplySchema },
    );
    const seen = new Set<number>();
    const perception = out.value.shots.filter((p) => {
      if (!wanted.has(p.n) || seen.has(p.n)) return false;
      seen.add(p.n);
      return true;
    });
    return { perception, calls: out.calls };
  } catch (error) {
    return classifyAgentError(`vision shots ${[...wanted].join(',')}`, error);
  }
}
