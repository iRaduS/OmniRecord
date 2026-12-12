import { z } from 'zod';

/** Persona-side FEO criteria (docs/SWARM.md §5). */
export const CRITERIA = [
  'hook',
  'energy',
  'emotion',
  'artist',
  'crowd',
  'sound',
  'visual',
  'shareable',
] as const;
export type Criterion = (typeof CRITERIA)[number];

const score = z.int().min(0).max(100);

const criteriaShape = Object.fromEntries(CRITERIA.map((c) => [c, score])) as Record<
  Criterion,
  typeof score
>;

/**
 * A persona agent's reaction to one candidate. Field order matters for the prompt:
 * notice and react first, score last.
 */
export const VerdictSchema = z.object({
  firstImpression: z.string().min(1),
  moments: z.array(z.object({ t: z.number().nonnegative(), feeling: z.string().min(1) })).max(6),
  watchedUntilS: z.number().nonnegative(),
  scrollReason: z.string(),
  favoriteShot: z.int().min(1),
  leastFavoriteShot: z.int().min(1),
  criteria: z.object(criteriaShape),
  wouldShare: score,
  wouldComment: score,
  comment: z.string().max(240),
  why: z.string().min(1),
  overall: score,
});
export type Verdict = z.infer<typeof VerdictSchema>;

const weight = z.number().min(0).max(1);
const sumsToOne = (values: number[]) => Math.abs(values.reduce((a, b) => a + b, 0) - 1) < 1e-6;

export const DEFAULT_CRITERIA_WEIGHTS: Record<Criterion, number> = {
  hook: 0.2,
  energy: 0.15,
  emotion: 0.15,
  artist: 0.1,
  crowd: 0.1,
  sound: 0.1,
  visual: 0.1,
  shareable: 0.1,
};

export const DEFAULT_FEO_WEIGHTS = { absolute: 0.5, relative: 0.3, craft: 0.2 } as const;

/** Per-event swarm configuration (events.swarm_config, docs/SWARM.md §7). */
export const SwarmConfigSchema = z.object({
  personaCount: z.int().min(1).max(12).default(5),
  topK: z.int().min(1).max(10).default(3),
  repeats: z.int().min(1).max(3).default(1),
  criteriaWeights: z
    .object(
      Object.fromEntries(CRITERIA.map((c) => [c, weight])) as Record<Criterion, typeof weight>,
    )
    .refine((w) => sumsToOne(Object.values(w)), 'criteria weights must sum to 1')
    .default(DEFAULT_CRITERIA_WEIGHTS),
  feoWeights: z
    .object({ absolute: weight, relative: weight, craft: weight })
    .refine((w) => sumsToOne(Object.values(w)), 'FEO weights must sum to 1')
    .default({ ...DEFAULT_FEO_WEIGHTS }),
  quorum: z.number().min(0.5).max(1).default(0.8),
  allowFallbackPersonas: z.boolean().default(true),
  roles: z
    .object({
      vision: z.string().optional(),
      editor: z.string().optional(),
      persona: z.string().optional(),
    })
    .default({}),
  maxLlmCalls: z.int().min(1).max(5000).default(400),
  language: z.string().min(2).default('en'),
});
export type SwarmConfig = z.infer<typeof SwarmConfigSchema>;

export const DEFAULT_SWARM_CONFIG: SwarmConfig = SwarmConfigSchema.parse({});
