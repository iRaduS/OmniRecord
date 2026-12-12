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

// ---------------------------------------------------------------------------------------------
// Stage A: the analyzer's dossier for one candidate (candidate.analyze → analysis/dossier.json).
// The analyzer validates against the exported JSON Schema; the swarm-worker parses it with zod.
// ---------------------------------------------------------------------------------------------

const unit = z.number().min(0).max(1);

/** Notable picture traits per shot. Only what stands out: an unremarkable shot has no labels. */
export const SHOT_QUALITY_LABELS = [
  'sharp',
  'soft',
  'steady',
  'shaky',
  'dark',
  'well-lit',
  'blown-out',
] as const;
export type ShotQualityLabel = (typeof SHOT_QUALITY_LABELS)[number];

export const DossierShotSchema = z.object({
  /** 1-based, in playback order, no gaps. */
  n: z.int().min(1),
  start: z.number().nonnegative(),
  end: z.number().positive(),
  /** The fan clip from the EDL (null for detected cuts without an EDL). Never shown to an LLM. */
  clipId: z.uuid().nullable(),
  kind: z.enum(['fan', 'generated']),
  quality: z.object({
    /** Relative to the rest of this video (0 = softest shot, 1 = sharpest). */
    sharpness: unit,
    exposure: unit,
    blownHighlights: unit,
    shake: unit,
    vertical: z.boolean(),
    labels: z.array(z.enum(SHOT_QUALITY_LABELS)),
  }),
  /** Keyframes, relative to the analysis prefix: "frames/7-1.jpg". 1–4 per shot. */
  frames: z.array(z.string().min(1)).max(4),
});
export type DossierShot = z.infer<typeof DossierShotSchema>;

export const CandidateDossierSchema = z
  .object({
    durationS: z.number().positive(),
    width: z.int().positive(),
    height: z.int().positive(),
    fps: z.number().positive(),
    shots: z.array(DossierShotSchema).min(1),
    audio: z.object({
      /** Integrated loudness of the whole video. */
      lufs: z.number(),
      /** Share of samples at or above full scale. */
      clippingRatio: unit,
      /** Loudness per 0.5 s window, scaled so the loudest window of this video is 1. */
      energyHalfSec: z.array(unit),
      tempoBpm: z.number().positive().nullable(),
      beatsS: z.array(z.number().nonnegative()),
      /** Sudden energy rises (drops, choruses kicking in). */
      rises: z.array(z.object({ t: z.number().nonnegative(), strength: unit })),
      /** Share of cuts that land within 0.1 s of a beat. */
      cutsOnBeat: unit,
    }),
    contributors: z.object({
      distinctClips: z.int().nonnegative(),
      distinctSubmissions: z.int().nonnegative(),
    }),
  })
  .superRefine((dossier, ctx) => {
    dossier.shots.forEach((shot, i) => {
      if (shot.n !== i + 1) {
        ctx.addIssue({
          code: 'custom',
          path: ['shots', i, 'n'],
          message: `expected shot ${i + 1}`,
        });
      }
      if (shot.end <= shot.start) {
        ctx.addIssue({ code: 'custom', path: ['shots', i, 'end'], message: 'end must be > start' });
      }
    });
  });
export type CandidateDossier = z.infer<typeof CandidateDossierSchema>;

// ---------------------------------------------------------------------------------------------
// Stage B: what the vision model saw in one shot (swarm.perceive).
// ---------------------------------------------------------------------------------------------

export const ShotPerceptionSchema = z.object({
  n: z.int().min(1),
  whatHappens: z.string().min(1),
  view: z.string(),
  performerVisible: z.boolean(),
  crowdVisible: z.boolean(),
  moment: z.string(),
  obstruction: z.string(),
  onScreenText: z.string(),
  visualEnergy: z.int().min(0).max(10),
});
export type ShotPerception = z.infer<typeof ShotPerceptionSchema>;

// ---------------------------------------------------------------------------------------------
// Stage C: the editor pass (swarm.editor). Personas never see it.
// ---------------------------------------------------------------------------------------------

export const CRAFT_CRITERIA = [
  'hook',
  'pacing',
  'variety',
  'musicSync',
  'picture',
  'sound',
  'arc',
  'artistVisibility',
] as const;
export type CraftCriterion = (typeof CRAFT_CRITERIA)[number];

/** Notes first, scores last, for the same reason as the verdict's field order. */
export const EditorReviewSchema = z.object({
  notes: z.string().min(1).max(400),
  craft: z.object(
    Object.fromEntries(CRAFT_CRITERIA.map((c) => [c, score])) as Record<
      CraftCriterion,
      typeof score
    >,
  ),
});
export type EditorReview = z.infer<typeof EditorReviewSchema>;

// ---------------------------------------------------------------------------------------------
// Stage E: aggregation output, one per candidate (candidate_scores, docs/SWARM.md §6).
// Same field names and types as the admin Results screen (apps/admin/src/api/schemas.ts),
// which adds the candidate's id, letter, status, duration, poster, editor note and credits.
// ---------------------------------------------------------------------------------------------

export const EvaluationStatusSchema = z.enum(['queued', 'running', 'done', 'failed']);
export type EvaluationStatus = z.infer<typeof EvaluationStatusSchema>;

const points = z.number().min(0).max(100);
const criteriaPoints = z.object(
  Object.fromEntries(CRITERIA.map((c) => [c, points])) as Record<Criterion, typeof points>,
);

/** One persona's reading of one candidate, averaged over its valid repeats. */
export const PersonaScoreSchema = z.object({
  personaKey: z.string().min(1),
  status: EvaluationStatusSchema,
  anomaly: z.boolean(),
  error: z.string().nullable(),
  personaScore: points.nullable(),
  taste: points.nullable(),
  watch: points.nullable(),
  share: points.nullable(),
  /** One entry per valid repeat. */
  watchedUntilS: z.array(z.number().nonnegative()),
  comment: z.string().nullable(),
  why: z.string().nullable(),
  criteria: criteriaPoints.nullable(),
});
export type PersonaScore = z.infer<typeof PersonaScoreSchema>;

export const CandidateScoreSchema = z.object({
  candidateId: z.string().min(1),
  rank: z.int().min(1),
  /** Null when no persona produced a valid verdict for this candidate. */
  feo: z.int().min(0).max(100).nullable(),
  absolute: points.nullable(),
  relative: points.nullable(),
  /** Null when the editor pass failed; FEO then renormalizes over absolute and relative. */
  craft: points.nullable(),
  shareIntent: points.nullable(),
  criteria: criteriaPoints.nullable(),
  /** Weighted share of personas still watching at t = 0, 1, …, floor(duration) seconds. */
  retention: z.array(unit),
  hookRetention: unit.nullable(),
  halfLifeS: z.number().nonnegative().nullable(),
  disagreement: z.number().nonnegative().nullable(),
  polarizing: z.boolean(),
  topComments: z.array(z.object({ personaKey: z.string().min(1), comment: z.string() })),
  byPersona: z.array(PersonaScoreSchema),
});
export type CandidateScore = z.infer<typeof CandidateScoreSchema>;
