/**
 * Response schemas for the staff endpoints in docs/API.md.
 *
 * packages/contracts has the request and payload schemas (verdicts, persona cards, fan-base facts,
 * swarm config, jobs) and we reuse them. The staff *response* shapes are not in contracts yet, so they
 * live here until the API implements them; moving them into packages/contracts is a contract change
 * and needs the owner's OK (CLAUDE.md).
 */
import {
  ApiErrorSchema,
  CRITERIA,
  FanbaseFactsSchema,
  JobTypeSchema,
  PersonaCardSchema,
  type Criterion,
} from '@omnirecord/contracts';
import { z } from 'zod';

export { ApiErrorSchema };

export const EventStatus = z.enum([
  'draft',
  'collecting',
  'rendering',
  'scoring',
  'review',
  'completed',
  'failed',
]);
export const PersonaStatus = z.enum(['pending', 'ready', 'fallback', 'failed']);
export const LinkStatus = z.enum(['active', 'paused', 'revoked']);
export const MediaStatus = z.enum(['pending_upload', 'uploaded', 'probing', 'ready', 'rejected']);
export const RenderStatus = z.enum([
  'queued',
  'submitted',
  'running',
  'completed',
  'failed',
  'cancelled',
]);
export const CandidateStatus = z.enum([
  'expected',
  'received',
  'analyzing',
  'perceiving',
  'scoring',
  'scored',
  'failed',
]);
export const EvaluationStatus = z.enum(['queued', 'running', 'done', 'failed']);
export const JobStatus = z.enum(['queued', 'running', 'done', 'failed']);
export const Role = z.enum(['owner', 'admin', 'member']);

const iso = z.string().min(1);
const score = z.number().min(0).max(100);
const criteriaShape = z.object(
  Object.fromEntries(CRITERIA.map((c) => [c, score])) as Record<Criterion, typeof score>,
);

export const MeSchema = z.object({
  user: z.object({ id: z.string(), email: z.string(), displayName: z.string() }),
  memberships: z.array(z.object({ orgId: z.string(), orgName: z.string(), role: Role })),
});
export type Me = z.infer<typeof MeSchema>;

export const EventSummarySchema = z.object({
  id: z.string(),
  artist: z.object({ id: z.string(), name: z.string() }),
  title: z.string(),
  venue: z.string(),
  city: z.string(),
  startsAt: iso,
  status: EventStatus,
  personaStatus: PersonaStatus,
  counts: z.object({
    clips: z.number().int(),
    readyClips: z.number().int(),
    excludedClips: z.number().int(),
    submissions: z.number().int(),
    contributors: z.number().int(),
  }),
  track: z
    .object({ filename: z.string(), status: MediaStatus, durationS: z.number().nullable() })
    .nullable(),
  link: z.object({ id: z.string(), status: LinkStatus }).nullable(),
  latestRender: z.object({ id: z.string(), status: RenderStatus }).nullable(),
  selectedCandidateId: z.string().nullable(),
  /** A still from the event, presigned; shown on the events list and the event header. */
  coverUrl: z.string().nullable().optional(),
});
export type EventSummary = z.infer<typeof EventSummarySchema>;

export const EventDetailSchema = EventSummarySchema.extend({
  rules: z.object({ minReadyClips: z.number().int() }),
  swarmConfig: z.object({
    topK: z.number().int(),
    quorum: z.number(),
    maxLlmCalls: z.number().int(),
    repeats: z.number().int(),
    feoWeights: z.object({ absolute: z.number(), relative: z.number(), craft: z.number() }),
  }),
});
export type EventDetail = z.infer<typeof EventDetailSchema>;

export const EventListSchema = z.object({ items: z.array(EventSummarySchema) });

export const UploadLinkSchema = z.object({
  id: z.string(),
  url: z.string(),
  status: LinkStatus,
  opensAt: iso.nullable(),
  closesAt: iso.nullable(),
  maxSubmissions: z.number().int().nullable(),
  submissions: z.number().int(),
  createdAt: iso,
});
export type UploadLink = z.infer<typeof UploadLinkSchema>;
export const UploadLinkListSchema = z.object({ items: z.array(UploadLinkSchema) });

export const ClipSchema = z.object({
  id: z.string(),
  index: z.number().int(),
  filename: z.string(),
  durationS: z.number().nullable(),
  status: MediaStatus,
  rejectReason: z.string().nullable(),
  excluded: z.boolean(),
  contributorInitials: z.array(z.string()),
  thumbUrl: z.string().nullable(),
  createdAt: iso,
});
export type Clip = z.infer<typeof ClipSchema>;
export const ClipPageSchema = z.object({
  items: z.array(ClipSchema),
  total: z.number().int(),
  nextCursor: z.string().nullable(),
});

export const ClipMediaSchema = z.object({
  url: z.string(),
  thumbUrl: z.string().nullable(),
  expiresAt: iso,
});

export const PersonaSchema = PersonaCardSchema.extend({ id: z.string(), enabled: z.boolean() });
export type Persona = z.infer<typeof PersonaSchema>;
export const PersonasResponseSchema = z.object({
  status: PersonaStatus,
  personas: z.array(PersonaSchema),
  facts: FanbaseFactsSchema.nullable(),
});
export type PersonasResponse = z.infer<typeof PersonasResponseSchema>;

export const StepKey = z.enum(['snapshot', 'omnimix', 'analyze', 'perceive', 'swarm', 'score']);
export const RenderProgressSchema = z.object({
  id: z.string(),
  eventId: z.string(),
  status: RenderStatus,
  createdAt: iso,
  completedAt: iso.nullable(),
  error: z.object({ code: z.string(), message: z.string() }).nullable(),
  steps: z.array(
    z.object({
      key: StepKey,
      status: z.enum(['pending', 'active', 'done', 'failed']),
      startedAt: iso.nullable(),
      finishedAt: iso.nullable(),
      detail: z.string().nullable(),
      error: z.string().nullable(),
    }),
  ),
  candidates: z.array(
    z.object({
      id: z.string(),
      letter: z.string(),
      status: CandidateStatus,
      durationS: z.number().nullable(),
    }),
  ),
  personas: z.array(z.object({ key: z.string(), name: z.string(), weight: z.number() })),
  swarm: z.object({
    total: z.number().int(),
    done: z.number().int(),
    failed: z.number().int(),
    running: z.number().int(),
    quorum: z.number(),
    llmCalls: z.object({ used: z.number().int(), max: z.number().int() }),
    budgetReached: z.boolean(),
    cells: z.array(
      z.object({
        personaKey: z.string(),
        candidateId: z.string(),
        repeats: z.array(
          z.object({
            status: EvaluationStatus,
            personaScore: z.number().nullable(),
            anomaly: z.boolean(),
            error: z.string().nullable(),
          }),
        ),
      }),
    ),
    latest: z.array(
      z.object({
        id: z.string(),
        personaKey: z.string(),
        candidateId: z.string(),
        comment: z.string(),
        why: z.string(),
        watchedUntilS: z.number(),
        personaScore: z.number(),
        anomaly: z.boolean(),
        at: iso,
      }),
    ),
  }),
});
export type RenderProgress = z.infer<typeof RenderProgressSchema>;
export const RenderListSchema = z.object({
  items: z.array(
    z.object({ id: z.string(), status: RenderStatus, createdAt: iso, completedAt: iso.nullable() }),
  ),
});

export const PersonaVerdictSchema = z.object({
  personaKey: z.string(),
  status: EvaluationStatus,
  anomaly: z.boolean(),
  error: z.string().nullable(),
  personaScore: z.number().nullable(),
  taste: z.number().nullable(),
  watch: z.number().nullable(),
  share: z.number().nullable(),
  watchedUntilS: z.array(z.number()),
  comment: z.string().nullable(),
  why: z.string().nullable(),
  criteria: criteriaShape.nullable(),
});
export type PersonaVerdict = z.infer<typeof PersonaVerdictSchema>;

export const CandidateScoreSchema = z.object({
  id: z.string(),
  letter: z.string(),
  rank: z.number().int(),
  status: CandidateStatus,
  durationS: z.number(),
  posterUrl: z.string().nullable(),
  feo: z.number().int().nullable(),
  absolute: z.number().nullable(),
  relative: z.number().nullable(),
  craft: z.number().nullable(),
  shareIntent: z.number().nullable(),
  criteria: criteriaShape.nullable(),
  retention: z.array(z.number()),
  hookRetention: z.number().nullable(),
  halfLifeS: z.number().nullable(),
  disagreement: z.number().nullable(),
  editorNote: z.string().nullable(),
  byPersona: z.array(PersonaVerdictSchema),
  credits: z.object({ fans: z.number().int(), clips: z.number().int() }),
});
export type CandidateScore = z.infer<typeof CandidateScoreSchema>;

export const CandidatesResponseSchema = z.object({
  renderId: z.string(),
  topK: z.number().int(),
  quorum: z.number(),
  verdicts: z.object({ total: z.number().int(), done: z.number().int(), failed: z.number().int() }),
  llmCalls: z.object({ used: z.number().int(), max: z.number().int() }),
  budgetReached: z.boolean(),
  personas: z.array(z.object({ key: z.string(), name: z.string(), weight: z.number() })),
  candidates: z.array(CandidateScoreSchema),
});
export type CandidatesResponse = z.infer<typeof CandidatesResponseSchema>;

export const CreditsSchema = z.object({
  candidateId: z.string(),
  clips: z.number().int(),
  fans: z.array(z.object({ name: z.string(), clipCount: z.number().int() })),
});

export const SelectionSchema = z.object({
  eventId: z.string(),
  candidateId: z.string(),
  selectedAt: iso,
});

export const JobSchema = z.object({
  id: z.string(),
  type: JobTypeSchema,
  status: JobStatus,
  attempts: z.number().int(),
  lastError: z.string().nullable(),
  refType: z.string(),
  refId: z.string(),
  createdAt: iso,
  finishedAt: iso.nullable(),
});
export type Job = z.infer<typeof JobSchema>;
export const JobListSchema = z.object({ items: z.array(JobSchema) });

export const CreatedRenderSchema = z.object({ renderId: z.string() });
export const AuthTokenSchema = z.object({ accessToken: z.string() });
