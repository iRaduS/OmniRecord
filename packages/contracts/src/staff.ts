import { z } from 'zod';
import { ArtistLinksInputSchema, ArtistLinksSchema } from './artist-links';
import { Uuid } from './common';
import { JobTypeSchema } from './jobs';
import { FanbaseFactsSchema, PersonaCardSchema } from './persona';
import { PresignedPutSchema } from './public';
import { CRITERIA, EvaluationStatusSchema, type Criterion } from './swarm';
import { ClipFileInputSchema, UPLOAD_LIMITS } from './upload';

/**
 * Staff endpoints (docs/API.md): request bodies and response shapes. The API validates bodies with
 * these schemas and the admin app validates every response with them, so both sides share one
 * definition. Ids are plain strings on the response side so the admin's demo fixtures (non-UUID ids)
 * pass the same schemas.
 */

// ---------- Statuses ----------

export const EventStatusSchema = z.enum([
  'draft',
  'collecting',
  'rendering',
  'scoring',
  'review',
  'completed',
  'failed',
]);
export type EventStatus = z.infer<typeof EventStatusSchema>;

/**
 * `events.persona_status`, plus `none` on the wire: nothing requested yet (ingestion starts from the
 * Personas tab, not when the event is created).
 */
export const PersonaStatusSchema = z.enum(['none', 'pending', 'ready', 'fallback', 'failed']);
export type PersonaStatus = z.infer<typeof PersonaStatusSchema>;
export const LinkStatusSchema = z.enum(['active', 'paused', 'revoked']);
export const MediaStatusSchema = z.enum([
  'pending_upload',
  'uploaded',
  'probing',
  'ready',
  'rejected',
]);
export const RenderStatusSchema = z.enum([
  'queued',
  'submitted',
  'running',
  'completed',
  'failed',
  'cancelled',
]);
export const CandidateStatusSchema = z.enum([
  'expected',
  'received',
  'analyzing',
  'perceiving',
  'scoring',
  'scored',
  'failed',
]);
export const JobStatusSchema = z.enum(['queued', 'running', 'done', 'failed']);
export const OrgRoleSchema = z.enum(['owner', 'admin', 'member']);
export type OrgRole = z.infer<typeof OrgRoleSchema>;
export const IngestionStatusSchema = z.enum([
  'queued',
  'requested',
  'running',
  'completed',
  'failed',
]);

const iso = z.string().min(1);
const score = z.number().min(0).max(100);
const criteriaShape = z.object(
  Object.fromEntries(CRITERIA.map((c) => [c, score])) as Record<Criterion, typeof score>,
);

// ---------- Auth ----------

const password = z.string().min(8, 'Passwords have at least 8 characters.').max(256);
const email = z
  .email()
  .max(254)
  .transform((e) => e.trim().toLowerCase());

export const LoginBodySchema = z.object({ email, password: z.string().min(1).max(256) });
export type LoginBody = z.infer<typeof LoginBodySchema>;
/** Invite links carry 32 random bytes, base64url (43 characters). */
export const InviteTokenSchema = z
  .string()
  .regex(/^[A-Za-z0-9_-]{32,64}$/, 'This invite link is not valid.');
export const SignupBodySchema = z.object({
  email,
  password,
  displayName: z.string().trim().min(1).max(120),
  /** From an invite link: joins that org, and works even while open sign-up is off. */
  inviteToken: InviteTokenSchema.optional(),
});
export type SignupBody = z.infer<typeof SignupBodySchema>;
export const AuthOptionsSchema = z.object({ signupOpen: z.boolean() });
export type AuthOptions = z.infer<typeof AuthOptionsSchema>;
export const AuthTokenSchema = z.object({ accessToken: z.string() });

export const MeSchema = z.object({
  user: z.object({ id: z.string(), email: z.string(), displayName: z.string() }),
  memberships: z.array(z.object({ orgId: z.string(), orgName: z.string(), role: OrgRoleSchema })),
});
export type Me = z.infer<typeof MeSchema>;

// ---------- Orgs and members ----------

export const CreateOrgBodySchema = z.object({
  name: z.string().trim().min(1).max(120),
  kind: z.enum(['label', 'organizer', 'artist_team']).default('organizer'),
});
export const OrgSchema = z.object({
  id: z.string(),
  name: z.string(),
  slug: z.string(),
  kind: z.enum(['label', 'organizer', 'artist_team']),
  role: OrgRoleSchema,
});
export const OrgListSchema = z.object({ items: z.array(OrgSchema) });
export const MemberSchema = z.object({
  userId: z.string(),
  email: z.string(),
  displayName: z.string(),
  role: OrgRoleSchema,
  joinedAt: iso,
});
export const MemberListSchema = z.object({ items: z.array(MemberSchema) });
export const AddMemberBodySchema = z.object({ email, role: OrgRoleSchema.default('member') });
export const PatchMemberBodySchema = z.object({ role: OrgRoleSchema });
export type Member = z.infer<typeof MemberSchema>;

// ---------- Invitations ----------

export const InvitationStatusSchema = z.enum(['pending', 'accepted', 'revoked', 'expired']);
export type InvitationStatus = z.infer<typeof InvitationStatusSchema>;
/** A pending invite as admins see it; `url` is the link to send. */
export const InvitationSchema = z.object({
  id: z.string(),
  email: z.string(),
  role: OrgRoleSchema,
  invitedBy: z.string().nullable(),
  createdAt: iso,
  expiresAt: iso,
  url: z.string(),
});
export type Invitation = z.infer<typeof InvitationSchema>;
export const InvitationListSchema = z.object({ items: z.array(InvitationSchema) });
export const CreateInvitationBodySchema = z.object({
  email,
  role: OrgRoleSchema.default('member'),
});
export type CreateInvitationBody = z.input<typeof CreateInvitationBodySchema>;
/** Someone with an account is added straight away; anyone else gets an invite link. */
export const CreateInvitationResultSchema = z.discriminatedUnion('status', [
  z.object({ status: z.literal('added'), member: MemberSchema }),
  z.object({ status: z.literal('invited'), invitation: InvitationSchema }),
]);
export type CreateInvitationResult = z.infer<typeof CreateInvitationResultSchema>;
/** `GET /invitations/:token`: what the person holding the link sees before joining. */
export const InvitePreviewSchema = z.object({
  orgId: z.string(),
  orgName: z.string(),
  email: z.string(),
  role: OrgRoleSchema,
  invitedBy: z.string().nullable(),
  status: InvitationStatusSchema,
  expiresAt: iso,
  /** Whether to offer sign-in (an account with this email exists) or sign-up. */
  accountExists: z.boolean(),
});
export type InvitePreview = z.infer<typeof InvitePreviewSchema>;
export const AcceptInviteResultSchema = z.object({
  orgId: z.string(),
  orgName: z.string(),
  role: OrgRoleSchema,
});

// ---------- Artists ----------

export const ArtistSchema = z.object({
  id: z.string(),
  name: z.string(),
  links: ArtistLinksSchema,
});
export type Artist = z.infer<typeof ArtistSchema>;
export const ArtistListSchema = z.object({ items: z.array(ArtistSchema) });
export const CreateArtistBodySchema = z.object({
  name: z.string().trim().min(1).max(120),
  links: ArtistLinksInputSchema.prefault({}),
});
export const PatchArtistBodySchema = z
  .object({
    name: z.string().trim().min(1).max(120).optional(),
    links: ArtistLinksInputSchema.optional(),
  })
  .refine((b) => b.name !== undefined || b.links !== undefined, 'nothing to change');
export type PatchArtistBody = z.input<typeof PatchArtistBodySchema>;

// ---------- Events ----------

/** One of the event's songs (OmniMix mixes up to `TRACK_UPLOAD_LIMITS.maxTracks`). */
export const TrackSchema = z.object({
  id: z.string(),
  filename: z.string(),
  status: MediaStatusSchema,
  durationS: z.number().nullable(),
  rejectReason: z.string().nullable(),
});
export type Track = z.infer<typeof TrackSchema>;

export const EventSummarySchema = z.object({
  id: z.string(),
  artist: z.object({ id: z.string(), name: z.string() }),
  title: z.string(),
  venue: z.string(),
  city: z.string(),
  startsAt: iso,
  status: EventStatusSchema,
  personaStatus: PersonaStatusSchema,
  counts: z.object({
    clips: z.number().int(),
    readyClips: z.number().int(),
    excludedClips: z.number().int(),
    submissions: z.number().int(),
    contributors: z.number().int(),
  }),
  /** Oldest first; OmniMix picks the order in the mix. */
  tracks: z.array(TrackSchema),
  link: z.object({ id: z.string(), status: LinkStatusSchema }).nullable(),
  latestRender: z.object({ id: z.string(), status: RenderStatusSchema }).nullable(),
  selectedCandidateId: z.string().nullable(),
  /** A still from the event, presigned; shown on the events list and the event header. */
  coverUrl: z.string().nullable().optional(),
});
export type EventSummary = z.infer<typeof EventSummarySchema>;

export const EventDetailSchema = EventSummarySchema.extend({
  artist: ArtistSchema,
  rules: z.object({ minReadyClips: z.number().int() }),
  swarmConfig: z.object({
    topK: z.number().int(),
    quorum: z.number(),
    maxLlmCalls: z.number().int(),
    repeats: z.number().int(),
    feoWeights: z.object({ absolute: z.number(), relative: z.number(), craft: z.number() }),
    personaCount: z.number().int().optional(),
    language: z.string().optional(),
  }),
});
export type EventDetail = z.infer<typeof EventDetailSchema>;

export const EventListSchema = z.object({ items: z.array(EventSummarySchema) });

const eventDetails = {
  title: z.string().trim().min(1).max(160),
  venue: z.string().trim().min(1).max(160),
  city: z.string().trim().min(1).max(120),
  startsAt: z.iso.datetime({ offset: true }),
};

/** Create an event with a new artist (name + links) or an existing one (`artistId`). */
export const CreateEventBodySchema = z
  .object({
    ...eventDetails,
    artistId: Uuid.optional(),
    artist: CreateArtistBodySchema.optional(),
  })
  .refine((b) => (b.artistId ? !b.artist : !!b.artist), {
    message: 'give either artistId or artist',
    path: ['artist'],
  });
export type CreateEventBody = z.input<typeof CreateEventBodySchema>;

export const PatchEventBodySchema = z.object({
  title: eventDetails.title.optional(),
  venue: eventDetails.venue.optional(),
  city: eventDetails.city.optional(),
  startsAt: eventDetails.startsAt.optional(),
  swarmConfig: z
    .object({
      personaCount: z.int().min(1).max(12),
      language: z.string().min(2).max(16),
      topK: z.int().min(1).max(10),
      repeats: z.int().min(1).max(3),
      quorum: z.number().min(0.5).max(1),
      maxLlmCalls: z.int().min(1).max(5000),
      allowFallbackPersonas: z.boolean(),
    })
    .partial()
    .optional(),
});

// ---------- Track upload ----------

export const TRACK_UPLOAD_LIMITS = {
  maxBytes: 200 * 1024 * 1024,
  /** Songs per event: every one plays in every candidate (about 45 s each in 3 minutes). */
  maxTracks: 4,
  allowedMimeTypes: UPLOAD_LIMITS.allowedTrackMimeTypes,
} as const;

export const StartTrackUploadBodySchema = z.object({
  filename: z.string().trim().min(1).max(255),
  mime: z.enum(UPLOAD_LIMITS.allowedTrackMimeTypes),
  sizeBytes: z.int().positive().max(TRACK_UPLOAD_LIMITS.maxBytes),
});
export type StartTrackUploadBody = z.infer<typeof StartTrackUploadBodySchema>;
export const TrackUploadSchema = z.object({
  trackId: z.string(),
  putUrl: z.string(),
  headers: z.record(z.string(), z.string()),
});

// ---------- Upload links ----------

export const UploadLinkSchema = z.object({
  id: z.string(),
  url: z.string(),
  status: LinkStatusSchema,
  opensAt: iso.nullable(),
  closesAt: iso.nullable(),
  maxSubmissions: z.number().int().nullable(),
  submissions: z.number().int(),
  createdAt: iso,
});
export type UploadLink = z.infer<typeof UploadLinkSchema>;
export const UploadLinkListSchema = z.object({ items: z.array(UploadLinkSchema) });
export const CreateLinkBodySchema = z
  .object({
    opensAt: z.iso.datetime({ offset: true }).nullable(),
    closesAt: z.iso.datetime({ offset: true }).nullable(),
    maxSubmissions: z.int().min(1).max(100_000).nullable(),
  })
  .partial()
  .refine((b) => !b.opensAt || !b.closesAt || b.opensAt < b.closesAt, {
    message: 'the link must open before it closes',
    path: ['closesAt'],
  });
export const LinkActionBodySchema = z.object({ action: z.enum(['pause', 'resume', 'revoke']) });

// ---------- Clips ----------

/** `fan`: sent through the upload link. `organizer`: added by an org member from the dashboard. */
export const SubmissionSourceSchema = z.enum(['fan', 'organizer']);
export type SubmissionSource = z.infer<typeof SubmissionSourceSchema>;

export const ClipSchema = z.object({
  id: z.string(),
  index: z.number().int(),
  filename: z.string(),
  durationS: z.number().nullable(),
  status: MediaStatusSchema,
  rejectReason: z.string().nullable(),
  excluded: z.boolean(),
  /** Fan clips only; an organizer's clip has no contributors. */
  contributorInitials: z.array(z.string()),
  thumbUrl: z.string().nullable(),
  createdAt: iso,
  source: SubmissionSourceSchema.default('fan'),
  /** The member who added an organizer clip (display name); null for fan clips. */
  addedBy: z.string().nullable().default(null),
});
export type Clip = z.infer<typeof ClipSchema>;
export const ClipPageSchema = z.object({
  items: z.array(ClipSchema),
  total: z.number().int(),
  nextCursor: z.string().nullable(),
});
export const ClipListQuerySchema = z.object({
  status: MediaStatusSchema.optional(),
  excluded: z.enum(['true', 'false']).optional(),
  cursor: z.string().max(64).optional(),
  limit: z.coerce.number().int().min(1).max(500).default(200),
});
export const ClipMediaSchema = z.object({
  url: z.string(),
  thumbUrl: z.string().nullable(),
  expiresAt: iso,
});
export const ExcludeClipBodySchema = z.object({ excluded: z.boolean() });

/**
 * Clips an org member adds from the dashboard (`POST /orgs/:orgId/events/:eventId/submissions`): the
 * fan flow without link, consent or contributors. Same file rules; more files at once.
 */
export const AddClipsBodySchema = z.object({
  files: z.array(ClipFileInputSchema).min(1).max(UPLOAD_LIMITS.maxClipsPerOrganizerUpload),
});
export type AddClipsBody = z.infer<typeof AddClipsBodySchema>;
/** The organizer's submission and one presigned PUT per file, in the order the files were sent. */
export const AddedClipsSchema = z.object({
  submissionId: z.string(),
  uploads: z.array(PresignedPutSchema),
});
export type AddedClips = z.infer<typeof AddedClipsSchema>;
/** `POST …/submissions/:submissionId/complete`; answers with `SubmissionStatusSchema`. */
export const CompleteAddedClipsBodySchema = z.object({
  uploadedClipIds: z.array(Uuid).max(UPLOAD_LIMITS.maxClipsPerOrganizerUpload),
});

// ---------- Personas ----------

export const PersonaSchema = PersonaCardSchema.extend({
  id: z.string(),
  enabled: z.boolean(),
  /**
   * The persona's share of the fan base, as ingestion found it (0–1). `weight` starts here and the
   * organizer may change it; this stays.
   */
  fanShare: z.number().min(0).max(1).optional(),
});
export type Persona = z.infer<typeof PersonaSchema>;
export const IngestionRequestSummarySchema = z.object({
  id: z.string(),
  status: IngestionStatusSchema,
  requestedAt: iso,
  completedAt: iso.nullable(),
  error: z.object({ code: z.string(), message: z.string() }).nullable(),
});
export type IngestionRequestSummary = z.infer<typeof IngestionRequestSummarySchema>;
export const PersonasResponseSchema = z.object({
  status: PersonaStatusSchema,
  personas: z.array(PersonaSchema),
  facts: FanbaseFactsSchema.nullable(),
  /** Where the active set came from; null while there is none. */
  source: z.enum(['ingestion', 'fallback', 'manual']).nullable().optional(),
  /** The latest ingestion request; null until someone starts one. */
  request: IngestionRequestSummarySchema.nullable().optional(),
});
export type PersonasResponse = z.infer<typeof PersonasResponseSchema>;
export const PatchPersonaBodySchema = z
  .object({ enabled: z.boolean(), weight: z.number().min(0).max(1) })
  .partial()
  .refine((b) => b.enabled !== undefined || b.weight !== undefined, 'nothing to change');

// ---------- Renders and results (served from M3 on) ----------

export const RenderStepKeySchema = z.enum([
  'snapshot',
  'omnimix',
  'analyze',
  'perceive',
  'swarm',
  'score',
]);
export const RenderProgressSchema = z.object({
  id: z.string(),
  eventId: z.string(),
  status: RenderStatusSchema,
  createdAt: iso,
  completedAt: iso.nullable(),
  error: z.object({ code: z.string(), message: z.string() }).nullable(),
  steps: z.array(
    z.object({
      key: RenderStepKeySchema,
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
      status: CandidateStatusSchema,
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
            status: EvaluationStatusSchema,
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
    z.object({
      id: z.string(),
      status: RenderStatusSchema,
      createdAt: iso,
      completedAt: iso.nullable(),
    }),
  ),
});
export const CreatedRenderSchema = z.object({ renderId: z.string() });

export const PersonaVerdictSchema = z.object({
  personaKey: z.string(),
  status: EvaluationStatusSchema,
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

/** One candidate on the results screen (from `candidate_scores` and its evaluations). */
export const CandidateResultSchema = z.object({
  id: z.string(),
  letter: z.string(),
  rank: z.number().int(),
  status: CandidateStatusSchema,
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
export type CandidateResult = z.infer<typeof CandidateResultSchema>;

export const CandidatesResponseSchema = z.object({
  renderId: z.string(),
  topK: z.number().int(),
  quorum: z.number(),
  verdicts: z.object({ total: z.number().int(), done: z.number().int(), failed: z.number().int() }),
  llmCalls: z.object({ used: z.number().int(), max: z.number().int() }),
  budgetReached: z.boolean(),
  personas: z.array(z.object({ key: z.string(), name: z.string(), weight: z.number() })),
  candidates: z.array(CandidateResultSchema),
});
export type CandidatesResponse = z.infer<typeof CandidatesResponseSchema>;

export const CreditsSchema = z.object({
  candidateId: z.string(),
  clips: z.number().int(),
  fans: z.array(z.object({ name: z.string(), clipCount: z.number().int() })),
});

/**
 * POST renders/:id/retry: a failed render, or a scored render's failed persona runs: all of them,
 * or with `cell` ("personaKey:candidateId") the failed repeats of one cell.
 */
export const RetryRenderBodySchema = z.object({
  cell: z
    .string()
    .regex(/^[a-z0-9-]+:[0-9a-f-]{36}$/i, 'personaKey:candidateId')
    .optional(),
});
export const SelectBodySchema = z.object({ candidateId: z.uuid() });

export const SelectionSchema = z.object({
  eventId: z.string(),
  candidateId: z.string(),
  selectedAt: iso,
});

// ---------- Jobs ----------

export const JobSchema = z.object({
  id: z.string(),
  type: JobTypeSchema,
  status: JobStatusSchema,
  attempts: z.number().int(),
  lastError: z.string().nullable(),
  refType: z.string(),
  refId: z.string(),
  createdAt: iso,
  finishedAt: iso.nullable(),
});
export type Job = z.infer<typeof JobSchema>;
export const JobListSchema = z.object({ items: z.array(JobSchema) });
