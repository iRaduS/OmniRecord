import { z } from 'zod';
import { Uuid } from './common';

/** Every unit of async work. Routing key = job type (docs/ARCHITECTURE.md §7). */
export const JOB_TYPES = [
  'media.probe',
  'ingestion.request',
  'omnimix.submit',
  'candidate.analyze',
  'swarm.perceive',
  'swarm.editor',
  'swarm.evaluate',
  'swarm.aggregate',
] as const;

export const JobTypeSchema = z.enum(JOB_TYPES);
export type JobType = z.infer<typeof JobTypeSchema>;

/** Who consumes which job type. */
export const JOB_CONSUMERS = {
  'media.probe': 'analyzer',
  'ingestion.request': 'api',
  'omnimix.submit': 'api',
  'candidate.analyze': 'analyzer',
  'swarm.perceive': 'swarm-worker',
  'swarm.editor': 'swarm-worker',
  'swarm.evaluate': 'swarm-worker',
  'swarm.aggregate': 'swarm-worker',
} as const satisfies Record<JobType, 'api' | 'analyzer' | 'swarm-worker'>;

/**
 * What travels over RabbitMQ. The `jobs` row in Postgres is the source of truth;
 * TS consumers load the rest by jobId, Python consumers get what they need in `payload`.
 */
export const JobEnvelopeSchema = z.object({
  jobId: Uuid,
  type: JobTypeSchema,
  attempt: z.int().min(1),
  correlationId: z.string().min(1),
  payload: z.record(z.string(), z.unknown()).default({}),
});
export type JobEnvelope = z.infer<typeof JobEnvelopeSchema>;

/** Payload for the analyzer's media.probe job. */
export const MediaProbePayloadSchema = z.object({
  kind: z.enum(['clip', 'track']),
  refId: Uuid,
  storageKey: z.string().min(1),
  thumbKey: z.string().optional(),
  proxyKey: z.string().optional(),
});
export type MediaProbePayload = z.infer<typeof MediaProbePayloadSchema>;

/** Payload for the analyzer's candidate.analyze job. */
export const CandidateAnalyzePayloadSchema = z.object({
  candidateId: Uuid,
  videoKey: z.string().min(1),
  edlKey: z.string().optional(),
  outputPrefix: z.string().min(1),
});
export type CandidateAnalyzePayload = z.infer<typeof CandidateAnalyzePayloadSchema>;
