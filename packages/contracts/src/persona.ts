import { z } from 'zod';

const traitScore = z.int().min(1).max(10);

/** A fan-base segment, delivered by ingestion (docs/contracts/ingestion.md §3). */
export const PersonaCardSchema = z.object({
  key: z.string().regex(/^[a-z0-9]+(-[a-z0-9]+)*$/, 'kebab-case'),
  name: z.string().min(1),
  tagline: z.string().min(1),
  weight: z.number().min(0).max(1),
  ageRange: z.string().optional(),
  locales: z.array(z.string()).optional(),
  platforms: z.array(z.string()).optional(),
  /** This segment's share of the audience on each platform, when several were read. */
  platformShares: z.record(z.string(), z.number().min(0).max(1)).optional(),
  traits: z
    .object({
      openness: traitScore,
      conscientiousness: traitScore,
      extraversion: traitScore,
      agreeableness: traitScore,
      neuroticism: traitScore,
    })
    .partial()
    .optional(),
  values: z.array(z.string()).optional(),
  humor: z.string().optional(),
  aesthetic: z.string().optional(),
  attentionSpanSeconds: z.number().positive().optional(),
  hooksThatWork: z.array(z.string()).min(1),
  scrollAwayTriggers: z.array(z.string()).min(1),
  shareTriggers: z.array(z.string()).min(1),
  voiceSamples: z.array(z.string()).min(1),
  followsArtistFor: z.array(z.string()).optional(),
  favoriteSongs: z.array(z.string()).optional(),
  evidence: z.array(z.string()).optional(),
});
export type PersonaCard = z.infer<typeof PersonaCardSchema>;

const share = z.number().min(0).max(1);
const people = z.int().nonnegative();

/**
 * Who was read to build the personas, counted in people. `fans` gave a reason to be here: the
 * persona weights are shares of them. `fans`, `justLikeTheSong`, `critics` and `unclear` add up to
 * `peopleRead`.
 */
export const AudienceFactsSchema = z.object({
  peopleFound: people,
  peopleRead: people,
  fans: people,
  justLikeTheSong: people,
  critics: people,
  unclear: people,
});
export type AudienceFacts = z.infer<typeof AudienceFactsSchema>;

/** Facts about the artist's audience (docs/contracts/ingestion.md §4). */
export const FanbaseFactsSchema = z.object({
  artist: z.string(),
  collectedAt: z.iso.datetime({ offset: true }),
  followers: z.record(z.string(), z.int().nonnegative()).optional(),
  engagementRate: z.record(z.string(), share).optional(),
  topCountries: z.array(z.object({ code: z.string().length(2), share })).optional(),
  ageBuckets: z.array(z.object({ range: z.string(), share })).optional(),
  topContent: z
    .array(
      z.object({
        url: z.url(),
        title: z.string().optional(),
        format: z.string(),
        durationS: z.number().positive().optional(),
        views: z.int().nonnegative().optional(),
        likes: z.int().nonnegative().optional(),
        comments: z.int().nonnegative().optional(),
        postedAt: z.string().optional(),
      }),
    )
    .optional(),
  audience: AudienceFactsSchema.optional(),
  /** Read with a scraping service, not the platform's API: for the demo only (ADR-0010). */
  scrapedPlatforms: z.array(z.string()).optional(),
  /** A short summary of who the audience is, shown above the facts. */
  notes: z.string().optional(),
});
export type FanbaseFacts = z.infer<typeof FanbaseFactsSchema>;

/** Persona weights should sum to 1; we renormalize when they don't. */
export function normalizeWeights<T extends { weight: number }>(personas: T[]): T[] {
  const total = personas.reduce((sum, p) => sum + p.weight, 0);
  if (personas.length === 0) return personas;
  if (total <= 0) return personas.map((p) => ({ ...p, weight: 1 / personas.length }));
  return personas.map((p) => ({ ...p, weight: p.weight / total }));
}
