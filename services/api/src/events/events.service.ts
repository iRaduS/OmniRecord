import { Inject, Injectable } from '@nestjs/common';
import {
  DEFAULT_SWARM_CONFIG,
  SwarmConfigSchema,
  artistLinksFromHandles,
  type CreateEventBodySchema,
  type EventDetail,
  type EventSummary,
  type PatchEventBodySchema,
  type PersonaStatus,
  type SwarmConfig,
} from '@omnirecord/contracts';
import type { Prisma } from '@omnirecord/db';
import type { z } from 'zod';
import { API_ENV, type ApiEnv } from '../config/env';
import { notFound } from '../common/errors';
import { PrismaService } from '../prisma/prisma.service';
import { StorageService } from '../storage/storage.service';

/** `events.swarm_config` is stored partial; read it with the documented defaults. */
export function readSwarmConfig(stored: unknown): SwarmConfig {
  const parsed = SwarmConfigSchema.safeParse(stored ?? {});
  return parsed.success ? parsed.data : DEFAULT_SWARM_CONFIG;
}

/**
 * `persona_status` defaults to `pending` in the database, but ingestion starts from the Personas
 * tab: an event that never asked for personas is reported as `none`.
 */
export function displayPersonaStatus(
  stored: Exclude<PersonaStatus, 'none'>,
  hasRequest: boolean,
  hasActiveSet: boolean,
): PersonaStatus {
  return stored === 'pending' && !hasRequest && !hasActiveSet ? 'none' : stored;
}

const eventInclude = {
  artist: true,
  track: true,
  uploadLinks: { orderBy: { createdAt: 'desc' }, take: 1 },
  renderJobs: { orderBy: { createdAt: 'desc' }, take: 1 },
  ingestionRequests: { select: { id: true }, take: 1 },
  personaSets: { where: { active: true }, select: { id: true }, take: 1 },
} satisfies Prisma.EventInclude;
type EventRow = Prisma.EventGetPayload<{ include: typeof eventInclude }>;

interface Counts {
  clips: number;
  readyClips: number;
  excludedClips: number;
  submissions: number;
  contributors: number;
}

@Injectable()
export class EventsService {
  constructor(
    private readonly prisma: PrismaService,
    private readonly storage: StorageService,
    @Inject(API_ENV) private readonly env: ApiEnv,
  ) {}

  async list(orgId: string): Promise<EventSummary[]> {
    const rows = await this.prisma.event.findMany({
      where: { orgId },
      include: eventInclude,
      orderBy: [{ startsAt: 'desc' }, { createdAt: 'desc' }],
    });
    const counts = await this.counts(
      orgId,
      rows.map((r) => r.id),
    );
    const covers = await this.covers(
      orgId,
      rows.map((r) => r.id),
    );
    return rows.map((r) => this.summary(r, counts.get(r.id), covers.get(r.id) ?? null));
  }

  async get(orgId: string, eventId: string): Promise<EventDetail> {
    const row = await this.prisma.event.findFirst({
      where: { id: eventId, orgId },
      include: eventInclude,
    });
    if (!row) throw notFound('This event');
    const counts = await this.counts(orgId, [row.id]);
    const covers = await this.covers(orgId, [row.id]);
    const config = readSwarmConfig(row.swarmConfig);
    return {
      ...this.summary(row, counts.get(row.id), covers.get(row.id) ?? null),
      artist: {
        id: row.artist.id,
        name: row.artist.name,
        links: artistLinksFromHandles(row.artist.handles),
      },
      rules: { minReadyClips: this.env.MIN_READY_CLIPS },
      swarmConfig: {
        topK: config.topK,
        quorum: config.quorum,
        maxLlmCalls: config.maxLlmCalls,
        repeats: config.repeats,
        feoWeights: config.feoWeights,
        personaCount: config.personaCount,
        language: config.language,
      },
    };
  }

  /** The row itself, org-scoped; 404 for other tenants. */
  async find(orgId: string, eventId: string) {
    const row = await this.prisma.event.findFirst({ where: { id: eventId, orgId } });
    if (!row) throw notFound('This event');
    return row;
  }

  async create(
    orgId: string,
    userId: string,
    body: z.output<typeof CreateEventBodySchema>,
  ): Promise<EventDetail> {
    const event = await this.prisma.$transaction(async (tx) => {
      let artistId = body.artistId;
      if (artistId) {
        const artist = await tx.artist.findFirst({ where: { id: artistId, orgId } });
        if (!artist) throw notFound('This artist');
      } else {
        const links = body.artist!.links;
        const artist = await tx.artist.create({
          data: { orgId, name: body.artist!.name, handles: compactLinks(links) },
        });
        artistId = artist.id;
      }
      return tx.event.create({
        data: {
          orgId,
          artistId,
          title: body.title,
          venue: body.venue,
          city: body.city,
          startsAt: new Date(body.startsAt),
          createdById: userId,
        },
      });
    });
    return this.get(orgId, event.id);
  }

  async patch(
    orgId: string,
    eventId: string,
    body: z.output<typeof PatchEventBodySchema>,
  ): Promise<EventDetail> {
    const row = await this.find(orgId, eventId);
    const stored = (row.swarmConfig ?? {}) as Record<string, unknown>;
    const swarmConfig = body.swarmConfig ? { ...stored, ...body.swarmConfig } : undefined;
    if (swarmConfig) readSwarmConfig(swarmConfig);
    await this.prisma.event.update({
      where: { id: row.id },
      data: {
        title: body.title,
        venue: body.venue,
        city: body.city,
        startsAt: body.startsAt ? new Date(body.startsAt) : undefined,
        swarmConfig: swarmConfig as Prisma.InputJsonValue | undefined,
      },
    });
    return this.get(orgId, eventId);
  }

  private summary(r: EventRow, c: Counts | undefined, coverUrl: string | null): EventSummary {
    const link = r.uploadLinks[0];
    const render = r.renderJobs[0];
    return {
      id: r.id,
      artist: { id: r.artist.id, name: r.artist.name },
      title: r.title,
      venue: r.venue ?? '',
      city: r.city ?? '',
      startsAt: (r.startsAt ?? r.createdAt).toISOString(),
      status: r.status,
      personaStatus: displayPersonaStatus(
        r.personaStatus,
        r.ingestionRequests.length > 0,
        r.personaSets.length > 0,
      ),
      counts: c ?? { clips: 0, readyClips: 0, excludedClips: 0, submissions: 0, contributors: 0 },
      track: r.track
        ? { filename: r.track.filename, status: r.track.status, durationS: r.track.durationS }
        : null,
      link: link ? { id: link.id, status: link.status } : null,
      latestRender: render ? { id: render.id, status: render.status } : null,
      selectedCandidateId: r.selectedCandidateId,
      coverUrl,
    };
  }

  /** Clip, submission and contributor counts for many events in three grouped queries. */
  private async counts(orgId: string, eventIds: string[]): Promise<Map<string, Counts>> {
    const out = new Map<string, Counts>();
    if (!eventIds.length) return out;
    for (const id of eventIds)
      out.set(id, { clips: 0, readyClips: 0, excludedClips: 0, submissions: 0, contributors: 0 });
    const [clips, submissions, contributors] = await Promise.all([
      this.prisma.clip.groupBy({
        by: ['eventId', 'status', 'excluded'],
        where: { orgId, eventId: { in: eventIds }, status: { not: 'pending_upload' } },
        _count: { _all: true },
      }),
      // Fans' visits to the upload page; clips added from the dashboard aren't submissions here.
      this.prisma.submission.groupBy({
        by: ['eventId'],
        where: {
          orgId,
          eventId: { in: eventIds },
          source: 'fan',
          status: { in: ['processing', 'done'] },
        },
        _count: { _all: true },
      }),
      // Groups name each person once; count people, not rows.
      this.prisma.$queryRaw<{ event_id: string; n: bigint }[]>`
        SELECT s.event_id, COUNT(DISTINCT c.email) AS n
        FROM contributors c JOIN submissions s ON s.id = c.submission_id
        WHERE c.org_id = ${orgId}::uuid AND s.status IN ('processing', 'done')
        GROUP BY s.event_id`,
    ]);
    for (const g of clips) {
      const c = out.get(g.eventId)!;
      c.clips += g._count._all;
      if (g.excluded) c.excludedClips += g._count._all;
      else if (g.status === 'ready') c.readyClips += g._count._all;
    }
    for (const g of submissions) out.get(g.eventId)!.submissions = g._count._all;
    for (const g of contributors) {
      const c = out.get(g.event_id);
      if (c) c.contributors = Number(g.n);
    }
    return out;
  }

  /** "The first fan clip becomes the cover": a presigned still of the earliest ready clip. */
  private async covers(orgId: string, eventIds: string[]): Promise<Map<string, string>> {
    const out = new Map<string, string>();
    if (!this.storage.configured || !eventIds.length) return out;
    const clips = await this.prisma.clip.findMany({
      where: {
        orgId,
        eventId: { in: eventIds },
        status: 'ready',
        excluded: false,
        thumbKey: { not: null },
      },
      orderBy: { createdAt: 'asc' },
      distinct: ['eventId'],
      select: { eventId: true, thumbKey: true },
    });
    for (const c of clips) out.set(c.eventId, (await this.storage.presignGet(c.thumbKey!)).url);
    return out;
  }
}

/** `artists.handles` keeps only the links that are set. */
export function compactLinks(links: Record<string, string | null | undefined>) {
  return Object.fromEntries(Object.entries(links).filter(([, v]) => !!v)) as Record<string, string>;
}
